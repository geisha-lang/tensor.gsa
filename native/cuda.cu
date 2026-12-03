// CUDA + cuBLAS backend for tensor.sdr (`[[target.native.when]] tool = "nvcc"`).
// Exports `extern "C" sdr_cu_*` symbols overriding weak stubs in `cuda_weak_stubs.c`.

#ifdef SDR_TENSOR_CUDA

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11080
#define SDR_CUDA_HAS_FP8 1
#include <cublasLt.h>
#include <cuda_fp8.h>
#else
#define SDR_CUDA_HAS_FP8 0
#endif
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define SDR_BOP_ADD 0
#define SDR_BOP_SUB 1
#define SDR_BOP_MUL 2
#define SDR_BOP_DIV 3

#define SDR_UOP_EXP     0
#define SDR_UOP_LOG     1
#define SDR_UOP_SQRT    2
#define SDR_UOP_RSQRT   3
#define SDR_UOP_ABS     4
#define SDR_UOP_SQUARE  5
#define SDR_UOP_TANH    6
#define SDR_UOP_SIGMOID 7
#define SDR_UOP_ROUND   8
#define SDR_UOP_SILU    9
#define SDR_UOP_GELU    10
#define SDR_UOP_RELU    11

static pthread_mutex_t g_cublas_init_mutex = PTHREAD_MUTEX_INITIALIZER;
static cublasHandle_t g_cublas[16] = {NULL};
static int32_t g_cuda_bf16_gemm = 0;
static int32_t g_pool_inited[16] = {0};

static inline int32_t valid_dev_slot(int32_t dev_id) {
    return (dev_id >= 0 && dev_id < 16) ? dev_id : -1;
}

static void cuda_fatal(const char *op, int32_t dev_id, cudaError_t err) {
    fprintf(stderr, "[tensor.cuda] FATAL: %s failed on device %d (%s)\n",
            op, dev_id, cudaGetErrorString(err));
    exit(1);
}

static void ensure_mempool(int32_t dev_id) {
    int32_t slot = valid_dev_slot(dev_id);
    if (slot < 0) return;
    pthread_mutex_lock(&g_cublas_init_mutex);
    if (!g_pool_inited[slot]) {
        g_pool_inited[slot] = 1;
        cudaMemPool_t pool = NULL;
        if (cudaDeviceGetDefaultMemPool(&pool, slot) == cudaSuccess && pool != NULL) {
            uint64_t threshold = UINT64_MAX;
            cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
        }
    }
    pthread_mutex_unlock(&g_cublas_init_mutex);
}

static cublasHandle_t get_cublas(int32_t dev_id) {
    int32_t slot = valid_dev_slot(dev_id);
    if (slot < 0) return NULL;
    if (cudaSetDevice(slot) != cudaSuccess) return NULL;
    pthread_mutex_lock(&g_cublas_init_mutex);
    if (!g_cublas[slot]) {
        cublasCreate(&g_cublas[slot]);
        if (g_cublas[slot]) {
            cublasSetMathMode(g_cublas[slot], CUBLAS_TF32_TENSOR_OP_MATH);
        }
    }
    cublasHandle_t h = g_cublas[slot];
    pthread_mutex_unlock(&g_cublas_init_mutex);
    return h;
}

static inline int grid1d(int64_t n) { return (int)((n + 255) / 256); }

// ============================================================================
// Device Memory (Async Pool), Sync & BLAS (TF32 + Optional BF16 Tensor Core)
// ============================================================================

static void cu_free_impl(void *ptr) {
    if (ptr) {
        if (cudaFreeAsync(ptr, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            cudaFree(ptr);
        }
    }
}

extern "C" {

int32_t sdr_cu_device_count(void) {
    int c = 0;
    if (cudaGetDeviceCount(&c) != cudaSuccess || c <= 0) return 0;
    return c > 16 ? 16 : (int32_t)c;
}

void sdr_cu_set_bf16(int32_t enabled) {
    g_cuda_bf16_gemm = enabled ? 1 : 0;
}

void *sdr_cu_free_fn(void) {
    return (void *)cu_free_impl;
}

void *sdr_cu_alloc(int32_t dev_id, int64_t nbytes) {
    int32_t slot = valid_dev_slot(dev_id);
    if (slot < 0) {
        fprintf(stderr, "[tensor.cuda] FATAL: invalid CUDA device id %d (supported range 0..15)\n", dev_id);
        exit(1);
    }
    cudaError_t set_err = cudaSetDevice(slot);
    if (set_err != cudaSuccess) cuda_fatal("cudaSetDevice", slot, set_err);
    ensure_mempool(slot);
    void *p = NULL;
    size_t sz = nbytes > 0 ? (size_t)nbytes : 64;
    if (cudaMallocAsync(&p, sz, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaError_t alloc_err = cudaMalloc(&p, sz);
        if (alloc_err != cudaSuccess) cuda_fatal("cudaMalloc", slot, alloc_err);
    }
    return p;
}

void sdr_cu_zero(int32_t dev_id, void *ptr, int64_t nbytes) {
    int32_t slot = valid_dev_slot(dev_id);
    if (slot < 0) {
        fprintf(stderr, "[tensor.cuda] FATAL: invalid CUDA device id %d in cudaZero\n", dev_id);
        exit(1);
    }
    cudaError_t set_err = cudaSetDevice(slot);
    if (set_err != cudaSuccess) cuda_fatal("cudaSetDevice", slot, set_err);
    if (ptr && nbytes > 0) {
        cudaError_t err = cudaMemsetAsync(ptr, 0, (size_t)nbytes, 0);
        if (err != cudaSuccess) cuda_fatal("cudaMemsetAsync(zero)", slot, err);
    }
}

void sdr_cu_free(void *ptr) { cu_free_impl(ptr); }

void sdr_cu_sync(int32_t dev_id) {
    int32_t slot = valid_dev_slot(dev_id);
    if (slot < 0) {
        fprintf(stderr, "[tensor.cuda] FATAL: invalid CUDA device id %d in cudaSync\n", dev_id);
        exit(1);
    }
    cudaError_t set_err = cudaSetDevice(slot);
    if (set_err != cudaSuccess) cuda_fatal("cudaSetDevice", slot, set_err);
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) cuda_fatal("cudaDeviceSynchronize", slot, sync_err);
}

void sdr_cu_h2d(int32_t d, void *dst, const void *src, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) cudaMemcpy(dst, src, (size_t)n, cudaMemcpyHostToDevice);
}

void sdr_cu_d2h(int32_t d, void *dst, const void *src, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) cudaMemcpy(dst, src, (size_t)n, cudaMemcpyDeviceToHost);
}

void sdr_cu_d2d(int32_t d, void *dst, const void *src, int64_t n) {
    cudaSetDevice(d);
    if (n > 0 && dst != src) cudaMemcpyAsync(dst, src, (size_t)n, cudaMemcpyDeviceToDevice, 0);
}

static int32_t sgemm_checked(
    int32_t d, int32_t ta, int32_t tb,
    int32_t M, int32_t N, int32_t K,
    float alpha, const float *A, const float *B, float beta, float *C
) {
    if (M <= 0 || N <= 0 || K <= 0) return 1;
    if (d < 0 || d >= 16) return 0;
    if (cudaSetDevice(d) != cudaSuccess) return 0;
    cublasHandle_t h = get_cublas(d);
    if (!h) return 0;
    cublasOperation_t opB = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opA = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldb = tb ? K : N;
    int lda = ta ? M : K;
    cublasStatus_t st;
    if (g_cuda_bf16_gemm) {
        st = cublasGemmEx(
            h, opB, opA, N, M, K, &alpha,
            B, CUDA_R_32F, ldb,
            A, CUDA_R_32F, lda,
            &beta, C, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F_FAST_16BF, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
    } else {
        st = cublasSgemm(h, opB, opA, N, M, K, &alpha, B, ldb, A, lda, &beta, C, N);
    }
    return st == CUBLAS_STATUS_SUCCESS ? 1 : 0;
}

void sdr_cu_sgemm(
    int32_t d, int32_t ta, int32_t tb,
    int32_t M, int32_t N, int32_t K,
    float alpha, const float *A, const float *B, float beta, float *C
) {
    (void)sgemm_checked(d, ta, tb, M, N, K, alpha, A, B, beta, C);
}

void sdr_cu_bgemm(
    int32_t d, int32_t batch, int32_t ta, int32_t tb,
    int32_t M, int32_t N, int32_t K,
    float alpha, const float *A, const float *B, float beta, float *C
) {
    if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) return;
    cublasHandle_t h = get_cublas(d);
    cublasOperation_t opB = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t opA = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ldb = tb ? K : N;
    int lda = ta ? M : K;
    if (g_cuda_bf16_gemm) {
        cublasGemmStridedBatchedEx(
            h, opB, opA, N, M, K, &alpha,
            B, CUDA_R_32F, ldb, (long long)K * N,
            A, CUDA_R_32F, lda, (long long)M * K,
            &beta, C, CUDA_R_32F, N, (long long)M * N, batch,
            CUBLAS_COMPUTE_32F_FAST_16BF, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
    } else {
        cublasSgemmStridedBatched(
            h, opB, opA, N, M, K, &alpha,
            B, ldb, (long long)K * N,
            A, lda, (long long)M * K,
            &beta, C, N, (long long)M * N, batch
        );
    }
}

} // extern "C"

// ============================================================================
// Elementwise, Broadcast & Scalar Kernels
// ============================================================================

__global__ void k_fill(float *d, int64_t n, float v) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) d[i] = v;
}
__global__ void k_binop_same(int32_t op, const float *a, const float *b, float *o, int64_t n) {
    int64_t i4 = blockIdx.x * 256LL + threadIdx.x;
    int64_t n4 = n >> 2;
    if (i4 < n4) {
        float4 va = ((const float4 *)a)[i4];
        float4 vb = ((const float4 *)b)[i4];
        float4 vo;
        if (op == 0)      { vo.x = va.x + vb.x; vo.y = va.y + vb.y; vo.z = va.z + vb.z; vo.w = va.w + vb.w; }
        else if (op == 1) { vo.x = va.x - vb.x; vo.y = va.y - vb.y; vo.z = va.z - vb.z; vo.w = va.w - vb.w; }
        else if (op == 2) { vo.x = va.x * vb.x; vo.y = va.y * vb.y; vo.z = va.z * vb.z; vo.w = va.w * vb.w; }
        else              { vo.x = va.x / vb.x; vo.y = va.y / vb.y; vo.z = va.z / vb.z; vo.w = va.w / vb.w; }
        ((float4 *)o)[i4] = vo;
    } else if (i4 == n4) {
        for (int64_t i = n4 << 2; i < n; i++) {
            float va = a[i], vb = b[i];
            o[i] = (op == 0) ? (va + vb) : (op == 1) ? (va - vb) : (op == 2) ? (va * vb) : (va / vb);
        }
    }
}
__global__ void k_scale(const float *a, float s, float *o, int64_t n) {
    int64_t i4 = blockIdx.x * 256LL + threadIdx.x;
    int64_t n4 = n >> 2;
    if (i4 < n4) {
        float4 va = ((const float4 *)a)[i4];
        ((float4 *)o)[i4] = make_float4(va.x * s, va.y * s, va.z * s, va.w * s);
    } else if (i4 == n4) {
        for (int64_t i = n4 << 2; i < n; i++) o[i] = a[i] * s;
    }
}
__global__ void k_add_s(const float *a, float s, float *o, int64_t n) {
    int64_t i4 = blockIdx.x * 256LL + threadIdx.x;
    int64_t n4 = n >> 2;
    if (i4 < n4) {
        float4 va = ((const float4 *)a)[i4];
        ((float4 *)o)[i4] = make_float4(va.x + s, va.y + s, va.z + s, va.w + s);
    } else if (i4 == n4) {
        for (int64_t i = n4 << 2; i < n; i++) o[i] = a[i] + s;
    }
}
__global__ void k_pow_f(const float *a, float p, float *o, int64_t n) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) o[i] = powf(a[i], p);
}
__global__ void k_pow_b(const float *a, const float *gy, float p, float *gx, int64_t n) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) gx[i] = gy[i] * p * powf(a[i], p - 1.0f);
}
__global__ void k_clamp_f(const float *a, float lo, float hi, float *o, int64_t n) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) { float v = a[i]; o[i] = v < lo ? lo : (v > hi ? hi : v); }
}
__global__ void k_clamp_b(const float *a, const float *gy, float lo, float hi, float *gx, int64_t n) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) { float v = a[i]; gx[i] = (v >= lo && v <= hi) ? gy[i] : 0.0f; }
}
__global__ void k_lrelu_f(const float *a, float s, float *o, int64_t n) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) o[i] = a[i] > 0.0f ? a[i] : s * a[i];
}
__global__ void k_lrelu_b(const float *a, const float *gy, float s, float *gx, int64_t n) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) gx[i] = a[i] > 0.0f ? gy[i] : s * gy[i];
}
__global__ void k_axpy(float a, const float *x, float *y, int64_t n) {
    int64_t i4 = blockIdx.x * 256LL + threadIdx.x;
    int64_t n4 = n >> 2;
    if (i4 < n4) {
        float4 vx = ((const float4 *)x)[i4];
        float4 vy = ((float4 *)y)[i4];
        ((float4 *)y)[i4] = make_float4(vy.x + a * vx.x, vy.y + a * vx.y, vy.z + a * vx.z, vy.w + a * vx.w);
    } else if (i4 == n4) {
        for (int64_t i = n4 << 2; i < n; i++) y[i] += a * x[i];
    }
}

typedef struct { int32_t sh[16], sa[16], sb[16]; } BcastMeta;

__global__ void k_bcast_binop(int32_t op, int32_t ndim, int64_t total, BcastMeta m, const float *a, const float *b, float *out) {
    int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx >= total) return;
    int64_t rem = idx, oa = 0, ob = 0;
    for (int32_t d = ndim - 1; d >= 0; d--) {
        int32_t c = (int32_t)(rem % m.sh[d]);
        rem /= m.sh[d];
        oa += (int64_t)c * m.sa[d];
        ob += (int64_t)c * m.sb[d];
    }
    float va = a[oa], vb = b[ob];
    out[idx] = (op == SDR_BOP_ADD) ? (va + vb) : (op == SDR_BOP_SUB) ? (va - vb) : (op == SDR_BOP_MUL) ? (va * vb) : (va / vb);
}

__global__ void k_bcast_reduce_sum(int32_t ndim, int64_t src_total, BcastMeta m, const float *src, float *dst) {
    int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx >= src_total) return;
    int64_t rem = idx, od = 0;
    for (int32_t d = ndim - 1; d >= 0; d--) {
        int32_t c = (int32_t)(rem % m.sh[d]);
        rem /= m.sh[d];
        od += (int64_t)c * m.sa[d];
    }
    atomicAdd(&dst[od], src[idx]);
}

__global__ void k_unary_fwd(int32_t op, const float *x, float *o, int64_t n) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    const float gc = 0.7978845608028654f;
    switch (op) {
        case SDR_UOP_EXP:     o[i] = expf(v); break;
        case SDR_UOP_LOG:     o[i] = logf(v); break;
        case SDR_UOP_SQRT:    o[i] = sqrtf(v); break;
        case SDR_UOP_RSQRT:   o[i] = rsqrtf(v); break;
        case SDR_UOP_ABS:     o[i] = fabsf(v); break;
        case SDR_UOP_SQUARE:  o[i] = v * v; break;
        case SDR_UOP_TANH:    o[i] = tanhf(v); break;
        case SDR_UOP_SIGMOID: o[i] = 1.0f / (1.0f + expf(-v)); break;
        case SDR_UOP_ROUND:   o[i] = roundf(v); break;
        case SDR_UOP_SILU:    o[i] = v / (1.0f + expf(-v)); break;
        case SDR_UOP_GELU:    o[i] = 0.5f * v * (1.0f + tanhf(gc * (v + 0.044715f * v * v * v))); break;
        case SDR_UOP_RELU:    o[i] = v > 0.0f ? v : 0.0f; break;
    }
}

__global__ void k_unary_bwd(int32_t op, const float *x, const float *y, const float *gy, float *gx, int64_t n) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i >= n) return;
    float v = x[i], yv = y[i], g = gy[i];
    const float gc = 0.7978845608028654f;
    switch (op) {
        case SDR_UOP_EXP:     gx[i] = g * yv; break;
        case SDR_UOP_LOG:     gx[i] = g / v; break;
        case SDR_UOP_SQRT:    gx[i] = g / (2.0f * yv + 1e-12f); break;
        case SDR_UOP_RSQRT:   gx[i] = -0.5f * g * yv * yv * yv; break;
        case SDR_UOP_ABS:     gx[i] = v > 0.0f ? g : (v < 0.0f ? -g : 0.0f); break;
        case SDR_UOP_SQUARE:  gx[i] = 2.0f * v * g; break;
        case SDR_UOP_TANH:    gx[i] = g * (1.0f - yv * yv); break;
        case SDR_UOP_SIGMOID: gx[i] = g * yv * (1.0f - yv); break;
        case SDR_UOP_ROUND:   gx[i] = 0.0f; break;
        case SDR_UOP_SILU:    { float s = 1.0f / (1.0f + expf(-v)); gx[i] = g * s * (1.0f + v * (1.0f - s)); break; }
        case SDR_UOP_GELU:    { float v2 = v * v; float th = tanhf(gc * (v + 0.044715f * v * v2)); gx[i] = g * (0.5f * (1.0f + th) + 0.5f * v * (1.0f - th * th) * gc * (1.0f + 0.134145f * v2)); break; }
        case SDR_UOP_RELU:    gx[i] = v > 0.0f ? g : 0.0f; break;
    }
}

__global__ void k_slice_f(const float *x, float *o, int32_t outer, int32_t in_dim, int32_t inner, int32_t start, int32_t len) {
    int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx >= (int64_t)outer * len * inner) return;
    int32_t k = (int32_t)(idx % inner), l = (int32_t)((idx / inner) % len), o0 = (int32_t)(idx / ((int64_t)len * inner));
    o[idx] = x[((int64_t)o0 * in_dim + start + l) * inner + k];
}
__global__ void k_slice_b(const float *gy, float *gx, int32_t outer, int32_t in_dim, int32_t inner, int32_t start, int32_t len) {
    int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx >= (int64_t)outer * len * inner) return;
    int32_t k = (int32_t)(idx % inner), l = (int32_t)((idx / inner) % len), o0 = (int32_t)(idx / ((int64_t)len * inner));
    gx[((int64_t)o0 * in_dim + start + l) * inner + k] = gy[idx];
}
__global__ void k_sum_axis(const float *x, float *o, int32_t outer, int32_t dim, int32_t inner) {
    int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx >= (int64_t)outer * inner) return;
    int32_t o0 = (int32_t)(idx / inner), k = (int32_t)(idx % inner);
    float acc = 0.0f;
    for (int32_t d = 0; d < dim; d++) acc += x[((int64_t)o0 * dim + d) * inner + k];
    o[idx] = acc;
}
__global__ void k_max_axis(const float *x, float *o, int32_t outer, int32_t dim, int32_t inner) {
    int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx >= (int64_t)outer * inner) return;
    int32_t o0 = (int32_t)(idx / inner), k = (int32_t)(idx % inner);
    float mx = x[((int64_t)o0 * dim) * inner + k];
    for (int32_t d = 1; d < dim; d++) { float v = x[((int64_t)o0 * dim + d) * inner + k]; if (v > mx) mx = v; }
    o[idx] = mx;
}
__global__ void k_max_axis_bwd(const float *x, const float *gy, float *gx, int32_t outer, int32_t dim, int32_t inner) {
    int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx >= (int64_t)outer * inner) return;
    int32_t o0 = (int32_t)(idx / inner), k = (int32_t)(idx % inner);
    int32_t best_d = 0;
    float mx = x[((int64_t)o0 * dim) * inner + k];
    for (int32_t d = 1; d < dim; d++) {
        float v = x[((int64_t)o0 * dim + d) * inner + k];
        if (v > mx) { mx = v; best_d = d; }
    }
    gx[((int64_t)o0 * dim + best_d) * inner + k] = gy[idx];
}

// ============================================================================
// Block-Parallel Reductions (sum_all, sum_sq, RMSNorm, LayerNorm, L2, Softmax, LSE, CE)
// ============================================================================

__device__ inline float block_reduce_sum(float v) {
    __shared__ float sh[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float res = (tid < 8) ? sh[tid] : 0.0f;
    if (warp == 0) {
        for (int off = 4; off > 0; off >>= 1) res += __shfl_down_sync(0xffffffffu, res, off);
        if (tid == 0) sh[0] = res;
    }
    __syncthreads();
    res = sh[0];
    __syncthreads();
    return res;
}

__device__ inline float block_reduce_max(float v) {
    __shared__ float sh[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xffffffffu, v, off);
        if (o > v) v = o;
    }
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float res = (tid < 8) ? sh[tid] : -1.0e38f;
    if (warp == 0) {
        for (int off = 4; off > 0; off >>= 1) {
            float o = __shfl_down_sync(0xffffffffu, res, off);
            if (o > res) res = o;
        }
        if (tid == 0) sh[0] = res;
    }
    __syncthreads();
    res = sh[0];
    __syncthreads();
    return res;
}

__global__ void k_reduce_sum_all(const float *x, float *out, int64_t n, int32_t sq) {
    float acc = 0.0f;
    for (int64_t i = blockIdx.x * 256LL + threadIdx.x; i < n; i += (int64_t)gridDim.x * 256LL) {
        float v = x[i];
        acc += sq ? (v * v) : v;
    }
    float bs = block_reduce_sum(acc);
    if (threadIdx.x == 0) atomicAdd(out, bs);
}

__global__ void k_rms_f(const float *x, const float *w, float *o, int32_t rows, int32_t dim, float eps) {
    int32_t r = blockIdx.x; if (r >= rows) return;
    const float *xr = x + (int64_t)r * dim; float *orow = o + (int64_t)r * dim;
    float ss = 0.0f;
    for (int32_t c = threadIdx.x; c < dim; c += 256) ss += xr[c] * xr[c];
    float inv = rsqrtf(block_reduce_sum(ss) / (float)dim + eps);
    for (int32_t c = threadIdx.x; c < dim; c += 256) orow[c] = xr[c] * inv * w[c];
}

__global__ void k_rms_b(const float *x, const float *w, const float *gy, float *gx, float *gw, int32_t rows, int32_t dim, float eps) {
    int32_t r = blockIdx.x; if (r >= rows) return;
    const float *xr = x + (int64_t)r * dim, *gyr = gy + (int64_t)r * dim; float *gxr = gx + (int64_t)r * dim;
    float ss = 0.0f, dot = 0.0f;
    for (int32_t c = threadIdx.x; c < dim; c += 256) {
        ss += xr[c] * xr[c];
        dot += gyr[c] * w[c] * xr[c];
    }
    float inv = rsqrtf(block_reduce_sum(ss) / (float)dim + eps);
    float coeff = block_reduce_sum(dot) * (inv * inv * inv) / (float)dim;
    for (int32_t c = threadIdx.x; c < dim; c += 256) {
        atomicAdd(&gw[c], gyr[c] * xr[c] * inv);
        gxr[c] = gyr[c] * w[c] * inv - xr[c] * coeff;
    }
}

__global__ void k_ln_f(const float *x, const float *w, const float *b, float *o, int32_t rows, int32_t dim, float eps) {
    int32_t r = blockIdx.x; if (r >= rows) return;
    const float *xr = x + (int64_t)r * dim; float *orow = o + (int64_t)r * dim;
    float s = 0.0f;
    for (int32_t c = threadIdx.x; c < dim; c += 256) s += xr[c];
    float mean = block_reduce_sum(s) / (float)dim;
    float v = 0.0f;
    for (int32_t c = threadIdx.x; c < dim; c += 256) { float d = xr[c] - mean; v += d * d; }
    float inv = rsqrtf(block_reduce_sum(v) / (float)dim + eps);
    for (int32_t c = threadIdx.x; c < dim; c += 256) orow[c] = (xr[c] - mean) * inv * w[c] + (b ? b[c] : 0.0f);
}

__global__ void k_ln_b(const float *x, const float *w, const float *gy, float *gx, float *gw, float *gb, int32_t rows, int32_t dim, float eps) {
    int32_t r = blockIdx.x; if (r >= rows) return;
    const float *xr = x + (int64_t)r * dim, *gyr = gy + (int64_t)r * dim; float *gxr = gx + (int64_t)r * dim;
    float s = 0.0f;
    for (int32_t c = threadIdx.x; c < dim; c += 256) s += xr[c];
    float mean = block_reduce_sum(s) / (float)dim;
    float v = 0.0f;
    for (int32_t c = threadIdx.x; c < dim; c += 256) { float d = xr[c] - mean; v += d * d; }
    float inv = rsqrtf(block_reduce_sum(v) / (float)dim + eps);
    float l1 = 0.0f, l2 = 0.0f;
    for (int32_t c = threadIdx.x; c < dim; c += 256) {
        float xh = (xr[c] - mean) * inv;
        float dx = gyr[c] * w[c];
        l1 += dx; l2 += dx * xh;
    }
    float s1 = block_reduce_sum(l1);
    float s2 = block_reduce_sum(l2);
    for (int32_t c = threadIdx.x; c < dim; c += 256) {
        float xh = (xr[c] - mean) * inv;
        atomicAdd(&gw[c], gyr[c] * xh);
        if (gb) atomicAdd(&gb[c], gyr[c]);
        gxr[c] = inv * (gyr[c] * w[c] - (s1 + xh * s2) / (float)dim);
    }
}

__global__ void k_l2_f(const float *x, float *o, int32_t rows, int32_t dim, float eps) {
    int32_t r = blockIdx.x; if (r >= rows) return;
    const float *xr = x + (int64_t)r * dim; float *orow = o + (int64_t)r * dim;
    float ss = 0.0f;
    for (int32_t c = threadIdx.x; c < dim; c += 256) ss += xr[c] * xr[c];
    float norm = sqrtf(block_reduce_sum(ss));
    float inv = 1.0f / (norm > eps ? norm : eps);
    for (int32_t c = threadIdx.x; c < dim; c += 256) orow[c] = xr[c] * inv;
}

__global__ void k_l2_b(const float *x, const float *gy, float *gx, int32_t rows, int32_t dim, float eps) {
    int32_t r = blockIdx.x; if (r >= rows) return;
    const float *xr = x + (int64_t)r * dim, *gyr = gy + (int64_t)r * dim; float *gxr = gx + (int64_t)r * dim;
    float ss = 0.0f, dot = 0.0f;
    for (int32_t c = threadIdx.x; c < dim; c += 256) { ss += xr[c] * xr[c]; dot += xr[c] * gyr[c]; }
    float norm = sqrtf(block_reduce_sum(ss));
    float tot_dot = block_reduce_sum(dot);
    if (norm <= eps) {
        float inv = 1.0f / eps;
        for (int32_t c = threadIdx.x; c < dim; c += 256) gxr[c] = gyr[c] * inv;
    } else {
        float inv = 1.0f / norm, coeff = tot_dot * inv * inv * inv;
        for (int32_t c = threadIdx.x; c < dim; c += 256) gxr[c] = gyr[c] * inv - xr[c] * coeff;
    }
}

__global__ void k_sm_f(const float *x, float *o, int32_t rows, int32_t cols) {
    int32_t r = blockIdx.x; if (r >= rows) return;
    const float *xr = x + (int64_t)r * cols; float *orow = o + (int64_t)r * cols;
    float lmx = -1.0e38f;
    for (int32_t c = threadIdx.x; c < cols; c += 256) if (xr[c] > lmx) lmx = xr[c];
    float mx = block_reduce_max(lmx);
    float lsum = 0.0f;
    for (int32_t c = threadIdx.x; c < cols; c += 256) { float e = expf(xr[c] - mx); orow[c] = e; lsum += e; }
    float inv = 1.0f / block_reduce_sum(lsum);
    for (int32_t c = threadIdx.x; c < cols; c += 256) orow[c] *= inv;
}

__global__ void k_sm_b(const float *y, const float *gy, float *gx, int32_t rows, int32_t cols) {
    int32_t r = blockIdx.x; if (r >= rows) return;
    const float *yr = y + (int64_t)r * cols, *gyr = gy + (int64_t)r * cols; float *gxr = gx + (int64_t)r * cols;
    float ldot = 0.0f;
    for (int32_t c = threadIdx.x; c < cols; c += 256) ldot += yr[c] * gyr[c];
    float dot = block_reduce_sum(ldot);
    for (int32_t c = threadIdx.x; c < cols; c += 256) gxr[c] = yr[c] * (gyr[c] - dot);
}

__global__ void k_lse_f(const float *x, float *o, int32_t rows, int32_t cols) {
    int32_t r = blockIdx.x; if (r >= rows) return;
    const float *xr = x + (int64_t)r * cols;
    float lmx = -1.0e38f;
    for (int32_t c = threadIdx.x; c < cols; c += 256) if (xr[c] > lmx) lmx = xr[c];
    float mx = block_reduce_max(lmx);
    float lsum = 0.0f;
    for (int32_t c = threadIdx.x; c < cols; c += 256) lsum += expf(xr[c] - mx);
    float sum = block_reduce_sum(lsum);
    if (threadIdx.x == 0) o[r] = mx + logf(sum);
}

__global__ void k_lse_b(const float *x, const float *lse, const float *gy, float *gx, int32_t rows, int32_t cols) {
    int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx >= (int64_t)rows * cols) return;
    int32_t r = (int32_t)(idx / cols);
    gx[idx] = gy[r] * expf(x[idx] - lse[r]);
}

__global__ void k_ce_fused_fwd(
    const float *logits, const int32_t *targets,
    float *lse_out, float *loss_sum, int32_t *valid_cnt,
    int32_t rows, int32_t vocab, int32_t ignore_idx
) {
    int32_t r = blockIdx.x;
    if (r >= rows) return;
    int32_t t = targets[r];
    if (t == ignore_idx || t < 0 || t >= vocab) {
        if (threadIdx.x == 0) lse_out[r] = 0.0f;
        return;
    }
    const float *xr = logits + (int64_t)r * vocab;
    float lmx = -1.0e38f;
    for (int32_t c = threadIdx.x; c < vocab; c += 256) {
        if (xr[c] > lmx) lmx = xr[c];
    }
    float mx = block_reduce_max(lmx);
    float lsum = 0.0f;
    for (int32_t c = threadIdx.x; c < vocab; c += 256) {
        lsum += expf(xr[c] - mx);
    }
    float sum = block_reduce_sum(lsum);
    if (threadIdx.x == 0) {
        float lse = mx + logf(sum);
        lse_out[r] = lse;
        atomicAdd(loss_sum, lse - xr[t]);
        atomicAdd(valid_cnt, 1);
    }
}

__global__ void k_ce_fused_bwd(
    const float *logits, const float *lse, const int32_t *targets,
    float scale, float *gl, int32_t rows, int32_t vocab, int32_t ignore_idx
) {
    int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx >= (int64_t)rows * vocab) return;
    int32_t r = (int32_t)(idx / vocab), c = (int32_t)(idx % vocab), tgt = targets[r];
    if (tgt == ignore_idx || tgt < 0 || tgt >= vocab) {
        gl[idx] = 0.0f;
    } else {
        float p = expf(logits[idx] - lse[r]);
        gl[idx] = p * scale - ((c == tgt) ? scale : 0.0f);
    }
}

__global__ void k_emb_f(const float *tab, const int32_t *ids, float *o, int32_t n_ids, int32_t dim) {
    int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx < (int64_t)n_ids * dim) o[idx] = tab[(int64_t)ids[idx / dim] * dim + (idx % dim)];
}
__global__ void k_emb_b(const int32_t *ids, const float *gy, float *gtab, int32_t n_ids, int32_t vocab, int32_t dim) {
    int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx < (int64_t)n_ids * dim) {
        int32_t id = ids[idx / dim];
        if (id >= 0 && id < vocab) atomicAdd(&gtab[(int64_t)id * dim + (idx % dim)], gy[idx]);
    }
}
__global__ void k_rope(const float *in, float *out, int32_t batch, int32_t seq, int32_t heads, int32_t hd, float theta, int32_t bwd) {
    int32_t half = hd / 2; int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx >= (int64_t)batch * seq * heads * half) return;
    int32_t i = (int32_t)(idx % half); int64_t rem = idx / half;
    int32_t h = (int32_t)(rem % heads); rem /= heads; int32_t t = (int32_t)(rem % seq); int32_t b = (int32_t)(rem / seq);
    int64_t base = (((int64_t)b * seq + t) * heads + h) * hd;
    float ang = (float)t / powf(theta, (float)(2 * i) / (float)hd), cs = cosf(ang), sn = sinf(ang);
    float v0 = in[base + i], v1 = in[base + half + i];
    if (!bwd) { out[base + i] = v0 * cs - v1 * sn; out[base + half + i] = v0 * sn + v1 * cs; }
    else      { out[base + i] = v0 * cs + v1 * sn; out[base + half + i] = -v0 * sn + v1 * cs; }
}
__global__ void k_t2d(const float *x, float *o, int32_t r, int32_t c) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < (int64_t)r * c) o[(i % c) * r + (i / c)] = x[i];
}
__global__ void k_t0213(const float *x, float *o, int32_t d0, int32_t d1, int32_t d2, int32_t d3) {
    int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx >= (int64_t)d0 * d1 * d2 * d3) return;
    int32_t i3 = (int32_t)(idx % d3); int64_t rem = idx / d3;
    int32_t i2 = (int32_t)(rem % d2); rem /= d2;
    int32_t i1 = (int32_t)(rem % d1); int32_t i0 = (int32_t)(rem / d1);
    o[(((int64_t)i0 * d2 + i2) * d1 + i1) * d3 + i3] = x[idx];
}
__global__ void k_causal(float *s, int32_t bh, int32_t seq) {
    int64_t idx = blockIdx.x * 256LL + threadIdx.x;
    if (idx < (int64_t)bh * seq * seq) {
        if ((int32_t)(idx % seq) > (int32_t)((idx / seq) % seq)) s[idx] += -1.0e9f;
    }
}
__global__ void k_adamw(
    const float *p, const float *g, const float *m, const float *v,
    float *po, float *mo, float *vo, int64_t n,
    float lr, float b1, float b2, float eps, float wd, float bc1, float bc2
) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) {
        float gi = g[i];
        float mi = b1 * m[i] + (1.0f - b1) * gi;
        float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
        mo[i] = mi; vo[i] = vi;
        po[i] = p[i] * (1.0f - lr * wd) - lr * ((mi / bc1) / (sqrtf(vi / bc2) + eps));
    }
}

__global__ void k_adamw_multi(
    int32_t count,
    const float *const *ps, const float *const *gs,
    const float *const *ms, const float *const *vs,
    float *const *pos, float *const *mos, float *const *vos,
    const int64_t *numels,
    float lr, float b1, float b2, float eps, float wd, float bc1, float bc2
) {
    int32_t t = blockIdx.y;
    if (t >= count) return;
    int64_t n = numels[t];
    const float *p = ps[t], *g = gs[t], *m = ms[t], *v = vs[t];
    float *po = pos[t], *mo = mos[t], *vo = vos[t];
    for (int64_t i = blockIdx.x * 256LL + threadIdx.x; i < n; i += (int64_t)gridDim.x * 256LL) {
        float gi = g[i];
        float mi = b1 * m[i] + (1.0f - b1) * gi;
        float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
        mo[i] = mi; vo[i] = vi;
        po[i] = p[i] * (1.0f - lr * wd) - lr * ((mi / bc1) / (sqrtf(vi / bc2) + eps));
    }
}

__global__ void k_sum_sq_multi(
    int32_t count,
    const float *const *gs,
    const int64_t *numels,
    float *out_sum_sq
) {
    int32_t t = blockIdx.y;
    if (t >= count) return;
    int64_t n = numels[t];
    const float *g = gs[t];
    float acc = 0.0f;
    int64_t n4 = n >> 2;
    for (int64_t i4 = blockIdx.x * 256LL + threadIdx.x; i4 < n4; i4 += (int64_t)gridDim.x * 256LL) {
        float4 v = ((const float4 *)g)[i4];
        acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int64_t i = n4 << 2; i < n; i++) {
            float v = g[i];
            acc += v * v;
        }
    }
    float bs = block_reduce_sum(acc);
    if (threadIdx.x == 0 && bs != 0.0f) atomicAdd(out_sum_sq, bs);
}

__global__ void k_clip_scale_multi(
    int32_t count,
    const float *const *gs,
    float *const *gos,
    const int64_t *numels,
    const float *sum_sq_ptr,
    float max_norm
) {
    int32_t t = blockIdx.y;
    if (t >= count) return;
    float gn = sqrtf(*sum_sq_ptr);
    float s = (gn > max_norm && gn > 0.0f) ? (max_norm / (gn + 1.0e-6f)) : 1.0f;
    int64_t n = numels[t];
    const float *g = gs[t];
    float *go = gos[t];
    int64_t n4 = n >> 2;
    for (int64_t i4 = blockIdx.x * 256LL + threadIdx.x; i4 < n4; i4 += (int64_t)gridDim.x * 256LL) {
        float4 v = ((const float4 *)g)[i4];
        ((float4 *)go)[i4] = make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int64_t i = n4 << 2; i < n; i++) go[i] = g[i] * s;
    }
}

// ============================================================================
// Exported C ABI Wrappers for `src/cuda.sdr`
// ============================================================================

extern "C" {

void sdr_cu_fill(int32_t d, float *dst, int64_t n, float v) {
    cudaSetDevice(d);
    if (n > 0) k_fill<<<grid1d(n), 256>>>(dst, n, v);
}
void sdr_cu_copy(int32_t d, float *dst, const float *src, int64_t n) {
    sdr_cu_d2d(d, dst, src, n * (int64_t)sizeof(float));
}
void sdr_cu_copy_at(int32_t d, float *dst, int64_t dst_off, const float *src, int64_t src_off, int64_t n) {
    if (n > 0) sdr_cu_d2d(d, dst + dst_off, src + src_off, n * (int64_t)sizeof(float));
}
void sdr_cu_binop_same(int32_t d, int32_t op, const float *a, const float *b, float *o, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) k_binop_same<<<grid1d((n >> 2) + 1), 256>>>(op, a, b, o, n);
}
void sdr_cu_scale(int32_t d, const float *a, float s, float *o, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) k_scale<<<grid1d((n >> 2) + 1), 256>>>(a, s, o, n);
}
void sdr_cu_add_s(int32_t d, const float *a, float s, float *o, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) k_add_s<<<grid1d((n >> 2) + 1), 256>>>(a, s, o, n);
}
void sdr_cu_pow_f(int32_t d, const float *a, float p, float *o, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) k_pow_f<<<grid1d(n), 256>>>(a, p, o, n);
}
void sdr_cu_pow_b(int32_t d, const float *a, const float *gy, float p, float *gx, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) k_pow_b<<<grid1d(n), 256>>>(a, gy, p, gx, n);
}
void sdr_cu_clamp_f(int32_t d, const float *a, float lo, float hi, float *o, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) k_clamp_f<<<grid1d(n), 256>>>(a, lo, hi, o, n);
}
void sdr_cu_clamp_b(int32_t d, const float *a, const float *gy, float lo, float hi, float *gx, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) k_clamp_b<<<grid1d(n), 256>>>(a, gy, lo, hi, gx, n);
}
void sdr_cu_lrelu_f(int32_t d, const float *a, float s, float *o, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) k_lrelu_f<<<grid1d(n), 256>>>(a, s, o, n);
}
void sdr_cu_lrelu_b(int32_t d, const float *a, const float *gy, float s, float *gx, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) k_lrelu_b<<<grid1d(n), 256>>>(a, gy, s, gx, n);
}
void sdr_cu_axpy(int32_t d, float a, const float *x, float *y, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) k_axpy<<<grid1d((n >> 2) + 1), 256>>>(a, x, y, n);
}

void sdr_cu_bcast_binop(int32_t d, int32_t op, int32_t ndim, int64_t total, const int32_t *sh, const int32_t *sa, const int32_t *sb, const float *a, const float *b, float *o) {
    if (total <= 0 || ndim <= 0 || ndim > 16) return;
    BcastMeta m = {{0}, {0}, {0}};
    for (int32_t i = 0; i < ndim; i++) { m.sh[i] = sh[i]; m.sa[i] = sa[i]; m.sb[i] = sb[i]; }
    cudaSetDevice(d);
    k_bcast_binop<<<grid1d(total), 256>>>(op, ndim, total, m, a, b, o);
}
void sdr_cu_bcast_reduce_sum(int32_t d, int32_t ndim, int64_t src_total, int64_t dst_total, const int32_t *sh, const int32_t *sd, const float *src, float *dst) {
    if (ndim <= 0 || ndim > 16) return;
    BcastMeta m = {{0}, {0}, {0}};
    for (int32_t i = 0; i < ndim; i++) { m.sh[i] = sh[i]; m.sa[i] = sd[i]; }
    cudaSetDevice(d);
    if (dst_total > 0) cudaMemsetAsync(dst, 0, (size_t)dst_total * sizeof(float), 0);
    if (src_total > 0) k_bcast_reduce_sum<<<grid1d(src_total), 256>>>(ndim, src_total, m, src, dst);
}
void sdr_cu_unary_f(int32_t d, int32_t op, const float *x, float *o, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) k_unary_fwd<<<grid1d(n), 256>>>(op, x, o, n);
}
void sdr_cu_unary_b(int32_t d, int32_t op, const float *x, const float *y, const float *gy, float *gx, int64_t n) {
    cudaSetDevice(d);
    if (n > 0) k_unary_bwd<<<grid1d(n), 256>>>(op, x, y, gy, gx, n);
}
void sdr_cu_slice_f(int32_t d, const float *x, float *o, int32_t out0, int32_t id, int32_t in0, int32_t st, int32_t len) {
    cudaSetDevice(d);
    int64_t tot = (int64_t)out0 * len * in0;
    if (tot > 0) k_slice_f<<<grid1d(tot), 256>>>(x, o, out0, id, in0, st, len);
}
void sdr_cu_slice_b(int32_t d, const float *gy, float *gx, int32_t out0, int32_t id, int32_t in0, int32_t st, int32_t len) {
    cudaSetDevice(d);
    cudaMemsetAsync(gx, 0, (size_t)((int64_t)out0 * id * in0) * sizeof(float), 0);
    int64_t tot = (int64_t)out0 * len * in0;
    if (tot > 0) k_slice_b<<<grid1d(tot), 256>>>(gy, gx, out0, id, in0, st, len);
}
void sdr_cu_sum_ax(int32_t d, const float *x, float *o, int32_t out0, int32_t dim, int32_t in0) {
    cudaSetDevice(d);
    int64_t tot = (int64_t)out0 * in0;
    if (tot > 0) k_sum_axis<<<grid1d(tot), 256>>>(x, o, out0, dim, in0);
}
void sdr_cu_max_ax(int32_t d, const float *x, float *o, int32_t out0, int32_t dim, int32_t in0) {
    cudaSetDevice(d);
    int64_t tot = (int64_t)out0 * in0;
    if (tot > 0 && dim > 0) k_max_axis<<<grid1d(tot), 256>>>(x, o, out0, dim, in0);
}
void sdr_cu_max_ax_b(int32_t d, const float *x, const float *gy, float *gx, int32_t out0, int32_t dim, int32_t in0) {
    cudaSetDevice(d);
    int64_t in_tot = (int64_t)out0 * dim * in0;
    if (in_tot > 0) cudaMemsetAsync(gx, 0, (size_t)in_tot * sizeof(float), 0);
    int64_t tot = (int64_t)out0 * in0;
    if (tot > 0 && dim > 0) k_max_axis_bwd<<<grid1d(tot), 256>>>(x, gy, gx, out0, dim, in0);
}

static float *g_reduce_buf[16] = {NULL};
static int32_t *g_valid_buf[16] = {NULL};

static int32_t ensure_scratch(int32_t d) {
    int32_t slot = valid_dev_slot(d);
    if (slot < 0) {
        fprintf(stderr, "[tensor.cuda] FATAL: invalid CUDA device id %d in ensure_scratch\n", d);
        exit(1);
    }
    cudaError_t set_err = cudaSetDevice(slot);
    if (set_err != cudaSuccess) cuda_fatal("cudaSetDevice", slot, set_err);
    if (!g_reduce_buf[slot]) {
        cudaError_t err = cudaMalloc(&g_reduce_buf[slot], sizeof(float));
        if (err != cudaSuccess || !g_reduce_buf[slot]) cuda_fatal("cudaMalloc(reduce_buf)", slot, err);
    }
    if (!g_valid_buf[slot]) {
        cudaError_t err = cudaMalloc(&g_valid_buf[slot], sizeof(int32_t));
        if (err != cudaSuccess || !g_valid_buf[slot]) cuda_fatal("cudaMalloc(valid_buf)", slot, err);
    }
    return slot;
}

double sdr_cu_sum_all(int32_t d, const float *x, int64_t n) {
    if (n <= 0) return 0.0;
    int32_t slot = ensure_scratch(d);
    cudaError_t err = cudaMemsetAsync(g_reduce_buf[slot], 0, sizeof(float), 0);
    if (err != cudaSuccess) cuda_fatal("cudaMemsetAsync(sum_all)", slot, err);
    int blocks = (int)((n + 255) / 256);
    if (blocks > 1024) blocks = 1024;
    k_reduce_sum_all<<<blocks, 256>>>(x, g_reduce_buf[slot], n, 0);
    float res = 0.0f;
    err = cudaMemcpy(&res, g_reduce_buf[slot], sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) cuda_fatal("cudaMemcpy(sum_all)", slot, err);
    return (double)res;
}

double sdr_cu_sum_sq(int32_t d, const float *x, int64_t n) {
    if (n <= 0) return 0.0;
    int32_t slot = ensure_scratch(d);
    cudaError_t err = cudaMemsetAsync(g_reduce_buf[slot], 0, sizeof(float), 0);
    if (err != cudaSuccess) cuda_fatal("cudaMemsetAsync(sum_sq)", slot, err);
    int blocks = (int)((n + 255) / 256);
    if (blocks > 1024) blocks = 1024;
    k_reduce_sum_all<<<blocks, 256>>>(x, g_reduce_buf[slot], n, 1);
    float res = 0.0f;
    err = cudaMemcpy(&res, g_reduce_buf[slot], sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) cuda_fatal("cudaMemcpy(sum_sq)", slot, err);
    return (double)res;
}

void sdr_cu_rms_f(int32_t d, const float *x, const float *w, float *o, int32_t r, int32_t dim, float eps) {
    cudaSetDevice(d);
    if (r > 0) k_rms_f<<<r, 256>>>(x, w, o, r, dim, eps);
}
void sdr_cu_rms_b(int32_t d, const float *x, const float *w, const float *gy, float *gx, float *gw, int32_t r, int32_t dim, float eps) {
    cudaSetDevice(d);
    cudaMemsetAsync(gw, 0, (size_t)dim * sizeof(float), 0);
    if (r > 0) k_rms_b<<<r, 256>>>(x, w, gy, gx, gw, r, dim, eps);
}
void sdr_cu_ln_f(int32_t d, const float *x, const float *w, const float *b, float *o, int32_t r, int32_t dim, float eps) {
    cudaSetDevice(d);
    if (r > 0) k_ln_f<<<r, 256>>>(x, w, b, o, r, dim, eps);
}
void sdr_cu_ln_b(int32_t d, const float *x, const float *w, const float *gy, float *gx, float *gw, float *gb, int32_t r, int32_t dim, float eps) {
    cudaSetDevice(d);
    cudaMemsetAsync(gw, 0, (size_t)dim * sizeof(float), 0);
    if (gb) cudaMemsetAsync(gb, 0, (size_t)dim * sizeof(float), 0);
    if (r > 0) k_ln_b<<<r, 256>>>(x, w, gy, gx, gw, gb, r, dim, eps);
}
void sdr_cu_l2_f(int32_t d, const float *x, float *o, int32_t r, int32_t dim, float eps) {
    cudaSetDevice(d);
    if (r > 0) k_l2_f<<<r, 256>>>(x, o, r, dim, eps);
}
void sdr_cu_l2_b(int32_t d, const float *x, const float *gy, float *gx, int32_t r, int32_t dim, float eps) {
    cudaSetDevice(d);
    if (r > 0) k_l2_b<<<r, 256>>>(x, gy, gx, r, dim, eps);
}
void sdr_cu_sm_f(int32_t d, const float *x, float *o, int32_t r, int32_t c) {
    cudaSetDevice(d);
    if (r > 0) k_sm_f<<<r, 256>>>(x, o, r, c);
}
void sdr_cu_sm_b(int32_t d, const float *y, const float *gy, float *gx, int32_t r, int32_t c) {
    cudaSetDevice(d);
    if (r > 0) k_sm_b<<<r, 256>>>(y, gy, gx, r, c);
}
void sdr_cu_lse_f(int32_t d, const float *x, float *o, int32_t r, int32_t c) {
    cudaSetDevice(d);
    if (r > 0) k_lse_f<<<r, 256>>>(x, o, r, c);
}
void sdr_cu_lse_b(int32_t d, const float *x, const float *lse, const float *gy, float *gx, int32_t r, int32_t c) {
    cudaSetDevice(d);
    int64_t tot = (int64_t)r * c;
    if (tot > 0) k_lse_b<<<grid1d(tot), 256>>>(x, lse, gy, gx, r, c);
}

double sdr_cu_ce_f(int32_t d, const float *logits, const int32_t *targets, float *lse_out, int32_t *valid_out, int32_t rows, int32_t vocab, int32_t ignore_idx) {
    if (rows <= 0) {
        if (valid_out) *valid_out = 0;
        return 0.0;
    }
    int32_t slot = ensure_scratch(d);
    cudaError_t err = cudaMemsetAsync(g_reduce_buf[slot], 0, sizeof(float), 0);
    if (err != cudaSuccess) cuda_fatal("cudaMemsetAsync(ce_loss)", slot, err);
    err = cudaMemsetAsync(g_valid_buf[slot], 0, sizeof(int32_t), 0);
    if (err != cudaSuccess) cuda_fatal("cudaMemsetAsync(ce_valid)", slot, err);
    k_ce_fused_fwd<<<rows, 256>>>(logits, targets, lse_out, g_reduce_buf[slot], g_valid_buf[slot], rows, vocab, ignore_idx);
    float loss_sum = 0.0f;
    int32_t valid = 0;
    err = cudaMemcpy(&loss_sum, g_reduce_buf[slot], sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) cuda_fatal("cudaMemcpy(ce_loss)", slot, err);
    err = cudaMemcpy(&valid, g_valid_buf[slot], sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) cuda_fatal("cudaMemcpy(ce_valid)", slot, err);
    if (valid_out) *valid_out = valid;
    return valid > 0 ? (double)loss_sum / (double)valid : 0.0;
}

void sdr_cu_ce_b(int32_t d, const float *logits, const float *lse, const int32_t *targets, float g_loss, float *gl, int32_t rows, int32_t vocab, int32_t ignore_idx, int32_t valid) {
    if (rows <= 0) return;
    cudaSetDevice(d);
    if (valid <= 0) {
        cudaMemsetAsync(gl, 0, (size_t)((int64_t)rows * vocab) * sizeof(float), 0);
        return;
    }
    k_ce_fused_bwd<<<grid1d((int64_t)rows * vocab), 256>>>(logits, lse, targets, g_loss / (float)valid, gl, rows, vocab, ignore_idx);
}

void sdr_cu_emb_f(int32_t d, const float *tab, const int32_t *ids, float *o, int32_t n, int32_t dim) {
    cudaSetDevice(d);
    int64_t tot = (int64_t)n * dim;
    if (tot > 0) k_emb_f<<<grid1d(tot), 256>>>(tab, ids, o, n, dim);
}
void sdr_cu_emb_b(int32_t d, const int32_t *ids, const float *gy, float *gtab, int32_t n, int32_t v, int32_t dim) {
    cudaSetDevice(d);
    cudaMemsetAsync(gtab, 0, (size_t)((int64_t)v * dim) * sizeof(float), 0);
    int64_t tot = (int64_t)n * dim;
    if (tot > 0) k_emb_b<<<grid1d(tot), 256>>>(ids, gy, gtab, n, v, dim);
}
void sdr_cu_rope_f(int32_t d, const float *x, float *o, int32_t b, int32_t s, int32_t h, int32_t hd, float th) {
    cudaSetDevice(d);
    int64_t tot = (int64_t)b * s * h * (hd / 2);
    if (tot > 0) k_rope<<<grid1d(tot), 256>>>(x, o, b, s, h, hd, th, 0);
}
void sdr_cu_rope_b(int32_t d, const float *gy, float *gx, int32_t b, int32_t s, int32_t h, int32_t hd, float th) {
    cudaSetDevice(d);
    int64_t tot = (int64_t)b * s * h * (hd / 2);
    if (tot > 0) k_rope<<<grid1d(tot), 256>>>(gy, gx, b, s, h, hd, th, 1);
}
void sdr_cu_t2d(int32_t d, const float *x, float *o, int32_t r, int32_t c) {
    cudaSetDevice(d);
    int64_t tot = (int64_t)r * c;
    if (tot > 0) k_t2d<<<grid1d(tot), 256>>>(x, o, r, c);
}
void sdr_cu_t0213(int32_t d, const float *x, float *o, int32_t d0, int32_t d1, int32_t d2, int32_t d3) {
    cudaSetDevice(d);
    int64_t tot = (int64_t)d0 * d1 * d2 * d3;
    if (tot > 0) k_t0213<<<grid1d(tot), 256>>>(x, o, d0, d1, d2, d3);
}
void sdr_cu_causal(int32_t d, float *s, int32_t bh, int32_t seq) {
    cudaSetDevice(d);
    int64_t tot = (int64_t)bh * seq * seq;
    if (tot > 0) k_causal<<<grid1d(tot), 256>>>(s, bh, seq);
}

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void sdr_cu_randn(int32_t d, float *dst, int64_t n, int64_t seed, float std) {
    if (n <= 0) return;
    float *h = (float *)malloc((size_t)n * sizeof(float));
    if (!h) return;
    uint64_t st = (uint64_t)seed ^ 0x517cc1b727220a95ULL;
    for (int64_t i = 0; i < n; i += 2) {
        double u1 = ((double)(splitmix64(&st) >> 11) + 0.5) / 9007199254740992.0;
        double u2 = ((double)(splitmix64(&st) >> 11) + 0.5) / 9007199254740992.0;
        if (u1 < 1e-12) u1 = 1e-12;
        double mag = sqrt(-2.0 * log(u1)) * (double)std;
        double ang = 6.283185307179586 * u2;
        h[i] = (float)(mag * cos(ang));
        if (i + 1 < n) h[i + 1] = (float)(mag * sin(ang));
    }
    sdr_cu_h2d(d, dst, h, n * (int64_t)sizeof(float));
    free(h);
}

void sdr_cu_adamw(
    int32_t d, const float *p, const float *g, const float *m, const float *v,
    float *po, float *mo, float *vo, int64_t n,
    float lr, float b1, float b2, float eps, float wd, float bc1, float bc2
) {
    cudaSetDevice(d);
    if (n > 0) k_adamw<<<grid1d(n), 256>>>(p, g, m, v, po, mo, vo, n, lr, b1, b2, eps, wd, bc1, bc2);
}

static void *g_adamw_meta_buf[16] = {NULL};
static size_t g_adamw_meta_cap[16] = {0};

typedef struct {
    const float *p, *g, *m, *v;
    float *po, *mo, *vo;
    int64_t n;
} AdamwItem;

static AdamwItem *g_adamw_items = NULL;
static int32_t g_adamw_count = 0;
static int32_t g_adamw_cap = 0;

void sdr_cu_adamw_batch_reset(void) {
    g_adamw_count = 0;
}

void sdr_cu_adamw_batch_push(
    const float *p, const float *g, const float *m, const float *v,
    float *po, float *mo, float *vo, int64_t n
) {
    if (n <= 0) return;
    if (g_adamw_count >= g_adamw_cap) {
        int32_t new_cap = g_adamw_cap > 0 ? g_adamw_cap * 2 : 128;
        AdamwItem *nb = (AdamwItem *)realloc(g_adamw_items, (size_t)new_cap * sizeof(AdamwItem));
        if (!nb) return;
        g_adamw_items = nb;
        g_adamw_cap = new_cap;
    }
    AdamwItem *it = &g_adamw_items[g_adamw_count++];
    it->p = p; it->g = g; it->m = m; it->v = v;
    it->po = po; it->mo = mo; it->vo = vo; it->n = n;
}

void sdr_cu_adamw_batch_run(
    int32_t d, float lr, float b1, float b2, float eps, float wd, float bc1, float bc2
) {
    int32_t count = g_adamw_count;
    g_adamw_count = 0;
    if (count <= 0) return;
    int32_t slot = valid_dev_slot(d);
    if (slot < 0) {
        fprintf(stderr, "[tensor.cuda] FATAL: invalid CUDA device id %d in adamw_batch_run\n", d);
        exit(1);
    }
    cudaError_t set_err = cudaSetDevice(slot);
    if (set_err != cudaSuccess) cuda_fatal("cudaSetDevice", slot, set_err);
    if (count == 1) {
        AdamwItem *it = &g_adamw_items[0];
        k_adamw<<<grid1d(it->n), 256>>>(it->p, it->g, it->m, it->v, it->po, it->mo, it->vo, it->n, lr, b1, b2, eps, wd, bc1, bc2);
        return;
    }
    int64_t max_n = 0;
    for (int32_t i = 0; i < count; i++) {
        if (g_adamw_items[i].n > max_n) max_n = g_adamw_items[i].n;
    }
    if (max_n <= 0) return;
    size_t chunk = (size_t)count * sizeof(void *);
    size_t need = 8 * chunk;
    void *host_pack = malloc(need);
    if (!host_pack) {
        for (int32_t i = 0; i < count; i++) {
            AdamwItem *it = &g_adamw_items[i];
            k_adamw<<<grid1d(it->n), 256>>>(it->p, it->g, it->m, it->v, it->po, it->mo, it->vo, it->n, lr, b1, b2, eps, wd, bc1, bc2);
        }
        return;
    }
    if (need > g_adamw_meta_cap[slot]) {
        if (g_adamw_meta_buf[slot]) cudaFree(g_adamw_meta_buf[slot]);
        if (cudaMalloc(&g_adamw_meta_buf[slot], need) != cudaSuccess) {
            g_adamw_meta_buf[slot] = NULL;
            g_adamw_meta_cap[slot] = 0;
            free(host_pack);
            for (int32_t i = 0; i < count; i++) {
                AdamwItem *it = &g_adamw_items[i];
                k_adamw<<<grid1d(it->n), 256>>>(it->p, it->g, it->m, it->v, it->po, it->mo, it->vo, it->n, lr, b1, b2, eps, wd, bc1, bc2);
            }
            return;
        }
        g_adamw_meta_cap[slot] = need;
    }
    char *hb = (char *)host_pack;
    const float **hps = (const float **)(hb + 0 * chunk);
    const float **hgs = (const float **)(hb + 1 * chunk);
    const float **hms = (const float **)(hb + 2 * chunk);
    const float **hvs = (const float **)(hb + 3 * chunk);
    float **hpos = (float **)(hb + 4 * chunk);
    float **hmos = (float **)(hb + 5 * chunk);
    float **hvos = (float **)(hb + 6 * chunk);
    int64_t *hnum = (int64_t *)(hb + 7 * chunk);
    for (int32_t i = 0; i < count; i++) {
        hps[i] = g_adamw_items[i].p;
        hgs[i] = g_adamw_items[i].g;
        hms[i] = g_adamw_items[i].m;
        hvs[i] = g_adamw_items[i].v;
        hpos[i] = g_adamw_items[i].po;
        hmos[i] = g_adamw_items[i].mo;
        hvos[i] = g_adamw_items[i].vo;
        hnum[i] = g_adamw_items[i].n;
    }
    cudaMemcpy(g_adamw_meta_buf[slot], host_pack, need, cudaMemcpyHostToDevice);
    free(host_pack);
    char *db = (char *)g_adamw_meta_buf[slot];
    const float **d_ps = (const float **)(db + 0 * chunk);
    const float **d_gs = (const float **)(db + 1 * chunk);
    const float **d_ms = (const float **)(db + 2 * chunk);
    const float **d_vs = (const float **)(db + 3 * chunk);
    float **d_pos = (float **)(db + 4 * chunk);
    float **d_mos = (float **)(db + 5 * chunk);
    float **d_vos = (float **)(db + 6 * chunk);
    int64_t *d_numels = (int64_t *)(db + 7 * chunk);
    int bx = grid1d(max_n);
    if (bx > 4096) bx = 4096;
    int32_t off = 0;
    while (off < count) {
        int32_t batch = count - off;
        if (batch > 65535) batch = 65535;
        dim3 grid((unsigned int)bx, (unsigned int)batch);
        k_adamw_multi<<<grid, 256>>>(
            batch, d_ps + off, d_gs + off, d_ms + off, d_vs + off,
            d_pos + off, d_mos + off, d_vos + off, d_numels + off,
            lr, b1, b2, eps, wd, bc1, bc2
        );
        off += batch;
    }
}

// ============================================================================
// Runtime NVRTC JIT Compilation & Kernel Launch (zero extra link dependencies)
// ============================================================================

typedef void *SdrNvrtcProg;
typedef int (*FnNvrtcCreate)(SdrNvrtcProg *, const char *, const char *, int, const char *const *, const char *const *);
typedef int (*FnNvrtcCompile)(SdrNvrtcProg, int, const char *const *);
typedef int (*FnNvrtcGetPtxSize)(SdrNvrtcProg, size_t *);
typedef int (*FnNvrtcGetPtx)(SdrNvrtcProg, char *);
typedef int (*FnNvrtcDestroy)(SdrNvrtcProg *);
typedef int (*FnCuModLoadData)(void **, const void *);
typedef int (*FnCuModUnload)(void *);
typedef int (*FnCuModGetFn)(void **, void *, const char *);
typedef int (*FnCuLaunch)(void *, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, void *, void **, void **);

static int g_jit_ready = 0;
static FnNvrtcCreate p_nvrtcCreate = NULL;
static FnNvrtcCompile p_nvrtcCompile = NULL;
static FnNvrtcGetPtxSize p_nvrtcGetPtxSize = NULL;
static FnNvrtcGetPtx p_nvrtcGetPtx = NULL;
static FnNvrtcDestroy p_nvrtcDestroy = NULL;
static FnCuModLoadData p_cuModLoadData = NULL;
static FnCuModUnload p_cuModUnload = NULL;
static FnCuModGetFn p_cuModGetFn = NULL;
static FnCuLaunch p_cuLaunch = NULL;

typedef struct { int32_t dev_id; void *mod; } JitOwnedMod;
static JitOwnedMod *g_jit_mods = NULL;
static int32_t g_jit_mod_count = 0;
static int32_t g_jit_mod_cap = 0;

static void track_jit_mod(int32_t dev_id, void *mod) {
    if (!mod) return;
    if (g_jit_mod_count >= g_jit_mod_cap) {
        int32_t nc = g_jit_mod_cap > 0 ? g_jit_mod_cap * 2 : 64;
        JitOwnedMod *nb = (JitOwnedMod *)realloc(g_jit_mods, (size_t)nc * sizeof(JitOwnedMod));
        if (!nb) return;
        g_jit_mods = nb;
        g_jit_mod_cap = nc;
    }
    g_jit_mods[g_jit_mod_count].dev_id = dev_id;
    g_jit_mods[g_jit_mod_count].mod = mod;
    g_jit_mod_count++;
}

static pthread_once_t g_jit_once = PTHREAD_ONCE_INIT;

static void init_nvrtc_once(void) {
    const char *nvrtc_names[] = {"libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2", NULL};
    void *h_nvrtc = NULL;
    for (int i = 0; nvrtc_names[i] && !h_nvrtc; i++) {
        h_nvrtc = dlopen(nvrtc_names[i], RTLD_LAZY | RTLD_LOCAL);
    }
    void *h_cuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h_nvrtc || !h_cuda) return;
    p_nvrtcCreate = (FnNvrtcCreate)dlsym(h_nvrtc, "nvrtcCreateProgram");
    p_nvrtcCompile = (FnNvrtcCompile)dlsym(h_nvrtc, "nvrtcCompileProgram");
    p_nvrtcGetPtxSize = (FnNvrtcGetPtxSize)dlsym(h_nvrtc, "nvrtcGetPTXSize");
    p_nvrtcGetPtx = (FnNvrtcGetPtx)dlsym(h_nvrtc, "nvrtcGetPTX");
    p_nvrtcDestroy = (FnNvrtcDestroy)dlsym(h_nvrtc, "nvrtcDestroyProgram");
    p_cuModLoadData = (FnCuModLoadData)dlsym(h_cuda, "cuModuleLoadData");
    p_cuModUnload = (FnCuModUnload)dlsym(h_cuda, "cuModuleUnload");
    p_cuModGetFn = (FnCuModGetFn)dlsym(h_cuda, "cuModuleGetFunction");
    p_cuLaunch = (FnCuLaunch)dlsym(h_cuda, "cuLaunchKernel");
    if (p_nvrtcCreate && p_nvrtcCompile && p_nvrtcGetPtxSize && p_nvrtcGetPtx && p_nvrtcDestroy &&
        p_cuModLoadData && p_cuModGetFn && p_cuLaunch) {
        g_jit_ready = 1;
    }
}

static int ensure_nvrtc_loaded(void) {
    pthread_once(&g_jit_once, init_nvrtc_once);
    return g_jit_ready;
}

int32_t sdr_cu_jit_available(void) {
    return ensure_nvrtc_loaded() ? 1 : 0;
}

void *sdr_cu_jit_compile(int32_t dev_id, const char *src, const char *fn_name) {
    int32_t slot = valid_dev_slot(dev_id);
    if (slot < 0 || !ensure_nvrtc_loaded() || !src || !fn_name) return NULL;
    if (cudaSetDevice(slot) != cudaSuccess) return NULL;
    cudaFree(0);
    SdrNvrtcProg prog = NULL;
    if (p_nvrtcCreate(&prog, src, "jit.cu", 0, NULL, NULL) != 0) return NULL;
    if (p_nvrtcCompile(prog, 0, NULL) != 0) {
        p_nvrtcDestroy(&prog);
        return NULL;
    }
    size_t ptx_sz = 0;
    if (p_nvrtcGetPtxSize(prog, &ptx_sz) != 0 || ptx_sz == 0) {
        p_nvrtcDestroy(&prog);
        return NULL;
    }
    char *ptx = (char *)malloc(ptx_sz);
    if (!ptx) {
        p_nvrtcDestroy(&prog);
        return NULL;
    }
    if (p_nvrtcGetPtx(prog, ptx) != 0) {
        free(ptx);
        p_nvrtcDestroy(&prog);
        return NULL;
    }
    p_nvrtcDestroy(&prog);
    void *mod = NULL;
    void *fn = NULL;
    int rc = p_cuModLoadData(&mod, ptx);
    free(ptx);
    if (rc != 0 || !mod) return NULL;
    if (p_cuModGetFn(&fn, mod, fn_name) != 0) {
        if (p_cuModUnload) p_cuModUnload(mod);
        return NULL;
    }
    track_jit_mod(dev_id, mod);
    return fn;
}

void sdr_cu_jit_clear_cache(void) {
    for (int32_t i = 0; i < g_jit_mod_count; i++) {
        cudaSetDevice(g_jit_mods[i].dev_id);
        cudaDeviceSynchronize();
        if (p_cuModUnload && g_jit_mods[i].mod) p_cuModUnload(g_jit_mods[i].mod);
    }
    g_jit_mod_count = 0;
}

static const void *g_jit_ins[16];
static int32_t g_jit_n_in = 0;
static float *g_jit_scs = NULL;
static int32_t g_jit_n_sc = 0;
static int32_t g_jit_sc_host_cap = 0;
static float *g_jit_sc_dev[16] = {NULL};
static int32_t g_jit_sc_cap[16] = {0};

void sdr_cu_jit_launch_reset(void) {
    g_jit_n_in = 0;
    g_jit_n_sc = 0;
}

void sdr_cu_jit_launch_push_in(const void *ptr) {
    if (g_jit_n_in < 16) g_jit_ins[g_jit_n_in++] = ptr;
}

void sdr_cu_jit_launch_push_sc(float v) {
    if (g_jit_n_sc >= g_jit_sc_host_cap) {
        int32_t nc = g_jit_sc_host_cap > 0 ? g_jit_sc_host_cap * 2 : 64;
        float *nb = (float *)realloc(g_jit_scs, (size_t)nc * sizeof(float));
        if (!nb) return;
        g_jit_scs = nb;
        g_jit_sc_host_cap = nc;
    }
    g_jit_scs[g_jit_n_sc++] = v;
}

int32_t sdr_cu_jit_launch_run(int32_t dev_id, void *fn, void *out_ptr, int32_t n) {
    if (!fn || n <= 0 || !p_cuLaunch) return 0;
    int32_t slot = valid_dev_slot(dev_id);
    if (slot < 0) return 0;
    if (cudaSetDevice(slot) != cudaSuccess) return 0;
    int32_t sc_cnt = g_jit_n_sc > 0 ? g_jit_n_sc : 1;
    if (sc_cnt > g_jit_sc_cap[slot]) {
        if (g_jit_sc_dev[slot]) cudaFree(g_jit_sc_dev[slot]);
        if (cudaMalloc(&g_jit_sc_dev[slot], (size_t)sc_cnt * sizeof(float)) != cudaSuccess) {
            g_jit_sc_dev[slot] = NULL;
            g_jit_sc_cap[slot] = 0;
            return 0;
        }
        g_jit_sc_cap[slot] = sc_cnt;
    }
    if (g_jit_n_sc > 0) {
        if (cudaMemcpyAsync(g_jit_sc_dev[slot], g_jit_scs, (size_t)g_jit_n_sc * sizeof(float), cudaMemcpyHostToDevice, 0) != cudaSuccess) {
            return 0;
        }
    }
    void *args[20];
    int32_t k = 0;
    for (int32_t i = 0; i < g_jit_n_in; i++) args[k++] = (void *)&g_jit_ins[i];
    args[k++] = (void *)&out_ptr;
    args[k++] = (void *)&g_jit_sc_dev[slot];
    args[k++] = (void *)&n;
    int rc = p_cuLaunch(fn, (unsigned int)grid1d(n), 1, 1, 256, 1, 1, 0, NULL, args, NULL);
    return rc == 0 ? 1 : 0;
}

// ============================================================================
// Zero-Sync Multi-Tensor Grad Norm Clipping
// ============================================================================

typedef struct {
    const float *g;
    float *go;
    int64_t n;
} GradClipItem;

static GradClipItem *g_clip_items = NULL;
static int32_t g_clip_count = 0;
static int32_t g_clip_cap = 0;
static void *g_clip_meta_buf[16] = {NULL};
static size_t g_clip_meta_cap[16] = {0};

void sdr_cu_gradclip_batch_reset(void) {
    g_clip_count = 0;
}

void sdr_cu_gradclip_batch_push(const float *g, float *go, int64_t n) {
    if (n <= 0) return;
    if (g_clip_count >= g_clip_cap) {
        int32_t nc = g_clip_cap > 0 ? g_clip_cap * 2 : 128;
        GradClipItem *nb = (GradClipItem *)realloc(g_clip_items, (size_t)nc * sizeof(GradClipItem));
        if (!nb) return;
        g_clip_items = nb;
        g_clip_cap = nc;
    }
    GradClipItem *it = &g_clip_items[g_clip_count++];
    it->g = g; it->go = go; it->n = n;
}

void sdr_cu_gradclip_batch_run(int32_t d, float max_norm) {
    int32_t count = g_clip_count;
    g_clip_count = 0;
    if (count <= 0) return;
    int32_t slot = ensure_scratch(d);
    if (!g_reduce_buf[slot]) return;
    int64_t max_n = 0;
    for (int32_t i = 0; i < count; i++) {
        if (g_clip_items[i].n > max_n) max_n = g_clip_items[i].n;
    }
    if (max_n <= 0) return;
    size_t chunk = (size_t)count * sizeof(void *);
    size_t need = 3 * chunk;
    void *host_pack = malloc(need);
    if (!host_pack) return;
    if (need > g_clip_meta_cap[slot]) {
        if (g_clip_meta_buf[slot]) cudaFree(g_clip_meta_buf[slot]);
        if (cudaMalloc(&g_clip_meta_buf[slot], need) != cudaSuccess) {
            g_clip_meta_buf[slot] = NULL;
            g_clip_meta_cap[slot] = 0;
            free(host_pack);
            return;
        }
        g_clip_meta_cap[slot] = need;
    }
    char *hb = (char *)host_pack;
    const float **hgs = (const float **)(hb + 0 * chunk);
    float **hgos = (float **)(hb + 1 * chunk);
    int64_t *hnum = (int64_t *)(hb + 2 * chunk);
    for (int32_t i = 0; i < count; i++) {
        hgs[i] = g_clip_items[i].g;
        hgos[i] = g_clip_items[i].go;
        hnum[i] = g_clip_items[i].n;
    }
    cudaMemcpy(g_clip_meta_buf[slot], host_pack, need, cudaMemcpyHostToDevice);
    free(host_pack);
    char *db = (char *)g_clip_meta_buf[slot];
    const float **d_gs = (const float **)(db + 0 * chunk);
    float **d_gos = (float **)(db + 1 * chunk);
    int64_t *d_num = (int64_t *)(db + 2 * chunk);
    cudaMemsetAsync(g_reduce_buf[slot], 0, sizeof(float), 0);
    int bx = grid1d((max_n >> 2) + 1);
    if (bx > 1024) bx = 1024;
    int32_t off = 0;
    while (off < count) {
        int32_t batch = count - off;
        if (batch > 65535) batch = 65535;
        dim3 grid((unsigned int)bx, (unsigned int)batch);
        k_sum_sq_multi<<<grid, 256>>>(batch, d_gs + off, d_num + off, g_reduce_buf[slot]);
        off += batch;
    }
    off = 0;
    while (off < count) {
        int32_t batch = count - off;
        if (batch > 65535) batch = 65535;
        dim3 grid((unsigned int)bx, (unsigned int)batch);
        k_clip_scale_multi<<<grid, 256>>>(batch, d_gs + off, d_gos + off, d_num + off, g_reduce_buf[slot], max_norm);
        off += batch;
    }
}

} // extern "C"

// ============================================================================
// Native BF16 & FP8 (E4M3) Weight Storage + Tensor Core GEMM (SM80+ / SM89+)
// ============================================================================

static pthread_mutex_t g_lowp_mutex = PTHREAD_MUTEX_INITIALIZER;
static int32_t g_compute_cap[16] = {0};
static void *g_bf16_act_scratch[16] = {NULL};
static size_t g_bf16_act_cap[16] = {0};
static void *g_fp8_act_scratch[16] = {NULL};
static size_t g_fp8_act_cap[16] = {0};
static void *g_dequant_bf16_scratch[16] = {NULL};
static size_t g_dequant_bf16_cap[16] = {0};
static void *g_dequant_f32_scratch[16] = {NULL};
static size_t g_dequant_f32_cap[16] = {0};
static uint32_t *g_fp8_meta_buf[16] = {NULL}; // [0]: amax_u32, [1]: scale_x_f32
static int32_t g_fp8_last_used_native[16] = {0};

static int32_t set_dev_checked(int32_t slot) {
    return (slot >= 0 && slot < 16 && cudaSetDevice(slot) == cudaSuccess) ? 1 : 0;
}

static int32_t launch_ok(void) {
    return cudaGetLastError() == cudaSuccess ? 1 : 0;
}

static int32_t get_compute_cap(int32_t dev_id) {
    int32_t slot = valid_dev_slot(dev_id);
    if (slot < 0) return 0;
    if (g_compute_cap[slot] == 0) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, slot) == cudaSuccess) {
            g_compute_cap[slot] = prop.major * 10 + prop.minor;
        } else {
            g_compute_cap[slot] = -1;
        }
    }
    return g_compute_cap[slot] > 0 ? g_compute_cap[slot] : 0;
}

static void *ensure_dev_scratch(int32_t dev_id, void **bufs, size_t *caps, size_t need) {
    int32_t slot = valid_dev_slot(dev_id);
    if (slot < 0) return NULL;
    if (need == 0) need = 64;
    if (caps[slot] >= need && bufs[slot] != NULL) return bufs[slot];
    cudaSetDevice(slot);
    ensure_mempool(slot);
    if (bufs[slot] != NULL) {
        if (cudaFreeAsync(bufs[slot], 0) != cudaSuccess) {
            (void)cudaGetLastError();
            if (cudaFree(bufs[slot]) != cudaSuccess) {
                (void)cudaGetLastError();
                return NULL;
            }
        }
        bufs[slot] = NULL;
        caps[slot] = 0;
    }
    size_t alloc_sz = need;
    if (alloc_sz < 4096) alloc_sz = 4096;
    void *p = NULL;
    if (cudaMallocAsync(&p, alloc_sz, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        if (cudaMalloc(&p, alloc_sz) != cudaSuccess) {
            (void)cudaGetLastError();
            return NULL;
        }
    }
    bufs[slot] = p;
    caps[slot] = alloc_sz;
    return p;
}

static uint32_t *ensure_fp8_meta(int32_t dev_id) {
    int32_t slot = valid_dev_slot(dev_id);
    if (slot < 0) return NULL;
    if (!g_fp8_meta_buf[slot]) {
        cudaSetDevice(slot);
        ensure_mempool(slot);
        void *p = NULL;
        if (cudaMalloc(&p, 2 * sizeof(uint32_t)) == cudaSuccess) {
            g_fp8_meta_buf[slot] = (uint32_t *)p;
        } else {
            (void)cudaGetLastError();
        }
    }
    return g_fp8_meta_buf[slot];
}

__global__ void k_write_f32_scalar(float *dst, float val) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *dst = val;
}

__device__ __forceinline__ uint16_t sdr_f32_to_bf16_rn(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    return *reinterpret_cast<const uint16_t *>(&b);
#else
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffU) > 0x7f800000U) return (uint16_t)((u >> 16) | 0x0040U);
    uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return (uint16_t)(u >> 16);
#endif
}

__device__ __forceinline__ float sdr_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

__global__ void k_f32_to_bf16(const float * __restrict__ src, uint16_t * __restrict__ dst, int64_t n) {
    int64_t i4 = blockIdx.x * 256LL + threadIdx.x;
    int64_t n4 = n >> 2;
    if (i4 < n4) {
        float4 v = ((const float4 *)src)[i4];
        uint16_t b0 = sdr_f32_to_bf16_rn(v.x);
        uint16_t b1 = sdr_f32_to_bf16_rn(v.y);
        uint16_t b2 = sdr_f32_to_bf16_rn(v.z);
        uint16_t b3 = sdr_f32_to_bf16_rn(v.w);
        uint2 packed;
        packed.x = (uint32_t)b0 | ((uint32_t)b1 << 16);
        packed.y = (uint32_t)b2 | ((uint32_t)b3 << 16);
        ((uint2 *)dst)[i4] = packed;
    } else if (i4 == n4) {
        for (int64_t i = n4 << 2; i < n; i++) dst[i] = sdr_f32_to_bf16_rn(src[i]);
    }
}

__global__ void k_f32_to_bf16_scalar(const float * __restrict__ src, uint16_t * __restrict__ dst, int64_t n) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) dst[i] = sdr_f32_to_bf16_rn(src[i]);
}

__global__ void k_bf16_to_f32(const uint16_t * __restrict__ src, float * __restrict__ dst, int64_t n) {
    int64_t i4 = blockIdx.x * 256LL + threadIdx.x;
    int64_t n4 = n >> 2;
    if (i4 < n4) {
        uint2 packed = ((const uint2 *)src)[i4];
        float4 v;
        v.x = sdr_bf16_to_f32((uint16_t)(packed.x & 0xFFFFU));
        v.y = sdr_bf16_to_f32((uint16_t)(packed.x >> 16));
        v.z = sdr_bf16_to_f32((uint16_t)(packed.y & 0xFFFFU));
        v.w = sdr_bf16_to_f32((uint16_t)(packed.y >> 16));
        ((float4 *)dst)[i4] = v;
    } else if (i4 == n4) {
        for (int64_t i = n4 << 2; i < n; i++) dst[i] = sdr_bf16_to_f32(src[i]);
    }
}

__global__ void k_bf16_to_f32_scalar(const uint16_t * __restrict__ src, float * __restrict__ dst, int64_t n) {
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) dst[i] = sdr_bf16_to_f32(src[i]);
}

__device__ __forceinline__ uint8_t sdr_f32_to_fp8_e4m3(float v) {
#if SDR_CUDA_HAS_FP8
    return (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
#else
    // Software IEEE E4M3 (satfinite, round-to-nearest-even) for CUDA < 11.8
    uint32_t u = __float_as_uint(v);
    uint8_t sign = (uint8_t)((u >> 24) & 0x80U);
    uint32_t abs_u = u & 0x7FFFFFFFU;
    if (abs_u > 0x7F800000U) return (uint8_t)(sign | 0x7FU); // NaN
    if (abs_u >= 0x43E00000U) return (uint8_t)(sign | 0x7EU); // >= 448.0 -> satfinite
    if (abs_u == 0U) return sign; // preserve +/-0.0
    int32_t exp = (int32_t)(abs_u >> 23) - 127;
    uint32_t mant = (abs_u & 0x7FFFFFU) | 0x800000U;
    if (exp < -10) return sign; // strictly below midpoint (1/1024) of 0 and min subnormal (1/512)
    if (exp < -6) {
        // Subnormal E4M3 (including exp == -10 for exact ties-to-even around 1/1024)
        int32_t shift = 14 - exp;
        uint32_t half = 1U << (shift - 1);
        uint32_t q = (shift >= 24) ? 0U : (mant >> shift);
        uint32_t rem = (shift >= 24) ? mant : (mant & ((1U << shift) - 1U));
        if (rem > half || (rem == half && (q & 1U))) q++;
        if (q >= 8U) return (uint8_t)(sign | 0x08U);
        return (uint8_t)(sign | q);
    }
    int32_t e = exp + 7;
    uint32_t m = (abs_u >> 20) & 7U;
    uint32_t rem = abs_u & 0xFFFFFU;
    if (rem > 0x80000U || (rem == 0x80000U && (m & 1U))) {
        m++;
        if (m >= 8U) { m = 0U; e++; }
    }
    if (e > 15 || (e == 15 && m >= 7U)) return (uint8_t)(sign | 0x7EU);
    return (uint8_t)(sign | ((uint32_t)e << 3) | m);
#endif
}

__device__ __forceinline__ float sdr_fp8_e4m3_to_f32(uint8_t b) {
#if SDR_CUDA_HAS_FP8
    __nv_fp8_e4m3 fp8;
    *reinterpret_cast<uint8_t *>(&fp8) = b;
    return (float)fp8;
#else
    uint32_t sign = ((uint32_t)(b & 0x80U)) << 24;
    uint32_t exp = (b >> 3) & 0xFU;
    uint32_t mant = b & 0x7U;
    if (exp == 15U && mant == 7U) return __uint_as_float(sign | 0x7FC00000U); // NaN
    if (exp == 0U) {
        if (mant == 0U) return __uint_as_float(sign);
        float mag = (float)mant * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    uint32_t f_exp = (exp + 120U) << 23;
    uint32_t f_mant = mant << 20;
    return __uint_as_float(sign | f_exp | f_mant);
#endif
}

__device__ __forceinline__ float sdr_finite_abs(float v) {
    return isfinite(v) ? fabsf(v) : 0.0f;
}

__global__ void k_amax_f32(const float * __restrict__ src, int64_t n, uint32_t * __restrict__ d_amax_u32) {
    float local_max = 0.0f;
    int64_t stride = (int64_t)gridDim.x * 256LL;
    int64_t n4 = n >> 2;
    for (int64_t i4 = blockIdx.x * 256LL + threadIdx.x; i4 < n4; i4 += stride) {
        float4 v = ((const float4 *)src)[i4];
        local_max = fmaxf(local_max, sdr_finite_abs(v.x));
        local_max = fmaxf(local_max, sdr_finite_abs(v.y));
        local_max = fmaxf(local_max, sdr_finite_abs(v.z));
        local_max = fmaxf(local_max, sdr_finite_abs(v.w));
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int64_t i = n4 << 2; i < n; i++) {
            local_max = fmaxf(local_max, sdr_finite_abs(src[i]));
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFU, local_max, offset));
    }
    __shared__ float warp_max[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? warp_max[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFU, v, offset));
        }
        if (lane == 0 && isfinite(v) && v > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(v));
        }
    }
}

__global__ void k_amax_f32_scalar(const float * __restrict__ src, int64_t n, uint32_t * __restrict__ d_amax_u32) {
    float local_max = 0.0f;
    int64_t stride = (int64_t)gridDim.x * 256LL;
    for (int64_t i = blockIdx.x * 256LL + threadIdx.x; i < n; i += stride) {
        local_max = fmaxf(local_max, sdr_finite_abs(src[i]));
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFU, local_max, offset));
    }
    __shared__ float warp_max[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? warp_max[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFU, v, offset));
        }
        if (lane == 0 && isfinite(v) && v > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(v));
        }
    }
}

__global__ void k_amax_bf16(const uint16_t * __restrict__ src, int64_t n, uint32_t * __restrict__ d_amax_u32) {
    float local_max = 0.0f;
    int64_t stride = (int64_t)gridDim.x * 256LL;
    int64_t n4 = n >> 2;
    for (int64_t i4 = blockIdx.x * 256LL + threadIdx.x; i4 < n4; i4 += stride) {
        uint2 packed = ((const uint2 *)src)[i4];
        local_max = fmaxf(local_max, sdr_finite_abs(sdr_bf16_to_f32((uint16_t)(packed.x & 0xFFFFU))));
        local_max = fmaxf(local_max, sdr_finite_abs(sdr_bf16_to_f32((uint16_t)(packed.x >> 16))));
        local_max = fmaxf(local_max, sdr_finite_abs(sdr_bf16_to_f32((uint16_t)(packed.y & 0xFFFFU))));
        local_max = fmaxf(local_max, sdr_finite_abs(sdr_bf16_to_f32((uint16_t)(packed.y >> 16))));
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int64_t i = n4 << 2; i < n; i++) {
            local_max = fmaxf(local_max, sdr_finite_abs(sdr_bf16_to_f32(src[i])));
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFU, local_max, offset));
    }
    __shared__ float warp_max[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? warp_max[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFU, v, offset));
        }
        if (lane == 0 && isfinite(v) && v > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(v));
        }
    }
}

__global__ void k_amax_bf16_scalar(const uint16_t * __restrict__ src, int64_t n, uint32_t * __restrict__ d_amax_u32) {
    float local_max = 0.0f;
    int64_t stride = (int64_t)gridDim.x * 256LL;
    for (int64_t i = blockIdx.x * 256LL + threadIdx.x; i < n; i += stride) {
        local_max = fmaxf(local_max, sdr_finite_abs(sdr_bf16_to_f32(src[i])));
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFU, local_max, offset));
    }
    __shared__ float warp_max[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? warp_max[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFU, v, offset));
        }
        if (lane == 0 && isfinite(v) && v > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(v));
        }
    }
}

__device__ __forceinline__ float sdr_scale_from_amax(float amax) {
    if (amax <= 0.0f || !isfinite(amax)) return 1.0f;
    float s = amax / 448.0f;
    return (s < 1e-37f) ? 1e-37f : s;
}

__global__ void k_f32_to_fp8_e4m3_dynamic(
    const float * __restrict__ src,
    uint8_t * __restrict__ dst,
    const uint32_t * __restrict__ d_amax_u32,
    float * __restrict__ d_scale_out,
    int64_t n
) {
    float scale = sdr_scale_from_amax(__uint_as_float(*d_amax_u32));
    float inv_scale = 1.0f / scale;
    if (blockIdx.x == 0 && threadIdx.x == 0) *d_scale_out = scale;
    int64_t i4 = blockIdx.x * 256LL + threadIdx.x;
    int64_t n4 = n >> 2;
    if (i4 < n4) {
        float4 v = ((const float4 *)src)[i4];
        uchar4 out;
        out.x = sdr_f32_to_fp8_e4m3(v.x * inv_scale);
        out.y = sdr_f32_to_fp8_e4m3(v.y * inv_scale);
        out.z = sdr_f32_to_fp8_e4m3(v.z * inv_scale);
        out.w = sdr_f32_to_fp8_e4m3(v.w * inv_scale);
        ((uchar4 *)dst)[i4] = out;
    } else if (i4 == n4) {
        for (int64_t i = n4 << 2; i < n; i++) dst[i] = sdr_f32_to_fp8_e4m3(src[i] * inv_scale);
    }
}

__global__ void k_f32_to_fp8_e4m3_dynamic_scalar(
    const float * __restrict__ src,
    uint8_t * __restrict__ dst,
    const uint32_t * __restrict__ d_amax_u32,
    float * __restrict__ d_scale_out,
    int64_t n
) {
    float scale = sdr_scale_from_amax(__uint_as_float(*d_amax_u32));
    float inv_scale = 1.0f / scale;
    if (blockIdx.x == 0 && threadIdx.x == 0) *d_scale_out = scale;
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) dst[i] = sdr_f32_to_fp8_e4m3(src[i] * inv_scale);
}

__global__ void k_bf16_to_fp8_e4m3_dynamic(
    const uint16_t * __restrict__ src,
    uint8_t * __restrict__ dst,
    const uint32_t * __restrict__ d_amax_u32,
    float * __restrict__ d_scale_out,
    int64_t n
) {
    float scale = sdr_scale_from_amax(__uint_as_float(*d_amax_u32));
    float inv_scale = 1.0f / scale;
    if (blockIdx.x == 0 && threadIdx.x == 0) *d_scale_out = scale;
    int64_t i4 = blockIdx.x * 256LL + threadIdx.x;
    int64_t n4 = n >> 2;
    if (i4 < n4) {
        uint2 packed = ((const uint2 *)src)[i4];
        uchar4 out;
        out.x = sdr_f32_to_fp8_e4m3(sdr_bf16_to_f32((uint16_t)(packed.x & 0xFFFFU)) * inv_scale);
        out.y = sdr_f32_to_fp8_e4m3(sdr_bf16_to_f32((uint16_t)(packed.x >> 16)) * inv_scale);
        out.z = sdr_f32_to_fp8_e4m3(sdr_bf16_to_f32((uint16_t)(packed.y & 0xFFFFU)) * inv_scale);
        out.w = sdr_f32_to_fp8_e4m3(sdr_bf16_to_f32((uint16_t)(packed.y >> 16)) * inv_scale);
        ((uchar4 *)dst)[i4] = out;
    } else if (i4 == n4) {
        for (int64_t i = n4 << 2; i < n; i++) dst[i] = sdr_f32_to_fp8_e4m3(sdr_bf16_to_f32(src[i]) * inv_scale);
    }
}

__global__ void k_bf16_to_fp8_e4m3_dynamic_scalar(
    const uint16_t * __restrict__ src,
    uint8_t * __restrict__ dst,
    const uint32_t * __restrict__ d_amax_u32,
    float * __restrict__ d_scale_out,
    int64_t n
) {
    float scale = sdr_scale_from_amax(__uint_as_float(*d_amax_u32));
    float inv_scale = 1.0f / scale;
    if (blockIdx.x == 0 && threadIdx.x == 0) *d_scale_out = scale;
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) dst[i] = sdr_f32_to_fp8_e4m3(sdr_bf16_to_f32(src[i]) * inv_scale);
}

__global__ void k_fp8_e4m3_to_f32(
    const uint8_t * __restrict__ src,
    const float * __restrict__ scale_dev,
    float * __restrict__ dst,
    int64_t n
) {
    float s = *scale_dev;
    int64_t i4 = blockIdx.x * 256LL + threadIdx.x;
    int64_t n4 = n >> 2;
    if (i4 < n4) {
        uchar4 v = ((const uchar4 *)src)[i4];
        float4 out;
        out.x = sdr_fp8_e4m3_to_f32(v.x) * s;
        out.y = sdr_fp8_e4m3_to_f32(v.y) * s;
        out.z = sdr_fp8_e4m3_to_f32(v.z) * s;
        out.w = sdr_fp8_e4m3_to_f32(v.w) * s;
        ((float4 *)dst)[i4] = out;
    } else if (i4 == n4) {
        for (int64_t i = n4 << 2; i < n; i++) dst[i] = sdr_fp8_e4m3_to_f32(src[i]) * s;
    }
}

__global__ void k_fp8_e4m3_to_f32_scalar(
    const uint8_t * __restrict__ src,
    const float * __restrict__ scale_dev,
    float * __restrict__ dst,
    int64_t n
) {
    float s = *scale_dev;
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) dst[i] = sdr_fp8_e4m3_to_f32(src[i]) * s;
}

__global__ void k_fp8_e4m3_to_bf16(
    const uint8_t * __restrict__ src,
    const float * __restrict__ scale_dev,
    uint16_t * __restrict__ dst,
    int64_t n
) {
    float s = *scale_dev;
    int64_t i4 = blockIdx.x * 256LL + threadIdx.x;
    int64_t n4 = n >> 2;
    if (i4 < n4) {
        uchar4 v = ((const uchar4 *)src)[i4];
        uint16_t b0 = sdr_f32_to_bf16_rn(sdr_fp8_e4m3_to_f32(v.x) * s);
        uint16_t b1 = sdr_f32_to_bf16_rn(sdr_fp8_e4m3_to_f32(v.y) * s);
        uint16_t b2 = sdr_f32_to_bf16_rn(sdr_fp8_e4m3_to_f32(v.z) * s);
        uint16_t b3 = sdr_f32_to_bf16_rn(sdr_fp8_e4m3_to_f32(v.w) * s);
        uint2 packed;
        packed.x = (uint32_t)b0 | ((uint32_t)b1 << 16);
        packed.y = (uint32_t)b2 | ((uint32_t)b3 << 16);
        ((uint2 *)dst)[i4] = packed;
    } else if (i4 == n4) {
        for (int64_t i = n4 << 2; i < n; i++) dst[i] = sdr_f32_to_bf16_rn(sdr_fp8_e4m3_to_f32(src[i]) * s);
    }
}

__global__ void k_fp8_e4m3_to_bf16_scalar(
    const uint8_t * __restrict__ src,
    const float * __restrict__ scale_dev,
    uint16_t * __restrict__ dst,
    int64_t n
) {
    float s = *scale_dev;
    int64_t i = blockIdx.x * 256LL + threadIdx.x;
    if (i < n) dst[i] = sdr_f32_to_bf16_rn(sdr_fp8_e4m3_to_f32(src[i]) * s);
}

static void launch_f32_to_bf16(const float *src, uint16_t *dst, int64_t n) {
    if ((((uintptr_t)src & 15U) == 0U) && (((uintptr_t)dst & 7U) == 0U)) {
        k_f32_to_bf16<<<grid1d((n >> 2) + 1), 256>>>(src, dst, n);
    } else {
        k_f32_to_bf16_scalar<<<grid1d(n), 256>>>(src, dst, n);
    }
}

static void launch_bf16_to_f32(const uint16_t *src, float *dst, int64_t n) {
    if ((((uintptr_t)src & 7U) == 0U) && (((uintptr_t)dst & 15U) == 0U)) {
        k_bf16_to_f32<<<grid1d((n >> 2) + 1), 256>>>(src, dst, n);
    } else {
        k_bf16_to_f32_scalar<<<grid1d(n), 256>>>(src, dst, n);
    }
}

static void launch_amax_f32(const float *src, int64_t n, uint32_t *d_amax) {
    if (((uintptr_t)src & 15U) == 0U) {
        int bx = grid1d((n >> 2) + 1);
        if (bx > 1024) bx = 1024;
        k_amax_f32<<<bx, 256>>>(src, n, d_amax);
    } else {
        int bx = grid1d(n);
        if (bx > 1024) bx = 1024;
        k_amax_f32_scalar<<<bx, 256>>>(src, n, d_amax);
    }
}

static void launch_amax_bf16(const uint16_t *src, int64_t n, uint32_t *d_amax) {
    if (((uintptr_t)src & 7U) == 0U) {
        int bx = grid1d((n >> 2) + 1);
        if (bx > 1024) bx = 1024;
        k_amax_bf16<<<bx, 256>>>(src, n, d_amax);
    } else {
        int bx = grid1d(n);
        if (bx > 1024) bx = 1024;
        k_amax_bf16_scalar<<<bx, 256>>>(src, n, d_amax);
    }
}

static void launch_f32_to_fp8_dynamic(const float *src, uint8_t *dst, const uint32_t *d_amax, float *d_scale, int64_t n) {
    if ((((uintptr_t)src & 15U) == 0U) && (((uintptr_t)dst & 3U) == 0U)) {
        k_f32_to_fp8_e4m3_dynamic<<<grid1d((n >> 2) + 1), 256>>>(src, dst, d_amax, d_scale, n);
    } else {
        k_f32_to_fp8_e4m3_dynamic_scalar<<<grid1d(n), 256>>>(src, dst, d_amax, d_scale, n);
    }
}

static void launch_bf16_to_fp8_dynamic(const uint16_t *src, uint8_t *dst, const uint32_t *d_amax, float *d_scale, int64_t n) {
    if ((((uintptr_t)src & 7U) == 0U) && (((uintptr_t)dst & 3U) == 0U)) {
        k_bf16_to_fp8_e4m3_dynamic<<<grid1d((n >> 2) + 1), 256>>>(src, dst, d_amax, d_scale, n);
    } else {
        k_bf16_to_fp8_e4m3_dynamic_scalar<<<grid1d(n), 256>>>(src, dst, d_amax, d_scale, n);
    }
}

static void launch_fp8_to_f32(const uint8_t *src, const float *scale_dev, float *dst, int64_t n) {
    if ((((uintptr_t)src & 3U) == 0U) && (((uintptr_t)dst & 15U) == 0U)) {
        k_fp8_e4m3_to_f32<<<grid1d((n >> 2) + 1), 256>>>(src, scale_dev, dst, n);
    } else {
        k_fp8_e4m3_to_f32_scalar<<<grid1d(n), 256>>>(src, scale_dev, dst, n);
    }
}

static void launch_fp8_to_bf16(const uint8_t *src, const float *scale_dev, uint16_t *dst, int64_t n) {
    if ((((uintptr_t)src & 3U) == 0U) && (((uintptr_t)dst & 7U) == 0U)) {
        k_fp8_e4m3_to_bf16<<<grid1d((n >> 2) + 1), 256>>>(src, scale_dev, dst, n);
    } else {
        k_fp8_e4m3_to_bf16_scalar<<<grid1d(n), 256>>>(src, scale_dev, dst, n);
    }
}

#if SDR_CUDA_HAS_FP8
static cublasLtHandle_t g_cublaslt[16] = {NULL};
static void *g_cublaslt_ws[16] = {NULL};
static size_t g_cublaslt_ws_size[16] = {0};

typedef struct {
    int32_t dev;
    int32_t M;
    int32_t N;
    int32_t K;
    int8_t fast_accum;
    int32_t valid;
    cublasLtMatmulAlgo_t algo;
} Fp8HeurEntry;

static Fp8HeurEntry g_fp8_heur_cache[32];
static int32_t g_fp8_heur_next = 0;

static cublasLtHandle_t get_cublaslt(int32_t slot) {
    cudaSetDevice(slot);
    if (!g_cublaslt[slot]) {
        if (cublasLtCreate(&g_cublaslt[slot]) != CUBLAS_STATUS_SUCCESS) {
            g_cublaslt[slot] = NULL;
            return NULL;
        }
    }
    if (!g_cublaslt_ws[slot]) {
        size_t sz = 32ULL * 1024ULL * 1024ULL;
        void *p = NULL;
        if (cudaMalloc(&p, sz) != cudaSuccess) {
            (void)cudaGetLastError();
            sz = 4ULL * 1024ULL * 1024ULL;
            if (cudaMalloc(&p, sz) != cudaSuccess) {
                (void)cudaGetLastError();
                sz = 0;
                p = NULL;
            }
        }
        g_cublaslt_ws[slot] = p;
        g_cublaslt_ws_size[slot] = sz;
    }
    return g_cublaslt[slot];
}

// Caller must hold g_lowp_mutex.
static int run_cublaslt_fp8_nt(
    int32_t slot, int32_t M, int32_t N, int32_t K,
    const void *w_fp8, const float *w_scale_dev,
    const void *x_fp8, const float *x_scale_dev,
    float *out_f32
) {
    cublasLtHandle_t lt = get_cublaslt(slot);
    if (!lt) return 0;

    cublasLtMatmulDesc_t opDesc = NULL;
    cublasLtMatrixLayout_t aDesc = NULL, bDesc = NULL, cdDesc = NULL;
    cublasLtMatmulPreference_t pref = NULL;
    int ok = 0;

    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    {
        cublasOperation_t opT = CUBLAS_OP_T;
        cublasOperation_t opN = CUBLAS_OP_N;
        if (cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale_dev, sizeof(w_scale_dev)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale_dev, sizeof(x_scale_dev)) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    }

    if (cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)N, (int64_t)K) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    if (cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, (uint64_t)K, (uint64_t)M, (int64_t)K) != CUBLAS_STATUS_SUCCESS) goto cleanup;
    // Share a single layout descriptor for in-place C == D (beta = 0) per cuBLASLt contract
    if (cublasLtMatrixLayoutCreate(&cdDesc, CUDA_R_32F, (uint64_t)N, (uint64_t)M, (int64_t)N) != CUBLAS_STATUS_SUCCESS) goto cleanup;

    {
        size_t wsSize = g_cublaslt_ws_size[slot];
        float alpha = 1.0f, beta = 0.0f;

        // 1. Check heuristic cache
        for (int i = 0; i < 32; i++) {
            if (g_fp8_heur_cache[i].valid &&
                g_fp8_heur_cache[i].dev == slot &&
                g_fp8_heur_cache[i].M == M &&
                g_fp8_heur_cache[i].N == N &&
                g_fp8_heur_cache[i].K == K) {
                int8_t fa = g_fp8_heur_cache[i].fast_accum;
                if (cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)) == CUBLAS_STATUS_SUCCESS) {
                    cublasStatus_t st = cublasLtMatmul(
                        lt, opDesc, &alpha,
                        w_fp8, aDesc, x_fp8, bDesc,
                        &beta, out_f32, cdDesc, out_f32, cdDesc,
                        &g_fp8_heur_cache[i].algo, g_cublaslt_ws[slot], wsSize, 0
                    );
                    if (st == CUBLAS_STATUS_SUCCESS) {
                        ok = 1;
                        goto cleanup;
                    }
                }
                // Cached entry failed execution: invalidate and re-query
                g_fp8_heur_cache[i].valid = 0;
                break;
            }
        }

        // 2. Query heuristic (try fast_accum=1 first, then fast_accum=0) and cache only after matmul succeeds
        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) goto cleanup;
        if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize)) != CUBLAS_STATUS_SUCCESS) goto cleanup;

        for (int attempt = 0; attempt < 2 && !ok; attempt++) {
            int8_t fa = (attempt == 0) ? 1 : 0;
            if (cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)) != CUBLAS_STATUS_SUCCESS) continue;
            cublasLtMatmulHeuristicResult_t heur;
            int returnedResults = 0;
            cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
                lt, opDesc, aDesc, bDesc, cdDesc, cdDesc, pref, 1, &heur, &returnedResults
            );
            if (hst == CUBLAS_STATUS_SUCCESS && returnedResults > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
                cublasStatus_t st = cublasLtMatmul(
                    lt, opDesc, &alpha,
                    w_fp8, aDesc, x_fp8, bDesc,
                    &beta, out_f32, cdDesc, out_f32, cdDesc,
                    &heur.algo, g_cublaslt_ws[slot], wsSize, 0
                );
                if (st == CUBLAS_STATUS_SUCCESS) {
                    int idx = g_fp8_heur_next++ & 31;
                    g_fp8_heur_cache[idx].dev = slot;
                    g_fp8_heur_cache[idx].M = M;
                    g_fp8_heur_cache[idx].N = N;
                    g_fp8_heur_cache[idx].K = K;
                    g_fp8_heur_cache[idx].fast_accum = fa;
                    g_fp8_heur_cache[idx].algo = heur.algo;
                    g_fp8_heur_cache[idx].valid = 1;
                    ok = 1;
                }
            }
        }
    }

cleanup:
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (cdDesc) cublasLtMatrixLayoutDestroy(cdDesc);
    if (bDesc) cublasLtMatrixLayoutDestroy(bDesc);
    if (aDesc) cublasLtMatrixLayoutDestroy(aDesc);
    if (opDesc) cublasLtMatmulDescDestroy(opDesc);
    return ok;
}
#endif

// Caller must hold g_lowp_mutex.
static int32_t gemm_nt_bf16_locked(
    int32_t slot, int32_t M, int32_t N, int32_t K,
    const float *x_f32, const void *w_bf16, float *out_f32
) {
    if (!set_dev_checked(slot)) return 0;
    if (M <= 0 || N <= 0) return 1;
    if (K <= 0) {
        return cudaMemsetAsync(out_f32, 0, (size_t)M * (size_t)N * sizeof(float), 0) == cudaSuccess ? 1 : 0;
    }
    if (!x_f32 || !w_bf16 || !out_f32) return 0;
    int32_t cc = get_compute_cap(slot);
    if (cc >= 80) {
        int64_t x_elems = (int64_t)M * (int64_t)K;
        void *x_bf16 = ensure_dev_scratch(slot, g_bf16_act_scratch, g_bf16_act_cap, (size_t)x_elems * sizeof(uint16_t));
        if (x_bf16 && set_dev_checked(slot)) {
            launch_f32_to_bf16(x_f32, (uint16_t *)x_bf16, x_elems);
            if (launch_ok()) {
                cublasHandle_t h = get_cublas(slot);
                if (h) {
                    float alpha = 1.0f, beta = 0.0f;
                    cublasStatus_t st = cublasGemmEx(
                        h, CUBLAS_OP_T, CUBLAS_OP_N,
                        N, M, K,
                        &alpha,
                        w_bf16, CUDA_R_16BF, K,
                        x_bf16, CUDA_R_16BF, K,
                        &beta,
                        out_f32, CUDA_R_32F, N,
                        CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP
                    );
                    if (st == CUBLAS_STATUS_SUCCESS) return 1;
                }
            }
        }
    }
    // Fallback using dedicated FP32 dequant scratch (never aliases g_dequant_bf16_scratch)
    int64_t w_elems = (int64_t)N * (int64_t)K;
    float *w_f32 = (float *)ensure_dev_scratch(slot, g_dequant_f32_scratch, g_dequant_f32_cap, (size_t)w_elems * sizeof(float));
    if (!w_f32 || !set_dev_checked(slot)) return 0;
    launch_bf16_to_f32((const uint16_t *)w_bf16, w_f32, w_elems);
    if (!launch_ok()) return 0;
    return sgemm_checked(slot, 0, 1, M, N, K, 1.0f, x_f32, w_f32, 0.0f, out_f32);
}

extern "C" {

int32_t sdr_cu_compute_cap(int32_t d) {
    pthread_mutex_lock(&g_lowp_mutex);
    int32_t cc = get_compute_cap(d);
    pthread_mutex_unlock(&g_lowp_mutex);
    return cc;
}

int32_t sdr_cu_bf16_native_supported(int32_t d) {
    return sdr_cu_compute_cap(d) >= 80 ? 1 : 0;
}

int32_t sdr_cu_fp8_supported(int32_t d) {
#if SDR_CUDA_HAS_FP8
    return sdr_cu_compute_cap(d) >= 89 ? 1 : 0;
#else
    (void)d;
    return 0;
#endif
}

int32_t sdr_cu_fp8_last_used_native(int32_t d) {
    int32_t slot = valid_dev_slot(d);
    if (slot < 0) return 0;
    pthread_mutex_lock(&g_lowp_mutex);
    int32_t v = g_fp8_last_used_native[slot];
    pthread_mutex_unlock(&g_lowp_mutex);
    return v;
}

int32_t sdr_cu_f32_to_bf16(int32_t d, const float *src, void *dst, int64_t n) {
    int32_t slot = valid_dev_slot(d);
    if (!set_dev_checked(slot)) return 0;
    if (n <= 0) return 1;
    if (!src || !dst) return 0;
    launch_f32_to_bf16(src, (uint16_t *)dst, n);
    return launch_ok();
}

int32_t sdr_cu_bf16_to_f32(int32_t d, const void *src, float *dst, int64_t n) {
    int32_t slot = valid_dev_slot(d);
    if (!set_dev_checked(slot)) return 0;
    if (n <= 0) return 1;
    if (!src || !dst) return 0;
    launch_bf16_to_f32((const uint16_t *)src, dst, n);
    return launch_ok();
}

int32_t sdr_cu_gemm_nt_bf16(
    int32_t d, int32_t M, int32_t N, int32_t K,
    const float *x_f32, const void *w_bf16, float *out_f32
) {
    int32_t slot = valid_dev_slot(d);
    if (slot < 0) return 0;
    pthread_mutex_lock(&g_lowp_mutex);
    int32_t ok = gemm_nt_bf16_locked(slot, M, N, K, x_f32, w_bf16, out_f32);
    pthread_mutex_unlock(&g_lowp_mutex);
    return ok;
}

int32_t sdr_cu_gemm_nn_bf16(
    int32_t d, int32_t M, int32_t N, int32_t K,
    const float *x_f32, const void *w_bf16, float *out_f32
) {
    int32_t slot = valid_dev_slot(d);
    if (!set_dev_checked(slot)) return 0;
    if (M <= 0 || N <= 0) return 1;
    if (K <= 0) {
        return cudaMemsetAsync(out_f32, 0, (size_t)M * (size_t)N * sizeof(float), 0) == cudaSuccess ? 1 : 0;
    }
    if (!x_f32 || !w_bf16 || !out_f32) return 0;
    pthread_mutex_lock(&g_lowp_mutex);
    int32_t cc = get_compute_cap(slot);
    if (cc >= 80) {
        int64_t x_elems = (int64_t)M * (int64_t)K;
        void *x_bf16 = ensure_dev_scratch(slot, g_bf16_act_scratch, g_bf16_act_cap, (size_t)x_elems * sizeof(uint16_t));
        if (x_bf16 && set_dev_checked(slot)) {
            launch_f32_to_bf16(x_f32, (uint16_t *)x_bf16, x_elems);
            if (launch_ok()) {
                cublasHandle_t h = get_cublas(slot);
                if (h) {
                    float alpha = 1.0f, beta = 0.0f;
                    cublasStatus_t st = cublasGemmEx(
                        h, CUBLAS_OP_N, CUBLAS_OP_N,
                        N, M, K,
                        &alpha,
                        w_bf16, CUDA_R_16BF, N,
                        x_bf16, CUDA_R_16BF, K,
                        &beta,
                        out_f32, CUDA_R_32F, N,
                        CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP
                    );
                    if (st == CUBLAS_STATUS_SUCCESS) {
                        pthread_mutex_unlock(&g_lowp_mutex);
                        return 1;
                    }
                }
            }
        }
    }
    int64_t w_elems = (int64_t)K * (int64_t)N;
    float *w_f32 = (float *)ensure_dev_scratch(slot, g_dequant_f32_scratch, g_dequant_f32_cap, (size_t)w_elems * sizeof(float));
    if (!w_f32 || !set_dev_checked(slot)) {
        pthread_mutex_unlock(&g_lowp_mutex);
        return 0;
    }
    launch_bf16_to_f32((const uint16_t *)w_bf16, w_f32, w_elems);
    int32_t ok = launch_ok() ? sgemm_checked(slot, 0, 0, M, N, K, 1.0f, x_f32, w_f32, 0.0f, out_f32) : 0;
    pthread_mutex_unlock(&g_lowp_mutex);
    return ok;
}

int32_t sdr_cu_quantize_fp8_e4m3(int32_t d, const float *src, void *dst, float *scale_dev, int64_t n) {
    int32_t slot = valid_dev_slot(d);
    if (!set_dev_checked(slot) || !scale_dev) return 0;
    if (n <= 0) {
        k_write_f32_scalar<<<1, 1>>>(scale_dev, 1.0f);
        return launch_ok();
    }
    if (!src || !dst) return 0;
    pthread_mutex_lock(&g_lowp_mutex);
    int32_t ok = 0;
    uint32_t *meta = ensure_fp8_meta(slot);
    if (meta && set_dev_checked(slot) && cudaMemsetAsync(meta, 0, sizeof(uint32_t), 0) == cudaSuccess) {
        launch_amax_f32(src, n, meta);
        if (launch_ok()) {
            launch_f32_to_fp8_dynamic(src, (uint8_t *)dst, meta, scale_dev, n);
            ok = launch_ok();
        }
    }
    pthread_mutex_unlock(&g_lowp_mutex);
    return ok;
}

int32_t sdr_cu_bf16_to_fp8_e4m3(int32_t d, const void *src, void *dst, float *scale_dev, int64_t n) {
    int32_t slot = valid_dev_slot(d);
    if (!set_dev_checked(slot) || !scale_dev) return 0;
    if (n <= 0) {
        k_write_f32_scalar<<<1, 1>>>(scale_dev, 1.0f);
        return launch_ok();
    }
    if (!src || !dst) return 0;
    pthread_mutex_lock(&g_lowp_mutex);
    int32_t ok = 0;
    uint32_t *meta = ensure_fp8_meta(slot);
    if (meta && set_dev_checked(slot) && cudaMemsetAsync(meta, 0, sizeof(uint32_t), 0) == cudaSuccess) {
        launch_amax_bf16((const uint16_t *)src, n, meta);
        if (launch_ok()) {
            launch_bf16_to_fp8_dynamic((const uint16_t *)src, (uint8_t *)dst, meta, scale_dev, n);
            ok = launch_ok();
        }
    }
    pthread_mutex_unlock(&g_lowp_mutex);
    return ok;
}

int32_t sdr_cu_dequantize_fp8_e4m3(int32_t d, const void *src, const float *scale_dev, float *dst, int64_t n) {
    int32_t slot = valid_dev_slot(d);
    if (!set_dev_checked(slot)) return 0;
    if (n <= 0) return 1;
    if (!src || !scale_dev || !dst) return 0;
    launch_fp8_to_f32((const uint8_t *)src, scale_dev, dst, n);
    return launch_ok();
}

int32_t sdr_cu_gemm_nt_fp8(
    int32_t d, int32_t M, int32_t N, int32_t K,
    const float *x_f32, const void *w_fp8, const float *w_scale_dev, float *out_f32
) {
    int32_t slot = valid_dev_slot(d);
    if (!set_dev_checked(slot)) return 0;

    pthread_mutex_lock(&g_lowp_mutex);
    g_fp8_last_used_native[slot] = 0;
    if (M <= 0 || N <= 0) {
        pthread_mutex_unlock(&g_lowp_mutex);
        return 1;
    }
    if (K <= 0) {
        int32_t zok = cudaMemsetAsync(out_f32, 0, (size_t)M * (size_t)N * sizeof(float), 0) == cudaSuccess ? 1 : 0;
        pthread_mutex_unlock(&g_lowp_mutex);
        return zok;
    }
    if (!x_f32 || !w_fp8 || !w_scale_dev || !out_f32) {
        pthread_mutex_unlock(&g_lowp_mutex);
        return 0;
    }
#if SDR_CUDA_HAS_FP8
    int32_t cc = get_compute_cap(slot);
    if (cc >= 89 && (K % 16 == 0) && (N % 16 == 0)) {
        int64_t x_elems = (int64_t)M * (int64_t)K;
        void *x_fp8 = ensure_dev_scratch(slot, g_fp8_act_scratch, g_fp8_act_cap, (size_t)x_elems);
        uint32_t *meta = ensure_fp8_meta(slot);
        if (x_fp8 && meta && set_dev_checked(slot) && cudaMemsetAsync(meta, 0, sizeof(uint32_t), 0) == cudaSuccess) {
            float *d_scale_x = (float *)(meta + 1);
            launch_amax_f32(x_f32, x_elems, meta);
            if (launch_ok()) {
                launch_f32_to_fp8_dynamic(x_f32, (uint8_t *)x_fp8, meta, d_scale_x, x_elems);
                if (launch_ok() && run_cublaslt_fp8_nt(slot, M, N, K, w_fp8, w_scale_dev, x_fp8, d_scale_x, out_f32)) {
                    g_fp8_last_used_native[slot] = 1;
                    pthread_mutex_unlock(&g_lowp_mutex);
                    return 1;
                }
            }
        }
    }
#endif
    // Fallback for unsupported architectures (SM < 89) or unaligned shapes:
    // Uses dedicated g_dequant_bf16_scratch (distinct from g_dequant_f32_scratch).
    int64_t w_elems = (int64_t)N * (int64_t)K;
    int32_t ok = 0;
    if (get_compute_cap(slot) >= 80) {
        void *w_bf16 = ensure_dev_scratch(slot, g_dequant_bf16_scratch, g_dequant_bf16_cap, (size_t)w_elems * sizeof(uint16_t));
        if (w_bf16 && set_dev_checked(slot)) {
            launch_fp8_to_bf16((const uint8_t *)w_fp8, w_scale_dev, (uint16_t *)w_bf16, w_elems);
            if (launch_ok()) {
                ok = gemm_nt_bf16_locked(slot, M, N, K, x_f32, w_bf16, out_f32);
            }
        }
    } else {
        float *w_f32 = (float *)ensure_dev_scratch(slot, g_dequant_f32_scratch, g_dequant_f32_cap, (size_t)w_elems * sizeof(float));
        if (w_f32 && set_dev_checked(slot)) {
            launch_fp8_to_f32((const uint8_t *)w_fp8, w_scale_dev, w_f32, w_elems);
            if (launch_ok()) {
                ok = sgemm_checked(slot, 0, 1, M, N, K, 1.0f, x_f32, w_f32, 0.0f, out_f32);
            }
        }
    }
    pthread_mutex_unlock(&g_lowp_mutex);
    return ok;
}

} // extern "C"

#endif // SDR_TENSOR_CUDA
