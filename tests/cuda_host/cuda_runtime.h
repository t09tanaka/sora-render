// Stand-in for the few parts of the CUDA runtime that src/hal/cuda uses, for machines without its toolkit.
//
// - With `-x cuda` it only declares things, so that clang can check the types of the backend.
// - As C++ it runs the kernels on the CPU. Their launches have to be rewritten first, see HostKernels.cmake. Blocks run
//   side by side on a few threads and the threads of one block in turn, so a kernel must not wait for its neighbours.
//
// It shows whether the images are right. It says nothing about the code that nvcc makes, nor about speed.
#pragma once

#include <cstddef>

struct uint3 {
    unsigned x, y, z;
};
struct dim3 {
    unsigned x, y, z;
#if defined(__CUDA__)
    __attribute__((host)) __attribute__((device))
#endif
    constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};

enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };

#if defined(__CUDA__)

#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))

typedef struct Event* cudaEvent_t;
typedef struct Stream* cudaStream_t;
extern "C" int cudaConfigureCall(dim3 grid, dim3 block, std::size_t shared = 0, cudaStream_t stream = nullptr);
extern "C" int __cudaPushCallConfiguration(dim3 grid, dim3 block, std::size_t shared = 0, cudaStream_t stream = nullptr);
extern const __device__ uint3 blockIdx, threadIdx;
extern const __device__ dim3 blockDim;
__device__ unsigned atomicOr(unsigned* to, unsigned value);
__device__ unsigned atomicAdd(unsigned* to, unsigned value);
__device__ unsigned long long atomicAdd(unsigned long long* to, unsigned long long value);

const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaGetLastError();
cudaError_t cudaGetDeviceCount(int*);
cudaError_t cudaMalloc(void**, std::size_t);
cudaError_t cudaFree(void*);
cudaError_t cudaMemset(void*, int, std::size_t);
cudaError_t cudaMemcpy(void*, const void*, std::size_t, cudaMemcpyKind);
cudaError_t cudaEventCreate(cudaEvent_t*);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaEventRecord(cudaEvent_t);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventElapsedTime(float*, cudaEvent_t, cudaEvent_t);

#else

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <type_traits>
#include <vector>

#define __host__
#define __device__
#define __global__ static

using cudaEvent_t = std::chrono::steady_clock::time_point*;
inline thread_local uint3 blockIdx{}, threadIdx{};
inline thread_local dim3 blockDim;

template <class T, class V>
T atomicAdd(T* to, V value) { return __atomic_fetch_add(to, static_cast<T>(value), __ATOMIC_RELAXED); }

inline unsigned atomicOr(unsigned* to, unsigned value) { return __atomic_fetch_or(to, value, __ATOMIC_RELAXED); }

inline const char* cudaGetErrorString(cudaError_t) { return "out of memory"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* n) { return *n = 1, cudaSuccess; }
// Fresh memory is no more zero than it is on a GPU: whatever reads it too early shows up as NaN.
inline cudaError_t cudaMalloc(void** p, std::size_t n) {
    *p = n > (std::size_t{2} << 30) ? nullptr : std::malloc(n);  // tests of the limits ask for more than there is
    if (!*p) return cudaErrorMemoryAllocation;
    std::memset(*p, 0xff, n);
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) { return std::free(p), cudaSuccess; }
inline cudaError_t cudaMemset(void* p, int v, std::size_t n) { return std::memset(p, v, n), cudaSuccess; }
inline cudaError_t cudaMemcpy(void* to, const void* from, std::size_t n, cudaMemcpyKind) {
    return std::memcpy(to, from, n), cudaSuccess;
}
inline cudaError_t cudaEventCreate(cudaEvent_t* e) {
    return *e = new std::chrono::steady_clock::time_point, cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { return delete e, cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e) { return *e = std::chrono::steady_clock::now(), cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    return *ms = std::chrono::duration<float, std::milli>(*b - *a).count(), cudaSuccess;
}

// kernel<<<grid, block>>>(arguments) becomes host_kernel(kernel, grid, block)(arguments).
template <class... Parameters>
struct HostKernel {
    void (*kernel)(Parameters...);
    unsigned grid, block;

    void operator()(std::type_identity_t<Parameters>... arguments) const {
        if (grid == 0 || block == 0) std::abort();  // an error on a GPU
        std::atomic<unsigned> next{0};
        const auto work = [&] {
            blockDim = dim3(block);
            for (unsigned b; (b = next.fetch_add(1, std::memory_order_relaxed)) < grid;) {
                blockIdx.x = b;
                for (threadIdx.x = 0; threadIdx.x < block; ++threadIdx.x) kernel(arguments...);
            }
        };
        std::vector<std::thread> others;
        // Half the machine: this runs beside other work.
        const unsigned count = std::min(grid, std::max(std::thread::hardware_concurrency() / 2, 1u));
        for (unsigned i = 1; i < count; ++i) others.emplace_back(work);
        work();
        for (auto& t : others) t.join();
    }
};
template <class... Parameters>
HostKernel<Parameters...> host_kernel(void (*kernel)(Parameters...), unsigned grid, unsigned block) {
    return {kernel, grid, block};
}

#endif
