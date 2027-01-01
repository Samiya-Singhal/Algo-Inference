
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>


__device__ __forceinline__
float read_input(const half* x, int i) {
    return __half2float(x[i]);
}


__device__ __forceinline__
float read_input(const float* x, int i) {
    return x[i];
}


template<int B, typename XT>
__global__ void exact_kernel_v2(

    const XT* __restrict__ X,
    const half* __restrict__ G,
    const half* __restrict__ U,
    half* __restrict__ Y,
    const int N

) {

    const int tid =
        blockIdx.x * blockDim.x + threadIdx.x;

    const int row = tid / 16;
    const int lane = threadIdx.x % 16;

    float a[B] = {0};
    float b[B] = {0};
    float c[B] = {0};

    if (row < 2 * N) {

        // Access original weights directly.

        const half* wr = (row < N)

            ? G + row * 1536

            : U + (row - N) * 1536;


        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {

            const int k = 16 * j + lane;

            float w0 = __half2float(wr[k]);
            float w1 = __half2float(wr[k + 512]);
            float w2 = __half2float(wr[k + 1024]);

            #pragma unroll
            for (int r = 0; r < B; ++r) {

                const XT* xr = X + r * 1536;

                a[r] = __fmaf_rn(
                    w0, read_input(xr, k), a[r]
                );

                b[r] = __fmaf_rn(
                    w1, read_input(xr, k + 512), b[r]
                );

                c[r] = __fmaf_rn(
                    w2, read_input(xr, k + 1024), c[r]
                );
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < B; ++r) {

        float partial = __fadd_rn(
            __fadd_rn(a[r], b[r]), c[r]
        );

        float total = __shfl_sync(
            0xffffffff, partial, 0, 16
        );

        #pragma unroll
        for (int l = 1; l < 16; ++l) {

            float v = __shfl_sync(
                0xffffffff, partial, l, 16
            );

            total = __fadd_rn(total, v);
        }

        if (lane == 0 && row < 2 * N) {

            Y[r * 2 * N + row] =
                __float2half_rn(total);
        }
    }
}


template<typename XT>
void launch_exact_v2(

    const XT* xp,
    const half* gp,
    const half* up,
    half* yp,
    int B,
    int N,
    cudaStream_t stream

) {

    constexpr int threads = 128;

    const int blocks =
        (2 * N * 16 + threads - 1) / threads;

    switch (B) {

        case 1:

            exact_kernel_v2<1, XT>
                <<<blocks, threads, 0, stream>>>(
                    xp, gp, up, yp, N
                );

            break;

        case 2:

            exact_kernel_v2<2, XT>
                <<<blocks, threads, 0, stream>>>(
                    xp, gp, up, yp, N
                );

            break;

        case 3:

            exact_kernel_v2<3, XT>
                <<<blocks, threads, 0, stream>>>(
                    xp, gp, up, yp, N
                );

            break;

        case 4:

            exact_kernel_v2<4, XT>
                <<<blocks, threads, 0, stream>>>(
                    xp, gp, up, yp, N
                );

            break;
    }
}


torch::Tensor exact_projection_v2(

    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor up

) {

    TORCH_CHECK(
        x.is_cuda() &&
        gate.is_cuda() &&
        up.is_cuda()
    );

    TORCH_CHECK(
        x.device() == gate.device() &&
        gate.device() == up.device()
    );

    TORCH_CHECK(
        x.is_contiguous() &&
        gate.is_contiguous() &&
        up.is_contiguous()
    );

    TORCH_CHECK(x.dim() == 3);
    TORCH_CHECK(x.size(1) == 1);
    TORCH_CHECK(x.size(2) == 1536);

    TORCH_CHECK(gate.dim() == 2);
    TORCH_CHECK(gate.size(1) == 1536);
    TORCH_CHECK(gate.sizes() == up.sizes());

    TORCH_CHECK(gate.scalar_type() == at::kHalf);
    TORCH_CHECK(up.scalar_type() == at::kHalf);

    TORCH_CHECK(
        x.scalar_type() == at::kHalf ||
        x.scalar_type() == at::kFloat
    );

    const int B = x.size(0);
    const int N = gate.size(0);

    TORCH_CHECK(B >= 1 && B <= 4);
    TORCH_CHECK(N > 0);

    c10::cuda::CUDAGuard guard(x.device());

    auto out = torch::empty(
        {B, 1, 2 * N},
        gate.options()
    );

    const half* gp =
        reinterpret_cast<const half*>(
            gate.data_ptr<at::Half>()
        );

    const half* uptr =
        reinterpret_cast<const half*>(
            up.data_ptr<at::Half>()
        );

    half* yp =
        reinterpret_cast<half*>(
            out.data_ptr<at::Half>()
        );

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    if (x.scalar_type() == at::kFloat) {

        launch_exact_v2<float>(

            x.data_ptr<float>(),
            gp, uptr, yp,
            B, N, stream
        );

    } else {

        launch_exact_v2<half>(

            reinterpret_cast<const half*>(
                x.data_ptr<at::Half>()
            ),

            gp, uptr, yp,
            B, N, stream
        );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
