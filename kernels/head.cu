
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>




template<int B>
__global__ void exact_head_kernel(

    const half* __restrict__ X,

    const half* __restrict__ W,

    half* __restrict__ Y,

    const int N

) {

    const int tid =
        blockIdx.x * blockDim.x + threadIdx.x;

    const int row = tid / 8;
    const int lane = threadIdx.x % 8;

    float acc[B] = {0};

    if (row < N) {

        const half* wr =

            W

            + (row / 4) * 6144

            + (row % 4) * 32

            + lane * 4;


        // Each uint2 contains four FP16 weights.

        #pragma unroll 2
        for (int g = 0; g < 48; ++g) {

            const uint2 packed =

                *reinterpret_cast<const uint2*>(

                    wr + g * 128

                );

            const float weights[4] = {

                __half2float(

                    __ushort_as_half(
                        (unsigned short)(packed.x & 0xffff)
                    )

                ),

                __half2float(

                    __ushort_as_half(
                        (unsigned short)(packed.x >> 16)
                    )

                ),

                __half2float(

                    __ushort_as_half(
                        (unsigned short)(packed.y & 0xffff)
                    )

                ),

                __half2float(

                    __ushort_as_half(
                        (unsigned short)(packed.y >> 16)
                    )

                )

            };


            // Preserve the original order of
            // all 192 multiplication/addition steps.

            #pragma unroll
            for (int j = 0; j < 4; ++j) {

                const int k =

                    (4 * g + j) * 8 + lane;

                const float wk = weights[j];

                #pragma unroll
                for (int b = 0; b < B; ++b) {

                    const float xk =

                        __half2float(

                            X[b * 1536 + k]

                        );

                    const float product =

                        __fmul_rn(xk, wk);

                    if (g == 0 && j == 0) {

                        acc[b] = product;

                    } else {

                        acc[b] = __fadd_rn(

                            acc[b],

                            product

                        );

                    }

                }
            }
        }
    }


    // Exact LM Head merge order: 4, 2, 1.

    #pragma unroll
    for (int b = 0; b < B; ++b) {

        float value = acc[b];

        value = __fadd_rn(

            value,

            __shfl_xor_sync(
                0xffffffff, value, 4, 8
            )

        );

        value = __fadd_rn(

            value,

            __shfl_xor_sync(
                0xffffffff, value, 2, 8
            )

        );

        value = __fadd_rn(

            value,

            __shfl_xor_sync(
                0xffffffff, value, 1, 8
            )

        );

        if (lane == 0 && row < N) {

            Y[b * N + row] =
                __float2half_rn(value);

        }
    }
}

torch::Tensor exact_head_forward(

    torch::Tensor x,

    torch::Tensor w

) {

    TORCH_CHECK(x.is_cuda());
    TORCH_CHECK(w.is_cuda());
    TORCH_CHECK(x.device() == w.device());

    TORCH_CHECK(x.is_contiguous());
    TORCH_CHECK(w.is_contiguous());

    TORCH_CHECK(x.scalar_type() == at::kHalf);
    TORCH_CHECK(w.scalar_type() == at::kHalf);

    TORCH_CHECK(x.dim() == 3);
    TORCH_CHECK(x.size(1) == 1);
    TORCH_CHECK(x.size(2) == 1536);

    TORCH_CHECK(w.dim() == 2);
    TORCH_CHECK(w.size(1) == 1536);

    const int B = x.size(0);
    const int N = w.size(0);

    TORCH_CHECK(B >= 1 && B <= 4);
    TORCH_CHECK(N > 0);
    TORCH_CHECK(N % 4 == 0);

    c10::cuda::CUDAGuard guard(x.device());

    auto out = torch::empty(
        {B, N},
        w.options()
    );

    const half* xp =
        reinterpret_cast<const half*>(
            x.data_ptr<at::Half>()
        );

    const half* wp =
        reinterpret_cast<const half*>(
            w.data_ptr<at::Half>()
        );

    half* yp =
        reinterpret_cast<half*>(
            out.data_ptr<at::Half>()
        );

    constexpr int threads = 128;

    const int blocks =
        (N * 8 + threads - 1) / threads;

    cudaStream_t stream =
        c10::cuda::getCurrentCUDAStream().stream();

    switch (B) {

        case 1:
            exact_head_kernel<1>
                <<<blocks, threads, 0, stream>>>(
                    xp, wp, yp, N
                );
            break;

        case 2:
            exact_head_kernel<2>
                <<<blocks, threads, 0, stream>>>(
                    xp, wp, yp, N
                );
            break;

        case 3:
            exact_head_kernel<3>
                <<<blocks, threads, 0, stream>>>(
                    xp, wp, yp, N
                );
            break;

        case 4:
            exact_head_kernel<4>
                <<<blocks, threads, 0, stream>>>(
                    xp, wp, yp, N
                );
            break;
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}
