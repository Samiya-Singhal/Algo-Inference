
#include <torch/extension.h>

torch::Tensor exact_projection_v2(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor up
);
