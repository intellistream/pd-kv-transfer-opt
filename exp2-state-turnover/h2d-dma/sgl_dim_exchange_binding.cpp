#include <torch/library.h>
#include "transfer_kv_dim_exchange.cpp"

// Register the upstream function in isolation from SGLang and its other operators.
TORCH_LIBRARY(h2d_hicache, operators)
{
    operators.def("transfer_kv_dim_exchange(Tensor(a!) device_k, Tensor(b!) host_k, "
                  "Tensor(c!) device_v, Tensor(d!) host_v, Tensor device_indices, "
                  "Tensor host_indices, int page_size, int direction, int flags) -> ()");
}

TORCH_LIBRARY_IMPL(h2d_hicache, PrivateUse1, operators)
{
    operators.impl("transfer_kv_dim_exchange", &sglang::data_move::transfer_kv_dim_exchange);
}
