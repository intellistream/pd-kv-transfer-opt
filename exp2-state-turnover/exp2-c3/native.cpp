#include <ATen/Parallel.h>
#include <cstring>
#include <torch/library.h>

#include "transfer_kv_dim_exchange.cpp"

void pack_host_pages(const std::vector<at::Tensor>& sources, const at::Tensor& indices,
                     at::Tensor& destination)
{
    constexpr int64_t page_bytes = 128 * 1024;
    TORCH_CHECK(destination.device().is_cpu() && destination.is_contiguous()
                && destination.scalar_type() == at::kChar && destination.is_pinned());
    TORCH_CHECK(indices.device().is_cpu() && indices.is_contiguous()
                && indices.scalar_type() == at::kLong && indices.dim() == 1);
    const auto rows = indices.numel();
    const auto components = static_cast<int64_t>(sources.size());
    TORCH_CHECK(destination.size(0) >= rows && destination.size(1) == components);
    TORCH_CHECK(destination.stride(1) == page_bytes);
    const auto* row_ids = indices.data_ptr<int64_t>();
    std::vector<const int8_t*> pointers;
    std::vector<int64_t> strides;
    for (const auto& source : sources) {
        TORCH_CHECK(source.device().is_cpu() && source.scalar_type() == at::kChar
                    && source.dim() == 2 && source.size(1) == page_bytes && source.stride(1) == 1);
        for (int64_t i = 0; i < rows; ++i)
            TORCH_CHECK(row_ids[i] >= 0 && row_ids[i] < source.size(0));
        pointers.push_back(source.data_ptr<int8_t>());
        strides.push_back(source.stride(0));
    }
    auto* packed = destination.data_ptr<int8_t>();
    at::parallel_for(0, rows, 1, [&](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row)
            for (int64_t component = 0; component < components; ++component)
                std::memcpy(packed + (row * components + component) * page_bytes,
                            pointers[component] + row_ids[row] * strides[component], page_bytes);
    });
}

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

TORCH_LIBRARY(exp2c3_native, operators)
{
    operators.def("pack_host_pages(Tensor[] sources, Tensor indices, Tensor(a!) destination) -> ()");
}

TORCH_LIBRARY_IMPL(exp2c3_native, CPU, operators)
{
    operators.impl("pack_host_pages", &pack_host_pages);
}
