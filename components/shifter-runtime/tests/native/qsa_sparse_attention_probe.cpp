// SPDX-License-Identifier: Apache-2.0
// Test-only probe for ops::sparse_softmax_attention over BF16 paged KV cache.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "shifter/native/include/shifter_native/ops/softmax_attention.h"
#include "shifter/native/include/shifter_native/ops/sparse_softmax_attention.h"
#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/paged_kv_storage.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using namespace shifter_native;

class SparseKvCache {
    DeviceContext device{0};
    int heads, kvheads, capacity, batch, pages, records;
    KVPageLayout layout;
    DeviceBuffer storage, table;
    std::vector<std::int64_t> offsets;
    std::size_t stride;

    PagedKVBatchLayerView view() {
        PagedRecordView r{storage.span(), Tensor(table.span(), DType::I64, {pages, batch}), 64};
        return {PagedPlaneView{r, layout.planes[0]},
                PagedPlaneView{r, layout.planes[1]},
                PagedPlaneView{},
                PagedPlaneView{},
                256,
                kvheads,
                KvCacheStorage::BFloat16};
    }

  public:
    SparseKvCache(int qh, int kh, int cap, int b)
        : heads(qh), kvheads(kh), capacity((cap + 63) / 64 * 64), batch(b), pages(capacity / 64),
          records(pages * b + 2) {
        if (qh <= 0 || kh <= 0 || (qh % kh) != 0 || cap < 1 || b < 1 || b > 8)
            throw std::invalid_argument("sparse probe geometry");
        KVPageGeometry g;
        g.planes = {{DType::BF16, 256, kh}, {DType::FP16, 256, kh}};
        layout   = plan_kv_page_layout(g);
        stride   = layout.page_bytes + 256;
        storage  = DeviceBuffer(device.device(), records * stride);
        table    = DeviceBuffer(device.device(), std::size_t(pages) * batch * 8);
        offsets.resize(pages * batch);
        // Reverse page mapping to exercise non-contiguous physical pages.
        for (int row = 0; row < batch; ++row)
            for (int p = 0; p < pages; ++p)
                offsets[row * pages + p] = std::int64_t(1 + row * pages + (pages - 1 - p)) * stride;
        table.copy_from_host(offsets.data(), offsets.size() * 8);
        CUDA_CHECK(cudaMemset(storage.data(), 0, storage.size()));
    }

    py::array_t<std::uint16_t> run_sparse(
        py::array_t<std::uint16_t, py::array::c_style> q,
        py::array_t<std::uint16_t, py::array::c_style> k,
        py::array_t<std::uint16_t, py::array::c_style> v,
        py::array_t<std::int32_t, py::array::c_style> selection, int first, int width,
        std::vector<int> valid, float scale) {
        if (q.size() != std::int64_t(batch) * width * heads * 256 ||
            k.size() != std::int64_t(batch) * width * kvheads * 256 || v.size() != k.size() ||
            selection.ndim() != 3 || selection.shape(0) != batch || selection.shape(1) != width ||
            first < 0 || width < 1 || first + width > capacity || valid.size() != size_t(batch))
            throw std::invalid_argument("sparse probe operands");

        const int k_sel = static_cast<int>(selection.shape(2));
        DeviceBuffer dq(device.device(), q.size() * 2), dk(device.device(), k.size() * 2),
            dv(device.device(), v.size() * 2), dsel(device.device(), selection.size() * 4),
            dp(device.device(), std::size_t(batch) * width * 4), dr(device.device(), batch * 4),
            dvalid(device.device(), batch * 4), dy(device.device(), q.size() * 2);
        dq.copy_from_host(q.data(), q.size() * 2);
        dk.copy_from_host(k.data(), k.size() * 2);
        dv.copy_from_host(v.data(), v.size() * 2);
        dsel.copy_from_host(selection.data(), selection.size() * 4);

        std::vector<int> pos(batch * width), rows(batch);
        for (int b = 0; b < batch; ++b) {
            rows[b] = b;
            for (int t = 0; t < width; ++t)
                pos[b * width + t] = valid[b] > 0 ? first + std::min(t, valid[b] - 1) : 0;
        }
        dp.copy_from_host(pos.data(), pos.size() * 4);
        dr.copy_from_host(rows.data(), rows.size() * 4);
        dvalid.copy_from_host(valid.data(), valid.size() * 4);

        Tensor tq(dq.span(), DType::BF16, {256, heads, width, batch});
        Tensor tk(dk.span(), DType::BF16, {256, kvheads, width, batch});
        Tensor tv(dv.span(), DType::BF16, {256, kvheads, width, batch});
        Tensor tsel(dsel.span(), DType::I32, {k_sel, width, batch});
        Tensor tp(dp.span(), DType::I32, {width, batch});
        Tensor tr(dr.span(), DType::I32, {batch});
        Tensor tvalid(dvalid.span(), DType::I32, {batch});
        Tensor out(dy.span(), DType::BF16, {256, heads, width, batch});

        DeviceBuffer scratch(device.device(), 1024);
        MemoryArena workspace(scratch.span());
        const ops::AttentionHeadGeometry geometry{256, heads, kvheads};
        ops::sparse_softmax_attention(tq, tk, tv, tp, tvalid, tr, tsel, geometry, scale, view(),
                                      workspace, out, device.execution_view());
        device.synchronize();

        py::array_t<std::uint16_t> result({batch, width, heads, 256});
        dy.copy_to_host(result.mutable_data(), result.size() * 2);
        return result;
    }

    py::array_t<std::uint16_t> run_dense(
        py::array_t<std::uint16_t, py::array::c_style> q,
        py::array_t<std::uint16_t, py::array::c_style> k,
        py::array_t<std::uint16_t, py::array::c_style> v, int first, int width,
        std::vector<int> valid, float scale) {
        DeviceBuffer dq(device.device(), q.size() * 2), dk(device.device(), k.size() * 2),
            dv(device.device(), v.size() * 2), dp(device.device(), std::size_t(batch) * width * 4),
            dr(device.device(), batch * 4), dvalid(device.device(), batch * 4),
            dy(device.device(), q.size() * 2);
        dq.copy_from_host(q.data(), q.size() * 2);
        dk.copy_from_host(k.data(), k.size() * 2);
        dv.copy_from_host(v.data(), v.size() * 2);

        std::vector<int> pos(batch * width), rows(batch);
        for (int b = 0; b < batch; ++b) {
            rows[b] = b;
            for (int t = 0; t < width; ++t)
                pos[b * width + t] = valid[b] > 0 ? first + std::min(t, valid[b] - 1) : 0;
        }
        dp.copy_from_host(pos.data(), pos.size() * 4);
        dr.copy_from_host(rows.data(), rows.size() * 4);
        dvalid.copy_from_host(valid.data(), valid.size() * 4);

        Tensor tq(dq.span(), DType::BF16, {256, heads, width, batch});
        Tensor tk(dk.span(), DType::BF16, {256, kvheads, width, batch});
        Tensor tv(dv.span(), DType::BF16, {256, kvheads, width, batch});
        Tensor tp(dp.span(), DType::I32, {width, batch});
        Tensor tr(dr.span(), DType::I32, {batch});
        Tensor tvalid(dvalid.span(), DType::I32, {batch});
        Tensor out(dy.span(), DType::BF16, {256, heads, width, batch});

        const ops::AttentionHeadGeometry geometry{256, heads, kvheads};
        const ops::CausalAttentionExecutionEnvelope envelope{1, unsigned(capacity), false};
        const auto bytes = ops::causal_softmax_attention_workspace_capacity_bytes(
            geometry, KvCacheStorage::BFloat16, envelope, batch, width, width,
            device.execution_view().multiprocessor_count());
        DeviceBuffer scratch(device.device(), std::max(bytes, std::size_t(256)));
        MemoryArena workspace(scratch.span());
        ops::causal_softmax_attention(tq, tk, tv, tp, tvalid, tr, geometry, scale, view(), envelope,
                                      workspace, out, device.execution_view());
        device.synchronize();

        py::array_t<std::uint16_t> result({batch, width, heads, 256});
        dy.copy_to_host(result.mutable_data(), result.size() * 2);
        return result;
    }

    void poison_positions(int row, std::vector<int> positions, std::uint16_t fill_word) {
        std::vector<unsigned char> host(storage.size());
        storage.copy_to_host(host.data(), host.size());
        std::vector<std::uint16_t> fill(256, fill_word);
        for (int pos : positions) {
            const auto rec = offsets[row * pages + pos / 64];
            const auto slot = pos % 64;
            for (int h = 0; h < kvheads; ++h) {
                for (int plane = 0; plane < 2; ++plane) {
                    const auto& l   = layout.planes[plane];
                    const auto dest = rec + l.tensor.region.offset + h * l.head_stride_bytes +
                                      slot * l.row_stride_bytes();
                    std::memcpy(host.data() + dest, fill.data(), 256 * 2);
                }
            }
        }
        storage.copy_from_host(host.data(), host.size());
        device.synchronize();
    }
};

PYBIND11_MODULE(_qsa_sparse_attention_probe, m) {
    py::class_<SparseKvCache>(m, "SparseKvCache")
        .def(py::init<int, int, int, int>())
        .def("run_sparse", &SparseKvCache::run_sparse)
        .def("run_dense", &SparseKvCache::run_dense)
        .def("poison_positions", &SparseKvCache::poison_positions);
}
