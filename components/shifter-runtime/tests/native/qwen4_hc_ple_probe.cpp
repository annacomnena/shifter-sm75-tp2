#include "shifter/native/include/shifter_native/ops/bf16_matrix_product.h"
#include "shifter/native/include/shifter_native/ops/gated_residual.h"
#include "shifter/native/include/shifter_native/ops/p2p_allreduce.h"
#include "shifter/native/include/shifter_native/ops/ple.h"
#include "shifter/recipes/types/cuda/native/core/arena.h"
#include "shifter/recipes/types/cuda/native/core/buffer.h"
#include "shifter/recipes/types/cuda/native/core/device.h"
#include "shifter/recipes/types/cuda/native/core/state_image.h"
#include "shifter/recipes/types/cuda/native/core/tensor.h"

#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

namespace py = pybind11;
using namespace shifter_native;

namespace {

template <class T>
DeviceBuffer upload_vec(Device device, const std::vector<T>& v) {
    const auto bytes = v.size() * sizeof(T);
    DeviceBuffer buf(device, bytes);
    if (bytes > 0) buf.copy_from_host(v.data(), bytes);
    return buf;
}

template <class T>
DeviceBuffer upload_array(Device device, py::array_t<T, py::array::c_style | py::array::forcecast> a) {
    DeviceBuffer buf(device, static_cast<std::size_t>(a.nbytes()));
    if (a.nbytes() > 0) buf.copy_from_host(a.data(), static_cast<std::size_t>(a.nbytes()));
    return buf;
}

template <class T>
py::array_t<T> download_array(const DeviceBuffer& buf, py::ssize_t count) {
    py::array_t<T> out(count);
    if (count > 0) buf.copy_to_host(out.mutable_data(), static_cast<std::size_t>(count) * sizeof(T));
    return out;
}

py::array_t<std::uint16_t> run_hc_expand(
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> input, int hidden,
    int streams, int tokens) {
    DeviceContext ctx(0);
    ctx.bind_to_current_thread();
    const auto dev = ctx.device();
    auto d_in      = upload_array(dev, input);
    DeviceBuffer d_out(dev, static_cast<std::size_t>(hidden) * streams * tokens * 2);
    Tensor t_in(d_in.data(), dev, DType::BF16, {hidden, tokens});
    Tensor t_out(d_out.data(), dev, DType::BF16, {hidden * streams, tokens});
    ops::qwen4_hc_expand(t_in, streams, t_out, ctx.execution_view());
    ctx.synchronize();
    return download_array<std::uint16_t>(d_out,
                                         static_cast<py::ssize_t>(hidden) * streams * tokens);
}

std::tuple<py::array_t<std::uint16_t>, py::array_t<float>, py::array_t<std::uint16_t>> run_hc_step(
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> residual,
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> norm,
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> down,
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> up,
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> block_inject,
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> block_out,
    int hidden, int streams, int rank, int tokens, float eps) {
    DeviceContext ctx(0);
    ctx.bind_to_current_thread();
    const auto dev = ctx.device();
    const int wide = hidden * streams;

    auto d_res    = upload_array(dev, residual);
    auto d_norm   = upload_array(dev, norm);
    auto d_down   = upload_array(dev, down);
    auto d_up     = upload_array(dev, up);
    auto d_inj_w  = upload_array(dev, block_inject);
    auto d_blk    = upload_array(dev, block_out);
    DeviceBuffer d_mixed(dev, static_cast<std::size_t>(hidden) * tokens * 2);
    DeviceBuffer d_inj(dev, static_cast<std::size_t>(streams) * tokens * 4);
    DeviceBuffer d_ws(dev, ops::qwen4_hc_mix_workspace_bytes(hidden, streams, rank, 1, tokens));
    MemoryArena arena(d_ws.span());

    Tensor t_res(d_res.data(), dev, DType::BF16, {wide, tokens});
    Tensor t_norm(d_norm.data(), dev, DType::BF16, {wide});
    Tensor t_down(d_down.data(), dev, DType::BF16, {wide, rank});
    Tensor t_up(d_up.data(), dev, DType::BF16, {rank, wide});
    Tensor t_inj_w(d_inj_w.data(), dev, DType::BF16, {wide, streams});
    Tensor t_mixed(d_mixed.data(), dev, DType::BF16, {hidden, tokens});
    Tensor t_inj(d_inj.data(), dev, DType::FP32, {streams, tokens});
    Tensor t_blk(d_blk.data(), dev, DType::BF16, {hidden, tokens});

    ops::qwen4_hc_mix(t_res, t_norm, eps, t_down, t_up, t_inj_w, streams, arena, t_mixed, t_inj,
                      ctx.execution_view());
    ops::qwen4_hc_combine(t_blk, t_inj, streams, t_res, ctx.execution_view());
    ctx.synchronize();

    return {download_array<std::uint16_t>(d_mixed, static_cast<py::ssize_t>(hidden) * tokens),
            download_array<float>(d_inj, static_cast<py::ssize_t>(streams) * tokens),
            download_array<std::uint16_t>(d_res, static_cast<py::ssize_t>(wide) * tokens)};
}

std::tuple<py::array_t<std::uint16_t>, py::array_t<std::uint16_t>> run_ple_2048_sequence(
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> emb,
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> key_proj,
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> val_proj,
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> residual,
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> norm_key,
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> norm_query,
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> norm_conv,
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> conv_kernel,
    float eps, int embed_dim, int hidden, int streams, int tokens, int split) {
    DeviceContext ctx(0);
    ctx.bind_to_current_thread();
    const auto dev = ctx.device();
    const int wide = hidden * streams;

    auto d_emb    = upload_array(dev, emb);
    auto d_kp     = upload_array(dev, key_proj);
    auto d_vp     = upload_array(dev, val_proj);
    auto d_nk     = upload_array(dev, norm_key);
    auto d_nq     = upload_array(dev, norm_query);
    auto d_nc     = upload_array(dev, norm_conv);
    auto d_kernel = upload_array(dev, conv_kernel);

    Tensor w_kp(d_kp.data(), dev, DType::BF16, {embed_dim, wide});
    Tensor w_vp(d_vp.data(), dev, DType::BF16, {embed_dim, hidden});
    Tensor t_nk(d_nk.data(), dev, DType::BF16, {hidden, streams});
    Tensor t_nq(d_nq.data(), dev, DType::BF16, {hidden, streams});
    Tensor t_nc(d_nc.data(), dev, DType::BF16, {hidden, streams});
    Tensor t_kernel(d_kernel.data(), dev, DType::BF16, {wide, 4});
    ops::PleGateParameters gate_params{t_nk, t_nq, t_nc, eps};

    auto run_range = [&](int begin, int len, const StateField& field, const StateImageStorage& st,
                         const DeviceBuffer& d_off64, Tensor& t_res_chunk,
                         const DeviceBuffer& d_emb_full) {
        const auto emb_ptr = static_cast<const std::uint16_t*>(d_emb_full.data()) +
                             static_cast<std::size_t>(begin) * embed_dim;
        Tensor emb_slice(const_cast<std::uint16_t*>(emb_ptr), dev, DType::BF16, {embed_dim, len});
        DeviceBuffer d_key(dev, static_cast<std::size_t>(wide) * len * 2);
        DeviceBuffer d_val(dev, static_cast<std::size_t>(hidden) * len * 2);
        DeviceBuffer d_gated(dev, static_cast<std::size_t>(wide) * len * 2);
        DeviceBuffer d_rec(dev, static_cast<std::size_t>(wide) * len * 2);

        Tensor key_2d(d_key.data(), dev, DType::BF16, {wide, len});
        Tensor val_2d(d_val.data(), dev, DType::BF16, {hidden, len});
        ops::bf16_matrix_product(w_kp, emb_slice, key_2d, ctx.execution_view());
        ops::bf16_matrix_product(w_vp, emb_slice, val_2d, ctx.execution_view());

        std::vector<std::int32_t> h_valid{len}, h_rec_off{0};
        auto d_valid   = upload_vec(dev, h_valid);
        auto d_rec_off = upload_vec(dev, h_rec_off);

        Tensor off64_t(const_cast<void*>(d_off64.data()), dev, DType::I64, {1});
        auto state_view = st.field(field, off64_t, 0);

        Tensor key_4d(d_key.data(), dev, DType::BF16, {hidden, streams, len, 1});
        Tensor val_3d(d_val.data(), dev, DType::BF16, {hidden, len, 1});
        Tensor gated_4d(d_gated.data(), dev, DType::BF16, {hidden, streams, len, 1});
        Tensor rec_3d(d_rec.data(), dev, DType::BF16, {wide, len, 1});
        Tensor valid_t(d_valid.data(), dev, DType::I32, {1});
        Tensor rec_off_t(d_rec_off.data(), dev, DType::I32, {1});

        ops::PleProjectionView proj{key_4d, val_3d};
        ops::PleBatchView batch{valid_t};
        ops::PleConvRecordWindowView rec_win{rec_3d, rec_off_t};

        ops::ple_gate(proj, t_res_chunk, gate_params, batch, rec_win, gated_4d,
                      ctx.execution_view());
        ops::ple_conv_add(t_res_chunk, gated_4d, t_kernel, batch,
                          ops::ConstPleConvStateView(state_view), rec_win, t_res_chunk,
                          ctx.execution_view());
        ops::ple_state_extract(ops::ConstPleConvStateView(state_view),
                               ops::PleConvRecordReadView{rec_3d, valid_t}, valid_t,
                               ops::PleConvStateView{state_view}, ctx.execution_view());
        ctx.synchronize();
    };

    StateImageBuilder builder;
    auto field  = builder.add(DType::BF16, {wide, 9}, 1, "ple");
    auto layout = builder.finish();
    std::vector<std::int64_t> h_off64{0};
    auto d_off64 = upload_vec(dev, h_off64);

    // Unchunked run
    auto d_res_full = upload_array(dev, residual);
    DeviceBuffer pool_a(dev, layout.image_bytes);
    pool_a.fill(0);
    StateImageStorage st_a(pool_a.span(), layout);
    Tensor t_res_full(d_res_full.data(), dev, DType::BF16, {hidden, streams, tokens, 1});
    run_range(0, tokens, field, st_a, d_off64, t_res_full, d_emb);

    // Chunked run
    auto d_res_chunked = upload_array(dev, residual);
    DeviceBuffer pool_b(dev, layout.image_bytes);
    pool_b.fill(0);
    StateImageStorage st_b(pool_b.span(), layout);
    Tensor t_res_c0(d_res_chunked.data(), dev, DType::BF16, {hidden, streams, split, 1});
    run_range(0, split, field, st_b, d_off64, t_res_c0, d_emb);
    const int rem     = tokens - split;
    auto* c1_ptr      = static_cast<std::uint16_t*>(d_res_chunked.data()) +
                        static_cast<std::size_t>(split) * wide;
    Tensor t_res_c1(c1_ptr, dev, DType::BF16, {hidden, streams, rem, 1});
    run_range(split, rem, field, st_b, d_off64, t_res_c1, d_emb);

    return {download_array<std::uint16_t>(d_res_full, static_cast<py::ssize_t>(wide) * tokens),
            download_array<std::uint16_t>(d_res_chunked, static_cast<py::ssize_t>(wide) * tokens)};
}

std::tuple<py::array_t<std::uint16_t>, py::array_t<std::uint16_t>> run_p2p_sum_bf16(
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> local0,
    py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> local1,
    int hidden, int tokens) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count < 2) throw std::runtime_error("Need 2 GPUs for run_p2p_sum_bf16");

    DeviceContext c0(0), c1(1);
    c0.bind_to_current_thread();
    (void)cudaDeviceEnablePeerAccess(1, 0);
    c1.bind_to_current_thread();
    (void)cudaDeviceEnablePeerAccess(0, 0);
    cudaGetLastError();

    auto slot0_r0 = upload_array(c0.device(), local0);
    auto slot0_r1 = upload_array(c1.device(), local1);
    DeviceBuffer out0(c0.device(), static_cast<std::size_t>(hidden) * tokens * 2);
    DeviceBuffer out1(c1.device(), static_cast<std::size_t>(hidden) * tokens * 2);
    DeviceBuffer seq0(c0.device(), sizeof(unsigned long long));
    DeviceBuffer seq1(c1.device(), sizeof(unsigned long long));
    seq0.fill(0);
    seq1.fill(0);

    ops::TpP2pState tp0{0,
                        hidden,
                        tokens,
                        {slot0_r0.data(), nullptr},
                        {slot0_r1.data(), nullptr},
                        static_cast<unsigned long long*>(seq0.data()),
                        static_cast<const unsigned long long*>(seq1.data())};
    ops::TpP2pState tp1{1,
                        hidden,
                        tokens,
                        {slot0_r1.data(), nullptr},
                        {slot0_r0.data(), nullptr},
                        static_cast<unsigned long long*>(seq1.data()),
                        static_cast<const unsigned long long*>(seq0.data())};

    std::thread th0([&] {
        c0.bind_to_current_thread();
        Tensor o(out0.data(), c0.device(), DType::BF16, {hidden, tokens});
        ops::p2p_sum_contribution_bf16(tp0, 0, tokens, o, c0.execution_view());
        c0.synchronize();
    });
    std::thread th1([&] {
        c1.bind_to_current_thread();
        Tensor o(out1.data(), c1.device(), DType::BF16, {hidden, tokens});
        ops::p2p_sum_contribution_bf16(tp1, 0, tokens, o, c1.execution_view());
        c1.synchronize();
    });
    th0.join();
    th1.join();

    const py::ssize_t n = static_cast<py::ssize_t>(hidden) * tokens;
    return {download_array<std::uint16_t>(out0, n), download_array<std::uint16_t>(out1, n)};
}

} // namespace

PYBIND11_MODULE(_qwen4_hc_ple_probe, module) {
    module.def("run_hc_expand", &run_hc_expand);
    module.def("run_hc_step", &run_hc_step);
    module.def("run_ple_2048_sequence", &run_ple_2048_sequence);
    module.def("run_p2p_sum_bf16", &run_p2p_sum_bf16);
}
