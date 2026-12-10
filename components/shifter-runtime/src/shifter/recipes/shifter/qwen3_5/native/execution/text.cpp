#include "shifter/recipes/shifter/qwen3_5/native/execution/text.h"

#include "shifter/recipes/types/cuda/native/core/nvtx.h"
#include "shifter/recipes/types/cuda/native/core/transfer.h"
#include "shifter/regions/shifter/qwen3_5/cuda/attention.h"
#include "shifter/regions/shared/cuda/dense_mlp.h"
#include "shifter/regions/shifter/qwen3_5/cuda/gdn.h"
#include "shifter/recipes/shifter/qwen3_5/native/execution/workspace.h"
#include "shifter/native/include/shifter_native/ops/causal_conv1d_silu.h"
#include "shifter/native/include/shifter_native/ops/embedding.h"
#include "shifter/native/include/shifter_native/ops/gated_delta_net.h"
#include "shifter/native/include/shifter_native/ops/indexing.h"
#include "shifter/native/include/shifter_native/ops/linear_add.h"
#include "shifter/native/include/shifter_native/ops/rmsnorm.h"
#include "shifter/native/include/shifter_native/ops/gated_residual.h"
#include "shifter/native/include/shifter_native/ops/gdn_control.h"
#include "shifter/native/include/shifter_native/ops/ple.h"
#include "shifter/native/include/shifter_native/ops/qsa_indexer.h"
#include "shifter/native/include/shifter_native/ops/sigmoid_mul.h"
#include "shifter/native/include/shifter_native/ops/sparse_softmax_attention.h"
#include "shifter/recipes/shifter/qwen3_5/native/state/state_image.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace shifter_native::models::qwen3_5::execution {
namespace {

void require_shape(const Tensor& value, DType dtype, std::initializer_list<std::int32_t> shape,
                   const char* name) {
    bool matches     = value.dtype == dtype && value.data && value.is_contiguous();
    std::size_t axis = 0;
    for (const auto extent : shape) matches &= value.ne[axis++] == extent;
    for (; axis < 4; ++axis) matches &= value.ne[axis] == 1;
    if (!matches) throw std::invalid_argument(std::string(name) + " has invalid shape or layout");
}

bool is_sequence(const TextStateUpdate& update) {
    return std::holds_alternative<SequenceUpdate>(update);
}

} // namespace

TextRun::TextRun(TextExecutionView execution, TextInputs inputs, TextStateUpdate update,
                 ops::CausalAttentionExecutionEnvelope envelope, Tensor hidden,
                 const DFlashFeatureSink* features)
    : view_(execution), inputs_(std::move(inputs)), update_(update), envelope_(envelope),
      hidden_(hidden), traversal_scope_(view_.workspace.scope()) {
    const auto& config = view_.parameters.profile->config.text;
    const auto width   = inputs_.ids.ne[0];
    const auto batch   = inputs_.ids.ne[1];
    if (width <= 0 || batch <= 0 ||
        std::int64_t(width) * batch > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("Main input extent must fit positive int32");
    const auto columns  = width * batch;
    const auto channels = dimension(config.hidden_size);
    require_shape(inputs_.ids, DType::I32, {width, batch}, "Main IDs");
    require_shape(inputs_.cache_positions, DType::I32, {width, batch}, "Main cache positions");
    if (inputs_.rope_positions.ne[1] != 1 && inputs_.rope_positions.ne[1] != 3)
        throw std::invalid_argument("Main RoPE positions require one or three axes");
    require_shape(inputs_.rope_positions, DType::I32, {columns, inputs_.rope_positions.ne[1]},
                  "Main RoPE positions");
    require_shape(inputs_.kv_table_rows, DType::I32, {batch}, "Main KV table rows");
    if (inputs_.valid_columns.data)
        require_shape(inputs_.valid_columns, DType::I32, {batch}, "Main valid columns");
    require_shape(hidden_, DType::BF16, {channels, width, batch}, "Main hidden output");
    if (inputs_.input_embeddings)
        require_shape(*inputs_.input_embeddings, DType::BF16, {channels, width, batch},
                      "Main input embeddings");
    if (const auto* sequence = std::get_if<SequenceUpdate>(&update_)) {
        if (batch != 1) throw std::invalid_argument("SequenceUpdate requires one sequence");
        if (config.gdn && (sequence->source_offset < 0 || sequence->destination_offset < 0))
            throw std::invalid_argument("Main sequence State offsets are invalid");
    } else if (config.gdn) {
        require_shape(inputs_.state_source_offsets, DType::I64, {batch},
                      "Main source State offsets");
        if (std::holds_alternative<StepUpdate>(update_)) {
            if (width != 1) throw std::invalid_argument("StepUpdate requires one token per row");
            require_shape(inputs_.state_destination_offsets, DType::I64, {batch},
                          "Main destination State offsets");
        }
    }
    if (features) {
        const auto element_bytes = static_cast<std::int64_t>(dtype_size(DType::BF16));
        if (features->layers.empty() || !features->features.data ||
            features->features.dtype != DType::BF16 ||
            features->features.ne[0] !=
                std::int64_t(channels) * static_cast<std::int64_t>(features->layers.size()) ||
            features->features.nb[0] != element_bytes ||
            features->features.nb[1] < std::int64_t(features->features.ne[0]) * element_bytes)
            throw std::invalid_argument("Main feature sink has invalid geometry");
        if (features->residency_slots.data) {
            require_shape(features->residency_slots, DType::I32, {batch},
                          "Main feature residency slots");
            require_shape(inputs_.valid_columns, DType::I32, {batch}, "Main feature valid columns");
            if (features->features.ne[1] != width || features->features.ne[3] != 1)
                throw std::invalid_argument("Main feature sink has invalid sequence width");
        } else {
            if (features->features.ne[1] < columns || features->features.ne[2] != 1 ||
                features->features.ne[3] != 1)
                throw std::invalid_argument("Main compact feature sink has invalid capacity");
            if (features->positions.data &&
                (features->positions.dtype != DType::I32 || features->positions.numel() < columns ||
                 !features->positions.is_contiguous()))
                throw std::invalid_argument("Main feature position sink has invalid capacity");
        }
        for (const auto layer : features->layers)
            if (layer >= view_.parameters.text.layers.size())
                throw std::invalid_argument("Main feature layer is outside the model");
        features_ = *features;
    }
    const auto residual_channels =
        config.hyper_connection
            ? dimension(config.hidden_size * config.hyper_connection->count)
            : channels;
    residual_ = view_.workspace.alloc(DType::BF16, {residual_channels, columns});
    // A hyper-connected model keeps hc_count residual streams, so the residual is
    // hc_count times wider than hidden_size once FUSE-02d lands. The feature sink's
    // contract -- hidden_size rows per layer -- was written for a single-stream model,
    // and no draft checkpoint states what a hyper-connected one would train against.
    //
    // Refusing rather than reducing: truncation, a mean over the streams, and an hc_mix
    // are all different tensors, and none of them is what the not-yet-existing DFlash2
    // checkpoint would have been trained to consume. The width has to come from that
    // checkpoint's feature_projection columns, not from a guess made here.
    //
    // Qwen3.5 has no hyper_connection, so this never fires for it.
    if (features_ && config.hyper_connection) {
        throw std::invalid_argument(
            "Main feature sink is unsupported on a hyper-connected model: the residual is "
            "hc_count times hidden_size wide and no draft checkpoint defines the capture");
    }
}

void TextRun::prefix() {
    const auto& config = view_.parameters.profile->config.text;
    if (const auto& hc = config.hyper_connection) {
        auto scope = view_.workspace.scope();
        Tensor emb = view_.workspace.alloc(DType::BF16, {dimension(config.hidden_size), residual_.ne[1]});
        if (inputs_.input_embeddings) {
            const auto& embedding = *inputs_.input_embeddings;
            copy_bytes_async({emb.data, emb.bytes(), emb.device},
                             {embedding.data, embedding.bytes(), embedding.device}, view_.execution);
        } else {
            ops::embedding(inputs_.ids.view({residual_.ne[1]}),
                           view_.parameters.text.token_embedding, emb, view_.execution);
        }
        ops::qwen4_hc_expand(emb, static_cast<int>(hc->count), residual_, view_.execution);
        return;
    }
    if (inputs_.input_embeddings) {
        const auto& embedding = *inputs_.input_embeddings;
        copy_bytes_async({residual_.data, residual_.bytes(), residual_.device},
                         {embedding.data, embedding.bytes(), embedding.device}, view_.execution);
    } else {
        ops::embedding(inputs_.ids.view({residual_.ne[1]}), view_.parameters.text.token_embedding,
                       residual_, view_.execution);
    }
}

void TextRun::attention(const BlockParameters& block, std::uint32_t compact_layer,
                        const Tensor* hc_input, Tensor* hc_output) {
    auto& work        = view_.workspace;
    const auto cuda   = view_.execution;
    const auto& cfg   = view_.parameters.profile->config.text;
    const auto& attn  = *cfg.attention;
    const auto& p     = std::get<AttentionParameters>(block.mixer);
    const auto tokens = residual_.ne[1];
    const auto width  = inputs_.ids.ne[0];
    const auto batch  = inputs_.ids.ne[1];
    const auto dim    = dimension(attn.head_dim);
    const auto heads  = dimension(attn.num_attention_heads);
    const auto kv     = dimension(attn.num_key_value_heads);

    const auto projection = workspace::text_attention_projection(work, cfg, tokens);
    Tensor normalized     = hc_input ? *hc_input : projection.hidden;
    if (!hc_input) {
        ops::rmsnorm(residual_, block.input_norm, cfg.rms_norm_eps, true, normalized, cuda);
    }
    Tensor query = projection.query;
    Tensor gate  = projection.gate;
    Tensor key   = projection.key;
    Tensor value = projection.value;
    (view_.regions ? *view_.regions : default_regions()).attention(normalized, p, query, gate, key, value, work, cuda);
    query = query.view({dim, heads, tokens});
    gate  = gate.view({dim, heads, tokens});
    key   = key.view({dim, kv, tokens});
    value = value.view({dim, kv, tokens});

    const auto results = workspace::text_attention_results(work, cfg, tokens);
    Tensor q           = results.normalized_query.view({dim, heads, tokens});
    Tensor k           = results.normalized_key.view({dim, kv, tokens});
    Tensor a           = results.attention.view({dim, heads, tokens});
    ops::rmsnorm(query, p.query_norm, cfg.rms_norm_eps, true, q, cuda);
    ops::rmsnorm(key, p.key_norm, cfg.rms_norm_eps, true, k, cuda);
    text_rope(inputs_.rope_positions, *cfg.rope_parameters, q, k, cuda);
    Tensor qb = q.view({dim, heads, width, batch});
    Tensor kb = k.view({dim, kv, width, batch});
    Tensor vb = value.view({dim, kv, width, batch});
    Tensor ab = a.view({dim, heads, width, batch});
    const float attn_scale = static_cast<float>(1.0 / std::sqrt(double(attn.head_dim)));
    if (cfg.indexer && view_.indexer_cache && view_.state_images &&
        view_.state_images->has_indexer_tail()) {
        if (!p.index_qk_proj) {
            throw std::invalid_argument("QSA indexer weights missing on full-attention layer");
        }
        const auto& idx        = *cfg.indexer;
        const auto& regions    = view_.regions ? *view_.regions : default_regions();
        const auto qk_rows     = dimension((idx.num_heads + idx.num_kv_heads) * idx.head_dim);
        const auto k_dim       = dimension(idx.head_dim);
        const auto n_idx_heads = dimension(idx.num_heads);
        const auto rotary_dim  = dimension(cfg.rope_parameters->rotary_dim);
        const auto k_sel       = dimension(idx.visible_width());
        const auto max_groups  = dimension(
            (envelope_.max_visible_keys + idx.compress_ratio - 1) / idx.compress_ratio);
        Tensor dev_src_offsets = inputs_.state_source_offsets;
        Tensor dev_dst_offsets = inputs_.state_destination_offsets;
        resolve_state_offsets(dev_src_offsets, dev_dst_offsets);

        auto qsa_scope    = work.scope();
        Tensor qk_proj    = work.alloc(DType::BF16, {qk_rows, tokens});
        Tensor cos_sin    = work.alloc(DType::BF16, {2, rotary_dim, width, batch});
        Tensor q_rot      = work.alloc(DType::BF16, {k_dim, n_idx_heads, width, batch});
        Tensor raw_keys   = work.alloc(DType::BF16, {k_dim, width, batch});
        Tensor base_toks  = work.alloc(DType::I32, {batch});
        Tensor selection  = work.alloc(DType::I32, {k_sel, width, batch});
        Tensor scores_buf = work.alloc(DType::FP32, {max_groups, tokens});
        Tensor taken_buf  = work.alloc(DType::I8, {max_groups, tokens});

        regions.projections.linear(normalized, p.index_qk_proj->weight, qk_proj,
                                   p.index_qk_proj->policy, work, cuda);
        ops::qsa_rope_tables(inputs_.rope_positions, rotary_dim, cfg.rope_parameters->rope_theta,
                             cos_sin, cuda);
        ops::qsa_query_norm_rope(qk_proj, p.index_q_norm, cfg.rms_norm_eps, cos_sin, n_idx_heads,
                                 k_dim, rotary_dim, q_rot, raw_keys, cuda);
        if (std::holds_alternative<ReplayRecords>(update_) && view_.qsa_records.data) {
            if (batch != 1 || width > view_.qsa_records.ne[1] ||
                compact_layer >= view_.qsa_records.ne[2])
                throw std::invalid_argument("QSA verification record capacity is too small");
            const std::size_t head = static_cast<std::size_t>(k_dim);
            const std::size_t rot  = dimension(rotary_dim);
            const std::size_t block = (head + 2 * rot) * static_cast<std::size_t>(width);
            const std::size_t layer_base = static_cast<std::size_t>(compact_layer) * block * 2;
            Tensor raw_dst(static_cast<char*>(view_.qsa_records.data) + layer_base,
                           view_.qsa_records.device, DType::BF16,
                           {dimension(head), width, 1});
            copy_rows_async({raw_dst.data, raw_dst.bytes(), raw_dst.device}, head * 2,
                            {raw_keys.data, raw_keys.bytes(), raw_keys.device},
                            static_cast<std::size_t>(raw_keys.nb[1]), head * 2, width,
                            view_.execution);
            Tensor rot_src = cos_sin.view({dimension(2 * rot), width, 1});
            Tensor rot_dst(static_cast<char*>(view_.qsa_records.data) + layer_base +
                               static_cast<std::size_t>(head) * width * 2,
                           view_.qsa_records.device, DType::BF16,
                           {dimension(2 * rot), width, 1});
            copy_rows_async({rot_dst.data, rot_dst.bytes(), rot_dst.device}, 2 * rot * 2,
                            {rot_src.data, rot_src.bytes(), rot_src.device},
                            static_cast<std::size_t>(rot_src.nb[1]), 2 * rot * 2, width,
                            view_.execution);
        }
        ops::qsa_indexer_update_kv(
            raw_keys, cos_sin, inputs_.valid_columns, inputs_.kv_table_rows, p.index_k_norm,
            cfg.rms_norm_eps, view_.state_images->indexer_tail(compact_layer, dev_src_offsets),
            view_.state_images->indexer_tail(compact_layer, dev_dst_offsets),
            view_.state_images->indexer_tail_rotation(compact_layer, dev_src_offsets),
            view_.state_images->indexer_tail_rotation(compact_layer, dev_dst_offsets),
            view_.state_images->indexer_tail_count(compact_layer, dev_src_offsets),
            view_.state_images->indexer_tail_count(compact_layer, dev_dst_offsets),
            view_.state_images->indexer_committed_groups(compact_layer, dev_src_offsets),
            view_.state_images->indexer_committed_groups(compact_layer, dev_dst_offsets),
            view_.indexer_cache->batch_layer_view(compact_layer), base_toks, cuda);
        ops::qsa_indexer_select(q_rot, view_.indexer_cache->batch_layer_view(compact_layer),
                                base_toks, inputs_.valid_columns, inputs_.kv_table_rows,
                                dimension(idx.token_budget), dimension(idx.compress_ratio), k_sel,
                                scores_buf, taken_buf, selection, cuda);
        if (view_.qsa_selections) {
            std::vector<std::int32_t> host_sel(static_cast<std::size_t>(k_sel) * tokens);
            CUDA_CHECK(cudaStreamSynchronize(cuda.stream()));
            CUDA_CHECK(cudaMemcpy(host_sel.data(), selection.data,
                                  host_sel.size() * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost));
            view_.qsa_selections->push_back(std::move(host_sel));
        }
        ops::sparse_softmax_attention(
            qb, kb, vb, inputs_.cache_positions, inputs_.valid_columns, inputs_.kv_table_rows,
            selection, {dim, heads, kv}, attn_scale, view_.cache.batch_layer_view(compact_layer),
            work, ab, cuda);
    } else {
        ops::causal_softmax_attention(
            qb, kb, vb, inputs_.cache_positions, inputs_.valid_columns, inputs_.kv_table_rows,
            {dim, heads, kv}, attn_scale, view_.cache.batch_layer_view(compact_layer), envelope_,
            work, ab, cuda);
    }
    ops::sigmoid_mul(gate, a, cuda);
    const auto& regions = view_.regions ? *view_.regions : default_regions();
    Tensor a_flat       = a.view({dimension(attn.query_width()), tokens});
    if (hc_output) {
        if (view_.tp && view_.tp->enabled()) {
            Tensor partial = view_.tp->local_slot_tensor(0, tokens, residual_.device);
            regions.projections.linear(a_flat, p.output.weight, partial, p.output.policy, work, cuda);
            ops::p2p_sum_contribution_bf16(*view_.tp, 0, tokens, *hc_output, cuda);
        } else {
            regions.projections.linear(a_flat, p.output.weight, *hc_output, p.output.policy, work, cuda);
        }
    } else if (view_.tp && view_.tp->enabled()) {
        Tensor partial = view_.tp->local_slot_tensor(0, tokens, residual_.device);
        regions.projections.linear(a_flat, p.output.weight, partial, p.output.policy, work, cuda);
        ops::p2p_allreduce_residual_bf16(*view_.tp, 0, tokens, residual_, cuda);
    } else {
        regions.projections.add(a_flat, p.output.weight, residual_, p.output.policy, work, cuda);
    }
}

void TextRun::gdn(const BlockParameters& block, std::uint32_t compact_layer,
                  const Tensor* hc_input, Tensor* hc_output) {
    auto& work           = view_.workspace;
    const auto cuda      = view_.execution;
    const auto& cfg      = view_.parameters.profile->config.text;
    const auto& gdn      = *cfg.gdn;
    const auto& p        = std::get<GdnParameters>(block.mixer);
    const auto tokens    = residual_.ne[1];
    const auto width     = inputs_.ids.ne[0];
    const auto batch     = inputs_.ids.ne[1];
    const auto qh        = dimension(gdn.linear_num_key_heads);
    const auto vh        = dimension(gdn.linear_num_value_heads);
    const auto dk        = dimension(gdn.linear_key_head_dim);
    const auto dv        = dimension(gdn.linear_value_head_dim);
    const auto scale     = static_cast<float>(1.0 / std::sqrt(double(gdn.linear_key_head_dim)));
    const auto* sequence = std::get_if<SequenceUpdate>(&update_);
    const auto* replay   = std::get_if<ReplayRecords>(&update_);

    const auto control = workspace::gdn_control(work, cfg, tokens);
    Tensor h           = hc_input ? *hc_input : control.hidden;
    Tensor g           = control.g;
    Tensor beta        = control.beta;
    if (hc_input) {
        ops::gdn_control_proj(*hc_input, p.control, p.a_log, p.dt_bias, {g, beta}, work, cuda);
    } else {
        (view_.regions ? *view_.regions : default_regions()).gdn_control(residual_, block.input_norm, cfg.rms_norm_eps, p, h, g, beta, work, cuda);
    }

    const auto projection = workspace::gdn_projection(work, cfg, tokens);
    Tensor z              = projection.output_gate.view({dv, vh, tokens});
    Tensor qc             = projection.query;
    Tensor kc             = projection.key;
    Tensor vc             = projection.value;
    if (sequence) {
        Tensor qkv    = workspace::gdn_prefill_conv(work, cfg, tokens);
        Tensor z_flat = z.view({dimension(gdn.value_width()), tokens});
        (view_.regions ? *view_.regions : default_regions()).gdn_prefill(h, p, qkv, z_flat, work, cuda);
        Tensor source      = view_.states.conv_tensor(compact_layer, sequence->source_offset);
        Tensor destination = view_.states.conv_tensor(compact_layer, sequence->destination_offset);
        ops::causal_conv1d_silu_split(qkv, p.convolution, source, destination, qc, kc, vc, cuda);
    } else {
        Tensor projection_input = h.view({dimension(cfg.hidden_size), width, batch});
        Tensor query_output     = qc.view({dimension(gdn.key_width()), width, batch});
        Tensor key_output       = kc.view({dimension(gdn.key_width()), width, batch});
        Tensor value_output     = vc.view({dimension(gdn.value_width()), width, batch});
        Tensor gate_output      = z.view({dimension(gdn.value_width()), width, batch});
        const auto source = view_.states.layer_view(compact_layer, inputs_.state_source_offsets);
        if (replay) {
            const auto records = replay->records.layer(compact_layer, batch);
            Tensor conv_record = records.conv;
            (view_.regions ? *view_.regions : default_regions()).gdn_record(projection_input, p, source.conv, inputs_.valid_columns,
                                  conv_record, query_output, key_output, value_output, gate_output,
                                  work, cuda);
        } else {
            (view_.regions ? *view_.regions : default_regions()).gdn_update(
                projection_input, p, source.conv,
                view_.states.layer_view(compact_layer, inputs_.state_destination_offsets).conv,
                inputs_.valid_columns, query_output, key_output, value_output, gate_output, work,
                cuda);
        }
    }

    Tensor q = qc.view({dk, qh, tokens});
    Tensor k = kc.view({dk, qh, tokens});
    Tensor v = vc.view({dv, vh, tokens});
    Tensor o = workspace::gdn_recurrent_output(work, cfg, tokens).view({dv, vh, tokens});
    if (sequence) {
        Tensor source = view_.states.recurrent_tensor(compact_layer, sequence->source_offset);
        Tensor destination =
            view_.states.recurrent_tensor(compact_layer, sequence->destination_offset);
        ops::gated_delta_net(q, k, v, g, beta, scale, true, work, source, destination, o, cuda);
    } else {
        const auto source =
            view_.states.layer_view(compact_layer, inputs_.state_source_offsets).recurrent;
        Tensor qb = q.view({dk, qh, width, batch});
        Tensor kb = k.view({dk, qh, width, batch});
        Tensor vb = v.view({dv, vh, width, batch});
        Tensor gb = g.view({vh, width, batch});
        Tensor bb = beta.view({vh, width, batch});
        Tensor ob = o.view({dv, vh, width, batch});
        if (replay) {
            const auto records = replay->records.layer(compact_layer, batch);
            if (replay->previous) {
                const auto previous = replay->previous->layer(compact_layer, batch);
                ops::gated_delta_net_replay_commit_and_record(
                    qb, kb, vb, gb, bb, scale, source, inputs_.valid_columns,
                    {previous.key, previous.value, previous.gate},
                    replay->previous_offsets, replay->committed_columns,
                    {records.key, records.value, records.gate}, ob, cuda);
            } else {
                ops::gated_delta_net_replay_record(
                    qb, kb, vb, gb, bb, scale, source, inputs_.valid_columns,
                    {records.key, records.value, records.gate}, ob, cuda);
            }
        } else {
            ops::gated_delta_net_batch_update(
                qb, kb, vb, gb, bb, scale, true, source,
                view_.states.layer_view(compact_layer, inputs_.state_destination_offsets).recurrent,
                ob, cuda);
        }
    }

    Tensor normalized = workspace::gdn_normalized_output(work, cfg, tokens).view({dv, vh, tokens});
    if (cfg.architecture == Architecture::Qwen4Moe) {
        ops::sigmoid_gated_rmsnorm(o, p.norm, z, cfg.rms_norm_eps, normalized, cuda);
    } else {
        ops::silu_gated_rmsnorm(o, p.norm, z, cfg.rms_norm_eps, normalized, cuda);
    }
    const auto trace_gdn = [&](const Tensor& value) {
        if (compact_layer != 0 || !view_.gdn_trace) return;
        {
            std::vector<std::uint16_t> snapshot(
                static_cast<std::size_t>(value.bytes()) / 2);
            CUDA_CHECK(cudaMemcpyAsync(snapshot.data(), value.data, value.bytes(),
                                       cudaMemcpyDeviceToHost, cuda.stream()));
            CUDA_CHECK(cudaStreamSynchronize(cuda.stream()));
            view_.gdn_trace->push_back(std::move(snapshot));
        }
    };
    trace_gdn(h);
    trace_gdn(qc);
    trace_gdn(z);
    trace_gdn(o);
    trace_gdn(normalized);
    const auto& regions = view_.regions ? *view_.regions : default_regions();
    Tensor norm_flat    = normalized.view({dimension(gdn.value_width()), tokens});
    if (hc_output) {
        if (view_.tp && view_.tp->enabled()) {
            Tensor partial = view_.tp->local_slot_tensor(0, tokens, residual_.device);
            regions.projections.linear(norm_flat, p.output.weight, partial, p.output.policy, work, cuda);
            trace_gdn(partial);
            ops::p2p_sum_contribution_bf16(*view_.tp, 0, tokens, *hc_output, cuda);
            trace_gdn(*hc_output);
        } else {
            regions.projections.linear(norm_flat, p.output.weight, *hc_output, p.output.policy, work, cuda);
            trace_gdn(*hc_output);
        }
    } else if (view_.tp && view_.tp->enabled()) {
        Tensor partial = view_.tp->local_slot_tensor(0, tokens, residual_.device);
        regions.projections.linear(norm_flat, p.output.weight, partial, p.output.policy, work, cuda);
        trace_gdn(partial);
        ops::p2p_allreduce_residual_bf16(*view_.tp, 0, tokens, residual_, cuda);
        trace_gdn(residual_);
    } else {
        regions.projections.add(norm_flat, p.output.weight, residual_, p.output.policy, work, cuda);
        trace_gdn(residual_);
    }
}

ops::MoeExecutionHints TextRun::next_projection_hints(std::uint32_t layer) const {
    const auto next = std::size_t(layer) + 1;
    return next < view_.parameters.text.layers.size()
               ? view_.parameters.text.layers[next].projection_prefetch
               : ops::MoeExecutionHints{};
}

void TextRun::resolve_state_offsets(Tensor& dev_src_offsets, Tensor& dev_dst_offsets) {
    if (const auto* seq = std::get_if<SequenceUpdate>(&update_);
        seq && (!dev_src_offsets.data || dev_src_offsets.device != residual_.device)) {
        dev_src_offsets = view_.workspace.alloc(DType::I64, {1});
        dev_dst_offsets = view_.workspace.alloc(DType::I64, {1});
        CUDA_CHECK(cudaMemcpyAsync(dev_src_offsets.data, &seq->source_offset, sizeof(std::int64_t),
                                   cudaMemcpyHostToDevice, view_.execution.stream()));
        CUDA_CHECK(cudaMemcpyAsync(dev_dst_offsets.data, &seq->destination_offset,
                                   sizeof(std::int64_t), cudaMemcpyHostToDevice,
                                   view_.execution.stream()));
    }
}

void TextRun::ple(std::uint32_t layer, std::uint32_t compact_ple) {
    const auto& config = view_.parameters.profile->config.text;
    const auto& block  = view_.parameters.text.layers.at(layer);
    if (!block.ple) return;
    const auto& regions = view_.regions ? *view_.regions : default_regions();
    if (!regions.ple_gate)
        throw std::logic_error("PLE gate region is not bound");
    if (!config.ple || !config.hyper_connection) {
        throw std::invalid_argument("PLE layer requires PLE and hyper-connection config");
    }
    if (!inputs_.ple_embeddings) {
        throw std::invalid_argument("TextInputs::ple_embeddings is required for PLE layers");
    }
    if (!view_.state_images || !view_.state_images->has_ple_conv()) {
        throw std::invalid_argument("TextExecutionView::state_images with PLE state is required");
    }
    const auto& ple_cfg   = *config.ple;
    const auto& hc        = *config.hyper_connection;
    const auto& p         = *block.ple;
    const auto hidden     = dimension(config.hidden_size);
    const auto streams    = dimension(hc.count);
    const auto wide       = hidden * streams;
    const auto embed      = dimension(ple_cfg.embed_dim);
    const auto width      = inputs_.ids.ne[0];
    const auto batch      = inputs_.ids.ne[1];
    const auto tokens     = residual_.ne[1];
    const auto ple_layers = static_cast<std::int64_t>(ple_cfg.layer_ids.size());

    const Tensor& ple_src = *inputs_.ple_embeddings;
    if (!ple_src.data || ple_src.device != residual_.device || ple_src.dtype != DType::BF16 ||
        !ple_src.is_contiguous() || ple_src.ne[0] != embed || ple_src.ne[1] != width ||
        ple_src.ne[2] != batch || (ple_src.ne[3] != 1 && ple_src.ne[3] != ple_layers)) {
        throw std::invalid_argument("TextInputs::ple_embeddings has invalid shape or storage");
    }
    const std::size_t layer_bytes =
        static_cast<std::size_t>(embed) * tokens * dtype_size(DType::BF16);
    const std::size_t byte_offset =
        ple_src.ne[3] == 1 ? 0 : static_cast<std::size_t>(compact_ple) * layer_bytes;
    Tensor ple_emb(static_cast<char*>(ple_src.data) + byte_offset, residual_.device, DType::BF16,
                   {embed, tokens});

    auto scope          = view_.workspace.scope();
    Tensor key_proj_out = view_.workspace.alloc(DType::BF16, {wide, tokens});
    Tensor val_proj_out = view_.workspace.alloc(DType::BF16, {hidden, tokens});
    Tensor gated        = view_.workspace.alloc(DType::BF16, {hidden, streams, width, batch});
    const bool replay = std::holds_alternative<ReplayRecords>(update_);
    Tensor conv_records = replay && view_.ple_records.data
        ? view_.ple_records
        : view_.workspace.alloc(DType::BF16, {wide, width, batch});
    Tensor rec_offsets  = view_.workspace.alloc(DType::I32, {batch});
    CUDA_CHECK(cudaMemsetAsync(rec_offsets.data, 0, rec_offsets.bytes(), view_.execution.stream()));

    regions.projections.linear(ple_emb, p.key_proj.weight, key_proj_out, p.key_proj.policy,
                               view_.workspace, view_.execution);
    regions.projections.linear(ple_emb, p.value_proj.weight, val_proj_out, p.value_proj.policy,
                               view_.workspace, view_.execution);

    Tensor valid_cols = inputs_.valid_columns;
    if (!valid_cols.data) {
        valid_cols = view_.workspace.alloc(DType::I32, {batch});
        const std::int32_t valid_width = static_cast<std::int32_t>(width);
        std::vector<std::int32_t> host_valid(static_cast<std::size_t>(batch), valid_width);
        CUDA_CHECK(cudaMemcpyAsync(valid_cols.data, host_valid.data(), valid_cols.bytes(),
                                   cudaMemcpyHostToDevice, view_.execution.stream()));
    }
    Tensor dev_src_offsets = inputs_.state_source_offsets;
    Tensor dev_dst_offsets = inputs_.state_destination_offsets;
    resolve_state_offsets(dev_src_offsets, dev_dst_offsets);

    Tensor res_4d = residual_.view({hidden, streams, width, batch});
    ops::PleProjectionView proj{key_proj_out.view({hidden, streams, width, batch}),
                                val_proj_out.view({hidden, width, batch})};
    // The checkpoint stores these offset norms as flat [H * C] BF16 tensors. The PLE gate
    // consumes one [H]-wide weight per stream, so expose the same contiguous payload with
    // the shape stated by the public kernel contract.
    const Tensor norm_key   = p.norm_key.view({hidden, streams});
    const Tensor norm_query = p.norm_query.view({hidden, streams});
    const Tensor norm_conv  = p.norm_conv.view({hidden, streams});
    ops::PleGateParameters gate_params{norm_key, norm_query, norm_conv, config.rms_norm_eps};
    ops::PleBatchView batch_view{valid_cols};
    ops::PleConvRecordWindowView rec_win{conv_records, rec_offsets};

    regions.ple_gate(proj, res_4d, gate_params, batch_view, rec_win, gated, view_.execution);

    StateFieldView src_state = view_.state_images->ple_conv(compact_ple, dev_src_offsets);
    StateFieldView dst_state = view_.state_images->ple_conv(compact_ple, dev_dst_offsets);
    ops::ple_conv_add(res_4d, gated, p.conv_kernel, batch_view,
                      ops::ConstPleConvStateView(src_state), rec_win, res_4d, view_.execution);
    if (!replay) {
        ops::ple_state_extract(ops::ConstPleConvStateView(src_state),
                               ops::PleConvRecordReadView{conv_records, valid_cols}, valid_cols,
                               ops::PleConvStateView{dst_state}, view_.execution);
    }
}

void TextRun::mixer(std::uint32_t layer) {
    const auto& config  = view_.parameters.profile->config.text;
    const auto& block   = view_.parameters.text.layers.at(layer);
    const bool full     = config.layer_types[layer] == MixerKind::FullAttention;
    const bool sequence = is_sequence(update_);
    nvtx::ScopedRange range(
        full ? (sequence ? nvtx::Name::PrefillAttention : nvtx::Name::VerifyAttention)
             : (sequence ? nvtx::Name::PrefillGdn : nvtx::Name::VerifyGdn),
        full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
    auto scope         = view_.workspace.scope();
    const auto compact = config.compact_layer_indices[layer];
    if (const auto& hc = config.hyper_connection) {
        if (!block.attn_hyper_connection) {
            throw std::invalid_argument(
                "Attention hyper_connection weights missing on hyper-connected layer");
        }
        const auto& attn_hc = *block.attn_hyper_connection;
        const auto tokens   = residual_.ne[1];
        Tensor mixed =
            view_.workspace.alloc(DType::BF16, {dimension(config.hidden_size), tokens});
        Tensor block_out =
            view_.workspace.alloc(DType::BF16, {dimension(config.hidden_size), tokens});
        Tensor inject = view_.workspace.alloc(DType::FP32, {dimension(hc->count), tokens});
        ops::qwen4_hc_mix(residual_, attn_hc.norm, config.rms_norm_eps,
                          attn_hc.input_mix_down.weight, attn_hc.input_mix_up.weight,
                          attn_hc.block_inject, static_cast<int>(hc->count), view_.workspace, mixed,
                          inject, view_.execution);
        if (full)
            attention(block, compact, &mixed, &block_out);
        else
            gdn(block, compact, &mixed, &block_out);
        ops::qwen4_hc_combine(block_out, inject, static_cast<int>(hc->count), residual_,
                              view_.execution);
        return;
    }
    if (full)
        attention(block, compact);
    else
        gdn(block, compact);
}

void TextRun::post_mixer(std::uint32_t layer) {
    const auto& config  = view_.parameters.profile->config.text;
    const auto& block   = view_.parameters.text.layers.at(layer);
    const auto& regions = view_.regions ? *view_.regions : default_regions();
    nvtx::ScopedRange range(is_sequence(update_) ? nvtx::Name::PrefillPostMixer
                                                 : nvtx::Name::VerifyPostMixer,
                            nvtx::Category::PostMixer, layer);
    auto scope = view_.workspace.scope();
    if (const auto& hc = config.hyper_connection) {
        if (!block.mlp_hyper_connection) {
            throw std::invalid_argument(
                "MLP hyper_connection weights missing on hyper-connected layer");
        }
        const auto& mlp_hc = *block.mlp_hyper_connection;
        const auto tokens  = residual_.ne[1];
        Tensor mixed =
            view_.workspace.alloc(DType::BF16, {dimension(config.hidden_size), tokens});
        Tensor block_out =
            view_.workspace.alloc(DType::BF16, {dimension(config.hidden_size), tokens});
        Tensor inject = view_.workspace.alloc(DType::FP32, {dimension(hc->count), tokens});
        ops::qwen4_hc_mix(residual_, mlp_hc.norm, config.rms_norm_eps,
                          mlp_hc.input_mix_down.weight, mlp_hc.input_mix_up.weight,
                          mlp_hc.block_inject, static_cast<int>(hc->count), view_.workspace, mixed,
                          inject, view_.execution);
        const auto* parameters = std::get_if<moe::Parameters>(&block.ffn);
        if (!parameters) {
            throw std::invalid_argument("Dense MLP is unsupported on hyper-connected models");
        }
        if (view_.tp && view_.tp->enabled()) {
            Tensor partial = view_.tp->local_slot_tensor(1, tokens, residual_.device);
            regions.routed(mixed, *parameters, parameters->resident, ops::MoeEpilogue::Write,
                           partial, view_.workspace, view_.execution, next_projection_hints(layer));
            ops::p2p_sum_contribution_bf16(*view_.tp, 1, tokens, block_out, view_.execution);
        } else {
            regions.routed(mixed, *parameters, parameters->resident, ops::MoeEpilogue::Write,
                           block_out, view_.workspace, view_.execution,
                           next_projection_hints(layer));
        }
        ops::qwen4_hc_combine(block_out, inject, static_cast<int>(hc->count), residual_,
                              view_.execution);
        return;
    }
    Tensor h   = workspace::post_mixer_hidden(view_.workspace, config, residual_.ne[1]);
    if (const auto* dense = std::get_if<DenseParameters>(&block.ffn)) {
        regions.dense(residual_, *dense, residual_, DenseMlpUse::Text, view_.workspace,
                      view_.execution, &block.post_attention_norm, &h, config.rms_norm_eps,
                      &regions.projections, view_.tp);
    } else {
        ops::rmsnorm(residual_, block.post_attention_norm, config.rms_norm_eps, true, h, view_.execution);
        const auto& parameters = std::get<moe::Parameters>(block.ffn);
        regions.routed(
            h, parameters, parameters.resident, ops::MoeEpilogue::AddResidual, residual_,
            view_.workspace, view_.execution, next_projection_hints(layer));
    }
}

void TextRun::capture_features(std::uint32_t layer) {
    if (!features_) return;
    // The copy below derives its per-layer stride from residual_.ne[0]. On a
    // hyper-connected model that is hc_count * hidden_size while the sink was allocated
    // for hidden_size, so `feature * residual_.ne[0]` would index past the sink and the
    // row width would overrun the target. The constructor refuses this combination; this
    // second check is here because the guillotine is the arithmetic below, not the option.
    if (view_.parameters.profile->config.text.hyper_connection) {
        throw std::invalid_argument(
            "Main feature capture is unsupported on a hyper-connected model");
    }
    const auto found = std::find(features_->layers.begin(), features_->layers.end(), layer);
    if (found == features_->layers.end()) return;
    const auto feature = static_cast<std::int32_t>(found - features_->layers.begin());
    Tensor target      = features_->features.slice(0, feature * residual_.ne[0], residual_.ne[0]);
    if (features_->residency_slots.data) {
        Tensor source = residual_.view({residual_.ne[0], inputs_.ids.ne[0], inputs_.ids.ne[1]});
        ops::scatter_bf16_batch(source, features_->residency_slots, inputs_.valid_columns, target,
                                view_.execution);
    } else {
        const auto bytes  = std::size_t(residual_.ne[0]) * dtype_size(DType::BF16);
        const auto extent = std::size_t(residual_.ne[1] - 1) * target.nb[1] + bytes;
        copy_rows_async({target.data, extent, target.device}, target.nb[1],
                        {residual_.data, residual_.bytes(), residual_.device}, residual_.nb[1],
                        bytes, residual_.ne[1], view_.execution);
    }
}

void TextRun::finish() {
    if (features_ && !features_->residency_slots.data && features_->positions.data) {
        const auto bytes = std::size_t(residual_.ne[1]) * sizeof(std::int32_t);
        copy_bytes_async({features_->positions.data, bytes, features_->positions.device},
                         {inputs_.cache_positions.data, bytes, inputs_.cache_positions.device},
                         view_.execution);
    }
    const auto& text = view_.parameters.text;
    const auto& config = view_.parameters.profile->config.text;
    Tensor hidden = hidden_.view({dimension(config.hidden_size), residual_.ne[1]});
    if (const auto& hc = config.hyper_connection) {
        if (view_.conditioning_hidden.data) {
            if (view_.conditioning_hidden.bytes() != residual_.bytes()) {
                throw std::invalid_argument("TextRun: conditioning_hidden size mismatch");
            }
            CUDA_CHECK(cudaMemcpyAsync(view_.conditioning_hidden.data, residual_.data,
                                       residual_.bytes(), cudaMemcpyDeviceToDevice,
                                       view_.execution.stream()));
        }
        const auto& mixer = text.hyper_connection_mixer.value();
        ops::qwen4_final_mix(residual_, mixer.norm, config.rms_norm_eps,
                            {mixer.input_mix_down.weight, mixer.input_mix_up.weight},
                            dimension(hc->count), view_.workspace, hidden, view_.execution);
    } else {
        ops::rmsnorm(residual_, text.final_norm, config.rms_norm_eps, true, hidden, view_.execution);
    }
}

void TextRun::execute() {
    const auto& config = view_.parameters.profile->config.text;
    const auto& hc = config.hyper_connection;
    if (hc && residual_.ne[0] != std::uint64_t(hc->count) * config.hidden_size)
        throw std::invalid_argument("Qwen4 text execution requires a multi-stream residual");
    prefix();
    std::uint32_t compact_ple = 0;
    const bool layer_trace = view_.layer_trace != nullptr;
    const auto trace_residual = [&] {
        if (!layer_trace) return;
        std::vector<std::uint16_t> snapshot(static_cast<std::size_t>(residual_.bytes()) / 2);
        CUDA_CHECK(cudaMemcpyAsync(snapshot.data(), residual_.data, residual_.bytes(),
                                   cudaMemcpyDeviceToHost, view_.execution.stream()));
        CUDA_CHECK(cudaStreamSynchronize(view_.execution.stream()));
        view_.layer_trace->push_back(std::move(snapshot));
    };
    for (std::uint32_t layer = 0; layer < view_.parameters.text.layers.size(); ++layer) {
        if (view_.parameters.text.layers[layer].ple) {
            ple(layer, compact_ple++);
        }
        trace_residual();
        mixer(layer);
        trace_residual();
        post_mixer(layer);
        capture_features(layer);
        trace_residual();
    }
    finish();
}


} // namespace shifter_native::models::qwen3_5::execution
