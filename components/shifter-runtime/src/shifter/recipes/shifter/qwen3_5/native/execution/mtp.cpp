#include "shifter/recipes/shifter/qwen3_5/native/execution/mtp.h"

#include "shifter/recipes/types/cuda/native/core/layout.h"
#include "shifter/recipes/types/cuda/native/core/nvtx.h"
#include "shifter/recipes/types/cuda/native/core/transfer.h"
#include "shifter/regions/shifter/qwen3_5/cuda/attention.h"
#include "shifter/recipes/shifter/qwen3_5/native/execution/workspace.h"
#include "shifter/recipes/shifter/qwen3_5/native/state/decoder_state.h"
#include "shifter/recipes/shifter/qwen3_5/native/state/state_image.h"
#include "shifter/native/include/shifter_native/ops/argmax.h"
#include "shifter/native/include/shifter_native/ops/embedding.h"
#include "shifter/native/include/shifter_native/ops/gated_residual.h"
#include "shifter/native/include/shifter_native/ops/linear_split.h"
#include "shifter/native/include/shifter_native/ops/indexing.h"
#include "shifter/native/include/shifter_native/ops/qsa_indexer.h"
#include "shifter/native/include/shifter_native/ops/residual_add.h"
#include "shifter/native/include/shifter_native/ops/rmsnorm.h"
#include "shifter/native/include/shifter_native/ops/sigmoid_mul.h"
#include "shifter/native/include/shifter_native/ops/sparse_softmax_attention.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace shifter_native::models::qwen3_5::execution {
namespace {

void require_tensor(const Tensor& tensor, DType dtype, std::initializer_list<std::int32_t> shape,
                    Device device, const char* name) {
    if (tensor.dtype != dtype || tensor.device != device || !tensor.data ||
        !tensor.is_contiguous()) {
        throw std::invalid_argument(std::string("MTP: invalid ") + name);
    }
    std::size_t axis = 0;
    for (const auto extent : shape) {
        if (tensor.ne[axis++] != extent) {
            throw std::invalid_argument(std::string("MTP: invalid ") + name + " shape");
        }
    }
    for (; axis < 4; ++axis) {
        if (tensor.ne[axis] != 1) {
            throw std::invalid_argument(std::string("MTP: invalid ") + name + " shape");
        }
    }
}

const MtpParameters& require_mtp(const Parameters& parameters) {
    if (!parameters.mtp) { throw std::logic_error("MTP parameters were not selected"); }
    return *parameters.mtp;
}

bool is_qwen4_mtp(const MtpParameters& parameters) {
    return parameters.hyper_connection_mixer.has_value();
}

void require_qwen4_parameters(const MtpParameters& parameters) {
    if (!parameters.e_proj || !parameters.h_proj || !parameters.hyper_connection_mixer ||
        !parameters.attn_hyper_connection || !parameters.mlp_hyper_connection ||
        !parameters.index_qk_proj || !parameters.index_q_norm.data ||
        !parameters.index_k_norm.data) {
        throw std::logic_error("Qwen4 MTP parameters are incomplete");
    }
    if (parameters.input_projection || parameters.input_norm.data ||
        parameters.post_attention_norm.data || parameters.final_norm.data) {
        throw std::logic_error("Qwen4 MTP parameters contain Qwen3.5-only tensors");
    }
    if (!std::holds_alternative<moe::Parameters>(parameters.ffn)) {
        throw std::invalid_argument("Qwen4 MTP requires routed and shared MoE");
    }
}

void require_hyper_connection(const HyperConnectionParameters& parameters, const char* name,
                              bool injection) {
    if (!parameters.norm.data || !parameters.input_mix_down.weight.qdata ||
        !parameters.input_mix_up.weight.qdata || (injection && !parameters.block_inject.data)) {
        throw std::logic_error(std::string("Qwen4 MTP ") + name + " parameters are incomplete");
    }
}

void require_qwen4_attention_state(const MtpExecutionView& state);
void require_qwen4_offsets(const MtpInputs& inputs);

std::int32_t validate_inputs(MtpExecutionView state, const MtpInputs& inputs) {
    const auto& config = state.parameters.profile->config.text;
    const auto& mtp    = require_mtp(state.parameters);
    const auto width   = inputs.ids.ne[0];
    const auto batch   = inputs.ids.ne[1];
    if (width <= 0 || batch <= 0) {
        throw std::invalid_argument("MTP: width and batch must be positive");
    }
    const auto columns = dimension(static_cast<std::uint64_t>(width) * batch);
    const auto hidden  = dimension(config.hidden_size);
    const auto device  = state.execution.device();
    const bool qwen4   = is_qwen4_mtp(mtp);
    if (qwen4 && (!config.hyper_connection || config.hyper_connection->count == 0 ||
                  !config.indexer || !config.attention || !config.rope_parameters)) {
        throw std::logic_error("Qwen4 MTP config is incomplete");
    }
    const auto streams =
        qwen4 ? dimension(config.hyper_connection->count) : std::int32_t{1};
    const auto conditioning_width =
        dimension(config.hidden_size * static_cast<std::uint64_t>(streams));
    require_tensor(inputs.ids, DType::I32, {width, batch}, device, "ids");
    require_tensor(inputs.conditioning, DType::BF16, {conditioning_width, width, batch}, device,
                   "conditioning");
    require_tensor(inputs.cache_positions, DType::I32, {width, batch}, device, "cache positions");
    require_tensor(inputs.valid_columns, DType::I32, {batch}, device, "valid columns");
    require_tensor(inputs.kv_table_rows, DType::I32, {batch}, device, "KV table rows");
    if (inputs.indexer_kv_table_rows.data) {
        require_tensor(inputs.indexer_kv_table_rows, DType::I32, {batch}, device,
                       "indexer KV table rows");
    }
    const auto axes = inputs.rope_positions.ne[1];
    if (axes != 1 && axes != 3) {
        throw std::invalid_argument("MTP: RoPE positions require one or three axes");
    }
    require_tensor(inputs.rope_positions, DType::I32, {columns, axes}, device, "RoPE positions");
    if (inputs.input_embeddings) {
        require_tensor(*inputs.input_embeddings, DType::BF16, {hidden, width, batch}, device,
                       "input embeddings");
    }
    if (qwen4) {
        require_qwen4_attention_state(state);
        require_qwen4_offsets(inputs);
        if (inputs.state_offsets.data) {
            require_tensor(inputs.state_offsets, DType::I64, {batch}, device, "state offsets");
        }
        if (inputs.state_destination_offsets.data) {
            require_tensor(inputs.state_destination_offsets, DType::I64, {batch}, device,
                           "destination state offsets");
        }
    }
    return columns;
}

void require_qwen4_offsets(const MtpInputs& inputs) {
    if (!inputs.state_offsets.data && !inputs.state_destination_offsets.data) {
        throw std::invalid_argument("Qwen4 MTP requires state offsets");
    }
}

void require_qwen4_attention_state(const MtpExecutionView& state) {
    if (!state.indexer_cache || !state.state_images ||
        !state.state_images->has_mtp_indexer_tail()) {
        throw std::logic_error("Qwen4 MTP requires an independent QSA indexer state");
    }
    if (state.indexer_layer != 0) {
        throw std::invalid_argument("Qwen4 MTP indexer layer must be zero");
    }
}

Tensor source_state_offsets(const MtpInputs& inputs) {
    return inputs.state_offsets.data ? inputs.state_offsets : inputs.state_destination_offsets;
}

Tensor destination_state_offsets(const MtpInputs& inputs) {
    return inputs.state_destination_offsets.data ? inputs.state_destination_offsets
                                                 : inputs.state_offsets;
}

Tensor indexer_table_rows(const MtpInputs& inputs) {
    return inputs.indexer_kv_table_rows.data ? inputs.indexer_kv_table_rows
                                             : inputs.kv_table_rows;
}

PagedPlaneView mtp_indexer_rows(const MtpExecutionView& state) {
    if (!state.indexer_cache) throw std::logic_error("Qwen4 MTP indexer cache is missing");
    if (state.indexer_layer != 0) {
        throw std::invalid_argument("Qwen4 MTP indexer layer must be zero");
    }
    if (state.indexer_row_count == 0) {
        return state.indexer_cache->batch_layer_view(0);
    }
    return state.indexer_cache->batch_layer_view(
        PagedKeyCacheRange{state.indexer_row_begin, state.indexer_row_count}, 0);
}

workspace::MtpStemRoots mtp_stem(MtpExecutionView state, const MtpInputs& inputs,
                                 std::int32_t columns) {
    const auto& parameters = require_mtp(state.parameters);
    const auto& config     = state.parameters.profile->config.text;
    auto roots =
        workspace::mtp_stem(state.workspace, config, columns, inputs.input_embeddings == nullptr);
    Tensor embedding = roots.embedding;
    if (inputs.input_embeddings) {
        embedding = inputs.input_embeddings->view({dimension(config.hidden_size), columns});
    } else {
        ops::embedding(inputs.ids.view({columns}), state.parameters.text.token_embedding, embedding,
                       state.execution);
    }
    ops::rmsnorm(embedding, parameters.embedding_norm, config.rms_norm_eps, true,
                 roots.normalized_embedding, state.execution);
    ops::rmsnorm(inputs.conditioning.view({dimension(config.hidden_size), columns}),
                 parameters.hidden_norm, config.rms_norm_eps, true, roots.normalized_hidden,
                 state.execution);
    ops::concat_bf16_features(roots.normalized_embedding, roots.normalized_hidden,
                              roots.packed_input, state.execution);
    if (!parameters.input_projection) {
        throw std::logic_error("Qwen4 MTP execution is not yet implemented");
    }
    ops::linear(roots.packed_input, parameters.input_projection->weight, roots.residual,
                parameters.input_projection->policy, state.workspace, state.execution);
    ops::rmsnorm(roots.residual, parameters.input_norm, config.rms_norm_eps, true,
                 roots.attention_hidden, state.execution);
    return roots;
}

workspace::MtpQwen4StemRoots mtp_qwen4_stem(MtpExecutionView state, const MtpInputs& inputs,
                                           std::int32_t columns) {
    const auto& parameters = require_mtp(state.parameters);
    const auto& config     = state.parameters.profile->config.text;
    require_qwen4_parameters(parameters);
    const auto hidden  = dimension(config.hidden_size);
    const auto streams = dimension(config.hyper_connection->count);
    auto roots = workspace::mtp_qwen4_stem(state.workspace, config, columns,
                                           inputs.input_embeddings == nullptr);
    Tensor embedding = roots.embedding;
    if (inputs.input_embeddings) {
        embedding = inputs.input_embeddings->view({hidden, columns});
    } else {
        ops::embedding(inputs.ids.view({columns}), state.parameters.text.token_embedding, embedding,
                       state.execution);
    }
    ops::rmsnorm(embedding, parameters.embedding_norm, config.rms_norm_eps, true,
                 roots.normalized_embedding, state.execution);
    ops::linear(roots.normalized_embedding, parameters.e_proj->weight,
                roots.embedding_projection, parameters.e_proj->policy, state.workspace,
                state.execution);
    const auto row_bytes = std::size_t(hidden) * sizeof(std::uint16_t);
    const auto pitch = row_bytes * streams;
    const auto packed_bytes = row_bytes * columns;
    for (std::int32_t stream = 0; stream < streams; ++stream) {
        const auto offset = row_bytes * stream;
        const auto device = state.execution.device();
        const auto* input = static_cast<const std::byte*>(inputs.conditioning.data) + offset;
        auto* output = static_cast<std::byte*>(roots.residual.data) + offset;
        const auto span_bytes = (columns - 1) * pitch + row_bytes;
        copy_rows_async({roots.stream_input.data, packed_bytes, device}, row_bytes,
                        {input, span_bytes, device}, pitch, row_bytes, columns, state.execution);
        Tensor gain = parameters.hidden_norm.slice(0, stream * hidden, hidden);
        ops::rmsnorm(roots.stream_input, gain, config.rms_norm_eps, true,
                     roots.normalized_hidden, state.execution);
        ops::linear(roots.normalized_hidden, parameters.h_proj->weight, roots.stream_projection,
                    parameters.h_proj->policy, state.workspace, state.execution);
        copy_rows_async({output, span_bytes, device}, pitch,
                        {roots.stream_projection.data, packed_bytes, device}, row_bytes,
                        row_bytes, columns, state.execution);
    }
    ops::qwen4_hc_expand(roots.embedding_projection, dimension(streams),
                         roots.broadcast_embedding, state.execution);
    ops::residual_add(roots.broadcast_embedding, roots.residual, state.execution);
    return roots;
}

void qwen4_attention(const Tensor& hidden, const MtpInputs& inputs,
                     const MtpExecutionView& state, const MtpParameters& parameters,
                     const TextConfig& config, Tensor& block_output, std::int32_t width,
                     std::int32_t batch,
                     ops::CausalAttentionExecutionEnvelope attention_envelope,
                     ops::KVCacheAppendPrefixExecutionEnvelope write_envelope, bool select) {
    auto& workspace      = state.workspace;
    const auto execution = state.execution;
    const auto& regions  = state.regions ? *state.regions : default_regions();
    const auto columns    = width * batch;
    const auto& attention = *config.attention;
    const auto& indexer   = *config.indexer;
    const auto head_dim   = dimension(attention.head_dim);
    const auto heads      = dimension(attention.num_attention_heads);
    const auto kv_heads   = dimension(attention.num_key_value_heads);
    const auto rotary_dim = dimension(config.rope_parameters->rotary_dim);
    const auto geometry   = ops::AttentionHeadGeometry{head_dim, heads, kv_heads};
    auto projection = workspace::mtp_attention_projection(workspace, config, columns);
    mtp_projection(hidden, parameters.projection, attention, projection.query, projection.gate,
                   projection.key, projection.value, workspace, execution);
    Tensor query = projection.query.view({head_dim, heads, columns});
    Tensor key   = projection.key.view({head_dim, kv_heads, columns});
    Tensor normalized_query = workspace.alloc(DType::BF16, {head_dim, heads, columns});
    Tensor normalized_key   = workspace.alloc(DType::BF16, {head_dim, kv_heads, columns});
    ops::rmsnorm(query, parameters.query_norm, config.rms_norm_eps, true, normalized_query,
                 execution);
    ops::rmsnorm(key, parameters.key_norm, config.rms_norm_eps, true, normalized_key, execution);
    text_rope(inputs.rope_positions, *config.rope_parameters, normalized_query, normalized_key,
              execution);
    if (!select) {
        ops::kv_cache_append_prefix(
            normalized_key.view({head_dim, kv_heads, width, batch}),
            projection.value.view({head_dim, kv_heads, width, batch}), inputs.cache_positions,
            inputs.valid_columns, inputs.kv_table_rows, write_envelope, state.cache, execution);
    }

    auto roots = workspace::mtp_qwen4_attention(workspace, config, width, batch,
                                                 attention_envelope.max_visible_keys);
    regions.projections.linear(hidden, parameters.index_qk_proj->weight, roots.qk_projection,
                               parameters.index_qk_proj->policy, workspace, execution);
    ops::qsa_rope_tables(inputs.rope_positions, rotary_dim, config.rope_parameters->rope_theta,
                         roots.cos_sin, execution);
    ops::qsa_query_norm_rope(
        roots.qk_projection, parameters.index_q_norm, config.rms_norm_eps, roots.cos_sin,
        dimension(indexer.num_heads), dimension(indexer.head_dim), rotary_dim,
        roots.query_rotary, roots.raw_keys, execution);
    const Tensor source_offsets      = source_state_offsets(inputs);
    const Tensor destination_offsets = destination_state_offsets(inputs);
    const Tensor indexer_rows        = indexer_table_rows(inputs);
    const PagedPlaneView indexer_kv  = mtp_indexer_rows(state);
    const auto& state_images         = *state.state_images;
    ops::qsa_indexer_update_kv(
        roots.raw_keys, roots.cos_sin, inputs.valid_columns, indexer_rows,
        parameters.index_k_norm, config.rms_norm_eps,
        state_images.mtp_indexer_tail(source_offsets),
        state_images.mtp_indexer_tail(destination_offsets),
        state_images.mtp_indexer_tail_rotation(source_offsets),
        state_images.mtp_indexer_tail_rotation(destination_offsets),
        state_images.mtp_indexer_tail_count(source_offsets),
        state_images.mtp_indexer_tail_count(destination_offsets),
        state_images.mtp_indexer_committed_groups(source_offsets),
        state_images.mtp_indexer_committed_groups(destination_offsets), indexer_kv,
        roots.base_tokens, execution);
    Tensor gated = block_output;
    if (select) {
        ops::qsa_indexer_select(
            roots.query_rotary, indexer_kv, roots.base_tokens, inputs.valid_columns,
            indexer_rows, dimension(indexer.token_budget), dimension(indexer.compress_ratio),
            dimension(indexer.visible_width()), roots.scores, roots.taken, roots.selection,
            execution);
        Tensor attention_output =
            workspace.alloc(DType::BF16, {head_dim, heads, width, batch});
        ops::sparse_softmax_attention(
            normalized_query.view({head_dim, heads, width, batch}),
            normalized_key.view({head_dim, kv_heads, width, batch}),
            projection.value.view({head_dim, kv_heads, width, batch}), inputs.cache_positions,
            inputs.valid_columns, inputs.kv_table_rows, roots.selection, geometry,
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(attention.head_dim))),
            state.cache, workspace, attention_output, execution);
        gated = attention_output.view({dimension(attention.query_width()), columns});
        ops::sigmoid_mul(projection.gate, gated, execution);
    } else {
        return;
    }
    if (state.tp && state.tp->enabled()) {
        Tensor partial =
            state.tp->local_slot_tensor(0, columns, block_output.device);
        regions.projections.linear(gated, parameters.output.weight, partial,
                                   parameters.output.policy, workspace, execution);
        ops::p2p_sum_contribution_bf16(*state.tp, 0, columns, block_output, execution);
    } else {
        regions.projections.linear(gated, parameters.output.weight, block_output,
                                   parameters.output.policy, workspace, execution);
    }
}

} // namespace

std::size_t mtp_projection_workspace_bytes(const MtpProjectionProfile& parameters,
                                           std::int32_t first, std::int32_t last) {
    const auto& p = parameters.packed;
    if (!parameters.rows) {
        return ops::linear_split_workspace_capacity_bytes(ops::ProjectionProfile{p, {}},
                                                          parameters.output_rows, first, last);
    }
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {p.n, last});
    (void)layout.alloc_bytes(
        ops::linear_workspace_capacity_bytes(p.qtype, p.n, p.k, p.policy, first, last));
    return layout.peak_bytes(1);
}

std::size_t mtp_kv_workspace_bytes(const MtpProjectionProfile& parameters,
                                   const AttentionConfig& config, std::int32_t first,
                                   std::int32_t last) {
    if (parameters.rows) {
        const auto& key = (*parameters.rows)[1];
        const auto& value = (*parameters.rows)[3];
        const auto capacity = [&](const ops::LinearProfile& p) {
            return ops::linear_workspace_capacity_bytes(p.qtype, p.n, p.k, p.policy, first, last);
        };
        return std::max(capacity(key), capacity(value));
    }
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {dimension(config.query_width()), last});
    (void)layout.alloc(DType::BF16, {dimension(config.query_width()), last});
    (void)layout.alloc_bytes(mtp_projection_workspace_bytes(parameters, first, last));
    return layout.peak_bytes(1);
}

void mtp_projection(const Tensor& hidden, const MtpProjectionParameters& parameters,
                    const AttentionConfig& config, Tensor& query, Tensor& gate, Tensor& key,
                    Tensor& value, MemoryArena& workspace, CudaExecutionView execution) {
    const auto& p = parameters.packed;
    if (!parameters.rows) {
        std::array outputs{query, key, gate, value};
        ops::linear_split(hidden, p, outputs, workspace, execution);
        return;
    }
    auto scope         = workspace.scope();
    const auto columns = hidden.ne[1];
    Tensor packed      = workspace.alloc(DType::BF16, {p.weight.n, columns});
    ops::linear(hidden, p.weight, packed, p.policy, workspace, execution);
    Tensor q =
        query.view({dimension(config.head_dim), dimension(config.num_attention_heads), columns});
    Tensor k =
        key.view({dimension(config.head_dim), dimension(config.num_key_value_heads), columns});
    Tensor g =
        gate.view({dimension(config.head_dim), dimension(config.num_attention_heads), columns});
    Tensor v =
        value.view({dimension(config.head_dim), dimension(config.num_key_value_heads), columns});
    ops::split_bf16_features(packed, q, k, g, v, execution);
}

void mtp_kv_projection(const Tensor& hidden, const MtpProjectionParameters& parameters,
                       const AttentionConfig& config, Tensor& key, Tensor& value,
                       MemoryArena& workspace, CudaExecutionView execution) {
    if (parameters.rows) {
        const auto& k = (*parameters.rows)[1];
        const auto& v = (*parameters.rows)[3];
        ops::linear(hidden, k.weight, key, k.policy, workspace, execution);
        ops::linear(hidden, v.weight, value, v.policy, workspace, execution);
        return;
    }
    auto scope   = workspace.scope();
    Tensor query = workspace.alloc(DType::BF16, {dimension(config.query_width()), hidden.ne[1]});
    Tensor gate  = workspace.alloc(DType::BF16, {dimension(config.query_width()), hidden.ne[1]});
    mtp_projection(hidden, parameters, config, query, gate, key, value, workspace, execution);
}

std::size_t mtp_qwen4_workspace_bytes(
    const ModelProfile& profile, ops::CausalAttentionExecutionEnvelope attention,
    ops::KVCacheAppendPrefixExecutionEnvelope write, std::int32_t batch, std::int32_t first,
    std::int32_t last, std::int32_t multiprocessor_count, bool history) {
    if (!profile.mtp || !profile.mtp->e_proj || !profile.mtp->h_proj ||
        !profile.config.text.hyper_connection || !profile.config.text.indexer ||
        !profile.config.text.attention || !profile.config.text.rope_parameters ||
        batch <= 0 || first < 1 || last < first || multiprocessor_count <= 0) {
        throw std::invalid_argument("Qwen4 MTP workspace profile is invalid");
    }
    const auto& config = profile.config.text;
    const auto& mtp    = *profile.mtp;
    const auto& attn   = *config.attention;
    const auto hidden  = dimension(config.hidden_size);
    const auto streams = dimension(config.hyper_connection->count);
    WorkspaceLayoutBuilder layout;
    using workspace::matrix;
    const auto scratch = [](WorkspaceLayoutBuilder& layout, std::size_t bytes) {
        if (!bytes) return;
        auto scope = layout.scope();
        (void)layout.alloc_bytes(bytes);
    };
    const auto linear = [&](const ops::LinearProfile& p) {
        return ops::linear_workspace_capacity_bytes(p.qtype, p.n, p.k, p.policy, first, last);
    };
    (void)workspace::mtp_qwen4_stem(layout, config, last, true);
    {
        scratch(layout, linear(*mtp.e_proj));
        scratch(layout, linear(*mtp.h_proj));
    }
    {
        const auto stage = dimension(hidden);
        matrix(layout, DType::BF16, stage, last);
        matrix(layout, DType::FP32, dimension(config.hyper_connection->count), last);
        matrix(layout, DType::BF16, stage, last);
        scratch(layout, ops::qwen4_hc_mix_workspace_bytes(
                            dimension(hidden), dimension(config.hyper_connection->count),
                            dimension(config.hyper_connection->lowrank), first, last));
    }
    {
        auto scope = layout.scope();
        (void)workspace::mtp_attention_projection(layout, config, last);
        scratch(layout, mtp_projection_workspace_bytes(mtp.projection, first, last));
        matrix(layout, DType::BF16, dimension(attn.query_width()), last);
        matrix(layout, DType::BF16, dimension(attn.key_width()), last);
        (void)workspace::mtp_qwen4_attention(layout, config,
                                             last / batch,
                                             batch, attention.max_visible_keys);
        scratch(layout, ops::qwen4_final_mix_workspace_bytes(
                            dimension(hidden), dimension(config.hyper_connection->count),
                            dimension(config.hyper_connection->lowrank), first, last));
        if (history) {
            scratch(layout, mtp_kv_workspace_bytes(mtp.projection, attn, first, last));
        } else {
            matrix(layout, DType::BF16, dimension(attn.query_width()), last);
            scratch(layout, linear(mtp.output));
            if (mtp.index_qk_proj) scratch(layout, linear(*mtp.index_qk_proj));
            scratch(layout, ops::causal_softmax_attention_workspace_capacity_bytes(
                                {dimension(attn.head_dim),
                                 dimension(attn.num_attention_heads),
                                 dimension(attn.num_key_value_heads)},
                                KvCacheStorage::BFloat16, attention, batch, 1, last / batch,
                                multiprocessor_count));
        }
    }
    if (!history) {
        auto scope = layout.scope();
        matrix(layout, DType::BF16, hidden, last);
        matrix(layout, DType::BF16, hidden, last);
        matrix(layout, DType::FP32, dimension(config.hyper_connection->count), last);
        scratch(layout, ops::qwen4_hc_mix_workspace_bytes(
                            hidden, dimension(config.hyper_connection->count),
                            dimension(config.hyper_connection->lowrank), first, last));
        if (const auto* dense = std::get_if<DenseProfile>(&mtp.ffn)) {
            scratch(layout, dense_mlp_workspace_bytes(*dense, first, last,
                                                      DenseMlpUse::Mtp));
        } else {
            const auto& moe = std::get<MoeLayerProfile>(mtp.ffn);
            scratch(layout, moe::workspace_bytes(moe.math, ops::MoeEpilogue::Write,
                                                 first, last, moe.subset));
        }
    }
    return layout.peak_bytes(1);
}

void mtp_forward(MtpExecutionView state, const MtpInputs& inputs,
                 ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                 Tensor* proposal_hidden) {
    const auto& parameters = require_mtp(state.parameters);
    const auto& config     = state.parameters.profile->config.text;
    const auto columns     = validate_inputs(state, inputs);
    const auto width       = inputs.ids.ne[0];
    const auto batch       = inputs.ids.ne[1];
    if (is_qwen4_mtp(parameters)) {
        if (!proposal_hidden) {
            throw std::invalid_argument("Qwen4 MTP requires proposal_hidden");
        }
        const auto& hc = *config.hyper_connection;
        const auto streams = dimension(hc.count);
        const auto wide    = dimension(config.hidden_size * hc.count);
        require_qwen4_parameters(parameters);
        require_hyper_connection(*parameters.hyper_connection_mixer, "top mixer", false);
        require_hyper_connection(*parameters.attn_hyper_connection, "attention mixer", true);
        require_hyper_connection(*parameters.mlp_hyper_connection, "MLP mixer", true);
        require_tensor(hidden, DType::BF16, {wide, width, batch}, state.execution.device(),
                       "Qwen4 output hidden");
        require_tensor(*proposal_hidden, DType::BF16, {dimension(config.hidden_size), columns},
                       state.execution.device(), "proposal hidden");
        nvtx::ScopedRange range(nvtx::Name::MtpForward, nvtx::Category::Mtp,
                                static_cast<std::uint64_t>(columns));
        auto scope = state.workspace.scope();
        auto stem  = mtp_qwen4_stem(state, inputs, columns);
        Tensor residual = stem.residual.view({wide, columns});

        {
            auto stage_scope = state.workspace.scope();
            auto stage = workspace::mtp_qwen4_stage(state.workspace, config, columns);
            ops::qwen4_hc_mix(
                residual, parameters.attn_hyper_connection->norm, config.rms_norm_eps,
                parameters.attn_hyper_connection->input_mix_down.weight,
                parameters.attn_hyper_connection->input_mix_up.weight,
                parameters.attn_hyper_connection->block_inject, streams, state.workspace,
                stage.mixed, stage.injection, state.execution);
            qwen4_attention(stage.mixed, inputs, state, parameters, config, stage.block_output,
                            width, batch, envelope, {0, static_cast<std::uint32_t>(width)},
                            true);
            ops::qwen4_hc_combine(stage.block_output, stage.injection, streams, residual,
                                  state.execution);
        }

        {
            auto stage_scope = state.workspace.scope();
            auto stage = workspace::mtp_qwen4_stage(state.workspace, config, columns);
            ops::qwen4_hc_mix(
                residual, parameters.mlp_hyper_connection->norm, config.rms_norm_eps,
                parameters.mlp_hyper_connection->input_mix_down.weight,
                parameters.mlp_hyper_connection->input_mix_up.weight,
                parameters.mlp_hyper_connection->block_inject, streams, state.workspace,
                stage.mixed, stage.injection, state.execution);
            const auto& moe = std::get<moe::Parameters>(parameters.ffn);
            const auto& regions = state.regions ? *state.regions : default_regions();
            if (state.tp && state.tp->enabled()) {
                Tensor partial = state.tp->local_slot_tensor(1, columns, residual.device);
                regions.routed(stage.mixed, moe, moe.resident, ops::MoeEpilogue::Write,
                               partial, state.workspace, state.execution, {});
                ops::p2p_sum_contribution_bf16(*state.tp, 1, columns, stage.block_output,
                                               state.execution);
            } else {
                regions.routed(stage.mixed, moe, moe.resident, ops::MoeEpilogue::Write,
                               stage.block_output, state.workspace, state.execution, {});
            }
            ops::qwen4_hc_combine(stage.block_output, stage.injection, streams, residual,
                                  state.execution);
        }

        copy_bytes_async({hidden.data, hidden.bytes(), hidden.device},
                         {residual.data, residual.bytes(), residual.device}, state.execution);
        const auto& mixer = *parameters.hyper_connection_mixer;
        ops::qwen4_final_mix(
            residual, mixer.norm, config.rms_norm_eps,
            {mixer.input_mix_down.weight, mixer.input_mix_up.weight}, streams,
            state.workspace, *proposal_hidden, state.execution);
        return;
    }
    require_tensor(hidden, DType::BF16, {dimension(config.hidden_size), width, batch},
                   state.execution.device(), "output hidden");
    nvtx::ScopedRange range(nvtx::Name::MtpForward, nvtx::Category::Mtp,
                            static_cast<std::uint64_t>(columns));
    auto scope            = state.workspace.scope();
    auto stem             = mtp_stem(state, inputs, columns);
    const auto& attention = *config.attention;
    const ops::AttentionHeadGeometry geometry{dimension(attention.head_dim),
                                              dimension(attention.num_attention_heads),
                                              dimension(attention.num_key_value_heads)};
    auto projection = workspace::mtp_attention_projection(state.workspace, config, columns);
    mtp_projection(stem.attention_hidden, parameters.projection, attention, projection.query,
                   projection.gate, projection.key, projection.value, state.workspace,
                   state.execution);

    const auto head_dim     = dimension(attention.head_dim);
    const auto heads        = dimension(attention.num_attention_heads);
    const auto kv_heads     = dimension(attention.num_key_value_heads);
    Tensor query            = projection.query.view({head_dim, heads, columns});
    Tensor key              = projection.key.view({head_dim, kv_heads, columns});
    auto result             = workspace::mtp_attention_results(state.workspace, config, columns);
    Tensor normalized_query = result.normalized_query.view({head_dim, heads, columns});
    Tensor normalized_key   = result.normalized_key.view({head_dim, kv_heads, columns});
    ops::rmsnorm(query, parameters.query_norm, config.rms_norm_eps, true, normalized_query,
                 state.execution);
    ops::rmsnorm(key, parameters.key_norm, config.rms_norm_eps, true, normalized_key,
                 state.execution);
    text_rope(inputs.rope_positions, *config.rope_parameters, normalized_query, normalized_key,
              state.execution);

    Tensor attention_output = result.attention.view({head_dim, heads, width, batch});
    ops::causal_softmax_attention(
        normalized_query.view({head_dim, heads, width, batch}),
        normalized_key.view({head_dim, kv_heads, width, batch}),
        projection.value.view({head_dim, kv_heads, width, batch}), inputs.cache_positions,
        inputs.valid_columns, inputs.kv_table_rows, geometry,
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(attention.head_dim))), state.cache,
        envelope, state.workspace, attention_output, state.execution);
    Tensor gated_attention = result.attention;
    ops::sigmoid_mul(projection.gate, gated_attention, state.execution);

    auto post = workspace::mtp_post_attention(state.workspace, config, columns);
    if (state.tp && state.tp->enabled()) {
        Tensor partial = state.tp->local_slot_tensor(0, columns, stem.residual.device);
        ops::linear(gated_attention, parameters.output.weight, partial, parameters.output.policy,
                    state.workspace, state.execution);
        ops::p2p_allreduce_residual_bf16(*state.tp, 0, columns, stem.residual, state.execution);
    } else {
        ops::linear(gated_attention, parameters.output.weight, post.output,
                    parameters.output.policy, state.workspace, state.execution);
        ops::residual_add(post.output, stem.residual, state.execution);
    }
    ops::rmsnorm(stem.residual, parameters.post_attention_norm, config.rms_norm_eps, true,
                 post.post_mixer_hidden, state.execution);
    {
        auto mlp_scope = state.workspace.scope();
        if (const auto* dense = std::get_if<DenseParameters>(&parameters.ffn)) {
            (state.regions ? *state.regions : default_regions()).dense(post.post_mixer_hidden, *dense, stem.residual, DenseMlpUse::Mtp,
                      state.workspace, state.execution, nullptr, nullptr, 0,
                      &(state.regions ? *state.regions : default_regions()).projections, state.tp);
        } else {
            const auto& moe = std::get<moe::Parameters>(parameters.ffn);
            (state.regions ? *state.regions : default_regions()).routed(post.post_mixer_hidden, moe, moe.resident, ops::MoeEpilogue::AddResidual,
                         stem.residual, state.workspace, state.execution, {});
        }
    }
    Tensor output = hidden.view({dimension(config.hidden_size), columns});
    ops::rmsnorm(stem.residual, parameters.final_norm, config.rms_norm_eps, true, output,
                 state.execution);
}

void mtp_history(MtpExecutionView state, const MtpInputs& inputs,
                 ops::KVCacheAppendPrefixExecutionEnvelope envelope) {
    const auto& parameters = require_mtp(state.parameters);
    const auto& config     = state.parameters.profile->config.text;
    const auto columns     = validate_inputs(state, inputs);
    const auto width       = inputs.ids.ne[0];
    const auto batch       = inputs.ids.ne[1];
    nvtx::ScopedRange range(nvtx::Name::PrefillMtpChunk, nvtx::Category::Mtp,
                            static_cast<std::uint64_t>(columns));
    if (is_qwen4_mtp(parameters)) {
        const auto& hc     = *config.hyper_connection;
        const auto streams = dimension(hc.count);
        const auto wide    = dimension(config.hidden_size * hc.count);
        require_qwen4_parameters(parameters);
        require_hyper_connection(*parameters.attn_hyper_connection, "attention mixer", true);
        auto scope = state.workspace.scope();
        auto stem  = mtp_qwen4_stem(state, inputs, columns);
        Tensor residual = stem.residual.view({wide, columns});
        auto stage = workspace::mtp_qwen4_stage(state.workspace, config, columns);
        ops::qwen4_hc_mix(
            residual, parameters.attn_hyper_connection->norm, config.rms_norm_eps,
            parameters.attn_hyper_connection->input_mix_down.weight,
            parameters.attn_hyper_connection->input_mix_up.weight,
            parameters.attn_hyper_connection->block_inject, streams, state.workspace,
            stage.mixed, stage.injection, state.execution);
        qwen4_attention(stage.mixed, inputs, state, parameters, config, stage.block_output,
                        width, batch, {1, static_cast<std::uint32_t>(columns)}, envelope, false);
        return;
    }
    const auto& attention  = *config.attention;
    const auto head_dim    = dimension(attention.head_dim);
    const auto kv_heads    = dimension(attention.num_key_value_heads);
    auto scope   = state.workspace.scope();
    auto stem    = mtp_stem(state, inputs, columns);
    Tensor key   = state.workspace.alloc(DType::BF16, {dimension(attention.key_width()), columns});
    Tensor value = state.workspace.alloc(DType::BF16, {dimension(attention.key_width()), columns});
    mtp_kv_projection(stem.attention_hidden, parameters.projection, attention, key, value,
                      state.workspace, state.execution);
    Tensor normalized_key = state.workspace.alloc(DType::BF16, {head_dim, kv_heads, columns});
    ops::rmsnorm(key.view({head_dim, kv_heads, columns}), parameters.key_norm, config.rms_norm_eps,
                 true, normalized_key, state.execution);
    text_rope(inputs.rope_positions, *config.rope_parameters, normalized_key, state.execution);
    ops::kv_cache_append_prefix(normalized_key.view({head_dim, kv_heads, width, batch}),
                                value.view({head_dim, kv_heads, width, batch}),
                                inputs.cache_positions, inputs.valid_columns, inputs.kv_table_rows,
                                envelope, state.cache, state.execution);
}

void mtp_propose(MtpExecutionView state, const Tensor& hidden, Tensor& full_logits, Tensor& ids) {
    const auto& parameters = require_mtp(state.parameters);
    const auto& config     = state.parameters.profile->config.text;
    const auto columns     = hidden.ne[1];
    if (columns <= 0) { throw std::invalid_argument("MTP: proposal columns must be positive"); }
    require_tensor(hidden, DType::BF16, {dimension(config.hidden_size), columns},
                   state.execution.device(), "proposal hidden");
    require_tensor(ids, DType::I32, {columns}, state.execution.device(), "proposal ids");
    nvtx::ScopedRange range(nvtx::Name::MtpProposal, nvtx::Category::Mtp,
                            static_cast<std::uint64_t>(columns));
    auto scope = state.workspace.scope();
    switch (state.proposal_head) {
    case ProposalHead::Full:
        require_tensor(full_logits, DType::BF16, {dimension(config.vocab_size), columns},
                       state.execution.device(), "proposal logits");
        ops::linear(hidden, parameters.output_head.weight, full_logits,
                    parameters.output_head.policy, state.workspace, state.execution);
        ops::argmax(full_logits, ids, dimension(state.parameters.profile->public_tokens),
                    state.execution);
        return;
    case ProposalHead::Optimized: {
        if (!state.parameters.proposal) {
            throw std::logic_error("MTP: optimized proposal head was not selected");
        }
        const auto& proposal = *state.parameters.proposal;
        const auto rows      = dimension(proposal.rows);
        Tensor logits        = state.workspace.alloc(DType::BF16, {rows, columns});
        ops::linear(hidden, proposal.head.weight, logits, proposal.head.policy, state.workspace,
                    state.execution);
        ops::argmax(logits, ids,
                    proposal.token_ids ? rows : dimension(state.parameters.profile->public_tokens),
                    state.execution);
        if (proposal.token_ids) {
            ops::remap_ids_inplace(ids, static_cast<const std::int32_t*>(proposal.token_ids->data),
                                   rows, state.execution);
        }
        return;
    }
    }
    throw std::invalid_argument("MTP: invalid proposal head policy");
}

} // namespace shifter_native::models::qwen3_5::execution
