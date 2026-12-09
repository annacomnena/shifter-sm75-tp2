#pragma once

#include "shifter/recipes/shifter/qwen3_5/native/execution/parameters.h"
#include "shifter/regions/shifter/qwen3_5/cuda/bindings.h"
#include "shifter/native/include/shifter_native/ops/kv_cache_append.h"
#include "shifter/native/include/shifter_native/ops/p2p_allreduce.h"
#include "shifter/native/include/shifter_native/ops/softmax_attention.h"
#include "shifter/native/include/shifter_native/types.h"

namespace shifter_native::models::qwen3_5 {
class PagedKeyCache;
class StateImageViews;
}

namespace shifter_native::models::qwen3_5::execution {

[[nodiscard]] std::size_t mtp_projection_workspace_bytes(const MtpProjectionProfile& parameters,
                                                         std::int32_t first, std::int32_t last);
[[nodiscard]] std::size_t mtp_kv_workspace_bytes(const MtpProjectionProfile& parameters,
                                                 const AttentionConfig& config, std::int32_t first,
                                                 std::int32_t last);
[[nodiscard]] std::size_t
mtp_qwen4_workspace_bytes(const ModelProfile& profile,
                          ops::CausalAttentionExecutionEnvelope attention,
                          ops::KVCacheAppendPrefixExecutionEnvelope write,
                          std::int32_t batch, std::int32_t first, std::int32_t last,
                          std::int32_t multiprocessor_count, bool history);
void mtp_projection(const Tensor& hidden, const MtpProjectionParameters& parameters,
                    const AttentionConfig& config, Tensor& query, Tensor& gate, Tensor& key,
                    Tensor& value, MemoryArena& workspace, CudaExecutionView execution);
void mtp_kv_projection(const Tensor& hidden, const MtpProjectionParameters& parameters,
                       const AttentionConfig& config, Tensor& key, Tensor& value,
                       MemoryArena& workspace, CudaExecutionView execution);

struct MtpExecutionView {
    const Parameters& parameters;
    MemoryArena& workspace;
    CudaExecutionView execution;
    PagedKVBatchLayerView cache;
    ProposalHead proposal_head = ProposalHead::Full;
    const RegionBindings* regions = nullptr;
    const ops::TpP2pState* tp     = nullptr;
    const PagedKeyCache* indexer_cache  = nullptr;
    const StateImageViews* state_images = nullptr;
    std::uint32_t indexer_layer         = 0;
    std::uint32_t indexer_row_begin     = 0;
    std::uint32_t indexer_row_count     = 0;
};

// Each live column pairs target conditioning H[p] with token x[p+1], writes cache position p,
// and applies the explicitly supplied RoPE position. The caller owns shifting and frontiers.
// Inputs are contiguous: ids/cache_positions I32 [W,B], conditioning BF16 [H,W,B] on
// Qwen3.5 and BF16 [4H,W,B] on Qwen4,
// valid_columns/kv_table_rows I32 [B], and rope_positions I32 [W*B] or [W*B,3].
// Optional embeddings are BF16 [H,W,B]. All physical columns contain safe inputs; only each
// row's valid prefix writes KV and has defined output hidden values.
struct MtpInputs {
    Tensor ids;
    Tensor conditioning;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor valid_columns;
    Tensor kv_table_rows;
    const Tensor* input_embeddings = nullptr;
    Tensor state_offsets{};
    Tensor state_destination_offsets{};
    Tensor indexer_kv_table_rows{};
};

// Qwen4 returns the pre-top-HC recurrent state BF16 [4H,W,B] and requires
// proposal_hidden BF16 [H,W*B]. Qwen3.5 returns BF16 [H,W,B].
void mtp_forward(MtpExecutionView state, const MtpInputs& inputs,
                 ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                 Tensor* proposal_hidden = nullptr);

// Materialize dense K/V from true target conditioning without query attention or the MLP.
// Qwen4 additionally materializes the QSA indexer cache and tail/frontier state.
void mtp_history(MtpExecutionView state, const MtpInputs& inputs,
                 ops::KVCacheAppendPrefixExecutionEnvelope envelope);

// hidden is BF16 [H,C] and ids is I32 [C]. Full uses caller-owned BF16 [V,C] logits;
// Optimized uses its selected proposal head and optional token-ID map, leaving full_logits alone.
void mtp_propose(MtpExecutionView state, const Tensor& hidden, Tensor& full_logits, Tensor& ids);

} // namespace shifter_native::models::qwen3_5::execution
