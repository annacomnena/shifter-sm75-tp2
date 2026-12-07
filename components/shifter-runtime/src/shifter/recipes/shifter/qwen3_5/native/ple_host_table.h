#pragma once

#include "shifter/recipes/shifter/qwen3_5/native/config.h"
#include "shifter/weights/native/reader.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace shifter_native::models::qwen3_5 {

class PleHostTable {
public:
    static std::shared_ptr<const PleHostTable>
    open(const artifact::Reader& reader, const TextConfig& config);

    ~PleHostTable();
    PleHostTable(const PleHostTable&)            = delete;
    PleHostTable& operator=(const PleHostTable&) = delete;

    [[nodiscard]] std::int32_t embed_dim() const noexcept { return embed_dim_; }
    [[nodiscard]] std::int32_t eos_token_id() const noexcept { return eos_token_id_; }

    // Gather BF16 [embed_dim, tokens.size()] row-major (token outer, embed_dim inner)
    // updating `slot_tokens[slot][positions[j]]` in order.
    void gather(int slot, std::span<const std::int32_t> tokens,
                std::span<const std::int32_t> positions,
                std::vector<std::vector<std::int32_t>>& slot_tokens,
                std::uint16_t* dst_bf16) const;

private:
    PleHostTable() = default;

    struct MappedFile {
        int fd            = -1;
        void* base        = nullptr;
        std::size_t size  = 0;
    };

    struct ShardSlice {
        const std::uint8_t* ptr = nullptr;
        std::size_t rows        = 0;
    };

    std::int32_t embed_dim_    = 0;
    std::int32_t ngram_size_   = 3;
    std::int32_t heads_per_ng_ = 8;
    std::int32_t ngram_heads_  = 16;
    std::int32_t head_dim_     = 128;
    std::int32_t eos_token_id_ = 248044;
    std::uint64_t rows_per_shard_ = 0;
    std::uint64_t padded_rows_    = 0;
    bool bf16_direct_             = false;

    std::vector<std::uint64_t> multipliers_;
    std::vector<std::uint64_t> vocab_sizes_;
    std::vector<std::uint64_t> head_offsets_;
    std::array<std::uint16_t, 256> e4m3_to_bf16_{};
    std::vector<MappedFile> mapped_files_;
    std::vector<ShardSlice> shards_;
    std::vector<std::uint8_t> owned_table_;
};

} // namespace shifter_native::models::qwen3_5
