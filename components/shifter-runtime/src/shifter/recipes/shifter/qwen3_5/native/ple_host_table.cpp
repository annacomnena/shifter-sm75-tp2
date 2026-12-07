#include "shifter/recipes/shifter/qwen3_5/native/ple_host_table.h"

#include "shifter/weights/native/schema.h"

#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace shifter_native::models::qwen3_5 {
namespace {

constexpr std::uint64_t kSplitmixGamma = 0x9E3779B97F4A7C15ULL;
constexpr std::uint64_t kSplitmixM1    = 0xBF58476D1CE4E5B9ULL;
constexpr std::uint64_t kSplitmixM2    = 0x94D049BB133111EBULL;
constexpr std::uint64_t kPrime1        = 10007ULL;
constexpr std::uint64_t kDefaultSeed   = 1234ULL;

std::uint64_t splitmix64(std::uint64_t v) {
    v += kSplitmixGamma;
    v = (v ^ (v >> 30)) * kSplitmixM1;
    v = (v ^ (v >> 27)) * kSplitmixM2;
    return v ^ (v >> 31);
}

std::vector<std::uint64_t> build_layer_multipliers(std::uint32_t vocab_size,
                                                   std::uint32_t ngram_size,
                                                   std::uint32_t ple_layer_index) {
    constexpr std::uint64_t kMaxLong = 0x7FFFFFFFFFFFFFFFULL;
    const std::uint64_t max_mult     = kMaxLong / std::max<std::uint64_t>(vocab_size, 1);
    const std::uint64_t half_bound   = std::max<std::uint64_t>(1, max_mult / 2);
    const std::uint64_t base_seed    = kDefaultSeed + kPrime1 * ple_layer_index;
    std::vector<std::uint64_t> out(ngram_size);
    for (std::uint32_t i = 0; i < ngram_size; ++i) {
        const std::uint64_t v = base_seed + kSplitmixGamma * (i + 1);
        out[i]                = 2ULL * (splitmix64(v) % half_bound) + 1ULL;
    }
    return out;
}

bool is_prime(std::uint64_t v) {
    if (v < 2) return false;
    if ((v % 2) == 0) return v == 2;
    for (std::uint64_t d = 3; d * d <= v; d += 2) {
        if ((v % d) == 0) return false;
    }
    return true;
}

std::uint64_t find_nth_prime_after(std::uint64_t start, std::uint32_t count) {
    std::uint64_t p = start;
    for (std::uint32_t i = 0; i < count; ++i) {
        ++p;
        while (!is_prime(p)) ++p;
    }
    return p;
}

float bf16_to_f32(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    return std::bit_cast<float>(u);
}

std::uint16_t f32_to_bf16(float value) {
    if (std::isnan(value)) return 0x7FC0U;
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

float e4m3fn_to_f32(std::uint8_t b) {
    const std::uint32_t sign = (b >> 7) & 1U;
    const std::uint32_t exp  = (b >> 3) & 0xFU;
    const std::uint32_t man  = b & 0x7U;
    if (exp == 0xFU && man == 0x7U) return 0.0f;
    float mag = 0.0f;
    if (exp == 0) {
        mag = std::ldexp(static_cast<float>(man) / 8.0f, -6);
    } else {
        mag = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, static_cast<int>(exp) - 7);
    }
    return sign ? -mag : mag;
}

std::array<std::uint16_t, 256> build_lut(float scale) {
    std::array<std::uint16_t, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        lut[static_cast<std::size_t>(i)] = f32_to_bf16(e4m3fn_to_f32(static_cast<std::uint8_t>(i)) * scale);
    }
    return lut;
}

} // namespace

PleHostTable::~PleHostTable() {
    for (const auto& mf : mapped_files_) {
        if (mf.base && mf.base != MAP_FAILED && mf.size > 0) {
            ::munmap(mf.base, mf.size);
        }
        if (mf.fd >= 0) {
            ::close(mf.fd);
        }
    }
}

std::shared_ptr<const PleHostTable> PleHostTable::open(const artifact::Reader& reader,
                                                       const TextConfig& config) {
    if (!config.ple) return nullptr;
    const auto& ple = *config.ple;

    auto table = std::shared_ptr<PleHostTable>(new PleHostTable());
    table->embed_dim_    = static_cast<std::int32_t>(ple.embed_dim);
    table->ngram_size_   = static_cast<std::int32_t>(ple.ngram_size);
    table->heads_per_ng_ = static_cast<std::int32_t>(ple.heads_per_ngram);
    table->ngram_heads_  = static_cast<std::int32_t>(ple.ngram_heads());
    table->head_dim_     = static_cast<std::int32_t>(ple.head_dim());
    table->eos_token_id_ = static_cast<std::int32_t>(ple.eos_token_id);

    table->multipliers_ = build_layer_multipliers(config.vocab_size, ple.ngram_size, 0);
    table->vocab_sizes_.resize(static_cast<std::size_t>(table->ngram_heads_));
    table->head_offsets_.resize(static_cast<std::size_t>(table->ngram_heads_));
    std::uint64_t total_rows = 0;
    for (std::int32_t h = 0; h < table->ngram_heads_; ++h) {
        const auto sz = find_nth_prime_after(ple.ngram_vocab_size_base - 1ULL,
                                             static_cast<std::uint32_t>(h + 1));
        table->vocab_sizes_[static_cast<std::size_t>(h)]  = sz;
        table->head_offsets_[static_cast<std::size_t>(h)] = total_rows;
        total_rows += sz;
    }

    const auto& text_comp = reader.directory().component("text");
    if (const auto res_it = text_comp.resources.find("ple_host_table");
        res_it != text_comp.resources.end()) {
        // Synthetic / compact unit-test CPU PLE table stored directly inside the artifact.
        const auto bytes = reader.read_object(res_it->second);
        const std::uint64_t div = ple.ngram_vocab_size_base;
        (void)div;
        if (bytes.size() >= sizeof(std::uint64_t) * 2) {
            // Resource format: [uint32 magic=0x504C4531 ('PLE1'), uint32 dtype(0=bf16,1=e4m3),
            //                    float32 scale, uint32 reserved, uint64 rows, uint64 head_dim] + payload
            struct Header {
                std::uint32_t magic;
                std::uint32_t dtype;
                float scale;
                std::uint32_t reserved;
                std::uint64_t rows;
                std::uint64_t head_dim;
            };
            if (bytes.size() >= sizeof(Header)) {
                Header hdr{};
                std::memcpy(&hdr, bytes.data(), sizeof(Header));
                if (hdr.magic == 0x504C4531U) {
                    if (hdr.head_dim != static_cast<std::uint64_t>(table->head_dim_)) {
                        throw artifact::ArtifactError("ple_host_table head_dim mismatch");
                    }
                    // For small unit tests, fold head vocab sizes & offsets proportionally if needed.
                    if (hdr.rows < total_rows) {
                        const std::uint64_t per_head = hdr.rows / table->ngram_heads_;
                        for (int h = 0; h < table->ngram_heads_; ++h) {
                            table->vocab_sizes_[h]  = per_head;
                            table->head_offsets_[h] = static_cast<std::uint64_t>(h) * per_head;
                        }
                        total_rows = per_head * table->ngram_heads_;
                    }
                    const std::size_t payload_bytes = bytes.size() - sizeof(Header);
                    table->owned_table_.resize(payload_bytes);
                    std::memcpy(table->owned_table_.data(), bytes.data() + sizeof(Header),
                                payload_bytes);
                    table->bf16_direct_    = (hdr.dtype == 0);
                    table->e4m3_to_bf16_   = build_lut(hdr.scale);
                    table->padded_rows_    = hdr.rows;
                    table->rows_per_shard_ = hdr.rows;
                    table->shards_.push_back({table->owned_table_.data(), hdr.rows});
                    return table;
                }
            }
        }
        throw artifact::ArtifactError("invalid embedded ple_host_table resource");
    }

    // Standard Qwen4 HuggingFace FP8 safetensors directory.
    std::string source_dir;
    if (const char* env_dir = std::getenv("SHIFTER_QWEN4_PLE_DIR"); env_dir && *env_dir) {
        source_dir = env_dir;
    } else if (reader.directory().metadata.contains("ple_source_dir") &&
               reader.directory().metadata.at("ple_source_dir").is_string()) {
        source_dir = reader.directory().metadata.at("ple_source_dir").get<std::string>();
    } else {
        throw artifact::ArtifactError(
            "PLE model requires metadata.ple_source_dir or SHIFTER_QWEN4_PLE_DIR");
    }

    const std::filesystem::path dir(source_dir);
    const std::filesystem::path index_path = dir / "model.safetensors.index.json";
    if (!std::filesystem::is_regular_file(index_path)) {
        throw artifact::ArtifactError("missing Qwen4 index file for CPU PLE: " + index_path.string());
    }
    std::ifstream index_stream(index_path);
    const auto index_json = artifact::Json::parse(index_stream);
    const auto& weight_map = index_json.at("weight_map");

    const std::uint32_t layer_idx = ple.layer_ids.at(0) - 1;
    const std::string prefix = "model.language_model.layers." + std::to_string(layer_idx) +
                               ".ple.ple_embedding.";
    const std::string scale_key = prefix + "ngram_embedding.weight_scale";
    if (!weight_map.contains(scale_key)) {
        throw artifact::ArtifactError("missing PLE ngram_embedding.weight_scale in index");
    }

    const std::uint32_t n_shards = ple.split_ngram_parts;
    const std::uint64_t div      = ple.make_ngram_vocab_size_divisible_by;
    const std::uint64_t padded   = ((total_rows + div - 1) / div) * div;
    if ((padded % n_shards) != 0) {
        throw artifact::ArtifactError("padded PLE rows must divide evenly by shard count");
    }
    table->padded_rows_    = padded;
    table->rows_per_shard_ = padded / n_shards;
    table->shards_.resize(n_shards);

    struct FileMeta {
        MappedFile mapped;
        std::size_t header_end = 0;
        artifact::Json header;
    };
    std::map<std::string, FileMeta> files;
    auto open_safetensors = [&](const std::string& rel) -> const FileMeta& {
        auto it = files.find(rel);
        if (it != files.end()) return it->second;
        const auto full_path = dir / rel;
        const int fd         = ::open(full_path.c_str(), O_RDONLY);
        if (fd < 0) throw artifact::ArtifactError("failed to open PLE shard " + full_path.string());
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < 8) {
            ::close(fd);
            throw artifact::ArtifactError("invalid safetensors file " + full_path.string());
        }
        void* base = ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) {
            ::close(fd);
            throw artifact::ArtifactError("mmap failed for " + full_path.string());
        }
        std::uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        if (8 + hdr_len > static_cast<std::uint64_t>(st.st_size)) {
            ::munmap(base, static_cast<std::size_t>(st.st_size));
            ::close(fd);
            throw artifact::ArtifactError("corrupt safetensors header " + full_path.string());
        }
        const std::string_view hdr_sv(static_cast<const char*>(base) + 8, hdr_len);
        FileMeta meta;
        meta.mapped     = {fd, base, static_cast<std::size_t>(st.st_size)};
        meta.header_end = static_cast<std::size_t>(8 + hdr_len);
        meta.header     = artifact::parse_json(hdr_sv, rel);
        return files.emplace(rel, std::move(meta)).first->second;
    };

    {
        const auto& sf     = open_safetensors(weight_map.at(scale_key).get<std::string>());
        const auto& meta   = sf.header.at(scale_key);
        const auto& off    = meta.at("data_offsets");
        const auto b       = sf.header_end + off.at(0).get<std::size_t>();
        const auto e       = sf.header_end + off.at(1).get<std::size_t>();
        const std::string dtype = meta.at("dtype").get<std::string>();
        float scale = 1.0f;
        if (dtype == "BF16" && e - b == 2) {
            std::uint16_t raw = 0;
            std::memcpy(&raw, static_cast<const char*>(sf.mapped.base) + b, 2);
            scale = bf16_to_f32(raw);
        } else if (dtype == "F32" && e - b == 4) {
            std::memcpy(&scale, static_cast<const char*>(sf.mapped.base) + b, 4);
        } else {
            throw artifact::ArtifactError("unexpected PLE weight_scale dtype/size: " + dtype);
        }
        table->e4m3_to_bf16_ = build_lut(scale);
    }

    for (std::uint32_t s = 0; s < n_shards; ++s) {
        const std::string key = prefix + "ngram_embedding.shard_" + std::to_string(s) + ".weight";
        const auto& rel       = weight_map.at(key).get<std::string>();
        const auto& sf        = open_safetensors(rel);
        const auto& meta      = sf.header.at(key);
        const auto& off       = meta.at("data_offsets");
        const auto b          = sf.header_end + off.at(0).get<std::size_t>();
        const auto e          = sf.header_end + off.at(1).get<std::size_t>();
        const auto expected   = table->rows_per_shard_ * static_cast<std::uint64_t>(table->head_dim_);
        if (e - b != expected || meta.at("dtype").get<std::string>() != "F8_E4M3") {
            throw artifact::ArtifactError("unexpected PLE shard shape/dtype at shard " + std::to_string(s));
        }
        table->shards_[s] = {static_cast<const std::uint8_t*>(sf.mapped.base) + b,
                             table->rows_per_shard_};
    }

    table->mapped_files_.reserve(files.size());
    for (auto& [_, mf] : files) {
        table->mapped_files_.push_back(mf.mapped);
        mf.mapped = {-1, nullptr, 0};
    }
    return table;
}

void PleHostTable::gather(int slot, std::span<const std::int32_t> tokens,
                          std::span<const std::int32_t> positions,
                          std::vector<std::vector<std::int32_t>>& slot_tokens,
                          std::uint16_t* dst_bf16) const {
    if (tokens.size() != positions.size()) {
        throw std::invalid_argument("PleHostTable::gather tokens/positions length mismatch");
    }
    auto& history = slot_tokens.at(static_cast<std::size_t>(slot));
    const std::int32_t eos = eos_token_id_;

    for (std::size_t j = 0; j < tokens.size(); ++j) {
        const std::int32_t pos = positions[j];
        if (pos < 0 || static_cast<std::size_t>(pos) >= history.size()) {
            throw std::out_of_range("PleHostTable::gather position outside context capacity");
        }
        history[static_cast<std::size_t>(pos)] = tokens[j];

        const std::int32_t t0 = tokens[j];
        const std::int32_t t1 = pos >= 1 ? history[static_cast<std::size_t>(pos - 1)] : eos;
        const std::int32_t t2 = (pos >= 2 && t1 != eos) ? history[static_cast<std::size_t>(pos - 2)] : eos;
        const std::int32_t shifted[3]{t0, t1, t2};

        std::uint16_t* row_dst = dst_bf16 + j * static_cast<std::size_t>(embed_dim_);
        for (std::int32_t ng = 2; ng <= ngram_size_; ++ng) {
            std::uint64_t mixed = static_cast<std::uint64_t>(shifted[0]) * multipliers_[0];
            for (std::int32_t o = 1; o < ng; ++o) {
                mixed ^= static_cast<std::uint64_t>(shifted[o]) * multipliers_[static_cast<std::size_t>(o)];
            }
            const std::int32_t h0 = (ng - 2) * heads_per_ng_;
            for (std::int32_t k = 0; k < heads_per_ng_; ++k) {
                const std::size_t h        = static_cast<std::size_t>(h0 + k);
                const std::uint64_t global = (mixed % vocab_sizes_[h]) + head_offsets_[h];
                const std::uint64_t shard  = global / rows_per_shard_;
                const std::uint64_t local  = global % rows_per_shard_;
                std::uint16_t* hd          = row_dst + h * static_cast<std::size_t>(head_dim_);
                if (bf16_direct_) {
                    const auto* src = reinterpret_cast<const std::uint16_t*>(shards_[shard].ptr) +
                                      local * static_cast<std::uint64_t>(head_dim_);
                    std::memcpy(hd, src, static_cast<std::size_t>(head_dim_) * sizeof(std::uint16_t));
                } else {
                    const std::uint8_t* src = shards_[shard].ptr + local * static_cast<std::uint64_t>(head_dim_);
                    for (int d = 0; d < head_dim_; ++d) {
                        hd[d] = e4m3_to_bf16_[src[d]];
                    }
                }
            }
        }
    }
}

} // namespace shifter_native::models::qwen3_5
