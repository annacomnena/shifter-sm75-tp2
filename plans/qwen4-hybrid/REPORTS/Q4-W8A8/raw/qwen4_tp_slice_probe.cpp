#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "shifter/recipes/shifter/qwen3_5/native/tp_shard.h"

#include "shifter/recipes/types/cuda/native/core/quant_library.h"
#include "shifter/weights/native/reader.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <span>
#include "shifter/recipes/shared/native/common/parallel_weights.h"

#include <stdexcept>
#include <vector>

namespace shifter_native::models::qwen3_5 {
namespace {

std::size_t word_bytes(QType format) {
    switch (format) {
    case QType::BF16:
        return 2;
    case QType::FP32:
    case QType::INT32:
        return 4;
    default:
        throw artifact::ArtifactError("unexpected Contiguous format during TP sharding");
    }
}

bool has_trailing_h512_signs(QType format, QuantLayout layout) {
    return format == QType::PQ_INT4_G4_INT2_H512_BF16 ||
           layout == QuantLayout::PquantChannelM128H512 ||
           layout == QuantLayout::PquantChannelM128BalancedH512 ||
           layout == QuantLayout::PquantChannelM128A4AffineH512;
}

bool is_panel_layout(QuantLayout layout) {
    return layout == QuantLayout::PquantChannelM128 ||
           layout == QuantLayout::PquantChannelM128H512 ||
           layout == QuantLayout::PquantChannelM128BalancedH512 ||
           layout == QuantLayout::PquantChannelM128A4AffineH512;
}

// SHI4 balanced (one or two scale domains) is the layout the 27B checkpoint uses
// for its fused MLP parents, so TP=2 cannot work without slicing it. Its payload
// is four planes:
//
//   code   [0, code_bytes)            per row, k/2 bytes   (INT4 pairs)
//   high   [high_offset, ..)          per row, k/16 bytes  (the 4th bit)
//   scale  [scale_offset, ..)         per 128-row panel, 256 bytes
//   tail   after scale_bytes          signs(k bf16) + domains*(ci,pre)(k bf16 each)
//
// The first three planes are row-major, so a row slice is a straight panel copy.
// The tail is indexed by column, so a column slice takes a half-width window.
bool is_shi4_balanced_layout(QuantLayout layout) {
    return layout == QuantLayout::Shi4BalancedOneDomain ||
           layout == QuantLayout::Shi4BalancedTwoDomains;
}

// Bytes of the column-indexed tail: signs plus every scale domain pair.
std::uint64_t shi4_tail_bytes(const WeightGeometry& g) {
    const int domains = g.layout == QuantLayout::Shi4BalancedTwoDomains ? 2 : 1;
    return static_cast<std::uint64_t>(2) * g.shape.back() * (1 + 2 * domains);
}

class SourceObjectCache {
public:
    explicit SourceObjectCache(const artifact::Reader& reader) : reader_(reader) {}

    void add_ref(artifact::ObjectHandle obj) { ++refs_[obj.index]; }

    const std::vector<std::byte>& acquire(artifact::ObjectHandle obj) {
        auto it = data_.find(obj.index);
        if (it == data_.end()) {
            it = data_.emplace(obj.index, reader_.read_object(obj)).first;
        }
        return it->second;
    }

    void release(artifact::ObjectHandle obj) {
        auto it = refs_.find(obj.index);
        if (it != refs_.end() && --(it->second) == 0) {
            data_.erase(obj.index);
            refs_.erase(it);
        }
    }

private:
    const artifact::Reader& reader_;
    std::map<std::size_t, int> refs_;
    std::map<std::size_t, std::vector<std::byte>> data_;
};

struct RowSubSlice {
    artifact::ObjectHandle object;
    std::uint64_t src_row0 = 0;
    std::uint64_t nrows = 0;
    std::uint64_t dst_row0 = 0;
};

std::vector<std::byte> build_row_sliced_parent(const artifact::Reader& reader, SourceObjectCache& cache,
                                               std::span<const RowSubSlice> slices,
                                               std::uint64_t dst_rows, std::uint64_t cols,
                                               WeightGeometry& out_geom) {
    const auto& src0 = reader.geometry(slices.front().object);
    if (quant_library::is_type(src0.format)) {
        throw artifact::ArtifactError("TP=2 sharding does not support quant_library weights");
    }
    const std::vector<std::uint64_t> dst_shape =
        src0.shape.size() == 1 ? std::vector<std::uint64_t>{dst_rows}
                               : std::vector<std::uint64_t>{dst_rows, cols};
    out_geom = weight_geometry(src0.format, src0.layout, dst_shape);
    std::vector<std::byte> dst(out_geom.bytes);

    if (src0.layout == QuantLayout::Contiguous) {
        const auto wb = word_bytes(src0.format);
        const auto k = src0.shape.size() == 1 ? 1ULL : src0.shape.back();
        for (const auto& s : slices) {
            const auto& g = reader.geometry(s.object);
            if (g.format != src0.format || g.layout != src0.layout ||
                (g.shape.size() == 1 ? 1ULL : g.shape.back()) != k) {
                throw artifact::ArtifactError("TP=2 row-slice group has mismatched Contiguous format");
            }
            const auto& src = cache.acquire(s.object);
            std::memcpy(dst.data() + s.dst_row0 * k * wb, src.data() + s.src_row0 * k * wb,
                        s.nrows * k * wb);
        }
        return dst;
    }

    if (is_shi4_balanced_layout(src0.layout)) {
        // Only the three row-major planes move; the column-indexed tail is
        // shared by every row, so one copy serves the whole destination.
        const auto k   = cols;
        const auto tail = shi4_tail_bytes(src0);
        if (dst_rows % 128 != 0 || src0.shape.back() != k)
            throw artifact::ArtifactError("TP=2 SHI4 row-slice requires M128 alignment");
        bool copied_tail = false;
        for (const auto& s : slices) {
            const auto& g = reader.geometry(s.object);
            if (!is_shi4_balanced_layout(g.layout) || g.format != src0.format ||
                g.shape.back() != k)
                throw artifact::ArtifactError("TP=2 SHI4 row-slice group is incompatible");
            if (s.src_row0 % 128 != 0 || s.nrows % 128 != 0 || s.dst_row0 % 128 != 0)
                throw artifact::ArtifactError("TP=2 SHI4 row-slice must align to 128-row panels");
            const auto& src = cache.acquire(s.object);
            std::memcpy(dst.data() + s.dst_row0 * out_geom.code_bytes_per_row,
                        src.data() + s.src_row0 * g.code_bytes_per_row,
                        s.nrows * g.code_bytes_per_row);
            if (g.high_bytes_per_row > 0)
                std::memcpy(dst.data() + out_geom.high_offset + s.dst_row0 * out_geom.high_bytes_per_row,
                            src.data() + g.high_offset + s.src_row0 * g.high_bytes_per_row,
                            s.nrows * g.high_bytes_per_row);
            std::memcpy(
                dst.data() + out_geom.scale_offset + (s.dst_row0 / 128) * out_geom.scale_row_bytes,
                src.data() + g.scale_offset + (s.src_row0 / 128) * g.scale_row_bytes,
                (s.nrows / 128) * g.scale_row_bytes);
            if (!copied_tail) {
                if (tail != shi4_tail_bytes(out_geom))
                    throw artifact::ArtifactError("TP=2 SHI4 tail width changed under row slicing");
                std::memcpy(dst.data() + out_geom.scale_offset + out_geom.scale_bytes,
                            src.data() + g.scale_offset + g.scale_bytes, tail);
                copied_tail = true;
            }
        }
        return dst;
    }

    if (!is_panel_layout(src0.layout)) {
        throw artifact::ArtifactError("TP=2 row-slice unsupported QuantLayout");
    }
    if (dst_rows % 128 != 0 || cols % 512 != 0) {
        throw artifact::ArtifactError("TP=2 panel row-slice requires M128/K512 alignment");
    }
    const auto k = cols;
    bool copied_signs = false;
    for (const auto& s : slices) {
        const auto& g = reader.geometry(s.object);
        if (g.format != src0.format || g.layout != src0.layout || g.shape.back() != k) {
            throw artifact::ArtifactError("TP=2 row-slice group has incompatible layout/K");
        }
        if (s.src_row0 % 128 != 0 || s.nrows % 128 != 0 || s.dst_row0 % 128 != 0) {
            throw artifact::ArtifactError("TP=2 panel row-slice must align to 128-row panels");
        }
        const auto& src = cache.acquire(s.object);
        std::memcpy(dst.data() + s.dst_row0 * out_geom.code_bytes_per_row,
                    src.data() + s.src_row0 * g.code_bytes_per_row,
                    s.nrows * g.code_bytes_per_row);
        if (g.high_bytes_per_row > 0) {
            std::memcpy(dst.data() + out_geom.high_offset + s.dst_row0 * out_geom.high_bytes_per_row,
                        src.data() + g.high_offset + s.src_row0 * g.high_bytes_per_row,
                        s.nrows * g.high_bytes_per_row);
        }
        std::memcpy(
            dst.data() + out_geom.scale_offset + (s.dst_row0 / 128) * out_geom.scale_row_bytes,
            src.data() + g.scale_offset + (s.src_row0 / 128) * g.scale_row_bytes,
            (s.nrows / 128) * g.scale_row_bytes);

        const auto src_end = g.scale_offset + g.scale_bytes;
        const auto dst_end = out_geom.scale_offset + out_geom.scale_bytes;
        if (has_trailing_h512_signs(g.format, g.layout)) {
            if (!copied_signs) {
                std::memcpy(dst.data() + dst_end, src.data() + src_end, k * 2);
                copied_signs = true;
            }
        }
        if (g.layout == QuantLayout::PquantChannelM128BalancedH512) {
            std::memcpy(dst.data() + dst_end + k * 2 + (s.dst_row0 / 128) * k * 2,
                        src.data() + src_end + k * 2 + (s.src_row0 / 128) * k * 2,
                        (s.nrows / 128) * k * 2);
        }
        if (g.layout == QuantLayout::PquantChannelM128A4AffineH512) {
            const auto src_n = g.shape[g.shape.size() - 2];
            std::memcpy(dst.data() + dst_end + k * 2 + s.dst_row0 * 2,
                        src.data() + src_end + k * 2 + s.src_row0 * 2, s.nrows * 2);
            std::memcpy(dst.data() + dst_end + k * 2 + dst_rows * 2 + s.dst_row0 * 2,
                        src.data() + src_end + k * 2 + src_n * 2 + s.src_row0 * 2, s.nrows * 2);
        }
    }
    return dst;
}

std::vector<std::byte> build_col_sliced_parent(const artifact::Reader& reader, SourceObjectCache& cache,
                                               artifact::ObjectHandle obj, std::uint64_t src_row0,
                                               std::uint64_t rows, std::uint64_t k_dst, int tp_rank,
                                               WeightGeometry& out_geom) {
    const auto& g = reader.geometry(obj);
    if (quant_library::is_type(g.format)) {
        throw artifact::ArtifactError("TP=2 col-slice does not support quant_library weights");
    }
    const auto k_src = g.shape.back();
    if (k_dst * 2 != k_src) {
        throw artifact::ArtifactError("TP=2 col-slice expects exact halving of K");
    }
    const auto col0 = static_cast<std::uint64_t>(tp_rank) * k_dst;
    const std::array<std::uint64_t, 2> col_shape{rows, k_dst};
    out_geom        = weight_geometry(g.format, g.layout, col_shape);
    std::vector<std::byte> dst(out_geom.bytes);
    const auto& src = cache.acquire(obj);

    if (g.layout == QuantLayout::Contiguous) {
        const auto wb = word_bytes(g.format);
        for (std::uint64_t r = 0; r < rows; ++r) {
            std::memcpy(dst.data() + r * k_dst * wb,
                        src.data() + ((src_row0 + r) * k_src + col0) * wb, k_dst * wb);
        }
        return dst;
    }

    if (is_shi4_balanced_layout(g.layout)) {
        // Column slicing halves INT4 pairs, so K must be even and both halves
        // must stay in 128-row panel alignment for the scale plane.
        const int domains = g.layout == QuantLayout::Shi4BalancedTwoDomains ? 2 : 1;
        if (rows % 128 != 0 || k_dst % 128 != 0)
            throw artifact::ArtifactError("TP=2 SHI4 col-slice requires M128/K128 alignment");
        for (std::uint64_t r = 0; r < rows; ++r) {
            std::memcpy(dst.data() + r * out_geom.code_bytes_per_row,
                        src.data() + (src_row0 + r) * g.code_bytes_per_row +
                            static_cast<std::uint64_t>(tp_rank) * out_geom.code_bytes_per_row,
                        out_geom.code_bytes_per_row);
        }
        if (g.high_bytes_per_row > 0) {
            for (std::uint64_t r = 0; r < rows; ++r) {
                std::memcpy(dst.data() + out_geom.high_offset + r * out_geom.high_bytes_per_row,
                            src.data() + g.high_offset + (src_row0 + r) * g.high_bytes_per_row +
                                static_cast<std::uint64_t>(tp_rank) * out_geom.high_bytes_per_row,
                            out_geom.high_bytes_per_row);
            }
        }
        // The scale plane holds 128 output-channel scales that every column half
        // shares, so it copies as a whole.
        std::memcpy(dst.data() + out_geom.scale_offset,
                    src.data() + g.scale_offset + (src_row0 / 128) * g.scale_row_bytes,
                    out_geom.scale_bytes);
        // The tail is column indexed: signs, then one (ci, pre) pair per domain.
        const auto src_tail = src.data() + g.scale_offset + g.scale_bytes;
        auto* dst_tail      = dst.data() + out_geom.scale_offset + out_geom.scale_bytes;
        const auto word     = static_cast<std::uint64_t>(2);
        std::memcpy(dst_tail, src_tail + col0 * word, k_dst * word);
        for (int d = 0; d < domains; ++d) {
            const auto src_domain = src_tail + k_src * word + d * 2 * k_src * word;
            const auto dst_domain = dst_tail + k_dst * word + d * 2 * k_dst * word;
            std::memcpy(dst_domain, src_domain + col0 * word, k_dst * word);
            std::memcpy(dst_domain + k_dst * word, src_domain + k_src * word + col0 * word,
                        k_dst * word);
        }
        return dst;
    }

    if (!is_panel_layout(g.layout)) {
        throw artifact::ArtifactError("TP=2 col-slice unsupported QuantLayout");
    }
    if (g.layout == QuantLayout::PquantChannelM128A4AffineH512) {
        throw artifact::ArtifactError("TP=2 col-slice does not support A4AffineH512");
    }
    if (rows % 128 != 0 || k_dst % 512 != 0) {
        throw artifact::ArtifactError("TP=2 panel col-slice requires M128/K512 alignment");
    }
    const auto half_code_bytes = out_geom.code_bytes_per_row;
    if (g.code_bytes_per_row != half_code_bytes * 2) {
        throw artifact::ArtifactError("TP=2 col-slice code_bytes_per_row must halve evenly");
    }
    for (std::uint64_t r = 0; r < rows; ++r) {
        std::memcpy(dst.data() + r * half_code_bytes,
                    src.data() + (src_row0 + r) * g.code_bytes_per_row +
                        static_cast<std::uint64_t>(tp_rank) * half_code_bytes,
                    half_code_bytes);
    }
    if (g.high_bytes_per_row > 0) {
        const auto half_high_bytes = out_geom.high_bytes_per_row;
        if (g.high_bytes_per_row != half_high_bytes * 2) {
            throw artifact::ArtifactError("TP=2 col-slice high_bytes_per_row must halve evenly");
        }
        for (std::uint64_t r = 0; r < rows; ++r) {
            std::memcpy(dst.data() + out_geom.high_offset + r * half_high_bytes,
                        src.data() + g.high_offset + (src_row0 + r) * g.high_bytes_per_row +
                            static_cast<std::uint64_t>(tp_rank) * half_high_bytes,
                        half_high_bytes);
        }
    }
    const auto panels = rows / 128;
    for (std::uint64_t p = 0; p < panels; ++p) {
        const auto* src_panel = src.data() + g.scale_offset + (src_row0 / 128 + p) * g.scale_row_bytes;
        auto* dst_panel       = dst.data() + out_geom.scale_offset + p * out_geom.scale_row_bytes;
        std::memcpy(dst_panel, src_panel, 256); // 128 BF16 output channel scales co
        std::memcpy(dst_panel + 256, src_panel + 256 + col0 * 2, k_dst * 2); // input scales ci
    }
    const auto src_end = g.scale_offset + g.scale_bytes;
    const auto dst_end = out_geom.scale_offset + out_geom.scale_bytes;
    if (has_trailing_h512_signs(g.format, g.layout)) {
        std::memcpy(dst.data() + dst_end, src.data() + src_end + col0 * 2, k_dst * 2);
    }
    if (g.layout == QuantLayout::PquantChannelM128BalancedH512) {
        for (std::uint64_t p = 0; p < panels; ++p) {
            std::memcpy(dst.data() + dst_end + k_dst * 2 + p * k_dst * 2,
                        src.data() + src_end + k_src * 2 + (src_row0 / 128 + p) * k_src * 2 +
                            col0 * 2,
                        k_dst * 2);
        }
    }
    return dst;
}

std::vector<std::byte> build_gdn_conv_parent(const artifact::Reader& reader, SourceObjectCache& cache,
                                             artifact::ObjectHandle obj, std::uint64_t part_begin,
                                             std::uint64_t qk_width, std::uint64_t v_width,
                                             int tp_rank, WeightGeometry& out_geom) {
    const auto& g = reader.geometry(obj);
    if (g.format != QType::BF16 || g.layout != QuantLayout::Contiguous || g.shape.size() != 2 ||
        g.shape[0] != 4) {
        throw artifact::ArtifactError("TP=2 GDN conv requires BF16 [4, conv_channels]");
    }
    const auto full_ch = qk_width + qk_width + v_width;
    const auto half_q  = qk_width / 2;
    const auto half_v  = v_width / 2;
    const auto half_ch = half_q + half_q + half_v;
    if (g.shape[1] != full_ch || part_begin != 0) {
        throw artifact::ArtifactError("TP=2 GDN conv geometry mismatch");
    }
    const std::array<std::uint64_t, 2> conv_shape{4, half_ch};
    out_geom = weight_geometry(QType::BF16, QuantLayout::Contiguous, conv_shape);
    std::vector<std::byte> dst(out_geom.bytes);
    const auto& src = cache.acquire(obj);
    const auto r    = static_cast<std::uint64_t>(tp_rank);
    for (std::uint64_t tap = 0; tap < 4; ++tap) {
        const auto* src_tap = src.data() + tap * full_ch * 2;
        auto* dst_tap       = dst.data() + tap * half_ch * 2;
        std::memcpy(dst_tap, src_tap + r * half_q * 2, half_q * 2);
        std::memcpy(dst_tap + half_q * 2, src_tap + (qk_width + r * half_q) * 2, half_q * 2);
        std::memcpy(dst_tap + 2 * half_q * 2, src_tap + (2 * qk_width + r * half_v) * 2, half_v * 2);
    }
    return dst;
}

enum class Role { Replicate, RowSlice, ColSlice, GdnConv, ExpertBanked, ZeroSharedDown };

} // namespace

std::vector<std::byte> probe_rebuild(const artifact::Reader& reader, int tp_rank,
                                     std::uint32_t kind) {
    SourceObjectCache cache(reader);
    std::vector<std::byte> bytes;
    WeightGeometry geometry;
    if (kind == 0 || kind == 2) {
        std::vector<RowSubSlice> slices;
        std::uint64_t dst = 0;
        const auto widths = kind == 0
            ? std::array<std::uint64_t, 3>{4096, 2048, 6144}
            : std::array<std::uint64_t, 3>{2048, 2048, 8192};
        std::uint64_t src = 0;
        for (auto width : widths) {
            const auto r0 = src + static_cast<std::uint64_t>(tp_rank) * (width / 2);
            slices.push_back({artifact::ObjectHandle{1}, r0, width / 2, dst});
            dst += width / 2;
            src += width;
        }
        bytes = build_row_sliced_parent(reader, cache, slices, dst, 2048, geometry);
    } else {
        constexpr std::array<std::uint64_t, 4> widths{4096, 512, 4096, 512};
        std::uint64_t src = 0;
        for (auto width : widths) {
            const auto r0 = src + static_cast<std::uint64_t>(tp_rank) * (width / 2);
            std::vector<RowSubSlice> slices{{artifact::ObjectHandle{1}, r0, width / 2, 0}};
            WeightGeometry local;
            auto part = build_row_sliced_parent(reader, cache, slices, width / 2, 2048, local);
            if (geometry.elements == 0) geometry = local;
            if (bytes.empty()) bytes = std::move(part);
            else {
                const auto old = bytes.size();
                bytes.resize(old + part.size());
                // Child halves are separate native parents; this aggregate is audit-only.
                std::memcpy(bytes.data() + old, part.data(), part.size());
            }
            src += width;
        }
    }
    return bytes;
}


std::unique_ptr<ModelShard> materialize_tp_shard(
    const artifact::Reader& reader, const std::shared_ptr<const ModelDefinition>& full_def,
    DeviceContext& device, int tp_size, int tp_rank) {
    if (tp_size != 2 || (tp_rank != 0 && tp_rank != 1)) {
        throw std::invalid_argument("materialize_tp_shard: expects tp_size == 2 and tp_rank in {0, 1}");
    }
    const auto& full_refs = full_def->weight_data();
    const std::size_t n_weights = full_refs.size();
    std::vector<Role> roles(n_weights, Role::Replicate);
    std::vector<int> group_id(n_weights, -1);
    int next_group = 0;

    const auto& cfg_text = full_def->config().text;
    const auto qk_full   = cfg_text.gdn ? cfg_text.gdn->key_width() : 0ULL;
    const auto v_full    = cfg_text.gdn ? cfg_text.gdn->value_width() : 0ULL;

    const auto src_obj0 = [&](WeightId id) {
        return full_def->parameter(id).binding.parts.front().object;
    };
    const auto src_geom0 = [&](WeightId id) -> const WeightGeometry& {
        return reader.geometry(src_obj0(id));
    };

    const auto assign_row_group = [&](std::span<const WeightId> ids) {
        for (const auto id : ids) roles.at(id.index) = Role::RowSlice;
        // Partition into at most 2 groups by source object when objects differ;
        // combine all when same object or all share format/layout (for gate+up).
        if (ids.size() == 2) {
            const int g = next_group++;
            group_id[ids[0].index] = g;
            group_id[ids[1].index] = g;
            return;
        }
        bool all_same_obj = true;
        for (std::size_t i = 1; i < ids.size(); ++i) {
            if (src_obj0(ids[i]) != src_obj0(ids[0])) all_same_obj = false;
        }
        if (all_same_obj) {
            const int g = next_group++;
            for (const auto id : ids) group_id[id.index] = g;
            return;
        }
        if (ids.size() == 4 && src_obj0(ids[0]) == src_obj0(ids[1]) &&
            src_obj0(ids[2]) == src_obj0(ids[3])) {
            const int g0 = next_group++;
            const int g1 = next_group++;
            group_id[ids[0].index] = group_id[ids[1].index] = g0;
            group_id[ids[2].index] = group_id[ids[3].index] = g1;
            return;
        }
        const auto& g0_geom = src_geom0(ids[0]);
        bool same_fmt = true;
        for (std::size_t i = 1; i < ids.size(); ++i) {
            const auto& gi = src_geom0(ids[i]);
            if (gi.format != g0_geom.format || gi.layout != g0_geom.layout) same_fmt = false;
        }
        if (same_fmt) {
            const int g = next_group++;
            for (const auto id : ids) group_id[id.index] = g;
        } else {
            const int ga = next_group++;
            const int gb = next_group++;
            group_id[ids[0].index] = group_id[ids[1].index] = ga;
            group_id[ids[2].index] = group_id[ids[3].index] = gb;
        }
    };

    const auto mark_block = [&](const BlockWeights& b) {
        if (const auto* a = std::get_if<AttentionWeights>(&b.mixer)) {
            const std::array ids{a->query, a->key, a->gate, a->value};
            assign_row_group(ids);
            roles.at(a->output.index) = Role::ColSlice;
        } else {
            const auto& g = std::get<GdnWeights>(b.mixer);
            const std::array qkvz{g.query, g.key, g.value, g.z};
            assign_row_group(qkvz);
            const std::array ab{g.a_projection, g.b_projection};
            assign_row_group(ab);
            roles.at(g.a_log.index)       = Role::RowSlice;
            roles.at(g.dt_bias.index)     = Role::RowSlice;
            roles.at(g.convolution.index) = Role::GdnConv;
            roles.at(g.output.index)      = Role::ColSlice;
        }
        if (const auto* d = std::get_if<DenseWeights>(&b.ffn)) {
            const std::array gu{d->gate, d->up};
            assign_row_group(gu);
            roles.at(d->down.index) = Role::ColSlice;
        } else if (const auto* m = std::get_if<MoeWeights>(&b.ffn)) {
            if (tp_rank == 1) {
                roles.at(m->shared.down.index) = Role::ZeroSharedDown;
            }
            for (const auto& expert : m->experts) {
                roles.at(expert.gate.index) = Role::ExpertBanked;
                roles.at(expert.up.index)   = Role::ExpertBanked;
                roles.at(expert.down.index) = Role::ExpertBanked;
            }
        }
    };

    const auto& mw = full_def->weights();
    for (const auto& layer : mw.text.layers) mark_block(layer);
    if (mw.mtp) mark_block(mw.mtp->layer);

    SourceObjectCache cache(reader);
    for (std::size_t i = 0; i < n_weights; ++i) {
        if (roles[i] == Role::ExpertBanked || roles[i] == Role::ZeroSharedDown) continue;
        for (const auto& p : full_def->parameter({i}).binding.parts) {
            cache.add_ref(p.object);
        }
    }

    auto sharded_def = shard_definition_tp(full_def, tp_size, tp_rank);
    auto storage     = std::make_unique<ShardedWeightStorage>();
    std::vector<BoundWeight> bound(n_weights);

    // Reserve enough space in storage->parents so pointers stay stable.
    const std::size_t max_parents = reader.directory().objects.size() + n_weights;
    storage->parents.reserve(max_parents);

    auto upload_parent = [&](WeightGeometry geom, std::vector<std::byte> host_bytes) -> const WeightParent* {
        device.bind_to_current_thread();
        DeviceBuffer buf(device.device(), host_bytes.size());
        if (host_bytes.size() > 0) {
            CUDA_CHECK(cudaMemcpyAsync(buf.data(), host_bytes.data(), host_bytes.size(),
                                       cudaMemcpyHostToDevice, device.transfer_stream()));
            CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream()));
        }
        storage->stats.device_capacity_bytes += buf.size();
        storage->stats.h2d_bytes += host_bytes.size();
        storage->stats.device_object_count += 1;
        storage->stats.read_bytes += host_bytes.size();
        storage->parents.push_back(
            {std::move(geom), device.device(), static_cast<const std::byte*>(buf.data()), {}});
        storage->device_buffers.push_back(std::move(buf));
        return &storage->parents.back();
    };

    // Map from source ObjectHandle index -> replicated GPU WeightParent* (handles shared emb/head).
    std::map<std::size_t, const WeightParent*> replicated_parents;
    std::map<std::uint64_t, const WeightParent*> zero_shared_parents;

    // Collect grouped RowSlice weights
    std::vector<std::vector<WeightId>> groups(next_group);
    for (std::size_t i = 0; i < n_weights; ++i) {
        if (group_id[i] >= 0) groups[group_id[i]].push_back({i});
    }

    for (const auto& grp : groups) {
        if (grp.empty()) continue;
        std::vector<RowSubSlice> sub_slices;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> out_ranges; // element [begin, end)
        std::uint64_t dst_row = 0;
        std::uint64_t cols    = 0;

        for (const auto id : grp) {
            const auto& ref = full_def->parameter(id);
            const auto k    = ref.shape.size() >= 2 ? ref.shape.back() : 1ULL;
            if (cols == 0) cols = k;
            const std::uint64_t out_elem_begin = dst_row * k;
            for (const auto& part : ref.binding.parts) {
                const auto& g = reader.geometry(part.object);
                const auto gk = g.shape.size() >= 2 ? g.shape.back() : 1ULL;
                const auto part_rows = (part.end - part.begin) / gk;
                const auto half_rows = part_rows / 2;
                const auto src_r0    = part.begin / gk + static_cast<std::uint64_t>(tp_rank) * half_rows;
                sub_slices.push_back({part.object, src_r0, half_rows, dst_row});
                dst_row += half_rows;
            }
            out_ranges.emplace_back(out_elem_begin, dst_row * k);
        }
        WeightGeometry parent_geom;
        auto bytes = build_row_sliced_parent(reader, cache, sub_slices, dst_row, cols, parent_geom);
        const auto* parent = upload_parent(std::move(parent_geom), std::move(bytes));
        for (const auto& s : sub_slices) cache.release(s.object);

        for (std::size_t j = 0; j < grp.size(); ++j) {
            const auto id    = grp[j];
            const auto& full = full_refs[id.index];
            WeightView view{sharded_def->parameter(id).shape,
                            {{parent, out_ranges[j].first, out_ranges[j].second}}};
            bound[id.index] = {full.name, full.source_objects, std::move(view), full.uses};
        }
    }

    // Handle standalone weights (Replicate, standalone RowSlice, ColSlice, GdnConv)
    for (std::size_t i = 0; i < n_weights; ++i) {
        if (group_id[i] >= 0) continue;
        const auto& ref  = full_def->parameter({i});
        const auto& full = full_refs[i];
        const auto& sshape = sharded_def->parameter({i}).shape;

        if (roles[i] == Role::ExpertBanked) {
            bound[i] = {full.name, full.source_objects, WeightView{ref.shape, {}}, full.uses};
            continue;
        }

        if (roles[i] == Role::ZeroSharedDown) {
            const auto& part = ref.binding.parts.front();
            const auto& g    = reader.geometry(part.object);
            const WeightParent* parent = nullptr;
            auto it                    = zero_shared_parents.find(g.bytes);
            if (it != zero_shared_parents.end()) {
                parent = it->second;
            } else {
                device.bind_to_current_thread();
                DeviceBuffer zero_buf(device.device(), g.bytes);
                zero_buf.fill(0);
                storage->stats.device_capacity_bytes += zero_buf.size();
                storage->stats.device_object_count += 1;
                storage->parents.push_back(
                    {g, device.device(), static_cast<const std::byte*>(zero_buf.data()), {}});
                storage->device_buffers.push_back(std::move(zero_buf));
                parent = &storage->parents.back();
                zero_shared_parents.emplace(g.bytes, parent);
            }
            bound[i] = {full.name, full.source_objects, WeightView{ref.shape, {{parent, 0, g.elements}}},
                        full.uses};
            continue;
        }

        if (roles[i] == Role::Replicate) {
            WeightView view{ref.shape, {}};
            for (const auto& part : ref.binding.parts) {
                const WeightParent* parent = nullptr;
                auto it = replicated_parents.find(part.object.index);
                if (it != replicated_parents.end()) {
                    parent = it->second;
                } else {
                    const auto& bytes = cache.acquire(part.object);
                    parent            = upload_parent(reader.geometry(part.object), bytes);
                    replicated_parents.emplace(part.object.index, parent);
                }
                view.parts.push_back({parent, part.begin, part.end});
                cache.release(part.object);
            }
            bound[i] = {full.name, full.source_objects, std::move(view), full.uses};
            continue;
        }

        if (ref.binding.parts.size() != 1) {
            throw artifact::ArtifactError(full.name + ": TP=2 standalone slice expects single-part binding");
        }
        const auto& part = ref.binding.parts.front();
        const auto& g    = reader.geometry(part.object);
        WeightGeometry parent_geom;
        std::vector<std::byte> bytes;

        if (roles[i] == Role::RowSlice) {
            const auto gk        = g.shape.size() >= 2 ? g.shape.back() : 1ULL;
            const auto part_rows = (part.end - part.begin) / gk;
            const auto half_rows = part_rows / 2;
            const auto src_r0    = part.begin / gk + static_cast<std::uint64_t>(tp_rank) * half_rows;
            const std::array sub{RowSubSlice{part.object, src_r0, half_rows, 0}};
            bytes = build_row_sliced_parent(reader, cache, sub, half_rows, gk, parent_geom);
        } else if (roles[i] == Role::ColSlice) {
            const auto gk        = g.shape.back();
            const auto rows      = (part.end - part.begin) / gk;
            const auto src_r0    = part.begin / gk;
            const auto k_dst     = gk / 2;
            bytes = build_col_sliced_parent(reader, cache, part.object, src_r0, rows, k_dst, tp_rank,
                                            parent_geom);
        } else { // Role::GdnConv
            bytes = build_gdn_conv_parent(reader, cache, part.object, part.begin, qk_full, v_full,
                                          tp_rank, parent_geom);
        }
        cache.release(part.object);
        const auto elems   = parent_geom.elements;
        const auto* parent = upload_parent(std::move(parent_geom), std::move(bytes));
        WeightView view{sshape, {{parent, 0, elems}}};
        bound[i] = {full.name, full.source_objects, std::move(view), full.uses};
    }

    std::vector<ExpertBankSource> banks(full_def->expert_banks().size());
    storage->resident_by_bank.resize(full_def->expert_banks().size());
    if (!full_def->expert_banks().empty()) {
        // Claim only placeholder parameter slots so select_weights materializes just
        // this bank's EP expert slices without re-materializing all non-expert weights.
        const std::vector<artifact::ParameterReference> expert_placeholders(3);
        const auto shard_moe_block = [&](const BlockWeights& b) {
            const auto* m = std::get_if<MoeWeights>(&b.ffn);
            if (!m) return;
            const auto& moe_cfg = std::get<MoeConfig>(cfg_text.ffn);
            const auto range = partition_range(static_cast<std::uint32_t>(m->experts.size()),
                                               static_cast<std::uint32_t>(tp_size),
                                               static_cast<std::uint32_t>(tp_rank));
            std::vector<std::uint32_t> owned_ids;
            owned_ids.reserve(range.size);
            for (std::uint32_t idx = 0; idx < range.size; ++idx) {
                owned_ids.push_back(range.begin + idx);
            }
            if (m->bank.index >= full_def->expert_banks().size()) {
                throw std::out_of_range("expert bank index out of range");
            }
            const auto& full_bank = full_def->expert_banks()[m->bank.index];
            const ExpertWeightPartition part{
                full_bank,
                {WeightId{0}, WeightId{1}, WeightId{2}},
                {owned_ids, {0, moe_cfg.moe_intermediate_size}}};
            auto selected = select_weights(reader, expert_placeholders, {}, std::span(&part, 1),
                                           device.device());
            auto plan     = artifact::plan_materialization(reader, selected.requests);
            const auto req_ids = plan.requests;
            device.bind_to_current_thread();
            auto art = artifact::materialize(reader, std::move(plan), device.transfer_view());
            std::vector<WeightParent> parents(req_ids.size());
            for (const auto id : req_ids) {
                parents.at(id.index) = art.parent(id, device.device());
            }
            selected.expert_descriptions.at(0).count =
                static_cast<std::uint32_t>(m->experts.size());
            auto resident_vec =
                bind_selected_experts(selected, req_ids, parents, device.device());
            storage->stats.read_bytes += art.stats().read_bytes;
            storage->stats.h2d_bytes += art.stats().h2d_bytes;
            storage->stats.device_capacity_bytes += art.stats().device_capacity_bytes;
            storage->stats.device_object_count += art.stats().device_object_count;
            storage->expert_artifacts.push_back(std::move(art));
            storage->resident_by_bank.at(m->bank.index) =
                std::make_unique<moe::ResidentExpertBank>(std::move(resident_vec.at(0)));
            banks.at(m->bank.index).gate_up.layout = full_bank.gate_up.layout;
            banks.at(m->bank.index).down.layout    = full_bank.down.layout;
        };
        for (const auto& layer : mw.text.layers) shard_moe_block(layer);
        if (mw.mtp) shard_moe_block(mw.mtp->layer);
    }

    return std::unique_ptr<ModelShard>(
        new ModelShard(std::move(sharded_def), std::move(storage), std::move(bound),
                       std::move(banks)));
}

} // namespace shifter_native::models::qwen3_5

PYBIND11_MODULE(qwen4_tp_slice_probe,m){
 m.def("rebuild",[](std::string path,int rank,std::uint32_t kind){
  shifter_native::artifact::Reader r(path); const auto b=shifter_native::models::qwen3_5::probe_rebuild(r,rank,kind); pybind11::bytes raw(reinterpret_cast<const char*>(b.data()),b.size()); return raw;
 });
}
