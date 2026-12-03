// SPDX-License-Identifier: Apache-2.0
// Geometry probe for TP=2 weight sharding.
//
// Runs only `read_definition` + `shard_definition_tp`: no device context, no
// kernel, no allocation. The goal is to pin down the sharded shape contract
// before anything touches a GPU.
//
//   tools/gen_tp_shard_artifact.py /tmp/tp_shard.cache
//   ./tp_shard_probe /tmp/tp_shard.cache
//
// The artifact is generated at 1/10th scale (hidden 512, inter 1024) but with
// the same alignment rules the 27B shapes use: M128 panels, K512 columns,
// even head counts.

#include "shifter/recipes/shifter/qwen3_5/native/definition.h"
#include "shifter/recipes/shifter/qwen3_5/native/weights.h"
#include "shifter/weights/native/reader.h"

#include <array>
#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace shifter_native;
using namespace shifter_native::models::qwen3_5;

namespace {

int failures = 0;

void expect(bool condition, const std::string& what) {
    if (condition) {
        std::printf("  ok   %s\n", what.c_str());
    } else {
        std::printf("  FAIL %s\n", what.c_str());
        ++failures;
    }
}

std::string shape_text(const std::vector<std::uint64_t>& shape) {
    std::string out = "[" + std::to_string(shape.empty() ? 0 : shape[0]);
    for (std::size_t i = 1; i < shape.size(); ++i) out += ", " + std::to_string(shape[i]);
    return out + "]";
}

// Locate a parameter by its bound role name. WeightIds are not stable across
// artifacts, so the probe resolves names instead of hardcoding indices.
struct Resolved {
    models::WeightId id;
    std::vector<std::uint64_t> shape;
};

Resolved resolve(const std::shared_ptr<const ModelDefinition>& def, const std::string& name) {
    const auto& weights = def->weight_data();
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (weights[i].name == name)
            return {models::WeightId{i}, def->parameter(models::WeightId{i}).shape};
    }
    throw std::runtime_error("parameter not found: " + name);
}

bool name_exists(const std::shared_ptr<const ModelDefinition>& def, const std::string& name) {
    for (const auto& w : def->weight_data())
        if (w.name == name) return true;
    return false;
}

// Artifacts differ in which layers hold full attention: the synthetic probe
// artifact puts attention at 0, the real 27B GGUF at 3 (16 of 64 layers).
// Probing for the role name keeps one probe valid for both.
int first_layer_with(const std::shared_ptr<const ModelDefinition>& def, const std::string& suffix) {
    for (int layer = 0; layer < 512; ++layer) {
        if (name_exists(def, "text/layers/" + std::to_string(layer) + "/" + suffix))
            return layer;
    }
    return -1;
}

struct Slicing {
    std::string name;
    enum class Axis { Row, Column, Replicated } axis;
};

void check_rank(const std::shared_ptr<const ModelDefinition>& full, int rank,
                const std::vector<Slicing>& expectations, double hidden_divisor,
                double inter_divisor, int heads, int kv_heads) {
    auto shard = shard_definition_tp(full, 2, rank);
    std::printf("rank %d\n", rank);

    for (const auto& e : expectations) {
        const auto whole = resolve(full, e.name);
        const auto half  = resolve(shard, e.name);
        const auto want  = shape_text(whole.shape);

        switch (e.axis) {
        case Slicing::Axis::Row: {
            const auto got = shape_text(half.shape);
            // Row slicing halves the leading axis. 1-D tensors (a_log, dt_bias)
            // legitimately shard too, so only the trailing axes are compared.
            const bool ok = !half.shape.empty() && !whole.shape.empty() &&
                            whole.shape[0] % 2 == 0 && half.shape[0] == whole.shape[0] / 2 &&
                            half.shape.size() == whole.shape.size() &&
                            std::equal(half.shape.begin() + 1, half.shape.end(),
                                       whole.shape.begin() + 1);
            expect(ok, e.name + " row-halved: " + want + " -> " + got);
            break;
        }
        case Slicing::Axis::Column: {
            const auto got = shape_text(half.shape);
            const bool ok = half.shape.size() >= 2 && half.shape.back() == whole.shape.back() / 2 &&
                            half.shape[0] == whole.shape[0] && whole.shape.back() % 2 == 0;
            expect(ok, e.name + " col-halved: " + want + " -> " + got);
            break;
        }
        case Slicing::Axis::Replicated: {
            const auto got = shape_text(half.shape);
            expect(got == want, e.name + " replicated: " + want + " -> " + got);
            break;
        }
        }
    }

    // Topology must describe the shard, not the whole model.
    const auto& cfg = shard->config().text;
    expect(double(cfg.hidden_size) == hidden_divisor * 1.0,
           "hidden stays unsharded: " + std::to_string(cfg.hidden_size));
    expect(cfg.attention && cfg.attention->num_attention_heads == heads,
           "attention heads halved: " + std::to_string(cfg.attention ? cfg.attention->num_attention_heads : -1));
    expect(cfg.attention && cfg.attention->num_key_value_heads == kv_heads,
           "kv heads halved: " +
               std::to_string(cfg.attention ? cfg.attention->num_key_value_heads : -1));
    const auto* dense = std::get_if<DenseConfig>(&cfg.ffn);
    expect(dense && dense->intermediate_size == int(inter_divisor),
           "intermediate halved: " +
               std::to_string(dense ? dense->intermediate_size : -1));
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <artifact.cache>\n", argv[0]);
        return 2;
    }

    try {
        artifact::Reader reader(argv[1]);
        auto full = read_definition(reader);

        // `--list` dumps the bound role names, which is how the probe adapts to
        // an artifact whose naming differs from the synthetic generator.
        if (std::string(argv[2] ? argv[2] : "") == "--list") {
            const auto& w = full->weight_data();
            std::printf("count=%zu\n", w.size());
            for (std::size_t i = 0; i < w.size(); ++i)
                std::printf("  %s\n", w[i].name.c_str());
            return 0;
        }

        const int attn_layer = first_layer_with(full, "attention/query");
        const int gdn_layer  = first_layer_with(full, "gdn/query");
        if (attn_layer < 0 || gdn_layer < 0) {
            std::fprintf(stderr, "artifact has no attention or gdn layer\n");
            return 1;
        }
        std::printf("attention layer=%d  gdn layer=%d\n", attn_layer, gdn_layer);

        const std::string a = "text/layers/" + std::to_string(attn_layer) + "/";
        const std::string g = "text/layers/" + std::to_string(gdn_layer) + "/";
        const std::vector<Slicing> expectations = {
            // Fused mixer parents are row-sharded, so each banded role halves rows.
            {a + "attention/query", Slicing::Axis::Row},
            {a + "attention/key", Slicing::Axis::Row},
            {a + "attention/gate", Slicing::Axis::Row},
            {a + "attention/value", Slicing::Axis::Row},
            {a + "attention/output", Slicing::Axis::Column},
            {g + "gdn/query", Slicing::Axis::Row},
            {g + "gdn/key", Slicing::Axis::Row},
            {g + "gdn/value", Slicing::Axis::Row},
            {g + "gdn/z", Slicing::Axis::Row},
            {g + "gdn/output", Slicing::Axis::Column},
            {g + "gdn/a_projection", Slicing::Axis::Row},
            {g + "gdn/b_projection", Slicing::Axis::Row},
            {g + "gdn/a_log", Slicing::Axis::Row},
            {g + "gdn/dt_bias", Slicing::Axis::Row},
            {g + "gdn/convolution", Slicing::Axis::Column},
            {a + "mlp/gate", Slicing::Axis::Row},
            {a + "mlp/up", Slicing::Axis::Row},
            {a + "mlp/down", Slicing::Axis::Column},
            {g + "mlp/gate", Slicing::Axis::Row},
            {g + "mlp/up", Slicing::Axis::Row},
            {g + "mlp/down", Slicing::Axis::Column},
            // Replicated: embeddings, output head, norms, and the rotary norms.
            {"text/token_embedding", Slicing::Axis::Replicated},
            {"text/output_head", Slicing::Axis::Replicated},
            {"text/final_norm", Slicing::Axis::Replicated},
            {a + "input_norm", Slicing::Axis::Replicated},
            {a + "post_attention_norm", Slicing::Axis::Replicated},
            {a + "attention/query_norm", Slicing::Axis::Replicated},
            {a + "attention/key_norm", Slicing::Axis::Replicated},
            {g + "gdn/norm", Slicing::Axis::Replicated},
        };

        const auto& cfg = full->config().text;
        const int heads     = cfg.attention->num_attention_heads / 2;
        const int kv_heads  = cfg.attention->num_key_value_heads / 2;
        const auto* dense   = std::get_if<DenseConfig>(&cfg.ffn);
        const int inter     = dense->intermediate_size / 2;

        std::printf("tp_shard_probe: %s\n", argv[1]);
        std::printf("full config: hidden=%d heads=%d kv=%d inter=%d\n", cfg.hidden_size,
                    cfg.attention->num_attention_heads, cfg.attention->num_key_value_heads,
                    dense->intermediate_size);
        check_rank(full, 0, expectations, cfg.hidden_size, inter, heads, kv_heads);
        check_rank(full, 1, expectations, cfg.hidden_size, inter, heads, kv_heads);

        // Ranking must fail loudly rather than silently shard by an unsupported
        // factor: the codec and geometry depend on exact halving.
        int rejected = 0;
        for (int tp : {3, 4}) {
            try {
                // The call must throw; a returned definition would be the bug.
                (void)shard_definition_tp(full, tp, 0);
                std::printf("  FAIL tp=%d admitted (expected rejection for tp != 2)\n", tp);
                ++failures;
            } catch (const std::exception& e) {
                std::printf("  ok   tp=%d rejected: %s\n", tp, e.what());
                ++rejected;
            }
        }
        expect(rejected == 2, "unsupported tp sizes rejected");

        // tp=1 is the supported identity mapping; it must not halve anything.
        {
            auto same = shard_definition_tp(full, 1, 0);
            const auto q = resolve(full, "text/layers/" + std::to_string(attn_layer) + "/attention/query");
            expect(resolve(same, "text/layers/" + std::to_string(attn_layer) + "/attention/query").shape ==
                       q.shape,
                   "tp=1 is identity for attention/query");
            expect(same->config().text.attention->num_attention_heads ==
                       full->config().text.attention->num_attention_heads,
                   "tp=1 keeps attention head count");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }

    if (failures) {
        std::printf("tp_shard_probe FAILED: %d check(s)\n", failures);
        return 1;
    }
    std::printf("tp_shard_probe passed\n");
    return 0;
}
