#include "shifter/kernels/cuda/linear_attention/gated_delta_net/recurrence/plan.h"
#include <climits>
#include <cstdlib>

namespace shifter_native::ops::detail::gated_delta_net {
RecurrenceRoute select_recurrence_route(int /*qk_heads*/, int /*value_heads*/, int tokens) {
    return tokens < 16 ? RecurrenceRoute::Recurrent : RecurrenceRoute::Chunked;
}

int select_value_tile(int /*qk_heads*/, int value_heads, int /*tokens*/, int multiprocessor_count) {
    // Small grids need the narrowest stripe. Otherwise use fixed relative tile costs
    // to weight the SM-wave count. These are launch-heuristic weights, not measured latency.
    // Wider stripes reduce replicated packet reads but retain more state per CTA.
    //
    // Experiment override: the weights below are estimates, and on a 68-multiprocessor part
    // the heuristic's 48-block choice leaves 20 of them idle. Measuring the alternatives
    // needs a way to select one, so SHIFTER_GATED_DELTA_VALUE_TILE can pin it. Unset keeps
    // the heuristic exactly.
    if (const char* pinned = std::getenv("SHIFTER_GATED_DELTA_VALUE_TILE")) {
        const int tile = std::atoi(pinned);
        if (tile == 8 || tile == 16 || tile == 32 || tile == 64) return tile;
    }
    if (static_cast<std::int64_t>(value_heads) * 16 <= multiprocessor_count) return 8;
    int best               = 64;
    std::int64_t best_work = INT64_MAX;

    struct Choice {
        int tile, cost;
    };

    for (const auto [tile, cost] : {Choice{64, 34}, Choice{32, 20}, Choice{16, 13}}) {
        const auto blocks = static_cast<std::int64_t>(value_heads) * (kStateDim / tile);
        const auto waves  = (blocks + multiprocessor_count - 1) / multiprocessor_count;
        const auto work   = waves * cost;
        if (work < best_work) {
            best      = tile;
            best_work = work;
        }
    }
    return best;
}

} // namespace shifter_native::ops::detail::gated_delta_net
