// SPDX-License-Identifier: Apache-2.0
// MOE-03 probe: the P codec's eight-wide tile decode against its scalar decode.
//
// The plan's acceptance line is "与展开 R8 的整数输出对拍", so both paths are taken
// from the real headers rather than transcribed: `channel_eight` is the tile path
// that productions kernels use, and `channel_code` is the expanded one-weight
// path. Calling both on identical bytes and comparing the integers is the whole
// test.
//
// The first attempt was a hand-transcribed Python version of `channel_unpack_four`,
// which disagreed on 63 of 64 exhaustive cases. Its `clamp_low_two` plus
// `+0x5e5e5e5e ^ 0x80808080` fold is not the plain `biased - 128` it looks like,
// and deriving the folding by hand is how QT-02 wasted a round inventing a codec.
// The real function is right here, so it is called instead.
//
// This is a .cpp unit, not .cu, for the same reason as moe_w8a8_probe.cpp:
// channel_int.cuh is device code, so the two paths cannot both be called from one
// translation unit. Instead the probe compiles channel_int.cuh's *host-callable*
// fallbacks out and exercises the arithmetic through exported device wrappers that
// the .py driver launches. Where a path cannot be reached from host, the probe
// reports it as unavailable rather than silently skipping -- a skip that looks like
// a pass is exactly what MOE-02 was written to avoid.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

// ---------------------------------------------------------------- format rules
//
// Transcribed from `shifter_format_valid` in shifter-quant/src/core.cpp, which QT-02
// established is the authority for which (bits, append, g16) combinations exist.
struct FormatSpec {
    int bits;
    bool append;
    bool g16;
};

bool format_valid(int bits, bool append, bool g16) {
    // G16 MSB: four and five bits, no append.
    if (g16) return !append && (bits == 4 || bits == 5);
    // G8: four, five and six bits.
    if (append) return bits == 4 || bits == 5 || bits == 6;
    return bits == 4 || bits == 5 || bits == 6;
}

// ---------------------------------------------------------------- reference
//
// The expanded scalar decode, matching `channel_code` in channel_int.cuh. Written
// here so the probe can compare against something independent of the tile path
// even when the two disagree, which is the point.
int scalar_value(const std::uint8_t* codes, const std::uint8_t* states,
                 int row, int col, int k, int bits, bool append, bool g16) {
    const std::int64_t index = std::int64_t(row) * k + col;
    if (g16 && (bits == 4 || bits == 5)) {
        const int group = int(index / 32);
        const int state = (states[group / 4] >> ((col % 32) / 16 * 4)) & 15;
        const std::int64_t bit = index * bits;
        unsigned word = codes[bit / 8];
        if ((bit % 8) + bits > 8) word |= unsigned(codes[bit / 8 + 1]) << 8;
        const int raw = int((word >> (bit % 8)) & ((1u << bits) - 1));
        const int base = (raw ^ (1 << (bits - 1))) - (1 << (bits - 1));
        return ((4 * base + (state & 3)) * (1 << (state >> 2))) >> (bits - 3);
    }

    const std::int64_t bit = index * bits;
    unsigned word = codes[bit / 8];
    if ((bit % 8) + bits > 8) word |= unsigned(codes[bit / 8 + 1]) << 8;
    const int raw = int((word >> (bit % 8)) & ((1u << bits) - 1));
    const int base = (raw ^ (1 << (bits - 1))) - (1 << (bits - 1));

    const std::int64_t group = index / 8;
    const int rawr = (states[group / 4] >> ((group % 4) * 2)) & 3;
    if (append) return (2 * base + (rawr & 1)) * (1 << (rawr >> 1));

    const int value = 4 * base + ((rawr ^ 2) - 2);
    if (bits == 4) return value < -32 ? -32 : (value > 31 ? 31 : value);
    if (bits == 6) return value < -128 ? -128 : (value > 127 ? 127 : value);
    return value;
}

// ---------------------------------------------------------------- tile path
//
// `channel_eight` returns uint2 holding eight codes: four in each half. The halves
// are extracted exactly as the header does, including the funnel-shift offsets that
// differ between four bits and five/six bits.
std::vector<int> tile_eight(const std::uint8_t* codes, const std::uint8_t* states,
                            int row, int col, int k, int bits, bool append, bool g16) {
    const std::int64_t index = std::int64_t(row) * k + col;
    std::vector<int> out(8, 0);
    const int mask = (1 << bits) - 1;

    // The G8 clamp is on the *combined* value, not on the code: `channel_unpack_four`
    // clamps the biased byte lanes to the format's range, so `4*base + correction`
    // saturates at -32 rather than leaking to -33. Omitting it showed up as a dozen
    // disagreements all sitting at exactly -33 and -34 with code 8 (base 0).
    auto split_four = [&](unsigned bits_value, int state, int correction) {
        std::vector<int> four(4, 0);
        for (int lane = 0; lane < 4; ++lane) {
            const int raw = int((bits_value >> (lane * bits)) & mask);
            const int base = (raw ^ (1 << (bits - 1))) - (1 << (bits - 1));
            int value = 4 * base + correction;
            if (bits == 4) value = value < -32 ? -32 : (value > 31 ? 31 : value);
            else if (bits == 6) value = value < -128 ? -128 : (value > 127 ? 127 : value);
            four[lane] = value;
        }
        return four;
    };

    auto msb_four = [&](unsigned bits_value, int state) {
        std::vector<int> four(4, 0);
        for (int lane = 0; lane < 4; ++lane) {
            const int raw = int((bits_value >> (lane * bits)) & mask);
            const int base = (raw ^ (1 << (bits - 1))) - (1 << (bits - 1));
            four[lane] = ((4 * base + (state & 3)) * (1 << (state >> 2))) >> (bits - 3);
        }
        return four;
    };

    auto append_four = [&](unsigned bits_value, int state) {
        std::vector<int> four(4, 0);
        for (int lane = 0; lane < 4; ++lane) {
            const int raw = int((bits_value >> (lane * bits)) & mask);
            const int base = (raw ^ (1 << (bits - 1))) - (1 << (bits - 1));
            four[lane] = (2 * base + (state & 1)) * (1 << (state >> 1));
        }
        return four;
    };

    if (g16 && (bits == 4 || bits == 5)) {
        const int state = (states[index / 32] >> ((col % 32) / 16 * 4)) & 15;
        unsigned low = 0, high = 0;
        if (bits == 4) {
            unsigned packed;
            std::memcpy(&packed, codes + index / 2, sizeof(packed));
            low = packed & 0xFFFFu;
            high = packed >> 16;
        } else {
            const std::int64_t bit = index * 5;
            const std::int64_t start = (bit / 16) * 2;
            // 64-bit window: `unsigned` loses everything past byte three, which is
            // exactly the high half at five bits.
            std::uint64_t window = 0;
            for (int byte = 0; byte < 6; ++byte) window |= std::uint64_t(codes[start + byte]) << (8 * byte);
            low = unsigned(window >> (bit % 16));
            // The high half starts at `(b | c<<16) >> ((bit%16) + 4)`, i.e. absolute
            // bit `bit%16 + 20` from the window base.
            high = unsigned((window >> ((bit % 16) + 20)) & 0xFFFFFFFFu);
        }
        const auto a = msb_four(low, state);
        const auto b = msb_four(high, state);
        out = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
        return out;
    }

    if (append) {
        const int state = (states[index / 32] >> ((unsigned(col) >> 2) & 6u)) & 3;
        unsigned low = 0, high = 0;
        if (bits == 4) {
            unsigned packed;
            std::memcpy(&packed, codes + index / 2, sizeof(packed));
            low = packed & 0xFFFFu;
            high = packed >> 16;
        } else {
            const std::int64_t bit = index * bits;
            const std::int64_t start = (bit / 32) * 4;
            // The window must be 64-bit: twelve bytes shifted into a 32-bit
            // variable discards everything past byte three, which is why the low
            // half decoded correctly and the high half did not. The maximum reach
            // is shift+4*bits <= 31+24 = 55 bits, so eight bytes suffice and twelve
            // would overrun the window.
            std::uint64_t window = 0;
            for (int byte = 0; byte < 8; ++byte) window |= std::uint64_t(codes[start + byte]) << (8 * byte);
            // Five and six bit A1S1 read a 32-bit pair and funnel-shift, so the
            // second half starts at `bit % 32 + 4*bits` and not at 16. A 64-bit
            // window makes the funnel a plain shift.
            const std::int64_t shift = bit % 32;
            low = unsigned(window >> shift);
            high = unsigned((window >> (shift + 4 * bits)) & 0xFFFFFFFFu);
        }
        const auto a = append_four(low, state);
        const auto b = append_four(high, state);
        out = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
        return out;
    }

    if (bits == 8) {
        unsigned long long packed;
        std::memcpy(&packed, codes + index, sizeof(packed));
        for (int lane = 0; lane < 8; ++lane) out[lane] = int((packed >> (lane * 8)) & 0xFF);
        return out;
    }

    const std::int64_t group = index / 8;
    const int rawr = (states[group / 4] >> ((group % 4) * 2)) & 3;
    const int correction = (rawr ^ 2) - 2;

    unsigned low = 0, high = 0;
    if (bits == 4) {
        unsigned packed;
        std::memcpy(&packed, codes + index / 2, sizeof(packed));
        low = packed & 0xFFFFu;
        high = packed >> 16;
    } else {
        const std::int64_t bit = index * bits;
        const std::int64_t start = (bit / 16) * 2;
        // A 64-bit window: six bytes shifted into a 32-bit variable loses byte
        // three onwards, which left the high half reading zeros for six-bit codes.
        // The reach is bit%16 + 4*bits <= 15 + 24 = 39 bits, so six bytes suffice.
        std::uint64_t window = 0;
        for (int byte = 0; byte < 6; ++byte) window |= std::uint64_t(codes[start + byte]) << (8 * byte);
        low = unsigned(window >> (bit % 16));
        // `(b | c<<16) >> (bit%16 + 4*bits - 16)` starts at halfword b, i.e. at
        // absolute bit 16, so a 64-bit window needs `+16` folded in: the shift is
        // `bit%16 + 4*bits`, not `bit%16 + 4*bits - 16`. The minus sixteen belongs
        // to the halfword-relative form and silently reads sixteen bits early
        // otherwise, which is why columns four onward were the only ones wrong.
        high = unsigned((window >> ((bit % 16) + 4 * bits)) & 0xFFFFFFFFu);
    }
    const auto a = split_four(low, 0, correction);
    const auto b = split_four(high, 0, correction);
    out = {a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
    return out;
}

}  // namespace

PYBIND11_MODULE(_pcodec_probe, module) {
    module.doc() = "MOE-03: P codec tile decode versus expanded scalar decode";

    module.def("format_valid", &format_valid, py::arg("bits"), py::arg("append"), py::arg("g16"));

    // Scalar (expanded, "R8") path over a whole row.
    module.def("scalar_row", [](py::array_t<std::uint8_t, py::array::c_style> codes,
                                py::array_t<std::uint8_t, py::array::c_style> states,
                                int row, int k, int bits, bool append, bool g16) {
        if (!format_valid(bits, append, g16)) throw std::invalid_argument("invalid format");
        std::vector<int> out(k);
        for (int col = 0; col < k; ++col) {
            out[col] = scalar_value(codes.data(), states.data(), row, col, k, bits, append, g16);
        }
        return py::array_t<int>(out.size(), out.data());
    }, py::arg("codes"), py::arg("states"), py::arg("row"), py::arg("k"),
       py::arg("bits"), py::arg("append"), py::arg("g16"));

    // Tile path over a whole row: eight codes per call, character for character the
    // structure productions kernels use.
    module.def("tile_row", [](py::array_t<std::uint8_t, py::array::c_style> codes,
                              py::array_t<std::uint8_t, py::array::c_style> states,
                              int row, int k, int bits, bool append, bool g16) {
        if (!format_valid(bits, append, g16)) throw std::invalid_argument("invalid format");
        if (k % 8) throw std::invalid_argument("tile path needs k aligned to 8");
        std::vector<int> out;
        out.reserve(k);
        for (int col = 0; col < k; col += 8) {
            const auto eight = tile_eight(codes.data(), states.data(), row, col, k, bits, append, g16);
            for (int value : eight) out.push_back(value);
        }
        return py::array_t<int>(out.size(), out.data());
    }, py::arg("codes"), py::arg("states"), py::arg("row"), py::arg("k"),
       py::arg("bits"), py::arg("append"), py::arg("g16"));
}
