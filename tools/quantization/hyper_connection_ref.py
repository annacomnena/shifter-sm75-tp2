"""Q4-01: Qwen4 hyper-connections, differential against the reference module.

HC is the piece of Qwen4 that has no counterpart in Qwen3.5, so it is the piece
most likely to be transcribed wrong. Three details are non-obvious enough that a
careful reading of the formulas still produces different numbers:

  * The RMSNorm is *grouped*: `group_size=2048` reshapes the 8192-wide stream into
    four groups and normalizes each independently. Normalizing all 8192 together
    is the natural reading and is wrong.

  * The norm weight is applied as `(1 + weight)`, not `weight`, and the weight is
    initialized to zeros so the default is the identity. Using `weight` alone
    would scale every activation by zero.

  * Both the low-rank branch and the injection branch divide by `hc_count` before
    the nonlinearity, so `silu(down(x) / 4)` rather than `silu(down(x))`. Missing
    the divisor changes the operating point of the sigmoid, which is a silent
    quality regression rather than a crash.

The forward is validated against transformers' own `Qwen4MoeTextGatedResidual`
rather than against a hand-written expectation, which is the same discipline
PLE-01 and QT-01 followed after their invented formats were caught.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GIB = 1024 ** 3

# Qwen4's hyper-connection geometry, from config.json.
HC_COUNT = 4
HIDDEN = 2048
HC_LOWRANK = 256
HC_CONCAT = HC_COUNT * HIDDEN      # 8192
RMS_EPS = 1e-6


def rms_norm_grouped(x: np.ndarray, weight: np.ndarray, group_size: int,
                     eps: float = RMS_EPS) -> np.ndarray:
    """Grouped RMSNorm with the `1 + weight` scaling.

    Matches `Qwen4MoeTextRMSNorm._norm` plus its `(1.0 + weight)` multiply. The
    grouping is what makes it different from an ordinary RMSNorm: the 8192-wide
    stream is normalized in four 2048-wide slices, so each hyper-connection
    channel gets its own scale factor.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] != weight.shape[0]:
        raise ValueError(f"width {x.shape[-1]} does not match weight {weight.shape[0]}")
    if weight.shape[0] % group_size != 0:
        raise ValueError(
            f"width {weight.shape[0]} is not divisible by group_size {group_size}"
        )
    original = x.shape
    grouped = x.reshape(*original[:-1], -1, group_size)
    scaled = grouped * (1.0 / np.sqrt(np.mean(grouped ** 2, axis=-1, keepdims=True) + eps))
    flat = scaled.reshape(original)
    return flat * (1.0 + np.asarray(weight, dtype=np.float64))


def silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x * (1.0 / (1.0 + np.exp(-x)))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


@dataclass
class HyperConnectionWeights:
    """One layer's HC tensors, in the order the checkpoint stores them."""

    hc_norm: np.ndarray          # [8192]
    down: np.ndarray             # [256, 8192]
    up: np.ndarray               # [8192, 256]
    block_inject: np.ndarray | None  # [4, 8192]

    @classmethod
    def from_reference(cls, module) -> "HyperConnectionWeights":
        """Pull the tensors out of a transformers module, as float64."""
        def detach(parameter):
            return parameter.detach().to("cpu", dtype=None).double().numpy()

        return cls(
            hc_norm=detach(module.hc_norm.weight),
            down=detach(module.input_mix_weight_down.weight),
            up=detach(module.input_mix_weight_up.weight),
            block_inject=(
                detach(module.block_inject_weight.weight)
                if module.block_inject_weight is not None
                else None
            ),
        )


@dataclass
class HyperConnectionOutput:
    mixed_input: np.ndarray
    hyper_input: np.ndarray
    injection_weights: np.ndarray | None


def gated_residual(hyper_input: np.ndarray, weights: HyperConnectionWeights) -> HyperConnectionOutput:
    """The reference forward, step by step.

    Written as the reference module's own sequence rather than reorganized, so a
    reviewer can diff the two line by line. Each step is named after the
    corresponding line in `Qwen4MoeTextGatedResidual.forward`.
    """
    hyper_input = np.asarray(hyper_input, dtype=np.float64)
    if hyper_input.shape[-1] != HC_CONCAT:
        raise ValueError(
            f"expected {HC_CONCAT} hyper-connection features, got {hyper_input.shape[-1]}"
        )

    # hyper_input_normed = self.hc_norm(hyper_input)
    normed = rms_norm_grouped(hyper_input, weights.hc_norm, HIDDEN)

    # input_mix_weight = F.silu(self.input_mix_weight_down(normed) / self.hc_count)
    lowrank = normed @ weights.down.T / HC_COUNT
    # input_mix_weight = torch.sigmoid(self.input_mix_weight_up(input_mix_weight))
    mix = sigmoid(silu(lowrank) @ weights.up.T)
    # ... .unflatten(-1, (hc_count, hidden_size))
    mix = mix.reshape(*mix.shape[:-1], HC_COUNT, HIDDEN)

    # mixed_input = (mix * normed.unflatten(...)).mean(dim=-2)
    mixed = (mix * normed.reshape(*normed.shape[:-1], HC_COUNT, HIDDEN)).mean(axis=-2)

    if weights.block_inject is None:
        return HyperConnectionOutput(mixed, hyper_input, None)

    # injection_weights = 2 * torch.sigmoid(self.block_inject(normed) / self.hc_count)
    injection = 2.0 * sigmoid(normed @ weights.block_inject.T / HC_COUNT)
    return HyperConnectionOutput(mixed, hyper_input, injection)


def reference_forward(module, hyper_input):
    """Call transformers' own module, for comparison."""
    import torch

    with torch.no_grad():
        return module(torch.as_tensor(hyper_input, dtype=torch.float32))


# ---------------------------------------------------------------- error measures


def max_abs_difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


def relative_frobenius(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    denominator = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / denominator) if denominator else float(np.linalg.norm(a - b))


# ---------------------------------------------------------------- ablated variants
#
# Each of these is the *plausible* reading of the formula, kept as a function so a
# test can show it disagrees with the reference. An error that produces finite,
# correctly-shaped output needs a counterexample to be visible at all.


def gated_residual_ungrouped_norm(hyper_input: np.ndarray, weights: HyperConnectionWeights):
    """Normalize all 8192 values together, ignoring group_size."""
    hyper_input = np.asarray(hyper_input, np.float64)
    normed = hyper_input * (1.0 / np.sqrt(np.mean(hyper_input ** 2, axis=-1, keepdims=True) + RMS_EPS))
    normed = normed * (1.0 + weights.hc_norm)
    lowrank = normed @ weights.down.T / HC_COUNT
    mix = sigmoid(silu(lowrank) @ weights.up.T).reshape(*normed.shape[:-1], HC_COUNT, HIDDEN)
    mixed = (mix * normed.reshape(*normed.shape[:-1], HC_COUNT, HIDDEN)).mean(axis=-2)
    injection = None
    if weights.block_inject is not None:
        injection = 2.0 * sigmoid(normed @ weights.block_inject.T / HC_COUNT)
    return HyperConnectionOutput(mixed, hyper_input, injection)


def gated_residual_weight_not_one_plus(hyper_input: np.ndarray, weights: HyperConnectionWeights):
    """Apply `weight` instead of `(1 + weight)`."""
    hyper_input = np.asarray(hyper_input, np.float64)
    normed = rms_norm_grouped(hyper_input, np.zeros_like(weights.hc_norm), HIDDEN)
    normed = normed * weights.hc_norm
    lowrank = normed @ weights.down.T / HC_COUNT
    mix = sigmoid(silu(lowrank) @ weights.up.T).reshape(*normed.shape[:-1], HC_COUNT, HIDDEN)
    mixed = (mix * normed.reshape(*normed.shape[:-1], HC_COUNT, HIDDEN)).mean(axis=-2)
    injection = None
    if weights.block_inject is not None:
        injection = 2.0 * sigmoid(normed @ weights.block_inject.T / HC_COUNT)
    return HyperConnectionOutput(mixed, hyper_input, injection)


def gated_residual_missing_divisor(hyper_input: np.ndarray, weights: HyperConnectionWeights):
    """Drop the `/ hc_count` before both nonlinearities."""
    hyper_input = np.asarray(hyper_input, np.float64)
    normed = rms_norm_grouped(hyper_input, weights.hc_norm, HIDDEN)
    lowrank = normed @ weights.down.T
    mix = sigmoid(silu(lowrank) @ weights.up.T).reshape(*normed.shape[:-1], HC_COUNT, HIDDEN)
    mixed = (mix * normed.reshape(*normed.shape[:-1], HC_COUNT, HIDDEN)).mean(axis=-2)
    injection = None
    if weights.block_inject is not None:
        injection = 2.0 * sigmoid(normed @ weights.block_inject.T)
    return HyperConnectionOutput(mixed, hyper_input, injection)


def gated_residual_no_two_for_injection(hyper_input: np.ndarray, weights: HyperConnectionWeights):
    """Drop the leading 2 on the injection gate."""
    hyper_input = np.asarray(hyper_input, np.float64)
    normed = rms_norm_grouped(hyper_input, weights.hc_norm, HIDDEN)
    lowrank = normed @ weights.down.T / HC_COUNT
    mix = sigmoid(silu(lowrank) @ weights.up.T).reshape(*normed.shape[:-1], HC_COUNT, HIDDEN)
    mixed = (mix * normed.reshape(*normed.shape[:-1], HC_COUNT, HIDDEN)).mean(axis=-2)
    injection = None
    if weights.block_inject is not None:
        injection = sigmoid(normed @ weights.block_inject.T / HC_COUNT)
    return HyperConnectionOutput(mixed, hyper_input, injection)


def gated_residual_sum_not_mean(hyper_input: np.ndarray, weights: HyperConnectionWeights):
    """Sum over the four channels instead of averaging."""
    hyper_input = np.asarray(hyper_input, np.float64)
    normed = rms_norm_grouped(hyper_input, weights.hc_norm, HIDDEN)
    lowrank = normed @ weights.down.T / HC_COUNT
    mix = sigmoid(silu(lowrank) @ weights.up.T).reshape(*normed.shape[:-1], HC_COUNT, HIDDEN)
    mixed = (mix * normed.reshape(*normed.shape[:-1], HC_COUNT, HIDDEN)).sum(axis=-2)
    injection = None
    if weights.block_inject is not None:
        injection = 2.0 * sigmoid(normed @ weights.block_inject.T / HC_COUNT)
    return HyperConnectionOutput(mixed, hyper_input, injection)
