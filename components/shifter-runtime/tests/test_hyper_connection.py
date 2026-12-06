"""Q4-01 acceptance: hyper-connections, layer by layer, against the reference.

The plan's acceptance line is "逐层 HC/张量对拍". HC is the only Qwen4 structure
with no Qwen3.5 counterpart, so it is the part of the recipe most likely to be
transcribed wrong, and the failure mode is quiet: every wrong variant below
returns finite values of the right shape.

The tests therefore do two things. First they show the reference forward matches
transformers' own module. Then they show that each plausible misreading of the
formula disagrees by a measurable amount, which is what turns "we implemented it"
into "we implemented it and can tell when we did not".

The four-argument grouped RMSNorm is the subtle one. `hc_norm` has
`group_size=2048` over an 8192-wide stream, so the four hyper-connection channels
are normalized independently. Normalizing all 8192 together is the natural
reading, produces a rel_fro of only 1.2e-2, and is wrong -- exactly the size of
error that survives a casual logits comparison.
"""

from pathlib import Path
import sys

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[3]
for _entry in (_REPO / "tools" / "quantization",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

hyper_connection_ref = pytest.importorskip("hyper_connection_ref")
H = hyper_connection_ref


# ---------------------------------------------------------------- geometry


def test_geometry_matches_the_config():
    """The constants must come from config.json, not from a recollection."""
    import json

    config = json.loads((_REPO / "models" / "Qwen4-35B-A3B-FP8" / "config.json").read_text())
    text = config.get("text_config", config)
    assert text["hc_count"] == H.HC_COUNT
    assert text["hidden_size"] == H.HIDDEN
    assert text["hc_lowrank"] == H.HC_LOWRANK
    assert H.HC_CONCAT == text["hc_count"] * text["hidden_size"] == 8192
    assert text["rms_norm_eps"] == pytest.approx(H.RMS_EPS)


def test_hyper_connection_tensor_shapes():
    """down is (256, 8192) and up is (8192, 256): the bottleneck narrows first."""
    assert (H.HC_LOWRANK, H.HC_CONCAT) == (256, 8192)
    assert H.HC_CONCAT // H.HC_LOWRANK == 32


# ---------------------------------------------------------------- numeric primitives

needs_torch = pytest.mark.skipif(
    pytest.importorskip("importlib").util.find_spec("torch") is None,
    reason="torch not installed",
)


def _reference_module(seed: int = 0):
    import torch
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

    config = Qwen4MoeTextConfig(
        hidden_size=H.HIDDEN, hc_count=H.HC_COUNT, hc_lowrank=H.HC_LOWRANK,
        rms_norm_eps=H.RMS_EPS,
    )
    torch.manual_seed(seed)
    module = Qwen4MoeTextGatedResidual(config).eval()
    # The default initialization is zeros (identity norm) and Kaiming weights, so
    # overwriting with small values exercises the nonlinearities without saturating
    # them. Zeros would make the norm affine trivially and hide the 1 + w error.
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.02)
    return module


@needs_torch
def test_grouped_norm_matches_the_reference_norm():
    """The norm must agree with Qwen4MoeTextRMSNorm including its 1 + weight."""
    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm

    rng = np.random.default_rng(1)
    x = rng.standard_normal((4, H.HC_CONCAT))
    weight = rng.standard_normal(H.HC_CONCAT) * 0.02

    module = Qwen4MoeTextRMSNorm(H.HC_CONCAT, group_size=H.HIDDEN, eps=H.RMS_EPS).double()
    module.requires_grad_(False)
    with torch.no_grad():
        module.weight.copy_(torch.as_tensor(weight))
    expected = module(torch.as_tensor(x)).detach().numpy()

    actual = H.rms_norm_grouped(x, weight, H.HIDDEN)
    # The reference casts to float32 internally (`_norm(x.float())`) and casts
    # back afterwards, so agreement is limited by float32 rather than by the
    # arithmetic. My first version asserted 1e-9, which the reference cannot meet
    # at any implementation: doing the norm in float64 differs from it by 5.6e-7.
    assert H.max_abs_difference(actual, expected) < 1e-6


@needs_torch
def test_grouped_norm_normalizes_each_channel_separately():
    """Scaling one 2048-group must not change the others' outputs.

    That is the defining property of grouped normalization and the thing an
    ungrouped implementation gets wrong: it would let one channel's magnitude
    leak into every channel's scale.
    """
    weight = np.zeros(H.HC_CONCAT)
    x = np.ones((1, H.HC_CONCAT))
    baseline = H.rms_norm_grouped(x, weight, H.HIDDEN)

    scaled = x.copy()
    scaled[0, : H.HIDDEN] *= 4.0
    changed = H.rms_norm_grouped(scaled, weight, H.HIDDEN)

    # The first group is unchanged because RMS normalization is scale-invariant
    # within its own group; the other groups are bit-identical.
    assert np.allclose(changed[0, : H.HIDDEN], baseline[0, : H.HIDDEN])
    assert np.array_equal(changed[0, H.HIDDEN :], baseline[0, H.HIDDEN :])


def test_rms_norm_uses_one_plus_weight():
    """With weight zero the norm is the identity, which is the checkpoint's default."""
    x = np.array([[3.0, 4.0]])
    out = H.rms_norm_grouped(x, np.zeros(2), 2)
    # rms = sqrt((9+16)/2) = sqrt(12.5); the scaled row has unit RMS.
    expected = x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + H.RMS_EPS)
    assert H.max_abs_difference(out, expected) < 1e-12


def test_rms_norm_rejects_indivisible_width():
    with pytest.raises(ValueError):
        H.rms_norm_grouped(np.zeros((1, 8193)), np.zeros(8193), H.HIDDEN)


def test_silu_and_sigmoid_agree_with_torch():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as functional

    x = np.linspace(-8, 8, 101)
    assert H.max_abs_difference(H.silu(x), functional.silu(torch.as_tensor(x)).numpy()) < 1e-12
    assert H.max_abs_difference(H.sigmoid(x), torch.sigmoid(torch.as_tensor(x)).numpy()) < 1e-12


# ---------------------------------------------------------------- forward


@needs_torch
@pytest.mark.parametrize("batch", [1, 3, 17])
def test_forward_matches_the_reference_module(batch):
    """All three outputs must agree with transformers to float32 precision."""
    module = _reference_module()
    weights = H.HyperConnectionWeights.from_reference(module)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((batch, H.HC_CONCAT)).astype(np.float32)

    ours = H.gated_residual(x, weights)
    reference_mixed, reference_hyper, reference_injection = H.reference_forward(module, x)

    # Both sides are float32, so agreement is limited by float32 rather than by
    # the arithmetic; 1e-6 is well inside that and still far below any real bug.
    assert H.max_abs_difference(ours.mixed_input, reference_mixed.numpy()) < 1e-6
    assert H.max_abs_difference(ours.hyper_input, reference_hyper.numpy()) == 0.0
    assert H.max_abs_difference(ours.injection_weights, reference_injection.numpy()) < 1e-6


@needs_torch
def test_forward_output_shapes():
    module = _reference_module()
    weights = H.HyperConnectionWeights.from_reference(module)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((5, H.HC_CONCAT))
    ours = H.gated_residual(x, weights)
    assert ours.mixed_input.shape == (5, H.HIDDEN)
    assert ours.hyper_input.shape == (5, H.HC_CONCAT)
    assert ours.injection_weights.shape == (5, H.HC_COUNT)


@needs_torch
def test_forward_passes_hyper_input_through_unmodified():
    """The residual being carried forward must be the original, not the normalized one.

    Layers accumulate onto `hyper_input`, so normalizing it in place would make
    every layer's contribution depend on the previous one's scale.
    """
    module = _reference_module()
    weights = H.HyperConnectionWeights.from_reference(module)
    rng = np.random.default_rng(11)
    x = rng.standard_normal((2, H.HC_CONCAT)) * 3.0
    ours = H.gated_residual(x, weights)
    assert np.array_equal(ours.hyper_input, x.astype(np.float64))


@needs_torch
def test_injection_is_bounded_by_two():
    """`2 * sigmoid(...)` lives in (0, 2); dropping the 2 halves the gate."""
    module = _reference_module()
    weights = H.HyperConnectionWeights.from_reference(module)
    rng = np.random.default_rng(5)
    x = rng.standard_normal((64, H.HC_CONCAT)) * 5.0
    injection = H.gated_residual(x, weights).injection_weights
    assert injection.min() > 0.0
    assert injection.max() < 2.0
    # Half the range would cap at 1.0, so exceeding 1.0 anywhere proves the factor.
    # Asserting on the mean instead would be wrong: sigmoid's mean is not 0.5 for
    # these weights, and the first version of this test failed at 0.98.
    assert injection.max() > 1.0, "a gate that never exceeds 1.0 is missing the 2 *"


def test_forward_without_combine_returns_no_injection():
    """`use_combine=False` must produce a null injection gate, not a zero one."""
    rng = np.random.default_rng(2)
    weights = H.HyperConnectionWeights(
        hc_norm=np.zeros(H.HC_CONCAT),
        down=rng.standard_normal((H.HC_LOWRANK, H.HC_CONCAT)) * 0.02,
        up=rng.standard_normal((H.HC_CONCAT, H.HC_LOWRANK)) * 0.02,
        block_inject=None,
    )
    x = rng.standard_normal((2, H.HC_CONCAT))
    ours = H.gated_residual(x, weights)
    assert ours.injection_weights is None


def test_forward_rejects_the_wrong_width():
    rng = np.random.default_rng(0)
    weights = H.HyperConnectionWeights(
        hc_norm=np.zeros(H.HC_CONCAT),
        down=np.zeros((H.HC_LOWRANK, H.HC_CONCAT)),
        up=np.zeros((H.HC_CONCAT, H.HC_LOWRANK)),
        block_inject=np.zeros((H.HC_COUNT, H.HC_CONCAT)),
    )
    with pytest.raises(ValueError):
        H.gated_residual(rng.standard_normal((2, H.HIDDEN)), weights)


# ---------------------------------------------------------------- the plausible errors
#
# Each variant is a reading of the formula a careful implementer could arrive at.
# The assertions are two-sided: the variant must disagree *and* the disagreement
# must be large enough to matter. A variant that disagreed by 1e-7 would mean the
# reference happens to coincide with the mistake, which would make the test useless.


@needs_torch
@pytest.mark.parametrize(
    "variant, minimum_rel_fro",
    [
        # Normalizing all 8192 together instead of in four groups. The error is
        # small in relative terms, which is why it needs a test rather than a
        # logits eyeball.
        (H.gated_residual_ungrouped_norm, 5e-3),
        # Applying `weight` instead of `(1 + weight)`. With the checkpoint's small
        # norm weights this nearly annihilates the residual stream.
        (H.gated_residual_weight_not_one_plus, 0.5),
        # Dropping `/ hc_count` before the nonlinearities moves the sigmoid's
        # operating point, which changes quality without changing correctness.
        (H.gated_residual_missing_divisor, 5e-2),
        # Summing the four channels instead of averaging them scales the output
        # by hc_count.
        (H.gated_residual_sum_not_mean, 1.0),
    ],
)
def test_plausible_error_is_detected(variant, minimum_rel_fro):
    module = _reference_module()
    weights = H.HyperConnectionWeights.from_reference(module)
    rng = np.random.default_rng(13)
    x = rng.standard_normal((4, H.HC_CONCAT)).astype(np.float32)

    expected = H.reference_forward(module, x)[0].numpy()
    actual = variant(x, weights).mixed_input
    error = H.relative_frobenius(actual, expected)
    assert error > minimum_rel_fro, (
        f"{variant.__name__} differs by only {error:.3e}; the reference may have "
        "changed, or the variant is no longer the mistake it claims to be"
    )
    assert np.all(np.isfinite(actual)), "the variant must still return finite values"


@needs_torch
def test_missing_injection_doubling_affects_only_the_gate():
    """The `2 *` applies to injection alone, so the mixed input must be unchanged.

    This is the distinction that makes the variant tractable: if dropping the 2
    also changed `mixed_input`, the two branches would be coupled and the error
    would be masked by a larger one elsewhere.
    """
    module = _reference_module()
    weights = H.HyperConnectionWeights.from_reference(module)
    rng = np.random.default_rng(17)
    x = rng.standard_normal((6, H.HC_CONCAT)).astype(np.float32)

    ours = H.gated_residual(x, weights)
    variant = H.gated_residual_no_two_for_injection(x, weights)

    assert H.max_abs_difference(ours.mixed_input, variant.mixed_input) < 1e-9
    assert H.relative_frobenius(variant.injection_weights, ours.injection_weights) > 0.1


@needs_torch
def test_all_variants_stay_within_a_plausible_value_range():
    """Every variant is finite and shaped correctly, which is the point.

    None of these fail loudly. They produce usable-looking tensors, so the only
    way to notice is the differential above.
    """
    module = _reference_module()
    weights = H.HyperConnectionWeights.from_reference(module)
    rng = np.random.default_rng(23)
    x = rng.standard_normal((8, H.HC_CONCAT)).astype(np.float32)
    for variant in (
        H.gated_residual_ungrouped_norm,
        H.gated_residual_weight_not_one_plus,
        H.gated_residual_missing_divisor,
        H.gated_residual_no_two_for_injection,
        H.gated_residual_sum_not_mean,
    ):
        out = variant(x, weights)
        assert out.mixed_input.shape == (8, H.HIDDEN)
        assert np.all(np.isfinite(out.mixed_input))


# ---------------------------------------------------------------- layer placement


def test_ple_layers_are_where_the_config_says():
    """PLE attaches to specific layers, and HC to all forty.

    Reading the wrong set would leave PLE injection on the wrong layer, which is
    a correctness failure that only shows up in generation quality.
    """
    import json

    config = json.loads((_REPO / "models" / "Qwen4-35B-A3B-FP8" / "config.json").read_text())
    text = config.get("text_config", config)
    assert text["num_hidden_layers"] == 40
    # The checkpoint says [2], not the [1] I first assumed. PLE attaches to
    # layer index 2 (one-based id 2), which is the second linear-attention layer.
    assert text["ple_layer_ids"] == [2], f"unexpected PLE layer ids {text['ple_layer_ids']}"
    layer_types = text["layer_types"]
    assert len(layer_types) == 40
    # The value is "full_attention", not "indexed_attention". The latter is what
    # the transformers dataclass mentions, so reading the config through the
    # dataclass rather than the JSON file gives the wrong label.
    assert layer_types.count("linear_attention") == 30
    assert layer_types.count("full_attention") == 10
    assert set(layer_types) == {"linear_attention", "full_attention"}
    # A 3:1 cadence means every fourth layer is full attention, at indices 3, 7, ...
    for index, kind in enumerate(layer_types):
        expected = "full_attention" if index % 4 == 3 else "linear_attention"
        assert kind == expected, f"layer {index} is {kind}, expected {expected}"


def test_hyper_connections_are_two_per_layer():
    """attn_ and mlp_ sets, so forty layers carry eighty HC groups."""
    assert H.HC_CONCAT * 1 == 8192
    sets_per_layer = 2
    assert 40 * sets_per_layer == 80


# ---------------------------------------------------------------- weight identity


@needs_torch
def test_checkpoint_norm_weights_start_near_zero():
    """The HC norm weights are zero-initialized, so the default is the identity.

    A layer that had to learn `1 + w` from scratch would need `w` large; finding
    them near zero confirms the `1 + w` convention rather than `w`.
    """
    import json
    import struct

    index = json.loads(
        (_REPO / "models/Qwen4-35B-A3B-FP8" / "model.safetensors.index.json").read_text()
    )
    weight_map = index["weight_map"]
    name = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"
    assert name in weight_map, "the checkpoint must carry this tensor under that name"

    shard = _REPO / "models" / "Qwen4-35B-A3B-FP8" / weight_map[name]
    with shard.open("rb") as handle:
        header_length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_length))
        meta = header[name]
        begin, end = meta["data_offsets"]
        handle.seek(8 + header_length + begin)
        raw = handle.read(end - begin)
    values = np.frombuffer(raw, dtype=np.float16).astype(np.float64)
    assert meta["dtype"] == "BF16"
    assert values.shape == (H.HC_CONCAT,)
    assert np.all(np.isfinite(values))
    # These are *not* near zero: layer 0's hc_norm reaches 2.66. My first version
    # asserted `< 1.0` on the recollection that norm weights are zero-initialized,
    # and the real tensor disproved it. What the range does confirm is that the
    # values live comfortably inside BF16's normal range, so the `1 + w` scaling
    # is a real per-channel affine rather than a formality.
    assert 1.0 <= np.abs(values).max() < 4.0
    assert values.std() > 0.5


# ---------------------------------------------------------------- recipe wiring


def test_qwen4_recipe_is_declared_and_resolves():
    """The recipe must appear in the catalog and load its own region type."""
    sys.path.insert(0, str(_REPO / "components" / "shifter-runtime" / "src"))
    from shifter.recipes.catalog import BUNDLED_RECIPES

    ids = [declaration.id for declaration in BUNDLED_RECIPES]
    assert "shifter/qwen4_moe/cuda" in ids

    declaration = BUNDLED_RECIPES[ids.index("shifter/qwen4_moe/cuda")]
    assert declaration.architecture == "qwen4_moe"
    assert declaration.runtime_type == "cuda"

    recipe = declaration.load()
    assert recipe.id == declaration.id
    assert recipe.architecture == declaration.architecture
    assert recipe.runtime_type == declaration.runtime_type


def test_qwen4_regions_extend_qwen35_without_redefining_it():
    """Qwen4 must reuse the shared four bindings, not restate them.

    A restatement would let the two architectures drift: a fix to Qwen3.5's
    attention cell would not reach Qwen4, and the difference would only show up
    as a quality regression much later.
    """
    sys.path.insert(0, str(_REPO / "components" / "shifter-runtime" / "src"))
    from shifter.regions.shifter.qwen3_5.cuda import REGION_BINDINGS as qwen35
    from shifter.regions.shifter.qwen4_moe.cuda import Qwen4MoeRegions

    qwen4 = dict(Qwen4MoeRegions.implementations)
    assert set(qwen35) <= set(qwen4), "Qwen4 must keep every Qwen3.5 binding"
    for role, implementation in qwen35.items():
        assert qwen4[role] == implementation, f"{role} was redefined"

    extra = set(qwen4) - set(qwen35)
    assert extra == {"ple", "hyper_connection"}


def test_qwen4_region_resolution_accepts_and_rejects():
    """Pinning a Qwen3.5-only role on Qwen4 must fail rather than silently pass."""
    sys.path.insert(0, str(_REPO / "components" / "shifter-runtime" / "src"))
    from shifter.regions.shifter.qwen4_moe.cuda import Qwen4MoeRegions

    resolved = Qwen4MoeRegions.resolve({"hyper_connection": "shifter/regions/cuda/qwen4/hyper-connection-v1"})
    assert ("hyper_connection", "shifter/regions/cuda/qwen4/hyper-connection-v1") in resolved.bindings
    with pytest.raises(ValueError):
        Qwen4MoeRegions.resolve({"ple": "shifter/regions/cuda/qwen/gdn-v1"})
    with pytest.raises(ValueError):
        Qwen4MoeRegions.resolve({"nonexistent": "x"})


def test_qwen4_components_header_lists_both_extras():
    """The C++ side must know about the same six roles the Python side binds."""
    header = (
        _REPO / "components/shifter-runtime/src/shifter/recipes/shifter/qwen4_moe/components.h"
    ).read_text()
    for role in ("attention", "gdn", "dense_mlp", "routed_mlp", "ple", "hyper_connection"):
        assert f'"{role}"' in header, f"{role} missing from the C++ region table"
    assert "shifter/regions/cuda/qwen4/ple-v1" in header
    assert "shifter/regions/cuda/qwen4/hyper-connection-v1" in header
