"""WP-01: weight placement manifest and peak budget planning.

The plan asks for four numbers per rank -- GPU bytes, host RSS, pinned bytes,
transient peak -- and a refusal when the budget is exceeded. The refusal is the
part that did not exist: `plan_materialization` computes device and host capacity
but never compares them to a budget, so an over-budget configuration is currently
discovered during allocation, where the failure mode is an Xid or an OOM rather
than a planning error.

Two things this file pins down that a simple `<=` comparison would miss:

  * The reserve. A TP1 plan computes to 20.36 GiB against 22.00 GiB cards and
    technically fits with 1.64 GiB spare. That is not safe, because activation
    buffers, allocator fragmentation and A8 outlier planes all vary by shape and
    are not modelled here. The refusal therefore tests against device minus an
    explicit reserve, so "squeaks under the total" is still a rejection.

  * PLE's row layout. The table's row count already covers all sixteen n-gram
    heads, since their id ranges are disjoint (PLE-01's offsets). Multiplying the
    rows by sixteen again double-counts and reports 38.15 GiB where the measurement
    is 19.11 GiB. A self-consistency check against the measured figure caught that
    before it could become a budget that silently allows 2x the memory.
"""

from pathlib import Path
import sys

import pytest

_REPO = Path(__file__).resolve().parents[3]
for _entry in (_REPO / "tools" / "quantization",):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

placement_budget = pytest.importorskip("placement_budget")
P = placement_budget

GIB = P.GIB
DEVICE = 22 * GIB
HOST = 100 * GIB
PINNED = 8 * GIB


def budget_for(ep, rank, *, chunk=2048, kv_tokens=32768, kv_slots=2, int8_kv=True):
    return P.plan_rank(P.build_tensor_plan(ep=ep), rank,
                       chunk=chunk, kv_tokens=kv_tokens, kv_slots=kv_slots, int8_kv=int8_kv)


# ---------------------------------------------------------------- geometry


def test_ple_row_layout_matches_the_measured_capacity():
    """The PLE table must compute to about 19.11 GiB, the measured figure.

    The row count already spans all sixteen n-gram heads because their id ranges
    are disjoint, so each row is one head_dim = 128 vector of E4M3. Treating the
    table as rows x 16 heads x 128 doubles the estimate to 38.15 GiB -- which is
    what the first version of this module did.
    """
    plan = {t.name: t for t in P.build_tensor_plan(ep=2)}
    ple = plan["ple_table"]
    assert ple.bytes() / GIB == pytest.approx(19.11, abs=0.1)
    assert ple.params == P.PLE_PADDED_ROWS * P.HEAD_DIM_BYTES


def test_routed_expert_uses_the_merged_gate_up_geometry():
    """One expert is 1024x2048 + 2048x512, not 512x2048 + 2048x512.

    QT-02 recorded this correction: the merged `gate_up_proj (256,1024,2048)`
    expands to 1024 rows per expert. Using 512 understates routed capacity by
    1.33x, and a budget built on that number would admit plans that cannot load.
    """
    assert P.routed_expert_params() == 1024 * P.HIDDEN + P.HIDDEN * P.INTERMEDIATE
    plan = {t.name: t for t in P.build_tensor_plan(ep=2)}
    expected_full = P.LAYERS * P.EXPERTS * P.routed_expert_params()
    # EP2 splits 256 experts into two ranks of 128.
    assert plan["routed_experts"].params == expected_full // 2


def test_ep2_halves_routed_experts_only():
    """EP2 must halve routed experts and never the replicated control weights.

    Router and hyper-connections are logical replicas: if EP2 halved them the two
    ranks would disagree on routing, which is a correctness failure rather than a
    capacity one.
    """
    ep2 = {t.name: t for t in P.build_tensor_plan(ep=2)}
    ep1 = {t.name: t for t in P.build_tensor_plan(ep=1)}
    assert ep2["routed_experts"].params * 2 == ep1["routed_experts"].params
    assert ep2["router"].params == ep1["router"].params
    assert ep2["hyper_connection"].params == ep1["hyper_connection"].params
    assert ep2["hyper_connection"].replicated


def test_model_reproduces_the_measured_inventory():
    """Every line must land within 5% of Q4-00's measured byte counts.

    This is the check that caught three separate errors, none of which a
    self-consistent formula would have revealed:

      * GDN has five projections, not three (in_proj_qkv, _z, _b, _a, out_proj);
      * hyper-connections operate on the 8192-wide concatenation, not 2048;
      * every non-routed tensor is BF16 in the FP8 checkpoint, because Q4-00's
        C-04 established that FP8 covers only the routed experts. Assuming 8 bpw
        halved GDN, QSA, the shared expert and the LM head.

    The measured figures are the FP8 checkpoint's own bytes, so this is a
    comparison against reality rather than against another model.
    """
    measured = {
        "routed_experts": 30.01, "ple_table": 19.11, "gdn": 1.88, "lm_head": 0.95,
        "embed_tokens": 0.95, "hyper_connection": 0.64, "qsa": 0.53,
        "shared_expert": 0.23,
    }
    plan = {t.name: t for t in P.build_tensor_plan(ep=1, routed_bpw=8.05)}
    for name, expected in measured.items():
        actual = plan[name].bytes() / GIB
        ratio = actual / expected
        assert 0.95 <= ratio <= 1.05, (
            f"{name}: model {actual:.2f} GiB vs measured {expected:.2f} GiB "
            f"(ratio {ratio:.3f})"
        )


def test_gdn_has_five_projections():
    """GDN must count in_proj_qkv, _z, _b, _a and out_proj.

    Read from the reference implementation: key_dim is 16x128 and value_dim is
    32x128, and the checkpoint's layer-0 tensors confirm the five names.
    """
    plan = P.build_tensor_plan(ep=1)
    gdn = [t for t in plan if t.name == "gdn"][0]
    key_dim = P.GDN_KEY_HEADS * P.HEAD_DIM
    value_dim = P.GDN_HEADS * P.HEAD_DIM
    per_layer = (
        P.HIDDEN * (key_dim * 2 + value_dim)
        + P.HIDDEN * value_dim
        + P.HIDDEN * P.GDN_HEADS * 2
        + value_dim * P.HIDDEN
    )
    assert gdn.params == 30 * per_layer


def test_hyper_connections_use_the_concatenated_width():
    """HC tensors are 8192-wide, not hidden=2048.

    Q4-00's C-02 established this: hc_count 4 concatenated with hidden 2048
    gives an 8192 residual stream, with a rank-256 bottleneck.
    """
    plan = {t.name: t for t in P.build_tensor_plan(ep=1)}
    concat = P.HC_COUNT * P.HIDDEN
    per_set = concat + P.HC_LOWRANK * concat + concat * P.HC_LOWRANK + P.HC_COUNT * concat
    assert plan["hyper_connection"].params == P.LAYERS * 2 * per_set
    assert concat == 8192


def test_non_routed_tensors_are_bf16():
    """Only routed experts are FP8 in the checkpoint, so the rest must use 16 bpw."""
    plan = P.build_tensor_plan(ep=1, routed_bpw=8.05)
    for tensor in plan:
        if tensor.name == "ple_table":
            continue
        if tensor.name.startswith("routed_experts"):
            assert tensor.bits_per_weight == pytest.approx(8.05)
        else:
            assert tensor.bits_per_weight == 16.0, f"{tensor.name} should be BF16"


def test_tp_sharded_attention_halves_with_ep2():
    for name in ("gdn", "qsa", "embed_tokens", "lm_head"):
        ep1 = {t.name: t for t in P.build_tensor_plan(ep=1)}[name]
        ep2 = {t.name: t for t in P.build_tensor_plan(ep=2)}[name]
        assert ep2.params * 2 == ep1.params, f"{name} did not shard"


# ---------------------------------------------------------------- accounting


def test_rank_accounting_matches_the_manifest():
    plan = P.build_tensor_plan(ep=2)
    budgets = {r: budget_for(2, r) for r in (0, 1)}
    manifest = P.manifest(plan, budgets)
    for rank, summary in manifest["ranks"].items():
        total = sum(summary["gpu"].values())
        assert summary["gpu_total_bytes"] == total
        assert summary["peak_gpu_bytes"] == total + summary["transient_bytes"] + summary["ambient_bytes"]


def test_host_table_is_charged_to_one_rank_only():
    """The PLE table is one shared host copy, not one per rank.

    Two copies would double host RSS to about 38 GiB for no benefit, and the
    design says both ranks read the same table.
    """
    plan = P.build_tensor_plan(ep=2)
    rank0 = budget_for(2, 0)
    rank1 = budget_for(2, 1)
    assert rank0.host_rss > 0
    assert rank1.host_rss == 0
    assert rank0.host_rss / GIB == pytest.approx(19.11, abs=0.1)


def test_rank1_is_lighter_than_rank0():
    """The shared expert lives on rank 0, so the two ranks are not symmetric.

    This matters for admission: sizing both ranks by rank 0 would waste memory,
    and sizing by rank 1 would admit a plan that OOMs rank 0.
    """
    rank0 = budget_for(2, 0)
    rank1 = budget_for(2, 1)
    assert rank1.gpu_total() < rank0.gpu_total()
    assert "shared_expert" in rank0.gpu


def test_transient_scales_with_chunk():
    small = budget_for(2, 0, chunk=2048)
    large = budget_for(2, 0, chunk=8192)
    assert large.transient > small.transient
    assert large.transient == 17408 * 8192 * 4


def test_int8_kv_halves_the_cache():
    bf16 = budget_for(2, 0, int8_kv=False)
    int8 = budget_for(2, 0, int8_kv=True)
    assert int8.gpu["kv_cache"] < bf16.gpu["kv_cache"]
    # int8 halves the values and adds one protection bit per 64.
    ratio = int8.gpu["kv_cache"] / bf16.gpu["kv_cache"]
    assert 0.45 < ratio < 0.55


# ---------------------------------------------------------------- refusal


def test_the_expected_ep2_configuration_is_accepted():
    for rank in (0, 1):
        P.check_budget(budget_for(2, rank), DEVICE, HOST, PINNED)


def test_tp1_does_not_fit_at_all():
    """TP1 with all 256 experts must be refused, and now it genuinely does not fit.

    Before the geometry was corrected this case computed to 20.36 GiB and only
    the reserve refused it. Once the non-routed tensors were fixed to BF16 --
    which is what the checkpoint actually stores -- TP1 rises to 22.84 GiB and
    exceeds the device outright. The earlier "technically fits" premise was
    itself a product of the 2x understatement, so the test now asserts the
    stronger, correct fact rather than leaning on the reserve.
    """
    budget = budget_for(1, 0)
    assert budget.peak_gpu() > DEVICE, (
        "with BF16 non-routed weights, TP1 cannot fit a 22 GiB card"
    )
    with pytest.raises(P.BudgetExceeded):
        P.check_budget(budget, DEVICE, HOST, PINNED)


def test_the_reserve_alone_can_refuse_a_plan():
    """The reserve must be able to refuse something the device size would allow.

    Keeping this separate from the TP1 case matters: TP1 now fails on the device
    limit, so without a dedicated case the reserve would be untested and could
    silently become a no-op.
    """
    budget = budget_for(2, 0)
    # This plan fits the device comfortably; shrinking the reserve to nothing
    # confirms the acceptance path, then a larger reserve flips it to a refusal.
    P.check_budget(budget, DEVICE, HOST, PINNED, reserve_bytes=0)
    with pytest.raises(P.BudgetExceeded):
        P.check_budget(budget, DEVICE, HOST, PINNED,
                       reserve_bytes=int(DEVICE - budget.peak_gpu() + 1))


def test_million_token_context_is_refused():
    budget = budget_for(2, 0, kv_tokens=1_048_576, kv_slots=1, int8_kv=False)
    with pytest.raises(P.BudgetExceeded) as error:
        P.check_budget(budget, DEVICE, HOST, PINNED)
    assert "GPU peak" in str(error.value)


def test_refusal_reports_the_shortfall():
    """The refusal must say how much it is over, not just that it is over."""
    budget = budget_for(2, 0, kv_tokens=1_048_576, kv_slots=1, int8_kv=False)
    with pytest.raises(P.BudgetExceeded) as error:
        P.check_budget(budget, DEVICE, HOST, PINNED)
    assert "GiB" in str(error.value)


def test_host_budget_is_enforced():
    """Host capacity must be checked too, or a load succeeds on GPU and fails on host."""
    budget = budget_for(2, 0)
    with pytest.raises(P.BudgetExceeded) as error:
        P.check_budget(budget, DEVICE, host_bytes=8 * GIB, host_pinned_budget=PINNED)
    assert "host" in str(error.value).lower()


def test_pinned_budget_is_enforced():
    budget = budget_for(2, 0)
    budget.host_pinned = 16 * GIB
    with pytest.raises(P.BudgetExceeded) as error:
        P.check_budget(budget, DEVICE, HOST, host_pinned_budget=4 * GIB)
    assert "pinned" in str(error.value).lower()
