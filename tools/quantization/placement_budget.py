#!/usr/bin/env python3
"""WP-01: weight placement manifest and peak budget planning.

The plan's acceptance is four numbers and one refusal:

    per-rank GPU bytes, host RSS and pinned bytes, transient peak bytes, and a
    rejection when the budget is exceeded.

The last one is the part that does not exist yet. `plan_materialization`
computes `device_capacity_bytes` and `host_capacity_bytes` but never compares
them against any budget -- the numbers flow straight into `materialize`, so an
over-budget plan is discovered as an allocation failure (potentially an Xid)
instead of a planning error. This module adds that gate, on CPU, before any
allocation happens.

Why a CPU-side planner rather than a check inside `materialize`: the budget
question is answerable from geometry and policy alone, and answering it early
means a mistake costs seconds instead of a 57 GiB load and possibly a machine
restart.

Scope note: this plans and validates; it does not allocate. The byte counts are
derived from the real codec sizes (QT-02) and the real object geometry, not from
parameter counts, because QT-02 established that estimating from parameters
gives the wrong answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[2]
for _entry in (_REPO / "components" / "shifter-runtime" / "src", _REPO / "build-sm75"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

# Qwen4 production geometry, locked in Q4-00.
HIDDEN = 2048
INTERMEDIATE = 512
EXPERTS = 256
TOP_K = 8
LAYERS = 40
VOCAB = 248320
GDN_HEADS = 32
GDN_KEY_HEADS = 16
HEAD_DIM = 128
QSA_HEADS = 16
QSA_KV_HEADS = 2
QSA_HEAD_DIM = 256
HC_COUNT = 4
HC_LOWRANK = 256
INDEXER_HEADS = 4
INDEXER_DIM = 128
FULL_ATTENTION_INTERVAL = 4       # 3:1 GDN : QSA

# PLE row layout, from PLE-01's golden fixture.
PLE_PADDED_ROWS = 160_003_584
HEAD_DIM_BYTES = 128          # one E4M3 per code, head_dim = 128, not 16 heads

MIB = 1024 * 1024
GIB = 1024 * MIB


class BudgetExceeded(RuntimeError):
    """Raised when a plan does not fit its declared budget."""


# ------------------------------------------------------------------ geometry


@dataclass(frozen=True)
class TensorPlan:
    name: str
    params: int
    bits_per_weight: float
    device: str          # "gpu0", "gpu1", "cpu", "cpu_pinned"
    replicated: bool = False   # present on both ranks

    def bytes(self) -> int:
        # Derived from the codec, not assumed: QT-02 measured SQ4-g8 at 4.2578 bpw
        # including its group metadata and channel scale.
        return int(self.params * self.bits_per_weight / 8)


@dataclass
class RankBudget:
    """Per-rank accounting, mirroring what the plan asks to be printed."""

    gpu: dict[str, int] = field(default_factory=dict)
    host_rss: int = 0
    host_pinned: int = 0
    transient: int = 0
    ambient: int = 0     # CUDA context, cuBLAS, allocator slack

    def gpu_total(self) -> int:
        return sum(self.gpu.values())

    def peak_gpu(self) -> int:
        # Transient workspace coexists with resident weights during a chunk.
        return self.gpu_total() + self.transient + self.ambient

    def host_total(self) -> int:
        return self.host_rss + self.host_pinned


def routed_expert_params() -> int:
    """One expert's parameters from the merged gate_up tensor.

    QT-02 corrected this: the merged `gate_up_proj (256,1024,2048)` expands to
    1024x2048 per expert, not 512x2048. Using the smaller figure understated
    routed capacity by 1.33x.
    """
    return 1024 * HIDDEN + HIDDEN * INTERMEDIATE


def build_tensor_plan(ep: int = 2, routed_bpw: float = 4.2578) -> list[TensorPlan]:
    """Tensor inventory for a given expert-parallel degree.

    `ep=2` splits routed experts 128/128 across the two ranks; everything else is
    either replicated (router, HC, norms) or TP-sharded.
    """
    if ep not in (1, 2):
        raise ValueError("the first version supports ep 1 or 2")
    plan: list[TensorPlan] = []
    experts_per_rank = EXPERTS // ep

    # Routed experts: the dominant term.
    routed = LAYERS * experts_per_rank * routed_expert_params()
    plan.append(TensorPlan("routed_experts", routed, routed_bpw, "gpu0"))
    if ep == 2:
        plan.append(TensorPlan("routed_experts_peer", routed, routed_bpw, "gpu1"))

    # Shared expert: one per layer, not split in the first version.
    shared = LAYERS * (2 * INTERMEDIATE * HIDDEN + HIDDEN * INTERMEDIATE)
    # Per Q4-00's C-04, FP8 covers only the routed experts. Everything else --
    # attention, shared expert, router, HC, embeddings, LM head -- stays BF16 in
    # the FP8 checkpoint. Using 8 bpw here halved every non-routed line and made
    # the model disagree with the measured inventory by 2x across four entries.
    plan.append(TensorPlan("shared_expert", shared, 16.0, "gpu0"))

    # GDN and QSA alternate at 3:1. Both shard across ranks in TP2.
    gdn_layers = LAYERS - LAYERS // FULL_ATTENTION_INTERVAL
    qsa_layers = LAYERS // FULL_ATTENTION_INTERVAL
    # GDN has five projections, read from the reference implementation rather
    # than reconstructed by hand: in_proj_qkv, in_proj_z, in_proj_b, in_proj_a
    # and out_proj. The first version of this function counted three and
    # understated GDN by more than half; crossing the model against the measured
    # inventory is what surfaced it.
    key_dim = GDN_KEY_HEADS * HEAD_DIM          # 16 * 128 = 2048
    value_dim = GDN_HEADS * HEAD_DIM            # 32 * 128 = 4096
    gdn_per_layer = (
        HIDDEN * (key_dim * 2 + value_dim)      # in_proj_qkv
        + HIDDEN * value_dim                    # in_proj_z
        + HIDDEN * GDN_HEADS                    # in_proj_b
        + HIDDEN * GDN_HEADS                    # in_proj_a
        + value_dim * HIDDEN                    # out_proj
    )
    gdn = gdn_layers * gdn_per_layer
    plan.append(TensorPlan("gdn", gdn // ep, 16.0, "gpu0"))
    # QSA: q_proj is 8192 rows (query plus sigmoid gate, C-01 in Q4-00), o_proj is
    # (2048, 4096), K/V are 2 heads x 256, and the indexer adds its own q/k
    # projections at 4 heads x 128 plus 1 kv head x 128.
    qsa_per_layer = (
        (2 * QSA_HEADS * QSA_HEAD_DIM) * HIDDEN     # q_proj with gate
        + HIDDEN * (QSA_HEADS * QSA_HEAD_DIM)       # o_proj
        + 2 * QSA_KV_HEADS * QSA_HEAD_DIM * HIDDEN  # k, v
        + (4 * INDEXER_DIM + INDEXER_DIM) * HIDDEN  # indexer q, k
    )
    qsa = qsa_layers * qsa_per_layer
    plan.append(TensorPlan("qsa", qsa // ep, 16.0, "gpu0"))

    # Hyper-connections: each layer carries two sets (attn_ and mlp_), and each set
    # is four tensors over the 8192-wide concatenation (hc_count 4 x hidden 2048):
    # hc_norm, down (lowrank, 8192), up (8192, lowrank), inject (4, 8192).
    hc_concat = HC_COUNT * HIDDEN
    hc_per_set = hc_concat + HC_LOWRANK * hc_concat + hc_concat * HC_LOWRANK + HC_COUNT * hc_concat
    plan.append(TensorPlan("hyper_connection", LAYERS * 2 * hc_per_set, 16.0,
                           "gpu0", replicated=True))

    # Router and shared-expert gate stay replicated.
    plan.append(TensorPlan("router", LAYERS * EXPERTS * HIDDEN, 16.0, "gpu0", replicated=True))

    # Token embedding and LM head shard by vocab in TP2.
    plan.append(TensorPlan("embed_tokens", VOCAB * HIDDEN // ep, 16.0, "gpu0"))
    plan.append(TensorPlan("lm_head", VOCAB * HIDDEN // ep, 16.0, "gpu0"))

    # PLE table stays on the host as one shared copy. The row count already covers
    # all 16 n-gram heads: each distinct n-gram id maps to exactly one row of
    # head_dim = 128 E4M3 bytes, because the heads have disjoint id ranges
    # (offsets 0, 10,000,019, 20,000,098, ... per PLE-01). Multiplying by 16 as
    # well double-counts the heads and reports 38.15 GiB instead of the 19.11 GiB
    # measured in Q4-00 -- a 2x error this check caught.
    plan.append(TensorPlan("ple_table", PLE_PADDED_ROWS * HEAD_DIM_BYTES, 8.0, "cpu"))

    return plan


# ------------------------------------------------------------------ planning


def plan_rank(plan: list[TensorPlan], rank: int, *, chunk: int,
              kv_tokens: int, kv_slots: int, int8_kv: bool) -> RankBudget:
    """Account one rank's bytes, including the transient chunk workspace."""
    rank_name = f"gpu{rank}"
    budget = RankBudget()
    for tensor in plan:
        if tensor.device == "cpu":
            if rank == 0:
                budget.host_rss += tensor.bytes()
        elif tensor.device == rank_name:
            budget.gpu[tensor.name] = budget.gpu.get(tensor.name, 0) + tensor.bytes()
        elif tensor.replicated:
            budget.gpu[tensor.name] = budget.gpu.get(tensor.name, 0) + tensor.bytes()

    # Transient A8 workspace scales with chunk × the widest accumulator, per the
    # measurement recorded earlier: 17408 × chunk × 4 bytes.
    budget.transient = 17408 * chunk * 4

    # KV cache is per-rank TP-sharded: QSA layers only, 2 KV heads × 256 dim.
    qsa_layers = LAYERS // FULL_ATTENTION_INTERVAL
    bytes_per_token = qsa_layers * (2 * QSA_KV_HEADS * QSA_HEAD_DIM) * 2
    if int8_kv:
        bytes_per_token = (bytes_per_token // 2) + bytes_per_token // 64
    budget.gpu["kv_cache"] = bytes_per_token * kv_tokens * kv_slots

    budget.ambient = 900 * MIB   # CUDA context plus allocator slack, measured on this box
    return budget


# A plan is refused unless it leaves real headroom, not just a `<=` margin.
# The 22 GiB cards here report 22528 MiB, and a TP1 plan computes to 20.36 GiB --
# which technically fits with 1.64 GiB spare. That margin is not safe: activation
# buffers, allocator fragmentation and the A8 outlier planes all vary by shape and
# are not modelled here, and the failure mode is an Xid rather than a slow-down.
# The reserve is therefore explicit and configurable rather than implied by the
# device size.
DEFAULT_RESERVE_BYTES = int(2.5 * GIB)


def check_budget(budget: RankBudget, device_bytes: int, host_bytes: int,
                 host_pinned_budget: int,
                 reserve_bytes: int = DEFAULT_RESERVE_BYTES) -> None:
    """Refuse a plan that does not fit with headroom. Raises rather than returning a flag.

    This is the gate the plan asks for. Its absence is why an over-budget
    configuration currently fails during allocation instead of during planning.
    The reserve is checked separately from the device size so that a plan which
    merely squeaks under the total is still refused: 20.36 GiB against a 22.00 GiB
    card looks like a pass and is not one.
    """
    problems = []
    usable = device_bytes - reserve_bytes
    if budget.peak_gpu() > usable:
        problems.append(
            f"GPU peak {budget.peak_gpu() / GIB:.2f} GiB exceeds usable "
            f"{usable / GIB:.2f} GiB ({device_bytes / GIB:.2f} GiB device less "
            f"{reserve_bytes / GIB:.2f} GiB reserve) by "
            f"{(budget.peak_gpu() - usable) / GIB:.2f} GiB"
        )
    if budget.host_total() > host_bytes:
        problems.append(
            f"host total {budget.host_total() / GIB:.2f} GiB exceeds {host_bytes / GIB:.2f} GiB"
        )
    if budget.host_pinned > host_pinned_budget:
        problems.append(
            f"pinned {budget.host_pinned / GIB:.2f} GiB exceeds "
            f"{host_pinned_budget / GIB:.2f} GiB"
        )
    if problems:
        raise BudgetExceeded("; ".join(problems))


# ------------------------------------------------------------------ manifest


def manifest(plan: list[TensorPlan], budgets: dict[int, RankBudget]) -> dict:
    """Printable placement manifest: where each tensor lives and what it costs."""
    entries = []
    for tensor in plan:
        entries.append(
            {
                "name": tensor.name,
                "params": tensor.params,
                "bits_per_weight": tensor.bits_per_weight,
                "bytes": tensor.bytes(),
                "device": tensor.device,
                "replicated": tensor.replicated,
            }
        )
    ranks = {}
    for rank, budget in budgets.items():
        ranks[str(rank)] = {
            "gpu": {k: v for k, v in sorted(budget.gpu.items())},
            "gpu_total_bytes": budget.gpu_total(),
            "transient_bytes": budget.transient,
            "ambient_bytes": budget.ambient,
            "peak_gpu_bytes": budget.peak_gpu(),
            "host_rss_bytes": budget.host_rss,
            "host_pinned_bytes": budget.host_pinned,
        }
    return {"tensors": entries, "ranks": ranks}


def main() -> int:
    device = 22 * GIB
    host = 100 * GIB
    pinned = 8 * GIB

    print("=== WP-01 placement manifest ===")
    for ep, label in ((1, "TP1 (all experts on one rank)"), (2, "EP2 (128 experts per rank)")):
        plan = build_tensor_plan(ep=ep)
        print(f"\n  --- {label} ---")
        print(f"  {'tensor':>22}{'params':>16}{'bytes':>12}{'device':>10}")
        for t in plan:
            print(f"  {t.name:>22}{t.params:>16,}{t.bytes() / GIB:>11.2f}G{t.device:>10}")

    print("\n=== budget check, EP2, chunk 2048, 32K × 2 slots, int8 KV ===")
    plan = build_tensor_plan(ep=2)
    budgets = {
        r: plan_rank(plan, r, chunk=2048, kv_tokens=32768, kv_slots=2, int8_kv=True)
        for r in (0, 1)
    }
    for rank, budget in budgets.items():
        print(f"  rank {rank}: gpu {budget.gpu_total() / GIB:.2f} GiB  "
              f"transient {budget.transient / GIB:.2f} GiB  "
              f"ambient {budget.ambient / GIB:.2f} GiB  "
              f"peak {budget.peak_gpu() / GIB:.2f} GiB  "
              f"host {budget.host_total() / GIB:.2f} GiB")
    try:
        for budget in budgets.values():
            check_budget(budget, device, host, pinned)
        print("  PASS  fits")
    except BudgetExceeded as error:
        print(f"  REFUSED  {error}")

    print("\n=== over-budget cases must be refused ===")
    cases = [
        ("TP1 experts", build_tensor_plan(ep=1), 2048, 32768, 2, True),
        ("EP2 chunk 8192", build_tensor_plan(ep=2), 8192, 32768, 2, True),
        ("EP2 1M context", build_tensor_plan(ep=2), 2048, 1_048_576, 1, False),
        ("EP2 chunk 17408", build_tensor_plan(ep=2), 36864, 32768, 2, True),
    ]
    for label, plan, chunk, kv, slots, int8 in cases:
        budget = plan_rank(plan, 0, chunk=chunk, kv_tokens=kv, kv_slots=slots, int8_kv=int8)
        try:
            check_budget(budget, device, host, pinned)
            print(f"  {label:22s} peak {budget.peak_gpu() / GIB:6.2f} GiB  accepted")
        except BudgetExceeded as error:
            print(f"  {label:22s} peak {budget.peak_gpu() / GIB:6.2f} GiB  REFUSED")
            print(f"      {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
