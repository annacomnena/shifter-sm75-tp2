# Qwen4 Dense W8A8 FP32 Finish Range and FP16 TP Reduction Probe

Date: 2026-12-10
Device: 2 x RTX 2080 Ti, SM75, TP2

## Result

The temporary diagnostic reads the FP32 result produced by
`pquant_s8_blas_finish`, before any BF16 output store. On real T=512 layer-0
GDN and layer-3 Attention inputs, every local dense output was finite and none
exceeded 65504. The largest absolute value was 40.879589 for H512 and
40.469448 for plain weights.

| Dense projection | variant | max abs local FP32 | count > 65504 | count nonfinite |
|---|---|---:|---:|---:|
| GDN QKV+Z | H512 | 40.879589 | 0 | 0 |
| GDN out | H512 | 6.145112 | 0 | 0 |
| Attention Q/K/gate/V | H512 | 27.695301 | 0 | 0 |
| Attention out | H512 | 3.090286 | 0 | 0 |
| GDN QKV+Z | plain | 40.469448 | 0 | 0 |
| GDN out | plain | 6.225486 | 0 | 0 |
| Attention Q/K/gate/V | plain | 27.854694 | 0 | 0 |
| Attention out | plain | 3.045264 | 0 | 0 |

For the two TP2 output projections, the actual peer-sum FP32 range was also
inside FP16. GDN out peaked at 6.15625 and Attention out at 21.25. The runtime
BF16 contribution path produced the same BF16 values as this peer-sum.

| Output projection | rank0 max abs | rank1 max abs | peer-sum max abs | > 65504 |
|---|---:|---:|---:|---:|
| GDN out, H512 TP2 | 4.443585 | 2.945388 | 6.15625 | 0 |
| Attention out, H512 TP2 | 16.863373 | 15.008674 | 21.25 | 0 |

## Why FP16 is a candidate

There is no overflow evidence in these probe cases. FP16 also retains more
mantissa bits than BF16 at these magnitudes. Simulating a peer reduction that
rounds both rank-local values to FP16 and rounds the final sum to FP16 gives:

| Output projection | FP16 sum vs direct FP32 | BF16 sum vs direct FP32 |
|---|---:|---:|
| GDN out | relL2 0.02933% | relL2 0.23513% |
| Attention out | relL2 0.03038% | relL2 0.24255% |

The candidate FP16 sum differs from the current BF16 sum by relL2 0.23775%
for GDN out and 0.24501% for Attention out. This indicates that a true FP16
transport and reduction can preserve substantially more information than the
current BF16 local store followed by BF16 reduction.

The current production finish still writes each rank-local W8 result as BF16
before communication. That premature rounding contributes additional error in
both variants, so the table above isolates the reduction format. A production
FP16 experiment must carry the FP32 finish result through an FP16 matrix and
leave that matrix FP16 through peer exchange and the final sum. Merely
converting the existing BF16 contribution buffer to FP16 would not capture the
available improvement.

## Implementation status

No production kernel or dispatch was changed. The temporary diagnostic lives
under `raw/` and is built as an extension against the existing
`libshifter_native_ops.so`. It reproduces the exact H512 input rotation,
dynamic A8 quantization, outlier protection selection, SM75 INT8 MMA, output
scale and FP32 finish sequence.

The existing `p2p_sum_contribution_f32` kernel is useful for a diagnostic but
it exchanges float payloads and is not an FP16 route. The next implementation
step is an isolated FP16 contribution op with matching TP2 workspace capacity,
peer synchronization, BF16 final conversion, and CUDA Graph capture. That route
should remain behind an opt-in switch until full-model output quality and
long-context range are checked.

## Coverage and limits

The local range check covers four layer-0 dense projections with real
activations and the H512 W8 weights used by the candidate artifact. The peer
check covers both TP2 output projections. QKV split projections do not perform
TP peer summation in this path.

This is one T=512 case, not a proof for every prompt, layer or long context.
Although all measured values are far below 65504, full-model testing must
cover the longest supported prefix and actual logits/KL. The FP16 reduction
performance has not yet been measured because the production FP16 reduction
op does not exist.

## Reproduction

Rotated local check:

```bash
tools/safe_run.sh --timeout 300 \
  "Qwen4 W8A8 FP32 finish local range, rotated" \
  python3 plans/qwen4-hybrid/REPORTS/Q4-W8A8-FULL/raw/run_fp32_finish_probe.py \
    --artifact plans/qwen4-hybrid/REPORTS/Q4-W8A8/qwen4-l0-w8a8-verification.shiftr \
    --raw plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw \
    --ordinal 0 --rotate
```

Peer range and FP16/BF16 numerical comparison:

```bash
tools/safe_run.sh --timeout 300 \
  "Qwen4 TP2 H512 GDN out BF16 vs FP16 reduction numerics" \
  python3 plans/qwen4-hybrid/REPORTS/Q4-W8A8-FULL/raw/check_fp16_peer_numeric.py \
    --artifact plans/qwen4-hybrid/REPORTS/Q4-W8A8/qwen4-l0-w8a8-verification.shiftr \
    --raw plans/qwen4-hybrid/REPORTS/Q4-W8A8/raw \
    --projection gdn.out --variant h512
```

Use `--projection attn.out` for the Attention output case. All GPU runs through
the probe reported no new Xid.
