# Qwen4 Dense W8A8 GDN NaN Fix

Date: 2026-12-10

Device: 2 x RTX 2080 Ti, SM75, TP2
Model: `Qwen4-35B-A3B-Shifter-W4W5-DenseW8A8-H512.shiftr`

## Result

A post-fix full-model TP2 trace is finite. All 248,077 selected logits were
finite, as were all 120 residual snapshots and all 7 GDN snapshots. The 50
projection regression cases passed. Warmed full-model execution also passes
seven prefill sizes and 24 autoregressive decode steps per sample, with three
measurement repetitions. Throughput medians are recorded below.

## Root Cause

The TP-local GDN QKVZ projection has two physical output segments, not four
logical Q/K/V/Z segments:

| Projection | Physical output domain |
|---|---:|
| QKV | 4096 |
| Z | 2048 |
| Total | 6144 |

The GDN runtime passes these two tensors as `{qkv,z}` in
`components/shifter-runtime/src/shifter/regions/shifter/qwen3_5/cuda/gdn.cpp:28`.
TP2 local query, key and value widths are 1024, 1024 and 2048, so QKV is 4096
and Z is 2048.

Before the fix, `pquant_domains(6144)` resolved to one scale/input domain.
That domain could not represent the independent 4096-row and 2048-row output
segments. The A16 split path iterated one domain, wrote 6144 rows per token
into the 4096-row QKV output, and left the separate Z output unwritten.
This both exceeded the declared QKV output extent and consumed stale Z data.
The old trace showed finite query (`qc`) values but
non-finite Z values, including 10 NaNs, 4 positive infinities and a finite
maximum of about `3.203439e38`. This is consistent with corruption of the
second physical segment; it is not explained by the measured FP16 output
range, whose isolated probes remained finite and far below overflow.

The fix adds `pquant_domains(6144) = {2, {0,4096}}` and makes the domain count
consistent in `components/shifter-runtime/src/shifter/kernels/cuda/linear/pquant/a8.h:7`.

## TP2 Segmentation

The attention TP2 projection has four physical domains:

| Segment | Output rows |
|---|---:|
| Query | 2048 |
| Key | 256 |
| Gate | 2048 |
| Value | 256 |
| Total | 4608 |

The matching table entry is
`pquant_domains(4608) = {4, {0,2048,2304,4352}}` in
`components/shifter-runtime/src/shifter/kernels/cuda/linear/pquant/a8.h:22`.
The packed split layout in
`components/shifter-runtime/src/shifter/kernels/cuda/linear/pquant/dispatch.cu:1187`
is `LinearBf16SegmentedOutput<2048,256,2048,256>`, and the GDN packed split
layout at `components/shifter-runtime/src/shifter/kernels/cuda/linear/pquant/dispatch.cu:1203`
is `LinearBf16SegmentedOutput<4096,2048>`.

These are physical TP output boundaries. The GDN input profile
`{2048,2048,1024,1024}` describes input width, value width, query width and
key width. The convolution has 4096 channels, consistent with the two-domain
QKVZ split.

## A16 Split Guard

`pquant_a16_split` now validates its outputs before preparing activations or
launching a kernel in
`components/shifter-runtime/src/shifter/kernels/cuda/linear/pquant/a16_matrix.cu:393`.
It requires:

- one output tensor per scale domain;
- each output row width to equal the corresponding contiguous domain width;
- each output token dimension to equal the input token dimension.

All current physical split callers satisfy these requirements. In particular,
6144 supplies two outputs of widths 4096 and 2048, while 4608 supplies four
outputs of widths 2048, 256, 2048 and 256. The guard therefore produces no
false rejection on the validated callers. It prevents a stale or incompatible
domain configuration from launching a kernel with mis-sized output storage.
It does not validate dtype, device, contiguity, alignment or overlapping
outputs.

Residual generic risk: domain selection is still keyed only by output row
count. A future unrelated 6144-row projection with a different layout or K
would inherit the GDN boundaries rather than an error identifying the
unknown layout. Hardening this later should make domain selection depend on
`(rows, k, layout)` or derive it from the physical split segments.

## Evidence

| Check | Observed result |
|---|---|---|
| TP2 five-token logits | 248,077 / 248,077 finite |
| Residual traces | 120 / 120 finite |
| GDN snapshot traces | 7 / 7 finite |
| 6144/4608 split and unsplit regression | 50 passed, 27 deselected |
| GPU watch | no new Xid |

The focused regression covers both split and unsplit execution, token counts
4, 8, 16, 32 and 33, and independent channel-input scales in every physical
domain. It compares against an independent dot-product oracle. Its passing
result verifies boundary and scaling behavior; it is not a BF16 quality
measurement.

## Reproduction

```bash
tools/safe_run.sh --timeout 300 \
  "A16 TP2 domain and split regressions" \
  env CUDA_VISIBLE_DEVICES=0 \
      PYTHONPATH=components/shifter-runtime/src \
      python -m pytest -q \
      components/shifter-runtime/tests/test_native_a16_projection_cuda.py \
      -k fused_domains_preserve_independent_channel_inputs
```

```bash
tools/safe_run.sh --timeout 180 \
  "GDN fixed full-model five-token trace" \
  python plans/qwen4-hybrid/REPORTS/Q4-W8A8-FULL/raw/compare_full_logits.py \
    --reference models/Qwen4-35B-A3B-Shifter-W4W5-DenseW8A8-H512.shiftr \
    --candidate models/Qwen4-35B-A3B-Shifter-W4W5-DenseW8A8-H512.shiftr \
    --devices 0,1 --context 4096 --chunk 512 \
    --prompt '1 + 1 =' --prompt-tokens 5 --trace-layers
```

Logs:

- `plans/qwen4-hybrid/REPORTS/Q4-W8A8-FULL/logs/gdn-domain-regression.log`
- `plans/qwen4-hybrid/REPORTS/Q4-W8A8-FULL/logs/gdn-fixed-tp2-five-token.log`

## Full-model Throughput

TP2 on two RTX 2080 Ti devices, one sequence, context 2048, chunk 512,
MTP disabled, CUDA Graph decode enabled. Each case uses a fresh state lease,
one warmup and three measured repetitions with 24 decode steps. Native
timing uses CUDA events around the model body; host staging and selected-logit
readback are excluded. Wall timing includes execute and selected-logit readback.
Prefill timing excludes loading weights. Short windows retain the normal
automatic A16 fallback inside the W8A8 artifact.

| Prefill tokens | BF16 dense prefill native tok/s | W8A8 prefill native tok/s | Prefill speedup | BF16 dense decode native tok/s | W8A8 decode native tok/s |
|---:|---:|---:|---:|---:|---:|
| 128 | 1083.0 | 1306.8 | 1.207x | 76.16 | 87.42 |
| 512 | 1951.1 | 2742.7 | 1.406x | 78.61 | 84.85 |

At T=512, W8A8 prefill takes 186.68 ms (188.49 ms wall). W8A8 decode
achieves 80.16 tok/s including selected-logit readback; BF16 achieves 73.05
tok/s with the same measurement protocol. These measurements use greedy
generation, so routing differences may contribute to performance differences.

The W8A8 artifact also passes prefill lengths 1, 4, 5, 16 and 17. Every
selected prefill/decode logit is finite. An independent untimed trace checks
120 residual boundaries and seven layer-0 GDN boundaries in both prefill and
decode. See `logs/w8a8-fixed-bench.json` and `logs/bf16-dense-bench.json`.

The benchmark warms larger prefill shapes first to initialize library handles
before capturing a one-token graph. A cold one-token-first capture encountered
`the library was not initialized`; the measured run completed with no error.
This change does not claim to fix that separate cold-capture initialization issue.

```bash
bash tools/safe_run.sh --timeout 420 "Qwen4 fixed W8A8 throughput and trace" \
  env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -u tools/qwen4_dense_w8_bench.py \
    --tokens 1,4,5,16,17,128,512 --decode 24 --repeats 3 --trace \
    --output plans/qwen4-hybrid/REPORTS/Q4-W8A8-FULL/logs/w8a8-fixed-bench.json
```

For the BF16 baseline, use `--model /dev/shm/qwen4-mtp-real-40l.shiftr`
and `--tokens 128,512`, with the other timing options unchanged.

## Accuracy

The five-token trace used the same artifact twice to verify finiteness and
repeatability; its zero differences are not an independent quality comparison.
Independent BF16 dense and FP32 checkpoint comparisons are recorded separately.

For a 512-token repeated counting prompt, the BF16 dense baseline and fixed
W8A8 artifact each produce 248,077 finite logits. The selected last-token
comparison gives:

| Metric | W8A8 vs BF16 dense |
|---|---:|
| KL(reference || candidate) | 0.0003646915 |
| Cosine similarity | 0.9912427 |
| Relative L2 over all logits | 13.3094% |
| Mean absolute logit difference | 0.2191505 |
| Maximum absolute logit difference | 1.828125 |
| Top-1 | both 2427 |
| Top-5 overlap | 4 / 5 |

The NaN failure is resolved; the quantized model is not numerically identical
to BF16. These prompt-specific metrics do not establish a general task-quality
or perplexity bound. See `logs/bf16-vs-w8a8-t512.log` for the complete result.

```bash
bash tools/safe_run.sh --timeout 420 "Qwen4 BF16 versus W8A8 logits T512" \
  env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -u plans/qwen4-hybrid/REPORTS/Q4-W8A8-FULL/raw/compare_full_logits.py \
    --reference /dev/shm/qwen4-mtp-real-40l.shiftr \
    --candidate models/Qwen4-35B-A3B-Shifter-W4W5-DenseW8A8-H512.shiftr \
    --prompt-tokens 512
```

The saved FP32 checkpoint scores in `/tmp/q4-full-logits-dec8/step-0.pt`
and `step-1.pt` provide a second oracle for tokens `[16,478,220,16,283]`
(`1 + 1 =`) and the following decode input `220`. Both native artifacts
retain the existing quantized expert banks, so this comparison includes
expert quantization and runtime arithmetic differences as well as dense
quantization.

| Step | BF16 dense KL vs FP32 | W8A8 KL vs FP32 | BF16 relative L2 | W8A8 relative L2 | Top-1 |
|---|---:|---:|---:|---:|---|
| Prefill | 0.0109284 | 0.0118859 | 19.3266% | 19.6929% | all 220 |
| Decode | 0.0104873 | 0.0563032 | 21.2551% | 22.7337% | all 17 |

All 248,077 logits are finite in both steps. Prefill top-5 overlap with
FP32 is 4/5 for both artifacts, and decode overlap is 5/5. W8A8 increases
the decode KL in this example; finiteness and top-1 agreement do not imply
unchanged probability calibration. See `logs/w8a8-vs-checkpoint.log` and
`logs/bf16-vs-checkpoint.log`.

```bash
bash tools/safe_run.sh --timeout 300 "Qwen4 W8A8 vs saved FP32 logits" \
  env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -u plans/qwen4-hybrid/REPORTS/Q4-W8A8-FULL/raw/compare_checkpoint_logits.py \
    --candidate models/Qwen4-35B-A3B-Shifter-W4W5-DenseW8A8-H512.shiftr
```
