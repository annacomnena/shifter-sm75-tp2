# Qwen4 GDN projection precision

## Four-layer checkpoint weight audit

Source: `qwen4_4l.repacked-ab.shiftr`, SHA256 `53abac5adac3d9581348efcaa9375cafdefa9c970193bbd40ab54433b146d0dd`. Each `text.layers.{i}.gdn.qkv` contains 12,288 output channels by 2,048 input channels, all finite. CPU measurement over every element of each BF16 parent, decoded to FP32. Relative L2 is the Frobenius norm of the weight reconstruction error divided by the reference weight norm. The W8 reconstruction uses one FP32 scale per output row (`max(abs(row))/127`) and nearest-even rounding.

| Layer | Max absolute weight | FP16 round-trip relL2 | W8 round-trip relL2 |
| --- | ---: | ---: | ---: |
| 0 | 3.4375 | 1.263e-8 | 0.018152 |
| 1 | 1.6171875 | 1.242e-8 | 0.018998 |
| 2 | 0.9765625 | 1.158e-8 | 0.017022 |

FP16 covers the observed weight maxima in all three layers. Output precision and latency additionally depend on the activation distribution, accumulation and output conversion. See [four-layer BF16 baseline](Q4-FORWARD-TIMING.md) for the execution scope.

## Layer 0 output ablation on the CPU

Used the first 128 token IDs of the T2048 baseline prompt (82 unique IDs). Reconstructed the input in NumPy from artifact token embeddings, the four HC offset norms, down and up projections, scaled SiLU and sigmoid-weighted stream mean. Intermediate HC tensors round to BF16 at the CUDA kernel boundaries. The largest absolute reconstructed input was 12.9375. CPU reductions and GEMM accumulation order can differ from the CUDA implementation.

All paths use the same input and reference. The CPU oracle multiplies reconstructed operands in FP32 and rounds the output to BF16. W8 uses per-output-row symmetric scales, A8 uses per-token symmetric scales. Every row below produced 1,572,864 finite outputs.

| Operand change | Output relL2 | Max absolute output error |
| --- | ---: | ---: |
| FP16 weights and inputs | 1.374e-8 | 0.00003052 |
| W8 weights only | 0.006435 | 0.875 |
| A8 inputs only | 0.008039 | 0.25 |
| W8 weights and A8 inputs | 0.010046 | 0.875 |

## Layer 0 CUDA projection, T2048

Used all 2048 IDs from the same benchmark prompt, CPU-reconstructed HC input and identical artifact weights. RTX 2080 Ti, CUDA events, median of five after two warmups, cuBLAS GemmEx, final BF16 output. FP16 uses FP32 accumulation and includes input conversion and output cast. INT8 uses INT32 accumulation and includes eager PyTorch per-token quantization, FP32 rescaling and BF16 writeback. Both candidates reuse prepared weights. Median one-time weight conversion was 0.309 ms for FP16 and 1.942 ms for INT8.

| Path | Total ms | Output relL2 vs BF16 | Max abs difference | Nonfinite outputs |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 16.347 | reference | 0 | 0 |
| FP16 | 2.789 | 0.00011759 | 0.0625 | 0 |
| W8A8 | 2.502 | 0.010355 | 0.875 | 0 |

`tools/safe_run.sh` recorded zero new Xid events. Compute Sanitizer memcheck on the same probe at T128 reported zero errors. The difference between the two candidates is 0.288 ms for this projection. FP16 is the first candidate for a layer-0 four-layer A/B; end-to-end logits, routing and latency still need measurement. GPU activation capture and full-model evaluation remain open.

## Group size and offline bias, layer 0 CPU oracle

Deduplicated the baseline T2048 prompt in first-occurrence order and shuffled its 133 unique IDs with NumPy `default_rng(75).permutation`. Fit the mean residual per output channel on 66 IDs and evaluated on the remaining 67, weighting each ID equally. Both splits come from the same prompt. Bias uses the BF16 reference output minus the FP32 candidate before writeback, averaged across calibration IDs, stored as FP16 and added before the final BF16 rounding. Each symmetric quantizer uses the group's maximum absolute value divided by 127 (W8/A8) or 7 (W4). Group size is along K for both operands; A16 retains the original BF16 input. This CPU study uses dequantized operands and FP32 GEMM.

| Format | Group size | Held-out output relL2 | With bias |
| --- | ---: | ---: | ---: |
| W8A8 | 2048 | 0.010198 | 0.009867 |
| W8A8 | 128 | 0.005383 | 0.005250 |
| W4A16 | 128 | 0.055113 | 0.050144 |
| W4A8 | 128 | 0.055246 | 0.050286 |

These measurements cover symmetric round-to-nearest W4 only. The group-128 GPU cost, upstream SQ4 encoding, and cross-prompt generalization require separate measurements.
