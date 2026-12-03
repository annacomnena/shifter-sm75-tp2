# Shifter changelog

## 0.1.0-sm75.1

- Add SM75 (Turing, RTX 2080 Ti) kernel support across `shifter-quant` and `shifter-runtime` using CUTLASS 4.2.1 INT4/INT8 Tensor Core paths and 64 KiB shared-memory schedules.
- Add dual-GPU NVLink/P2P Tensor Parallelism (`TP=2`) for dense Qwen3.5 (`qwen3_5`), including weight/topology sharding (`tp_shard`), halved GDN (`8/24`) and Attention (`12/2`, `CausalD256H12Kv2`) geometries, CUDA-Graph-safe `p2p_allreduce_residual_bf16`, per-device `prepare_shared()`, and concurrent Rank 0 / Rank 1 execution (`Continuous Batching`, `Paged INT8 KV`, and `MTP3`).
- Reject SM70 and older targets at configuration; accept SM75 and keep SM80+ defaults unchanged for upstream builds.
- Skip the Blackwell-only tiled balanced layout below SM80 so the general packed layout stays the single numerical authority on Turing.
- Make the launcher release endpoint overridable (`SHIFTER_RELEASES_URL`) and require explicit opt-in before the upstream release runners are used from this fork.
- Document why TP=2 stays fork-local in [docs/UPSTREAM-TP.md](docs/UPSTREAM-TP.md): upstream already ships `parallel.cpp`, `encoded_slice.h`, `distributed::Group` and `parallel_execution.cpp` with the transport left unwritten, and this fork's `tp_shard` / `p2p_allreduce` bypass all of them. Add `tools/check_upstream_tp.sh` to detect when upstream starts that transport.

_Scope:_ SM75/TP=2 validation used synthetic Qwen3.5-27B-dimension artifacts. Real 27B GGUF weights, WikiText-2 perplexity, and the BF16 KL comparison are not yet measured.

## 0.1.0

Shifter runs SQ and SHI quantized language models on local NVIDIA GPUs and
serves them through an OpenAI-compatible API with streaming.

- Support Qwen3.5-family dense and MoE models with native CUDA.
- Load the six published Shifter GGUF checkpoints by Hugging Face repository
  ID or local path. Upgrade Shifter and the checkpoint together when
  replacing an earlier download.
- Enable MTP on compatible checkpoints and configure context size and
  concurrent requests.
- Save and reuse prepared weights with the optional `--prepared-cache` flag.
- Install Engine and Quant together with one source install and the `shifter` CLI.
