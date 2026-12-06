#!/usr/bin/env python3
"""Inventory the Qwen4 FP8 checkpoint without loading tensors.

Reads every safetensors header, classifies tensors by module, and reports
dtype and byte counts per category. Also verifies against config.json so
that a mismatch between the declared geometry and the actual shapes is
caught before any conversion work starts.
"""
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "models/Qwen4-35B-A3B-FP8")


def read_header(p: Path):
    with p.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def classify(name: str) -> str:
    if "mlp.experts" in name:
        return "routed_experts"
    if "hyper_connection" in name:
        return "hyper_connection"
    if "ple." in name or name.startswith("model.language_model.ple"):
        return "ple"
    if name == "lm_head":
        return "lm_head"
    if "embed_tokens" in name:
        return "embed_tokens"
    if "shared_expert" in name:
        return "shared_expert"
    if "mlp.gate" in name:
        return "router_gate"
    if "linear_attn" in name:
        return "gdn"
    if "self_attn" in name or "attn" in name:
        return "qsa"
    if "mtp" in name:
        return "mtp"
    if "vision" in name or "visual" in name:
        return "vision"
    if "norm" in name:
        return "norm"
    return "other"


DTYPE_BYTES = {"F8_E4M3": 1, "F32": 4, "BF16": 2, "F16": 2, "I64": 8, "I32": 4, "U8": 1,
               "F8_E5M2": 1, "I8": 1, "BOOL": 1}


def main() -> int:
    files = sorted(ROOT.glob("*.safetensors"))
    if not files:
        print(f"no safetensors under {ROOT}", file=sys.stderr)
        return 1
    per_cat_bytes = defaultdict(int)
    per_cat_count = Counter()
    per_cat_dtype = defaultdict(Counter)
    all_shapes = {}
    total = 0

    for p in files:
        hdr = read_header(p)
        meta = hdr.pop("__metadata__", {}) or {}
        for name, info in hdr.items():
            dt = info["dtype"]
            nbytes = info["data_offsets"][1] - info["data_offsets"][0]
            cat = classify(name)
            per_cat_bytes[cat] += nbytes
            per_cat_count[cat] += 1
            per_cat_dtype[cat][dt] += 1
            all_shapes[name] = (info["shape"], dt)
            total += nbytes

    MiB = 1 << 20
    print(f"files                {len(files)}")
    print(f"tensors              {sum(per_cat_count.values())}")
    print(f"payload              {total} B = {total/MiB:.1f} MiB = {total/(1<<30):.2f} GiB")
    print()
    print(f"{'category':18s} {'tensors':>8s} {'GiB':>9s}  dtypes")
    for cat, nb in sorted(per_cat_bytes.items(), key=lambda kv: -kv[1]):
        dts = ",".join(f"{d}:{c}" for d, c in per_cat_dtype[cat].most_common())
        print(f"{cat:18s} {per_cat_count[cat]:>8d} {nb/(1<<30):>9.2f}  {dts}")

    cfgp = ROOT / "config.json"
    if cfgp.exists():
        t = json.load(cfgp.open())["text_config"]
        print("\n=== geometry cross-check against config.json ===")
        checks = [
            ("routed expert weight", "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
             [t["moe_intermediate_size"], t["hidden_size"]], "BF16 or F8_E4M3"),
            ("routed expert down", "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
             [t["hidden_size"], t["moe_intermediate_size"]], "BF16 or F8_E4M3"),
            ("shared gate_proj", "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
             [t["shared_expert_intermediate_size"], t["hidden_size"]], "BF16"),
            ("qsa q_proj", "model.language_model.layers.3.self_attn.q_proj.weight",
             [t["num_attention_heads"] * t["head_dim"], t["hidden_size"]], "BF16"),
            ("qsa kv_proj", "model.language_model.layers.3.self_attn.k_proj.weight",
             [t["num_key_value_heads"] * t["head_dim"], t["hidden_size"]], "BF16"),
            ("gdn qkv", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
             None, "BF16"),
            ("lm_head", "lm_head.weight", [t["vocab_size"], t["hidden_size"]], "BF16"),
        ]
        for label, name, want, _dt in checks:
            if name not in all_shapes:
                cand = [k for k in all_shapes if label.split()[0] in k]
                print(f"  {label:22s} NOT FOUND  (candidates: {cand[:3]})")
                continue
            got, dt = all_shapes[name]
            ok = "OK " if want is None or list(got) == list(want) else "MISMATCH"
            print(f"  {label:22s} {ok} shape={got} dtype={dt} want={want}")

        print("\n=== expert tensor inventory (first expert of each layer, tensors only) ===")
        sample = [k for k in all_shapes if "experts.0." in k][:6]
        for k in sample:
            print(f"  {k:70s} {all_shapes[k]}")

        print("\n=== scale tensor naming (would confirm 128x128 block scaling) ===")
        scales = [k for k in all_shapes if "scale" in k.lower()][:12]
        for k in scales:
            print(f"  {k:70s} {all_shapes[k]}")
        if not scales:
            print("  no tensor with 'scale' in the name")

        print("\n=== ple tensors ===")
        ple = [k for k in all_shapes if classify(k) == "ple"]
        for k in ple[:12]:
            print(f"  {k:70s} {all_shapes[k]}")
        print(f"  ... total {len(ple)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
