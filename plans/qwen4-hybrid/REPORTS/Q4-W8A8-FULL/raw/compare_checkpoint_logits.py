"""Compare five-token prefill and one decode step with saved FP32 scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare_full_logits import metrics, options, shifter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--scores", type=Path, default=Path("/tmp/q4-full-logits-dec8"))
    args = parser.parse_args()
    reference = [
        torch.load(args.scores / f"step-{step}.pt", map_location="cpu")
        .float().numpy().reshape(-1)
        for step in range(2)
    ]
    program = shifter._cuda.prepare_recipe(str(args.candidate), options([0, 1], 2048, 512))
    slot = -1
    try:
        slot = program.reserve()
        if slot < 0:
            raise RuntimeError("failed to reserve state")
        prefill = program.execute([16, 478, 220, 16, 283], list(range(5)), slot, [4])[0]
        decode = program.execute([220], [5], slot, [0])[0]
        result = {
            "candidate": str(args.candidate),
            "reference": str(args.scores),
            "prefill_tokens": [16, 478, 220, 16, 283],
            "decode_input": 220,
            "prefill": metrics(reference[0], np.asarray(prefill).reshape(-1)),
            "decode": metrics(reference[1], np.asarray(decode).reshape(-1)),
        }
        print(json.dumps(result, sort_keys=True), flush=True)
    finally:
        if slot >= 0:
            program.release(slot)
        program.close()


if __name__ == "__main__":
    main()
