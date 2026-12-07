"""Opt-in SM75 check of native projections with the official Qwen4 expert artifact."""

import os
from pathlib import Path
import sys

import numpy as np
import pytest

from test_library_model_regions import probe, pytestmark, torch  # noqa: F401


@pytest.fixture(scope="module")
def audit():
    path = os.environ.get("SHIFTER_QWEN4_EXPERT_ARTIFACT")
    if not path:
        pytest.skip("set SHIFTER_QWEN4_EXPERT_ARTIFACT to a qwen4_expert_artifact.py output")
    tools = Path(__file__).resolve().parents[3] / "tools/quantization"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(tools))
        import qwen4_expert_artifact as converter
    return Path(path), converter


@pytest.mark.parametrize("codec", ["int8-channel-v1", "sq4-g8-a1s1-v1"])
@pytest.mark.parametrize("tokens", [1, 33])
def test_qwen4_expert_projections(probe, audit, codec, tokens):
    from shifter_quant import _binding

    path, converter = audit
    x = torch.randn((tokens, 2048), generator=torch.Generator().manual_seed(29)).bfloat16()
    projections = {}
    for name, shape in (("gate_proj", (512, 2048)), ("up_proj", (512, 2048)),
                        ("down_proj", (2048, 512))):
        spec = converter.TensorSpec(f"{name}.{codec}", shape, converter.CODECS[codec], converter.LAYOUT)
        raw = converter.read_back(path, spec.id)
        decoded = converter.decode_native(raw, spec, codec)
        w = torch.from_numpy(decoded.dequantize())
        runner = probe.Probe(str(_binding.lib._name), spec.format, raw, *shape, False, tokens)
        projections[name] = (runner, w)

    def project(name, x, phase):
        runner, _ = projections[name]
        words = runner.run(x.contiguous().view(torch.uint16).numpy(), phase, 0, False)
        return torch.from_numpy(words).view(torch.bfloat16)

    def reference(name, x):
        return (x.float() @ projections[name][1].T).bfloat16()

    def relative_error(a, b):
        a, b = a.float(), b.float()
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        assert b.norm() > 0
        return float((a - b).norm() / b.norm())

    def hidden(gate, up):
        return (torch.nn.functional.silu(gate.float()) * up.float()).bfloat16()

    expected = reference("down_proj", hidden(reference("gate_proj", x), reference("up_proj", x)))
    outputs = {}
    for phase in (16, 8):
        gate = project("gate_proj", x, phase)
        up = project("up_proj", x, phase)
        mid = hidden(gate, up)
        out = project("down_proj", mid, phase)
        errors = [relative_error(gate, reference("gate_proj", x)),
                  relative_error(up, reference("up_proj", x)),
                  relative_error(out, reference("down_proj", mid)), relative_error(out, expected)]
        print(f"{codec} T={tokens} A{phase} relative L2 (gate/up/down/chain): {errors}")
        assert max(errors) < (0.01 if phase == 16 else 0.035)
        outputs[phase] = out
    if tokens == 33:
        assert not np.array_equal(outputs[16].view(torch.uint16), outputs[8].view(torch.uint16))
