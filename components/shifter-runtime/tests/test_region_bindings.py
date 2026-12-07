"""The region binding table: what a layer loop can reach, and what it cannot.

FUSE-01 adds the PLE and hyper-connection entries that Qwen4 needs. The interesting
properties are all about *absence* -- that Qwen3.5 still has nulls where it has no
such stage, and that the null is what TextRun can test rather than a bool flag that
could disagree with the pointer.
"""

from pathlib import Path
import shutil
import subprocess

import pytest

_REPO = Path(__file__).resolve().parents[3]
_RUNTIME = _REPO / "components" / "shifter-runtime"
_SRC = _RUNTIME / "src"
_BINDINGS = _SRC / "shifter" / "regions" / "shifter" / "qwen3_5" / "cuda" / "bindings.h"
_PLE = _SRC / "shifter" / "native" / "include" / "shifter_native" / "ops" / "ple.h"
_HC = _SRC / "shifter" / "native" / "include" / "shifter_native" / "ops" / "gated_residual.h"


def test_bindings_declare_the_two_new_stages():
    text = _BINDINGS.read_text()
    for member in ("ple_lookup", "ple_gate", "ple_conv", "hc_expand_norm",
                   "hc_grouped_norm", "hc_combine", "hc_final_mix"):
        assert member in text, f"{member} missing from RegionBindings"


def test_the_new_entries_default_to_null():
    """Null is the "this architecture has no such stage" signal TextRun tests.

    Defaulting them to a function would make Qwen3.5 run a PLE pass with no table and
    a hyper-connection pass with no weights, which produces plausible numbers from
    uninitialised memory rather than an error.
    """
    text = _BINDINGS.read_text()
    for member in ("ple_lookup", "ple_gate", "ple_conv", "hc_expand_norm",
                   "hc_grouped_norm", "hc_combine", "hc_final_mix"):
        line = next(l for l in text.splitlines() if member in l and "=" in l)
        assert "= nullptr" in line, f"{member} does not default to null: {line}"


def test_the_shared_eight_entries_are_unchanged():
    """Adding two stages must not repoint the ones Qwen3.5 depends on."""
    text = _BINDINGS.read_text()
    for entry in ("attention = &attention_projection", "dense = &dense_mlp",
                  "routed = &moe::execute", "gdn_control = &gdn_norm_control",
                  "gdn_prefill = &gdn_projection",
                  "gdn_update = &gdn_projection_update",
                  "gdn_record = &gdn_projection_record"):
        assert entry in text, f"{entry} was modified"


def test_the_final_mix_is_bound_by_named_type():
    """hc_mix is overloaded, so decltype on the address is ambiguous -- same as hc_combine."""
    text = _BINDINGS.read_text()
    assert "using HcFinalMix = void (*)" in text
    assert "HcFinalMix hc_final_mix = nullptr" in text
    assert "decltype(&ops::hc_mix)" not in text


def test_the_final_mix_has_two_overloads():
    """The final form takes HcFinalMixWeights; the ordinary one takes HcMixWeights."""
    hc = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" / "native"
          / "include" / "shifter_native" / "ops" / "gated_residual.h").read_text()
    assert hc.count("void hc_mix(") == 2
    assert "HcFinalMixWeights" in hc and "HcMixWeights" in hc


def test_ple_lookup_is_the_real_function_name():
    """The component id is `ple-lookup-v1`; the function is ngram_embedding_lookup.

    Binding the id would not compile, and binding a nearest-looking name would bind
    something that does not exist -- this asserts the header and the table agree.
    """
    ple = _PLE.read_text()
    bindings = _BINDINGS.read_text()
    assert "void ngram_embedding_lookup(" in ple
    assert "ngram_embedding_lookup" in bindings
    assert "&ops::ple_lookup" not in bindings, "ple_lookup is not a function"


def test_ple_kernels_exist_for_every_bound_entry():
    """Each bound PLE entry must name a declared op, not only a component id."""
    ple = _PLE.read_text()
    bindings = _BINDINGS.read_text()
    for function in ("ple_gate", "ple_conv_add_norm"):
        assert f"void {function}(" in ple, f"{function} not declared"
        assert f"&ops::{function}" in bindings, f"{function} not bound"


def test_hyper_connection_kernels_exist_for_every_bound_entry():
    hc = _HC.read_text()
    bindings = _BINDINGS.read_text()
    for function in ("hc_expand_norm", "hc_grouped_rmsnorm"):
        assert f"void {function}(" in hc
        assert f"&ops::{function}" in bindings


def test_hc_combine_names_its_type_rather_than_deducing_it():
    """hc_combine_norm is overloaded, so decltype on the address is ambiguous.

    The injection overload and the unit-weight overload have different arities, so
    `decltype(&ops::hc_combine_norm)` cannot resolve; naming the pointer type is the
    only form that compiles, and this keeps someone from "simplifying" it back.
    """
    text = _BINDINGS.read_text()
    assert "using HcCombineNorm = void (*)" in text
    assert "HcCombineNorm hc_combine = nullptr" in text
    assert "decltype(&ops::hc_combine_norm)" not in text
    hc = _HC.read_text()
    assert hc.count("void hc_combine_norm(") == 2, "expected exactly two overloads"


def test_bindings_still_compile(tmp_path, quant_cuda_include, native_lib_dir):
    """Translation-unit check: the header must survive a real compile.

    A decltype mistake or a missing include is a compile error, not a test failure,
    so the assertions above need this to be meaningful.
    """
    nvcc = Path(__import__("os").environ.get("CUDA_HOME", "/usr/local/cuda-13.0")) / "bin/nvcc"
    if not nvcc.exists():
        pytest.skip("nvcc not available")
    source = tmp_path / "check.cpp"
    source.write_text(
        '#include "shifter/regions/shifter/qwen3_5/cuda/bindings.h"\n'
        "int main() { return 0; }\n")
    result = subprocess.run(
        [str(nvcc), "-std=c++20", "-c", "-o", str(tmp_path / "check.o"),
         "-I" + str(_SRC), "-I" + str(_RUNTIME / "third_party"),
         quant_cuda_include, str(source)],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
