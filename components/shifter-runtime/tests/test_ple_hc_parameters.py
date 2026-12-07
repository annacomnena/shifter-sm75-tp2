"""The PLE and hyper-connection parameter shapes, derived and then checked.

Every number here was cross-checked against the checkpoint's own tensors after the
shape was read out of the modeling code, because the two disagreements I found while
doing it were both my arithmetic rather than the checkpoint's.
"""

import json
import struct
from pathlib import Path
import re
import subprocess

import pytest

_REPO = Path(__file__).resolve().parents[3]
_MODEL = _REPO / "models" / "Qwen4-35B-A3B-FP8"
_INDEX = _MODEL / "model.safetensors.index.json"
_CONFIG = _MODEL / "config.json"
_PARAMS = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" / "recipes"
           / "shifter" / "qwen3_5" / "native" / "execution" / "parameters.h")
_SRC = _REPO / "components" / "shifter-runtime" / "src"

missing_model = pytest.mark.skipif(
    not _INDEX.exists() or not _CONFIG.exists(), reason="Qwen4 checkpoint not present")


def _text_config():
    return json.loads(_CONFIG.read_text())["text_config"]


def _weight_map():
    return json.loads(_INDEX.read_text())["weight_map"]


def _shape(weight_map, name):
    """Read one tensor's dtype and shape out of its shard header."""
    shard = _MODEL / weight_map[name]
    with shard.open("rb") as handle:
        header = struct.unpack("<Q", handle.read(8))[0]
        meta = json.loads(handle.read(header))
    return meta[name]["dtype"], meta[name]["shape"]


# --- arithmetic that the checkpoint can confirm ------------------------------


@missing_model
def test_hc_hidden_size_is_counted_not_assumed():
    """8192 is hc_count * hidden, and that is the width PLE's key_proj writes."""
    config = _text_config()
    hc_hidden = config["hc_count"] * config["hidden_size"]
    assert hc_hidden == 8192
    weight_map = _weight_map()
    _, shape = _shape(weight_map, "model.language_model.layers.1.ple.key_proj.weight")
    assert shape == [hc_hidden, config["ple_embed_dim"]]


@missing_model
def test_ple_key_proj_writes_four_streams_directly():
    """key_proj's output is hc_hidden, not hidden.

    This is what lets the hyper-connection consume PLE without re-expanding: the block
    already wrote four streams. Assuming `hidden` here would produce a key_proj one
    quarter the width and three missing norm groups.
    """
    config = _text_config()
    _, key = _shape(_weight_map(), "model.language_model.layers.1.ple.key_proj.weight")
    _, value = _shape(_weight_map(), "model.language_model.layers.1.ple.value_proj.weight")
    assert key[0] == config["hidden_size"] * config["hc_count"]
    assert value[0] == config["hidden_size"], "value_proj is one stream, unlike key"


@missing_model
def test_ngram_heads_and_head_dim_multiply_to_ple_embed_dim():
    """(ngram_size - 1) * heads_per_ngram = 16 heads, 16 * 128 = 2048."""
    config = _text_config()
    heads = (config["ngram_size"] - 1) * config["heads_per_ngram"]
    assert heads == 16
    assert config["ple_embed_dim"] // heads == 128
    assert heads * 128 == config["ple_embed_dim"]


@missing_model
def test_the_conv_is_depthwise_with_dilation_ngram_size():
    """groups == channels means each stream convolves independently."""
    config = _text_config()
    hc_hidden = config["hc_count"] * config["hidden_size"]
    _, conv = _shape(_weight_map(), "model.language_model.layers.1.ple.conv1d.weight")
    assert conv == [hc_hidden, 1, config["ple_conv_kernel_size"]]
    assert config["ple_conv_kernel_size"] == 4
    # Dilation is ngram_size, which is why the state length is (kernel-1)*dilation.
    assert (config["ple_conv_kernel_size"] - 1) * config["ngram_size"] == 9


@missing_model
def test_the_ple_layer_ids_are_one_indexed():
    """config says [2]; the checkpoint stores that layer as `layers.1`.

    The configuration's own validation says "one-indexed ids in [1, num_hidden_layers]",
    so reading [2] as a zero-based index would put PLE on the wrong layer and, worse,
    would pass every shape check because both layers have the same tensor names.
    """
    config = _text_config()
    ids = config["ple_layer_ids"]
    assert ids == [2], f"ple_layer_ids changed: {ids}"
    weight_map = _weight_map()
    stored = sorted({int(m.group(1)) for name in weight_map
                     if (m := re.search(r"layers\.(\d+)\.ple\.", name))})
    assert stored == [1]
    assert [index - 1 for index in ids] == stored


@missing_model
def test_ple_sits_on_a_linear_attention_layer():
    """The configuration refuses PLE on anything but linear_attention."""
    config = _text_config()
    layer_types = config["layer_types"]
    for index in config["ple_layer_ids"]:
        assert layer_types[index - 1] == "linear_attention", (
            f"PLE at one-indexed {index} is on "
            f"{layer_types[index - 1]}")


@missing_model
def test_hyper_connection_tensor_count_partitions_by_owner():
    """334 = 323 text + 11 MTP, and 323 = 320 layers + 3 top-level.

    The gap between 334 and the 323 the layer count predicts is the MTP block, which
    carries its own mixer and one layer of the same eight tensors. Counting it as part
    of the text stack would double-count it in a budget.
    """
    weight_map = _weight_map()
    names = [name for name in weight_map if "hyper_connection" in name]
    text_top = [n for n in names if n.startswith("model.language_model.hyper_connection_mixer")]
    text_layers = [n for n in names
                   if re.match(r"model\.language_model\.layers\.[0-9]+\.(attn|mlp)_hyper", n)]
    mtp = [n for n in names if n.startswith("mtp.")]
    assert len(names) == 334
    assert len(text_top) == 3
    assert len(text_layers) == 40 * 2 * 4 == 320
    assert len(mtp) == 11, "1 layer * 2 * 4 plus the MTP mixer's 3"
    assert len(text_top) + len(text_layers) + len(mtp) == len(names)


@missing_model
def test_the_top_level_mixer_has_no_block_injection():
    """There is no block to inject into at the top, so the tensor is absent."""
    names = [n for n in _weight_map() if n.startswith("model.language_model.hyper_connection_mixer")]
    members = {n.rsplit(".", 2)[-2] for n in names}
    assert "block_inject_weight" not in members, sorted(members)
    assert members == {"hc_norm", "input_mix_weight_down", "input_mix_weight_up"}


@missing_model
def test_the_hyper_connection_pair_is_a_low_rank_bottleneck():
    """down is [lowrank, hc_hidden] and up is [hc_hidden, lowrank], so it is a rank-256
    bottleneck over four streams rather than a dense 8192-wide mix."""
    config = _text_config()
    lowrank = config["hc_lowrank"]
    hc_hidden = config["hc_count"] * config["hidden_size"]
    weight_map = _weight_map()
    _, down = _shape(weight_map, "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight")
    _, up = _shape(weight_map, "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight")
    _, inject = _shape(weight_map, "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight")
    _, norm = _shape(weight_map, "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight")
    assert down == [lowrank, hc_hidden]
    assert up == [hc_hidden, lowrank]
    assert inject == [config["hc_count"], hc_hidden]
    assert norm == [hc_hidden]


@missing_model
def test_hyper_connection_parameters_per_set():
    """4,235,264 parameters per set, 80 sets, 0.63 GiB -- all three confirmed."""
    config = _text_config()
    lowrank = config["hc_lowrank"]
    hc_hidden = config["hc_count"] * config["hidden_size"]
    per_set = hc_hidden + 2 * lowrank * hc_hidden + config["hc_count"] * hc_hidden
    assert per_set == 4235264
    sets = 40 * 2
    assert per_set * sets == 338821120
    assert pytest.approx(0.63, abs=0.01) == per_set * sets * 2 / 2**30


@missing_model
def test_the_table_parameters_are_in_the_not_convert_list():
    """PLE's table is in modules_to_convert; the surrounding linears are excluded.

    Reading the format from an earlier note rather than from the checkpoint would have
    put the whole PLE block on one side of that boundary.
    """
    quant = json.loads(_CONFIG.read_text())["quantization_config"]
    convert = quant["modules_to_convert"]
    assert any("ple_embedding" in name for name in convert), convert
    excluded = quant["modules_to_not_convert"]
    assert any("ple.key_proj" in name for name in excluded), "key_proj is BF16"
    assert any("ple.conv1d" in name for name in excluded), "conv1d is BF16"


# --- the C++ side ------------------------------------------------------------


def test_parameters_declare_both_new_blocks():
    text = _PARAMS.read_text()
    for member in ("struct PleParameters", "struct HyperConnectionParameters",
                   "std::optional<PleParameters> ple",
                   "std::optional<HyperConnectionParameters> attn_hyper_connection",
                   "std::optional<HyperConnectionParameters> mlp_hyper_connection"):
        assert member in text, f"{member} missing"


def test_the_new_blocks_are_optional_so_qwen3_5_pays_nothing():
    """Qwen3.5 has neither, and an engaged optional would run a block with no weights."""
    text = _PARAMS.read_text()
    block = text[text.index("struct BlockParameters"):]
    block = block[:block.index("};")]
    for member in ("ple", "attn_hyper_connection", "mlp_hyper_connection"):
        line = next(l for l in block.splitlines() if member in l and "optional" in l)
        assert "std::optional<" in line
    # And the existing four stay non-optional, which is what keeps Qwen3.5 unchanged.
    for member in ("input_norm", "mixer", "ffn", "projection_prefetch"):
        assert re.search(rf"\b{member}\b", block)


_WEIGHTS = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" / "recipes"
            / "shifter" / "qwen3_5" / "native" / "weights.h")
_LOADER = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" / "recipes"
           / "shifter" / "qwen3_5" / "native" / "execution" / "parameters.cpp")


def test_block_weights_carry_the_new_sources():
    text = _WEIGHTS.read_text()
    block = text[text.index("struct BlockWeights"):]
    block = block[:block.index("};")]
    for member in ("ple", "attn_hyper_connection", "mlp_hyper_connection"):
        assert f"std::optional<" in block and member in block


def test_the_embedding_table_is_a_shard_vector_not_one_weight():
    """128 NF4 shards, and the shard range is chosen by ple_layer_index, not layer."""
    text = _WEIGHTS.read_text()
    assert "std::vector<WeightId> embedding_shards" in text


def test_block_inject_is_a_maybe_weight():
    """Absence is an unset WeightId, not a zero tensor: zero still contributes."""
    text = _WEIGHTS.read_text()
    assert "WeightId norm, input_mix_down, input_mix_up, block_inject" in text
    loader = _LOADER.read_text()
    assert "w.block_inject.index != std::numeric_limits<std::size_t>::max()" in loader


def test_the_loader_tests_absence_before_binding_block_inject():
    """Binding an unset WeightId would read index max() and abort."""
    loader = _LOADER.read_text()
    fn = loader[loader.index("HyperConnectionParameters hyper_connection("):]
    fn = fn[:fn.index("    PleParameters ple(")]
    assert "if (w.block_inject.index" in fn
    assert "out.block_inject = tensor(w.block_inject);" in fn


def test_the_loader_builds_ple_rows_from_the_weights():
    """projection_rows is derived, so it cannot disagree with the checkpoint."""
    loader = _LOADER.read_text()
    fn = loader[loader.index("PleParameters ple("):]
    fn = fn[:fn.index("BlockParameters block(")]
    assert "key.shape[0]" in fn and "value.shape[0]" in fn
    assert "out.projection_rows = {rows[0], rows[1], rows[0], rows[0]}" in fn


def test_the_loader_only_builds_blocks_the_checkpoint_declares():
    """Each new stage is behind an optional test, so Qwen3.5 builds none of them."""
    loader = _LOADER.read_text()
    block = loader[loader.index("BlockParameters block("):]
    block = block[:block.index("    ops::MoeExecutionHints prefetch(")]
    for guard in ("if (w.ple)", "if (w.attn_hyper_connection)",
                  "if (w.mlp_hyper_connection)"):
        assert guard in block, f"{guard} missing"


_CONFIG_CPP = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" / "recipes"
              / "shifter" / "qwen3_5" / "native" / "config.cpp")
_CONFIG_H = _CONFIG_CPP.with_suffix(".h")


def test_the_config_declares_both_optional_stages():
    text = _CONFIG_H.read_text()
    assert "struct PleConfig" in text
    assert "struct HyperConnectionConfig" in text
    block = text[text.index("struct TextConfig"):]
    block = block[:block.index("};")]
    assert "std::optional<PleConfig> ple" in block
    assert "std::optional<HyperConnectionConfig> hyper_connection" in block


def test_the_ple_ids_stay_one_indexed_in_the_parsed_config():
    """Converting here would put PLE on the wrong layer before anyone could notice."""
    header = _CONFIG_H.read_text()
    ple = header[header.index("struct PleConfig"):]
    ple = ple[:ple.index("};")]
    assert "layer_ids" in ple
    # The derived accessors are all arithmetic on the parsed fields, not stored values.
    assert "ngram_heads()" in ple and "(ngram_size - 1) * heads_per_ngram" in ple
    assert "head_dim()" in ple and "embed_dim / ngram_heads()" in ple
    assert "state_length()" in ple and "(conv_kernel - 1) * ngram_size" in ple


def test_the_parser_rejects_ple_off_a_linear_layer():
    """The checkpoint's own validator refuses this, so ours must too."""
    source = _CONFIG_CPP.read_text()
    assert "PLE is only supported on linear_attention layers" in source
    assert "out.layer_types.at(id - 1) != MixerKind::LinearAttention" in source


def test_the_parser_checks_the_one_indexed_range():
    source = _CONFIG_CPP.read_text()
    assert "ple_layer_ids must be one-indexed within the layer count" in source
    assert "id < 1 || id > out.num_hidden_layers" in source


def test_both_stages_are_guarded_on_presence():
    """Qwen3.5 has neither key; parsing a zero width would divide by zero later."""
    source = _CONFIG_CPP.read_text()
    assert 'if (value.contains("ple_layer_ids"))' in source
    assert 'if (value.contains("hc_count"))' in source


def test_the_derived_ple_geometry_matches_the_checkpoint():
    """heads 16, head_dim 128, state 9 -- all three from the parsed fields alone."""
    config = _text_config()
    heads = (config["ngram_size"] - 1) * config["heads_per_ngram"]
    assert heads == 16
    assert config["ple_embed_dim"] // heads == 128
    assert (config["ple_conv_kernel_size"] - 1) * config["ngram_size"] == 9


def test_the_parser_rejects_bad_geometry():
    source = _CONFIG_CPP.read_text()
    assert "ple_embed_dim must divide by the n-gram head count" in source
    assert "PLE geometry must be positive" in source
    assert "hc_count must be at least two" in source


_LOAD_TEXT = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" / "recipes"
             / "shifter" / "qwen3_5" / "native" / "load" / "text.cpp")


def test_ple_key_and_value_write_different_widths():
    """key_proj writes count*hidden and value_proj hidden: that asymmetry is the block."""
    text = _LOAD_TEXT.read_text()
    ple = text[text.index("PleWeights bind_ple("):]
    ple = ple[:ple.index("BlockWeights bind_block(")]
    assert '{streams, ple.embed_dim}' in ple
    assert '{hidden, ple.embed_dim}' in ple


def test_the_conv_is_bound_as_a_kernel_not_a_matrix():
    text = _LOAD_TEXT.read_text()
    ple = text[text.index("PleWeights bind_ple("):]
    ple = ple[:ple.index("BlockWeights bind_block(")]
    assert "{streams, 1, ple.conv_kernel}" in ple


def test_the_table_is_bound_once_per_shard():
    text = _LOAD_TEXT.read_text()
    ple = text[text.index("PleWeights bind_ple("):]
    ple = ple[:ple.index("BlockWeights bind_block(")]
    assert "shard_" in ple and "embedding_shards.push_back" in ple
    assert "inline constexpr std::uint32_t kPleEmbeddingShards = 128" in text


@missing_model
def test_the_bound_shard_count_matches_the_checkpoint():
    weight_map = _weight_map()
    shards = [n for n in weight_map if "ngram_embedding.shard_" in n]
    assert len(shards) == 128
    text = _LOAD_TEXT.read_text()
    assert "kPleEmbeddingShards = 128" in text


def test_the_injection_is_conditional_on_the_checkpoint():
    """The top-level mixer has no block_inject; binding a fourth tensor would fail."""
    text = _LOAD_TEXT.read_text()
    fn = text[text.index("HyperConnectionWeights bind_hyper_connection("):]
    fn = fn[:fn.index("PleWeights bind_ple(")]
    assert "if (injection) {" in fn
    assert "out.block_inject =" in fn


def test_layer_level_mixers_pass_injection_true():
    """bind_block binds both layer-level mixers, which do carry the injection."""
    text = _LOAD_TEXT.read_text()
    block = text[text.index("BlockWeights bind_block("):]
    block = block[:block.index("TextWeights bind_text(")]
    assert 'bind_hyper_connection(b, config, p + "attn_", true)' in block
    assert 'bind_hyper_connection(b, config, p + "mlp_", true)' in block


def test_the_ple_selection_is_the_single_one_indexed_conversion():
    """A second conversion site would let the two conventions drift apart."""
    text = _LOAD_TEXT.read_text()
    block = text[text.index("BlockWeights bind_block("):]
    block = block[:block.index("TextWeights bind_text(")]
    assert "if (id - 1 == layer_index)" in block
    assert block.count("- 1 ==") == 1, "more than one one-indexed conversion"


def test_the_layer_loop_passes_its_index():
    text = _LOAD_TEXT.read_text()
    assert 'config.layer_types[i], i))' in text


def test_the_mtp_block_passes_its_own_index():
    """Passing the text index would bind the wrong table range on a speculative layer."""
    mtp = _LOAD_TEXT.parent / "mtp.cpp"
    if not mtp.exists():
        pytest.skip("mtp bindings not present")
    assert "MixerKind::FullAttention, 0)" in mtp.read_text()


_TEXT_CPP = (_REPO / "components" / "shifter-runtime" / "src" / "shifter" / "recipes"
            / "shifter" / "qwen3_5" / "native" / "execution" / "text.cpp")


def test_a_hyper_connected_model_refuses_a_feature_sink():
    """Fail closed: the residual is hc_count * hidden, the sink was sized for hidden.

    Truncating, averaging the streams, and running an hc_mix are three different tensors
    and none is what a DFlash2 checkpoint would have trained against. There is no such
    checkpoint, so the width cannot be decided here.
    """
    text = _TEXT_CPP.read_text()
    assert "if (features_ && config.hyper_connection) {" in text
    assert "Main feature sink is unsupported on a hyper-connected model" in text
    assert "throw std::invalid_argument" in text


def test_the_refusal_names_the_reason_not_just_the_condition():
    """A bare "unsupported" would read as an unfinished feature rather than a decision."""
    text = _TEXT_CPP.read_text()
    message = text[text.index("Main feature sink is unsupported"):]
    message = message[:message.index(");")]
    for reason in ("hc_count times hidden_size", "no draft checkpoint"):
        assert reason in message, f"the message does not state {reason}"


def test_the_capture_path_is_guarded_too():
    """The constructor refuses the pair; this guards the arithmetic that would overrun."""
    text = _TEXT_CPP.read_text()
    capture = text[text.index("void TextRun::capture_features("):]
    capture = capture[:capture.index("void TextRun::finish(")]
    assert "config.text.hyper_connection" in capture
    assert "Main feature capture is unsupported on a hyper-connected model" in capture
    # And the refinement stays, so it is not only arithmetic after the fact.
    assert "if (!features_) return;" in capture


def test_the_guard_precedes_the_overrunning_stride():
    """`feature * residual_.ne[0]` is the guillotine; the check must come before it."""
    text = _TEXT_CPP.read_text()
    capture = text[text.index("void TextRun::capture_features("):]
    capture = capture[:capture.index("void TextRun::finish(")]
    guard = capture.index("Main feature capture is unsupported")
    # The slice offset is the first place the width becomes an index into the sink.
    stride = capture.index("features_->features.slice(")
    assert guard < stride, "the guard must precede the slice that would overrun"


def test_qwen3_5_still_accepts_a_feature_sink():
    """The guard is keyed on hyper_connection being present, and Qwen3.5 has none."""
    text = _TEXT_CPP.read_text()
    assert "config.hyper_connection" in text
    # The existing single-stream geometry check is untouched.
    assert "features->features.ne[0] !=" in text
    assert "* static_cast<std::int64_t>(features->layers.size())" in text


def test_the_text_parameters_carry_the_final_mixer():
    text = _PARAMS.read_text()
    block = text[text.index("struct TextParameters"):]
    block = block[:block.index("};")]
    assert "std::optional<HyperConnectionParameters> hyper_connection_mixer" in block
    # final_norm stays a plain tensor so Qwen3.5 is unchanged, but it is absent on Qwen4.
    assert "Tensor final_norm" in block


def test_the_norm_and_the_mixer_are_alternatives_not_a_sequence():
    """Qwen4 has neither final_norm nor model.norm; binding both would fail at load."""
    text = _LOAD_TEXT.read_text()
    fn = text[text.index("TextWeights bind_text("):]
    fn = fn[:fn.index("return out;")]
    assert "if (!config.hyper_connection)" in fn
    assert 'b.direct("text/final_norm"' in fn
    assert "if (config.hyper_connection)" in fn
    assert "bind_hyper_connection(b, config, \"text/\", false)" in fn


def test_the_final_mixer_binds_without_an_injection():
    """use_combine=False is the absence of the block being injected into."""
    text = _LOAD_TEXT.read_text()
    fn = text[text.index("TextWeights bind_text("):]
    fn = fn[:fn.index("return out;")]
    assert "false)" in fn, "the final mixer must not bind an injection"


@missing_model
def test_qwen4_has_no_final_norm_in_the_checkpoint():
    """The whole reason finish() differs: the tensors are not there."""
    weight_map = _weight_map()
    assert not [n for n in weight_map if "final_norm" in n], "a final norm appeared"
    # Text-side non-layer norms: exactly one, the top-level mixer's. The MTP block has
    # its own norms and is a separate stack, so it is excluded rather than folded in --
    # the same partition the hyper-connection tensor count needed.
    text_norms = [n for n in weight_map
                  if n.startswith("model.language_model.") and "norm" in n
                  and "layers" not in n]
    assert text_norms == ["model.language_model.hyper_connection_mixer.hc_norm.weight"], text_norms
    # The MTP block carries its own layer norms and indexer norms, so its count is not
    # the point here -- only that the text-side answer is one, and that no final norm
    # exists anywhere.
    assert [n for n in weight_map if n.startswith("mtp.") and "norm" in n]


@missing_model
def test_the_final_mixer_has_exactly_three_tensors():
    names = [n for n in _weight_map()
             if n.startswith("model.language_model.hyper_connection_mixer")]
    members = {n.rsplit(".", 2)[-2] for n in names}
    assert len(names) == 3
    assert members == {"hc_norm", "input_mix_weight_down", "input_mix_weight_up"}


@missing_model
def test_the_hyper_connection_parameter_count_includes_the_final_mixer():
    """343,023,616 for text: 80 layer sets plus the top-level three.

    FUSE-03 recorded 338,821,120 as "80 sets", which omits the top-level mixer's
    4,202,496 -- the same accounting mistake, one set short.
    """
    config = _text_config()
    lowrank, streams = config["hc_lowrank"], config["hc_count"] * config["hidden_size"]
    per_set = streams + 2 * lowrank * streams + config["hc_count"] * streams
    top = streams + 2 * lowrank * streams
    assert per_set == 4235264
    assert top == 4202496
    assert 80 * per_set + top == 343023616
    assert 80 * per_set == 338821120, "the number FUSE-03 quoted"


def test_parameters_still_compile(tmp_path, quant_cuda_include):
    """The header must survive a real compile: a missing include is not a test failure."""
    nvcc = Path("/usr/local/cuda-13.0/bin/nvcc")
    if not nvcc.exists():
        pytest.skip("nvcc not available")
    source = tmp_path / "check.cpp"
    source.write_text(
        '#include "shifter/recipes/shifter/qwen3_5/native/execution/parameters.h"\n'
        "int main() { return 0; }\n")
    result = subprocess.run(
        [str(nvcc), "-std=c++20", "-c", "-o", str(tmp_path / "check.o"),
         "-I" + str(_SRC),
         "-I" + str(_REPO / "components" / "shifter-runtime" / "third_party"),
         quant_cuda_include, str(source)],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
