"""CPU differential for Qwen4 raw-key compression and retained tails."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import sysconfig

import numpy as np
import pytest

torch = pytest.importorskip("torch")
official = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

HEAD_DIM = 128
ROTARY_DIM = 64
GROUP_SIZE = 4
TAIL_SLOTS = GROUP_SIZE - 1
MROPE_SECTION = [11, 11, 10]
THETA = 1.0e7
_COMPONENT = Path(__file__).resolve().parents[1]
_REPO = _COMPONENT.parents[1]
_BUILD = _COMPONENT / "build-sm75/cuda"


def _feature_flags() -> list[str]:
    return [
        "-DSHIFTER_NATIVE_HAS_E0M3=0",
        "-DSHIFTER_NATIVE_HAS_FP8_MMA=0",
        "-DSHIFTER_NATIVE_HAS_PROGRAMMATIC_DEPENDENT_LAUNCH=0",
        "-DSHIFTER_NATIVE_HAS_SM75_CUTLASS=1",
        "-DSHIFTER_NATIVE_HAS_TMA=0",
        "-DSHQ_CUDA_ENABLE_E0M3=0",
        "-DSHQ_CUDA_ENABLE_FP8_MMA=0",
    ]


def _rotation_offset(
    component: int, rotary_index: int, slot: int, batch_index: int
) -> int:
    return component + 2 * (
        rotary_index + ROTARY_DIM * (slot + TAIL_SLOTS * batch_index)
    )


def _current_rotation_offset(
    component: int, rotary_index: int, token: int, width: int,
    batch_index: int
) -> int:
    return component + 2 * (
        rotary_index + ROTARY_DIM * (token + width * batch_index)
    )


def _ranges_overlap(
    first_begin: int, first_end: int,
    second_begin: int, second_end: int
) -> bool:
    return first_begin < second_end and second_begin < first_end


def _layout_reference(
    batch_count: int
) -> tuple[list[int], int]:
    locations = [
        _rotation_offset(component, rotary_index, slot, batch_index)
        for batch_index in range(batch_count)
        for component in range(2)
        for slot in range(TAIL_SLOTS)
        for rotary_index in range(ROTARY_DIM)
    ]
    return locations, 2 * ROTARY_DIM * TAIL_SLOTS * batch_count


@pytest.mark.parametrize("batch_count", [1, 2, 3, 5])
def test_native_rotation_layout_is_one_hot_and_bijective(batch_count: int):
    locations, capacity = _layout_reference(batch_count)
    assert len(locations) == capacity
    assert set(locations) == set(range(capacity))
    for cosine in range(0, capacity, 2):
        assert _rotation_offset(0, cosine // 2, 0, 0) == cosine
        assert _rotation_offset(1, cosine // 2, 0, 0) == cosine + 1


@pytest.mark.parametrize(
    ("read", "write", "expected"),
    [
        ((100, 164), (164, 228), False),
        ((100, 164), (163, 227), True),
        ((100, 164), (100, 164), True),
        ((100, 164), (165, 180), False),
    ],
)
def test_sparse_ranges_are_checked_individually(
    read: tuple[int, int], write: tuple[int, int], expected: bool
) -> None:
    assert _ranges_overlap(*read, *write) is expected


@pytest.fixture(scope="module")
def native_probe(tmp_path_factory, native_lib_dir):
    pytest.importorskip("pybind11")
    cuda_home = Path("/usr/local/cuda-13.0")
    build = tmp_path_factory.mktemp("indexer-tail")
    includes = subprocess.check_output(
        [sysconfig.get_config_var("PYTHON"), "-m", "pybind11", "--includes"],
        text=True,
    ).split()
    output = build / (
        "_indexer_tail_probe" + sysconfig.get_config_var("EXT_SUFFIX")
    )
    kernel_object = build / "indexer_tail.o"
    compile_flags = [
        "-forward-unknown-to-host-compiler",
        "-Dshifter_native_ops_EXPORTS",
        *_feature_flags(),
        f"--options-file={_BUILD / 'kernels/CMakeFiles/shifter_native_ops.dir/includes_CUDA.rsp'}",
        "-O3",
        "-DNDEBUG",
        "-std=c++20",
        "--generate-code=arch=compute_75,code=[sm_75]",
        "-Xcompiler=-fPIC",
        "-lineinfo",
        "-x",
        "cu",
        "-rdc=true",
    ]
    kernel = [
        str(cuda_home / "bin/nvcc"),
        *compile_flags,
        "-c",
        str(_COMPONENT / "src/shifter/kernels/cuda/softmax_attention/indexer/indexer_tail.cu"),
        "-o",
        str(kernel_object),
    ]
    probe = [
        str(cuda_home / "bin/nvcc"),
        "-O3",
        "-DNDEBUG",
        "-std=c++20",
        "-shared",
        "-Xcompiler=-fPIC",
        "-lineinfo",
        "--generate-code=arch=compute_75,code=[sm_75]",
        f"-I{_REPO / 'components/shifter-runtime/src'}",
        *_feature_flags(),
        *includes,
        str(_COMPONENT / "tests/native/indexer_tail_probe.cu"),
        str(kernel_object),
        f"-L{native_lib_dir}",
        "-lshifter_native_core",
        "-lcudadevrt",
        "-lcudart",
        f"-Xlinker=-rpath,{native_lib_dir}",
        "-o",
        str(output),
    ]
    try:
        subprocess.run(kernel, check=True, capture_output=True, text=True)
        subprocess.run(probe, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        pytest.fail(error.stderr)
    spec = importlib.util.spec_from_file_location(
        "_indexer_tail_probe", output
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pair_axes() -> torch.Tensor:
    pair = torch.arange(ROTARY_DIM // 2)
    return torch.where(
        (pair % 3 == 1) & (pair < 3 * MROPE_SECTION[1]),
        torch.ones_like(pair),
        torch.where(
            (pair % 3 == 2) & (pair < 3 * MROPE_SECTION[2]),
            torch.full_like(pair, 2),
            torch.zeros_like(pair),
        ),
    )


def _sincos(positions: torch.Tensor) -> torch.Tensor:
    """BF16 [B,2,W,R] cos/sin from I32 [3,W,B] positions."""
    pair = torch.arange(ROTARY_DIM // 2, dtype=torch.float32)
    frequency = THETA ** (-2.0 * pair / ROTARY_DIM)
    width = positions.shape[1]
    batch = positions.shape[2]
    angle = torch.empty(batch, width, ROTARY_DIM // 2, dtype=torch.float32)
    for batch_index in range(batch):
        for token in range(width):
            axis_values = positions[:, token, batch_index].float()
            angle[batch_index, token] = (
                axis_values[_pair_axes()] * frequency
            )
    cosine = torch.cat((angle.cos(), angle.cos()), dim=-1).to(torch.bfloat16)
    sine = torch.cat((angle.sin(), angle.sin()), dim=-1).to(torch.bfloat16)
    return torch.stack((cosine, sine), dim=1)


def _prior_sincos(
    positions: torch.Tensor,
    count: torch.Tensor,
    tail: torch.Tensor,
) -> torch.Tensor:
    """Produce valid [B,2,3,R] retained cos/sin for actual token positions."""
    current = _sincos(positions)
    rotation = torch.zeros(
        tail.shape[0], 2, TAIL_SLOTS, ROTARY_DIM, dtype=torch.bfloat16
    )
    width = positions.shape[1]
    for batch_index, carried in enumerate(count.tolist()):
        rotation[batch_index, :, :carried] = current[
            batch_index, :, width - carried:width
        ]
    return rotation


def _reference(
    raw: torch.Tensor,
    current: torch.Tensor,
    previous_tail: torch.Tensor,
    previous_rotation: torch.Tensor,
    previous_count: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, width, _ = raw.shape
    states = torch.cat(
        (
            raw.float(),
            current[:, 0].float(),
            current[:, 1].float(),
        ),
        dim=-1,
    )
    total = previous_count + width
    completed = total // GROUP_SIZE
    retained = total % GROUP_SIZE

    # The official helper expects a four-slot prior window. The native cache
    # stores only the three incomplete slots, and slots outside previous_count
    # are empty. Append an empty fourth slot for the helper's fixed-width window.
    prior_tail = previous_tail.clone()
    prior_rotation = previous_rotation.clone()
    for index, occupied in enumerate(previous_count.tolist()):
        prior_tail[index, occupied:] = 0
        prior_rotation[index, :, occupied:] = 0
    prior = torch.cat(
        (
            torch.cat(
                (
                    prior_tail.float(),
                    prior_rotation.permute(0, 2, 1, 3)
                    .reshape(batch, TAIL_SLOTS, 2 * ROTARY_DIM)
                    .float(),
                ),
                dim=-1,
            ),
            torch.zeros(
                batch, 1, HEAD_DIM + 2 * ROTARY_DIM, dtype=torch.float32
            ),
        ),
        dim=1,
    )
    mask = torch.cat(
        (
            previous_count[:, None],
            torch.arange(1, width + 1, dtype=torch.int32)[None, :].expand(
                batch, -1
            ) + previous_count[:, None],
        ),
        dim=1,
    )
    groups, next_tail = official.prepare_compression_groups(
        states, mask, GROUP_SIZE, tail=prior
    )

    norm = official.Qwen4MoeTextRMSNorm(HEAD_DIM).eval()
    with torch.no_grad():
        norm.weight.copy_(weight.float())
    key_groups, cosine_groups, sine_groups = groups.split(
        (HEAD_DIM, ROTARY_DIM, ROTARY_DIM), dim=-1
    )
    normalized = norm(key_groups.float().mean(dim=2).to(torch.bfloat16))
    rotated = official.apply_rotary_pos_emb(
        normalized.unsqueeze(2),
        cos=cosine_groups[:, :, 0],
        sin=sine_groups[:, :, 0],
        unsqueeze_dim=2,
    ).squeeze(2)

    capacity = (TAIL_SLOTS + width) // GROUP_SIZE
    keys = torch.zeros(batch, capacity, HEAD_DIM, dtype=torch.bfloat16)
    next_tails = []
    next_rotations = []
    for index in range(batch):
        keys[index, :int(completed[index])] = rotated[index, :int(completed[index])]
        occupied = int(retained[index])
        next_tails.append(next_tail[index, :occupied, :HEAD_DIM])
        tail_rotation = next_tail[index, :occupied, HEAD_DIM:].reshape(
            occupied, 2, ROTARY_DIM
        )
        next_rotations.append(tail_rotation.swapaxes(0, 1))

    padded_tails = torch.zeros_like(previous_tail)
    padded_rotations = torch.zeros_like(previous_rotation)
    for index, occupied in enumerate(retained.tolist()):
        padded_tails[index, :occupied] = next_tails[index]
        padded_rotations[index, :, :occupied] = next_rotations[index]
    return keys, padded_tails, padded_rotations, retained, current

def _inputs(
    counts: tuple[int, ...], width: int, seed: int, *, prior: bool = False
):
    generator = torch.Generator().manual_seed(seed)
    batch = len(counts)
    raw = (torch.randn(batch, width, HEAD_DIM, generator=generator) * 0.4).to(
        torch.bfloat16
    )
    base = torch.arange(width, dtype=torch.int32)
    positions = torch.stack(
        (base + 101, base * 3 + 211, base * 5 + 307), dim=-1
    ).permute(1, 0)
    positions = positions[:, :, None].expand(3, width, batch).clone()
    for batch_index in range(batch):
        positions[:, :, batch_index] += batch_index * 1_000
    previous_tail = torch.zeros(batch, TAIL_SLOTS, HEAD_DIM, dtype=torch.bfloat16)
    previous_rotation = torch.zeros(
        batch, 2, TAIL_SLOTS, ROTARY_DIM, dtype=torch.bfloat16
    )
    if prior:
        carried = tuple(
            min(count, width)
            for count in counts
        )
        carried_tensor = torch.tensor(carried, dtype=torch.int32)
        for batch_index, occupied in enumerate(carried):
            if occupied:
                previous_tail[batch_index, :occupied] = raw[
                    batch_index, width - occupied:width
                ]
        previous_rotation.copy_(
            _prior_sincos(positions, carried_tensor, previous_tail)
        )
    weight = (torch.randn(HEAD_DIM, generator=generator) * 0.08).to(torch.bfloat16)
    return raw, positions, previous_tail, previous_rotation, weight


def _native_pack_words(
    value_shape: tuple[int, ...],
    words: np.ndarray,
    native_shape: tuple[int, ...],
    address: callable,
    dtype: np.dtype,
) -> np.ndarray:
    """Place C-ordered logical words at native axis0-fastest addresses."""
    packed = np.empty(int(np.prod(native_shape)), dtype=dtype)
    for logical_index in np.ndindex(value_shape):
        packed[address(logical_index)] = words[
            np.ravel_multi_index(logical_index, value_shape)
        ]
    return packed.reshape(native_shape)


def _native_pack_bf16(
    value: torch.Tensor,
    native_shape: tuple[int, ...],
    address: callable,
) -> np.ndarray:
    words = np.ascontiguousarray(
        value.contiguous().view(torch.uint16).numpy()
    ).reshape(-1)
    return _native_pack_words(
        tuple(value.shape), words, native_shape, address, np.uint16
    )


def _native_pack_i32(
    value: torch.Tensor,
    native_shape: tuple[int, ...],
    address: callable,
) -> np.ndarray:
    words = np.ascontiguousarray(value.contiguous().numpy()).reshape(-1)
    return _native_pack_words(
        tuple(value.shape), words, native_shape, address, np.int32
    )


def _native_unpack_words(
    value: np.ndarray, logical_shape: tuple[int, ...],
    address: callable,
) -> np.ndarray:
    """Read C-ordered native words into C-ordered logical words."""
    native_words = np.ascontiguousarray(value).reshape(-1)
    logical_words = np.empty(int(np.prod(logical_shape)), dtype=value.dtype)
    for logical_index in np.ndindex(logical_shape):
        logical_words[np.ravel_multi_index(logical_index, logical_shape)] = (
            native_words[address(logical_index)]
        )
    return logical_words.reshape(logical_shape)


def _native_unpack_bf16(
    value: np.ndarray, logical_shape: tuple[int, ...],
    address: callable,
) -> torch.Tensor:
    logical_words = _native_unpack_words(value, logical_shape, address)
    return torch.from_numpy(logical_words.reshape(logical_shape)).view(
        torch.bfloat16
    )


def _native_unpack_i32(
    value: np.ndarray, logical_shape: tuple[int, ...],
    address: callable,
) -> torch.Tensor:
    return torch.from_numpy(
        _native_unpack_words(value, logical_shape, address)
    )


def _native_step(
    probe,
    raw: torch.Tensor,
    current: torch.Tensor,
    tail: torch.Tensor,
    rotation: torch.Tensor,
    count: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    raw_address = lambda index: (
        index[2] + 128 * (index[1] + raw.shape[1] * index[0])
    )
    tail_address = lambda index: (
        index[2] + 128 * (index[1] + TAIL_SLOTS * index[0])
    )
    def rotation_address(index):
        batch_index, component, slot, rotary_index = index
        return component + 2 * (
            rotary_index + ROTARY_DIM * (
                slot + TAIL_SLOTS * batch_index
            )
        )
    raw_words = _native_pack_bf16(
        raw,
        (HEAD_DIM, raw.shape[1], raw.shape[0]),
        raw_address,
    )
    tail_words = _native_pack_bf16(
        tail,
        (HEAD_DIM, TAIL_SLOTS, tail.shape[0]),
        tail_address,
    )
    rotation_words = _native_pack_bf16(
        rotation,
        (2, ROTARY_DIM, TAIL_SLOTS, raw.shape[0]),
        rotation_address,
    )
    current_rotation_address = lambda index: (
        _current_rotation_offset(
            index[1], index[3], index[2], raw.shape[1], index[0]
        )
    )
    current_rotation_words = _native_pack_bf16(
        current,
        (2, ROTARY_DIM, raw.shape[1], raw.shape[0]),
        current_rotation_address,
    )
    result = probe.run(
        raw_words,
        current_rotation_words,
        tail_words,
        rotation_words,
        count.contiguous().numpy(),
        weight.contiguous().view(torch.uint16).numpy(),
    )
    key_address = lambda index: (
        index[2] + 128 * (
            index[1] + result["keys"].shape[1] * index[0]
        )
    )
    keys = _native_unpack_bf16(
        result["keys"],
        (raw.shape[0], result["keys"].shape[1], HEAD_DIM),
        key_address,
    )
    next_tail = _native_unpack_bf16(
        result["tail"], tail.shape, tail_address
    )
    next_rotation = _native_unpack_bf16(
        result["rotation"], rotation.shape, rotation_address
    )
    next_count = _native_unpack_i32(
        result["count"],
        (raw.shape[0],),
        lambda index: index[0],
    )
    snapshots = {
        "raw": (
            _native_unpack_bf16(result["input_raw"], raw.shape, raw_address),
            raw,
        ),
        "current_rotation": (
            _native_unpack_bf16(
                result["input_current_rotation"],
                current.shape,
                current_rotation_address,
            ),
            current,
        ),
        "tail": (
            _native_unpack_bf16(
                result["input_tail"], tail.shape, tail_address
            ),
            tail,
        ),
        "rotation": (
            _native_unpack_bf16(
                result["input_rotation"], rotation.shape, rotation_address
            ),
            rotation,
        ),
        "count": (
            _native_unpack_i32(
                result["input_count"],
                count.shape,
                lambda index: index[0],
            ),
            count,
        ),
        "weight": (
            _native_unpack_bf16(
                result["input_weight"], weight.shape, lambda index: index[0]
            ),
            weight,
        ),
    }
    for name, (actual, expected) in snapshots.items():
        if not torch.equal(actual, expected):
            misplaced = torch.nonzero(actual != expected, as_tuple=False)
            print(f"native {name} differs at {misplaced[:8].tolist()}")
            assert False, f"native mutated input {name}"
    return keys, next_tail, next_rotation, next_count


def test_native_address_layout_round_trip():
    raw, positions, tail, rotation, _ = _inputs((0, 1, 3), 5, 9050, prior=True)
    current = _sincos(positions)
    raw_address = lambda index: (
        index[2] + HEAD_DIM * (index[1] + raw.shape[1] * index[0])
    )
    tail_address = lambda index: (
        index[2] + HEAD_DIM * (index[1] + TAIL_SLOTS * index[0])
    )

    def rotation_address(index):
        batch_index, component, slot, rotary_index = index
        return component + 2 * (
            rotary_index + ROTARY_DIM * (
                slot + TAIL_SLOTS * batch_index
            )
        )

    current_rotation_address = lambda index: (
        index[1] + 2 * (
            index[3] + ROTARY_DIM * (
                index[2] + current.shape[2] * index[0]
            )
        )
    )
    cases = (
        (
            raw,
            (HEAD_DIM, raw.shape[1], raw.shape[2]),
            raw_address,
            _native_pack_bf16,
            _native_unpack_bf16,
        ),
        (
            tail,
            (HEAD_DIM, TAIL_SLOTS, tail.shape[0]),
            tail_address,
            _native_pack_bf16,
            _native_unpack_bf16,
        ),
        (
            rotation,
            (2, ROTARY_DIM, TAIL_SLOTS, rotation.shape[0]),
            rotation_address,
            _native_pack_bf16,
            _native_unpack_bf16,
        ),
    )
    for value, native_shape, address, pack, unpack in cases:
        packed = pack(value, native_shape, address)
        round_trip = unpack(packed, tuple(value.shape), address)
        assert torch.equal(round_trip, value)
    packed = _native_pack_bf16(
        current,
        (2, ROTARY_DIM, current.shape[2], current.shape[0]),
        current_rotation_address,
    )
    assert torch.equal(
        _native_unpack_bf16(packed, tuple(current.shape), current_rotation_address),
        current,
    )


def _assert_native_reference(
    actual: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
) -> None:
    actual_keys, actual_tail, actual_rotation, actual_count = actual
    expected_keys, expected_tail, expected_rotation, expected_count, _ = expected
    assert torch.equal(actual_count, expected_count)
    assert torch.equal(actual_tail, expected_tail)
    if not torch.equal(actual_rotation, expected_rotation):
        rotation_difference = (
            actual_rotation.float() - expected_rotation.float()
        ).abs()
        max_rotation_value, max_flat = rotation_difference.reshape(-1).max(0)
        max_rotation_index = tuple(
            int(value)
            for value in torch.unravel_index(
                max_flat, rotation_difference.shape
            )
        )
        actual_rotation_value = float(actual_rotation[max_rotation_index])
        expected_rotation_value = float(expected_rotation[max_rotation_index])
        print(
            "native rotation differs\n"
            f"max_abs={float(max_rotation_value):.9g} "
            f"at {max_rotation_index}\n"
            f"actual={actual_rotation_value:.9g} "
            f"expected={expected_rotation_value:.9g}\n"
            f"mismatches={int((actual_rotation != expected_rotation).sum())}"
        )
        for mismatch in torch.nonzero(
            actual_rotation != expected_rotation, as_tuple=False
        ).tolist():
            index = tuple(mismatch)
            actual_bits = int(actual_rotation[index].view(torch.uint16))
            expected_bits = int(expected_rotation[index].view(torch.uint16))
            print(
                f"  {index}: actual={float(actual_rotation[index]):.9g} "
                f"0x{actual_bits:04x}, "
                f"expected={float(expected_rotation[index]):.9g} "
                f"0x{expected_bits:04x}"
            )
        assert torch.equal(
            actual_rotation,
            expected_rotation,
        ), (
            "native rotation differs from reference\n"
            f"max_abs={float(max_rotation_value):.9g} "
            f"at {max_rotation_index}\n"
            f"actual={actual_rotation_value:.9g} "
            f"expected={expected_rotation_value:.9g}"
        )
    actual_float = actual_keys.float()
    expected_float = expected_keys.float()
    difference = (actual_float - expected_float).abs()
    if difference.numel():
        max_abs_value, max_abs_flat = difference.reshape(-1).max(0)
        max_abs_index = tuple(
            int(value)
            for value in torch.unravel_index(max_abs_flat, difference.shape)
        )
        relative = difference / expected_float.abs().clamp_min(1.0e-30)
        max_rel_value, max_rel_flat = relative.reshape(-1).max(0)
        max_rel_index = tuple(
            int(value)
            for value in torch.unravel_index(max_rel_flat, relative.shape)
        )
        actual_value = float(actual_float[max_abs_index])
        expected_value = float(expected_float[max_abs_index])
        nearby = float(torch.nextafter(
            actual_keys[max_abs_index],
            torch.tensor(
                expected_value,
                dtype=torch.bfloat16,
            ),
        )) - actual_value
    else:
        max_abs_value = max_rel_value = difference.new_tensor(0.0)
        max_abs_index = max_rel_index = ()
        actual_value = expected_value = nearby = 0.0
    print(
        "native keys max_abs="
        f"{float(max_abs_value):.9g} at {max_abs_index}, "
        f"max_rel={float(max_rel_value):.9g} at {max_rel_index}, "
        f"actual={actual_value:.9g}, expected={expected_value:.9g}, "
        f"bf16_neighbor={nearby:.9g}, "
        f"ulp={float(max_abs_value / abs(nearby)) if nearby else 0.0:.9g}"
    )
    torch.testing.assert_close(
        actual_keys.float(),
        expected_keys.float(),
        rtol=0.02,
        atol=0.015,
        msg=lambda message: (
            f"{message}\nmax_abs={float(max_abs_value):.9g} "
            f"at {max_abs_index}\n"
            f"max_rel={float(max_rel_value):.9g} at {max_rel_index}\n"
            f"actual={actual_value:.9g} expected={expected_value:.9g} "
            f"bf16_step={nearby:.9g}\n"
            f"actual_nonzero={torch.count_nonzero(actual_keys).item()} "
            f"expected_nonzero={torch.count_nonzero(expected_keys).item()}"
        ),
    )


def test_native_indexer_tail_count0_b1_w4(native_probe):
    raw, positions, tail, rotation, weight = _inputs(
        (0,), 4, 9100, prior=True
    )
    positions.zero_()
    current = _sincos(positions)
    count = torch.tensor([0], dtype=torch.int32)
    expected = _reference(raw, current, tail, rotation, count, weight)
    actual = _native_step(
        native_probe, raw, current, tail, rotation, count, weight
    )
    _assert_native_reference(actual, expected)


def test_native_indexer_tail_cross_chunk_b1(native_probe):
    raw, positions, tail, rotation, weight = _inputs(
        (0,), 9, 9200
    )
    count = torch.tensor([0], dtype=torch.int32)
    begin = 0
    seen_keys = []
    for end in (1, 4, 9):
        width = end - begin
        old_count = int(count[0])
        current = _sincos(positions[:, begin:end])
        expected = _reference(
            raw[:, begin:end],
            current,
            tail,
            rotation,
            count,
            weight,
        )
        keys, tail, rotation, count = _native_step(
            native_probe,
            raw[:, begin:end],
            current,
            tail,
            rotation,
            count,
            weight,
        )
        _assert_native_reference(
            (keys, tail, rotation, count), expected
        )
        completed = (old_count + width) // GROUP_SIZE
        seen_keys.append(keys[0, :completed])
        begin = end

    current = _sincos(positions)
    full = _reference(
        raw,
        current,
        torch.zeros(1, TAIL_SLOTS, HEAD_DIM, dtype=torch.bfloat16),
        torch.zeros(1, 2, TAIL_SLOTS, ROTARY_DIM, dtype=torch.bfloat16),
        torch.tensor([0], dtype=torch.int32),
        weight,
    )
    combined = torch.cat(seen_keys, dim=0)
    completed = raw.shape[1] // GROUP_SIZE
    assert combined.shape[0] == completed
    torch.testing.assert_close(
        combined.float(),
        full[0][0, :completed].float(),
        rtol=0.02,
        atol=0.015,
    )


@pytest.mark.parametrize(
    "counts",
    [(0, 2), (3, 1)],
)
def test_native_indexer_tail_b2_mixed_counts(native_probe, counts):
    raw, positions, tail, rotation, weight = _inputs(
        counts, 5, 9300 + sum(counts), prior=True
    )
    count = torch.tensor(counts, dtype=torch.int32)
    current = _sincos(positions)
    expected = _reference(raw, current, tail, rotation, count, weight)
    actual = _native_step(
        native_probe, raw, current, tail, rotation, count, weight
    )
    _assert_native_reference(actual, expected)


def test_native_rotation_reads_interleaved_batch_slots(native_probe):
    counts = (1, 3)
    raw, positions, tail, rotation, weight = _inputs(
        counts, 4, 9400, prior=True
    )
    count = torch.tensor(counts, dtype=torch.int32)
    current = _sincos(positions)
    expected = _reference(raw, current, tail, rotation, count, weight)
    actual = _native_step(
        native_probe, raw, current, tail, rotation, count, weight
    )
    _assert_native_reference(actual, expected)
    _, actual_tail, actual_rotation, actual_count = actual
    for batch_index, carried in enumerate(counts):
        first = ((carried + 4) // GROUP_SIZE) * GROUP_SIZE
        for slot in range(int(actual_count[batch_index])):
            source = first + slot
            if source < carried:
                assert torch.equal(
                    actual_rotation[batch_index, :, slot],
                    rotation[batch_index, :, source],
                )
                assert torch.equal(
                    actual_tail[batch_index, slot],
                    tail[batch_index, source],
                )


@pytest.mark.parametrize("counts", [(0, 1, 2, 3), (3, 0, 2, 1)])
@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 7, 9])
def test_groups_tail_count_and_source_immutability(
    counts: tuple[int, ...], width: int
):
    raw, positions, tail, rotation, weight = _inputs(
        counts, width, 7000 + width, prior=True
    )
    counts_tensor = torch.tensor(counts, dtype=torch.int32)
    source_snapshot = tuple(value.clone() for value in (raw, positions, tail, rotation))
    current = _sincos(positions)
    keys, new_tail, new_rotation, _, _ = _reference(
        raw, current, tail, rotation, counts_tensor, weight
    )
    for index, carried in enumerate(counts):
        completed = (carried + width) // GROUP_SIZE
        first_retained = completed * GROUP_SIZE
        assert torch.count_nonzero(keys[index, completed:]) == 0
        expected_count = (carried + width) % GROUP_SIZE
        assert torch.count_nonzero(new_tail[index, expected_count:]) == 0
        assert torch.count_nonzero(
            new_rotation[index, :, expected_count:]
        ) == 0
        for slot in range(expected_count):
            source = first_retained + slot
            if source < carried:
                expected_key = tail[index, source]
                expected_cosine = rotation[index, 0, source]
                expected_sine = rotation[index, 1, source]
            else:
                expected_key = raw[index, source - carried]
                expected_cosine = current[index, 0, source - carried]
                expected_sine = current[index, 1, source - carried]
            assert torch.equal(new_tail[index, slot], expected_key)
            assert torch.equal(new_rotation[index, 0, slot], expected_cosine)
            assert torch.equal(new_rotation[index, 1, slot], expected_sine)
    for actual, snapshot in zip((raw, positions, tail, rotation), source_snapshot):
        assert torch.equal(actual, snapshot)


def test_cross_chunk_retains_exact_bf16_rotation():
    raw, positions, _, _, weight = _inputs((0,), 13, 8000)
    zero_tail = torch.zeros(1, TAIL_SLOTS, HEAD_DIM, dtype=torch.bfloat16)
    zero_rotation = torch.zeros(
        1, 2, TAIL_SLOTS, ROTARY_DIM, dtype=torch.bfloat16
    )
    current = _sincos(positions)
    full_keys, _, _, _, _ = _reference(
        raw,
        current,
        zero_tail,
        zero_rotation,
        torch.tensor([0], dtype=torch.int32),
        weight,
    )

    tail, rotation = zero_tail, zero_rotation
    count = torch.tensor([0], dtype=torch.int32)
    chunks = []
    begin = 0
    for end in (1, 4, 9, 13):
        old_count = int(count[0])
        width = end - begin
        current = _sincos(positions[:, begin:end])
        keys, tail, rotation, count, _ = _reference(
            raw[:, begin:end],
            current,
            tail,
            rotation,
            count,
            weight,
        )
        completed = (old_count + width) // GROUP_SIZE
        chunks.append(keys[0, :completed].clone())
        begin = end
    combined = torch.cat(
        [chunk for chunk in chunks if chunk.shape[0] > 0], dim=0
    )
    assert torch.equal(combined, full_keys[0, : combined.shape[0]])
