"""Schema selection uses declared metadata, never matches inside weight bytes."""
import struct

import pytest

from shifter.weights.inspection import _artifact_schema, reader_for
from shifter.weights.shifter_gguf import SCHEMA


def text(value):
    raw = value.encode()
    return struct.pack('<Q', len(raw)) + raw


def envelope(fields):
    return struct.pack('<4sIQQ', b'GGUF', 3, 1, len(fields)) + b''.join(
        text(key) + struct.pack('<I', 8) + text(value) for key, value in fields
    )


def test_declared_schema_after_large_metadata_is_found(tmp_path):
    # Model descriptions may exceed a fixed sniffing window. Seeking over them
    # avoids copying that description into a second large sniffing buffer.
    path = tmp_path / 'model.gguf'
    path.write_bytes(envelope([('shifter.model', 'x' * (17 * 1024 * 1024)),
                               ('shifter.schema', SCHEMA)]) + b'weight payload')
    assert _artifact_schema(path) == SCHEMA


def test_payload_cannot_select_a_reader(tmp_path):
    path = tmp_path / 'model.gguf'
    path.write_bytes(envelope([('general.name', 'model')]) + SCHEMA.encode())
    with pytest.raises(ValueError, match='missing Shifter artifact schema'):
        reader_for(path)


def test_model_name_cannot_override_unknown_schema(tmp_path):
    path = tmp_path / 'model.gguf'
    path.write_bytes(envelope([('general.name', SCHEMA),
                               ('shifter.schema', 'unsupported-version')]))
    with pytest.raises(ValueError, match='unsupported Shifter artifact schema'):
        reader_for(path)


@pytest.mark.parametrize('content', [
    b'', struct.pack('<4sIQQ', b'GGUF', 3, 0, 1),
    struct.pack('<4sIQQ', b'GGUF', 3, 0, 1) + struct.pack('<Q', 2**64 - 1),
    struct.pack('<4sIQQ', b'GGUF', 3, 0, 1) + text('shifter.schema') + struct.pack('<I', 4) + struct.pack('<I', 1),
])
def test_malformed_metadata_fails_before_backend_import(tmp_path, content):
    path = tmp_path / 'bad.gguf'
    path.write_bytes(content)
    with pytest.raises(ValueError):
        reader_for(path)

@pytest.mark.parametrize('schema', ['shi4-portable-0.1', 'shifter-portable-0.2',
                                   'shifter.balanced-shi4-exchange', 'shifter-ggml-qwen35-text-draft-0.1'])
def test_superseded_checkpoints_are_rejected_before_tensor_loading(tmp_path, schema):
    path = tmp_path / 'model.gguf'
    path.write_bytes(envelope([('shifter.schema', schema)]))
    with pytest.raises(ValueError, match='unsupported Shifter artifact schema'):
        reader_for(path)


def test_native_shiftr_inspect_and_resolve(tmp_path):
    from shifter.recipes.contracts import RecipeContext
    from shifter.recipes.resolution import resolve_recipe
    from shifter.weights.adapters.native_artifact.schema import ResourceSpec, TensorSpec
    from shifter.weights.adapters.native_artifact.writer import ArtifactWriter
    from shifter.weights.inspection import inspect_artifact

    path = tmp_path / 'qwen4.shiftr'
    specs = [
        ResourceSpec(id='text.resource.tokenizer.json', bytes=12, encoding='raw_bytes_v1'),
        TensorSpec(id='blk.0.attn.weight', shape=(128, 512), format='pq_int4_g8_a1s1_bf16', layout='pq_channel_m128_v1'),
        TensorSpec(id='blk.0.norm.weight', shape=(64, 512), format='bf16', layout='contiguous_le_v1'),
    ]
    components = {
        'text': {
            'target': 'text',
            'config': {
                'model_type': 'qwen4_moe_text',
                'architectures': ['Qwen4MoeForCausalLM'],
                'max_position_embeddings': 32768,
                'vocab_size': 248320,
                'hidden_size': 2048,
            },
            'resources': {'tokenizer.json': 'text.resource.tokenizer.json'},
        }
    }
    metadata = {'architecture': 'qwen4_moe', 'artifact_format': 'shifter', 'name': 'demo-qwen4'}
    with ArtifactWriter(path, specs, components=components, bindings={}, metadata=metadata) as writer:
        for obj in writer.objects:
            data = b'{"vocab":[]}' if obj.id == 'text.resource.tokenizer.json' else b'\x00' * obj.bytes
            writer.write_object(obj.id, data)
        writer.finish()

    artifact = inspect_artifact(path)
    assert artifact.architecture == 'qwen4_moe'
    assert artifact.metadata['artifact_format'] == 'shifter'
    assert artifact.metadata['contract']['format_version'] == 'native-v3'
    assert 'protected-a8' in artifact.metadata['contract']['required_features']

    reader = reader_for(path)
    try:
        assert reader.read('text.resource.tokenizer.json') == b'{"vocab":[]}'
    finally:
        reader.close()

    plan = resolve_recipe(RecipeContext(artifact, {'tensor_parallel': 2, 'devices': [0, 1]}, tmp_path))
    assert plan.recipe_id == 'shifter/qwen4_moe/cuda'
    assert plan.configuration['kv_dtype'] == 'bf16'
    assert plan.configuration['batch_size'] == 512
    assert plan.configuration['tensor_parallel'] == 2
    assert plan.configuration['devices'] == [0, 1]
    assert plan.configuration['protected_a8'] is True
