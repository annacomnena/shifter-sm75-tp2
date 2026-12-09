"""Generate with the official text model and demand-loaded checkpoint experts."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf


class Checkpoint:
    def __init__(self, root, device):
        self.root = root
        self.device = device
        self.index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
        self.files = {}

    def tensor(self, key):
        name = self.index[key]
        if name not in self.files:
            self.files[name] = safe_open(self.root / name, framework='pt', device='cpu')
        return self.files[name].get_tensor(key)

    def weight(self, key):
        w = self.tensor(key)
        if w.dtype == torch.float8_e4m3fn:
            s = self.tensor(key.removesuffix('.weight') + '.weight_scale_inv').float()
            w = w.float() * s.repeat_interleave(128, 0).repeat_interleave(128, 1)[:w.shape[0], :w.shape[1]]
        return w.to(self.device, torch.float32)


class Experts(nn.Module):
    def __init__(self, checkpoint, prefix, activation):
        super().__init__()
        self.checkpoint = checkpoint
        self.prefix = prefix
        self.activation = activation

    def forward(self, hidden, ids, weights):
        output = torch.zeros_like(hidden)
        for expert in ids.unique().tolist():
            rows, slots = torch.where(ids == expert)
            prefix = f'{self.prefix}.{expert}.'
            def project(x, name):
                return F.linear(x, self.checkpoint.weight(prefix + name + '_proj.weight'))
            x = hidden[rows]
            routed = project(self.activation(project(x, 'gate')) * project(x, 'up'), 'down')
            output.index_add_(0, rows, routed * weights[rows, slots, None])
        return output


class PleTable(nn.Module):
    def __init__(self, checkpoint, prefix):
        super().__init__()
        self.checkpoint = checkpoint
        self.prefix = prefix
        self.rows = self.shard(0).shape[0]
        self.scale = checkpoint.tensor(prefix + '.weight_scale').float()

    @property
    def weight(self):
        # Transformers queries the embedding's storage device before lookup.
        return self.shard(0)

    def shard(self, index):
        return self.checkpoint.tensor(f'{self.prefix}.shard_{index}.weight')

    def forward(self, ids):
        rows = []
        for idx in ids.flatten().tolist():
            shard, row = divmod(idx, self.rows)
            rows.append(self.shard(shard)[row].float())
        return (torch.stack(rows) * self.scale).reshape(*ids.shape, -1).to(ids.device)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=Path('models/Qwen4-35B-A3B-FP8'))
    p.add_argument('--prompt', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--tokens', type=int, default=1)
    p.add_argument('--logits-dir', type=Path, help='save one CPU logits tensor per step')
    args = p.parse_args()
    ck = Checkpoint(args.model, args.device)
    cfg = hf.Qwen4MoeTextConfig(**json.loads((args.model/'config.json').read_text())['text_config'])
    cfg._attn_implementation = 'eager'
    with torch.device('meta'):
        model = hf.Qwen4MoeTextModel(cfg)
    model.rotary_emb = hf.Qwen4MoeTextRotaryEmbedding(cfg).to(args.device)
    base = 'model.language_model.'
    for i, layer in enumerate(model.layers):
        prefix = f'{base}layers.{i}.'
        layer.mlp.experts = Experts(ck, prefix+'mlp.experts', layer.mlp.experts.act_fn)
        if layer.ple is not None:
            ple = layer.ple.ple_embedding
            key = prefix+'ple.ple_embedding.'
            ple.layer_multipliers = ck.tensor(key+'layer_multipliers').to(args.device)
            ple.ngram_heads_vocab_sizes = torch.tensor(ple.head_vocab_sizes, device=args.device)
            ple.ngram_heads_offsets = torch.tensor(ple.head_offsets, device=args.device)
            ple.ngram_embedding = PleTable(ck, key+'ngram_embedding')
    for name, param in list(model.named_parameters()):
        obj, _, attr = name.rpartition('.')
        weight = ck.weight(base+name)
        if weight.shape != param.shape:
            raise ValueError(f'{name}: {weight.shape} vs {param.shape}')
        setattr(model.get_submodule(obj), attr, nn.Parameter(weight, requires_grad=False))
    model.eval()
    tokenizer = Tokenizer.from_file(str(args.model/'tokenizer-compat/tokenizer.json'))
    ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if not ids or args.tokens < 1:
        p.error('prompt and token count must be nonempty')
    head = ck.tensor('lm_head.weight')
    generated = []
    cache = None
    for _ in range(args.tokens):
        inputs = torch.tensor([ids if cache is None else generated[-1:]], device=args.device)
        step = model(input_ids=inputs, cache=cache, use_cache=True)
        cache = step.cache
        if cache is None:
            raise RuntimeError('missing decode cache')
        result = step.last_hidden_state[:, -1]
        logits = torch.cat([F.linear(result, chunk.to(args.device, result.dtype)) for chunk in head.split(8192)], -1)
        logits = logits[:, :tokenizer.get_vocab_size()]
        if not logits.isfinite().all():
            raise ValueError('nonfinite logits')
        if args.logits_dir is not None:
            args.logits_dir.mkdir(parents=True, exist_ok=True)
            torch.save(logits.cpu().contiguous(), args.logits_dir / f'step-{len(generated)}.pt')
        generated.append(logits.argmax().item())
        print(json.dumps(dict(layers=len(model.layers), prompt_ids=ids, generated=generated,
                              text=tokenizer.decode(generated, skip_special_tokens=False)), ensure_ascii=False), flush=True)
        if generated[-1] in ([cfg.eos_token_id] if isinstance(cfg.eos_token_id,int) else cfg.eos_token_id):
            break


if __name__ == '__main__':
    main()
