"""Read the supported decoder layout and tokenizer from a local model directory."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    family: str
    width: int
    hidden: int
    heads: int
    kv_heads: int
    head_width: int
    layers: int
    vocab: int
    context: int
    norm_eps: float
    rope_theta: float
    tied: bool
    stop_ids: tuple

    @property
    def kv_width(self):
        return self.kv_heads * self.head_width


@dataclass(frozen=True)
class TextSpec:
    vocab: int
    context: int | None
    stop_ids: tuple


def stop_ids(folder, vocab, *configs, limit=None):
    return stops_from_paths(folder / 'generation_config.json', vocab, *configs, limit=limit)


def stops_from_paths(generation, vocab, *configs, limit=None):
    if generation.is_file():
        configs = (json.loads(generation.read_text()), *configs)
    for config in configs:
        eos = config.get('eos_token_id')
        if eos is None or eos == []:
            continue
        ids = (eos if isinstance(eos, list) else [eos])[:limit]
        if any(type(i) is not int or not 0 <= i < vocab for i in ids):
            raise ValueError('invalid EOS token IDs')
        return tuple(dict.fromkeys(ids))
    raise ValueError('no EOS token IDs in the checkpoint configuration')


def checkpoint_codec(folder):
    declaration = folder / 'tokenizer-source.json'
    if not declaration.exists() and not declaration.is_symlink():
        return folder, 'legacy'
    if not declaration.is_file():
        raise ValueError(f'{declaration}: expected a regular codec source declaration')
    record = json.loads(declaration.read_text())
    if (not isinstance(record, dict) or set(record) != {'version', 'directory', 'corpus'}
            or type(record['version']) is not int or record['version'] != 1
            or record['corpus'] not in ('ordinary', 'legacy')):
        raise ValueError(f'{declaration}: invalid codec source declaration')
    relative = record['directory']
    if (not isinstance(relative, str) or '\0' in relative
            or relative != '.' and any(part in ('', '.', '..') for part in relative.split('/'))):
        raise ValueError(f'{declaration}: expected a relative codec directory')
    codec = folder / relative
    if not (codec / 'tokenizer.json').is_file():
        raise ValueError(f'{codec}: selected tokenizer.json is missing')
    return codec, record['corpus']


def read_text_spec(folder):
    """Tokenizer metadata shared by flat and nested checkpoints, independent of their tensor layouts."""
    return read_text_paths(folder / 'config.json', folder / 'generation_config.json')


def read_text_paths(config_file, generation):
    config = json.loads(config_file.read_text())
    if not isinstance(config, dict):
        raise ValueError('config.json must contain an object')
    text = config if 'hidden_size' in config else config.get('text_config', config)
    if not isinstance(text, dict):
        raise ValueError('text_config must be an object')
    vocab = text.get('vocab_size', config.get('vocab_size'))
    context = text.get('max_position_embeddings') or text.get('model_max_length') or config.get('max_position_embeddings')
    if type(vocab) is not int or vocab <= 0 or context is not None and (type(context) is not int or context <= 0):
        raise ValueError('invalid checkpoint vocabulary or context length')
    # The checkpoint can pad physical embedding rows beyond its valid token IDs.
    readout = text.get('unpadded_vocab_size', vocab)
    if type(readout) is not int or not 1 <= readout <= vocab:
        raise ValueError('invalid unpadded checkpoint vocabulary')
    # Compiled decoders keep the first eight configured IDs, before deduplication.
    sources = (config,) if text is config else (config, text)
    return TextSpec(readout, context, stops_from_paths(generation, readout, *sources, limit=8))


def native_context(spec, info):
    """Check fields the executable publishes and return the strictest context bound."""
    if 'vocab_size' in info and (type(info['vocab_size']) is not int or info['vocab_size'] != spec.vocab):
        raise ValueError('native vocabulary differs from the checkpoint')
    if 'stop_ids' in info:
        stops = info['stop_ids']
        if not isinstance(stops, list) or not all(type(i) is int for i in stops) or set(stops) != set(spec.stop_ids):
            raise ValueError('native stop IDs differ from the checkpoint')
    limit = info.get('context_limit')
    if limit is None:
        return spec.context
    if type(limit) is not int or limit <= 0:
        raise ValueError('invalid native context limit')
    return min(limit, spec.context) if spec.context else limit


def read_spec(folder):
    config = json.loads((folder / 'config.json').read_text())
    family = config['model_type']
    if (family not in ('qwen2', 'llama') or config.get('rope_scaling') or config.get('use_sliding_window')
            or config.get('rope_interleaved') or config.get('mlp_bias') or config.get('hidden_act') != 'silu'):
        raise ValueError(f'unsupported decoder operators in {family}')
    width, hidden = config['hidden_size'], config['intermediate_size']
    heads, kv = config['num_attention_heads'], config['num_key_value_heads']
    head_width = config.get('head_dim', width // heads)
    layers, vocab = config['num_hidden_layers'], config['vocab_size']
    context = config['max_position_embeddings']
    if (min(width, hidden, heads, kv, head_width, layers, vocab) <= 0 or width != heads * head_width
            or heads % kv or head_width % 4 or width % 16 or hidden % 16 or (kv * head_width) % 16
            or context < 512 or context > 1_048_576):
        raise ValueError('unsupported attention or matrix dimensions')
    eps, theta = float(config['rms_norm_eps']), float(config.get('rope_theta', 10000))
    if not (math.isfinite(eps) and eps > 0 and math.isfinite(theta) and theta > 0):
        raise ValueError('invalid RMSNorm or RoPE values')
    return ModelSpec(family, width, hidden, heads, kv, head_width, layers, vocab, context, eps, theta,
                     bool(config.get('tie_word_embeddings')), stop_ids(folder, vocab, config))


def weight_files(path):
    if path.is_file() and path.suffix == '.safetensors':
        return [path]
    single = path / 'model.safetensors'
    if single.is_file():
        return [single]
    index = json.loads((path / 'model.safetensors.index.json').read_text())['weight_map']
    names = sorted(set(index.values()))
    if not names or any(Path(name).name != name or Path(name).suffix != '.safetensors' for name in names):
        raise ValueError('invalid safetensors shard names')
    return [path / name for name in names]


def hashes(paths):
    result = {}
    for path in paths:
        with path.open('rb') as stream:
            result[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return result


def read_corpus(folder, split, tokenizer, vocab):
    it_split = 'dev' if split == 'valid' else split
    english = (folder / f'wiki-{split}.txt').read_text()
    italian = '\n'.join(line.removeprefix('# text = ') for line in
                       (folder / f'it-{it_split}.conllu').read_text().splitlines() if line.startswith('# text = '))
    encoded = [row.ids for row in tokenizer.encode_batch((english, italian), add_special_tokens=False)]
    if not all(ids and max(ids) < vocab for ids in encoded):
        raise ValueError('tokenizer vocabulary does not match checkpoint')
    return encoded
