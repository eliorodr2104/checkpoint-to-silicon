#!/usr/bin/env python3
"""Independent check of the C reference on a MoE checkpoint: mlx-lm's own model (qwen3_moe, ...) in float32, layer by
layer, against `modelc hidden`. Reads one "COUNT ID ..." sequence from stdin and prints the max abs difference of the
residual stream after each layer, after the final norm and of the logits.
Exits 1 if a difference exceeds --tolerance times max(1, the largest magnitude of that tensor): the final norm divides
a random model's small residual stream by its RMS, so its rounding differences grow with it (dense models too). Needs mlx, mlx-lm and numpy; run with python -I.
Usage: modelc tokenize MODEL_DIR TEXT | check_moe.py MODEL_DIR [--modelc build/modelc]"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path




def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model', type=Path)
    p.add_argument('--modelc', default='build/modelc')
    p.add_argument('--tolerance', type=float, default=1e-5)
    args = p.parse_args()
    config = json.loads((args.model / 'config.json').read_text())
    if config.get('model_type') == 'inkling2_loop':
        p.error('looped checkpoints need the per-application reference in check_inkling.py')
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_map
    from mlx_lm.utils import load_model
    numbers = [int(x) for x in sys.stdin.read().split()]
    ids = numbers[1:1 + numbers[0]]
    T = len(ids)

    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / 'hidden.f32'
        subprocess.run([args.modelc, 'hidden', str(args.model), str(out)], input=f'{T} {" ".join(map(str, ids))}',
                       text=True, check=True)
        c = np.fromfile(out, dtype=np.float32)

    model, config = load_model(args.model)
    model.update(tree_map(lambda w: w.astype(mx.float32), model.parameters()))
    inner, W, L = model.model, config['hidden_size'], config['num_hidden_layers']
    states = []
    x = inner.embed_tokens(mx.array(ids)[None])
    for layer in inner.layers:
        x = layer(x, 'causal', None)
        states.append(np.array(x[0]))
    x = inner.norm(x)
    states.append(np.array(x[0]))
    head = inner.embed_tokens.as_linear(x) if config.get('tie_word_embeddings') else model.lm_head(x)
    logits = np.array(head[0])

    V = logits.shape[1]
    assert c.size == (L + 1) * T * W + T * V, 'modelc hidden: unexpected size'
    ok = True
    states.append(logits)
    c = [c[i * T * W:(i + 1) * T * W].reshape(T, W) for i in range(L + 1)] + [c[(L + 1) * T * W:].reshape(T, V)]
    for i, (ours, theirs) in enumerate(zip(c, states)):
        diff, size = float(np.abs(ours - theirs).max()), float(np.abs(theirs).max())
        name = f'layer {i}' if i < L else 'final norm' if i == L else 'logits'
        print(f'{name:12} max abs diff {diff:.3e}  (max abs {size:.3f})')
        ok &= diff <= args.tolerance * max(1, size)
    print('ok' if ok else f'FAIL: above {args.tolerance}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
