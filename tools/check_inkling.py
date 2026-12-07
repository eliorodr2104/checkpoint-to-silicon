#!/usr/bin/env python3
"""Independent checks of modelc's Inkling 2 code against transformers (>= 5.26, Inkling2LoopForCausalLM) in float32.
Needs torch, transformers and numpy; run with python -I.

Hidden states: transformers loads the checkpoint with its own conversion (renames, NVFP4/MXFP8 dequantization, w13
de-interleave, message-query merge, unpadded head); forward hooks record each decoder layer application (looped layers
once per pass). Compared with `test_inkling MODEL --hidden`: max abs difference per application, after the final norm
and of the softcapped logits. Fails above --tolerance x max(1, the largest magnitude of that tensor).
  check_inkling.py MODEL [--test build/test_inkling] [--ids "5 17 ..."]

Expert decoding (the real checkpoint, read by offset, nothing else loaded): transformers' Inkling2LoopDequantizeExperts
and Interleave on expert E's slice of each layer's w13/w2 against `test_inkling MODEL --expert L E`, bit for bit.
  check_inkling.py MODEL --decode "0:0 0:127 19:5 20:3 23:127" """
import argparse
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


IDS = '5 17 254 3 99 99 42 7 180 299 0 64 12 12 12 140 77 230 1 8 150 33 271 96'  # test_inkling's row


def run_c(test, model, mode, *args, stdin=None):
    import numpy as np
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / 'out.f32'
        subprocess.run([test, str(model), mode, *map(str, args), str(out)], input=stdin, text=True, check=True)
        return np.fromfile(out, dtype=np.float32)


def check_hidden(args):
    import numpy as np
    import torch
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
    ids = [int(x) for x in args.ids.split()]
    T = len(ids)
    text = json.loads((args.model / 'config.json').read_text())['text_config']
    config = Inkling2LoopTextConfig(**text)
    config._attn_implementation = config._experts_implementation = 'eager'  # the modeling file's own loops
    model = Inkling2LoopForCausalLM.from_pretrained(args.model, config=config, dtype=torch.float32).eval()
    states = []
    for layer in model.model.layers:
        layer.register_forward_hook(lambda module, inputs, output: states.append(output[0].detach().numpy().copy()))
    final = []
    model.model.norm.register_forward_hook(lambda module, inputs, output: final.append(output[0].detach().numpy().copy()))
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0].numpy()
    final = final[0]
    W, A, V = config.hidden_size, len(states), logits.shape[1]
    c = run_c(args.test, args.model, '--hidden', stdin=f'{T} {" ".join(map(str, ids))}')
    assert c.size == (A + 1) * T * W + T * V, f'test_inkling --hidden: {c.size} values, expected A = {A}'
    ours = [c[i * T * W:(i + 1) * T * W].reshape(T, W) for i in range(A + 1)] + [c[(A + 1) * T * W:].reshape(T, V)]
    theirs = states + [final, logits]
    loop = config.loop_layer_index_start, config.loop_layer_index_end
    names, layer, pass_ = [], 0, 0
    for i in range(A):
        names.append(f'layer {layer}' + (f' pass {pass_ + 1}' if loop[0] <= layer < loop[1] else ''))
        layer += 1
        if layer == loop[1] and pass_ + 1 < config.loop_num_passes: layer, pass_ = loop[0], pass_ + 1
    names += ['final norm', 'logits']
    ok = True
    for name, a, b in zip(names, ours, theirs):
        diff, size = float(np.abs(a - b).max()), float(np.abs(b).max())
        print(f'{name:16} max abs diff {diff:.3e}  (max abs {size:.3f})')
        ok &= diff <= args.tolerance * max(1, size)
    print('ok' if ok else f'FAIL: above {args.tolerance}')
    return ok


def check_decode(args):
    import numpy as np
    import torch
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave
    index = json.loads((args.model / 'model.safetensors.index.json').read_text())['weight_map']
    headers = {}

    def tensor(name, e=None):
        path = args.model / index[name]
        if path not in headers:
            with open(path, 'rb') as f:
                n = struct.unpack('<Q', f.read(8))[0]
                headers[path] = (json.loads(f.read(n)), 8 + n)
        header, base = headers[path]
        info = header[name]
        shape, begin = info['shape'], info['data_offsets'][0]
        dtype = {'U8': np.uint8, 'F8_E4M3': np.uint8, 'F32': np.float32}[info['dtype']]
        per = int(np.prod(shape[1:])) if e is not None else int(np.prod(shape))
        offset = base + begin + (e * per * np.dtype(dtype).itemsize if e is not None else 0)
        a = np.fromfile(path, dtype=dtype, count=per, offset=offset).reshape([1] + shape[1:] if e is not None else shape)
        t = torch.from_numpy(a.copy())
        return t.view(torch.float8_e4m3fn) if info['dtype'] == 'F8_E4M3' else t

    class Float32Model:  # Inkling2LoopDequantizeExperts takes the output dtype from the model's parameter
        def get_parameter(self, name): return torch.empty(0, dtype=torch.float32)

    ok = True
    for item in args.decode.split():
        layer, e = map(int, item.split(':'))
        parts = []
        for w in ('w13_weight', 'w2_weight'):
            p = f'model.llm.layers.{layer}.mlp.experts.{w}'
            sources = [p, p + '_scale', p + '_amax', p + '_outer_scale_denominator']
            given = {s: tensor(s, e if s.endswith(('_weight', '_scale')) else None) for s in sources if s in index}
            if p + '_amax' in given: given[p + '_amax'] = given[p + '_amax'][e:e + 1]
            out = Inkling2LoopDequantizeExperts().convert(given, sources, ['out'], model=Float32Model(), full_layer_name='x')['out']
            if w == 'w13_weight': out = Interleave(dim=1).convert({'out': out}, ['out'], ['out'])['out']
            parts.append(out[0].numpy().ravel())
        theirs = np.concatenate(parts)
        ours = run_c(args.test, args.model, '--expert', layer, e)
        same = ours.shape == theirs.shape and np.array_equal(ours.view(np.uint32), theirs.view(np.uint32))
        kind = 'NVFP4' if f'model.llm.layers.{layer}.mlp.experts.w2_weight_amax' in index else 'MXFP8'
        print(f'layer {layer:2} expert {e:3} {kind}: {theirs.size} values, max abs {np.abs(theirs).max():.4f}, '
              f'{"bit-identical" if same else "DIFFERENT, max abs diff %.3e" % np.abs(ours - theirs).max()}')
        ok &= same
    print('ok' if ok else 'FAIL')
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model', type=Path)
    p.add_argument('--test', default='build/test_inkling')
    p.add_argument('--ids', default=IDS)
    p.add_argument('--tolerance', type=float, default=1e-5)
    p.add_argument('--decode', help='LAYER:EXPERT pairs of a real checkpoint to decode')
    args = p.parse_args()
    try:
        config = json.loads((args.model / 'config.json').read_text())
        if config.get('model_type') != 'inkling2_loop' or not isinstance(config.get('text_config'), dict):
            p.error('this reference checker requires an inkling2_loop checkpoint with a nested text_config')
        ok = (check_decode if args.decode else check_hidden)(args)
    except (OSError, ImportError, ValueError) as error:
        p.error(str(error))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
