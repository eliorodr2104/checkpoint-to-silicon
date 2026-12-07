"""ANE: can it run our exact weight format? The FFN stack of ane_ffn.py with weights stored as
 - lutB-rg: B-bit indices, one LUT per (row, group of 64 columns) = lo + scale * k, i.e. our affine codes exactly;
 - lut4-r: 4-bit indices, one LUT per row; int8-g64: constexpr_blockwise_shift_scale, int8 with offset/scale per 64.
usage: uv run --no-project --python 3.12 --with coremltools --with numpy python ane_formats.py T [T...]"""
import sys, time, tempfile
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

W, H, LAYERS, G = 896, 4864, 8, 64
rng = np.random.default_rng(0)
NP = {3: types.np_uint3_dtype, 4: types.np_uint4_dtype, 6: types.np_uint6_dtype, 8: np.uint8}


def weight(rows, cols, mode):
    groups = cols // G
    if mode.startswith('lut'):
        bits = int(mode[3])
        codes = rng.integers(0, 2 ** bits, (rows, cols, 1, 1)).astype(NP[bits])
        lo = (rng.standard_normal((rows, groups)) * 0.02).astype(np.float32)
        step = (np.abs(rng.standard_normal((rows, groups))) * 0.01 + 1e-3).astype(np.float32)
        table = lo[..., None] + step[..., None] * np.arange(2 ** bits)  # rows x groups x 2^bits
        if mode.endswith('-r'):
            table = table[:, :1]
            return mb.constexpr_lut_to_dense(indices=codes, lut=table.reshape(rows, 1, 1, 1, 2 ** bits, 1).astype(np.float16))
        return mb.constexpr_lut_to_dense(indices=codes, lut=table.reshape(rows, groups, 1, 1, 2 ** bits, 1).astype(np.float16))
    data = rng.integers(-128, 128, (rows, cols, 1, 1)).astype(np.int8)
    scale = (np.abs(rng.standard_normal((rows, groups, 1, 1))) * 1e-4 + 1e-5).astype(np.float16)
    offset = rng.integers(-8, 8, (rows, groups, 1, 1)).astype(np.int8)
    return mb.constexpr_blockwise_shift_scale(data=data, scale=scale, offset=offset)


def build(T, mode):
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, W, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        for _ in range(LAYERS):
            g, u, d = weight(H, W, mode), weight(H, W, mode), weight(W, H, mode)
            h = mb.mul(x=mb.silu(x=mb.conv(x=x, weight=g)), y=mb.conv(x=x, weight=u))
            x = mb.add(x=x, y=mb.conv(x=h, weight=d))
        return x
    return ct.convert(prog, convert_to='mlprogram', minimum_deployment_target=ct.target.macOS15,
                      compute_precision=ct.precision.FLOAT16)


def placement(path):
    plan = ct.models.compute_plan.MLComputePlan.load_from_path(path=path, compute_units=ct.ComputeUnit.CPU_AND_NE)
    count = {}
    for op in plan.model_structure.program.functions['main'].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage and op.operator_name.endswith('conv'):
            name = type(usage.preferred_compute_device).__name__.replace('ML', '').replace('ComputeDevice', '')
            count[name] = count.get(name, 0) + 1
    return count


modes = ['lut4-rg', 'lut3-rg', 'lut6-rg', 'lut4-r', 'int8-g64']
for T in map(int, sys.argv[1:]):
    flops = 2 * 3 * W * H * LAYERS * T
    x = {'x': rng.standard_normal((1, W, 1, T)).astype(np.float16)}
    for mode in modes:
        try:
            model = build(T, mode)
        except Exception as e:
            print(f'T {T:4d} {mode:9s} build failed: {str(e)[:150]}', flush=True)
            continue
        with tempfile.TemporaryDirectory() as d:
            model.save(f'{d}/m.mlpackage')
            compiled = ct.utils.compile_model(f'{d}/m.mlpackage', f'{d}/m.mlmodelc')
            m = ct.models.CompiledMLModel(compiled, compute_units=ct.ComputeUnit.CPU_AND_NE)
            for _ in range(3):
                m.predict(x)
            times = []
            for _ in range(15):
                t0 = time.perf_counter()
                m.predict(x)
                times.append(time.perf_counter() - t0)
            med = sorted(times)[7]
            print(f'T {T:4d} {mode:9s} {1e3 * med:8.2f} ms  {T / med:8.0f} tok/s  {flops / med / 1e12:5.2f} TFLOPS  '
                  f'{1e3 * med / LAYERS:6.3f} ms/layer  {placement(compiled)}', flush=True)
