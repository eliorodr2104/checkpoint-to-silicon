"""ANE feasibility: a stack of LAYERS Qwen2.5-0.5B FFN blocks (gate, up 896->4864, SiLU*up, down 4864->896) built
in MIL as 1x1 convolutions (the ANE layout: 1 x C x 1 x T), weights random, run by Core ML.
usage: uv run --no-project --python 3.12 --with coremltools --with numpy python ane_ffn.py T [T...]
Prints tokens/s and TFLOPS per weight format and compute unit; the compute plan says where each op runs."""
import sys, time, tempfile
import numpy as np
import coremltools as ct
import coremltools.optimize as cto
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

W, H, LAYERS = 896, 4864, 8
rng = np.random.default_rng(0)
weights = [tuple((rng.standard_normal(s) * 0.02).astype(np.float16) for s in ((H, W, 1, 1), (H, W, 1, 1), (W, H, 1, 1)))
           for _ in range(LAYERS)]


def build(T):
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, W, 1, T), dtype=types.fp16)], opset_version=ct.target.macOS15)
    def prog(x):
        for g, u, d in weights:
            h = mb.mul(x=mb.silu(x=mb.conv(x=x, weight=g)), y=mb.conv(x=x, weight=u))
            x = mb.add(x=x, y=mb.conv(x=h, weight=d))
        return x
    return ct.convert(prog, convert_to='mlprogram', minimum_deployment_target=ct.target.macOS15,
                      compute_precision=ct.precision.FLOAT16)


def compress(model, mode):
    C = cto.coreml
    if mode == 'fp16':
        return model
    if mode == 'int8':
        config = C.OpLinearQuantizerConfig(mode='linear', dtype='int8', granularity='per_channel')
    elif mode == 'int4-g64':  # our format: offset and scale per group of 64 input columns
        config = C.OpLinearQuantizerConfig(mode='linear', dtype='int4', granularity='per_block', block_size=64)
    elif mode == 'lut4':
        config = C.OpPalettizerConfig(mode='uniform', nbits=4, granularity='per_tensor')
    return (C.linear_quantize_weights if mode.startswith('int') else C.palettize_weights)(
        model, config=C.OptimizationConfig(global_config=config))


def devices(path):
    try:
        plan = ct.models.compute_plan.MLComputePlan.load_from_path(path=path, compute_units=ct.ComputeUnit.CPU_AND_NE)
        program = plan.model_structure.program
        count = {}
        for op in program.functions['main'].block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage and op.operator_name == 'ios18.conv':
                name = type(usage.preferred_compute_device).__name__
                count[name] = count.get(name, 0) + 1
        return count
    except Exception as e:  # the plan API changes between versions
        return f'plan unavailable: {e}'


for T in map(int, sys.argv[1:]):
    base = build(T)
    flops = 2 * 3 * W * H * LAYERS * T
    x = {'x': rng.standard_normal((1, W, 1, T)).astype(np.float16)}
    for mode in ('fp16', 'int8', 'int4-g64', 'lut4'):
        model = compress(base, mode)
        with tempfile.TemporaryDirectory() as d:
            path = f'{d}/m.mlpackage'
            model.save(path)
            compiled = ct.utils.compile_model(path, f'{d}/m.mlmodelc')
            where = devices(compiled)
            for unit in (ct.ComputeUnit.CPU_AND_NE, ct.ComputeUnit.CPU_AND_GPU):
                t0 = time.time()
                m = ct.models.CompiledMLModel(compiled, compute_units=unit)
                load = time.time() - t0
                for _ in range(3):
                    m.predict(x)
                times = []
                for _ in range(10):
                    t0 = time.perf_counter()
                    m.predict(x)
                    times.append(time.perf_counter() - t0)
                best = min(times)
                med = sorted(times)[5]
                print(f'T {T:4d} {mode:9s} {unit.name:11s} load {load:5.1f}s  {1e3 * med:7.2f} ms (best {1e3 * best:6.2f})'
                      f'  {T / med:8.0f} tok/s  {flops / med / 1e12:5.2f} TFLOPS', flush=True)
            print(f'         {mode} conv placement (CPU_AND_NE plan): {where}', flush=True)
