"""Per-expert sizes of a lowered package, for size.c: reads schedule.h and prints one line per entry (layer * experts + e):
offset, file extent, resident size (expert_size), slot need (read and in-place T1 unpack), ternary flag, calibration uses.
Same arithmetic as expert_size, t1_extent and t1_growth in runtime/native.c."""
import re
import sys

src = open(sys.argv[1]).read()
W = int(re.search(r'#define MODEL_WIDTH (\d+)', src).group(1))
F = int(re.search(r'static const struct expert_collection model_collections\[[^\]]*\] = \{\s*\{\d+, \d+, (\d+)', src).group(1))
G, T = 64, 16


def table(name):
    i = src.index(name)
    return src[i:src.index('};', i)]


def row(b, cols):
    return 2 + cols * (b & ~T) // 8 if b & T else 2 + cols // G * (2 + 8 * b)


def mat(b, r, c): return (T if b & T else 0) + r * row(b, c)
def t1(r, c): return r // 4 * (8 + c // G * 56)
def al(x): return (x + 16383) // 16384 * 16384
def widths(b): return (b & 31, (b >> 5) & 7) if b & 256 else (b, b)
def comp(w): return 2 if w == 1 else w


entries = re.findall(r'\{(\d+), (\d+)\}', table('model_experts['))
uses = [int(x) for x in re.findall(r'\d+', table('model_expert_uses[')[len('model_expert_uses['):].split('=', 1)[1])]
assert len(entries) == len(uses)
for i, (off, b) in enumerate(entries):
    off, b = int(off), int(b)
    g, d = widths(b)
    res = al(2 * mat(comp(g), F, W) + mat(comp(d), W, F))
    tern = g == 1 or d == 1
    ext, need = res, res
    if tern:
        fm = lambda w, r, c: t1(r, c) if w == 1 else mat(w, r, c)
        ext = al(2 * fm(g, F, W) + fm(d, W, F))
        growth = 2 * (mat(2, F, W) - t1(F, W) if g == 1 else 0) + (mat(2, W, F) - t1(W, F) if d == 1 else 0)
        need = max(res, al(ext + growth))
    print(off, ext if b else 0, res if b else 0, need if b else 0, int(tern), uses[i])
