#!/usr/bin/env python3
"""Pure-Python transcription of the vendor formulas for three technologies (transformers' modeling_qwen4_moe.py at
cff9901, 2026-12-04: torch_recurrent_gated_delta_rule, torch_chunk_gated_delta_rule, Qwen4MoeTextGatedDeltaNet,
Qwen4MoeTextGatedResidual, Qwen4MoeTextNGramEmbedding, Qwen4MoeTextPLELayer), written from the source, not imported.
Writes random inputs and the expected outputs to OUT for tests/test_tech.c. No dependencies (no numpy): small shapes.
Records: name (16 bytes), type ('f' float32 or 'q' uint64, 4 bytes), count (uint32), data."""
import math
import random
import struct
import sys

R = random.Random(20261206)


def rnd(n, scale=1.0):
    return [R.gauss(0, 1) * scale for _ in range(n)]


def sigmoid(x):
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return x if x > 20 else math.log1p(math.exp(x))


def matvec(w, rows, cols, x):  # w [rows][cols] row-major, y = w x
    return [sum(w[r * cols + c] * x[c] for c in range(cols)) for r in range(rows)]


def rms(x, weight, eps):  # transformers' (1 + w) norms get 1 + w here from the caller
    inv = 1 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v * inv * wt for v, wt in zip(x, weight)]


records = []


def put(name, data, kind='f'):
    records.append((name, kind, list(data)))


# ---------------------------------------------------------------- Gated DeltaNet
W, QH, VH, DK, DV, TAPS, T = 24, 2, 4, 8, 8, 4, 37
KD, VD = QH * DK, VH * DV
C = 2 * KD + VD
w_qkv, w_z, w_b, w_a = rnd(C * W, 0.3), rnd(VD * W, 0.3), rnd(VH * W, 0.3), rnd(VH * W, 0.5)
w_conv = rnd(C * TAPS, 0.5)
a_log = [math.log(R.uniform(0.01, 16)) for _ in range(VH)]
dt_bias = rnd(VH)
w_norm = [1 + v for v in rnd(DV, 0.1)]
w_out = rnd(W * VD, 0.3)
x = rnd(T * W)
for name, data in (('dn.x', x), ('dn.qkv', w_qkv), ('dn.z', w_z), ('dn.b', w_b), ('dn.a', w_a), ('dn.conv', w_conv),
                   ('dn.a_log', a_log), ('dn.dt_bias', dt_bias), ('dn.norm', w_norm), ('dn.out', w_out)):
    put(name, data)

rows = [x[t * W:(t + 1) * W] for t in range(T)]
mixed = [matvec(w_qkv, C, W, r) for r in rows]
z = [matvec(w_z, VD, W, r) for r in rows]
b = [matvec(w_b, VH, W, r) for r in rows]
a = [matvec(w_a, VH, W, r) for r in rows]
# causal_conv1d_fn: depthwise conv1d with padding taps - 1, the first T outputs, then SiLU
conv = [[silu(sum(w_conv[c * TAPS + j] * (mixed[t - (TAPS - 1) + j][c] if t - (TAPS - 1) + j >= 0 else 0)
                  for j in range(TAPS))) for c in range(C)] for t in range(T)]


def l2norm(v):
    inv = 1 / math.sqrt(sum(e * e for e in v) + 1e-6)
    return [e * inv for e in v]


rep = VH // QH  # repeat_interleave: value head h reads key head h // rep
Q = [[l2norm(conv[t][(h // rep) * DK:(h // rep + 1) * DK]) for h in range(VH)] for t in range(T)]
K = [[l2norm(conv[t][KD + (h // rep) * DK:KD + (h // rep + 1) * DK]) for h in range(VH)] for t in range(T)]
V = [[conv[t][2 * KD + h * DV:2 * KD + (h + 1) * DV] for h in range(VH)] for t in range(T)]
Q = [[[e / math.sqrt(DK) for e in Q[t][h]] for h in range(VH)] for t in range(T)]
beta = [[sigmoid(b[t][h]) for h in range(VH)] for t in range(T)]
g = [[-math.exp(a_log[h]) * softplus(a[t][h] + dt_bias[h]) for h in range(VH)] for t in range(T)]

# torch_recurrent_gated_delta_rule, state [dk][dv]
state = [[[0.0] * DV for _ in range(DK)] for _ in range(VH)]
core = [[None] * VH for _ in range(T)]
for t in range(T):
    for h in range(VH):
        S, d = state[h], math.exp(g[t][h])
        for i in range(DK):
            for j in range(DV):
                S[i][j] *= d
        mem = [sum(S[i][j] * K[t][h][i] for i in range(DK)) for j in range(DV)]
        delta = [(V[t][h][j] - mem[j]) * beta[t][h] for j in range(DV)]
        for i in range(DK):
            for j in range(DV):
                S[i][j] += K[t][h][i] * delta[j]
        core[t][h] = [sum(S[i][j] * Q[t][h][i] for i in range(DK)) for j in range(DV)]


# torch_chunk_gated_delta_rule (chunk 16, padded), from zero state: must equal the recurrence
def chunked(CH=16):
    out = [[None] * VH for _ in range(T)]
    final = []
    for h in range(VH):
        S = [[0.0] * DV for _ in range(DK)]
        for c0 in range(0, T, CH):
            n = min(CH, T - c0)
            ts = range(c0, c0 + n)
            cum, acc = [], 0.0
            for t in ts:
                acc += g[t][h]
                cum.append(acc)
            kb = [[K[t][h][i] * beta[t][h] for i in range(DK)] for t in ts]
            vb = [[V[t][h][j] * beta[t][h] for j in range(DV)] for t in ts]
            # ut_system[i][j] = (kb_i . k_j) exp(cum_i - cum_j), strictly lower; solve (I + A) X = R (unitriangular)
            A = [[sum(kb[i][e] * K[c0 + jj][h][e] for e in range(DK)) * math.exp(cum[i] - cum[jj]) if jj < i else 0.0
                  for jj in range(n)] for i in range(n)]

            def solve(R_):
                X = []
                for i in range(n):
                    X.append([R_[i][c] - sum(A[i][jj] * X[jj][c] for jj in range(i)) for c in range(len(R_[i]))])
                return X
            u = solve(vb)
            wk = solve([[kb[i][e] * math.exp(cum[i]) for e in range(DK)] for i in range(n)])
            vnew = [[u[i][j] - sum(wk[i][e] * S[e][j] for e in range(DK)) for j in range(DV)] for i in range(n)]
            for i in range(n):
                t = c0 + i
                inter = [sum(Q[t][h][e] * math.exp(cum[i]) * S[e][j] for e in range(DK)) for j in range(DV)]
                intra = [sum(sum(Q[t][h][e] * K[c0 + jj][h][e] for e in range(DK)) * math.exp(cum[i] - cum[jj])
                             * vnew[jj][j] for jj in range(i + 1)) for j in range(DV)]
                out[t][h] = [inter[j] + intra[j] for j in range(DV)]
            last = cum[-1]
            S = [[S[e][j] * math.exp(last) + sum(K[c0 + i][h][e] * math.exp(last - cum[i]) * vnew[i][j] for i in range(n))
                  for j in range(DV)] for e in range(DK)]
        final.append(S)
    return out, final


chunk_out, chunk_state = chunked()
gap = max(abs(chunk_out[t][h][j] - core[t][h][j]) for t in range(T) for h in range(VH) for j in range(DV))
gap = max(gap, max(abs(chunk_state[h][i][j] - state[h][i][j]) for h in range(VH) for i in range(DK) for j in range(DV)))
assert gap < 1e-9, gap
print(f'check_tech: deltanet chunked vs recurrent (python, double) max gap {gap:.2e}')

# Qwen4MoeTextRMSNormGated with sigmoid (output_gate_type), then out_proj
y = []
for t in range(T):
    o = []
    for h in range(VH):
        n_ = rms(core[t][h], w_norm, 1e-6)
        o += [n_[j] * sigmoid(z[t][h * DV + j]) for j in range(DV)]
    y += matvec(w_out, W, VD, o)
put('dn.y', y)
put('dn.state', [state[h][i][j] for h in range(VH) for i in range(DK) for j in range(DV)])

# ---------------------------------------------------------------- hyper-connections
N, HW, RANK, HT = 4, 16, 8, 3
NW = N * HW
hc = {'norm': [1 + v for v in rnd(NW, 0.1)], 'down': rnd(RANK * NW, 0.3), 'up': rnd(NW * RANK, 0.3),
      'inject': rnd(N * NW, 0.3)}
H = rnd(HT * NW)
yy = rnd(HT * HW)
for k_, v_ in hc.items():
    put('hc.' + k_, v_)
put('hc.H', H)
put('hc.y', yy)


def gated_residual(h, inject=True):
    hn = []
    for s in range(N):
        hn += rms(h[s * HW:(s + 1) * HW], hc['norm'][s * HW:(s + 1) * HW], 1e-6)
    d = [silu(v / N) for v in matvec(hc['down'], RANK, NW, hn)]
    m = [sigmoid(v) for v in matvec(hc['up'], NW, RANK, d)]
    mixed_ = [sum(m[s * HW + i] * hn[s * HW + i] for s in range(N)) / N for i in range(HW)]
    w_ = [2 * sigmoid(v / N) for v in matvec(hc['inject'], N, NW, hn)] if inject else None
    return mixed_, w_


xs, ws, Hout, merged = [], [], [], []
for t in range(HT):
    h = H[t * NW:(t + 1) * NW]
    mx, wt = gated_residual(h)
    xs += mx
    ws += wt
    Hn = [h[s * HW + i] + yy[t * HW + i] * wt[s] for s in range(N) for i in range(HW)]
    Hout += Hn
    merged += gated_residual(Hn, inject=False)[0]
put('hc.x', xs)
put('hc.w', ws)
put('hc.Hout', Hout)
put('hc.merged', merged)

# ---------------------------------------------------------------- n-gram hash (the real constants)
MASK = (1 << 64) - 1
GAMMA, M1, M2 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB


def splitmix(v):
    v = (v + GAMMA) & MASK
    v = ((v ^ (v >> 30)) * M1) & MASK
    v = ((v ^ (v >> 27)) * M2) & MASK
    return (v ^ (v >> 31)) & MASK


def is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


VOCAB, ORDER, PER, BASE, DIV, SEED, EOS = 248320, 3, 8, 10_000_000, 512, 1234, 248044
half = max(1, ((1 << 63) - 1) // VOCAB // 2)
mult = [2 * (splitmix((SEED + GAMMA * (i + 1)) & MASK) % half) + 1 for i in range(ORDER)]
sizes, offsets, total, p = [], [], 0, BASE - 1
for hh in range((ORDER - 1) * PER):
    p += 1
    while not is_prime(p):
        p += 1
    sizes.append(p)
    offsets.append(total)
    total += p
padded = math.ceil(total / DIV) * DIV
ids = [R.randrange(VOCAB) for _ in range(40)]
for at in (0, 5, 6, 17, 30, 31, 39):
    ids[at] = EOS
hist = [EOS] * (ORDER - 1) + ids  # previous_context: eos


def shifted(seq, shift):  # _shift_right_ignore_eos over the whole history
    out, prev_eos = [], -1
    eos_before = []
    for i, tok in enumerate(seq):
        eos_before.append(prev_eos)  # last eos strictly before i
        if tok == EOS:
            prev_eos = i
    for i in range(len(seq)):
        start = eos_before[i] + 1
        ok = i - start >= shift and i - shift >= 0
        out.append(seq[i - shift] if ok else EOS)
    return out


sh = [shifted(hist, s) for s in range(ORDER)]
rows_out = []
for i in range(ORDER - 1, len(hist)):
    for n in range(2, ORDER + 1):
        mixed_id = sh[0][i] * mult[0]
        for pos in range(1, n):
            mixed_id ^= sh[pos][i] * mult[pos]
        for hh in range(PER):
            head = (n - 2) * PER + hh
            rows_out.append(offsets[head] + mixed_id % sizes[head])
put('ng.ids', ids, 'q')
put('ng.rows', rows_out, 'q')
put('ng.meta', [padded] + mult, 'q')

# ---------------------------------------------------------------- PLE injection
PW, PE, PT, PTAPS, DIL = 16, 32, 13, 4, 3
PN = N * PW
pw = {'key': rnd(PN * PE, 0.3), 'value': rnd(PW * PE, 0.3), 'key_norm': [1 + v for v in rnd(PN, 0.1)],
      'query_norm': [1 + v for v in rnd(PN, 0.1)], 'conv_norm': [1 + v for v in rnd(PN, 0.1)],
      'conv': rnd(PN * PTAPS, 0.5)}
PH, emb = rnd(PT * PN), rnd(PT * PE)
for k_, v_ in pw.items():
    put('ple.' + k_, v_)
put('ple.H', PH)
put('ple.e', emb)


def group(x_, weight):
    return sum((rms(x_[s * PW:(s + 1) * PW], weight[s * PW:(s + 1) * PW], 1e-6) for s in range(N)), [])


gv, gvn = [], []
for t in range(PT):
    e = emb[t * PE:(t + 1) * PE]
    kn = group(matvec(pw['key'], PN, PE, e), pw['key_norm'])
    val = matvec(pw['value'], PW, PE, e)
    qn = group(PH[t * PN:(t + 1) * PN], pw['query_norm'])
    u = []
    for s in range(N):
        gate = sum(kn[s * PW + i] * qn[s * PW + i] for i in range(PW)) / math.sqrt(PW)
        gate = math.sqrt(max(abs(gate), 1e-6)) * (1 if gate > 0 else -1 if gate < 0 else 0)
        u += [sigmoid(gate) * v for v in val]
    gv.append(u)
    gvn.append(group(u, pw['conv_norm']))
pout = []
for t in range(PT):  # causal_conv1d_fn with dilation: padding (taps - 1) dil, first T outputs, SiLU
    for c in range(PN):
        acc = sum(pw['conv'][c * PTAPS + j] * gvn[t - (PTAPS - 1 - j) * DIL][c]
                  for j in range(PTAPS) if t - (PTAPS - 1 - j) * DIL >= 0)
        pout.append(PH[t * PN + c] + gv[t][c] + silu(acc))
put('ple.out', pout)

# Qwen4MoeTextAttention: per-head Q then gate, zero-centred Q/K RMS, partial text RoPE
# and GQA. Below the index budget every complete causal group and its incomplete tail is retained.
GW, GH, GKV, GD, GR, GT = 6, 4, 2, 8, 4, 9
GROUP, BUDGET, THETA = 4, 12, 10000000
GQ = GH * GD
ga = dict(x=rnd(GT * GW, 0.4), q=rnd(2 * GQ * GW, 0.4), k=rnd(GKV * GD * GW, 0.5),
          v=rnd(GKV * GD * GW, 0.5), o=rnd(GW * GQ, 0.5), qn=rnd(GD, 0.3), kn=rnd(GD, 0.3))
for key, data in ga.items():
    put("gqa." + key, data)


def causal_rotary(row, weights, position):
    x = rms(row, [1 + k for k in weights], 1e-6)
    return [x[j] * math.cos(angle) - x[GR // 2 + j] * math.sin(angle)
            for j in range(GR // 2) for angle in [position * THETA ** (-2 * j / GR)]] + [
            x[GR // 2 + j] * math.cos(angle) + x[j] * math.sin(angle)
            for j in range(GR // 2) for angle in [position * THETA ** (-2 * j / GR)]] + x[GR:]


def gated_gqa(input_rows):
    query, gate, key, value = [], [], [], []
    for t in range(GT):
        x_t = input_rows[t * GW:(t + 1) * GW]
        proj = matvec(ga["q"], 2 * GQ, GW, x_t)
        query.append([causal_rotary(proj[h * 2 * GD:h * 2 * GD + GD], ga["qn"], t) for h in range(GH)])
        gate.append([proj[h * 2 * GD + GD:(h + 1) * 2 * GD] for h in range(GH)])
        k_t, v_t = [matvec(ga[kind], GKV * GD, GW, x_t) for kind in ("k", "v")]
        key.append([causal_rotary(k_t[h * GD:(h + 1) * GD], ga["kn"], t) for h in range(GKV)])
        value.append([v_t[h * GD:(h + 1) * GD] for h in range(GKV)])
    gqa_y = []
    for t in range(GT):
        complete, tail = divmod(t + 1, GROUP)
        assert complete <= BUDGET // GROUP
        accepted = sorted([g * GROUP + j for g in reversed(range(complete)) for j in range(GROUP)]
                          + [complete * GROUP + j for j in range(tail)])
        assert accepted == list(range(t + 1))
        row = []
        for h in range(GH):
            kv = h // (GH // GKV)
            score = [sum(a * b for a, b in zip(query[t][h], key[s][kv])) / math.sqrt(GD) for s in accepted]
            prob = [math.exp(s - max(score)) for s in score]
            normalizer = sum(prob)
            row.extend(sum(prob[s] * value[s][kv][j] for s in accepted) / normalizer * sigmoid(gate[t][h][j])
                       for j in range(GD))
        gqa_y.extend(matvec(ga["o"], GW, GQ, row))
    return gqa_y


put("gqa.out", gated_gqa(ga["x"]))
# Integrated vendor-shaped two-layer mixer fixture: one recurrent then one gated full attention.
# These fixtures isolate the attention sublayer. The feed-forward and PLE have their own fixtures.
MS, MR, MH, MHK, MK, MV, MC = 3, 5, 4, 2, 4, 3, 3
MW = MS * GW
dnet_qkv = 2 * MHK * MK + MH * MV
dnet = dict(qkv=rnd(dnet_qkv * GW, 0.4), conv=rnd(dnet_qkv * MC, 0.3),
            z=rnd(MH * MV * GW, 0.4), aa=rnd(MH * GW, 0.5), ab=rnd(MH * GW, 0.5),
            dt=rnd(MH, 0.3), al=rnd(MH, 0.7), w=rnd(MV, 0.3), o=rnd(GW * MH * MV, 0.5))
for name, data in dnet.items():
    put("md." + name, data)


def delta_mixer(input_rows):
    inputs = [input_rows[t * GW:(t + 1) * GW] for t in range(GT)]
    qkv = [matvec(dnet["qkv"], dnet_qkv, GW, x) for x in inputs]
    out = []
    state = [[[0] * MV for _ in range(MK)] for _ in range(MH)]
    for t, x in enumerate(inputs):
        z = matvec(dnet["z"], MH * MV, GW, x)
        a = matvec(dnet["aa"], MH, GW, x)
        b = matvec(dnet["ab"], MH, GW, x)
        qkv_conv = [silu(sum(dnet["conv"][c * MC + j] * qkv[t - MC + 1 + j][c]
                             for j in range(MC) if t - MC + 1 + j >= 0)) for c in range(dnet_qkv)]
        output_heads = []
        for h in range(MH):
            hk = h // (MH // MHK)
            q = l2norm(qkv_conv[hk * MK:(hk + 1) * MK])
            key_start = MHK * MK + hk * MK
            k = l2norm(qkv_conv[key_start:key_start + MK])
            value_start = 2 * MHK * MK + h * MV
            v = qkv_conv[value_start:value_start + MV]
            d = math.exp(-math.exp(dnet["al"][h]) * softplus(a[h] + dnet["dt"][h]))
            m = state[h]
            for i in range(MK):
                for j in range(MV):
                    m[i][j] *= d
            corrected = [(v[j] - sum(m[i][j] * k[i] for i in range(MK))) * sigmoid(b[h]) for j in range(MV)]
            for i in range(MK):
                for j in range(MV):
                    m[i][j] += k[i] * corrected[j]
            y = [sum(m[i][j] * q[i] for i in range(MK)) / math.sqrt(MK) for j in range(MV)]
            output_heads.extend(v * sigmoid(z[h * MV + j]) for j, v in enumerate(rms(y, dnet["w"], 1e-6)))
        out.extend(matvec(dnet["o"], GW, MH * MV, output_heads))
    return out


# Qwen4MoeTextSparseMoeBlock: packed expert rows, softmax/top-k and a gated shared expert.
SE, SW, SF, SS, SK, ST = 3, 6, 3, 4, 2, 5
sw = dict(x=rnd(ST * SW, 0.6), router=rnd(SE * SW, 0.4), gu=rnd(SE * 2 * SF * SW, 0.5), d=rnd(SE * SW * SF, 0.5),
          gate=rnd(SS * SW, 0.4), up=rnd(SS * SW, 0.4), down=rnd(SW * SS, 0.4), sg=rnd(SW, 0.5))
for name, data in sw.items():
    put("sh." + name, data)


def vendor_shared_moe(x_rows, weights, normalize=True):
    output, routes = [], []
    for end in range(SW, len(x_rows) + 1, SW):
        x = x_rows[end - SW:end]
        router = matvec(weights["router"], SE, SW, x)
        p = [math.exp(v - max(router)) for v in router]
        p = [v / sum(p) for v in p]
        order = sorted(range(SE), key=lambda k: -p[k])[:SK]
        assert len(set(router)) == SE
        routes.extend(order)
        score = sum(p[k] for k in order) if normalize else 1.0
        y = [0.0] * SW
        for e in sorted(order):
            row = e * 2 * SF * SW
            z = matvec(weights["gu"][row:row + 2 * SF * SW], 2 * SF, SW, x)
            act = [silu(z[j]) * z[j + SF] for j in range(SF)]
            row = e * SW * SF
            down = matvec(weights["d"][row:row + SW * SF], SW, SF, act)
            y = [a + p[e] / score * b for a, b in zip(y, down)]
        g, u = [matvec(weights[name], SS, SW, x) for name in ("gate", "up")]
        shared = matvec(weights["down"], SW, SS, [silu(a) * b for a, b in zip(g, u)])
        shared_scale = sigmoid(matvec(weights["sg"], 1, SW, x)[0])
        output.extend(a + shared_scale * b for a, b in zip(y, shared))
    return output, routes


sh_out, sh_experts = vendor_shared_moe(sw["x"], sw)
put("sh.out", sh_out)
put("sh.experts", sh_experts, 'q')
put("sh.unscaled", vendor_shared_moe(sw["x"], sw, False)[0])

# The declared second layer injects PLE before the attention mixer.
# These feature rows stand in for the already validated separate n-gram gather.
ME, MTAPS, MDIL = 5, 3, 2
ple = dict(e=rnd(GT * ME, 0.4), key=rnd(MW * ME, 0.4), val=rnd(GW * ME, 0.4),
           kn=rnd(MW, 0.3), qn=rnd(MW, 0.3), cn=rnd(MW, 0.3), conv=rnd(MW * MTAPS, 0.4))
for name, data in ple.items():
    put("mp." + name, data)


def ple_group_norm(x, weights):
    return [v for h in range(MS)
            for v in rms(x[h * GW:(h + 1) * GW], [1 + j for j in weights[h * GW:(h + 1) * GW]], 1e-6)]


def inject_ple(carry_rows):
    scaled, normalized = [], []
    for t in range(GT):
        embed = ple["e"][t * ME:(t + 1) * ME]
        key = ple_group_norm(matvec(ple["key"], MW, ME, embed), ple["kn"])
        query = ple_group_norm(carry_rows[t * MW:(t + 1) * MW], ple["qn"])
        value = matvec(ple["val"], GW, ME, embed)
        per_stream = [sum(key[h * GW + j] * query[h * GW + j] for j in range(GW)) / math.sqrt(GW)
                      for h in range(MS)]
        u = [sigmoid(math.copysign(math.sqrt(max(abs(a), 1e-6)), a) if a else 0) * v
             for a in per_stream for v in value]
        scaled.append(u)
        normalized.append(ple_group_norm(u, ple["cn"]))
    for t in range(GT):
        for j in range(MW):
            conv = sum(ple["conv"][j * MTAPS + k] * normalized[t - (MTAPS - 1 - k) * MDIL][j]
                       for k in range(MTAPS) if t - (MTAPS - 1 - k) * MDIL >= 0)
            carry_rows[t * MW + j] += scaled[t][j] + silu(conv)


def vendor_hyper(carry_rows, label, inject):
    hyper = dict(norm=rnd(MW, 0.3), down=rnd(MR * MW, 0.5), up=rnd(MW * MR, 0.5))
    if inject:
        hyper["inject"] = rnd(MS * MW, 0.5)
    for name, data in hyper.items():
        put(label + "." + name, data)
    inputs, gain = [], []
    for t in range(GT):
        hn = ple_group_norm(carry_rows[t * MW:(t + 1) * MW], hyper["norm"])
        low = [silu(v / MS) for v in matvec(hyper["down"], MR, MW, hn)]
        mix = [sigmoid(v) for v in matvec(hyper["up"], MW, MR, low)]
        inputs.extend(sum(mix[h * GW + j] * hn[h * GW + j] for h in range(MS)) / MS for j in range(GW))
        if inject:
            gain.extend(2 * sigmoid(v / MS) for v in matvec(hyper["inject"], MS, MW, hn))
    return inputs, gain


def write_hyper(carry_rows, output, gain):
    for t in range(GT):
        for i in range(MW):
            carry_rows[t * MW + i] += gain[t * MS + i // GW] * output[t * GW + i % GW]


carry = [x for t in range(GT) for _ in range(MS) for x in ga["x"][t * GW:(t + 1) * GW]]
for number, mixer in enumerate((delta_mixer, gated_gqa)):
    if number == 1:
        inject_ple(carry)
    inputs, gain = vendor_hyper(carry, f"mh{number}", True)
    write_hyper(carry, mixer(inputs), gain)
    inputs, gain = vendor_hyper(carry, f"mm{number}", True)
    routed, chosen = vendor_shared_moe(inputs, sw)
    put(f"mm{number}.routes", chosen, 'q')
    write_hyper(carry, routed, gain)
    put(f"mh{number}.carry", carry)
inputs, _ = vendor_hyper(carry, "mh2", False)
logits = rnd(GW * 7, 0.5)
put("mh.out", logits)
put("mh.logits", [v for t in range(GT) for v in matvec(logits, 7, GW, inputs[t * GW:(t + 1) * GW])])

with open(sys.argv[1], 'wb') as f:
    for name, kind, data in records:
        f.write(name.encode().ljust(16, b'\0') + kind.encode().ljust(4, b'\0') + struct.pack('<I', len(data)))
        f.write(struct.pack(f'<{len(data)}{"f" if kind == "f" else "Q"}', *data))
print(f'check_tech: {len(records)} records, n-gram table rows {padded}')
