"""K-24 v3 reference numerics (boltz_neuron/k24v3_ref.py; tutorial #79, plan step 2), CPU only.

Checks the fp64 reference against stock Boltz TriangleAttention and against k24_tri_attn._forward_fn's mask and
padded-row handling. Measures the v3 emulator against fp64 beside the cte-like baseline (J = 32 / 64 / 416 / 960,
start and end nodes, padded tokens as K-24 pads them). Also covers large logits at and beyond the step-1 maxima,
fully masked rows, the bound-on / bound-off equivalence under the step-1 condition, and K-62's shift helpers."""
import math

import pytest

torch = pytest.importorskip("torch")

from boltz_neuron import k24v3_ref as R  # noqa: E402

H, D = 4, 32
SCALE = 1.0 / math.sqrt(D)
# cases: J, real tokens (K-24 pads to a multiple of 32: 404 -> 416, 949 -> 960), rows i evaluated (None = all)
CASES = [(32, 28, None), (64, 60, None), (416, 404, [0, 1, 200, 403, 404, 415]), (960, 949, [0, 500, 948, 949, 959])]
V3_MAX = 0.0025          # bf16 output rounding alone gives ~0.0018 (2^-9 relative, RNE)
V3_VS_CTE = 0.6          # v3 must beat the cte-like baseline by this factor (fp32 bias vs bf16 bias / scale)
VARIANTS = [dict(bound_on=True, bound_via="pe", denom="ones"), dict(bound_on=True, bound_via="pe", denom="matmul"),
            dict(bound_on=True, bound_via="dve", denom="ones"), dict(bound_on=False, denom="ones"),
            dict(bound_on=False, denom="matmul")]


def weights(C, seed, sq=0.33, sb=0.53):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    return {"ln_w": 1 + 0.1 * r(C), "ln_b": 0.1 * r(C), "w_tri": sb * r(H, C), "w_q": sq * r(H * D, C),
            "w_k": sq * r(H * D, C), "w_v": r(H * D, C) / math.sqrt(C), "w_g": r(H * D, C) / math.sqrt(C),
            "w_o": r(C, H * D) / math.sqrt(H * D)}


def pair(J, n_real, C=32, seed=0):
    g = torch.Generator().manual_seed(1000 + seed)
    x = torch.randn(1, J, J, C, generator=g)
    tok = torch.zeros(J)
    tok[:n_real] = 1
    return x, (tok[:, None] * tok[None, :])[None]


def inputs(J, n_real, rows, starting, seed=0, **wkw):
    x, mask = pair(J, n_real, seed=seed)
    W = weights(x.shape[-1], seed, **wkw)
    ri = None if rows is None else torch.tensor(rows)
    return R.module_inputs(x, mask, W, starting, rows=ri), (x, mask, W, ri)


@pytest.mark.parametrize("starting", [True, False], ids=["start", "end"])
def test_exact_matches_stock_boltz(starting):
    tri_mod = pytest.importorskip("boltz.model.layers.triangular_attention.attention")
    C, J, n_real = 16, 40, 33
    mod = (tri_mod.TriangleAttentionStartingNode if starting else tri_mod.TriangleAttentionEndingNode)(C, D, H)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            p.copy_((1.0 if name.endswith("weight") else 0.0) + 0.1 * torch.randn(p.shape, generator=g) if p.dim() == 1
                    else torch.randn(p.shape, generator=g) / math.sqrt(p.shape[-1]))
    x, mask = pair(J, n_real, C=C)
    with torch.no_grad():
        stock = mod(x, mask=mask)
    ref = R.exact_module(x, mask, R.weights_of(mod), starting, H)
    assert R.rel_l2(stock, ref) < 1e-5
    # padded rows (both node frames): stock fp32 gives the uniform average of v, as the reference
    pr = slice(n_real, J)
    d = (stock - ref)[0, pr] if starting else (stock - ref)[0, :, pr]
    assert float(d.abs().max()) < 1e-4 * float(ref.abs().max())


@pytest.mark.parametrize("starting", [True, False], ids=["start", "end"])
def test_exact_matches_k24_forward_fn(starting, monkeypatch):
    """k24_tri_attn._forward_fn with an fp64 softmax core: the reference treats masks / padded rows as K-24 does."""
    import boltz_neuron.k24_tri_attn as K

    def core64(q, k, v, bias, scale):
        s = scale * torch.einsum("ihqd,ihkd->ihqk", q.double(), k.double()) + bias.double()[None]
        return torch.einsum("ihqk,ihkd->ihqd", torch.softmax(s, -1), v.double()).to(q.dtype)

    monkeypatch.setattr(K, "_core", core64)
    x, mask = pair(48, 41)
    W = {n: t.double() for n, t in weights(x.shape[-1], 1).items()}
    x, mask = x.double(), mask.double()
    out = K._forward_fn(x, mask, W["ln_w"], W["ln_b"], W["w_tri"], W["w_q"], W["w_k"], W["w_v"], W["w_g"], W["w_o"],
                        starting, 1e9, H, D)
    assert R.rel_l2(out, R.exact_module(x, mask, W, starting, H)) < 1e-6


@pytest.mark.parametrize("starting", [True, False], ids=["start", "end"])
@pytest.mark.parametrize("J,n_real,rows", CASES, ids=[f"J{c[0]}" for c in CASES])
def test_accuracy_vs_fp64(J, n_real, rows, starting):
    (q, k, v, g, tri, tok, rr), (x, mask, W, ri) = inputs(J, n_real, rows, starting)
    assert int(tok.sum()) == n_real and (not bool(rr.all()) or rows is not None)
    ref = R.exact(q, k, v, g, tri, tok, rr, H)
    cte = R.rel_l2(R.cte_like(q, k, v, g, tri, tok, rr, H), ref)
    assert cte < 0.0135
    for var in VARIANTS:
        o = R.v3(q, k, v, g, tri, tok, rr, H, **var)
        e = R.rel_l2(o, ref)
        assert bool(torch.isfinite(o).all())
        assert e < V3_MAX and e < V3_VS_CTE * cte, (var, e, cte)
    if J in (416, 960):     # module level (bf16 LayerNorm / projections / linear_o, as the device): the 0.015 gate
        q6, k6, v6, g6, tri6, tok6, rr6 = R.module_inputs(x.double(), mask.double(),
                                                          {n: t.double() for n, t in W.items()}, starting,
                                                          dtype=torch.float64, rows=ri)
        ref_mod = torch.nn.functional.linear(R.exact(q6, k6, v6, g6, tri6, tok6, rr6, H), W["w_o"].double())
        o = torch.nn.functional.linear(R.v3(q, k, v, g, tri, tok, rr, H), W["w_o"].to(torch.bfloat16))
        oc = torch.nn.functional.linear(R.cte_like(q, k, v, g, tri, tok, rr, H), W["w_o"].to(torch.bfloat16))
        assert R.rel_l2(o, ref_mod) < 0.015 and R.rel_l2(o, ref_mod) <= R.rel_l2(oc, ref_mod) * 1.001


@pytest.mark.parametrize("J,n_real,rows", CASES[1:], ids=[f"J{c[0]}" for c in CASES[1:]])
def test_o_bf16(J, n_real, rows):
    """o_bf16=True (the kernel's pv="vstat": O and l rounded to bf16 before 1 / l, padded rows too) stays within 2x the
    default emulator's error against fp64 and changes only the core's last bits."""
    (q, k, v, g, tri, tok, rr), _ = inputs(J, n_real, rows, True)
    assert not bool(rr.all())                           # a padded row is in every case
    ref = R.exact(q, k, v, g, tri, tok, rr, H, g_pre=True)
    a = R.v3(q, k, v, g, tri, tok, rr, H, shift="row", g_pre=True)
    b, db = R.v3(q, k, v, g, tri, tok, rr, H, shift="row", g_pre=True, o_bf16=True, detail=True)
    ea, eb = R.rel_l2(a, ref), R.rel_l2(b, ref)
    assert bool(torch.isfinite(b).all()) and not torch.equal(a, b)
    assert eb <= 2.0 * ea and eb < 2 * V3_MAX, (ea, eb)
    assert R.rel_l2(b, a) < 4e-3 and R.rel_l2(b[~rr], a[~rr]) < 4e-3
    core = db["core"]                                   # o of real rows: num_bf16 / l_bf16 vs fp32
    _, da = R.v3(q, k, v, g, tri, tok, rr, H, shift="row", g_pre=True, detail=True)
    assert float(((core - da["core"]).abs() / da["core"].abs().clamp(min=1e-30)).max()) <= 2.0 ** -7


def test_denominator_forms_agree():
    (q, k, v, g, tri, tok, rr), _ = inputs(416, 404, [0, 403, 404], True)
    a, da = R.v3(q, k, v, g, tri, tok, rr, H, denom="ones", detail=True)
    b, db = R.v3(q, k, v, g, tri, tok, rr, H, denom="matmul", detail=True)
    assert float(((da["l"] - db["l"]) / da["l"]).abs().max()) < 1e-6
    assert float((a.float() - b.float()).abs().max()) <= 2.0 ** -8 * float(a.float().abs().max())


def aligned(J, n_real, rows, qk_target, b_extra, bias_range, seed=0):
    """Large logits with exact control. Keys are unit vectors in the first D / 2 dimensions, with |k| in [1, 1.1].
    Every query points at one real key, so scale q.k = qk_target |k|. Its b_extra component lies in the last D / 2
    dimensions, orthogonal to every key, so it raises B = scale |q| max |k| = sqrt(qk_target^2 + b_extra^2) max |k|
    but no score. tri is uniform over bias_range (bf16)."""
    g = torch.Generator().manual_seed(seed)
    I = len(rows)
    u = torch.randn(I, J, H, D, generator=g)
    u[..., D // 2:] = 0
    u = u / u.norm(dim=-1, keepdim=True)
    idx = torch.randint(0, n_real, (I, J, H), generator=g)
    uk = torch.gather(u, 1, idx[..., None].expand(I, J, H, D))
    n = torch.randn(I, J, H, D, generator=g)
    n[..., :D // 2] = 0
    n = n / n.norm(dim=-1, keepdim=True)
    q = (qk_target * uk + b_extra * n) / SCALE
    k = u * (1 + 0.1 * torch.rand(I, J, H, 1, generator=g))
    tri = (torch.rand(J, J, H, generator=g) - 0.5) * bias_range
    v = torch.randn(I, J, H * D, generator=g)
    gg = torch.sigmoid(torch.randn(I, J, H * D, generator=g))
    tok = torch.zeros(J, dtype=torch.bool)
    tok[:n_real] = True
    rr = torch.tensor([r < n_real for r in rows])
    bf = torch.bfloat16
    return (q.reshape(I, J, H * D).to(bf), k.reshape(I, J, H * D).to(bf), v.to(bf), gg.to(bf), tri.to(bf), tok, rr)


def test_stress_step1_maxima():
    """At the step-1 maxima on real trunk activations: B up to 93, exc (row max - max bias) up to 87.5 and bias range
    up to 22.5, all at T1061's MSA-module layer 3, start node, pass 0. The bound keeps every exp argument in
    [-gap, 0], and with it v3 is exact to bf16 level. Without the bound the largest argument reaches ~87, which
    leaves no headroom below fp32 / bf16 overflow (88.7). A constant offset of 40 folded into the resident bias
    (bound off) restores the headroom on both sides."""
    q, k, v, g, tri, tok, rr = aligned(960, 949, [0, 300, 948, 950], qk_target=79.0, b_extra=30.0, bias_range=24.0)
    b = R.bound(q.float(), k.float(), tok, H)
    assert float(b.max()) > 92.0
    ref = R.exact(q, k, v, g, tri, tok, rr, H)
    cte = R.rel_l2(R.cte_like(q, k, v, g, tri, tok, rr, H), ref)
    for var in VARIANTS[:3] + [dict(bound_on=False, offset=40.0)]:
        o, d = R.v3(q, k, v, g, tri, tok, rr, H, detail=True, **var)
        assert bool(torch.isfinite(o).all())
        assert R.rel_l2(o, ref) < max(V3_MAX, cte), (var, R.rel_l2(o, ref), cte)
        am = d["arg_max"][rr]
        assert float(am.max()) < 50.0 and float(am.min()) > -87.0
    _, d = R.v3(q, k, v, g, tri, tok, rr, H, bound_on=False, detail=True)
    assert float(d["arg_max"][rr].max()) > 84.0                                # offset 0: within ~4 of overflow


def test_stress_bound_underflow_and_k62_margin():
    """q with a large component orthogonal to every key (B ~ 110 against an attained scale q.k ~ 10). The bound
    overshoots the row max by more than 87, so with offset 0 every exp of the row underflows: l = 0 and the output is
    0. K-62's margin 60 (offset -60) and the bound-off shift both stay exact. This is the failure mode step 1 checks
    on real activations (gap > ~80)."""
    q, k, v, g, tri, tok, rr = aligned(416, 404, [0, 100, 403], qk_target=10.0, b_extra=100.0, bias_range=20.0)
    ref = R.exact(q, k, v, g, tri, tok, rr, H)
    o, d = R.v3(q, k, v, g, tri, tok, rr, H, bound_on=True, detail=True)
    assert float(d["arg_max"].max()) < -87.0 and float(d["l"].max()) == 0.0
    assert R.rel_l2(o, ref) > 0.99 and bool(torch.isfinite(o).all())         # guarded: 0, not NaN
    o, d = R.v3(q, k, v, g, tri, tok, rr, H, bound_on=True, l_floor=None, detail=True)
    assert bool(torch.isnan(o).any())                                          # unguarded: 0 / 0
    assert R.rel_l2(R.v3(q, k, v, g, tri, tok, rr, H, bound_on=True, offset=-60.0), ref) < V3_MAX
    assert R.rel_l2(R.v3(q, k, v, g, tri, tok, rr, H, bound_on=False), ref) < V3_MAX


def test_stress_nobound_overflow():
    """Aligned q.k ~ 100 (exc ~ 100 > 88.7): without the bound term exp overflows to inf and the row is NaN; the
    bound keeps the largest argument <= 0."""
    q, k, v, g, tri, tok, rr = aligned(416, 404, [0, 403], qk_target=100.0, b_extra=5.0, bias_range=4.0)
    ref = R.exact(q, k, v, g, tri, tok, rr, H)
    o = R.v3(q, k, v, g, tri, tok, rr, H, bound_on=False)
    assert not bool(torch.isfinite(o).all())
    assert R.rel_l2(R.v3(q, k, v, g, tri, tok, rr, H, bound_on=True), ref) < V3_MAX


def test_padded_rows():
    """Rows i with no real key (padded tokens) give the uniform average of v (stock fp32 / K-24), finite."""
    (q, k, v, g, tri, tok, rr), _ = inputs(64, 52, None, False)
    assert int((~rr).sum()) == 12
    ref = R.exact(q, k, v, g, tri, tok, rr, H)
    for var in VARIANTS:
        o = R.v3(q, k, v, g, tri, tok, rr, H, **var)
        assert bool(torch.isfinite(o).all())
        assert R.rel_l2(o[~rr], ref[~rr]) < V3_MAX


def test_fully_masked_call():
    """Every token masked: every row padded. Output = mean(v) * g; the core stays finite (l = 0 is guarded); without
    the guard the core is NaN, and only the padded-row select keeps the output finite."""
    (q, k, v, g, tri, tok, rr), _ = inputs(32, 0, None, True)
    assert not bool(tok.any()) and not bool(rr.any())
    ref = R.exact(q, k, v, g, tri, tok, rr, H)
    for var in VARIANTS:
        o, d = R.v3(q, k, v, g, tri, tok, rr, H, detail=True, **var)
        assert bool(torch.isfinite(o).all()) and bool(torch.isfinite(d["core"]).all())
        assert R.rel_l2(o, ref) < V3_MAX
    o, d = R.v3(q, k, v, g, tri, tok, rr, H, l_floor=None, detail=True)
    assert bool(torch.isnan(d["core"]).all()) and bool(torch.isfinite(o).all())


def test_masked_keys_do_not_leak():
    """Keys masked out of the shared bias (padded tokens) do not touch real rows, with either stabiliser: the bound
    uses max |k| over real keys only."""
    (q, k, v, g, tri, tok, rr), _ = inputs(64, 50, None, True)
    k2, v2 = k.clone(), v.clone()
    k2[:, 50:] = 30.0
    v2[:, 50:] = 1e4
    for bo in (True, False):
        o = R.v3(q, k, v, g, tri, tok, rr, H, bound_on=bo)
        o2 = R.v3(q, k2, v2, g, tri, tok, rr, H, bound_on=bo)
        assert torch.equal(o[rr], o2[rr])


def test_bound_equivalence_under_step1_condition():
    """Whenever scale |q| max |k| <= 40 (the design's condition for dropping the bound term), v3 with and without it
    agree to bf16 rounding of P, and both match fp64 equally well."""
    (q, k, v, g, tri, tok, rr), _ = inputs(416, 404, [0, 1, 200, 403, 404], True, sq=0.25)
    b = R.bound(q.float(), k.float(), tok, H)
    assert float(b.max()) <= 40.0
    ref = R.exact(q, k, v, g, tri, tok, rr, H)
    on, don = R.v3(q, k, v, g, tri, tok, rr, H, bound_on=True, detail=True)
    off, doff = R.v3(q, k, v, g, tri, tok, rr, H, bound_on=False, detail=True)
    assert float(don["arg_max"].max()) <= 1e-3 and float(doff["arg_max"].max()) <= 40.0
    assert R.rel_l2(on, off) < 3e-3
    assert float((on == off).float().mean()) > 0.6          # bitwise-equal bf16 outputs (measured 0.74)
    assert abs(R.rel_l2(on, ref) - R.rel_l2(off, ref)) < 2e-4


def test_k62_helpers_agree_with_v3_shift():
    """The emulator's stabiliser is K-62's: bound() = scale * (shift_bound(margin 0) - max bias'), and with the bound
    on (offset 0) the largest exp argument of each row is -scale * (ub - row max), i.e. -shift_gap."""
    k62 = R.k62_torch_helpers()
    q, k, v, g, tri, tok, rr = aligned(128, 120, [0, 1, 2, 3], qk_target=20.0, b_extra=20.0, bias_range=10.0)
    I = q.shape[0]
    qh, kh = R.split_heads(q, H).float(), R.split_heads(k, H).float()            # [I, H, J, D]
    qT = qh.transpose(0, 1).reshape(H * I, -1, D).transpose(1, 2)               # head-major [B, D, J]
    kT = kh.transpose(0, 1).reshape(H * I, -1, D).transpose(1, 2)
    bs = R.full_bias(tri, tok) / SCALE
    kT_real = kT * tok.float()[None, None, :]                                    # K-62 takes max |k| over all keys
    ub = k62["shift_bound"](qT, kT_real, bs, H, SCALE, margin=0.0)              # [B, J]
    mb = bs.amax(-1).repeat_interleave(I, 0)
    b = R.bound(q.float(), k.float(), tok, H).transpose(0, 1).reshape(H * I, -1)
    assert float((SCALE * (ub - mb) - b).abs().max()) < 1e-3
    _, d = R.v3(q, k, v, g, tri, tok, rr, H, bound_on=True, bound_via="dve", detail=True)
    gap = k62["shift_gap"](qT, kT_real, bs, H, SCALE)
    assert abs(-float(d["arg_max"].min()) - gap) < 0.05
