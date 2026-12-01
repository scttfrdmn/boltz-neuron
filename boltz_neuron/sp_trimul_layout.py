"""SP-TUNE(trimul-layout), opt-in BOLTZ_NEURON_TRIMUL_LAYOUT=1 (W3 step 1, tutorial #80).

The split triangle multiplication (K-28, BOLTZ_NEURON_TRIMUL=split, default on trn2) runs per module as
compiled prologue + channel-major bmm + compiled epilogue; with LAYER_FUSE=pair / XLAYER / MSA_FUSE the prologue
is also inlined into the glue graphs `_tm_mid`, `_tail_plus_pro` and `_msa_mtr_opm_pro` (patches.py). The glue
graphs are ~15% of trunk device time, the bmm itself 2-3%.

Layout chain of the stock prologue (patches._tm_prologue), per module, C = c_z = 128, D = C:
    xn = LayerNorm(x)                              [B, N, N, C]   channel-last
    y  = (xn @ W_p^T) * sigmoid(xn @ W_g^T) * mask [B, N, N, 2D]  channel-last
    a  = y.permute(0, 3, 1, 2)[:, :D].reshape(B*D, N, N).contiguous()   <- transposed copy
    b  = y.permute(0, 3, 1, 2)[:, D:].reshape(B*D, N, N).contiguous()   <- transposed copy
then bmm (outgoing a @ b^T, incoming a^T @ b, both [B*D, N, N]) and the epilogue permutes o back to channel-last
for its LayerNorm over channels.

With the flag the prologue computes each half as bmm(W_half, xn^T) ([D, C] x [C, N*N] -> [B, D, N*N]), i.e. the
projections are written straight in the layout the bmm consumes and a, b are free views. Traced (make_fx), the
stock prologue is mm, mm, permute, 2 x clone; this one is 4 x bmm whose only other ops are views/expands (the
transposed xn is a contracting-dim choice, not a copy). The epilogue is unchanged (its LayerNorm reduces over
channels; removing its permute is a separate step).

Exact: every element of a and b is the same length-C dot product followed by the same elementwise ops in the
same order (p * sigmoid(g) * mask). CPU eager: bit-identical at fp32 and at bf16 for N = 32..128, c_z = 128,
through the prologue, _tm_mid, _tail_plus_pro and _msa_mtr_opm_pro (tests/test_trimul_layout.py). On device the
compiler picks the matmul tiling and fusion of each graph; the contraction is still one 128-deep fp32 PSUM
accumulation per element, so differences, if any, are expected at the last bf16 bit of a/b only (to be confirmed
with the module error vs fp32 on trn2).

Install: patches.py's graph functions resolve `_tm_prologue` as a module global when they are traced (Dynamo) or
called, so the feature replaces that one slot in every loaded copy of patches (the preamble imports it as the
top-level module `patches`; `boltz_neuron.patches` may be a second copy). Already-compiled trimul graphs are
dropped so they are re-traced with the new prologue (at install time, during apply_patches, there are none).
"""

import sys

import torch

from boltz_neuron.sp_tuning import register

_CACHES = ("_TM_COMPILED", "_XLAYER_COMPILED", "_MSA_COMPILED")


def tm_prologue_bmm_layout(x, mask, ln_w, ln_b, w_p, w_g):
    """Drop-in for patches._tm_prologue: same inputs, same (xn, a, b), a/b produced in the bmm layout."""
    import torch.nn.functional as F
    xn = F.layer_norm(x, (x.shape[-1],), ln_w, ln_b, 1e-5)
    B, N1, N2, C = xn.shape
    D = w_p.shape[0] // 2
    xt = xn.reshape(B, N1 * N2, C).transpose(1, 2)            # [B, C, N*N] view of the channel-last xn
    m = mask.reshape(B, 1, N1 * N2)

    def half(lo, hi):                                         # [B, D, N*N] contiguous -> [B*D, N, N] view
        # explicit bmm (not matmul, whose folding rules depend on strides): output is [B, D, N*N] by construction
        wp, wg = w_p[lo:hi].expand(B, hi - lo, C), w_g[lo:hi].expand(B, hi - lo, C)
        y = torch.bmm(wp, xt) * torch.sigmoid(torch.bmm(wg, xt)) * m
        return y.reshape(B * (hi - lo), N1, N2)

    return xn, half(0, D), half(D, 2 * D)


def _patch_modules():
    mods = []
    for name in ("patches", "boltz_neuron.patches"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "_tm_prologue") and mod not in mods:
            mods.append(mod)
    if not mods:
        import boltz_neuron.patches as mod
        mods.append(mod)
    return mods


def install():
    """Point every loaded patches copy at the bmm-layout prologue; return how many were patched."""
    n = 0
    for mod in _patch_modules():
        if mod._tm_prologue is not tm_prologue_bmm_layout:
            mod._sp_tm_prologue_orig = mod._tm_prologue
            mod._tm_prologue = tm_prologue_bmm_layout
            for c in _CACHES:
                getattr(mod, c, {}).clear()
        n += 1
    return n


def uninstall():
    """Restore the stock prologue (tests)."""
    for name in ("patches", "boltz_neuron.patches"):
        mod = sys.modules.get(name)
        orig = getattr(mod, "_sp_tm_prologue_orig", None) if mod is not None else None
        if orig is not None:
            mod._tm_prologue = orig
            del mod._sp_tm_prologue_orig
            for c in _CACHES:
                getattr(mod, c, {}).clear()


# "sampler-inner" is the first hook in apply_patches, after the trimul/pairformer patches are in place; this
# feature only swaps a module-level graph function, which every later trace picks up.
@register("BOLTZ_NEURON_TRIMUL_LAYOUT", "sampler-inner",
          "split trimul prologue projections written in the bmm layout (no permute/copy; exact)")
def _install(_value: str) -> str:
    n = install()
    return f"split trimul prologue -> projections straight into the bmm layout, no permute/copy (exact; {n} patches module(s))"
