"""
Boltz-2 source patches for bf16 inference on AWS Neuron (used by boltz_neuron.preamble).

`apply_patches(dtype, compile_safe)` installs monkey-patches on Boltz-2 classes so that:

  1. the model runs in bf16 end to end: internal `.float()` casts and fp32 autocast islands
     are removed, and every boundary where Boltz builds fp32 tensors is cast to the active dtype;
  2. the diffusion score model traces cleanly under torch.compile (source-level patches,
     because Dynamo does not see a runtime `Tensor.float` override in every path);
  3. a few inference-only shortcuts are applied (eval-mode dropout as a scalar, empty-template
     skip), and the steering potentials stay fp32-safe when fk_steering is enabled.

Kept in fp32: the weighted_rigid_align SVD and the sigma schedule.

`apply_load_patches()` makes torch.load accept the Boltz checkpoint (weights_only=False plus an
omegaconf allowlist) and tolerates newer checkpoint kwargs.

Optional, off by default:
  BOLTZ_TRIMUL_KCHUNK=<k>          split the triangle-multiplication contraction into k-sized chunks
  BOLTZ_FIX_MAX_PARALLEL_SAMPLES=1 treat --max_parallel_samples as a per-chunk cap (default on trn2, see preamble)
"""

import os

import torch
import torch.nn.functional as F  # noqa: F401  (kept: closures below resolve F the same way)

_ORIGINAL_TENSOR_FLOAT = torch.Tensor.float

# WORKAROUND(lnc2-atom-fusion): on trn2 at LNC=2 (SDK 2.33, neuronx-cc 2.28), when the atom<->token bmm
# (one-hot atom_to_token matrix) is compiled into the same graph as the windowed AtomTransformer key
# gather that follows it, the compiled diffusion score model returns wrong values at some atom counts
# (e.g. 5,952-6,400 atoms, not 4,096 or 8,192): ~25% error in one denoising step, and 760-residue
# proteins land 1.6-2.2 A from the crystal instead of 0.6-0.9 A. Each half compiled alone is correct.
# A graph break between them restores accuracy at no measured speed cost. On by default only on trn2 at
# LNC=2 (the preamble sets it); BOLTZ_NEURON_ATOM_GRAPH_BREAK=0/1 overrides.
_ATOM_GRAPH_BREAK = os.environ.get("BOLTZ_NEURON_ATOM_GRAPH_BREAK", "0") == "1"
# K-54: above this many tokens (pair tensor side), every fast trunk path (split triangle multiplication, K-24
# attention, fused layer / cross-layer / MSA graphs) steps aside for the stock op-by-op path, which keeps fewer large
# intermediates live: one 24 GB core then fits 1,408 tokens at 1 sample instead of 1,152. 0 = off.
_STOCK_ABOVE_N = int(os.environ.get("BOLTZ_NEURON_STOCK_ABOVE_N", "0"))


# K-56: with an MSA the fast path fits less (K-55: depth 2,048 fails at 1,152 tokens on the fast path, passes at
# 1,216 on the stock path). BOLTZ_NEURON_STOCK_ABOVE_N_MSA=<n> applies instead when the current prediction's MSA depth
# is >= BOLTZ_NEURON_STOCK_MSA_DEPTH (MSAModule.forward records the depth for the prediction).
_STOCK_ABOVE_N_MSA = int(os.environ.get("BOLTZ_NEURON_STOCK_ABOVE_N_MSA", "0"))
_STOCK_MSA_DEPTH = int(os.environ.get("BOLTZ_NEURON_STOCK_MSA_DEPTH", "256"))
# K-56: OuterProductMean in hidden-channel chunks (stock's chunk_size_outer_product path) above this many tokens:
# the unchunked [N, N, 1024] intermediate is the allocation that fails at MSA depth >= 4,096. Only with an MSA
# (depth >= BOLTZ_NEURON_STOCK_MSA_DEPTH), so inputs without an MSA are unchanged.
_OPM_CHUNK = int(os.environ.get("BOLTZ_NEURON_OPM_CHUNK", "0"))
_OPM_CHUNK_MIN_N = int(os.environ.get("BOLTZ_NEURON_OPM_CHUNK_MIN_N", "512"))
_CUR_MSA_DEPTH = [0]


# K-57: the stock layers are 2.1-2.3x slower than the fast path where the fast path fits (depth 2,048: 640 tokens
# 56.5 vs 26.4 s, 768 tokens 106.5 vs 45.8 s), so the low threshold applies only to deep MSAs.
# BOLTZ_NEURON_STOCK_ABOVE_N_MSA_DEEP=<n> for depth >= BOLTZ_NEURON_STOCK_MSA_DEPTH_DEEP; STOCK_ABOVE_N_MSA below that.
_STOCK_ABOVE_N_MSA_DEEP = int(os.environ.get("BOLTZ_NEURON_STOCK_ABOVE_N_MSA_DEEP", "0"))
_STOCK_MSA_DEPTH_DEEP = int(os.environ.get("BOLTZ_NEURON_STOCK_MSA_DEPTH_DEEP", "4096"))


def _stock_threshold():
    d = _CUR_MSA_DEPTH[0]
    if _STOCK_ABOVE_N_MSA_DEEP > 0 and d >= _STOCK_MSA_DEPTH_DEEP:
        return _STOCK_ABOVE_N_MSA_DEEP
    if _STOCK_ABOVE_N_MSA > 0 and d >= _STOCK_MSA_DEPTH:
        return _STOCK_ABOVE_N_MSA
    return _STOCK_ABOVE_N


def _big(x):
    t = _stock_threshold()
    return t > 0 and x.dim() >= 3 and x.shape[-2] > t
_DROP_CONF_LOGITS = os.environ.get("BOLTZ_NEURON_DROP_CONF_LOGITS", "0") == "1"   # K-51 (preamble sets 1 on trn2)
# Tested alternative, NOT sufficient on the real model: pass atom_to_token to the compiled graph already
# as bf16 (the standalone repro passes with it, the real model is still wrong). Off by default.
_PRECAST_A2T = os.environ.get("BOLTZ_NEURON_PRECAST_A2T", "0") == "1"


_ACTIVE_DTYPE: "torch.dtype | None" = None

# SP-TUNE(cast-once), fork scttfrdmn/boltz-neuron, opt-in (default off: as-published behaviour unchanged).
# preconditioned_network_forward re-casts every fp32 tensor in network_condition_kwargs (s_inputs, s_trunk,
# the diffusion conditioning and the whole feats dict) to the active dtype on every denoising call: dozens
# of eager device casts per step, 200 steps per structure. Boltz passes the same tensor objects on every
# step of one sample() call, so each cast is computed once and reused while the source tensor is
# unchanged (same object, same in-place version counter). The cache is dropped whenever the feats dict
# changes (a new sample() call / target). Exact: a cast of an unchanged tensor is deterministic.
_CAST_ONCE = os.environ.get("BOLTZ_NEURON_CAST_ONCE", "0") == "1"

# SP-TUNE(null-guidance), opt-in BOLTZ_NEURON_SKIP_NULL_GUIDANCE=1.
# Boltz-2's predict defaults turn contact guidance on (main.py BoltzSteeringParams.contact_guidance_update=True,
# num_gd_steps=20), and the preamble's steering-off clears only fk_steering and physical_guidance_update. Without
# contact/pocket constraints and forced templates, ContactPotentital and TemplateReferencePotential have no terms
# (Potential.compute_gradient: index.shape[1] == 0 -> zeros), so the 20-step loop of every diffusion step adds
# exactly 0 to the denoised coordinates: ~80-100 small eager device launches per step for nothing. With the flag,
# AtomDiffusion.sample runs with contact_guidance_update=False for such inputs only, and only while fk_steering
# and physical_guidance_update are both off. Exact: the skipped update is identically zero and draws no random numbers.
_SKIP_NULL_GUIDANCE = os.environ.get("BOLTZ_NEURON_SKIP_NULL_GUIDANCE", "0") == "1"


def _contact_guidance_is_null(feats):
    """True when the contact-guidance potentials have no terms for `feats` (stock compute_args returns empty)."""
    if not isinstance(feats, dict):
        return False
    cpi = feats.get("contact_pair_index")  # ContactPotentital: index = feats["contact_pair_index"][0], [2, P]
    if cpi is None or cpi.dim() != 3 or cpi.shape[-1] != 0:
        return False
    if "template_mask_cb" in feats and "template_force" in feats:  # TemplateReferencePotential
        tf = feats["template_force"]
        if tf.dtype != torch.bool or bool(tf.any()):
            return False
    return True


def _make_null_guidance_skip(orig_sample):
    """Wrap AtomDiffusion.sample: contact guidance off when it would add exactly zero."""

    def _sample(self, *a, **kw):
        sa = kw.get("steering_args")
        if (isinstance(sa, dict) and sa.get("contact_guidance_update") and not sa.get("fk_steering")
                and not sa.get("physical_guidance_update") and _contact_guidance_is_null(kw.get("feats"))):
            kw["steering_args"] = {**sa, "contact_guidance_update": False}
            if not _sample.skipped:
                print("[boltz-neuron] contact guidance skipped: no contacts or forced templates "
                      "(BOLTZ_NEURON_SKIP_NULL_GUIDANCE=1)", flush=True)
            _sample.skipped += 1
        return orig_sample(self, *a, **kw)

    _sample.skipped = 0
    _sample.__wrapped__ = orig_sample
    return _sample


class _CastCache:
    """Per-sample cache of dtype casts keyed by source-tensor identity and version."""

    def __init__(self):
        self.owner = None  # id() of the feats dict the entries belong to
        self.entries = {}  # id(src) -> (src, src._version, cast)
        self.hits = 0
        self.misses = 0

    def reset_if_new(self, feats):
        key = id(feats) if feats is not None else None
        if key != self.owner:
            self.owner, self.entries = key, {}

    @staticmethod
    def _stamp(v):
        # Inference tensors (Boltz predicts under torch.inference_mode) have no version counter; they cannot
        # be modified in place outside inference mode, and these inputs are never modified while sampling,
        # so identity + storage pointer identify them. Ordinary tensors also check the version counter.
        try:
            ver = v._version
        except RuntimeError:
            ver = None
        return (v.data_ptr(), ver)

    def cast(self, v, dtype):
        e = self.entries.get(id(v))
        if e is not None and e[0] is v and e[1] == self._stamp(v) and e[2].dtype == dtype:
            self.hits += 1
            return e[2]
        out = v.to(dtype)
        self.entries[id(v)] = (v, self._stamp(v), out)
        self.misses += 1
        return out


_CAST_CACHE = _CastCache()


def _tri_mul_out_forward_clean(self, x: torch.Tensor, mask: torch.Tensor, use_kernels: bool = False) -> torch.Tensor:
    """Clean forward for TriangleMultiplicationOutgoing:
       - honors active dtype (no defensive .float() cast on the einsum)
       - use_kernels is ignored (we handle kernel selection at outer layer)
    """
    # Input norm + gating
    x = self.norm_in(x)
    x_in = x
    x = self.p_in(x) * self.g_in(x).sigmoid()
    x = x * mask.unsqueeze(-1)

    # Split -- KEEP in active dtype (no .float())
    a, b = torch.chunk(x, 2, dim=-1)

    # Triangular projection einsum
    x = torch.einsum("bikd,bjkd->bijd", a, b)

    # Output gating
    x = self.p_out(self.norm_out(x)) * self.g_out(x_in).sigmoid()
    return x


def _tri_mul_in_forward_clean(self, x: torch.Tensor, mask: torch.Tensor, use_kernels: bool = False) -> torch.Tensor:
    """Clean forward for TriangleMultiplicationIncoming (same as outgoing but einsum order differs)."""
    x = self.norm_in(x)
    x_in = x
    x = self.p_in(x) * self.g_in(x).sigmoid()
    x = x * mask.unsqueeze(-1)

    a, b = torch.chunk(x, 2, dim=-1)

    x = torch.einsum("bkid,bkjd->bijd", a, b)

    x = self.p_out(self.norm_out(x)) * self.g_out(x_in).sigmoid()
    return x


# --- K-28: triangle multiplication as compiled prologue + bmm + compiled epilogue (default on trn2) ---
# Op-by-op eager (shipped before) dispatches ~12 graphs per module; the whole module in one compiled graph is 20-100x
# slower (the compiler lowers the [N,N,128] x [N,N,128] contraction badly). Splitting at the contraction gives two
# small compiled graphs and one batched matmul over channels: 1.4x at 384 tokens, 1.5x at 704, 2.3-2.6x at 1,024
# (trn2.3xlarge, SDK 2.33, real weights; rel vs fp32 0.0075-0.0083 vs 0.0078-0.0087 eager). Same math as stock.
_TM_COMPILED = {}


def _tm_prologue(x, mask, ln_w, ln_b, w_p, w_g):
    import torch.nn.functional as F
    xn = F.layer_norm(x, (x.shape[-1],), ln_w, ln_b, 1e-5)
    y = F.linear(xn, w_p) * torch.sigmoid(F.linear(xn, w_g)) * mask.unsqueeze(-1)
    D = y.shape[-1] // 2
    ab = y.permute(0, 3, 1, 2)                                   # [B, 2D, N, N] channel-major
    B = x.shape[0]
    return xn, ab[:, :D].reshape(B * D, *ab.shape[2:]).contiguous(), ab[:, D:].reshape(B * D, *ab.shape[2:]).contiguous()


def _tm_epilogue(o_cm, xn, ln_w, ln_b, w_po, w_go):
    import torch.nn.functional as F
    B = xn.shape[0]
    o = o_cm.view(B, -1, *o_cm.shape[1:]).permute(0, 2, 3, 1)  # [B, N, N, D]
    return F.linear(F.layer_norm(o, (o.shape[-1],), ln_w, ln_b, 1e-5), w_po) * torch.sigmoid(F.linear(xn, w_go))


def _tm_epilogue_res(o_cm, xn, ln_w, ln_b, w_po, w_go, res):
    return res + _tm_epilogue(o_cm, xn, ln_w, ln_b, w_po, w_go)


def _tm_mid(o_cm, xn, ln_w, ln_b, w_po, w_go, res, mask, ln_w2, ln_b2, w_p2, w_g2):
    """trimul_out epilogue + residual + trimul_in prologue in ONE graph (K-31 'pair' fusion)."""
    z = res + _tm_epilogue(o_cm, xn, ln_w, ln_b, w_po, w_go)
    xn2, a2, b2 = _tm_prologue(z, mask, ln_w2, ln_b2, w_p2, w_g2)
    return z, xn2, a2, b2


def _tm_pair_forward(lay, z, mask):
    """tri_mul_out then tri_mul_in (both with residual) as 3 graphs + 2 bmm (was 4 graphs + 2 bmm + 2 adds)."""
    to, ti = lay.tri_mul_out, lay.tri_mul_in
    key = ("pair", tuple(z.shape), z.dtype)
    fns = _TM_COMPILED.get(key)
    if fns is None:
        c = lambda f: torch.compile(f, backend="neuron", fullgraph=True, dynamic=False)
        fns = _TM_COMPILED[key] = (c(_tm_prologue), c(_tm_mid), c(_tm_epilogue_res))
    cp, cm, ce = fns
    m = mask.to(z.dtype)
    xn, a, b = cp(z, m, to.norm_in.weight, to.norm_in.bias, to.p_in.weight, to.g_in.weight)
    o = torch.bmm(a, b.transpose(1, 2))
    z, xn2, a2, b2 = cm(o, xn, to.norm_out.weight, to.norm_out.bias, to.p_out.weight, to.g_out.weight, z, m,
                        ti.norm_in.weight, ti.norm_in.bias, ti.p_in.weight, ti.g_in.weight)
    o2 = torch.bmm(a2.transpose(1, 2), b2)
    return ce(o2, xn2, ti.norm_out.weight, ti.norm_out.bias, ti.p_out.weight, ti.g_out.weight, z)


def _tm_split_forward(self, x, mask, outgoing, residual=False):
    if x.device.type == "neuron" and _big(x):
        o = (_tri_mul_out_forward_clean if outgoing else _tri_mul_in_forward_clean)(self, x, mask)
        return x + o if residual else o
    if x.device.type != "neuron":
        return (_tri_mul_out_forward_clean if outgoing else _tri_mul_in_forward_clean)(self, x, mask)
    key = (tuple(x.shape), x.dtype, bool(residual))
    fns = _TM_COMPILED.get(key)
    if fns is None:
        fns = _TM_COMPILED[key] = (torch.compile(_tm_prologue, backend="neuron", fullgraph=True, dynamic=False),
                                   torch.compile(_tm_epilogue_res if residual else _tm_epilogue, backend="neuron",
                                                 fullgraph=True, dynamic=False))
    cp, ce = fns
    xn, a, b = cp(x, mask.to(x.dtype), self.norm_in.weight, self.norm_in.bias, self.p_in.weight, self.g_in.weight)
    # outgoing: o[d,i,j] = sum_k a[d,i,k] b[d,j,k];  incoming: o[d,i,j] = sum_k a[d,k,i] b[d,k,j]
    o = torch.bmm(a, b.transpose(1, 2)) if outgoing else torch.bmm(a.transpose(1, 2), b)
    W = (self.norm_out.weight, self.norm_out.bias, self.p_out.weight, self.g_out.weight)
    return ce(o, xn, *W, x) if residual else ce(o, xn, *W)


def _tri_mul_out_forward_split(self, x, mask, use_kernels=False):
    return _tm_split_forward(self, x, mask, True)


def _tri_mul_in_forward_split(self, x, mask, use_kernels=False):
    return _tm_split_forward(self, x, mask, False)


def _tri_mul_kchunked_einsum(a, b, direction, k_chunk):
    """Accumulate the tri_mul einsum over the contraction axis k in chunks.

    a, b: [B, N, N, D] (the two halves of the gate product, already split).
    direction: 'out' -> contract axis 2 (k in a[b,i,k,d], b[b,j,k,d]).
               'in'  -> contract axis 1 (k in a[b,k,i,d], b[b,k,j,d]).
    Returns [B, N, N, D].
    """
    import torch
    B, d0, d1, D = a.shape
    # k is the contraction axis
    if direction == "out":
        # "bikd,bjkd->bijd": k is axis 2
        N = a.shape[2]
        i_ax = 1
    else:
        # "bkid,bkjd->bijd": k is axis 1
        N = a.shape[1]
        i_ax = 2

    out = None
    for ks in range(0, N, k_chunk):
        ke = min(ks + k_chunk, N)
        if direction == "out":
            a_c = a[:, :, ks:ke, :]
            b_c = b[:, :, ks:ke, :]
            part = torch.einsum("bikd,bjkd->bijd", a_c, b_c)
        else:
            a_c = a[:, ks:ke, :, :]
            b_c = b[:, ks:ke, :, :]
            part = torch.einsum("bkid,bkjd->bijd", a_c, b_c)
        out = part if out is None else out + part
    return out


def _tri_mul_out_forward_kchunk(self, x, mask, use_kernels=False):
    import os, torch
    k_chunk = int(os.environ.get("BOLTZ_TRIMUL_KCHUNK", "0") or "0")
    x = self.norm_in(x)
    x_in = x
    x = self.p_in(x) * self.g_in(x).sigmoid()
    x = x * mask.unsqueeze(-1)
    a, b = torch.chunk(x, 2, dim=-1)
    if k_chunk and not self.training:
        x = _tri_mul_kchunked_einsum(a, b, "out", k_chunk)
    else:
        x = torch.einsum("bikd,bjkd->bijd", a, b)
    x = self.p_out(self.norm_out(x)) * self.g_out(x_in).sigmoid()
    return x


def _tri_mul_in_forward_kchunk(self, x, mask, use_kernels=False):
    import os, torch
    k_chunk = int(os.environ.get("BOLTZ_TRIMUL_KCHUNK", "0") or "0")
    x = self.norm_in(x)
    x_in = x
    x = self.p_in(x) * self.g_in(x).sigmoid()
    x = x * mask.unsqueeze(-1)
    a, b = torch.chunk(x, 2, dim=-1)
    if k_chunk and not self.training:
        x = _tri_mul_kchunked_einsum(a, b, "in", k_chunk)
    else:
        x = torch.einsum("bkid,bkjd->bijd", a, b)
    x = self.p_out(self.norm_out(x)) * self.g_out(x_in).sigmoid()
    return x


def _attention_pair_bias_v1_forward_clean(self, s, z, mask, multiplicity=1,
                                           to_keys=None, model_cache=None):
    """Clean forward for v1 AttentionPairBias: drops the fp32 autocast island.

    Signature matches boltz.model.layers.attention.AttentionPairBias.forward exactly.
    """
    B = s.shape[0]

    # Initial layer norm (v1-only)
    if self.initial_norm:
        s = self.norm_s(s)

    if to_keys is not None:
        k_in = to_keys(s)
        mask = to_keys(mask.unsqueeze(-1)).squeeze(-1)
    else:
        k_in = s

    q = self.proj_q(s).view(B, -1, self.num_heads, self.head_dim)
    k = self.proj_k(k_in).view(B, -1, self.num_heads, self.head_dim)
    v = self.proj_v(k_in).view(B, -1, self.num_heads, self.head_dim)

    # Cached z projection (during diffusion roll-out)
    if model_cache is None or "z" not in model_cache:
        z = self.proj_z(z)
        if model_cache is not None:
            model_cache["z"] = z
    else:
        z = model_cache["z"]
    z = z.repeat_interleave(multiplicity, 0)

    g = self.proj_g(s).sigmoid()

    # Attention -- keep in active dtype, no autocast, no .float()
    attn = torch.einsum("bihd,bjhd->bhij", q, k)
    attn = attn / (self.head_dim ** 0.5) + z
    attn = attn + (1 - mask[:, None, None]) * -self.inf
    # Softmax may upcast to fp32 internally under Dynamo. Cast back to v's
    # dtype to keep the downstream attn @ v matmul dtype-consistent.
    attn = attn.softmax(dim=-1).to(v.dtype)
    o = torch.einsum("bhij,bjhd->bihd", attn, v)

    o = o.reshape(B, -1, self.c_s)
    o = self.proj_o(g * o)
    return o


def _attention_pair_bias_v2_forward_clean(self, s, z, mask, k_in, multiplicity=1):
    """Clean forward for v2 AttentionPairBias: drops the fp32 autocast island."""
    B = s.shape[0]

    q = self.proj_q(s).view(B, -1, self.num_heads, self.head_dim)
    k = self.proj_k(k_in).view(B, -1, self.num_heads, self.head_dim)
    v = self.proj_v(k_in).view(B, -1, self.num_heads, self.head_dim)

    # v2 has a compute_pair_bias flag; proj_z is either LayerNorm+Linear+Rearrange or just Rearrange
    bias = self.proj_z(z)
    bias = bias.repeat_interleave(multiplicity, 0)

    g = self.proj_g(s).sigmoid()

    attn = torch.einsum("bihd,bjhd->bhij", q, k)
    attn = attn / (self.head_dim ** 0.5) + bias
    attn = attn + (1 - mask[:, None, None]) * -self.inf
    # Softmax may upcast to fp32 internally under Dynamo. Cast back to v's
    # dtype to keep the downstream attn @ v matmul dtype-consistent.
    attn = attn.softmax(dim=-1).to(v.dtype)
    o = torch.einsum("bhij,bjhd->bihd", attn, v)

    o = o.reshape(B, -1, self.c_s)
    o = self.proj_o(g * o)
    return o


def _pairformer_layer_forward_clean(self, s, z, mask=None, pair_mask=None,
                                     chunk_size_tri_attn=None, use_kernels=False,
                                     use_cuequiv_mul=False, use_cuequiv_attn=False):
    """Clean PairformerLayer.forward: no dropout, no autocast, no .float() casts.

    Runs everything in whatever dtype the inputs arrive at. Signature matches upstream.
    """
    # Pairwise stack (patched tri_mul_out / tri_mul_in / tri_attn honor active dtype)
    z = z + self.tri_mul_out(z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels)
    z = z + self.tri_mul_in(z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels)
    z = z + self.tri_att_start(z, mask=pair_mask, chunk_size=chunk_size_tri_attn,
                                use_kernels=use_cuequiv_attn or use_kernels)
    z = z + self.tri_att_end(z, mask=pair_mask, chunk_size=chunk_size_tri_attn,
                              use_kernels=use_cuequiv_attn or use_kernels)
    z = z + self.transition_z(z, None)

    # Sequence stack -- no autocast, no .float() casts.
    s_normed = self.pre_norm_s(s)
    s = s + self.attention(s=s_normed, z=z, mask=mask, k_in=s_normed)
    s = s + self.transition_s(s)
    s = self.s_post_norm(s)

    return s, z


# --- K-31: larger graphs per Pairformer layer (BOLTZ_NEURON_LAYER_FUSE=pair, default on trn2) ---
# At LNC=2 small graphs scale well below 2x and every launch costs a cross-core sync (K-30). "tail": the pair
# transition + residual and the whole sequence stack (pre-norm, single-track attention, transition, post-norm) --
# ~8 small modules -- become ONE compiled graph; the residual adds after triangle attention / multiplication move
# into those graphs. "pair" additionally fuses trimul_out's epilogue, its residual and trimul_in's prologue into one
# graph. Per layer (trn2.3xlarge LNC=2): 192 tokens 11.4 -> 8.8 ms, 384 29.8 -> 26.7, 704 103.9 -> 99.2; DP=4
# structures/h +5-18%; same values (layer rel vs fp32 0.0714 vs 0.0716 shipped; crystal RMSD unchanged).
_LAYER_FUSE = os.environ.get("BOLTZ_NEURON_LAYER_FUSE", "0")   # preamble sets "pair" on trn2 at LNC=2
_TAIL_COMPILED = {}


def _layer_tail(self, s, z, mask):
    z = z + self.transition_z(z, None)
    s_normed = self.pre_norm_s(s)
    s = s + self.attention(s=s_normed, z=z, mask=mask, k_in=s_normed)
    s = s + self.transition_s(s)
    s = self.s_post_norm(s)
    return s, z


def _pairformer_layer_forward_fused(self, s, z, mask=None, pair_mask=None,
                                    chunk_size_tri_attn=None, use_kernels=False,
                                    use_cuequiv_mul=False, use_cuequiv_attn=False):
    """PairformerLayer.forward with the layer tail as one compiled graph (BOLTZ_NEURON_LAYER_FUSE=tail)."""
    if z.device.type != "neuron" or _big(z):
        return _pairformer_layer_forward_clean(self, s, z, mask, pair_mask, chunk_size_tri_attn, use_kernels,
                                               use_cuequiv_mul, use_cuequiv_attn)
    tm_split = type(self.tri_mul_out).forward is _tri_mul_out_forward_split
    if tm_split and z.dtype == torch.bfloat16 and _LAYER_FUSE == "pair":
        z = _tm_pair_forward(self, z, pair_mask)
    elif tm_split and z.dtype == torch.bfloat16:
        z = _tm_split_forward(self.tri_mul_out, z, pair_mask, True, residual=True)
        z = _tm_split_forward(self.tri_mul_in, z, pair_mask, False, residual=True)
    else:
        z = z + self.tri_mul_out(z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels)
        z = z + self.tri_mul_in(z, mask=pair_mask, use_kernels=use_cuequiv_mul or use_kernels)
    k24 = None
    try:
        from boltz_neuron import k24_tri_attn as _K
        if getattr(type(self.tri_att_start), "forward", None) is _K.forward:
            k24 = _K
    except Exception:
        pass
    if k24 is not None:
        z = k24.forward(self.tri_att_start, z, mask=pair_mask, residual=True)
        z = k24.forward(self.tri_att_end, z, mask=pair_mask, residual=True)
    else:
        z = z + self.tri_att_start(z, mask=pair_mask, chunk_size=chunk_size_tri_attn,
                                    use_kernels=use_cuequiv_attn or use_kernels)
        z = z + self.tri_att_end(z, mask=pair_mask, chunk_size=chunk_size_tri_attn,
                                  use_kernels=use_cuequiv_attn or use_kernels)
    key = (tuple(z.shape), tuple(s.shape), z.dtype, type(self.attention).__name__)
    fn = _TAIL_COMPILED.get(key)
    if fn is None:
        fn = _TAIL_COMPILED[key] = torch.compile(_layer_tail, backend="neuron", fullgraph=True, dynamic=False)
    return fn(self, s, z, mask)


# --- K-52: cross-layer graphs (BOLTZ_NEURON_XLAYER=1) ---
# PairformerModule.forward with each layer's tail graph (pair transition + sequence stack) also running the NEXT
# layer's trimul_out prologue (LN + projections + gate + channel-major copy): one fewer graph per layer and the
# [N,N,128] z never round-trips to HBM between the two. Measured per 4 trunk layers (trn2 LNC=2, one core):
# 192 tokens 33.2 -> 32.1 ms, 384 105.1 -> 102.3, 704 395.0 -> 383.2 (-2.7..-3.2%), same values up to bf16 order.
_XLAYER_COMPILED = {}


def _tail_plus_pro(s, z, mask, pm, w_tail, w_pro):
    """layer tail (as _layer_tail) followed by the next layer's trimul_out prologue."""
    lay_tail = w_tail
    s2, z2 = _layer_tail(lay_tail, s, z, mask)
    xn, a, b = _tm_prologue(z2, pm, *w_pro)
    return s2, z2, xn, a, b


def _is_split_trimul(mod):
    # by name: preamble imports this file as top-level `patches`, so `boltz_neuron.patches` is a second module copy
    # whose function objects differ from the installed ones
    return getattr(type(mod).forward, "__name__", "") == "_tri_mul_out_forward_split"


def _layer_pair_from_pro(lay, z, pm, xn, a, b):
    """trimul_out (from a precomputed prologue) + trimul_in + both K-24 nodes, as in _pairformer_layer_forward_fused."""
    to, ti = lay.tri_mul_out, lay.tri_mul_in
    key = ("pairmid", tuple(z.shape), z.dtype)
    fns = _TM_COMPILED.get(key)
    if fns is None:
        c = lambda f: torch.compile(f, backend="neuron", fullgraph=True, dynamic=False)
        fns = _TM_COMPILED[key] = (c(_tm_mid), c(_tm_epilogue_res))
    cm, ce = fns
    o = torch.bmm(a, b.transpose(1, 2))
    z, xn2, a2, b2 = cm(o, xn, to.norm_out.weight, to.norm_out.bias, to.p_out.weight, to.g_out.weight, z, pm,
                        ti.norm_in.weight, ti.norm_in.bias, ti.p_in.weight, ti.g_in.weight)
    o2 = torch.bmm(a2.transpose(1, 2), b2)
    z = ce(o2, xn2, ti.norm_out.weight, ti.norm_out.bias, ti.p_out.weight, ti.g_out.weight, z)
    from boltz_neuron import k24_tri_attn as _K
    z = _K.forward(lay.tri_att_start, z, mask=pm, residual=True)
    z = _K.forward(lay.tri_att_end, z, mask=pm, residual=True)
    return z


def _pairformer_module_forward_xlayer(self, s, z, mask, pair_mask, use_kernels=False):
    layers = list(self.layers)
    ok = (z.device.type == "neuron" and z.dtype == torch.bfloat16 and not self.training and _LAYER_FUSE == "pair"
          and not _big(z)
          and len(layers) > 1 and all(_is_split_trimul(l.tri_mul_out) for l in layers))
    if ok:
        try:
            from boltz_neuron import k24_tri_attn as _K
            ok = all(getattr(type(l.tri_att_start), "forward", None) is _K.forward for l in layers) and \
                _K._is_outer_product(pair_mask)
        except Exception:
            ok = False
    if not ok:
        return self._k52_stock_forward(s, z, mask, pair_mask, use_kernels=use_kernels)
    pm = pair_mask.to(z.dtype)
    key = (tuple(z.shape), tuple(s.shape), z.dtype)
    ftp = _XLAYER_COMPILED.get(key)
    if ftp is None:
        ftp = _XLAYER_COMPILED[key] = torch.compile(_tail_plus_pro, backend="neuron", fullgraph=True, dynamic=False)
    pro_key = ("pro", tuple(z.shape), z.dtype)
    fpro = _TM_COMPILED.get(pro_key)
    if fpro is None:
        fpro = _TM_COMPILED[pro_key] = torch.compile(_tm_prologue, backend="neuron", fullgraph=True, dynamic=False)
    to0 = layers[0].tri_mul_out
    xn, a, b = fpro(z, pm, to0.norm_in.weight, to0.norm_in.bias, to0.p_in.weight, to0.g_in.weight)
    for i, lay in enumerate(layers):
        z = _layer_pair_from_pro(lay, z, pm, xn, a, b)
        if i + 1 < len(layers):
            nt = layers[i + 1].tri_mul_out
            s, z, xn, a, b = ftp(s, z, mask, pm, lay, (nt.norm_in.weight, nt.norm_in.bias, nt.p_in.weight, nt.g_in.weight))
        else:
            tkey = (tuple(z.shape), tuple(s.shape), z.dtype, type(lay.attention).__name__)
            ft = _TAIL_COMPILED.get(tkey)
            if ft is None:
                ft = _TAIL_COMPILED[tkey] = torch.compile(_layer_tail, backend="neuron", fullgraph=True, dynamic=False)
            s, z = ft(lay, s, z, mask)
    return s, z


# --- K-38: MSA layer (opt-in BOLTZ_NEURON_MSA_FUSE=1; measured below noise, so not a default) ---
# MSA transition compiled unchunked; PairformerNoSeqLayer through the K-28/K-31 split trimul pair path + K-24 + a
# compiled pair transition. PWA and OPM stay stock: compiled they were slower (PWA 1.8-3.1x, OPM 1.0-1.2x at
# S = 256-1,024), and a single PWA+transition+OPM graph made the MSA module 2.9x slower with a 2,048-deep MSA.
# E2E (trn2.3xlarge LNC=2, DP=4): no MSA -0.2..+0.6%; 3W7T with MSA 47.3 -> 46.7 s; accuracy unchanged.
_MSA_COMPILED = {}


def _noseq_transition(z, n_w, n_b, f1, f2, f3):
    import torch.nn.functional as F
    x = F.layer_norm(z, (z.shape[-1],), n_w, n_b, 1e-5)
    return z + F.linear(F.silu(F.linear(x, f1)) * F.linear(x, f2), f3)


def _msa_transition_only(m, t_w, t_b, t1, t2, t3):
    import torch.nn.functional as F
    x = F.layer_norm(m, (m.shape[-1],), t_w, t_b, 1e-5)
    return m + F.linear(F.silu(F.linear(x, t1)) * F.linear(x, t2), t3)


def _msa_transition_only(m, t_w, t_b, t1, t2, t3):
    import torch.nn.functional as F
    x = F.layer_norm(m, (m.shape[-1],), t_w, t_b, 1e-5)
    return m + F.linear(F.silu(F.linear(x, t1)) * F.linear(x, t2), t3)


def _msa_mtr_opm_pro(m, z, msa_mask, pm, t_w, t_b, t1, t2, t3, o_w, o_b, o_a, o_bw, o_o, o_ob, ln_w, ln_b, w_p, w_g):
    """K-52: MSA transition + OPM (unchunked, stock einsum form) + the pair stack's trimul_out prologue, one graph."""
    import torch.nn.functional as F
    m = _msa_transition_only(m, t_w, t_b, t1, t2, t3)
    mk = msa_mask.unsqueeze(-1).to(m.dtype)
    x = F.layer_norm(m, (m.shape[-1],), o_w, o_b, 1e-5)
    a = F.linear(x, o_a) * mk
    b = F.linear(x, o_bw) * mk
    num = (mk[:, :, None, :, 0] * mk[:, :, :, None, 0]).sum(1).clamp(min=1).unsqueeze(-1)
    op = torch.einsum("bsic,bsjd->bijcd", a, b).reshape(*a.shape[:1], a.shape[2], b.shape[2], -1)
    z = z + F.linear((op / num).to(m.dtype), o_o, o_ob)
    xn, ta, tb = _tm_prologue(z, pm, ln_w, ln_b, w_p, w_g)
    return m, z, xn, ta, tb


def _msa_layer_forward_fused(self, z, m, token_mask, msa_mask, chunk_heads_pwa=False, chunk_size_transition_z=None,
                             chunk_size_transition_msa=None, chunk_size_outer_product=None, chunk_size_tri_attn=None,
                             use_kernels=False):
    """K-38 + K-52. Pair-weighted averaging stays stock eager (compiled it is 1.8-3.1x slower). Then ONE compiled
    graph: MSA transition + outer product mean + the PairformerNoSeq trimul_out prologue (K-52: 7-17% faster per MSA
    layer than stock at 192-768 tokens and MSA depth 1-1,024, except +3.5% at 384 x 256; rel vs fp32 unchanged).
    Then the split trimul pair path, K-24 attention and a compiled pair transition."""
    if z.device.type != "neuron" or z.dtype != torch.bfloat16 or _big(z):
        return self._k38_stock_forward(z, m, token_mask, msa_mask, chunk_heads_pwa, chunk_size_transition_z,
                                       chunk_size_transition_msa, chunk_size_outer_product, chunk_size_tri_attn,
                                       use_kernels)
    lay = self.pairformer_layer
    try:
        from boltz_neuron import k24_tri_attn as _K
        k24 = _K if getattr(type(lay.tri_att_start), "forward", None) is _K.forward else None
    except Exception:
        k24 = None
    c = lambda f: torch.compile(f, backend="neuron", fullgraph=True, dynamic=False)
    m = m + self.pair_weighted_averaging(m, z, token_mask, chunk_heads_pwa)
    pm = token_mask.to(z.dtype)
    split = _is_split_trimul(lay.tri_mul_out) and _LAYER_FUSE == "pair" and k24 is not None
    if split:
        key = ("mop", tuple(z.shape), tuple(m.shape), z.dtype)
        f = _MSA_COMPILED.get(key)
        if f is None:
            f = _MSA_COMPILED[key] = c(_msa_mtr_opm_pro)
        tr, op, to = self.msa_transition, self.outer_product_mean, lay.tri_mul_out
        m, z, xn, a, b = f(m, z, msa_mask, pm, tr.norm.weight, tr.norm.bias, tr.fc1.weight, tr.fc2.weight, tr.fc3.weight,
                           op.norm.weight, op.norm.bias, op.proj_a.weight, op.proj_b.weight, op.proj_o.weight, op.proj_o.bias,
                           to.norm_in.weight, to.norm_in.bias, to.p_in.weight, to.g_in.weight)
        z = _layer_pair_from_pro(lay, z, pm, xn, a, b)
    else:
        key = ("mtr", tuple(m.shape), m.dtype)
        fm = _MSA_COMPILED.get(key)
        if fm is None:
            fm = _MSA_COMPILED[key] = c(_msa_transition_only)
        tr = self.msa_transition
        m = fm(m, tr.norm.weight, tr.norm.bias, tr.fc1.weight, tr.fc2.weight, tr.fc3.weight)
        z = z + self.outer_product_mean(m, msa_mask, chunk_size_outer_product)
        z = z + lay.tri_mul_out(z, mask=token_mask)
        z = z + lay.tri_mul_in(z, mask=token_mask)
        z = z + lay.tri_att_start(z, mask=token_mask, chunk_size=chunk_size_tri_attn)
        z = z + lay.tri_att_end(z, mask=token_mask, chunk_size=chunk_size_tri_attn)
    key = ("tr", tuple(z.shape), z.dtype)
    ft = _MSA_COMPILED.get(key)
    if ft is None:
        ft = _MSA_COMPILED[key] = c(_noseq_transition)
    t = lay.transition_z
    return ft(z, t.norm.weight, t.norm.bias, t.fc1.weight, t.fc2.weight, t.fc3.weight), m


def _outer_product_mean_forward_clean(self, m, mask, chunk_size=None):
    """Clean OuterProductMean.forward: no .float() cast on the outer-product einsum.

    Signature matches boltz.model.layers.outer_product_mean.OuterProductMean.forward.
    Only the non-chunked branch has the .float() cast; the chunked branch is
    already dtype-consistent.
    """
    # Expand mask
    mask = mask.unsqueeze(-1).to(m)

    # Compute projections
    m = self.norm(m)
    a = self.proj_a(m) * mask
    b = self.proj_b(m) * mask

    if (chunk_size is None and _OPM_CHUNK and m.device.type == "neuron" and m.shape[2] > _OPM_CHUNK_MIN_N
            and _CUR_MSA_DEPTH[0] >= _STOCK_MSA_DEPTH):
        chunk_size = _OPM_CHUNK   # K-56: stock chunking (4 of 32 hidden channels at a time) at large N
    if chunk_size is not None and not self.training:
        # Chunked branch: original code (no defensive .float(), already dtype-consistent)
        for i in range(0, mask.shape[1], 64):
            if i == 0:
                num_mask = (
                    mask[:, i : i + 64, None, :] * mask[:, i : i + 64, :, None]
                ).sum(1)
            else:
                num_mask += (
                    mask[:, i : i + 64, None, :] * mask[:, i : i + 64, :, None]
                ).sum(1)
        num_mask = num_mask.clamp(min=1)

        for i in range(0, self.c_hidden, chunk_size):
            a_chunk = a[:, :, :, i : i + chunk_size]
            sliced_weight_proj_o = self.proj_o.weight[
                :, i * self.c_hidden : (i + chunk_size) * self.c_hidden
            ]
            z = torch.einsum("bsic,bsjd->bijcd", a_chunk, b)
            z = z.reshape(*z.shape[:3], -1)
            z = z / num_mask
            if i == 0:
                z_out = z.to(m) @ sliced_weight_proj_o.T
            else:
                z_out = z_out + z.to(m) @ sliced_weight_proj_o.T

        z_out = z_out + self.proj_o.bias
        return z_out
    else:
        # Non-chunked branch: drop the .float() cast on a and b
        mask2 = mask[:, :, None, :] * mask[:, :, :, None]
        num_mask = mask2.sum(1).clamp(min=1)
        # No .float() -- keep in active dtype
        z = torch.einsum("bsic,bsjd->bijcd", a, b)
        z = z.reshape(*z.shape[:3], -1)
        z = z / num_mask
        z = self.proj_o(z.to(m))
        return z


def _single_to_keys_dtype_safe(single, indexing_matrix, W, H):
    """Boltz `single_to_keys` calls torch.einsum(single, indexing_matrix) but
    `indexing_matrix` is forced to fp32 by `get_indexing_matrix().float()`. When
    `single` is bf16, the einsum fails on Neuron. Patch: cast
    indexing_matrix to match `single`'s dtype.
    """
    B, N, D = single.shape
    K = N // W
    single = single.view(B, 2 * K, W // 2, D)
    if indexing_matrix.dtype != single.dtype:
        indexing_matrix = indexing_matrix.to(single.dtype)
    return torch.einsum("b j i d, j k -> b k i d", single, indexing_matrix).reshape(
        B, K, H, D
    )


def _make_single_to_keys_dtype_safe(target_dtype):
    """Factory variant for compile_safe mode: force BOTH einsum operands to
    target_dtype so the output is unambiguously target_dtype. This is needed
    because in the compiled score model, `single` may arrive as fp32 (e.g.
    from a mask.unsqueeze(-1) path that wasn't caught by a forward patch), and
    casting indexing_matrix to single.dtype would then produce an fp32 einsum
    output that dtype-mismatches downstream bf16 matmuls.
    """
    def _single_to_keys(single, indexing_matrix, W, H):
        B, N, D = single.shape
        K = N // W
        single = single.view(B, 2 * K, W // 2, D)
        # Cast both operands to target_dtype. Use UNCONDITIONAL casts (no
        # `if dtype != target` guard): under --compile_structure such guards are
        # Python branches Dynamo can specialize and trace-out, silently dropping
        # the cast and producing an aten.bmm dtype mismatch. Keep only the
        # structural is_floating_point() guard on `single` so integer/index
        # tensors are never float-cast (that changes downstream code paths).
        if single.is_floating_point():
            single = single.to(target_dtype)
        # Unconditional cast for indexing_matrix: it is always a float selection
        # matrix. Under --compile_structure, get_indexing_matrix()'s .float() is
        # traced as fp32 (the global bypass monkeypatch is NOT seen by Dynamo),
        # and a guarded `if dtype != target` branch gets specialized/traced-out,
        # silently dropping the cast -> bmm dtype mismatch. Always emit the cast.
        indexing_matrix = indexing_matrix.to(target_dtype)
        return torch.einsum("b j i d, j k -> b k i d", single, indexing_matrix).reshape(
            B, K, H, D
        )
    return _single_to_keys


_INDEXING_MATRIX_CACHE = {}


_INDEXING_MATRIX_STATS = {"hit": 0, "miss": 0}


_P10_CACHE_DISABLED = os.environ.get("GRIDCP_P10_DISABLE_CACHE") == "1"


def _make_get_indexing_matrix_dtype_aware(target_dtype: torch.dtype):
    """Return a replacement for encodersv2.get_indexing_matrix that returns
    a tensor in `target_dtype` (bf16) instead of the hard-coded fp32.

    The result is a **pure function of (K, W, H, device, target_dtype)** --
    there is no data dependence -- so it is memoized. Boltz calls this once per
    `single_to_keys` invocation and rebuilds an identical `one_hot` matrix every
    time.

    The cached tensor is returned directly (not cloned). That is safe only because
    every consumer treats it as read-only: `_single_to_keys` above does
    `indexing_matrix.to(target_dtype)` (a no-op copy when already in target dtype)
    and then feeds it to `torch.einsum`, neither of which mutates in place. The
    tensor is also built under `no_grad` and detached so it can never accumulate
    graph state across calls.
    """
    def _get_indexing_matrix(K, W, H, device):
        from torch.nn.functional import one_hot
        assert W % 2 == 0
        assert H % (W // 2) == 0
        h = H // (W // 2)
        assert h % 2 == 0

        key = (int(K), int(W), int(H), str(device), str(target_dtype))
        # GRIDCP_P10_DISABLE_CACHE=1 bypasses the memo so the SAME binary can produce the
        # A/B baseline. Read once at module import (see _P10_CACHE_DISABLED) rather than
        # per call -- an os.environ read inside a traced region is a NKI/Dynamo hazard.
        if not _P10_CACHE_DISABLED:
            cached = _INDEXING_MATRIX_CACHE.get(key)
            if cached is not None:
                _INDEXING_MATRIX_STATS["hit"] += 1
                return cached
        _INDEXING_MATRIX_STATS["miss"] += 1

        with torch.no_grad():
            arange = torch.arange(2 * K, device=device)
            index = ((arange.unsqueeze(0) - arange.unsqueeze(1)) + h // 2).clamp(min=0, max=h + 1)
            index = index.view(K, 2, 2 * K)[:, 0, :]
            onehot = one_hot(index, num_classes=h + 2)[..., 1:-1].transpose(1, 0)
            out = onehot.reshape(2 * K, h * K).to(target_dtype).detach()

        if not _P10_CACHE_DISABLED:
            _INDEXING_MATRIX_CACHE[key] = out
        return out
    return _get_indexing_matrix


def _make_preconditioned_forward_dtype_safe(target_dtype: torch.dtype):
    """Return a patched preconditioned_network_forward that casts noised_atom_coords
    and sigma to target_dtype before calling score_model. The score_model has bf16
    weights but the diffusion loop generates fp32 atom_coords via torch.randn.

    Also casts all fp32 tensors in network_condition_kwargs (s_inputs, s_trunk,
    diffusion_conditioning contents) to target_dtype. This fixes a dtype mismatch
    where Boltz2.forward:555-559 explicitly `.float()` casts s_trunk, s_inputs,
    atom_mask before calling structure_module.sample, sending fp32 tensors into
    the compiled bf16 score_model.
    """
    from einops import rearrange

    def _cast_kwargs_to_target(kwargs):
        """Recursively cast fp32 floating-point tensors in the kwargs dict to
        target_dtype. Leaves bool, int, and already-target-dtype tensors alone.
        Preserves nested dicts (like diffusion_conditioning) but only casts
        their tensor values.
        """
        out = {}
        if _CAST_ONCE:
            _CAST_CACHE.reset_if_new(kwargs.get("feats"))
            _to = lambda t: _CAST_CACHE.cast(t, target_dtype)  # noqa: E731
        else:
            _to = lambda t: t.to(target_dtype)  # noqa: E731
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                if v.is_floating_point() and v.dtype != target_dtype:
                    out[k] = _to(v)
                else:
                    out[k] = v
            elif isinstance(v, dict):
                out[k] = {kk: (_to(vv) if isinstance(vv, torch.Tensor)
                                          and vv.is_floating_point()
                                          and vv.dtype != target_dtype
                                          else vv)
                          for kk, vv in v.items()}
                # Diagnostic only (BOLTZ_NEURON_PRECAST_A2T=1, off): pass atom_to_token as bf16 instead of
                # int64. Not a sufficient fix for WORKAROUND(lnc2-atom-fusion).
                if k == "feats" and _PRECAST_A2T and "atom_to_token" in out[k]:
                    a2t = out[k]["atom_to_token"]
                    if isinstance(a2t, torch.Tensor) and not a2t.is_floating_point():
                        out[k]["atom_to_token"] = a2t.to(target_dtype)
            else:
                # callables, lists, ints, None, etc. -- pass through
                out[k] = v
        return out

    def _pnw(self, noised_atom_coords, sigma, network_condition_kwargs):
        batch, device = noised_atom_coords.shape[0], noised_atom_coords.device
        if isinstance(sigma, float):
            sigma = torch.full((batch,), sigma, device=device)

        padded_sigma = rearrange(sigma, "b -> b 1 1")

        # Cast inputs to target_dtype at score_model boundary.
        # This includes r_noisy (atom coords, always generated as fp32 by torch.randn
        # even when weights are bf16) and times.
        r_in = (self.c_in(padded_sigma) * noised_atom_coords).to(target_dtype)
        t_in = self.c_noise(sigma).to(target_dtype)

        # ALSO cast network_condition_kwargs -- Boltz2.forward:555-559 explicitly
        # .float() casts s_trunk, s_inputs, atom_mask. Without this second cast,
        # fp32 tensors leak into the compiled score_model and dtype-mismatch at
        # torch.aten.mm against bf16 Linear weights.
        kwargs_bf16 = _cast_kwargs_to_target(network_condition_kwargs)

        r_update = self.score_model(
            r_noisy=r_in,
            times=t_in,
            **kwargs_bf16,
        )

        # Cast back to fp32 for downstream (SVD-based weighted_rigid_align needs fp32)
        r_update = r_update.to(noised_atom_coords.dtype)
        denoised_coords = (
            self.c_skip(padded_sigma) * noised_atom_coords
            + self.c_out(padded_sigma) * r_update
        )
        # guarantee the returned denoised coords have EXACTLY the same
        # dtype as the input noised coords. In the batched-diffusion sampler
        # (AtomDiffusion.sample) the output buffer is allocated as
        # `torch.zeros_like(atom_coords_noisy)` (fp32, since atom_coords come from
        # torch.randn), then filled via `atom_coords_denoised[chunk_ids] = chunk`.
        # That index-assignment lowers to scatter(), which asserts
        # self.dtype == src.dtype. When diffusion_samples>=2 in bf16 mode the
        # c_skip/c_out sigma coefficients or a compiled score_model return can
        # promote `denoised_coords` to a dtype different from the fp32 buffer,
        # tripping `scatter(): Expected self.dtype to be equal to src.dtype`.
        # This unconditional cast pins the return dtype to the buffer dtype and
        # closes the ds>=2 gap without touching any load-bearing fp32 upcasts
        # (SVD rigid-align, sigma schedule remain fp32).
        if denoised_coords.dtype != noised_atom_coords.dtype:
            denoised_coords = denoised_coords.to(noised_atom_coords.dtype)
        return denoised_coords

    return _pnw


def _fourier_embedding_forward_clean(self, times):
    """FourierEmbedding.forward: cast `times` to match self.proj.weight dtype.

    In bf16 mode, `times` (sigma schedule) is hard-coded fp32 in Boltz-2 but
    self.proj.weight is bf16 -> matmul dtype mismatch. Fix by casting `times`.
    """
    from einops import rearrange
    from math import pi
    times = rearrange(times, "b -> b 1")
    if times.dtype != self.proj.weight.dtype:
        times = times.to(self.proj.weight.dtype)
    rand_proj = self.proj(times)
    return torch.cos(2 * pi * rand_proj)


def _make_confidence_forward_dtype_safe(target_dtype: torch.dtype, original_forward):
    """Wrap ConfidenceModule.forward so that x_pred is cast to target_dtype at entry.
    This makes the entire confidence module run in bf16 (matching model weights),
    avoiding dtype mismatches at `torch.bmm(token_to_rep_atom.float(), x_pred)`.

    We keep pred_distogram_logits in whatever dtype it arrives at (torch.softmax
    handles mixed).
    """
    def _fwd(self, s_inputs, s, z, x_pred, feats, pred_distogram_logits,
             multiplicity=1, run_sequentially=False, use_kernels=False):
        # Cast x_pred to target dtype at boundary
        if x_pred.dtype != target_dtype:
            x_pred = x_pred.to(target_dtype)
        # s, s_inputs, z should already be target_dtype (from trunk in bf16)
        if _DROP_CONF_LOGITS and run_sequentially and multiplicity > 1 and z.shape[0] == 1:
            # K-51: stock's per-sample loop, dropping pae_logits / pde_logits ([1, N, N, 64] fp32 each) from every sample
            # before concatenation. With 25 samples at 1,024 tokens the concatenated pde_logits alone are 3.4 GB and were
            # the allocation that failed. Inference reads only the derived pae/pde/ptm/iptm (Boltz2.predict_step never
            # returns the logits), so outputs are byte-identical.
            outs = [_fwd(self, s_inputs, s, z, x_pred[i:i + 1], feats, pred_distogram_logits, multiplicity=1,
                         run_sequentially=False, use_kernels=use_kernels) for i in range(multiplicity)]
            out = {}
            for k in outs[0]:
                if k != "pair_chains_iptm":
                    out[k] = torch.cat([o[k] for o in outs], dim=0)
                else:
                    out[k] = {c1: {c2: torch.cat([o[k][c1][c2] for o in outs], dim=0) for c2 in outs[0][k][c1]}
                              for c1 in outs[0][k]}
            return out
        out = original_forward(
            self, s_inputs, s, z, x_pred, feats, pred_distogram_logits,
            multiplicity=multiplicity, run_sequentially=run_sequentially,
            use_kernels=use_kernels,
        )
        if _DROP_CONF_LOGITS and isinstance(out, dict):
            for k in ("pae_logits", "pde_logits"):
                out.pop(k, None)
        return out
    return _fwd


def _make_diffusion_module_forward_dtype_safe(target_dtype: torch.dtype):
    """Return a Dynamo-safe replacement for DiffusionModule.forward.

    Replaces all internal .float() calls with .to(target_dtype). This makes the
    compiled score model (via --compile_structure) propagate bf16 dtype
    consistently instead of upcasting to fp32 at every conditioning boundary.

    Source: boltz/model/modules/diffusionv2.py:116-177 (DiffusionModule.forward).
    """
    def _fwd(self, s_inputs, s_trunk, r_noisy, times, feats,
             diffusion_conditioning, multiplicity=1):
        if self.activation_checkpointing and self.training:
            s, normed_fourier = torch.utils.checkpoint.checkpoint(
                self.single_conditioner,
                times,
                s_trunk.repeat_interleave(multiplicity, 0),
                s_inputs.repeat_interleave(multiplicity, 0),
            )
        else:
            s, normed_fourier = self.single_conditioner(
                times,
                s_trunk.repeat_interleave(multiplicity, 0),
                s_inputs.repeat_interleave(multiplicity, 0),
            )

        # Sequence-local Atom Attention and aggregation to coarse-grained tokens.
        # All 3 conditioning tensors were .float() in the original -- now cast
        # to target_dtype instead.
        a, q_skip, c_skip, to_keys = self.atom_attention_encoder(
            feats=feats,
            q=diffusion_conditioning["q"].to(target_dtype),
            c=diffusion_conditioning["c"].to(target_dtype),
            atom_enc_bias=diffusion_conditioning["atom_enc_bias"].to(target_dtype),
            to_keys=diffusion_conditioning["to_keys"],
            r=r_noisy,  # Float['b m 3'],
            multiplicity=multiplicity,
        )

        # Full self-attention on token level
        a = a + self.s_to_a_linear(s)

        mask = feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
        # mask.float() -> mask.to(target_dtype)
        # token_trans_bias.float() -> .to(target_dtype)
        a = self.token_transformer(
            a,
            mask=mask.to(target_dtype),
            s=s,
            bias=diffusion_conditioning["token_trans_bias"].to(target_dtype),
            multiplicity=multiplicity,
        )
        a = self.a_norm(a)

        # Broadcast token activations to atoms and run Sequence-local Atom Attention
        # atom_dec_bias.float() -> .to(target_dtype)
        r_update = self.atom_attention_decoder(
            a=a,
            q=q_skip,
            c=c_skip,
            atom_dec_bias=diffusion_conditioning["atom_dec_bias"].to(target_dtype),
            feats=feats,
            multiplicity=multiplicity,
            to_keys=to_keys,
        )

        return r_update
    return _fwd


def _make_atom_attention_encoder_forward_dtype_safe(target_dtype: torch.dtype):
    """Dynamo-safe AtomAttentionEncoder.forward (structure_prediction=True path).

    Original (encodersv2.py:452-494) uses autocast(enabled=False) + .float() at
    lines 484-485 for the atom_to_token bmm. We replace .float() with
    .to(target_dtype) so the bmm runs in bf16 consistently.
    """
    def _fwd(self, feats, q, c, atom_enc_bias, to_keys,
             r=None, multiplicity=1):
        B, N, _ = feats["ref_pos"].shape
        atom_mask = feats["atom_pad_mask"].bool()  # Bool['b m']

        if self.structure_prediction:
            q = q.repeat_interleave(multiplicity, 0)
            r_to_q = self.r_to_q_trans(r)
            q = q + r_to_q

        c = c.repeat_interleave(multiplicity, 0)
        atom_mask = atom_mask.repeat_interleave(multiplicity, 0)

        q = self.atom_encoder(
            q=q,
            mask=atom_mask,
            c=c,
            bias=atom_enc_bias,
            multiplicity=multiplicity,
            to_keys=to_keys,
        )
        if _ATOM_GRAPH_BREAK:
            torch._dynamo.graph_break()  # WORKAROUND(lnc2-atom-fusion), see _ATOM_GRAPH_BREAK

        # ORIGINAL: with autocast(q.device.type, enabled=False):
        #             q_to_a = self.atom_to_token_trans(q).float()
        #             atom_to_token = feats["atom_to_token"].float()
        #             ...
        # PATCHED: run without autocast override, cast to target_dtype.
        q_to_a = self.atom_to_token_trans(q).to(target_dtype)
        atom_to_token = feats["atom_to_token"].to(target_dtype)
        atom_to_token = atom_to_token.repeat_interleave(multiplicity, 0)
        atom_to_token_mean = atom_to_token / (
            atom_to_token.sum(dim=1, keepdim=True) + 1e-6
        )
        a = torch.bmm(atom_to_token_mean.transpose(1, 2), q_to_a)

        # Original follows with a = a.to(q); no-op if both are bf16.
        a = a.to(q.dtype)
        return a, q, c, to_keys
    return _fwd


def _make_atom_attention_decoder_forward_dtype_safe(target_dtype: torch.dtype):
    """Dynamo-safe AtomAttentionDecoder.forward.

    Original (encodersv2.py:536-566) uses autocast(enabled=False) + .float() at
    lines 547, 550 for the atom_to_token bmm. Same fix as encoder.
    """
    def _fwd(self, a, q, c, atom_dec_bias, feats, to_keys, multiplicity=1):
        # ORIGINAL: with autocast(a.device.type, enabled=False):
        #             atom_to_token = feats["atom_to_token"].float()
        #             ...
        #             a_to_q = self.a_to_q_trans(a.float())
        # PATCHED: cast to target_dtype.
        atom_to_token = feats["atom_to_token"].to(target_dtype)
        atom_to_token = atom_to_token.repeat_interleave(multiplicity, 0)

        a_to_q = self.a_to_q_trans(a.to(target_dtype))
        a_to_q = torch.bmm(atom_to_token, a_to_q)
        if _ATOM_GRAPH_BREAK:
            torch._dynamo.graph_break()  # WORKAROUND(lnc2-atom-fusion), see _ATOM_GRAPH_BREAK

        q = q + a_to_q.to(q.dtype)
        atom_mask = feats["atom_pad_mask"]  # Bool['b m']
        atom_mask = atom_mask.repeat_interleave(multiplicity, 0)

        q = self.atom_decoder(
            q=q,
            mask=atom_mask,
            c=c,
            bias=atom_dec_bias,
            multiplicity=multiplicity,
            to_keys=to_keys,
        )

        # Final projection atom_s (e.g. 128) -> 3 (xyz coord update). This was
        # dropped in the earlier patch, causing r_update to be [B, N, 128]
        # instead of [B, N, 3] and breaking the c_skip*coords + c_out*r_update
        # broadcast in preconditioned_network_forward.
        r_update = self.atom_feat_to_atom_pos_update(q)
        return r_update
    return _fwd


def _make_atom_transformer_forward_dtype_safe(target_dtype: torch.dtype):
    """Dynamo-safe AtomTransformer.forward.

    Original (transformers.py:279-322) has `mask.float()` at line 313 which
    upcasts the bool mask to fp32 -- passed as `mask=` to DiffusionTransformer.
    Under torch.compile, this force-fp32 breaks the bf16 dtype chain.

    Fix: replace mask.float() with mask.to(target_dtype). Bool -> bf16 is a
    valid conversion; the DiffusionTransformer's downstream matmul expects
    bf16 to match the bf16 weights.

    AtomTransformer is called from AtomAttentionEncoder.atom_encoder and
    AtomAttentionDecoder.atom_decoder. Compile enters this method via those
    call paths.
    """
    def _fwd(self, q, c, p, to_keys=None, mask=None, multiplicity=1,
             model_cache=None):
        W = self.attn_window_queries
        H = self.attn_window_keys

        if W is not None:
            B, N, D = q.shape
            NW = N // W

            q = q.view((B * NW, W, -1))
            c = c.view((B * NW, W, -1))
            if mask is not None:
                mask = mask.view(B * NW, W)
            p = p.repeat_interleave(multiplicity, 0)
            p = p.view((p.shape[0] * NW, W, H, -1))

            to_keys_new = lambda x: to_keys(x.view(B, NW * W, -1)).view(B * NW, H, -1)
        else:
            to_keys_new = None

        # ORIGINAL: mask=mask.float()
        # PATCHED: cast to target_dtype instead
        mask_cast = mask.to(target_dtype) if mask is not None else None

        q = self.diffusion_transformer(
            a=q,
            s=c,
            z=p,
            mask=mask_cast,
            multiplicity=1,
            to_keys=to_keys_new,
            model_cache=model_cache,
        )

        if W is not None:
            q = q.view((B, NW * W, D))

        return q
    return _fwd


def _apply_score_model_dtype_patches(target_dtype: torch.dtype):
    """Install Dynamo-safe patches on the score model's forward call tree.

    These replace .float() with .to(target_dtype) at SOURCE level inside:
      - DiffusionModule.forward (score model root, compiled by --compile_structure)
      - AtomAttentionEncoder.forward (structure_prediction=True path)
      - AtomAttentionDecoder.forward
      - AtomTransformer.forward (called transitively via atom_encoder/atom_decoder)
      - AtomDiffusion.preconditioned_network_forward (casts kwargs into score_model)
      - nn.Linear.forward (nuclear option -- casts input to weight.dtype at
        every Linear call; catches fp32 leaks anywhere in the model tree)

    Returns list of patch descriptions installed.
    """
    installed = []
    try:
        from boltz.model.modules.diffusionv2 import DiffusionModule
        DiffusionModule.forward = _make_diffusion_module_forward_dtype_safe(target_dtype)
        installed.append(f"DiffusionModule.forward -> Dynamo-safe (target={target_dtype})")
    except (ImportError, AttributeError) as e:
        installed.append(f"DiffusionModule.forward patch SKIPPED: {e}")

    try:
        from boltz.model.modules.encodersv2 import AtomAttentionEncoder
        AtomAttentionEncoder.forward = _make_atom_attention_encoder_forward_dtype_safe(target_dtype)
        installed.append(f"AtomAttentionEncoder.forward -> Dynamo-safe (target={target_dtype})")
    except (ImportError, AttributeError) as e:
        installed.append(f"AtomAttentionEncoder.forward patch SKIPPED: {e}")

    try:
        from boltz.model.modules.encodersv2 import AtomAttentionDecoder
        AtomAttentionDecoder.forward = _make_atom_attention_decoder_forward_dtype_safe(target_dtype)
        installed.append(f"AtomAttentionDecoder.forward -> Dynamo-safe (target={target_dtype})")
    except (ImportError, AttributeError) as e:
        installed.append(f"AtomAttentionDecoder.forward patch SKIPPED: {e}")

    try:
        from boltz.model.modules.transformers import AtomTransformer
        AtomTransformer.forward = _make_atom_transformer_forward_dtype_safe(target_dtype)
        installed.append(f"AtomTransformer.forward -> Dynamo-safe (target={target_dtype})")
    except (ImportError, AttributeError) as e:
        installed.append(f"AtomTransformer.forward patch SKIPPED: {e}")

    # Crucial fix: preconditioned_network_forward needs to cast the
    # full network_condition_kwargs (s_inputs, s_trunk, ...) to target_dtype
    # because Boltz2.forward:555 explicitly .float()-casts s_trunk and s_inputs
    # before calling structure_module.sample. Without this, fp32 tensors leak
    # into the compiled score_model.
    try:
        from boltz.model.modules.diffusionv2 import AtomDiffusion
        AtomDiffusion.preconditioned_network_forward = _make_preconditioned_forward_dtype_safe(target_dtype)
        installed.append(f"AtomDiffusion.preconditioned_network_forward -> Dynamo-safe kwargs cast (target={target_dtype})")
    except (ImportError, AttributeError) as e:
        installed.append(f"AtomDiffusion.preconditioned_network_forward patch SKIPPED: {e}")



    # Nuclear option for Dynamo: patch nn.Linear.forward to auto-cast
    # input dtype to match weight dtype. This handles the case where Dynamo
    # compiles individual Linear.forward frames as separate NEFFs (which
    # happens with torch_neuronx.neuron_dynamo_backend under fullgraph=False):
    # any Linear call with fp32 input + bf16 weight would produce a
    # torch.aten.mm dtype mismatch.
    #
    # Rationale: Boltz's original code relies on autocast(enabled=False) blocks
    # + .float() casts to force fp32 compute. Under Dynamo, those autocast
    # contexts don't propagate through the compiled graph. The .float() casts
    # are traced literally (fp32 output), breaking the bf16 weight assumption.
    # Auto-casting input to weight.dtype at Linear.forward is a safe universal
    # fix: works in eager, works in Dynamo, preserves bf16 weight throughput.
    _apply_linear_forward_dtype_safe(target_dtype)
    installed.append(f"nn.Linear.forward -> auto-cast input to weight.dtype (Dynamo-safe universal fix)")

    # Force single_to_keys to emit target_dtype (compile_safe variant) -- the
    # atom windowing einsum feeds into the compiled score model's attention.
    try:
        import boltz.model.modules.encodersv2 as _encv2
        _encv2.single_to_keys = _make_single_to_keys_dtype_safe(target_dtype)
        installed.append(f"encodersv2.single_to_keys -> force target_dtype (compile_safe variant)")
    except (ImportError, AttributeError) as e:
        installed.append(f"single_to_keys compile_safe patch SKIPPED: {e}")

    # RelativePositionEncoder.forward -- cast the final cat to the linear
    # weight dtype so --compile_pairformer/--compile_msa don't hit a bf16 x fp32
    # matmul at encodersv2.py:109 (the trunk-compile blocker).
    try:
        import boltz.model.modules.encodersv2 as _encv2
        _encv2.RelativePositionEncoder.forward = _make_rel_pos_encoder_forward_dtype_safe(target_dtype)
        installed.append("encodersv2.RelativePositionEncoder.forward -> dtype-safe cat (trunk-compile fix)")
    except (ImportError, AttributeError) as e:
        installed.append(f"RelativePositionEncoder compile_safe patch SKIPPED: {e}")

    # ------------------------------------------------------------------
    return installed


def _apply_linear_forward_dtype_safe(target_dtype: torch.dtype):
    """Monkey-patch nn.Linear.forward to auto-cast input to weight.dtype.

    This is a universal fix for the fp32-input × bf16-weight mismatch that
    fires under torch.compile / Dynamo when Boltz's .float() casts produce
    fp32 inputs to bf16 Linear layers.

    Original: `return F.linear(input, self.weight, self.bias)`
    Patched:  cast input to self.weight.dtype if they differ.
    """
    import torch.nn.functional as F

    def _linear_forward_dtype_safe(self, input: torch.Tensor) -> torch.Tensor:
        if input.dtype != self.weight.dtype and input.is_floating_point():
            input = input.to(self.weight.dtype)
        return F.linear(input, self.weight, self.bias)

    torch.nn.Linear.forward = _linear_forward_dtype_safe

    # Also patch torch.bmm to align dtypes at the boundary. bmm is a direct op
    # (not through a Module), so Dynamo captures whatever dtype is passed at
    # the call site. Boltz has many `torch.bmm(atom_to_token.float(), x)` sites
    # that produce fp32 × bf16 mismatches under compile. Auto-cast to the
    # higher-precision operand's dtype (or target_dtype if it differs).
    _original_bmm = torch.bmm

    def _bmm_dtype_safe(input: torch.Tensor, mat2: torch.Tensor, *args, **kwargs):
        if input.dtype != mat2.dtype and input.is_floating_point() and mat2.is_floating_point():
            # Prefer target_dtype (typically bf16). If neither operand is already
            # target_dtype, use the higher-precision one.
            if mat2.dtype == target_dtype:
                input = input.to(target_dtype)
            elif input.dtype == target_dtype:
                mat2 = mat2.to(target_dtype)
            else:
                # Both differ from target; align to input's dtype conservatively.
                mat2 = mat2.to(input.dtype)
        return _original_bmm(input, mat2, *args, **kwargs)

    torch.bmm = _bmm_dtype_safe


def _make_rel_pos_encoder_forward_dtype_safe(target_dtype: torch.dtype):
    """compile_safe: RelativePositionEncoder.forward (encodersv2.py:49-120) ends with
       p = linear_layer(cat([a_rel_pos.float(), a_rel_token.float(),
                             b_same_entity.float(), a_rel_chain.float()]))
    The .float() casts feed fp32 into a bf16 Linear. In eager the .float() bypass hides
    it; under torch.compile (trunk compilation) it reaches torch-MLIR as a
    bf16 x fp32 matmul and fails to legalize.

    This drop-in forward is byte-identical to upstream EXCEPT the final cat is cast to
    the linear weight dtype before the matmul. Bit-exact in bf16 (the cast is what the
    Linear would do anyway; one-hots are exact in bf16 for these small vocab sizes).
    """
    from torch.nn.functional import one_hot

    def _forward(self, feats):
        b_same_chain = torch.eq(feats["asym_id"][:, :, None], feats["asym_id"][:, None, :])
        b_same_residue = torch.eq(feats["residue_index"][:, :, None], feats["residue_index"][:, None, :])
        b_same_entity = torch.eq(feats["entity_id"][:, :, None], feats["entity_id"][:, None, :])

        d_residue = feats["residue_index"][:, :, None] - feats["residue_index"][:, None, :]
        if self.cyclic_pos_enc and torch.any(feats["cyclic_period"] > 0):
            period = torch.where(feats["cyclic_period"] > 0, feats["cyclic_period"],
                                 torch.zeros_like(feats["cyclic_period"]) + 10000)
            d_residue = (d_residue - period * torch.round(d_residue / period)).long()
        d_residue = torch.clip(d_residue + self.r_max, 0, 2 * self.r_max)
        d_residue = torch.where(b_same_chain, d_residue, torch.zeros_like(d_residue) + 2 * self.r_max + 1)
        a_rel_pos = one_hot(d_residue, 2 * self.r_max + 2)

        d_token = torch.clip(feats["token_index"][:, :, None] - feats["token_index"][:, None, :] + self.r_max,
                             0, 2 * self.r_max)
        d_token = torch.where(b_same_chain & b_same_residue, d_token,
                              torch.zeros_like(d_token) + 2 * self.r_max + 1)
        a_rel_token = one_hot(d_token, 2 * self.r_max + 2)

        d_chain = torch.clip(feats["sym_id"][:, :, None] - feats["sym_id"][:, None, :] + self.s_max,
                             0, 2 * self.s_max)
        d_chain = torch.where((~b_same_entity) if self.fix_sym_check else b_same_chain,
                              torch.zeros_like(d_chain) + 2 * self.s_max + 1, d_chain)
        a_rel_chain = one_hot(d_chain, 2 * self.s_max + 2)

        wdt = self.linear_layer.weight.dtype
        cat = torch.cat(
            [a_rel_pos.to(wdt), a_rel_token.to(wdt),
             b_same_entity.unsqueeze(-1).to(wdt), a_rel_chain.to(wdt)],
            dim=-1,
        )
        return self.linear_layer(cat)

    return _forward


def apply_patches(
    dtype: torch.dtype = torch.float32,
    apply_pairformer: bool = True,
    apply_attention: bool = True,
    apply_opm: bool = True,
    apply_global_float_bypass: bool = True,
    compile_safe: bool = False,
    skip_empty_templates: bool = True,
    steering_potentials_dtype_fix: bool = True,
    pair_pad_mask_gather_workaround: bool = True,
) -> dict:
    """Install monkey-patches on Boltz-2 classes.

    dtype: active dtype; in bf16 the patched forwards do not cast to fp32 internally.
    compile_safe: also install the Dynamo-safe score-model patches (needed with
        torch.compile on the score model).
    Returns a dict describing which patches were installed.
    """
    global _ACTIVE_DTYPE
    _ACTIVE_DTYPE = dtype

    installed = {"dtype": str(dtype), "patches": [], "compile_safe": compile_safe}

    # Global .float() bypass for the eager trunk; the compiled score model gets the
    # source-level patches below instead (the two are complementary).
    if apply_global_float_bypass and dtype == torch.bfloat16:
        _apply_global_float_bypass(dtype)
        installed["patches"].append("torch.Tensor.float -> bf16-safe (bool/int keep converting, bf16 stays bf16)")

    if compile_safe and dtype == torch.bfloat16:
        for p in _apply_score_model_dtype_patches(dtype):
            installed["patches"].append(p)

    # --- TriangleMultiplication ---
    from boltz.model.layers.triangular_mult import (
        TriangleMultiplicationOutgoing,
        TriangleMultiplicationIncoming,
    )
    if os.environ.get("BOLTZ_TRIMUL_KCHUNK", "0") not in ("0", ""):
        # Split the contraction axis k into chunks and accumulate (same result; smaller
        # per-op graphs). Fallback for token counts whose single matmul does not compile.
        TriangleMultiplicationOutgoing.forward = _tri_mul_out_forward_kchunk
        TriangleMultiplicationIncoming.forward = _tri_mul_in_forward_kchunk
        installed["patches"].append(
            f"TriangleMultiplication{{Out,In}}going.forward -> K-CHUNKED contraction "
            f"(k_chunk={os.environ.get('BOLTZ_TRIMUL_KCHUNK')})")
    elif os.environ.get("BOLTZ_NEURON_TRIMUL", "eager").lower() == "split" and dtype == torch.bfloat16:
        TriangleMultiplicationOutgoing.forward = _tri_mul_out_forward_split
        TriangleMultiplicationIncoming.forward = _tri_mul_in_forward_split
        installed["patches"].append("TriangleMultiplication{Out,In}going.forward -> compiled prologue + bmm + compiled epilogue (BOLTZ_NEURON_TRIMUL=split)")
    else:
        TriangleMultiplicationOutgoing.forward = _tri_mul_out_forward_clean
        installed["patches"].append("TriangleMultiplicationOutgoing.forward -> clean (no .float() cast)")
        TriangleMultiplicationIncoming.forward = _tri_mul_in_forward_clean
        installed["patches"].append("TriangleMultiplicationIncoming.forward -> clean (no .float() cast)")

    # --- AttentionPairBias v1 + v2 ---
    if apply_attention:
        try:
            from boltz.model.layers.attention import AttentionPairBias as _APB_V1
            _APB_V1.forward = _attention_pair_bias_v1_forward_clean
            installed["patches"].append("attention.AttentionPairBias.forward -> clean")
        except (ImportError, AttributeError):
            pass

        try:
            from boltz.model.layers.attentionv2 import AttentionPairBias as _APB_V2
            _APB_V2.forward = _attention_pair_bias_v2_forward_clean
            installed["patches"].append("attentionv2.AttentionPairBias.forward -> clean")
        except (ImportError, AttributeError):
            pass

    # --- PairformerLayer ---
    if apply_pairformer:
        from boltz.model.layers.pairformer import PairformerLayer
        PairformerLayer.forward = (_pairformer_layer_forward_fused if _LAYER_FUSE in ("tail", "pair")
                                   else _pairformer_layer_forward_clean)
        installed["patches"].append("PairformerLayer.forward -> clean (no autocast, no .float())")

    # --- K-24 triangle attention (opt-in) ---
    if os.environ.get("BOLTZ_NEURON_TRI_ATTN", "stock").lower() == "k24":
        from boltz.model.layers.triangular_attention.attention import TriangleAttention
        from boltz_neuron import k24_tri_attn
        if not hasattr(TriangleAttention, "_k24_stock_forward"):
            TriangleAttention._k24_stock_forward = TriangleAttention.forward
            TriangleAttention.forward = k24_tri_attn.forward
        installed["patches"].append("TriangleAttention.forward -> K-24 NKI attention core (BOLTZ_NEURON_TRI_ATTN=k24)")

    # --- K-56 record the MSA depth of the current prediction (for the depth-aware stock threshold) ---
    try:
        from boltz.model.modules.trunkv2 import MSAModule
        if not hasattr(MSAModule, "_k56_orig_forward"):
            MSAModule._k56_orig_forward = MSAModule.forward

            def _msa_module_forward_depth(self, z, emb, feats, use_kernels=False):
                msa = feats.get("msa")
                _CUR_MSA_DEPTH[0] = int(msa.shape[1]) if msa is not None and msa.dim() >= 2 else 0
                return MSAModule._k56_orig_forward(self, z, emb, feats, use_kernels=use_kernels)

            MSAModule.forward = _msa_module_forward_depth
    except Exception:
        pass

    # --- K-52 cross-layer graphs (opt-in) ---
    if os.environ.get("BOLTZ_NEURON_XLAYER", "0") == "1" and dtype == torch.bfloat16:
        from boltz.model.layers.pairformer import PairformerModule
        if not hasattr(PairformerModule, "_k52_stock_forward"):
            PairformerModule._k52_stock_forward = PairformerModule.forward
            PairformerModule.forward = _pairformer_module_forward_xlayer
        installed["patches"].append("PairformerModule.forward -> layer tail + next layer's trimul prologue per graph (BOLTZ_NEURON_XLAYER=1)")

    # --- K-38 MSA layer fusion (opt-in) ---
    if os.environ.get("BOLTZ_NEURON_MSA_FUSE", "0") == "1" and dtype == torch.bfloat16:
        from boltz.model.modules.trunkv2 import MSALayer
        if not hasattr(MSALayer, "_k38_stock_forward"):
            MSALayer._k38_stock_forward = MSALayer.forward
            MSALayer.forward = _msa_layer_forward_fused
        installed["patches"].append("MSALayer.forward -> compiled MSA transition + split pair stack (BOLTZ_NEURON_MSA_FUSE=1)")

    # --- OuterProductMean ---
    if apply_opm:
        try:
            from boltz.model.layers.outer_product_mean import OuterProductMean
            OuterProductMean.forward = _outer_product_mean_forward_clean
            installed["patches"].append("OuterProductMean.forward -> clean")
        except (ImportError, AttributeError):
            pass

    # --- encodersv2.single_to_keys + get_indexing_matrix (dtype safety fixes) ---
    if dtype == torch.bfloat16:
        try:
            import boltz.model.modules.encodersv2 as _encv2
            # In compile_safe mode, _apply_score_model_dtype_patches already installed the
            # force-target-dtype variant of single_to_keys; do not overwrite it.
            if not compile_safe:
                _encv2.single_to_keys = _single_to_keys_dtype_safe
                installed["patches"].append("encodersv2.single_to_keys -> dtype-safe (bf16 einsum fix)")
            _encv2.get_indexing_matrix = _make_get_indexing_matrix_dtype_aware(dtype)
            _encv2.FourierEmbedding.forward = _fourier_embedding_forward_clean
            installed["patches"].append(f"encodersv2.get_indexing_matrix -> dtype={dtype} (bf16 fix)")
            installed["patches"].append("encodersv2.FourierEmbedding.forward -> dtype-safe (bf16 fix)")
            # RelativePositionEncoder builds int one-hots then .float()s them into a full
            # [N,N,139] fp32 cat; the global bypass keeps genuine int->fp32 casts, so install
            # the dtype-safe forward here too (bit-exact: one-hots are exact in bf16).
            if not compile_safe:
                _encv2.RelativePositionEncoder.forward = _make_rel_pos_encoder_forward_dtype_safe(dtype)
                installed["patches"].append(
                    "encodersv2.RelativePositionEncoder.forward -> dtype-safe cat")
        except (ImportError, AttributeError):
            pass

        try:
            from boltz.model.modules.diffusionv2 import AtomDiffusion
            AtomDiffusion.preconditioned_network_forward = _make_preconditioned_forward_dtype_safe(dtype)
            installed["patches"].append(f"AtomDiffusion.preconditioned_network_forward -> cast to {dtype} at score_model boundary")
        except (ImportError, AttributeError):
            pass

        try:
            from boltz.model.modules.confidencev2 import ConfidenceModule
            _orig_conf_forward = ConfidenceModule.forward
            ConfidenceModule.forward = _make_confidence_forward_dtype_safe(dtype, _orig_conf_forward)
            installed["patches"].append(f"ConfidenceModule.forward -> cast x_pred to {dtype} at entry")
        except (ImportError, AttributeError):
            pass

    # --- Dropout mask (eval mode) ---
    _apply_dropout_patch()
    installed["patches"].append("get_dropout_mask -> eval-mode scalar")

    # --- Steering potentials (only used when fk_steering is on) ---
    # ORDER MATTERS: the VDW workaround REPLACES VDWOverlapPotential.compute_args, so it must
    # run BEFORE _apply_steering_potentials_dtype_patch, which WRAPS compute_args.
    if pair_pad_mask_gather_workaround:
        _vdw_patched = _apply_pair_pad_mask_gather_workaround()
        if _vdw_patched:
            installed["patches"].append(
                "VDWOverlapPotential.pair_pad_mask -> gather-free prefix compare "
                "(neuronx-cc remat_optimization hang workaround; bit-exact)")

    if os.environ.get("BOLTZ_NEURON_STATIC_STEERING", "1") not in ("0", "false", "no") and _apply_flat_bottom_static_shape_patch():
        installed["patches"].append("FlatBottomPotential.compute_function -> torch.where (static shapes; bit-exact)")
    if os.environ.get("BOLTZ_NEURON_DEVICE_ALIGN", "0") == "1":
        _da = _apply_device_align_patch()
        if _da:
            installed["patches"].append(f"diffusion sampler -> {_da} (BOLTZ_NEURON_DEVICE_ALIGN=1)")
    elif os.environ.get("BOLTZ_NEURON_FAST_SAMPLER", "0") == "1":
        _fs = _apply_fast_sampler_helpers_patch()
        if _fs:
            installed["patches"].append(f"diffusion sampler helpers -> {_fs} (BOLTZ_NEURON_FAST_SAMPLER=1)")
    _pc = _apply_potential_particle_chunk_patch()
    if _pc:
        installed["patches"].append(f"Potential.compute / compute_gradient -> chunked over particles ({_pc})")

    if steering_potentials_dtype_fix and dtype != torch.float32:
        _pot_patched = _apply_steering_potentials_dtype_patch()
        if _pot_patched:
            installed["patches"].append(
                f"steering potentials compute_args -> fp32-safe feats "
                f"({len(_pot_patched)} classes: {','.join(_pot_patched)})")

    # --- max_parallel_samples as a cap ---
    # Boltz 2.2.1 computes sample_ids.chunk(multiplicity % max_parallel_samples + 1), i.e. a chunk
    # COUNT from a modulus (ds=25, mps=5 -> ONE chunk of 25). With the fix the count becomes
    # ceil(multiplicity / max_parallel_samples), so the value caps samples per chunk. Bit-exact
    # whenever ds <= max_parallel_samples. On by default on trn2 (preamble sets it, plus an
    # N-dependent --max_parallel_samples); BOLTZ_FIX_MAX_PARALLEL_SAMPLES=0 restores stock chunking.
    if os.environ.get("BOLTZ_FIX_MAX_PARALLEL_SAMPLES", "") == "1":
        try:
            import math as _math
            from boltz.model.modules.diffusionv2 import AtomDiffusion as _AD

            _orig_chunk = torch.Tensor.chunk

            # Auto samples-per-call (trn2 default, BOLTZ_NEURON_AUTO_MPS=1): measured DP=4 throughput,
            # SDK 2.33 trn2.3xlarge LNC=2, 2026-11-11 (folding-neuron K-27). At ds >= 16 one call of all
            # samples spills the [samples*heads, N, N] attention scores to HBM in 1 KB DMAs once N >= ~320;
            # 5 per call is +23-28% at 352-544 tokens and +8% at 704. Below ~256 tokens the full batch is
            # best (192 tokens: 5 per call is -10%). At ds <= 8 the choice is within ~5%, keep the user's.
            _AUTO = os.environ.get("BOLTZ_NEURON_AUTO_MPS", "0") == "1"
            _AUTO_MIN_N = int(os.environ.get("BOLTZ_NEURON_AUTO_MPS_MIN_N", "288"))
            _AUTO_MPS = int(os.environ.get("BOLTZ_NEURON_AUTO_MPS_VALUE", "5"))
            _logged = set()

            def _make_fixed_sample(orig_sample):
                def _sample(self, *a, **kw):
                    mps = kw.get("max_parallel_samples", None)
                    mult = kw.get("multiplicity", None)
                    if _AUTO and mult is not None and mult >= 16:
                        st = kw.get("s_trunk", None)
                        n_tok = st.shape[1] if st is not None and st.dim() >= 2 else None
                        if n_tok is not None:
                            want = _AUTO_MPS if n_tok >= _AUTO_MIN_N else mult
                            if (n_tok, mult, want) not in _logged:
                                _logged.add((n_tok, mult, want))
                                print(f"[boltz-neuron] samples per diffusion call: {want} "
                                      f"(N={n_tok}, diffusion_samples={mult}; BOLTZ_NEURON_AUTO_MPS)", flush=True)
                            kw["max_parallel_samples"] = mps = want
                    if mps is None or mult is None:
                        return orig_sample(self, *a, **kw)
                    _want = max(1, _math.ceil(mult / mps))
                    _shipped = mult % mps + 1

                    def _patched_chunk(t, n, dim=0):
                        if n == _shipped and t.numel() == mult:
                            return _orig_chunk(t, _want, dim)
                        return _orig_chunk(t, n, dim)

                    torch.Tensor.chunk = _patched_chunk
                    try:
                        return orig_sample(self, *a, **kw)
                    finally:
                        torch.Tensor.chunk = _orig_chunk

                return _sample

            _AD.sample = _make_fixed_sample(_AD.sample)
            installed["patches"].append(
                "AtomDiffusion.sample -> max_parallel_samples treated as a cap")
        except (ImportError, AttributeError) as e:
            installed["patches"].append(f"max_parallel_samples fix SKIPPED: {e}")

    # --- SP-TUNE(null-guidance): contact guidance off when it would add exactly zero (opt-in) ---
    if _SKIP_NULL_GUIDANCE:
        try:
            from boltz.model.modules.diffusionv2 import AtomDiffusion as _ADg
            _ADg.sample = _make_null_guidance_skip(_ADg.sample)
            installed["patches"].append(
                "AtomDiffusion.sample -> contact guidance off without contacts/forced templates "
                "(BOLTZ_NEURON_SKIP_NULL_GUIDANCE=1; exact)")
        except (ImportError, AttributeError) as e:
            installed["patches"].append(f"null-guidance skip SKIPPED: {e}")

    # --- Skip the template module when the batch has no templates ---
    # Its output is exactly zero then (and it is a large all-zero cast); inputs with
    # templates are untouched.
    if skip_empty_templates:
        try:
            import boltz.model.modules.trunkv2 as _tv2
            for _cls in ("TemplateV2Module", "TemplateModule"):
                _c = getattr(_tv2, _cls, None)
                if _c is None:
                    continue
                _c.forward = _make_template_skip_when_empty(_c.forward)
                installed["patches"].append(
                    f"trunkv2.{_cls}.forward -> return zeros when template_mask.any() is False")
        except (ImportError, AttributeError) as e:
            installed["patches"].append(f"template skip SKIPPED: {e}")

    return installed


def _apply_global_float_bypass(target_dtype: torch.dtype):
    """In bf16 mode: patch torch.Tensor.float so that:
       - already-`target_dtype` tensors return self (no cast)
       - all other tensors convert to `target_dtype` (NOT fp32)

    This aggressively neutralizes ALL `.float()` sites in Boltz-2, routing them
    to bf16 in bf16 mode. Bool/int -> bf16 is still a valid conversion.
    The model weights are already bf16 (via model.to(bf16)), so this ensures
    inputs match weights in every Linear layer.
    """
    _original_float = torch.Tensor.float

    def _redirect_float(self):
        if self.dtype == target_dtype:
            return self
        return self.to(target_dtype)

    torch.Tensor.float = _redirect_float


def _apply_pair_pad_mask_gather_workaround():
    """Replace `atom_pad_mask[pair_index].all(dim=0)` with an equivalent compare.

    WHY: that indexing lowers to a `stablehlo.gather` fed by an
    `AwsNeuronCustomNativeKernel` custom_call, and on neuronx-cc 2.27.2878.0
    (Beta 5) the dataflow `custom_call -> gather` makes the backend pass
    `remat_optimization` **never terminate** -- it is a compiler defect, not resource exhaustion.

    Without this, `fk_steering=True` cannot compile at larger N: `VDWOverlapPotential`
    builds `triu_indices(A, A, 1)` over all atom pairs.

    THE REWRITE IS EXACT -- IT DOES NOT APPROXIMATE OR SKIP ANY PAIR.
    `atom_pad_mask` is a contiguous prefix of ones because
    `boltz/data/pad.py:pad_dim` pads right-only with `value=0`. Hence
    `mask[i] == (i < n_real)` and

        mask[pair_index].all(dim=0) == (idx0 < n_real) & (idx1 < n_real)

    All-pairs comparison is REQUIRED model behaviour: folding brings residues that
    are distant in sequence into physical contact, so a sequence-local or
    distance-cutoff approximation would change predictions. Every pair is still
    evaluated here; only the *gather* is removed.

    Verified bit-exact on 9 shape/padding combinations, plus an adversarial
    non-prefix mask that correctly differs (documenting the precondition).

    Effect on compile time for that subgraph: timeout -> 22 s.

    SAFETY: if the mask is ever NOT a prefix (should be impossible for a padding
    mask), we detect it and fall back to the original gather rather than silently
    computing something different.
    """
    import boltz.model.potentials.potentials as _pot
    from boltz.data import const as _const

    patched = []

    cls = getattr(_pot, "VDWOverlapPotential", None)
    if cls is None or "compute_args" not in cls.__dict__:
        return patched

    def compute_args(self, feats, parameters):
        # Re-implementation of boltz/model/potentials/potentials.py:438-495 with
        # TWO changes, both perf-only and numerically exact:
        #
        #  (1) The five 12.78M-element gathers off `pair_index` are computed on the
        #      HOST instead of on device, to dodge a neuronx-cc
        #      `remat_optimization` non-termination on `custom_call -> gather`.
        #      Without this, fk_steering cannot compile at all at N>=682.
        #
        #  (2) That host-side work is CACHED across sampling steps. `compute()` is
        #      called from inside the diffusion loop (diffusionv2.py:398-414) every
        #      `fk_resampling_interval`=3 steps -> ~18x per structure at s=50. But
        #      `pair_index` and all three masks depend ONLY on `feats` (topology),
        #      never on `atom_coords_denoised` and never on t. Uncached we rebuilt
        #      triu_indices(5056,5056,1) -- a 204 MB CPU allocation -- and redid
        #      four 12.78M-element gathers on every call (~3.7 GB of redundant
        #      allocation per structure).
        #
        # Only `parameters["buffer"]` is t-dependent (it can be a ParameterSchedule),
        # and it is applied AFTER the cached part, so caching the index/mask
        # computation is safe.
        #
        # ALL PAIRS ARE STILL ENUMERATED AND EVALUATED -- no cutoff, no sampling.

        # Cache key: identity + shape of the feats tensors that feed the
        # computation. A new batch gets new tensor objects -> cache miss.
        key = (id(feats["atom_pad_mask"]), tuple(feats["atom_pad_mask"].shape),
               id(feats["atom_to_token"]), tuple(feats["atom_to_token"].shape),
               id(feats["asym_id"]), id(feats["connected_chain_index"]))
        cached = getattr(self, "_oc_pair_cache", None)

        if cached is not None and cached[0] == key:
            pair_index, atom_vdw_radii = cached[1], cached[2]
        else:
            atom_chain_id = (
                torch.bmm(
                    feats["atom_to_token"].to(torch.float32),
                    feats["asym_id"].unsqueeze(-1).to(torch.float32),
                ).squeeze(-1).long()
            )[0]
            atom_pad_mask = feats["atom_pad_mask"][0].bool()
            chain_sizes = torch.bincount(atom_chain_id[atom_pad_mask])
            single_ion_mask = (chain_sizes > 1)[atom_chain_id]

            vdw_radii = torch.zeros(_const.num_elements, dtype=torch.float32,
                                    device=atom_chain_id.device)
            vdw_radii[1:119] = torch.tensor(_const.vdw_radii, dtype=torch.float32,
                                            device=atom_chain_id.device)
            atom_vdw_radii = (
                feats["ref_element"].to(torch.float32) @ vdw_radii.unsqueeze(-1)
            ).squeeze(-1)[0]

            dev = atom_chain_id.device

            # All-pairs index on the HOST. 12.78M x 2 int64 = 204 MB on CPU; the
            # filtered result that reaches the device is ~1000x smaller.
            pi_c = torch.triu_indices(atom_chain_id.shape[0],
                                      atom_chain_id.shape[0], 1, device="cpu")
            pad_c = atom_pad_mask.cpu()
            ion_c = single_ion_mask.cpu()
            chain_c = atom_chain_id.cpu()

            # atom_pad_mask is a contiguous prefix of ones (boltz/data/pad.py
            # pad_dim pads right-only with value=0), so
            #   mask[pair_index].all(dim=0) == (idx0 < n_real) & (idx1 < n_real)
            # Fall back to the real gather if that precondition ever fails.
            n_total = int(pad_c.numel())
            n_real = int(pad_c.sum().item())
            if n_real != n_total and bool(pad_c[n_real:].any().item()):
                pair_pad_mask = pad_c[pi_c].all(dim=0)
            elif n_real == n_total:
                pair_pad_mask = torch.ones(pi_c.shape[1], dtype=torch.bool)
            else:
                pair_pad_mask = (pi_c[0] < n_real) & (pi_c[1] < n_real)

            pair_ion_mask = ion_c[pi_c[0]] * ion_c[pi_c[1]]

            num_chains = int(chain_c.max().item()) + 1
            cci = feats["connected_chain_index"][0].cpu()
            connected_chain_matrix = torch.eye(num_chains, dtype=torch.bool)
            connected_chain_matrix[cci[0], cci[1]] = True
            connected_chain_matrix[cci[1], cci[0]] = True
            connected_chain_mask = connected_chain_matrix[chain_c[pi_c[0]],
                                                          chain_c[pi_c[1]]]

            keep = pair_pad_mask * pair_ion_mask * ~connected_chain_mask
            pair_index = pi_c[:, keep].to(dev)

            self._oc_pair_cache = (key, pair_index, atom_vdw_radii)

        # t-dependent part -- recomputed every call, cheap (operates on the
        # FILTERED pair set, typically ~1000x smaller than all-pairs).
        lower_bounds = atom_vdw_radii[pair_index].sum(dim=0) * (
            1.0 - parameters["buffer"])
        upper_bounds = None
        k = torch.ones_like(lower_bounds)

        return pair_index, (k, lower_bounds, upper_bounds), None, None, None

    cls.compute_args = compute_args
    patched.append("VDWOverlapPotential.compute_args")
    return patched


def _apply_fast_sampler_helpers_patch():
    """K-30: the diffusion sampler's per-step helpers as few device graphs (default on trn2).

    Each of the 50 sampling steps runs compute_random_augmentation (a random rotation from a random quaternion:
    ~20 tiny eager ops, 3.0-6.7 ms) and weighted_rigid_align (centroids, 3x3 covariance, SVD, det, ~30 tiny
    eager ops, 5.5-8.2 ms). As eager ops each is a separate device launch; at LNC=2 every launch also syncs the two
    physical cores, so these steps cost ~16 ms at LNC=2 vs ~10 ms at LNC=1 (measured), ~0.8 s of a 5 s
    prediction at 192 tokens. Here: weighted_rigid_align is one compiled graph for the reductions/covariance, the
    3x3 SVD + det on the CPU (9 numbers), and one compiled graph to apply the rotation -- same math, fp32 (5A7M /
    3W7T within 0.11 A of stock, same seed). Measured DP=4 at LNC=2: 8EIL ds=1 +3.5%, 8CPK +2.1%. Optionally
    (BOLTZ_NEURON_FAST_SAMPLER_AUG=1) the per-step random rotation is drawn on the CPU (+7% at 8EIL, but a
    different random stream). Opt-in (K-30)."""
    try:
        import boltz.model.modules.utils as U
        import boltz.model.loss.diffusionv2 as L
        import boltz.model.modules.diffusionv2 as D
    except Exception:
        return ""
    if getattr(L, "_bn_fast_align", False):
        return "already"

    def _cov(true_coords, pred_coords, weights, mask):
        w = (mask * weights).unsqueeze(-1)
        tc = (true_coords * w).sum(dim=-2, keepdim=True) / w.sum(dim=-2, keepdim=True)
        pc = (pred_coords * w).sum(dim=-2, keepdim=True) / w.sum(dim=-2, keepdim=True)
        t0 = true_coords - tc
        p0 = pred_coords - pc
        cov = torch.einsum("bni,bnj->bij", w * p0, t0)
        return t0, pc, cov

    def _apply(t0, pc, rot):
        return torch.einsum("bni,bji->bnj", t0, rot) + pc

    _c = {}

    def _get(name, fn):
        f = _c.get(name)
        if f is None:
            f = _c[name] = torch.compile(fn, backend="neuron", fullgraph=True, dynamic=False)
        return f

    _orig_align = L.weighted_rigid_align

    def weighted_rigid_align(true_coords, pred_coords, weights, mask):
        if true_coords.device.type != "neuron" or true_coords.dim() != 3:
            return _orig_align(true_coords, pred_coords, weights, mask)
        dt = true_coords.dtype
        f32 = torch.float32   # .to(): boltz-neuron's bf16 bypass makes .float() a no-op on bf16 tensors
        t0, pc, cov = _get("cov", _cov)(true_coords.to(f32), pred_coords.to(f32), weights.to(f32), mask.to(f32))
        c = cov.cpu().to(f32)
        Uu, S, V = torch.linalg.svd(c)
        V = V.mH
        rot = torch.einsum("bij,bkj->bik", Uu, V)
        Fm = torch.eye(3, dtype=c.dtype)[None].repeat(c.shape[0], 1, 1)
        Fm[:, -1, -1] = torch.det(rot)
        rot = torch.einsum("bij,bjk,blk->bil", Uu, Fm, V)
        out = _get("apply", _apply)(t0, pc, rot.to(t0.device))
        return out.to(dt)

    L.weighted_rigid_align = weighted_rigid_align
    if hasattr(D, "weighted_rigid_align"):
        D.weighted_rigid_align = weighted_rigid_align

    _orig_aug = U.compute_random_augmentation

    def compute_random_augmentation(multiplicity, s_trans=1.0, device=None, dtype=torch.float32):
        if device is None or torch.device(device).type != "neuron":
            return _orig_aug(multiplicity, s_trans=s_trans, device=device, dtype=dtype)
        # draw on the CPU with the stock functions (same distribution), move the tiny result to the device once
        R, tr = _orig_aug(multiplicity, s_trans=s_trans, device="cpu", dtype=dtype)
        return R.to(device), tr.to(device)

    # Off by default: drawing the random rotations on the CPU changes the random stream (a different, equally valid
    # sample; 5A7M seed 0/1 0.65/0.74 A vs 0.61/0.60 A stock), so it is not a like-for-like change.
    if os.environ.get("BOLTZ_NEURON_FAST_SAMPLER_AUG", "0") == "1":
        U.compute_random_augmentation = compute_random_augmentation
        if hasattr(D, "compute_random_augmentation"):
            D.compute_random_augmentation = compute_random_augmentation
    L._bn_fast_align = True
    return "rigid-align: compiled reductions + CPU 3x3 SVD" + ("; random augmentation on CPU" if os.environ.get("BOLTZ_NEURON_FAST_SAMPLER_AUG", "0") == "1" else "")


def _horn_rotation(H, nsq: int = 32):
    """Optimal proper rotation for covariance H[b] = sum_n w p_n t_n^T (the stock weighted_rigid_align's
    U diag(1,1,det) V^T), without an SVD: Horn's quaternion method. The rotation's quaternion is the top
    eigenvector of a symmetric 4x4 matrix built from H; it is found by repeated squaring of the matrix shifted
    to be positive semi-definite (Gershgorin bound), so the op count is fixed and everything is elementwise or a
    small reduction -- one device graph, no host sync. det(R) = +1 by construction (no reflection case)."""
    Sxx, Sxy, Sxz = H[:, 0, 0], H[:, 1, 0], H[:, 2, 0]
    Syx, Syy, Syz = H[:, 0, 1], H[:, 1, 1], H[:, 2, 1]
    Szx, Szy, Szz = H[:, 0, 2], H[:, 1, 2], H[:, 2, 2]
    N = torch.stack([
        torch.stack([Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx], -1),
        torch.stack([Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz], -1),
        torch.stack([Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy], -1),
        torch.stack([Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz], -1)], -2)
    eye = torch.eye(4, dtype=H.dtype, device=H.device)
    diag = torch.diagonal(N, dim1=-2, dim2=-1)
    c = (N.abs().sum(-1) - 2 * diag).amax(-1).clamp_min(0)
    A = N + c[:, None, None] * eye
    for _ in range(nsq):
        A = A / (torch.diagonal(A, dim1=-2, dim2=-1).sum(-1)[:, None, None] + 1e-30)
        A = (A.unsqueeze(-1) * A.unsqueeze(-3)).sum(-2)
    d = torch.diagonal(A, dim1=-2, dim2=-1)
    # column with the largest diagonal (A ~ v v^T): one-hot of the first maximum, no gather
    first = torch.cumsum((d >= d.amax(-1, keepdim=True)).to(A.dtype), -1)
    onehot = ((first == 1) & (d >= d.amax(-1, keepdim=True))).to(A.dtype)
    v = (A * onehot[:, None, :]).sum(-1)
    q = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    r, i, j, k = q.unbind(-1)
    return torch.stack([1 - 2 * (j * j + k * k), 2 * (i * j - k * r), 2 * (i * k + j * r),
                        2 * (i * j + k * r), 1 - 2 * (i * i + k * k), 2 * (j * k - i * r),
                        2 * (i * k - j * r), 2 * (j * k + i * r), 1 - 2 * (i * i + j * j)], -1).view(-1, 3, 3)


def _apply_device_align_patch():
    """K-35: the diffusion sampler's per-step rigid alignment as ONE device graph with no host sync, and the sigma
    schedule on the host (so the three per-step .item() calls do not wait for the device queue).

    Stock weighted_rigid_align runs ~30 tiny eager ops, a 3x3 SVD and two host-side checks (`torch.any(...)` /
    `(S.abs() <= 1e-15).any()`, print-only warnings) every step; the K-30 opt-in still copied the 3x3 covariance
    to the host. Here centroids, covariance, rotation (Horn quaternion, _horn_rotation) and the rotated coordinates
    are one compiled fp32 graph. The rotation equals the SVD one to fp32 rounding (CPU check against fp64 SVD:
    rel 1e-7..5e-6 on the coordinates, same as or below fp32 SVD's own error). The two warning prints are dropped.
    BOLTZ_NEURON_DEVICE_ALIGN=0 restores stock."""
    try:
        import boltz.model.loss.diffusionv2 as L
        import boltz.model.modules.diffusionv2 as D
    except Exception:
        return ""
    if getattr(L, "_bn_device_align", False):
        return "already"

    def _align(true_coords, pred_coords, weights, mask):
        w = (mask * weights).unsqueeze(-1)
        ws = w.sum(dim=-2, keepdim=True)
        tc = (true_coords * w).sum(dim=-2, keepdim=True) / ws
        pc = (pred_coords * w).sum(dim=-2, keepdim=True) / ws
        t0 = true_coords - tc
        p0 = pred_coords - pc
        H = ((w * p0).unsqueeze(-1) * t0.unsqueeze(-2)).sum(-3)
        R = _horn_rotation(H)
        return (t0.unsqueeze(-2) * R.unsqueeze(-3)).sum(-1) + pc

    _c = {}
    _orig_align = L.weighted_rigid_align

    def weighted_rigid_align(true_coords, pred_coords, weights, mask):
        if true_coords.device.type != "neuron" or true_coords.dim() != 3:
            return _orig_align(true_coords, pred_coords, weights, mask)
        f = _c.get("a")
        if f is None:
            f = _c["a"] = torch.compile(_align, backend="neuron", fullgraph=True, dynamic=False)
        f32 = torch.float32
        dt = true_coords.dtype
        return f(true_coords.to(f32), pred_coords.to(f32), weights.to(f32), mask.to(f32)).to(dt)

    L.weighted_rigid_align = weighted_rigid_align
    if hasattr(D, "weighted_rigid_align"):
        D.weighted_rigid_align = weighted_rigid_align

    sched = ""
    if os.environ.get("BOLTZ_NEURON_HOST_SCHEDULE", "1") == "1":
        _orig_sched = D.AtomDiffusion.sample_schedule

        def sample_schedule(self, num_sampling_steps=None):
            if self.device.type != "neuron":
                return _orig_sched(self, num_sampling_steps)
            import torch.nn.functional as F
            n = num_sampling_steps if num_sampling_steps is not None else self.num_sampling_steps
            inv_rho = 1 / self.rho
            steps = torch.arange(n, dtype=torch.float32)
            s = (self.sigma_max ** inv_rho + steps / (n - 1) * (self.sigma_min ** inv_rho - self.sigma_max ** inv_rho)) ** self.rho
            return F.pad(s * self.sigma_data, (0, 1), value=0.0)

        D.AtomDiffusion.sample_schedule = sample_schedule
        sched = "; sigma schedule on host"
    L._bn_device_align = True
    return "rigid-align: one device graph (Horn quaternion, no host sync)" + sched


def _apply_potential_particle_chunk_patch():
    """Run steering potentials over the particle/sample axis in chunks (exact).

    With fk_steering the sampler holds diffusion_samples x num_particles coordinate sets (25 x 3 = 75) and every
    potential computes per-pair tensors for all of them at once. For 8clz (N=682, ~5,400 atoms) VDWOverlapPotential
    has 6.34M atom pairs, so r_ij is [75, 6.34M, 3] fp32 = 5.7 GB and value/energy [75, 6.34M] = 1.9 GB each -- more
    than one 24 GB logical core holds next to the model (measured NRT_RESOURCE on 5,706,350,592 / 1,902,116,864-byte
    allocations, 2026-11-12). compute() returns a per-particle energy and compute_gradient() a per-particle gradient,
    each a function of that particle's coordinates only, so splitting the leading axis and concatenating is exact.
    Chunk = BOLTZ_NEURON_POTENTIAL_CHUNK particles (default: enough to keep ~1.5 GB per pair tensor).
    """
    try:
        import boltz.model.potentials.potentials as P
    except Exception:
        return ""
    if getattr(P.Potential, "_bn_particle_chunk", False):
        return "already"
    _fixed = int(os.environ.get("BOLTZ_NEURON_POTENTIAL_CHUNK", "0"))
    _budget = float(os.environ.get("BOLTZ_NEURON_POTENTIAL_CHUNK_GB", "1.5")) * 1e9

    def _chunk_for(self, coords):
        if coords.dim() < 3 or coords.shape[0] <= 1:
            return 0
        if _fixed > 0:
            return _fixed if _fixed < coords.shape[0] else 0
        # largest per-pair tensor per particle ~ n_pairs x 3 x 4 bytes; n_pairs <= atoms^2 / 2 (VDW all-pairs)
        a = coords.shape[-2]
        per = a * a / 2 * 12
        c = max(1, int(_budget // per))
        return c if c < coords.shape[0] else 0

    _orig_compute = P.Potential.compute
    _orig_grad = P.Potential.compute_gradient

    def compute(self, coords, feats, parameters):
        c = _chunk_for(self, coords)
        if not c:
            return _orig_compute(self, coords, feats, parameters)
        return torch.cat([_orig_compute(self, coords[i:i + c], feats, parameters)
                          for i in range(0, coords.shape[0], c)], 0)

    def compute_gradient(self, coords, feats, parameters):
        c = _chunk_for(self, coords)
        if not c:
            return _orig_grad(self, coords, feats, parameters)
        return torch.cat([_orig_grad(self, coords[i:i + c], feats, parameters)
                          for i in range(0, coords.shape[0], c)], 0)

    P.Potential.compute = compute
    P.Potential.compute_gradient = compute_gradient
    P.Potential._bn_particle_chunk = True
    return f"budget {_budget / 1e9:.1f} GB" if not _fixed else f"{_fixed} particles"


def _apply_flat_bottom_static_shape_patch():
    """FlatBottomPotential.compute_function without data-dependent shapes (bit-exact).

    Stock boltz builds the energy with boolean-mask indexing, e.g.
        energy[neg_overflow_mask] = (k * (lower_bounds - value))[neg_overflow_mask]
    The masked tensors' sizes depend on how many pairs violate their bounds, which changes at every sampling step.
    Run eagerly on Neuron, every distinct size is a new graph: with NIM steering on 8clz (N=682, 6.34M VDW pairs)
    each VDWOverlapPotential.compute call compiled ~12 new NEFFs and took ~193 s (97% of the prediction, profiled
    2026-10-26). torch.where gives the same values with fixed shapes (the two masks are disjoint, and where neither
    holds the energy is 0, as in stock). The negation_mask bound swap is rewritten the same way.
    """
    try:
        import boltz.model.potentials.potentials as P
    except Exception:
        return False
    if getattr(P.FlatBottomPotential, "_bn_static_shape", False):
        return True

    def compute_function(self, value, k, lower_bounds, upper_bounds, negation_mask=None,
                         compute_derivative=False):
        if lower_bounds is None:
            lower_bounds = torch.full_like(value, float("-inf"))
        if upper_bounds is None:
            upper_bounds = torch.full_like(value, float("inf"))
        lower_bounds = lower_bounds.expand_as(value)
        upper_bounds = upper_bounds.expand_as(value)

        if negation_mask is not None:
            unbounded_below_mask = torch.isneginf(lower_bounds)
            unbounded_above_mask = torch.isposinf(upper_bounds)
            unbounded_mask = unbounded_below_mask + unbounded_above_mask
            assert torch.all(unbounded_mask + negation_mask)
            neg = ~negation_mask
            m_a = ~unbounded_above_mask * neg          # stock: lower <- upper, upper <- inf
            m_b = ~unbounded_below_mask * neg          # stock: upper <- lower(after step a), lower <- -inf
            inf = torch.full_like(value, float("inf"))
            lb1 = torch.where(m_a, upper_bounds, lower_bounds)
            ub1 = torch.where(m_a, inf, upper_bounds)
            ub2 = torch.where(m_b, lb1, ub1)
            lb2 = torch.where(m_b, -inf, lb1)
            lower_bounds, upper_bounds = lb2, ub2

        neg_overflow_mask = value < lower_bounds
        pos_overflow_mask = value > upper_bounds
        k_full = k.expand_as(value) if torch.is_tensor(k) else torch.full_like(value, k)
        zero = torch.zeros_like(value)
        energy = torch.where(neg_overflow_mask, k_full * (lower_bounds - value),
                             torch.where(pos_overflow_mask, k_full * (value - upper_bounds), zero))
        if not compute_derivative:
            return energy
        dEnergy = torch.where(neg_overflow_mask, -1 * k_full, torch.where(pos_overflow_mask, k_full, zero))
        return energy, dEnergy

    P.FlatBottomPotential.compute_function = compute_function
    P.FlatBottomPotential._bn_static_shape = True
    return True


def _apply_steering_potentials_dtype_patch():
    """Make the steering potentials dtype-safe under the bf16 .float() bypass.

    Required whenever ANY steering flag is on in bf16 mode (fk_steering,
    physical_guidance_update, contact_guidance_update).

    Root cause: `_apply_global_float_bypass` rewrites `torch.Tensor.float` to a
    no-op for the active dtype. Several potentials do

        feats["ref_element"].float() @ vdw_radii.unsqueeze(-1)

    where `vdw_radii` is built with an EXPLICIT `dtype=torch.float32`
    (boltz/model/potentials/potentials.py:407-415 and 451-458). With the bypass
    installed the left operand stays bf16 while the right stays fp32, and the
    matmul fails to lower:

        Failed Torch-MLIR Lowering Torch Backend IR -> StableHLO IR:
        error: matmul: input datatypes mismatched
        error: failed to legalize operation 'torch.aten.mm'

    Same hazard at potentials.py:610-629 (`torch.bmm` of `token_to_rep_atom` /
    `atom_to_token` against explicitly-fp32 arange / `token_index`).

    Fix: wrap the two `compute_args` methods that own these matmuls and force both
    operands to a single dtype. We standardize on fp32 here because the constants
    (`const.vdw_radii`, index arithmetic) are physical/index quantities where fp32
    is both cheap (tiny tensors) and safer -- these are not on the perf-critical
    score-model path.

    Without this patch, --fk_steering cannot compile at all on Neuron.
    """
    import boltz.model.potentials.potentials as _pot

    patched = []

    # WHY a save/restore of torch.Tensor.float rather than a feats pre-cast:
    #
    #   vdw_radii = torch.zeros(..., dtype=torch.float32)           # explicit fp32
    #   atom_vdw_radii = feats["ref_element"].float() @ vdw_radii    # <- mismatch
    #
    # `vdw_radii` is built INSIDE compute_args, after any wrapper we install, so
    # we cannot pre-cast it. And pre-casting `feats["ref_element"]` to fp32 does
    # not help either: `_apply_global_float_bypass` defines
    #     .float() -> self if self.dtype == target else self.to(target)
    # so an fp32 tensor is actively converted fp32 -> bf16 by the very next
    # `.float()` call. The pre-cast is undone.
    #
    # The only robust fix is to give the potentials their ORIGINAL fp32 `.float()`
    # semantics for the duration of the call. These potentials operate on small
    # index / physical-constant tensors well off the perf-critical score-model
    # path, so fp32 there is effectively free.
    #
    # Verified by a direct lowering test: matched-dtype
    # operands lower fine; any mismatch fails with
    #   "matmul: input datatypes mismatched / failed to legalize torch.aten.mm".
    def _wrap_compute_args(cls):
        # Only wrap classes that define compute_args THEMSELVES; wrapping an
        # inherited attribute would double-wrap via the subclass.
        if "compute_args" not in cls.__dict__:
            return False
        orig = cls.__dict__["compute_args"]

        def compute_args(self, feats, parameters, *a, **kw):
            saved = torch.Tensor.float
            torch.Tensor.float = _ORIGINAL_TENSOR_FLOAT
            try:
                out = orig(self, feats, parameters, *a, **kw)
            finally:
                torch.Tensor.float = saved
            # Second upstream hazard, independent of dtype: Potential.compute
            # does `if index.shape[1] == 0` (potentials.py:29), but several
            # compute_args return a 1-D `index` when the corresponding feature
            # is absent (e.g. ContactPotentital returns
            # feats["contact_pair_index"][0], which is 1-D/empty for inputs with
            # no contact constraints). That raises
            #     IndexError: tuple index out of range
            # before any device work happens. Normalize to 2-D so compute() can
            # take its intended empty-index early return.
            try:
                idx = out[0]
                if isinstance(idx, torch.Tensor) and idx.dim() < 2:
                    out = (idx.reshape(1, -1),) + tuple(out[1:])
            except (TypeError, IndexError):
                pass
            return out

        cls.compute_args = compute_args
        return True

    for name in ("PoseBustersPotential", "ConnectionsPotential",
                 "VDWOverlapPotential", "SymmetricChainCOMPotential",
                 "StereoBondPotential", "ChiralAtomPotential",
                 "PlanarBondPotential", "TemplateReferencePotential",
                 "ContactPotentital"):
        cls = getattr(_pot, name, None)
        if cls is not None and _wrap_compute_args(cls):
            patched.append(name)

    return patched


def _apply_dropout_patch():
    """Mandatory monkey-patch: eval-mode dropout returns scalar 1.0."""
    import boltz.model.layers.dropout as _boltz_dropout

    def _eval_dropout_mask(dropout, z, training, columnwise=False):
        return torch.tensor(1.0, dtype=z.dtype, device=z.device)

    _boltz_dropout.get_dropout_mask = _eval_dropout_mask
    # Propagate through the modules that already imported the symbol
    import boltz.model.layers.pairformer as _p
    _p.get_dropout_mask = _eval_dropout_mask
    try:
        import boltz.model.modules.trunkv2 as _tv2
        _tv2.get_dropout_mask = _eval_dropout_mask
    except (ImportError, AttributeError):
        pass
    try:
        import boltz.model.modules.trunk as _tv1
        _tv1.get_dropout_mask = _eval_dropout_mask
    except (ImportError, AttributeError):
        pass


def _make_template_skip_when_empty(orig_forward):
    """Return zeros from TemplateV2Module.forward when the batch has no templates.

    With no templates the module spends most of its time on a large all-zero [B,T,N,N] cast
    and returns exactly zero: (v * template_mask).sum() is 0, relu(0) is 0, and u_proj has no
    bias, so the output is 0 and Boltz2.forward adds it to z. Returning zeros is therefore
    bit-exact. The check is per call, so inputs with templates take the normal path.
    Output shape/dtype match z: [B, N, N, token_z].
    """
    def _forward(self, z, feats, pair_mask, use_kernels: bool = False):
        tm = feats.get("template_mask", None)
        if tm is not None:
            try:
                # .any() on a device tensor costs one small sync; that is ~microseconds
                # against the 1.4-11.8 s this skips. Guard is cheap relative to payoff.
                if not bool(tm.any()):
                    return torch.zeros_like(z)
            except Exception:
                pass   # never let the guard break the model; fall through to stock
        return orig_forward(self, z, feats, pair_mask, use_kernels=use_kernels)
    return _forward


def apply_load_patches():
    """Force weights_only=False on torch.load and allowlist omegaconf types.

    Required because Boltz-2 checkpoints contain omegaconf.DictConfig objects
    that are not in the default weights_only=True allowlist in PyTorch >= 2.6.
    """
    _original_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _original_load(*args, **kwargs)

    torch.load = _patched_load

    try:
        import omegaconf
        torch.serialization.add_safe_globals([
            omegaconf.dictconfig.DictConfig,
            omegaconf.listconfig.ListConfig,
        ])
    except ImportError:
        pass

    # -------------------------------------------------------------------------
    # The Boltz CDN serves a checkpoint NEWER than the pinned
    # boltz==2.2.1 package. Its `diffusion_process_args` carries exactly one key
    # that v2.2.1's AtomDiffusion.__init__ does not accept:
    #     mse_rotational_alignment=True
    # which makes load_from_checkpoint die with
    #     TypeError: AtomDiffusion.__init__() got an unexpected keyword argument
    # on a FRESH install -- i.e. the documented install path is broken as of today,
    # independent of Beta 5.
    #
    # It is a TRAINING-only setting (rotational alignment inside the MSE loss) with
    # no inference effect, and it is the ONLY unaccepted key (verified by diffing the
    # checkpoint dict against the AtomDiffusion __init__ signature). Drop unknown
    # kwargs rather than pinning to an older checkpoint, so the harness keeps working
    # as upstream adds further training-only knobs -- but PRINT what was dropped, so a
    # future genuinely-inference-relevant key cannot disappear silently.
    # -------------------------------------------------------------------------
    try:
        import inspect
        from boltz.model.modules.diffusionv2 import AtomDiffusion

        if not getattr(AtomDiffusion, "_fn_kwarg_filter", False):
            _accepted = set(inspect.signature(AtomDiffusion.__init__).parameters)
            _orig_init = AtomDiffusion.__init__

            def _filtered_init(self, *a, **kw):
                dropped = sorted(k for k in kw if k not in _accepted)
                for k in dropped:
                    kw.pop(k)
                if dropped:
                    print(f"[patches] dropped checkpoint kwargs not in boltz "
                          f"AtomDiffusion signature (training-only): {dropped}")
                return _orig_init(self, *a, **kw)

            AtomDiffusion.__init__ = _filtered_init
            AtomDiffusion._fn_kwarg_filter = True
    except ImportError:
        pass
