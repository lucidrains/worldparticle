from __future__ import annotations
from collections import namedtuple

import torch
from torch import nn
from torch import cat, stack, tensor
from torch.nn import LayerNorm, Linear, Module, ModuleList, RMSNorm, Sequential, Parameter
import torch.nn.functional as F

import einx
from einops import rearrange, repeat, einsum
from einops.layers.torch import Rearrange

from x_mlps_pytorch import create_mlp

from torch_einops_utils import (
    batched_index_select,
    pad_right_ndim_to,
    pad_right_at_dim,
    pad_sequence,
    maybe,
    lens_to_mask,
    masked_mean,
    resolve_modules,
)
from torch_einops_utils.shape import shape, size, is_shape

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def last(seq):
    return seq[-1]

def divisible_by(num, den):
    return (num % den) == 0

def is_odd(n):
    return not divisible_by(n, 2)


# tensor helpers

def l2norm(t):
    return F.normalize(t, dim = -1)

def derive_neighbors_from_radius(
    pos_y,                  # (b m d)
    pos_x,                  # (b n d)
    r,
    max_num_neighbors,
    mask_x = None,          # (b n)
    mask_y = None           # (b m)
):                          # -> (b m k), (b m k)
    try:
        from torch_cluster import radius
    except ImportError:
        raise ImportError('torch-cluster must be installed to derive neighbors dynamically. Install with: pip install torch-cluster')

    b, m = shape(pos_y, '[b m] d')
    n = size(pos_x, 'b [n] d', b = b)
    device = pos_y.device

    empty_out = pos_y.new_zeros(b, m, 0, dtype = torch.long), pos_y.new_zeros(b, m, 0, dtype = torch.bool)

    def flatten_valid(pos, mask):
        num_pts = size(pos, 'b [n] d')
        pos_flat = rearrange(pos.detach(), 'b n d -> (b n) d')
        batch_ids = repeat(torch.arange(b, device = device), 'b -> (b n)', n = num_pts)
        orig_ids = torch.arange(b * num_pts, device = device)

        if not exists(mask):
            return pos_flat, batch_ids, orig_ids

        valid = rearrange(mask, 'b n -> (b n)')
        return pos_flat[valid], batch_ids[valid], orig_ids[valid]

    pos_x_flat, batch_x, orig_x = flatten_valid(pos_x, mask_x)
    pos_y_flat, batch_y, orig_y = flatten_valid(pos_y, mask_y)

    if pos_x_flat.numel() == 0 or pos_y_flat.numel() == 0:
        return empty_out

    edge_index = radius(
        pos_x_flat,
        pos_y_flat,
        r = r,
        batch_x = batch_x,
        batch_y = batch_y,
        max_num_neighbors = max_num_neighbors
    )

    dst_indices, src_indices = edge_index

    if dst_indices.numel() == 0:
        return empty_out

    dst_indices = orig_y[dst_indices]
    src_indices = orig_x[src_indices] % n

    dst_indices, perm = dst_indices.sort()
    src_indices = src_indices[perm]

    counts = torch.bincount(dst_indices, minlength = b * m)
    max_k = min(int(counts.max().item()), max_num_neighbors)

    mask = lens_to_mask(counts, max_len = max_k)

    out_indices = pos_y.new_zeros(b * m, max_k, dtype = torch.long)
    out_indices[mask] = src_indices

    out_indices = rearrange(out_indices, '(b m) k -> b m k', b = b)
    out_mask = rearrange(mask, '(b m) k -> b m k', b = b)

    return out_indices, out_mask

# 3d axial rotary embeddings

class AxialRotaryEmbeddings(Module):
    def __init__(
        self,
        dim,
        omega = 10_000
    ):
        super().__init__()
        assert divisible_by(dim, 6), f'{dim} must be divisible by 6'
        inv_freq = omega ** (-torch.arange(0, dim, 6).float() / dim)
        self.register_buffer('inv_freq', inv_freq, persistent = False)

    @property
    def device(self):
        return self.inv_freq.device

    def forward(
        self,
        pos, # (... 3)
    ):
        freqs = einsum(pos.type_as(self.inv_freq), self.inv_freq, '... p, f -> ... p f')
        return repeat(freqs, 'b ... p f -> b 1 ... (p f r)', r = 2)

def rotate_half(x):
    x = rearrange(x, '... (d r) -> ... d r', r = 2)
    x1, x2 = x.unbind(dim = -1)
    x = stack((-x2, x1), dim = -1)
    return rearrange(x, '... d r -> ... (d r)')

def apply_rotary_pos_emb(pos, t):
    dtype = t.dtype
    t = t.type_as(pos)
    return (t * pos.cos() + rotate_half(t) * pos.sin()).to(dtype)

# proposed token merging algorithm in section 3.2

TokenMergeOutput = namedtuple('TokenMergeOutput', ['tokens', 'pos', 'weights', 'lens'])

def merge_tokens(
    tokens,         # (b n d)
    pos = None,     # (b n 3)
    weights = None, # (b n)
    lens = None,    # (b)
    tie_break_duplicate_matches = True,
):
    batch, seq_len = shape(tokens, '[b n] d')
    device = tokens.device

    if not exists(lens):
        lens = torch.full((batch,), seq_len, device = device)

    # handle odd sequence length

    if is_odd(seq_len):
        tokens = pad_right_at_dim(tokens, 1, dim = 1)

        weights = maybe(pad_right_at_dim)(weights, 1)
        pos = maybe(pad_right_at_dim)(pos, 1, dim = 1)

    even_seq_len = size(tokens, 'b [n] d')

    # mask

    mask = lens_to_mask(lens, even_seq_len)

    weights = default(weights, 1.) * mask.to(tokens.dtype)

    # do the split they propose, which is just every other index

    src_tokens, tgt_tokens = rearrange(tokens, 'b (n two) d -> two b n d', two = 2)
    src_weights, tgt_weights = rearrange(weights, 'b (n two) -> two b n', two = 2)
    src_mask, tgt_mask = rearrange(mask, 'b (n two) -> two b n', two = 2)

    if exists(pos):
        src_pos, tgt_pos = rearrange(pos, 'b (n two) p -> two b n p', two = 2)

    # they do cosine sim as the distance measure for merging

    with torch.no_grad():
        sim = einsum(l2norm(src_tokens), l2norm(tgt_tokens), 'b i d, b j d -> b i j')

        mask_value = -torch.finfo(sim.dtype).max
        sim = einx.where('b j, b i j,', tgt_mask, sim, mask_value)

        closest_match_index = sim.argmax(dim = -1) # (b i)

        match_mask = torch.zeros_like(sim, dtype = torch.bool)
        match_mask.scatter_(-1, rearrange(closest_match_index, 'b i -> b i 1'), True)

        # prevent padded tokens from participating before tie breaking

        valid_pairs = rearrange(src_mask, 'b i -> b i 1') & rearrange(tgt_mask, 'b j -> b 1 j')
        match_mask &= valid_pairs

        # to prevent double merging, break ties by only allowing the highest similarity match to merge

        if tie_break_duplicate_matches:
            selected_sims = einx.where('b i j, b i j,', match_mask, sim, mask_value)
            winning_src_index = selected_sims.argmax(dim = -2)

            win_mask = torch.zeros_like(sim, dtype = torch.bool)
            win_mask.scatter_(-2, rearrange(winning_src_index, 'b j -> b 1 j'), True)
            match_mask &= win_mask

        is_merged_src = match_mask.any(dim = -1)
        is_merged_tgt = match_mask.any(dim = -2)

    # weighted merge preserving token multiplicity / mass

    matched_tgt_weights = batched_index_select(tgt_weights, closest_match_index)
    matched_tgt_weights = einx.where('b n, b n,', is_merged_src, matched_tgt_weights, 0.)

    merged_weights = src_weights + matched_tgt_weights
    denom = merged_weights.clamp(min = 1e-5)

    def weighted_merge(src, tgt):
        matched_tgt = batched_index_select(tgt, closest_match_index)
        weighted_sum = einx.multiply('b n d, b n', src, src_weights) + einx.multiply('b n d, b n', matched_tgt, matched_tgt_weights)
        return einx.divide('b n d, b n', weighted_sum, denom)

    merged_tokens = weighted_merge(src_tokens, tgt_tokens)
    merged_pos = weighted_merge(src_pos, tgt_pos) if exists(pos) else None

    # handle unmerged tokens

    tgt_mask_unmerged = tgt_mask & ~is_merged_tgt

    merged_lens_list = src_mask.sum(dim = -1).long().tolist()
    unmerged_lens_list = tgt_mask_unmerged.sum(dim = -1).long().tolist()

    def pack_and_pad(merged_t, unmerged_t, return_lens = False):
        valid_merged = merged_t[src_mask].split(merged_lens_list)
        valid_unmerged = unmerged_t[tgt_mask_unmerged].split(unmerged_lens_list)
        return pad_sequence([cat(t) for t in zip(valid_merged, valid_unmerged)], dim = 0, return_lens = return_lens)

    output_tokens, output_lens = pack_and_pad(merged_tokens, tgt_tokens, return_lens = True)
    output_weights = pack_and_pad(merged_weights, tgt_weights)
    output_pos = pack_and_pad(merged_pos, tgt_pos) if exists(pos) else None

    # return new tokens, weights, and the lengths

    return TokenMergeOutput(output_tokens, output_pos, output_weights, output_lens)

# swiglu - Shazeer et al.

class SwiGLU(Module):
    def forward(self, x):
        x, gate = x.chunk(2, dim = -1)
        return x * F.silu(gate)

# feedforward

class FeedForward(Module):
    def __init__(
        self,
        dim,
        mult = 4
    ):
        super().__init__()
        dim_inner = int(dim * mult * 2 / 3)
        self.net = Sequential(
            Linear(dim, dim_inner * 2),
            SwiGLU(),
            Linear(dim_inner, dim)
        )

    def forward(self, x):
        return self.net(x)

# attention

class Attention(Module):
    def __init__(
        self,
        dim,
        dim_head = 64,
        heads = 8
    ):
        super().__init__()
        dim_inner = dim_head * heads
        self.scale = dim_head ** -0.5

        self.to_queries_gates = Linear(dim, dim_inner * 2, bias = False)
        self.to_keys_values = Linear(dim, dim_inner * 2, bias = False)

        self.to_out = Linear(dim_inner, dim)

        self.split_heads = Rearrange('b n (h d) -> b h n d', h = heads)
        self.merge_heads = Rearrange('b h n d -> b n (h d)')

    def forward(
        self,
        tokens,
        context = None,
        context_mask = None,
        rotary_emb = None,
        context_rotary_emb = None
    ):
        context = default(context, tokens)

        queries, gates, keys, values = (
            *self.to_queries_gates(tokens).chunk(2, dim = -1),
            *self.to_keys_values(context).chunk(2, dim = -1)
        )

        queries, keys, values = (self.split_heads(t) for t in (queries, keys, values))

        if exists(rotary_emb):
            queries = apply_rotary_pos_emb(rotary_emb, queries)
            keys = apply_rotary_pos_emb(default(context_rotary_emb, rotary_emb), keys)

        queries = queries * self.scale

        sim = einsum(queries, keys, 'b h i d, b h j d -> b h i j')

        if exists(context_mask):
            sim = einx.where('b j, b h i j,', context_mask, sim, -torch.finfo(sim.dtype).max)

        attn = sim.softmax(dim = -1)

        out = einsum(attn, values, 'b h i j, b h j d -> b h i d')

        out = self.merge_heads(out)

        out = out * gates.sigmoid()
        return self.to_out(out)

# film

class FiLM(Module):
    def __init__(
        self,
        dim,
        dim_cond
    ):
        super().__init__()
        self.norm = RMSNorm(dim, elementwise_affine = False)

        self.to_gamma_beta = Linear(dim_cond, dim * 2, bias = False)
        nn.init.zeros_(self.to_gamma_beta.weight)

    def forward(
        self,
        tokens,
        cond
    ):
        normed = self.norm(tokens)
        gamma, beta = self.to_gamma_beta(cond).chunk(2, dim = -1)
        return normed * (gamma + 1.) + beta

# classes

class ResidualDynamics(Module):
    def __init__(
        self,
        dim,
        dim_hidden = None,
        num_layers = 3
    ):
        super().__init__()
        dim_hidden = default(dim_hidden, dim)

        self.net = Sequential(
            LayerNorm(dim * 2),
            create_mlp(
                dim_hidden,
                depth = num_layers - 1,
                dim_in = dim * 2,
                dim_out = dim
            )
        )

        # zero init last linear layer

        _, last_linear = last(resolve_modules(self.net, Linear))
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)

    def forward(
        self,
        curr_latent,
        next_token_embeds
    ):
        dynamics_input = cat((curr_latent, next_token_embeds), dim = -1)
        return curr_latent + self.net(dynamics_input)

CorrectorOutput = namedtuple('CorrectorOutput', ['pos', 'vel', 'hidden'])

class ParticleTransformerCorrector(Module):
    def __init__(
        self,
        dim,
        enc_depth,
        dec_depth,
        enc_dim_head = 72,
        enc_heads = 8,
        dec_dim_head = 96,
        dec_heads = 8,
        ff_mult = 4,
        pred_dim_hidden = 512,
        pred_num_layers = 5,
        film_context_with_weights = False,
        film_cond_dim = None,
        tie_break_duplicate_matches = True,
    ):
        super().__init__()
        self.returns_hidden = True
        self.dim = dim

        assert divisible_by(enc_dim_head, 6), f'enc_dim_head ({enc_dim_head}) must be divisible by 6 for 3d axial rotary embeddings'
        assert divisible_by(dec_dim_head, 6), f'dec_dim_head ({dec_dim_head}) must be divisible by 6 for 3d axial rotary embeddings'
        self.enc_axial_rotary_emb = AxialRotaryEmbeddings(enc_dim_head)
        self.dec_axial_rotary_emb = AxialRotaryEmbeddings(dec_dim_head)

        self.tie_break_duplicate_matches = tie_break_duplicate_matches

        # super token encoder - self attention -> token merge -> feed forward

        self.enc_layers = ModuleList([])

        for _ in range(enc_depth):
            self.enc_layers.append(ModuleList([
                RMSNorm(dim),
                Attention(dim, dim_head = enc_dim_head, heads = enc_heads),
                RMSNorm(dim),
                FeedForward(dim, mult = ff_mult),
            ]))

        # super token decoder - cross attention -> self attention -> feed forward

        film_cond_dim = default(film_cond_dim, dim)

        self.dec_layers = ModuleList([])

        for _ in range(dec_depth):
            self.dec_layers.append(ModuleList([
                FiLM(dim, film_cond_dim) if film_context_with_weights else RMSNorm(dim),
                RMSNorm(dim),
                Attention(dim, dim_head = dec_dim_head, heads = dec_heads),
                RMSNorm(dim),
                Attention(dim, dim_head = dec_dim_head, heads = dec_heads),
                RMSNorm(dim),
                FeedForward(dim, mult = ff_mult),
            ]))

        # optional film conditioning of cross attention context tokens with super token weights

        self.film_context_with_weights = film_context_with_weights

        if film_context_with_weights:
            self.weight_to_cond = Sequential(
                Rearrange('... -> ... 1'),
                Linear(1, film_cond_dim * 2),
                SwiGLU(),
                Linear(film_cond_dim, film_cond_dim)
            )

        # final norm and prediction head

        self.final_norm = RMSNorm(dim)

        self.to_pred = create_mlp(
            pred_dim_hidden,
            depth = pred_num_layers - 1,
            dim_in = dim,
            dim_out = 6
        )

    def forward(
        self,
        tokens,
        pos,
        weights = None,
        lens = None
    ):
        # super token encoder

        enc_tokens, enc_pos, enc_weights, enc_lens = tokens, pos, weights, lens

        for (
            attn_norm,
            attn,
            ff_norm,
            ff
        ) in self.enc_layers:
            rotary_emb = self.enc_axial_rotary_emb(enc_pos)
            enc_mask = maybe(lens_to_mask)(enc_lens, size(enc_tokens, 'b [n] d'))

            # self attention

            enc_tokens = attn(attn_norm(enc_tokens), context_mask = enc_mask, rotary_emb = rotary_emb) + enc_tokens

            # proposed token merging using cosine sim

            enc_tokens, enc_pos, enc_weights, enc_lens = merge_tokens(
                enc_tokens,
                pos = enc_pos,
                weights = enc_weights,
                lens = enc_lens,
                tie_break_duplicate_matches = self.tie_break_duplicate_matches
            )

            # feedforward

            enc_tokens = ff(ff_norm(enc_tokens)) + enc_tokens

        # super token decoder

        dec_tokens = tokens
        dec_mask = maybe(lens_to_mask)(lens, size(tokens, 'b [n] d'))
        rotary_emb = self.dec_axial_rotary_emb(pos)

        # the decoder attends to the final merged super particle tokens

        context_rotary_emb = self.dec_axial_rotary_emb(enc_pos)
        context_mask = maybe(lens_to_mask)(enc_lens, size(enc_tokens, 'b [n] d'))

        if self.film_context_with_weights and len(self.dec_layers) > 0:
            default_weights = context_mask.to(tokens.dtype) if exists(context_mask) else tokens.new_ones(*shape(enc_tokens, '[b n] d'))
            context_cond = self.weight_to_cond(default(enc_weights, default_weights))

        for (
            cross_context_norm,
            cross_norm,
            cross_attn,
            self_norm,
            self_attn,
            ff_norm,
            ff
        ) in self.dec_layers:

            context = cross_context_norm(enc_tokens, context_cond) if self.film_context_with_weights else cross_context_norm(enc_tokens)

            dec_tokens = cross_attn(
                cross_norm(dec_tokens),
                context = context,
                context_mask = context_mask,
                rotary_emb = rotary_emb,
                context_rotary_emb = context_rotary_emb
            ) + dec_tokens

            # self attention

            dec_tokens = self_attn(
                self_norm(dec_tokens),
                context_mask = dec_mask,
                rotary_emb = rotary_emb
            ) + dec_tokens

            # feedforward

            dec_tokens = ff(ff_norm(dec_tokens)) + dec_tokens

        # predict position and velocity residuals

        hidden = self.final_norm(dec_tokens)
        pos_vel = self.to_pred(hidden)
        pos_residual, vel_residual = pos_vel.chunk(2, dim = -1)

        return CorrectorOutput(pos_residual, vel_residual, hidden)

# non-neural predictor

PredictorOutput = namedtuple('PredictorOutput', ['pos', 'vel'])

class ParticlePredictor(Module):
    def __init__(
        self,
        delta_time = 1.
    ):
        super().__init__()
        self.register_buffer('delta_time', tensor(float(delta_time)))

    def forward(
        self,
        pos,
        vel,
        mass = None,
        forces = None
    ):
        dt = self.delta_time

        # section 3, equation 1: explicit prediction step

        vel_pred = vel

        if exists(forces):
            assert exists(mass), 'mass must be provided when forces are given'

            if is_shape(mass, 'b n 1'):
                mass = rearrange(mass, 'b n 1 -> b n')

            accel = einx.divide('b n p, b n', forces, mass.clamp(min = 1e-8))
            vel_pred = vel_pred + dt * accel

        pos_pred = pos + (dt / 2.) * (vel + vel_pred)

        return PredictorOutput(pos_pred, vel_pred)

# 3d lattice learnable kernel

class LearnableKernel3D(Module):
    def __init__(
        self,
        dim_in,
        dim_out,
        grid_res = 5,
        radius = 1.
    ):
        super().__init__()
        self.radius = radius
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.theta = Parameter(torch.randn(1, dim_in * dim_out, grid_res, grid_res, grid_res) * (dim_in ** -0.5))

    def forward(
        self,
        rel_pos,    # (b n k 3)
        features    # (b n k di)
    ):              # -> (b n k do)

        b, n, k = shape(rel_pos, '[b n k] 3')

        if k == 0:
            return features.new_zeros(b, n, 0, self.dim_out)

        norm_rel_pos = rel_pos / self.radius
        grid = rearrange(norm_rel_pos, 'b n k c -> 1 1 1 (b n k) c')

        weights = F.grid_sample(self.theta, grid, mode = 'bilinear', padding_mode = 'zeros', align_corners = True)
        weights = rearrange(weights, '1 (i o) 1 1 (b n k) -> b n k i o', b = b, n = n, i = self.dim_in)

        out = einsum(features, weights, 'b n k i, b n k i o -> b n k o')

        in_support = norm_rel_pos.pow(2).sum(dim = -1) <= (1. + 1e-6)
        return einx.where('b n k, b n k o,', in_support, out, 0.)

# particle tokenizer

class ParticleTokenizer(Module):
    def __init__(
        self,
        dim,
        dim_attr = 0,
        dim_boundary_attr = 0,
        grid_res = 5,
        spatial_radius = 1.,
        boundary_radius = 1.,
        topo_radius = 1.,
        max_spatial_neighbors = 32,
        max_boundary_neighbors = 32,
        mlp_depth = 2,
        dim_hidden = None,
    ):
        super().__init__()
        self.max_spatial_neighbors = max_spatial_neighbors
        self.max_boundary_neighbors = max_boundary_neighbors

        dim_hidden = default(dim_hidden, dim)

        self.kernel_spatial  = LearnableKernel3D(3 + dim_attr, dim, grid_res, spatial_radius)
        self.kernel_boundary = LearnableKernel3D(max(dim_boundary_attr, 1), dim, grid_res, boundary_radius)
        self.kernel_topo     = LearnableKernel3D(3 + dim_attr + 3, dim, grid_res, topo_radius)

        dim_mlp_in = dim * 3 + 3 + dim_attr
        self.to_tokens = create_mlp(dim_hidden, depth = mlp_depth, dim_in = dim_mlp_in, dim_out = dim)

    def forward(
        self,
        pos,                        # (b, n, 3) - predicted positions x̃
        vel,                        # (b, n, 3) - predicted velocities ṽ
        attrs = None,               # (b, n, ca) - per-particle attributes c
        pos_rest = None,            # (b, n, 3) - rest-pose positions x^0
        lens = None,                # (b,) - valid particle counts
        spatial_indices = None,     # (b, n, ks) - spatial neighbor indices
        spatial_mask = None,        # (b, n, ks)
        boundary_pos = None,        # (b, m, 3) - boundary positions x^b
        boundary_attrs = None,      # (b, m, cb) - boundary attributes c^b
        boundary_indices = None,    # (b, n, kb) - boundary neighbor indices
        boundary_mask = None,       # (b, n, kb)
        topo_indices = None,        # (b, n, kt) - topological neighbor indices
        topo_mask = None,           # (b, n, kt)
    ):
        b, n = shape(pos, '[b n] 3')

        particle_mask = maybe(lens_to_mask)(lens, n)

        attrs = default(maybe(pad_right_ndim_to)(attrs, 3), pos.new_empty(b, n, 0))
        boundary_attrs = maybe(pad_right_ndim_to)(boundary_attrs, 3)

        def aggregate(kernel, rel_pos, features, mask = None):
            if size(rel_pos, 'b n [k] 3') == 0:
                return pos.new_zeros(b, n, kernel.dim_out)

            out = kernel(rel_pos, features)
            if exists(mask):
                out = einx.multiply('b n k d, b n k', out, mask)
            return out.sum(dim = 2)

        pos_i = rearrange(pos, 'b n d -> b n 1 d')

        # spatial branch - particle-particle interactions

        if not exists(spatial_indices):
            spatial_indices, spatial_mask = derive_neighbors_from_radius(pos, pos, self.kernel_spatial.radius, self.max_spatial_neighbors, mask_x = particle_mask, mask_y = particle_mask)

        pos_j, vel_j, attrs_j = (batched_index_select(t, spatial_indices) for t in (pos, vel, attrs))
        spatial_agg = aggregate(self.kernel_spatial, pos_j - pos_i, cat((vel_j, attrs_j), dim = -1), spatial_mask)

        # boundary branch - particle-boundary interactions

        if not exists(boundary_indices) and exists(boundary_pos):
            boundary_indices, boundary_mask = derive_neighbors_from_radius(pos, boundary_pos, self.kernel_boundary.radius, self.max_boundary_neighbors, mask_y = particle_mask)

        if exists(boundary_indices) and exists(boundary_pos):
            pos_j_b = batched_index_select(boundary_pos, boundary_indices)
            attrs_j_b = batched_index_select(boundary_attrs, boundary_indices) if exists(boundary_attrs) else pos.new_ones(*boundary_indices.shape, 1)

            boundary_agg = aggregate(self.kernel_boundary, pos_j_b - pos_i, attrs_j_b, boundary_mask)
        else:
            boundary_agg = pos.new_zeros(b, n, self.kernel_boundary.dim_out)

        # topology branch - rest-shape guided interactions

        if exists(topo_indices) and exists(pos_rest):
            pos_j, vel_j, attrs_j, pos_rest_j = (batched_index_select(t, topo_indices) for t in (pos, vel, attrs, pos_rest))

            rel_pos_rest = pos_rest_j - rearrange(pos_rest, 'b n d -> b n 1 d')
            rel_pos_curr = pos_j - pos_i

            topo_agg = aggregate(self.kernel_topo, rel_pos_rest, cat((vel_j, attrs_j, rel_pos_curr), dim = -1), topo_mask)
        else:
            topo_agg = pos.new_zeros(b, n, self.kernel_topo.dim_out)

        return self.to_tokens(cat((spatial_agg, boundary_agg, topo_agg, vel, attrs), dim = -1))

# main module

Losses = namedtuple('Losses', ['pos', 'vel', 'next_latent'])
WorldParticleOutput = namedtuple('WorldParticleOutput', ['pos', 'vel'])

class WorldParticle(Module):
    def __init__(
        self,
        *,
        predictor: ParticlePredictor | dict | None = None,
        corrector: ParticleTransformerCorrector | dict,
        tokenizer: Module | None = None,
        predict_next_latent = False,    # Teoh et al. https://arxiv.org/abs/2511.05963
        next_latent_loss_weight = 1.0,
        use_curriculum_learning = True,
        dynamic_loss_temperature = 1.0,
        dynamics_hidden_dim = None,
        dynamics_num_layers = 3,
    ):
        super().__init__()
        self.tokenizer = tokenizer

        predictor = default(predictor, dict())

        self.predictor = ParticlePredictor(**predictor) if isinstance(predictor, dict) else predictor
        self.corrector = ParticleTransformerCorrector(**corrector) if isinstance(corrector, dict) else corrector

        # world model

        self.predict_next_latent = predict_next_latent
        self.next_latent_loss_weight = next_latent_loss_weight
        self.use_curriculum_learning = use_curriculum_learning
        self.dynamic_loss_temperature = dynamic_loss_temperature

        if predict_next_latent:
            assert self.corrector.returns_hidden, 'corrector must return hidden state'
            dim = self.corrector.dim
            assert exists(dim), 'corrector must have a dim attribute'

            self.dynamics_model = ResidualDynamics(
                dim = dim,
                dim_hidden = dynamics_hidden_dim,
                num_layers = dynamics_num_layers
            )

        self.register_buffer('zero', tensor(0.), persistent = False)

    def forward(
        self,
        *,
        pos,                            # (b n 3)
        vel,                            # (b n 3)
        target_pos = None,              # (b steps n 3)
        target_vel = None,              # (b steps n 3)
        tokens = None,                  # (b n d) | (b steps n d)
        mass = None,                    # (b n)
        forces = None,                  # (b n 3) | (b steps n 3)
        weights = None,                 # (b n)
        lens = None,                    # (b)
        num_steps = None,               # ()
        return_initial_state = False,
        return_loss_breakdown = False,
        # kwargs below for tokenizer
        attrs = None,
        boundary_pos = None,
        boundary_attrs = None,
        pos_rest = None,
        topo_indices = None,
        topo_mask = None,
        spatial_indices = None,
        spatial_mask = None,
        boundary_indices = None,
        boundary_mask = None,
    ):
        return_trajectory = exists(num_steps) or return_initial_state
        has_tokenizer = exists(self.tokenizer)

        # local functions

        def to_iterable(t, has_time):
            if has_time:
                return t.unbind(dim = 1)
            if isinstance(t, (list, tuple)):
                return t
            return (t,) * num_steps

        forces_has_time = is_shape(forces, 'b t n 3')
        tokens_has_time = not has_tokenizer and is_shape(tokens, 'b t n d')

        # auto-infer num steps

        if not exists(num_steps):
            if exists(target_pos):
                num_steps = size(target_pos, 'b [t] n 3') if is_shape(target_pos, 'b t n 3') else 1
            elif forces_has_time:
                num_steps = size(forces, 'b [t] n 3')
            elif tokens_has_time:
                num_steps = size(tokens, 'b [t] n d')
            else:
                num_steps = 1
            return_trajectory = (num_steps > 1) or return_initial_state

        # unpack time dimension if exists, else repeat

        forces = to_iterable(forces, forces_has_time)
        tokens = to_iterable(tokens, tokens_has_time)
        target_pos_iter = to_iterable(target_pos, is_shape(target_pos, 'b t n 3'))
        target_vel_iter = to_iterable(target_vel, is_shape(target_vel, 'b t n 3'))

        # mask and tokenizer kwargs

        mask = maybe(lens_to_mask)(lens, size(pos, 'b [n] 3'))

        base_tokenizer_kwargs = dict(
            attrs = attrs,
            boundary_pos = boundary_pos,
            boundary_attrs = boundary_attrs,
            pos_rest = pos_rest,
            topo_indices = topo_indices,
            topo_mask = topo_mask
        )

        if exists(lens):
            base_tokenizer_kwargs.update(lens = lens)

        first_step_kwargs = dict(
            spatial_indices = spatial_indices,
            spatial_mask = spatial_mask,
            boundary_indices = boundary_indices,
            boundary_mask = boundary_mask
        )

        def masked_loss(loss_fn, pred, target):
            return masked_mean(loss_fn(pred, target, reduction = 'none'), mask = mask, dim = (1, 2))

        # rollout

        curr_pos, curr_vel = pos, vel
        positions, velocities = [], []

        total_loss = self.zero
        total_pos_loss = self.zero
        total_vel_loss = self.zero
        total_latent_loss = self.zero

        cum_loss = pos.new_zeros(size(pos, '[b] n 3'))
        prev_hidden = None

        for ind, (step_forces, step_tokens, step_target_pos, step_target_vel) in enumerate(zip(forces, tokens, target_pos_iter, target_vel_iter)):
            is_first_pred = ind == 0

            pred_pos, pred_vel = self.predictor(
                pos = curr_pos,
                vel = curr_vel,
                mass = mass,
                forces = step_forces
            )

            if has_tokenizer:
                tokenizer_kwargs = {**base_tokenizer_kwargs, **first_step_kwargs} if is_first_pred else base_tokenizer_kwargs
                step_tokens = self.tokenizer(pos = pred_pos, vel = pred_vel, **tokenizer_kwargs)

            assert exists(step_tokens), 'tokens must be provided if tokenizer is not available'

            pos_residual, vel_residual, curr_hidden = self.corrector(
                tokens = step_tokens,
                pos = pred_pos,
                weights = weights,
                lens = lens
            )

            curr_pos = pred_pos + pos_residual
            curr_vel = pred_vel + vel_residual

            positions.append(curr_pos)
            velocities.append(curr_vel)

            # losses

            if exists(step_target_pos) and exists(step_target_vel):
                step_pos_loss = masked_loss(F.mse_loss, curr_pos, step_target_pos)
                step_vel_loss = masked_loss(F.mse_loss, curr_vel, step_target_vel)
                step_loss = step_pos_loss + step_vel_loss

                # world model - next latent prediction loss with stop gradient target

                step_latent_loss = self.zero

                if self.predict_next_latent and exists(prev_hidden):
                    with torch.no_grad():
                        target_tokens = self.tokenizer(pos = step_target_pos, vel = step_target_vel, **base_tokenizer_kwargs) if has_tokenizer else step_tokens
                        _, _, target_hidden = self.corrector(
                            tokens = target_tokens,
                            pos = step_target_pos,
                            weights = weights,
                            lens = lens
                        )

                    next_hidden_pred = self.dynamics_model(prev_hidden, step_tokens.detach())
                    step_latent_loss = masked_loss(F.smooth_l1_loss, next_hidden_pred, target_hidden)

                    step_loss = step_loss + self.next_latent_loss_weight * step_latent_loss

                # maybe curriculum learning

                dynamic_weight = (-cum_loss / self.dynamic_loss_temperature).exp() if self.use_curriculum_learning else 1.

                total_pos_loss = total_pos_loss + step_pos_loss.mean()
                total_vel_loss = total_vel_loss + step_vel_loss.mean()
                total_latent_loss = total_latent_loss + step_latent_loss.mean()

                total_loss = total_loss + (step_loss * dynamic_weight).mean()
                cum_loss = cum_loss + step_loss.detach()

            prev_hidden = curr_hidden

        if return_initial_state:
            positions.insert(0, pos)
            velocities.insert(0, vel)

        # stack

        positions, velocities = (stack(t, dim = 1) for t in (positions, velocities))

        if not return_trajectory:
            positions, velocities = positions[:, 0], velocities[:, 0]

        out = WorldParticleOutput(positions, velocities)

        if not (exists(target_pos) and exists(target_vel)):
            return out

        if return_loss_breakdown:
            loss_breakdown = Losses(total_pos_loss, total_vel_loss, total_latent_loss)
            return total_loss, loss_breakdown, out

        return total_loss, out
