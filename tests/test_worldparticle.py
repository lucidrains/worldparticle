import pytest
param = pytest.mark.parametrize

import torch
from torch import nn

try:
    import torch_cluster
    HAS_TORCH_CLUSTER = True
except ImportError:
    HAS_TORCH_CLUSTER = False

from torch_einops_utils import lens_to_mask
from worldparticle.worldparticle import merge_tokens, ParticleTransformerCorrector, ParticleTokenizer

@param('has_pos', (False, True))
def test_merge_tokens(
    has_pos
):
    tokens = torch.randn(2, 63, 16)
    pos = torch.randn(2, 63, 3) if has_pos else None
    lens = torch.tensor((63, 31))
    weights = None

    for _ in range(10):
        tokens, pos, weights, lens = merge_tokens(tokens, pos, weights, lens)

    assert (lens == 1).all()
    assert (weights[:, 0] >= torch.tensor([63., 31.])).all()

    # already 1 token

    tokens = torch.ones(1, 1, 16)
    pos = torch.randn(1, 1, 3)
    tokens_out, pos_out, weights_out, lens_out = merge_tokens(tokens, pos)

    assert (lens_out == 1).all()
    assert (weights_out == 1.).all()
    assert torch.allclose(tokens_out, tokens)

    # batch with masked out targets

    tokens = torch.ones(2, 3, 16)
    pos = torch.randn(2, 3, 3)
    weights = torch.ones(2, 3)
    lens = torch.tensor((1, 3))

    tokens_out, pos_out, weights_out, lens_out = merge_tokens(tokens, pos, weights = weights, lens = lens)

    assert lens_out[0] == 1
    assert weights_out[0, 0] == 1.
    assert weights_out[0, 1] == 0.

    # padded src tokens must not affect valid merges

    tokens = torch.randn(2, 8, 16)
    pos = torch.randn(2, 8, 3) if has_pos else None
    lens = torch.tensor((8, 4))
    out1 = merge_tokens(tokens, pos, lens = lens)

    tokens_mod = tokens.clone()
    tokens_mod[1, 4:] = tokens[1, 1] * 100.
    out2 = merge_tokens(tokens_mod, pos, lens = lens)

    assert torch.equal(out1.lens, out2.lens)
    assert torch.allclose(out1.tokens[1, :out1.lens[1]], out2.tokens[1, :out2.lens[1]])

@param('film_context_with_weights', (False, True))
@param('variable_length', (False, True))
def test_corrector(film_context_with_weights, variable_length):
    corrector = ParticleTransformerCorrector(
        dim = 16,
        enc_depth = 2,
        dec_depth = 2,
        enc_heads = 2,
        dec_heads = 2,
        film_context_with_weights = film_context_with_weights,
    )

    tokens = torch.randn(2, 63, 16)
    pos = torch.randn(2, 63, 3)
    lens = torch.tensor((63, 31)) if variable_length else None

    pos_delta, vel_delta, _ = corrector(tokens, pos = pos, lens = lens)

    assert pos_delta.shape == (2, 63, 3)
    assert vel_delta.shape == (2, 63, 3)

    pos_shift, _, _ = corrector(tokens, pos = pos + torch.tensor([11., -4., 7.]), lens = lens)
    assert torch.allclose(pos_delta[0], pos_shift[0], atol = 1e-5)

    (pos_delta.sum() + vel_delta.sum()).backward()
    assert all(p.grad is not None for p in corrector.parameters())

def test_predictor():
    from worldparticle.worldparticle import ParticlePredictor
    predictor = ParticlePredictor(delta_time = 0.01)

    tokens = torch.randn(2, 63, 16)
    pos = torch.randn(2, 63, 3)
    vel = torch.randn(2, 63, 3)
    forces = torch.randn(2, 63, 3)
    mass = torch.ones(2, 63)

    pos_pred, vel_pred = predictor(pos = pos, vel = vel, forces = forces, mass = mass)

    assert pos_pred.shape == (2, 63, 3)
    assert vel_pred.shape == (2, 63, 3)

@param('variable_length', (False, True))
def test_worldparticle_rollout(variable_length):
    from worldparticle.worldparticle import WorldParticle, ParticlePredictor, ParticleTransformerCorrector, ParticleTokenizer
    from torch import nn

    corrector_kwargs = dict(
        dim = 16,
        enc_depth = 2,
        dec_depth = 2,
        enc_dim_head = 6,
        enc_heads = 2,
        dec_dim_head = 6,
        dec_heads = 2
    )

    predictor = ParticlePredictor(delta_time = 0.01)

    tokenizer = ParticleTokenizer(
        dim = 16,
        dim_attr = 1,
        grid_res = 5
    )

    model = WorldParticle(
        predictor = predictor,
        corrector = corrector_kwargs,
        tokenizer = tokenizer
    )

    pos = torch.randn(2, 63, 3)
    vel = torch.randn(2, 63, 3)
    forces = torch.randn(2, 63, 3)
    mass = torch.ones(2, 63)
    lens = torch.tensor((63, 31)) if variable_length else None

    # default single step - no time dim in output

    out = model(pos = pos, vel = vel, mass = mass, forces = forces, lens = lens, attrs = mass)

    assert out.pos.shape == (2, 63, 3)
    assert out.vel.shape == (2, 63, 3)

    # explicit num_steps=1 - caller asked for trajectory, gets time dim

    out = model(pos = pos, vel = vel, mass = mass, forces = forces, lens = lens, num_steps = 1, attrs = mass)

    assert out.pos.shape == (2, 1, 63, 3)
    assert out.vel.shape == (2, 1, 63, 3)

    # multi-step rollout

    out = model(pos = pos, vel = vel, mass = mass, forces = forces, lens = lens, num_steps = 3, attrs = mass)

    assert out.pos.shape == (2, 3, 63, 3)
    assert out.vel.shape == (2, 3, 63, 3)

    # without tokenizer - tokens passed directly

    model_no_tok = WorldParticle(predictor = predictor, corrector = corrector_kwargs)

    tokens = torch.randn(2, 63, 16)
    out = model_no_tok(tokens = tokens, pos = pos, vel = vel, mass = mass, forces = forces, lens = lens)

    assert out.pos.shape == (2, 63, 3)

    # test return_initial_state

    out = model_no_tok(tokens = tokens, pos = pos, vel = vel, mass = mass, forces = forces, lens = lens, return_initial_state = True)

    assert out.pos.shape == (2, 2, 63, 3) # single step inferred, but +1 for initial
    assert torch.allclose(out.pos[:, 0], pos)

    # 4D tokens auto-infers trajectory

    tokens_4d = torch.randn(2, 3, 63, 16)
    out = model_no_tok(tokens = tokens_4d, pos = pos, vel = vel, mass = mass, forces = forces, lens = lens)

    assert out.pos.shape == (2, 3, 63, 3)

    # 4D forces auto-infers trajectory

    forces_4d = torch.randn(2, 3, 63, 3)
    out = model(pos = pos, vel = vel, mass = mass, forces = forces_4d, lens = lens, attrs = mass)

    assert out.pos.shape == (2, 3, 63, 3)

@pytest.mark.skipif(not HAS_TORCH_CLUSTER, reason = 'torch-cluster is required for dynamic neighbor derivation')
def test_dynamic_neighbor_derivation():
    b, n = 2, 10
    dim = 16

    tokenizer = ParticleTokenizer(
        dim=dim,
        dim_attr=1,
        grid_res=5,
        spatial_radius=2.0,
        boundary_radius=2.0,
        max_spatial_neighbors=5,
        max_boundary_neighbors=4
    )

    # Dense tightly packed particles
    pos = torch.randn(b, n, 3)
    vel = torch.randn(b, n, 3)
    attrs = torch.randn(b, n, 1)

    boundary_pos = torch.randn(b, 15, 3)
    boundary_attrs = torch.randn(b, 15, 1)

    # Provide no indices!
    tokens = tokenizer(
        pos=pos,
        vel=vel,
        attrs=attrs,
        boundary_pos=boundary_pos,
        boundary_attrs=boundary_attrs
    )

    assert tokens.shape == (b, n, dim)

    # Ensure gradients flow
    loss = tokens.mean()
    loss.backward()

    # zero boundary neighbors within radius
    tokens_far = tokenizer(pos = pos, vel = vel, attrs = attrs, boundary_pos = boundary_pos + 100., boundary_attrs = boundary_attrs)
    assert tokens_far.shape == (b, n, dim)
    tokens_far.mean().backward()

    # padded particles must not enter valid spatial neighborhoods
    lens = torch.tensor((10, 5))
    t1 = tokenizer(pos = pos, vel = vel, attrs = attrs, lens = lens)
    pos_mod, vel_mod = pos.clone(), vel.clone()
    pos_mod[1, 5:], vel_mod[1, 5:] = pos[1, 0], 1000.
    t2 = tokenizer(pos = pos_mod, vel = vel_mod, attrs = attrs, lens = lens)
    assert torch.allclose(t1[1, :5], t2[1, :5], atol = 1e-5)

def test_merge_tokens_tie_break_mass_conservation():
    tokens = torch.randn(2, 64, 16)
    pos = torch.randn(2, 64, 3)
    weights = torch.ones(2, 64)
    lens = torch.tensor((64, 32))

    mask = lens_to_mask(lens, 64)
    weights = weights * mask.float()

    initial_mass = weights.sum(dim = -1)

    for _ in range(5):
        tokens, pos, weights, lens = merge_tokens(
            tokens, pos, weights, lens, tie_break_duplicate_matches = True
        )

        # mass should be perfectly conserved

        assert torch.allclose(weights.sum(dim = -1), initial_mass)

        # variable length sequence boundaries should be cleanly 0 padding

        mask = lens_to_mask(lens, weights.shape[1])
        assert (weights[~mask] == 0.).all()

@param('variable_length', (False, True))
def test_worldparticle_training(variable_length):
    from worldparticle.worldparticle import WorldParticle, ParticlePredictor, ParticleTransformerCorrector, ParticleTokenizer

    predictor = ParticlePredictor(delta_time = 0.01)

    tokenizer = ParticleTokenizer(
        dim = 16,
        dim_attr = 1,
        grid_res = 5
    )

    model = WorldParticle(
        predictor = predictor,
        corrector = dict(
            dim = 16,
            enc_depth = 2,
            dec_depth = 2,
            enc_dim_head = 6,
            enc_heads = 2,
            dec_dim_head = 6,
            dec_heads = 2
        ),
        tokenizer = tokenizer,
        predict_next_latent = True
    )

    pos = torch.randn(2, 63, 3)
    vel = torch.randn(2, 63, 3)
    forces = torch.randn(2, 3, 63, 3)
    target_pos = torch.randn(2, 3, 63, 3)
    target_vel = torch.randn(2, 3, 63, 3)
    mass = torch.ones(2, 63)
    lens = torch.tensor((63, 31)) if variable_length else None

    loss, out = model(
        pos = pos,
        vel = vel,
        mass = mass,
        forces = forces,
        lens = lens,
        attrs = mass,
        target_pos = target_pos,
        target_vel = target_vel
    )

    assert out.pos.shape == (2, 3, 63, 3)
    assert out.vel.shape == (2, 3, 63, 3)

    assert loss.ndim == 0
    loss.backward()

@param('use_curriculum_learning', (False, True))
@param('variable_length', (False, True))
def test_curriculum_loss(use_curriculum_learning, variable_length):
    from worldparticle.worldparticle import WorldParticle, ParticlePredictor, ParticleTokenizer

    model = WorldParticle(
        predictor = ParticlePredictor(
            delta_time = 0.01
        ),
        corrector = dict(
            dim = 16,
            enc_depth = 1,
            dec_depth = 1,
            enc_dim_head = 6,
            enc_heads = 1,
            dec_dim_head = 6,
            dec_heads = 1
        ),
        tokenizer = ParticleTokenizer(
            dim = 16,
            dim_attr = 1,
            grid_res = 5
        ),
        use_curriculum_learning = use_curriculum_learning
    )

    pos = torch.randn(2, 10, 3)
    vel = torch.randn(2, 10, 3)
    mass = torch.ones(2, 10)
    attrs = torch.randn(2, 10, 1)
    forces = torch.randn(2, 3, 10, 3)
    target_pos = torch.randn(2, 3, 10, 3)
    target_vel = torch.randn(2, 3, 10, 3)
    
    lens = torch.tensor((10, 5)) if variable_length else None

    loss, out = model(
        pos = pos,
        vel = vel,
        mass = mass,
        forces = forces,
        lens = lens,
        attrs = attrs,
        target_pos = target_pos,
        target_vel = target_vel
    )

    assert loss.ndim == 0
    loss.backward()

def test_variable_length_loss():
    from worldparticle.worldparticle import WorldParticle, ParticlePredictor

    model = WorldParticle(
        predictor = ParticlePredictor(delta_time = 0.01),
        corrector = dict(
            dim = 16,
            enc_depth = 1,
            dec_depth = 1,
            enc_dim_head = 6,
            enc_heads = 1,
            dec_dim_head = 6,
            dec_heads = 1
        ),
        predict_next_latent = True
    )

    pos = torch.randn(2, 10, 3)
    vel = torch.randn(2, 10, 3)
    tokens = torch.randn(2, 3, 10, 16)
    forces = torch.randn(2, 3, 10, 3)
    target_pos = torch.randn(2, 3, 10, 3)
    target_vel = torch.randn(2, 3, 10, 3)
    mass = torch.ones(2, 10)
    
    lens = torch.tensor((10, 5))
    
    loss1, _ = model(
        pos = pos,
        vel = vel,
        tokens = tokens,
        mass = mass,
        forces = forces,
        lens = lens,
        target_pos = target_pos,
        target_vel = target_vel
    )
    
    # Change padded elements for the second item
    pos_mod, vel_mod, tokens_mod = pos.clone(), vel.clone(), tokens.clone()
    pos_mod[1, 5:], vel_mod[1, 5:], tokens_mod[1, :, 5:] = 1000., 1000., 1000.

    target_pos_mod = target_pos.clone()
    target_pos_mod[1, :, 5:] = 1000.

    target_vel_mod = target_vel.clone()
    target_vel_mod[1, :, 5:] = 1000.

    loss2, _ = model(
        pos = pos_mod,
        vel = vel_mod,
        tokens = tokens_mod,
        mass = mass,
        forces = forces,
        lens = lens,
        target_pos = target_pos_mod,
        target_vel = target_vel_mod
    )

    assert torch.allclose(loss1, loss2, atol = 1e-5), "Loss should ignore masked inputs and targets"
