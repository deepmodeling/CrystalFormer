import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import crystalformer.src.checkpoint as checkpoint
from crystalformer.reinforce.ppo import (
    load_ppo_checkpoints,
    make_ppo_loss_fn,
    restore_opt_state,
    train,
)


def _make_adam(lr=1e-2, clip_grad=1.0, lr_decay=0.0):
    schedule = lambda t: lr / (1 + lr_decay * t)
    return optax.chain(
        optax.clip_by_global_norm(clip_grad),
        optax.scale_by_adam(),
        optax.scale_by_schedule(schedule),
        optax.scale(-1.0),
    )


def _make_adamw(lr=1e-2, clip_grad=1.0, weight_decay=1e-4):
    schedule = lambda t: lr
    return optax.chain(
        optax.clip(clip_grad),
        optax.adamw(learning_rate=schedule, weight_decay=weight_decay),
    )


def _step_optimizer(optimizer, params, opt_state, grad):
    updates, opt_state = optimizer.update(grad, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state


def test_restore_opt_state_preserves_adam_moments_and_step_count():
    """Optax states are tuples (not dicts); restore_opt_state must preserve
    saved Adam moments and step count rather than silently resetting them."""
    params = {"w": jnp.array([1.0, -2.0])}
    optimizer = _make_adam()
    init_state = optimizer.init(params)

    # Advance optimizer a few steps so count, mu, nu are non-zero.
    state = init_state
    p = params
    for step_idx in range(3):
        grad = {"w": jnp.array([0.5 * (step_idx + 1), -0.25 * (step_idx + 1)])}
        p, state = _step_optimizer(optimizer, p, state, grad)

    restored, ok = restore_opt_state(optimizer.init(p), state)
    assert ok is True

    # Next update with restored state must match continuing uninterrupted,
    # and differ from starting with a reset optimizer state.
    probe_grad = {"w": jnp.array([0.3, -0.4])}
    p_cont, _ = _step_optimizer(optimizer, p, state, probe_grad)
    p_restored, _ = _step_optimizer(optimizer, p, restored, probe_grad)
    p_reset, _ = _step_optimizer(optimizer, p, optimizer.init(p), probe_grad)

    np.testing.assert_allclose(np.asarray(p_restored["w"]), np.asarray(p_cont["w"]), atol=1e-7)
    assert not np.allclose(np.asarray(p_restored["w"]), np.asarray(p_reset["w"]))


def test_restore_opt_state_rejects_incompatible_optimizer_and_shapes():
    """Switching optimizer type or parameter shapes must safely fall back to fresh opt_state."""
    params = {"w": jnp.array([1.0, -2.0])}
    adam = _make_adam()
    adamw = _make_adamw()

    adam_state = adam.init(params)
    adamw_state = adamw.init(params)

    fallback, ok = restore_opt_state(adamw_state, adam_state)
    assert ok is False
    assert jax.tree_util.tree_structure(fallback) == jax.tree_util.tree_structure(adamw_state)

    bigger_params = {"w": jnp.array([1.0, -2.0, 3.0])}
    fallback_shape, ok_shape = restore_opt_state(adam.init(bigger_params), adam_state)
    assert ok_shape is False
    assert jax.tree_util.tree_structure(fallback_shape) == jax.tree_util.tree_structure(adam.init(bigger_params))


def test_load_ppo_checkpoints_fresh_auto_resume_explicit_and_legacy(tmp_path):
    """Verify --pretrain_path separates the frozen KL anchor from resumed RL checkpoints,
    and legacy --restore_path on an SFT checkpoint does not inherit SFT's Adam state."""
    pretrain_dir = tmp_path / "pretrain"
    rl_dir = tmp_path / "rl_run"
    pretrain_dir.mkdir()
    rl_dir.mkdir()

    pretrain_params = {"w": jnp.array([1.0, 2.0], dtype=jnp.float32)}
    optimizer = _make_adam()
    sft_opt_state = optimizer.init(pretrain_params)
    _, sft_opt_state = _step_optimizer(optimizer, pretrain_params, sft_opt_state, {"w": jnp.array([5.0, 5.0], dtype=jnp.float32)})
    pretrain_ckpt = str(pretrain_dir / "epoch_005000.pkl")
    # SFT checkpoints saved by main.py have no "is_ppo" marker.
    checkpoint.save_data({"params": pretrain_params, "opt_state": sft_opt_state}, pretrain_ckpt)

    init_params = {"w": jnp.zeros(2, dtype=jnp.float32)}

    # 1. Fresh PPO run with --pretrain_path and empty output_path:
    #    initializes policy from pretrain_params, epoch_finished=0, fresh opt_state (not SFT's).
    p, ref_p, opt_s, ep = load_ppo_checkpoints(
        init_params, optimizer, restore_path=None, output_path=str(rl_dir), pretrain_path=pretrain_ckpt
    )
    assert ep == 0
    np.testing.assert_allclose(np.asarray(p["w"]), np.asarray(pretrain_params["w"]))
    np.testing.assert_allclose(np.asarray(ref_p["w"]), np.asarray(pretrain_params["w"]))
    assert int(opt_s[1].count) == 0

    # 2. Legacy fresh PPO run with ONLY --restore_path <sft_ckpt> (no --pretrain_path):
    #    must NOT inherit SFT's Adam moments / step count.
    p_leg, ref_leg, opt_leg, ep_leg = load_ppo_checkpoints(
        init_params, optimizer, restore_path=pretrain_ckpt, output_path=str(rl_dir), pretrain_path=None
    )
    assert ep_leg == 5000
    np.testing.assert_allclose(np.asarray(p_leg["w"]), np.asarray(pretrain_params["w"]))
    np.testing.assert_allclose(np.asarray(ref_leg["w"]), np.asarray(pretrain_params["w"]))
    assert int(opt_leg[1].count) == 0
    np.testing.assert_allclose(np.asarray(opt_leg[1].mu["w"]), 0.0)

    # Save an RL checkpoint at epoch 10 with drifted params and advanced RL opt_state.
    rl_params = {"w": jnp.array([3.5, -1.5], dtype=jnp.float32)}
    rl_opt_state = optimizer.init(rl_params)
    for _ in range(4):
        rl_params, rl_opt_state = _step_optimizer(optimizer, rl_params, rl_opt_state, {"w": jnp.array([0.2, -0.3], dtype=jnp.float32)})
    rl_ckpt = str(rl_dir / "epoch_000010.pkl")
    checkpoint.save_data({"params": rl_params, "opt_state": rl_opt_state, "is_ppo": True}, rl_ckpt)

    # 3. Auto-resume from output_path while passing the same --pretrain_path:
    #    policy + opt_state come from rl_dir/epoch_000010.pkl, while ref_p stays frozen at pretrain_ckpt.
    p2, ref_p2, opt_s2, ep2 = load_ppo_checkpoints(
        init_params, optimizer, restore_path=None, output_path=str(rl_dir), pretrain_path=pretrain_ckpt
    )
    assert ep2 == 10
    np.testing.assert_allclose(np.asarray(p2["w"]), np.asarray(rl_params["w"]))
    np.testing.assert_allclose(np.asarray(ref_p2["w"]), np.asarray(pretrain_params["w"]))
    assert int(opt_s2[1].count) == 4
    np.testing.assert_allclose(np.asarray(opt_s2[1].mu["w"]), np.asarray(rl_opt_state[1].mu["w"]))

    # 4. Explicit resume with --restore_path + --pretrain_path:
    p3, ref_p3, opt_s3, ep3 = load_ppo_checkpoints(
        init_params, optimizer, restore_path=rl_ckpt, output_path=str(tmp_path), pretrain_path=pretrain_ckpt
    )
    assert ep3 == 10
    np.testing.assert_allclose(np.asarray(p3["w"]), np.asarray(rl_params["w"]))
    np.testing.assert_allclose(np.asarray(ref_p3["w"]), np.asarray(pretrain_params["w"]))
    assert int(opt_s3[1].count) == 4

    # 5. Missing --pretrain_path file raises FileNotFoundError instead of silently falling back.
    with pytest.raises(FileNotFoundError):
        load_ppo_checkpoints(init_params, optimizer, pretrain_path=str(tmp_path / "missing"))


def test_load_ppo_checkpoints_matches_loaded_param_dtype_under_x64(tmp_path):
    """When jax_enable_x64=True (as in train_ppo.py), loading a float32 checkpoint
    must produce a float32 opt_state matching the loaded params, not float64."""
    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        optimizer = _make_adam()
        # Fresh init under x64 has float64 weights; saved SFT/PPO checkpoint has float32 weights.
        init_params_f64 = {"w": jnp.zeros(2, dtype=jnp.float64)}
        ckpt_params_f32 = {"w": np.array([1.0, 2.0], dtype=np.float32)}
        ckpt_opt_f32 = optimizer.init({"w": jnp.array([1.0, 2.0], dtype=jnp.float32)})
        ckpt_path = str(tmp_path / "epoch_000010.pkl")
        checkpoint.save_data({"params": ckpt_params_f32, "opt_state": ckpt_opt_f32, "is_ppo": True}, ckpt_path)

        p, _, opt_s, _ = load_ppo_checkpoints(
            init_params_f64, optimizer, restore_path=ckpt_path, output_path=str(tmp_path), pretrain_path=None
        )
        assert p["w"].dtype == np.float32
        assert opt_s[1].mu["w"].dtype == jnp.float32
        assert opt_s[1].nu["w"].dtype == jnp.float32
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_ppo_train_resume_keeps_frozen_pretrain_anchor_and_opt_state(tmp_path):
    """End-to-end check that resuming ppo.train() evaluates KL against the frozen
    pretrain_params (not the resumed RL params) and continues optimizer state."""
    batchsize = 10
    n_max = 2
    atom_types = 5

    def fake_logp_fn(params, key, composition, G, L, XYZ, A, W, is_train):
        # Simple per-sample logp depending linearly on params['theta'] and sample index via G
        scale = G.astype(jnp.float32)
        val = params["theta"] * scale
        z = jnp.zeros_like(val)
        return val, z, z, z, z

    def fake_sample_crystal(key, params, bs, composition):
        G = jnp.ones((bs,), dtype=jnp.int32)
        XYZ = jnp.zeros((bs, n_max, 3), dtype=jnp.float32)
        A = jnp.zeros((bs, n_max), dtype=jnp.int32).at[:, 0].set(1)
        W = jnp.zeros((bs, n_max), dtype=jnp.int32).at[:, 0].set(1)
        M = jnp.ones((bs, n_max), dtype=jnp.int32)
        L = jnp.tile(jnp.array([[4.0, 4.0, 4.0, 90.0, 90.0, 90.0]], dtype=jnp.float32), (bs, 1))
        return G, XYZ, A, W, M, L

    def fake_reward_fn(x):
        return jnp.zeros(x[0].shape[0], dtype=jnp.float32)

    pretrain_params = {"theta": jnp.array(-1.0, dtype=jnp.float32)}
    resumed_params = {"theta": jnp.array(-3.0, dtype=jnp.float32)}  # drifted away from pretrain

    optimizer = _make_adam(lr=0.1)
    ppo_loss_fn = make_ppo_loss_fn(fake_logp_fn, eps_clip=0.2, beta=0.5, alpha=0.0, gamma=0.0)
    composition = jnp.zeros((atom_types,), dtype=jnp.int32)

    # Advance opt_state once to simulate a resumed RL checkpoint at epoch 10.
    opt_state = optimizer.init(resumed_params)
    _, opt_state = _step_optimizer(optimizer, resumed_params, opt_state, {"theta": jnp.array(0.2, dtype=jnp.float32)})
    ckpt_path = str(tmp_path / "epoch_000010.pkl")
    checkpoint.save_data({"params": resumed_params, "opt_state": opt_state, "is_ppo": True}, ckpt_path)

    pretrain_ckpt_path = str(tmp_path / "pretrain_epoch_000001.pkl")
    checkpoint.save_data({"params": pretrain_params, "opt_state": optimizer.init(pretrain_params)}, pretrain_ckpt_path)

    loaded_params, loaded_pretrain, loaded_opt_state, epoch_finished = load_ppo_checkpoints(
        {"theta": jnp.array(0.0, dtype=jnp.float32)},
        optimizer,
        restore_path=ckpt_path,
        output_path=str(tmp_path),
        pretrain_path=pretrain_ckpt_path,
    )
    assert epoch_finished == 10
    assert int(loaded_opt_state[1].count) == 1

    # Run 1 PPO epoch with 1 inner PPO step (ending on epoch 11, or run from 9 -> 10 to also verify saved is_ppo).
    key = jax.random.PRNGKey(0)
    new_params_fixed, new_opt_state = train(
        key,
        optimizer,
        loaded_opt_state,
        fake_logp_fn,
        fake_reward_fn,
        ppo_loss_fn,
        fake_sample_crystal,
        composition,
        loaded_params,
        epoch_finished,
        epochs=1,
        ppo_epochs=1,
        batchsize=batchsize,
        path=str(tmp_path),
        pretrain_params=loaded_pretrain,
    )

    assert int(new_opt_state[1].count) == 2  # resumed from 1 -> 2, not reset to 0 -> 1
    assert float(new_params_fixed["theta"]) > float(resumed_params["theta"])

    # Compare against the old buggy behavior (pretrain_params=None -> resets anchor to resumed_params).
    buggy_dir = tmp_path / "buggy"
    buggy_dir.mkdir()
    new_params_unanchored, _ = train(
        key,
        optimizer,
        optimizer.init(resumed_params),
        fake_logp_fn,
        fake_reward_fn,
        ppo_loss_fn,
        fake_sample_crystal,
        composition,
        resumed_params,
        epoch_finished,
        epochs=1,
        ppo_epochs=1,
        batchsize=batchsize,
        path=str(buggy_dir),
        pretrain_params=None,
    )
    # Without the frozen pretrain anchor, kl_loss = 0 and theta is NOT pulled up toward -1.0.
    assert float(new_params_unanchored["theta"]) < float(new_params_fixed["theta"])
