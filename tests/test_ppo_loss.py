import jax
import jax.numpy as jnp
import numpy as np

from crystalformer.reinforce.ppo import make_ppo_loss_fn


def _make_fake_logp_fn():
    """Linear logp_fn where params['theta'] directly sets total logp for each sample."""
    def logp_fn(params, key, idx, is_train):
        # Split total logp across the 5 components so sum == params['theta'][idx]
        val = params["theta"][idx]
        z = jnp.zeros_like(val)
        return val, z, z, z, z
    return logp_fn


def test_unclipped_matches_previous_objective_and_gradient():
    """When ratios lie strictly inside (1 - eps_clip, 1 + eps_clip),
    the decoupled objective and its gradient match the original unclipped expression."""
    eps_clip = 0.2
    beta, alpha, gamma = 0.15, 0.05, 0.4
    logp_fn = _make_fake_logp_fn()
    ppo_loss_fn = make_ppo_loss_fn(logp_fn, eps_clip=eps_clip, beta=beta, alpha=alpha, gamma=gamma)

    params = {"theta": jnp.array([-2.0, -1.5, -3.0, -1.0])}
    x = (jnp.array([0, 1, 2]),)
    buf = (jnp.array([3]),)
    # Ratios near 1.0 (all within [0.8, 1.2])
    old_logp = jnp.array([-2.05, -1.45, -3.0])
    pretrain_logp = jnp.array([-1.8, -2.0, -2.5])
    advantages = jnp.array([1.2, -0.7, 0.3])

    def legacy_unclipped(p):
        logp = p["theta"][x[0]]
        logp_buf = p["theta"][buf[0]]
        kl = logp - pretrain_logp
        ratios = jnp.exp(logp - old_logp)
        return jnp.mean(ratios * (advantages - beta * kl - alpha * logp)) + gamma * jnp.mean(logp_buf)

    (val, aux), grad = jax.value_and_grad(ppo_loss_fn, has_aux=True)(
        params, None, buf, x, old_logp, pretrain_logp, advantages
    )
    ref_val, ref_grad = jax.value_and_grad(legacy_unclipped)(params)

    np.testing.assert_allclose(np.asarray(val), np.asarray(ref_val), atol=1e-6)
    np.testing.assert_allclose(np.asarray(grad["theta"]), np.asarray(ref_grad["theta"]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(aux[0]), np.asarray(jnp.mean(params["theta"][x[0]] - pretrain_logp)), atol=1e-6)


def test_clipped_reward_surrogate_has_zero_gradient_without_regularizers():
    """With beta=alpha=gamma=0, clipped samples must produce zero gradient."""
    eps_clip = 0.2
    ppo_loss_fn = make_ppo_loss_fn(_make_fake_logp_fn(), eps_clip=eps_clip, beta=0.0, alpha=0.0, gamma=0.0)

    # Sample 0: adv > 0, ratio = exp(0.5) > 1.2 -> clipped
    # Sample 1: adv < 0, ratio = exp(-0.5) < 0.8 -> clipped
    params = {"theta": jnp.array([-1.0, -2.0, -1.0])}
    x = (jnp.array([0, 1]),)
    buf = (jnp.array([2]),)
    old_logp = jnp.array([-1.5, -1.5])
    pretrain_logp = jnp.array([-1.0, -1.0])
    advantages = jnp.array([2.0, -2.0])

    _, grad = jax.value_and_grad(ppo_loss_fn, has_aux=True)(
        params, None, buf, x, old_logp, pretrain_logp, advantages
    )
    np.testing.assert_allclose(np.asarray(grad["theta"]), 0.0, atol=1e-7)


def test_clipped_kl_still_pulls_toward_pretrain():
    """When ratio is clipped and logp < pretrain_logp (negative kl_loss),
    the KL penalty must still pull logp upward toward pretrain_logp instead of
    collapsing to the spurious -(beta + alpha) * clamp(r) gradient."""
    eps_clip = 0.2
    beta = 0.2
    ppo_loss_fn = make_ppo_loss_fn(_make_fake_logp_fn(), eps_clip=eps_clip, beta=beta, alpha=0.0, gamma=0.0)

    # Sample 0 is clipped: adv > 0 and ratio = exp(0.5) > 1 + eps_clip.
    # Its logp (-6.0) is far below pretrain_logp (-1.0), so kl_loss = -5.0.
    # Increasing logp reduces KL(pi || pi_pretrain), so dJ/d(logp) must be > 0.
    params = {"theta": jnp.array([-6.0, -1.0])}
    x = (jnp.array([0]),)
    buf = (jnp.array([1]),)
    old_logp = jnp.array([-6.5])
    pretrain_logp = jnp.array([-1.0])
    advantages = jnp.array([1.0])

    _, grad = jax.value_and_grad(ppo_loss_fn, has_aux=True)(
        params, None, buf, x, old_logp, pretrain_logp, advantages
    )
    ratio = float(jnp.exp(0.5))
    kl_loss = -5.0
    # Exact gradient of -beta * ratio * kl_loss wrt logp is -beta * ratio * (kl_loss + 1) > 0
    expected_grad = -beta * ratio * (kl_loss + 1.0)
    assert expected_grad > 0.0
    np.testing.assert_allclose(float(grad["theta"][0]), expected_grad, atol=1e-6)


def test_kl_does_not_flip_advantage_clip_direction():
    """Large beta * kl_loss must not flip the sign of the advantage seen by PPO clipping."""
    eps_clip = 0.2
    beta = 0.5
    ppo_loss_fn = make_ppo_loss_fn(_make_fake_logp_fn(), eps_clip=eps_clip, beta=beta, alpha=0.0, gamma=0.0)

    # adv = +0.5 > 0 and ratio = exp(0.5) > 1.2, so the reward surrogate should be clipped
    # (zero gradient from the advantage term).
    # However kl_loss = +4.0 gives adv - beta * kl_loss = -1.5 < 0, which previously flipped
    # the sign inside min(r*A, clip(r)*A) and left the advantage term UNCLIPPED.
    params = {"theta": jnp.array([-1.0, -1.0])}
    x = (jnp.array([0]),)
    buf = (jnp.array([1]),)
    old_logp = jnp.array([-1.5])
    pretrain_logp = jnp.array([-5.0])
    advantages = jnp.array([0.5])

    _, grad_with_adv = jax.value_and_grad(ppo_loss_fn, has_aux=True)(
        params, None, buf, x, old_logp, pretrain_logp, advantages
    )
    _, grad_zero_adv = jax.value_and_grad(ppo_loss_fn, has_aux=True)(
        params, None, buf, x, old_logp, pretrain_logp, jnp.array([0.0])
    )
    # Because the positive advantage is clipped at ratio > 1 + eps_clip, changing adv
    # from 0.0 to 0.5 must not change the gradient.
    np.testing.assert_allclose(np.asarray(grad_with_adv["theta"]), np.asarray(grad_zero_adv["theta"]), atol=1e-6)
