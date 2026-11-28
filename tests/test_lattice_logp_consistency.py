import numpy as np
import jax.numpy as jnp
from scipy.special import logsumexp
from scipy.stats import norm

from crystalformer.src.lattice import make_lattice_mask
from crystalformer.src.loss import make_loss_fn
from crystalformer.src.wyckoff import symops


def _make_fake_transformer():
    def fake(p, key, composition, G, XYZ, A, W, M, is_train):
        h = jnp.zeros((11, 145), dtype=jnp.float32)
        lattice = jnp.concatenate([p["logits"], p["mu"].ravel(), p["sigma"].ravel()])
        h = h.at[1::5, 119:145].set(lattice)
        for axis, offset in enumerate((2, 3, 4)):
            h = h.at[offset::5, :3].set(jnp.array([0.0, p["coord_loc"][axis], 2.0]))
        return jnp.full(230, -jnp.log(230.0)), h
    return fake


def _make_params():
    return dict(
        logits=jnp.log(jnp.array([0.3, 0.7])),
        mu=jnp.array([[0.0, 0.1, 0.2, 0.3, 0.4, 0.5], [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]]),
        sigma=jnp.array([[0.7] * 6, [1.2] * 6]),
        coord_loc=jnp.full(3, 0.2),
    )


def _make_batch(groups, w=1, L=None):
    n = len(groups)
    if L is None:
        L = np.array([0.3, 0.7, -0.2, 0.1, 0.8, -0.4], dtype=np.float32)
    W = jnp.stack([jnp.broadcast_to(jnp.asarray(w), (n,)), jnp.zeros(n, dtype=int)], axis=1)
    # Put the scored coordinates on their Wyckoff orbits, as in real data.
    ops = np.asarray(symops)[np.asarray(groups) - 1, np.asarray(W[:, 0]), 0]
    xyz = ops @ np.array([0.15, 0.30, 0.20, 1.0])
    xyz -= np.floor(xyz)
    XYZ = jnp.zeros((n, 2, 3), dtype=jnp.float32).at[:, 0].set(xyz)
    return (
        jnp.zeros((n, 119), dtype=int),
        jnp.array(groups, dtype=int),
        jnp.tile(jnp.asarray(L)[None, :], (n, 1)),
        XYZ,
        jnp.tile(jnp.array([[1, 0]], dtype=int), (n, 1)),
        W,
    )


def test_lattice_joint_logp_all_spacegroups_and_correlation():
    p = _make_params()
    _, logp_fn = make_loss_fn(2, 119, 28, 1, 2, _make_fake_transformer())
    x = _make_batch(list(range(1, 231)))
    observed = np.asarray(logp_fn(p, None, *x, False)[4])
    axis = norm.logpdf(np.asarray(x[2][0]), np.asarray(p["mu"]), np.asarray(p["sigma"]))
    masks = np.asarray(make_lattice_mask()) > 0
    logits = np.asarray(p["logits"])
    expected = np.array([logsumexp(logits + np.sum(np.where(m, axis, 0.0), axis=1)) for m in masks])
    np.testing.assert_allclose(observed, expected, atol=1e-5)

    marginal = logsumexp(logits[:, None] + axis, axis=0)
    previous = np.sum(np.where(masks, marginal, 0.0), axis=1)
    np.testing.assert_allclose(observed[194:], previous[194:], atol=1e-5)
    assert np.any(np.abs(observed[:194] - previous[:194]) > 1e-3)

    # Same 1D marginals, opposite cross-axis correlation: only the joint distinguishes them.
    same = dict(
        p,
        logits=jnp.log(jnp.array([0.5, 0.5])),
        sigma=jnp.full((2, 6), 0.2),
        mu=jnp.array([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0], [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0]]),
    )
    opposite = dict(same, mu=same["mu"].at[:, 1].set(-same["mu"][:, 1]))
    xx = _make_batch([1], L=np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    marginals = [logsumexp(np.asarray(q["logits"])[:, None] + norm.logpdf(
        np.asarray(xx[2][0]), np.asarray(q["mu"]), np.asarray(q["sigma"])), axis=0)
        for q in (same, opposite)]
    np.testing.assert_allclose(marginals[0], marginals[1], atol=1e-5)
    assert float(logp_fn(same, None, *xx, False)[4][0] - logp_fn(opposite, None, *xx, False)[4][0]) > 10.0
