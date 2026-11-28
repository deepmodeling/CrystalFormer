import numpy as np
import jax.numpy as jnp
from scipy.special import logsumexp

from crystalformer.src.lattice import make_lattice_mask
from crystalformer.src.loss import make_loss_fn
from crystalformer.src.von_mises import von_mises_logpdf
from crystalformer.src.wyckoff import (
    fc_independent_mask_table,
    fc_mask_table,
    mult_table,
    symops,
)


def _make_fake_transformer():
    def fake(p, key, composition, G, XYZ, A, W, M, is_train):
        h = jnp.zeros((11, 145), dtype=jnp.float32)
        lattice = jnp.concatenate([p["logits"], p["mu"].ravel(), p["sigma"].ravel()])
        h = h.at[1::5, 119:145].set(lattice)
        for offset in (2, 3, 4):
            h = h.at[offset::5, :3].set(jnp.array([0.0, 0.2, 2.0]))
        return jnp.full(230, -jnp.log(230.0)), h
    return fake


def _make_batch(groups, w=1, L=None):
    n = len(groups)
    if L is None:
        L = np.array([0.3, 0.7, -0.2, 0.1, 0.8, -0.4], dtype=np.float32)
    return (
        jnp.zeros((n, 119), dtype=int),
        jnp.array(groups, dtype=int),
        jnp.tile(jnp.asarray(L)[None, :], (n, 1)),
        jnp.tile(jnp.array([[[0.15, 0.30, 0.20], [0.0, 0.0, 0.0]]], dtype=np.float32), (n, 1, 1)),
        jnp.tile(jnp.array([[1, 0]], dtype=int), (n, 1)),
        jnp.tile(jnp.array([[w, 0]], dtype=int), (n, 1)),
    )


def test_fc_independent_mask_matches_symops_diagonal():
    mult = np.asarray(mult_table)
    indep = np.asarray(fc_independent_mask_table)
    legacy = np.asarray(fc_mask_table)
    count = 0
    for g, w in zip(*np.nonzero(mult)):
        expected = np.diag(np.asarray(symops[g, w, 0])[:3, :3]) == 1
        np.testing.assert_array_equal(indep[g, w], expected)
        count += 1
    assert count == 1731
    # Ensure coupled Wyckoff positions (e.g., (x, x+1/2, 0) in SG 127) differ from legacy mask
    coupled = [(g, w) for g, w in zip(*np.nonzero(mult)) if np.any(legacy[g, w] != indep[g, w])]
    assert len(coupled) == 183


def test_fc_mask_independent_vs_legacy_logp():
    fake = _make_fake_transformer()
    p = dict(
        logits=jnp.log(jnp.array([0.3, 0.7])),
        mu=jnp.array([[0.0, 0.1, 0.2, 0.3, 0.4, 0.5], [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]]),
        sigma=jnp.array([[0.7] * 6, [1.2] * 6]),
    )
    _, logp_indep = make_loss_fn(2, 119, 28, 1, 2, fake, fc_mask_mode="independent", lattice_logp_mode="joint")
    _, logp_legacy = make_loss_fn(2, 119, 28, 1, 2, fake, fc_mask_mode="legacy", lattice_logp_mode="joint")

    mult = np.asarray(mult_table)
    indep = np.asarray(fc_independent_mask_table)
    legacy = np.asarray(fc_mask_table)
    coupled = [(g, w) for g, w in zip(*np.nonzero(mult)) if np.any(legacy[g, w] != indep[g, w])]
    for g, w in coupled[:30]:
        x = _make_batch([g + 1], w=int(w))
        diff = float(logp_legacy(p, None, *x, False)[2][0] - logp_indep(p, None, *x, False)[2][0])
        coord_lp = np.asarray(von_mises_logpdf((x[3][0, 0] - 0.5) * 2 * np.pi, 0.2, 2.0))
        expected_diff = float(np.sum((legacy[g, w].astype(int) - indep[g, w].astype(int)) * coord_lp))
        np.testing.assert_allclose(diff, expected_diff, atol=1e-5)


def test_lattice_joint_logp_all_spacegroups_and_correlation():
    fake = _make_fake_transformer()
    p = dict(
        logits=jnp.log(jnp.array([0.3, 0.7])),
        mu=jnp.array([[0.0, 0.1, 0.2, 0.3, 0.4, 0.5], [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]]),
        sigma=jnp.array([[0.7] * 6, [1.2] * 6]),
    )
    _, logp_joint = make_loss_fn(2, 119, 28, 1, 2, fake, fc_mask_mode="independent", lattice_logp_mode="joint")
    _, logp_legacy = make_loss_fn(2, 119, 28, 1, 2, fake, fc_mask_mode="independent", lattice_logp_mode="legacy")

    x = _make_batch(list(range(1, 231)))
    observed = np.asarray(logp_joint(p, None, *x, False)[4])
    L0 = np.asarray(x[2][0])
    mu = np.asarray(p["mu"])
    sigma = np.asarray(p["sigma"])
    axis = -0.5 * ((L0 - mu) / sigma) ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
    masks = np.asarray(make_lattice_mask()) > 0
    expected = np.array([logsumexp(np.asarray(p["logits"]) + np.sum(np.where(m, axis, 0.0), axis=1)) for m in masks])
    np.testing.assert_allclose(observed, expected, atol=1e-5)

    # Cubic space groups (195..230) have 1 free axis, so joint == legacy.
    legacy_vals = np.asarray(logp_legacy(p, None, *x, False)[4])
    np.testing.assert_allclose(observed[194:], legacy_vals[194:], atol=1e-5)

    # Same 1D marginals, opposite cross-axis correlation: legacy is blind, joint distinguishes them.
    same = dict(
        logits=jnp.log(jnp.array([0.5, 0.5])),
        sigma=jnp.full((2, 6), 0.2),
        mu=jnp.array([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0], [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0]]),
    )
    opposite = dict(same, mu=same["mu"].at[:, 1].set(-same["mu"][:, 1]))
    xx = _make_batch([1], L=np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    np.testing.assert_allclose(logp_legacy(same, None, *xx, False)[4], logp_legacy(opposite, None, *xx, False)[4], atol=1e-5)
    assert float(logp_joint(same, None, *xx, False)[4][0] - logp_joint(opposite, None, *xx, False)[4][0]) > 10.0


def test_invalid_modes_raise():
    fake = _make_fake_transformer()
    for kwargs in (dict(fc_mask_mode="bad"), dict(lattice_logp_mode="bad")):
        try:
            make_loss_fn(2, 119, 28, 1, 2, fake, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {kwargs}")
