r"""The stochastic sector of ``spectrum3_redshift_tracer``.

Two independent checks, neither of which trusts the algebra in ``pt.py``.

**Dimensions.** With ``[P] = L^3``, ``[B] = L^6`` and ``[snb0] = [sn0] = L^3``,
every stochastic term of the bispectrum must have powers ``(p, q)`` of ``(P, sn)``
satisfying ``p + q = 2``. Measured by rescaling ``P -> lambda P`` and ``sn -> mu sn``
independently and reading the two exponents.

**The Poisson limit.** For a Poisson sampling of a continuous field the discrete n-point
spectrum is a sum over set partitions of the legs: a block of size ``m`` contributes
``sn^(m-1)`` times the continuous spectrum of the blocks at their summed momenta. Written out,

    P^(N) = P + sn
    B^(N) = B + sn [P(k1) + P(k2) + P(k3)] + sn^2

The reference side is built here from the model's *own* tree ``B`` and ``P`` (obtained by
calling ``spectrum3_redshift_tracer`` / ``spectrum2`` with the stochastic amplitudes switched
off), so the test compares the assembly, not the kernels. Counterterms are set to zero because
the model's shot leg contracts ``Z1`` with ``Z1eft`` while the partition expansion contracts
``Z1eft`` with itself; the two agree identically only at ``c1 = c2 = 0``.
"""
import numpy as np

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

from jaxpower.pt import spectrum3_redshift_tracer


ZEFF, F = 0.5, 0.76
SN = 2000.


def _cosmo():
    k = np.logspace(-4., 1., 512)
    # A smooth, wiggle-free stand-in: the test is about the stochastic assembly, not about
    # transfer functions, and a closed form keeps the test independent of any Boltzmann code.
    pk = 2.0e4 * (k / 0.05)**0.96 / (1. + (k / 0.05)**2.4)
    kj, pkj = jnp.asarray(k), jnp.asarray(pk)
    # left=0., not the jnp.interp default of clamping to P(k_min). The tree trispectrum's
    # collapsed channels carry P(q) with q -> 0 and are finite only because P(q) -> 0 kills
    # their 1/q^2 kernels; a clamped constant there is a spurious contribution (44% on T in
    # one matter configuration) and makes the parallelogram limit depend on the direction of
    # approach by up to 28%. With P(q -> 0) = 0 that direction dependence is 1e-5.
    f = lambda q: jnp.interp(q, kj, pkj, left=0., right=0.)
    return f, f


BIAS = dict(b1=2.0, b2=0.3, bs=-0.4, c1=0., c2=0., X_FoG=0., snb0=0., sn0=0.)


def _tetrad(scale=1.):
    """A generic (non-degenerate, non-parallelogram) set of three independent legs."""
    return (jnp.array([[0.031, 0.017, 0.052]]) * scale,
            jnp.array([[-0.045, 0.062, 0.011]]) * scale,
            jnp.array([[0.070, -0.024, -0.038]]) * scale)


def _B(bias, k1vec, k2vec, pkscale=1.):
    pk, pknow = _cosmo()
    return float(spectrum3_redshift_tracer(k1vec, k2vec,
                                           lambda q: pkscale * pk(q),
                                           lambda q: pkscale * pknow(q),
                                           f=F, bias_params={0: dict(bias)})[0])


def _P(bias, kvec, pkscale=1.):
    """Z1eft^2 P_IR at one momentum -- the model's own galaxy power, no stochastic part."""
    pk, pknow = _cosmo()
    from jaxpower.pt import compute_sigma2ir
    sigma2, sigma2_delta = compute_sigma2ir(lambda q: pkscale * pknow(q))
    kvec = np.asarray(kvec).reshape(3)
    k = float(np.sqrt(np.sum(kvec**2)))
    mu = float(kvec[2] / k) if k > 0 else 0.
    Z1 = bias['b1'] + F * mu**2 - (bias['c1'] * mu**2 + bias['c2'] * mu**4) * k**2
    eIR = (1. + F * mu**2 * (2. + F)) * sigma2 + (F * mu)**2 * (mu**2 - 1.) * sigma2_delta
    pkl, pknw = float(pkscale * pk(k)), float(pkscale * pknow(k))
    return Z1**2 * (pknw + (pkl - pknw) * np.exp(-eIR * k**2))


def _vertex(bias, kvec, sn):
    """The redshift-space stochastic vertex ``b1 B_eps + f mu^2 P_eps`` at Poisson, ``(b1 + f mu^2) / nbar``.

    At Poisson the stochastic sector is the exact discreteness expansion of a Poisson sample of the
    redshift-space field, ``sn sum_i P_g^s(k_i) + sn^2``, and ``P_g^s = Z1^2 P = (b1 + f mu^2) Z1 P``: the
    vertex is ``Z1 / nbar`` (EFT counterterms aside). A ``2 f mu^2`` (FolpsD's ``2 Pshot``) counts the
    redshift-space piece twice.
    """
    kvec = np.asarray(kvec).reshape(3)
    k = float(np.sqrt(np.sum(kvec**2)))
    mu = float(kvec[2] / k) if k > 0 else 0.
    return sn * (bias['b1'] + F * mu**2)


def _leg(bias, kvec, sn, pkscale=1.):
    """One stochastic leg: the vertex times the surviving long mode ``Z1(k) P(k)``."""
    return _vertex(bias, kvec, sn) * _P(bias, kvec, pkscale=pkscale) \
        / (bias['b1'] + F * (np.asarray(kvec).reshape(3)[2]
                             / max(float(np.sqrt(np.sum(np.asarray(kvec).reshape(3)**2))), 1e-30))**2)


def test_stochastic_dimensions(order=3):
    """The stochastic sector must be homogeneous of degree ``order - 1`` in (P, sn) jointly.

    Each individual term has its own ``(p, q)`` -- (1, 1) for the legs, (0, 2) for the constant --
    so the two exponents measured separately are weighted averages and need not sum
    to anything in particular. What every admissible term does share is ``p + q = order - 1``,
    and that makes the *joint* rescaling ``P -> s P``, ``sn -> s sn`` exactly homogeneous:
    ``f(s, s) = s^(order-1) f(1, 1)`` for any mixture. So the joint exponent is asserted
    tightly, and the separate ones are only reported.
    """
    lam, mu = 2., 3.
    bias0 = dict(BIAS)

    def bias_sn(scale):
        return dict(BIAS, snb0=scale * SN, sn0=scale * SN)

    k1v, k2v = _tetrad()[0], _tetrad()[1]
    f = lambda b, s: _B(b, k1v, k2v, pkscale=s)

    ref = f(bias_sn(1.), 1.) - f(bias0, 1.)
    joint = f(bias_sn(lam), lam) - f(bias0, lam)
    e = np.log(joint / ref) / np.log(lam)
    p = np.log((f(bias_sn(1.), lam) - f(bias0, lam)) / ref) / np.log(lam)
    q = np.log((f(bias_sn(mu), 1.) - f(bias0, 1.)) / ref) / np.log(mu)
    print(f'order {order}: joint exponent {e:.6f} (must be {order - 1}); '
          f'separate (p, q) = ({p:.3f}, {q:.3f})')
    assert abs(e - (order - 1)) < 1e-8, f'joint exponent {e:.6f} != {order - 1}'


def test_bispectrum_poisson_limit():
    """B^(N) - B == sum_i (b1 + f mu_i^2) sn Z1(k_i) P(k_i) + sn^2 = sn sum_i P_g^s(k_i) + sn^2, the Poisson identity.

    See :func:`_vertex`. The constant is ``sn**2`` because
    at Poisson ``P_eps = 1 / nbar`` and the three-point self-contraction is ``1 / nbar**2`` --
    which is exactly why the model writes it as ``sn0**2`` and why ``sn0 = 1/(2 nbar)`` cannot be
    the Poisson point, it would put that constant at a quarter of its value.
    """
    k1v, k2v = _tetrad()[0], _tetrad()[1]
    k3v = -k1v - k2v
    bias0 = dict(BIAS)
    bias1 = dict(BIAS, snb0=SN, sn0=SN)
    got = _B(bias1, k1v, k2v) - _B(bias0, k1v, k2v)
    ref = sum(_leg(bias0, kv, SN) for kv in (k1v, k2v, k3v)) + SN**2
    assert np.isclose(got, ref, rtol=1e-10), (got, ref)


def test_stochastic_excess_above_subtracted_poisson():
    """``shotnoise=s`` with ``snb0 = sn0 = x`` (the excess above a subtracted Poisson level) must equal the total-level model
    at ``s + x`` minus the total-level model at ``s``: the measurement removed the Poisson ``s`` legs and ``s^2``, and what it
    keeps of the coincident partition is ``(s + x)^2 - s^2 = x^2 + 2 s x``. The default ``shotnoise=0`` is the total level."""
    pk, pknow = _cosmo()
    k1v, k2v = _tetrad()[0], _tetrad()[1]
    s, x = SN, 0.4 * SN

    def B(sn, shotnoise=0.):
        return float(spectrum3_redshift_tracer(k1v, k2v, pk, pknow, f=F, bias_params={0: dict(BIAS, snb0=sn, sn0=sn)},
                                               shotnoise=shotnoise)[0])

    excess = B(x, shotnoise=s) - B(0., shotnoise=s)
    reference = B(s + x) - B(s)
    print(f'excess model {excess:.6e}, total-level difference {reference:.6e}, old (shotnoise ignored) {B(x) - B(0.):.6e}')
    assert np.isclose(excess, reference, rtol=1e-12, atol=0.)
    assert B(x, shotnoise=0.) == B(x)
