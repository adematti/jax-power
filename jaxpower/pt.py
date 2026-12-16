r"""Perturbation theory for galaxy clustering in redshift space, in JAX.

Three models live here, all for a tracer with the line of sight along ``z`` (global plane-parallel), wavenumbers in
:math:`h\,{\rm Mpc}^{-1}`, lengths in :math:`{\rm Mpc}/h`, power in :math:`({\rm Mpc}/h)^3`:

* the one-loop EFT power spectrum, IR-resummed (:func:`spectrum2_redshift_tracer`), as in FOLPS;
* the tree-level bispectrum with its stochastic sector and EFT counterterms (:func:`spectrum3_redshift_tracer`), as in
  FolpsD with one correction (below);
* the connected tree-level :math:`n`-point spectra, :math:`n = 2 .. 6`, from one labelled-tree construction
  (:func:`make_spectrum_redshift_tracer`), which :mod:`jaxpower.cov3` uses for the ``T``, ``P5`` and ``P6`` terms of the
  analytic covariance, optionally with the vertex model.

REFERENCES
----------
"notes" below is ``desi-cov3-notes/ms.pdf`` (the LaTeX sources in ``desi-cov3-notes/``); equation numbers are those of
the build of 2026-11-22. The stochastic sector and the vertex model as used are in its Sec. "The covariance of record"
(``recipe.tex``, steps 1 and 5); the factor 2 on :math:`f\mu^2` in the stochastic vertex in Sec. "The bispectrum
stochastic terms" (``history.tex``); the labelled-tree count and the errata of arXiv:1908.06234 Eqs. (A9), (A11) in Sec.
"Three published equations that need correcting" (``sugiyama_box.tex``); the Fingers-of-God failure of the tree
trispectrum in Sec. "The trispectrum failure is Fingers of God" (``supersurvey.tex``). Literature: the SPT kernels
:math:`F_2`, :math:`G_2` and their recursion (Bernardeau et al. 2002); the TNS correction terms :math:`A`, :math:`B`
(Taruya, Nishimichi & Saito 2010), in the multitracer form of Appendix A of arXiv:2007.09011; FOLPS / FolpsD (the EFT
power spectrum, the IR resummation, the damping kernels, the bispectrum); Ivanov et al. 2021 (arXiv:2110.10161) for the
bispectrum counterterms; Sugiyama, Saito, Beutler & Seo (arXiv:1908.06234) for the Sugiyama multipoles and the tree
:math:`n`-point spectra of the covariance.

ONE-LOOP POWER SPECTRUM
-----------------------
:func:`prepare_spectrum2_redshift_tracer` tabulates, on a grid of :math:`k`, for the linear spectrum and its no-wiggle
version: the one-loop SPT matter spectra :math:`P_{\delta\delta}, P_{\delta\theta}, P_{\theta\theta}`
(:func:`compute_spt_matter_1loop`), the one-loop bias terms (:func:`compute_bias_terms_1loop`), the TNS :math:`A`,
:math:`B` terms (:func:`compute_tns_A_B_terms`), the velocity dispersion :math:`\sigma_v^2` (:func:`compute_sigma2v`)
and the IR damping scales :math:`\Sigma^2, \delta\Sigma^2` (:func:`compute_sigma2ir`). The one-loop integrals run over
an absolute :math:`q \in [10^{-5}, 10]\,h\,{\rm Mpc}^{-1}`, scaled to each :math:`k` (:func:`_loop_grid`). Then
:func:`spectrum2_redshift_tracer_eft` combines them into

.. math::
    P_{ab}(k, \mu) = W_{\rm FoG}\Big[P^{ab}_{\delta\delta} + f\mu^2 (P^a_{\delta\theta} + P^b_{\theta\delta})
    + f^2\mu^4 P_{\theta\theta} + A + B + (\alpha_0 + \alpha_2\mu^2 + \alpha_4\mu^4) k^2 P_L
    + \tilde c\, (f k \mu)^4 P_{\rm Kaiser} + \delta_{ab} P_\epsilon\Big],

and :func:`spectrum2_redshift_tracer` resums the BAO wiggles with :math:`e^{-k^2 \Sigma^2_{\rm tot}(\mu)}`.
:class:`ProjectToPoles` and :class:`ProjectToSell` project onto Legendre and Sugiyama multipoles.

TREE BISPECTRUM
---------------
.. math::
    B_{abc} = W_{\rm FoG} \Big[2 Z_2 Z_1 Z_1 P P + 2\ {\rm perms.}
              + \sum_i (b_1 B_\epsilon + P_\epsilon f \mu_i^2) Z_1(k_i) P(k_i) + (s + P_\epsilon)^2 - s^2\Big],

with :math:`Z_1 \to Z_1 - (c_0 + c_1\mu^2 + c_2\mu^4) k^2` and the linear spectra IR-resummed. The stochastic vertex
carries :math:`P_\epsilon f\mu^2`, not FolpsD's :math:`2 P_\epsilon f\mu^2`, which counts the redshift-space piece
twice: at Poisson (:math:`B_\epsilon = P_\epsilon = 1/\bar n`) the sector must be the discreteness expansion
:math:`\bar n^{-1} \sum_i Z_1^2(k_i) P(k_i) + \bar n^{-2}`, and :math:`Z_1^2 = (b_1 + f\mu^2) Z_1`. :math:`s`
(``shotnoise``) is the Poisson level already subtracted from the data, when the stochastic amplitudes are the excess
above it. Unlike FolpsD, the Fingers-of-God factor multiplies the stochastic sector too.

TREE N-POINT SPECTRA
--------------------
At tree level the connected :math:`n`-point spectrum is a sum over the :math:`n^{n - 2}` labelled trees on its :math:`n`
legs (Cayley), one node per leg, one linear spectrum per edge,

.. math::
    P_n(\mathbf k_1, \ldots, \mathbf k_n) = \sum_{\rm trees} \Big[\prod_i (\deg i)!\Big]
    \prod_i Z_{\deg i}(\ldots) \prod_e P_L(|\mathbf Q_e|),

the argument at node :math:`i` for incident edge :math:`e` being :math:`-\sum_{j \in C} \mathbf k_j`, :math:`C` the
component the edge detaches from :math:`i`. :math:`F_n`, :math:`G_n` come from the standard recursion by dynamic
programming over the subsets of the legs (:func:`fg_tables`), :math:`Z_n` from expanding
:math:`(1 + \delta) e^{i f k \mu u}` (:func:`make_Zn`), the bias kernels from :class:`BiasModel` (the second-order
operators carried to every order). This gives 1296 trees at :math:`n = 6`, where arXiv:1908.06234 Eq. (A11) misses the
six stars :math:`K_{1,5}`, and multiplicities 60 and 60 at :math:`n = 5`, where Eq. (A9) has 40 and 36; ``paper=True``
reproduces the paper. The vertex model (notes Eq. (182)) dresses every nonlinear vertex,
:math:`Z_m \to Z_m e^{-(m - 1)\sigma^2\lambda^2/2} (1 + a K^2)^{m - 1}`, :math:`m \geq 2`, on top of the per-leg
``X_FoG`` damping.

CONVENTIONS
-----------
* Every :math:`n`-point callable takes the :math:`n - 1` independent legs (arrays of shape ``(..., 3)``); the closing
  leg is minus their sum. :func:`spectrum2_redshift_tracer` takes :math:`\mu` values or wavevectors.
* ``bias_params`` is one dictionary of parameters for a single tracer, or a dictionary ``{field: parameters}`` for
  several; the fields of a spectrum are its keys in order, the last repeated. Parameters: ``b1``, ``b2``, ``bs``
  (:math:`b_{s^2}`), ``b3nl``; the power spectrum counterterms ``alpha0``, ``alpha2``, ``alpha4`` and ``ctilde``; the
  bispectrum counterterms ``c0``, ``c1``, ``c2`` (independent of the power spectrum's); the stochastic amplitudes
  ``snb0`` (:math:`B_\epsilon`, FolpsD's ``Bshot``) and ``sn0`` (:math:`P_\epsilon`, ``Pshot``), each carrying its own
  :math:`1/\bar n`; ``X_FoG``, the per-tracer Fingers-of-God scale. Optional, zero if absent: ``alpha0``, ``alpha2``,
  ``alpha4``, ``ctilde`` and ``sn0`` in the power spectrum, ``c0`` in the bispectrum, ``X_FoG`` in the tree
  :math:`n`-point; every other parameter a function reads must be given.
* Fingers-of-God damping (:func:`fog_damping`): ``'lor'`` (default), ``'exp'``, ``'vdg'`` or ``None``, on every leg's
  :math:`f k_i \mu_i X_i`, multiplying the whole spectrum, counterterms and stochastic terms included.
* A magnitude that vanishes gives zero in every ratio (guarded divisions), the limit the kernels take once the
  propagators are included.
"""

import heapq
import itertools
import math
import os
import functools
import operator
from functools import partial, reduce

import numpy as np
import jax
import jax.numpy as jnp

from .utils import get_legendre, get_spherical_jn, wigner_3j, get_S


prod = partial(functools.reduce, operator.mul)


class Integral1D:

    r"""A one-dimensional quadrature rule: nodes :math:`x_i` and weights :math:`w_i`, :math:`\int g\, dx \simeq \sum_i
    w_i g(x_i)`.

    Parameters
    ----------
    x : array, shape (n,)
        Nodes.
    w : array, shape (n,)
        Weights.
    """
    def __init__(self, x: np.ndarray=None, w: np.ndarray=None):
        r"""See :class:`Integral1D`."""
        self._x = x
        self._w = w

    def x(self):
        r"""The nodes, shape ``(n,)``. A method (not a property), as :meth:`IntegralND.x`."""
        return self._x

    @property
    def w(self):
        r"""The weights, shape ``(n,)``."""
        return self._w

    @property
    def ndim(self):
        r"""Number of integration dimensions: 1."""
        return 1

    def __call__(self, integrand):
        r"""Integrate over the last axis: :math:`\sum_i w_i\, g(\ldots, x_i)`.

        Parameters
        ----------
        integrand : array, shape (..., n)
            The integrand at the nodes.

        Returns
        -------
        integral : array, shape (...)
        """
        axes = tuple(range(integrand.ndim - self.ndim, integrand.ndim))
        return jnp.sum(integrand * self.w, axis=axes)


class IntegralND:

    r"""A tensor-product quadrature over several named one-dimensional rules.

    Parameters
    ----------
    **kwargs : Integral1D
        One rule per variable, by name; the order of the keyword arguments is the order of the axes.
    """
    def __init__(self, **kwargs):
        r"""See :class:`IntegralND`."""
        self.integ = dict(kwargs)

    def __getitem__(self, name: str):
        r"""The one-dimensional rule of variable ``name``."""
        return self.integ[name]

    def x(self, names: list | str=None, sparse: bool=True):
        r"""Nodes on the tensor-product grid, ``'ij'`` indexing.

        Parameters
        ----------
        names : str or list of str, default=None
            Variable(s) to return; ``None`` returns all, in the order of construction.
        sparse : bool, default=True
            Sparse (broadcastable) grids, as :func:`numpy.meshgrid`; ``False`` gives full grids.

        Returns
        -------
        x : array or list of arrays
            One grid if ``names`` is a string, else a list.
        """
        all_names = list(self.integ.keys())
        if names is None:
            names = all_names
        grids = np.meshgrid(*[self.integ[name].x() for name in all_names], sparse=sparse, indexing='ij')
        # One grid for a single name, else a list in the requested order
        if np.ndim(names) == 0:
            return grids[all_names.index(names)]
        return [grids[all_names.index(name)] for name in names]

    @property
    def w(self):
        r"""Product weights :math:`\prod_d w^{(d)}_{i_d}`, sparse-broadcast to the grid shape ``(n_1, ..., n_D)``."""
        weights = [integ.w for integ in self.integ.values()]
        return prod(np.meshgrid(*weights, sparse=True, indexing='ij'))

    @property
    def ndim(self):
        r"""Number of integration dimensions, the number of rules."""
        return len(self.integ)

    def __call__(self, integrand):
        r"""Integrate over the last :attr:`ndim` axes with the product weights.

        Parameters
        ----------
        integrand : array, shape (..., n_1, ..., n_D)

        Returns
        -------
        integral : array, shape (...)
        """
        axes = tuple(range(integrand.ndim - self.ndim, integrand.ndim))
        return jnp.sum(integrand * self.w, axis=axes)


def integration(a=0., b=1., size=5, method='leggauss'):
    r"""Return a one-dimensional quadrature rule on :math:`[a, b]`.

    Parameters
    ----------
    a, b : float, default=0., 1.
        Integration range.
    size : int, default=5
        Number of nodes.
    method : {'leggauss', 'midpoint'}, default='leggauss'
        ``'leggauss'``: Gauss-Legendre, mapped to :math:`[a, b]`. ``'midpoint'``: uniform midpoint rule, nodes
        :math:`x_i = a + (i + 1/2) h`, weights :math:`h = (b - a) / n`. For smooth periodic integrands over a full
        period the midpoint rule is spectrally accurate (trapezoid-equivalent), better per node than Gauss-Legendre; its
        weights equal the cell widths, so each node owns the cell :math:`[x_i - h/2, x_i + h/2]` exactly.

    Returns
    -------
    integ : Integral1D
    """
    if method == 'midpoint':
        # Uniform midpoint rule: nodes at the cell centres, weights the cell widths (each node owns its cell exactly);
        # spectrally accurate for smooth periodic integrands over a full period
        cell_width = (b - a) / size
        nodes = a + (np.arange(size) + 0.5) * cell_width
        weights = np.full(size, cell_width)
    else:
        # Gauss-Legendre on [-1, 1], mapped to [a, b]
        nodes, weights = np.polynomial.legendre.leggauss(size)
        nodes = 0.5 * (b - a) * nodes + 0.5 * (a + b)
        weights = 0.5 * (b - a) * weights
    return Integral1D(x=nodes, w=weights)


def _format_bias_params(bias_params, nfields=2):
    r"""Normalise ``bias_params`` to ``{field: parameters}`` and list the fields of an ``nfields``-point spectrum.

    A dictionary whose values are not all dictionaries is one tracer's parameters, wrapped as ``{'a': bias_params}``.
    The fields are the keys in order, the last one repeated up to ``nfields`` (so a single tracer gives an auto
    spectrum).

    Parameters
    ----------
    bias_params : dict
        One tracer's parameters, or ``{field: parameters}``.
    nfields : int, default=2
        Number of legs (2 for the power spectrum, 3 for the bispectrum).

    Returns
    -------
    fields : list, length nfields
    bias_params : dict
        ``{field: parameters}``.
    """
    # A dictionary whose values are not all dictionaries is a single tracer's parameters
    if not all(isinstance(params, dict) for params in bias_params.values()):
        bias_params = {'a': bias_params}
    # The fields are the keys in order, the last one repeated up to nfields
    fields = list(bias_params)
    fields = fields + [fields[-1]] * (nfields - len(fields))
    return fields, bias_params


# 1-loop SPT matter power spectra: P_dd, P_dθ, P_θθ
#
# Conventions
# -----------
# r  = q / k
# μ  = k·q / (k q)
# y² = 1 + r² - 2 r μ = |k - q|² / k²
#
# Spectra:
#   P_ab(k) = P_11(k) + P_22_ab(k) + P_13_ab(k)
#
# with
#
#   P_22_ab(k)
#   = (k³ / 4π²) ∫ dr ∫ dμ P_L(kr) P_L(ky) K_22_ab(r, μ)
#
#   P_13_ab(k)
#   = (k³ / 2π²) P_L(k) ∫ dr P_L(kr) K_13_ab(r)
#
# where
#
#   K_22_dd = (1/98) A² / y⁴
#   K_22_dθ = (1/98) A B / y⁴
#   K_22_θθ = (1/98) B² / y⁴
#
#   A = 3r + 7μ - 10rμ²
#   B = -r + 7μ - 6rμ²
#
# and
#
#   K_13_ab(r) = K13_ab(r) / 504
#
# The K13_* functions below implement the standard 1-loop SPT kernels
# with a Taylor patch around r = 1 to avoid catastrophic cancellation.


def S2(mu):
    r"""Tidal kernel :math:`S_2(\mu) = \mu^2 - 1/3`, with :math:`\mu` the cosine between the two wavevectors."""
    return mu**2 - 1.0 / 3.0


def F2(k1, k2, mu12):
    r"""Second-order SPT density kernel (Bernardeau et al. 2002),

    .. math::
        F_2(\mathbf k_1, \mathbf k_2) = \frac{5}{7} + \frac{\mu_{12}}{2}\Big(\frac{k_1}{k_2} + \frac{k_2}{k_1}\Big)
        + \frac{2}{7}\mu_{12}^2,

    with :math:`\mu_{12} = \hat k_1 \cdot \hat k_2`. Depends on the magnitudes only through their ratio.
    """
    return 5.0 / 7.0 + 0.5 * mu12 * (k1 / k2 + k2 / k1) + 2.0 / 7.0 * mu12**2


def G2(k1, k2, mu12):
    r"""Second-order SPT velocity-divergence kernel (Bernardeau et al. 2002),

    .. math::
        G_2(\mathbf k_1, \mathbf k_2) = \frac{3}{7} + \frac{\mu_{12}}{2}\Big(\frac{k_1}{k_2} + \frac{k_2}{k_1}\Big)
        + \frac{4}{7}\mu_{12}^2.
    """
    return 3.0 / 7.0 + 0.5 * mu12 * (k1 / k2 + k2 / k1) + 4.0 / 7.0 * mu12**2


def Lfun(r, eps=1e-8):
    r"""Logarithmic piece of the :math:`P_{13}` kernels, :math:`L(r) = \ln[(1 + r) / |1 - r|]`.

    The singularity at :math:`r = 1` is integrable; :math:`|1 - r|` is floored at ``eps`` (default 1e-8).
    """
    return jnp.log((1.0 + r) / jnp.maximum(jnp.abs(1.0 - r), eps))


def K13_dd(r, thresh=1e-2):
    r"""The :math:`P_{13}` kernel of the density auto spectrum, :math:`r = q / k`,

    .. math::
        K^{\delta\delta}_{13}(r) = \frac{12}{r^2} - 158 + 100 r^2 - 42 r^4 + \frac{3}{r^3} (r^2 - 1)^3 (7 r^2 + 2) L(r),

    with :math:`L` from :func:`Lfun`; :math:`P_{13}` takes :math:`K_{13} / 504` (:func:`compute_spt_matter_1loop`). Near
    :math:`r = 1` the polynomial and logarithmic pieces cancel catastrophically, so for :math:`|r - 1| <` ``thresh``
    (default 1e-2) the Taylor expansion :math:`K_{13} \simeq -88 + 8\Delta - 116\Delta^2`, :math:`\Delta = r
    - 1`, is used instead.

    Parameters
    ----------
    r : array
        :math:`q / k`.
    thresh : float, default=1e-2
        Half-width of the Taylor patch around :math:`r = 1`.

    Returns
    -------
    kernel : array, shape of ``r``
    """
    r2 = r * r
    # Exact kernel, polynomial plus logarithmic piece
    exact = (
        12.0 / r2 - 158.0 + 100.0 * r2 - 42.0 * r2**2
        + 3.0 / r**3 * (r2 - 1.0) ** 3 * (7.0 * r2 + 2.0) * Lfun(r)
    )
    # Taylor expansion about r = 1, where the two pieces cancel catastrophically
    delta_r = r - 1.0
    series = -88.0 + 8.0 * delta_r - 116.0 * delta_r**2
    return jnp.where(jnp.abs(delta_r) < thresh, series, exact)


def K13_dt(r, thresh=1e-2):
    r"""The :math:`P_{13}` kernel of the density - velocity-divergence cross spectrum, :math:`r = q / k`,

    .. math::
        K^{\delta\theta}_{13}(r) = \frac{24}{r^2} - 202 + 56 r^2 - 30 r^4 + \frac{3}{r^3} (r^2 - 1)^3 (5 r^2 + 4) L(r),

    with :math:`L` from :func:`Lfun`; :math:`P_{13}` takes :math:`K_{13} / 504` (:func:`compute_spt_matter_1loop`). Near
    :math:`r = 1` the polynomial and logarithmic pieces cancel catastrophically, so for :math:`|r - 1| <` ``thresh``
    (default 1e-2) the Taylor expansion :math:`K_{13} \simeq -152 - 56\Delta - 52\Delta^2`, :math:`\Delta = r
    - 1`, is used instead.

    Parameters
    ----------
    r : array
        :math:`q / k`.
    thresh : float, default=1e-2
        Half-width of the Taylor patch around :math:`r = 1`.

    Returns
    -------
    kernel : array, shape of ``r``
    """
    r2 = r * r
    # Exact kernel, polynomial plus logarithmic piece
    exact = (
        24.0 / r2 - 202.0 + 56.0 * r2 - 30.0 * r2**2
        + 3.0 / r**3 * (r2 - 1.0) ** 3 * (5.0 * r2 + 4.0) * Lfun(r)
    )
    # Taylor expansion about r = 1, where the two pieces cancel catastrophically
    delta_r = r - 1.0
    series = -152.0 - 56.0 * delta_r - 52.0 * delta_r**2
    return jnp.where(jnp.abs(delta_r) < thresh, series, exact)


def K13_tt(r, thresh=1e-2):
    r"""The :math:`P_{13}` kernel of the velocity-divergence auto spectrum, :math:`r = q / k`,

    .. math::
        K^{\theta\theta}_{13}(r) = \frac{12}{r^2} - 82 + 4 r^2 - 6 r^4 + \frac{3}{r^3} (r^2 - 1)^3 (r^2 + 2) L(r),

    with :math:`L` from :func:`Lfun`; :math:`P_{13}` takes :math:`K_{13} / 504` (:func:`compute_spt_matter_1loop`). Near
    :math:`r = 1` the polynomial and logarithmic pieces cancel catastrophically, so for :math:`|r - 1| <` ``thresh``
    (default 1e-2) the Taylor expansion :math:`K_{13} \simeq -72 - 40\Delta + 4\Delta^2`, :math:`\Delta = r - 1`, is
    used instead.

    Parameters
    ----------
    r : array
        :math:`q / k`.
    thresh : float, default=1e-2
        Half-width of the Taylor patch around :math:`r = 1`.

    Returns
    -------
    kernel : array, shape of ``r``
    """
    r2 = r * r
    # Exact kernel, polynomial plus logarithmic piece
    exact = (
        12.0 / r2 - 82.0 + 4.0 * r2 - 6.0 * r2**2
        + 3.0 / r**3 * (r2 - 1.0) ** 3 * (r2 + 2.0) * Lfun(r)
    )
    # Taylor expansion about r = 1, where the two pieces cancel catastrophically
    delta_r = r - 1.0
    series = -72.0 - 40.0 * delta_r + 4.0 * delta_r**2
    return jnp.where(jnp.abs(delta_r) < thresh, series, exact)


def _loop_grid(kk, qmin=1e-5, qmax=10., size_lnr=400, size_mu=40):
    r"""Quadrature grid of a one-loop integral at wavenumber ``kk``.

    :math:`r = q / k` takes Gauss-Legendre nodes in :math:`\ln r` over the absolute range
    :math:`q \in [q_{\rm min}, q_{\rm max}]`, the nodes scaled to each :math:`k` so that the UV cutoff is the same at
    every :math:`k`; :math:`\mu \in [-1, 1]` takes Gauss-Legendre nodes. The weight is the measure :math:`dr\, d\mu`
    (the Jacobian :math:`r` of :math:`d\ln r` included); a :math:`\int d^3q / (2\pi)^3` then reads
    :math:`\frac{k^3}{4\pi^2} \sum {\rm weight}\, r^2 (\ldots)`.

    Parameters
    ----------
    kk : float
        Wavenumber.
    qmin, qmax : float, default=1e-5, 10.
        Absolute range of the loop momentum.
    size_lnr, size_mu : int, default=400, 40
        Number of nodes in :math:`\ln r` and in :math:`\mu`.

    Returns
    -------
    r : array, shape (size_lnr, 1)
    mu : array, shape (1, size_mu)
    weight : array, shape (size_lnr, size_mu)
    """
    # Gauss-Legendre nodes on [0, 1] for ln r, and on [-1, 1] for mu
    lnr_nodes, lnr_weights = np.polynomial.legendre.leggauss(size_lnr)
    lnr_nodes, lnr_weights = jnp.asarray(0.5 * (lnr_nodes + 1.)), jnp.asarray(0.5 * lnr_weights)
    mu, mu_weights = np.polynomial.legendre.leggauss(size_mu)
    mu, mu_weights = jnp.asarray(mu), jnp.asarray(mu_weights)
    # r = q / k over the absolute range q in [qmin, qmax]; dr = r (lnr_max - lnr_min) d(node)
    lnr_min, lnr_max = jnp.log(qmin / kk), jnp.log(qmax / kk)
    r = jnp.exp(lnr_min + lnr_nodes * (lnr_max - lnr_min))
    r_weights = lnr_weights * (lnr_max - lnr_min) * r
    return r[:, None], mu[None, :], r_weights[:, None] * mu_weights[None, :]


def compute_spt_matter_1loop(
    k: jnp.ndarray,
    pk_callable: callable,
    qmin: float=1e-5,
    qmax: float=10.,
    size_lnr: int=400,
    size_mu: int=40,
):
    r"""One-loop SPT matter power spectra :math:`P_{\delta\delta}`, :math:`P_{\delta\theta}`, :math:`P_{\theta\theta}`.

    :math:`P_{ab} = P_{11} + P^{ab}_{22} + P^{ab}_{13}`, with :math:`r = q / k`, :math:`y^2 = 1 + r^2 - 2 r \mu =
    |\mathbf k - \mathbf q|^2 / k^2`, :math:`\mu = \hat k \cdot \hat q`,

    .. math::
        P_{22}^{ab}(k) = \frac{k^3}{4 \pi^2} \int dr \int_{-1}^{1} d\mu\, P_L(kr) P_L(ky)
        \frac{K^{ab}_{22}(r, \mu)}{98\, y^4}, \qquad
        P_{13}^{ab}(k) = \frac{k^3}{2 \pi^2} P_L(k) \int dr\, P_L(kr) \frac{K^{ab}_{13}(r)}{504},

    :math:`K^{\delta\delta}_{22} = A^2`, :math:`K^{\delta\theta}_{22} = AB`, :math:`K^{\theta\theta}_{22} = B^2`,
    :math:`A = 3r + 7\mu - 10 r\mu^2`, :math:`B = -r + 7\mu - 6 r\mu^2`, and :math:`K_{13}` from :func:`K13_dd`,
    :func:`K13_dt`, :func:`K13_tt`.

    The integrals run over :math:`q \in [q_{\rm min}, q_{\rm max}]` in absolute units, Gauss-Legendre in :math:`\ln r`
    with the nodes scaled to each :math:`k` (:func:`_loop_grid`) -- a fixed range in :math:`r` truncates the UV at low
    :math:`k` (``r < 10`` stops at :math:`q = 0.2` for :math:`k = 0.02`, 17% of :math:`P_{13}`). :math:`P_{22}` is
    symmetric under :math:`\mathbf q \to \mathbf k - \mathbf q` and is integrated over :math:`r < y` twice, which keeps
    the quadrature off its integrable point :math:`\mathbf q = \mathbf k`. Beyond ``r = 50`` the :math:`K_{13}` take
    their :math:`r^{-2}` asymptote, where the exact expressions cancel :math:`r^4` terms to :math:`r^{-2}` and lose
    float64 precision.

    Checked against a dense direct quadrature of :math:`2 \int_q F_2^2 P P` and of the textbook :math:`P_{13}`: 1e-3. An
    earlier version carried :math:`k^3 / (2\pi^2)` on :math:`P_{22}`, twice the right prefactor, and ``r`` in
    ``[5e-4, 10]``.

    Parameters
    ----------
    k : array, shape (nk,)
        Wavenumbers, :math:`h\,{\rm Mpc}^{-1}`.
    pk_callable : callable
        Linear power spectrum :math:`P_L(k)`.
    qmin, qmax : float, default=1e-5, 10.
        Absolute range of the loop momentum.
    size_lnr, size_mu : int, default=400, 40
        Number of nodes in :math:`\ln r` and in :math:`\mu`.

    Returns
    -------
    matter : dict
        Arrays of shape ``(nk,)``: ``'k'``, ``'P11'`` (:math:`P_L(k)`), and for each of ``'dd'``, ``'dt'``, ``'tt'``,
        ``'P22_<ab>'``, ``'P13_<ab>'`` and the total ``'P<ab>'`` (``'Pdd'``, ``'Pdt'``, ``'Ptt'``).
    """
    k = jnp.atleast_1d(k)
    # Gauss-Legendre nodes on [0, 1] (mapped to ln r at each k below) and on mu in [-1, 1]; the grid of _loop_grid,
    # kept one-dimensional in r for P13
    lnr_nodes, lnr_weights = np.polynomial.legendre.leggauss(size_lnr)
    lnr_nodes, lnr_weights = 0.5 * (lnr_nodes + 1.), 0.5 * lnr_weights
    mu, mu_weights = np.polynomial.legendre.leggauss(size_mu)
    lnr_nodes, lnr_weights, mu, mu_weights = (jnp.asarray(array) for array in (lnr_nodes, lnr_weights, mu, mu_weights))
    kernels13 = {"dd": K13_dd, "dt": K13_dt, "tt": K13_tt}
    # Beyond r = 50 the K13 take their r^-2 asymptote, normalised to the kernel at r = 50: the exact expressions cancel
    # r^4 terms down to r^-2 and lose float64 precision there
    rlarge = 50.
    asymptote = {name: float(kernel(jnp.asarray(rlarge))) * rlarge**2 for name, kernel in kernels13.items()}

    def kernel13(name, r):
        return jnp.where(r > rlarge, asymptote[name] / jnp.where(r > rlarge, r, 1.)**2,
                         kernels13[name](jnp.minimum(r, rlarge)))

    def one_k(knorm):
        # r = q / k on the absolute range q in [qmin, qmax], Gauss-Legendre in ln r; dr = r d ln r
        lnr_min, lnr_max = jnp.log(qmin / knorm), jnp.log(qmax / knorm)
        r = jnp.exp(lnr_min + lnr_nodes * (lnr_max - lnr_min))
        r_weights = lnr_weights * (lnr_max - lnr_min) * r  # dr
        P11 = pk_callable(knorm)
        pk_r = pk_callable(knorm * r)

        # P22 = k^3 / (4 pi^2) int dr dmu P_L(kr) P_L(ky) K22 / (98 y^4), y^2 = |k - q|^2 / k^2, on the (r, mu) grid;
        # symmetric under q -> k - q, so integrated over r < y and doubled (off the integrable point q = k)
        r_grid, mu_grid = r[:, None], mu[None, :]
        y2 = 1.0 + r_grid * r_grid - 2.0 * r_grid * mu_grid
        y = jnp.sqrt(jnp.maximum(y2, 1e-30))
        A = 3.0 * r_grid + 7.0 * mu_grid - 10.0 * r_grid * mu_grid * mu_grid
        B = -r_grid + 7.0 * mu_grid - 6.0 * r_grid * mu_grid * mu_grid
        weight = (2. * jnp.where(r_grid < y, 1., 0.) * r_weights[:, None] * mu_weights[None, :] * pk_r[:, None]
                  * pk_callable(knorm * y) / jnp.maximum(y2, 1e-30)**2)
        pref22 = knorm**3 / (4.0 * jnp.pi**2) / 98.0
        P22 = {name: pref22 * jnp.sum(weight * kernel)
               for name, kernel in [("dd", A * A), ("dt", A * B), ("tt", B * B)]}
        # P13 = k^3 / (2 pi^2) P_L(k) int dr P_L(kr) K13(r) / 504
        pref13 = knorm**3 / (2.0 * jnp.pi**2) / 504.0 * P11
        P13 = {name: pref13 * jnp.sum(r_weights * pk_r * kernel13(name, r)) for name in kernels13}
        # P_ab = P11 + P22_ab + P13_ab
        out = {"k": knorm, "P11": P11}
        for name in ("dd", "dt", "tt"):
            out[f"P22_{name}"], out[f"P13_{name}"] = P22[name], P13[name]
            out[f"P{name}"] = P11 + P22[name] + P13[name]
        return out

    out = jax.vmap(one_k)(k)
    return {name: out[name] for name in out}


def compute_bias_terms_1loop(k: jnp.ndarray,
                     pk_callable: callable,
                     qmin: float=1e-5, qmax: float=10., size_lnr: int=400, size_mu: int=40):
    r"""One-loop bias terms of the tracer power spectrum.

    With :math:`\mathbf p = \mathbf k - \mathbf q`, :math:`\mu_{qp} = \hat q \cdot \hat p`,
    :math:`\int_q = \int d^3q / (2\pi)^3 = \frac{k^3}{4\pi^2} \int dr\, d\mu\, r^2`, :math:`S_2` from :func:`S2`:

    .. math::
        P_{b_1b_2} = \int_q F_2(\mathbf q, \mathbf p) P(q) P(p), \quad
        P_{b_1b_{s^2}} = \int_q F_2 S_2(\mu_{qp}) P(q) P(p), \quad
        P_{b_2\theta} = \int_q G_2 P(q) P(p), \quad
        P_{b_{s^2}\theta} = \int_q G_2 S_2 P(q) P(p),

    .. math::
        P_{b_2b_2} = \frac{1}{2} \int_q P(q) [P(p) - P(q)], \quad
        P_{b_2b_{s^2}} = \frac{1}{2} \int_q P(q) [P(p) S_2 - \tfrac{2}{3} P(q)], \quad
        P_{b_{s^2}b_{s^2}} = \frac{1}{2} \int_q P(q) [P(p) S_2^2 - \tfrac{4}{9} P(q)],

    (the subtracted pieces remove the :math:`k \to 0` constants) and

    .. math::
        \sigma_3^2(k) = \frac{105}{16} \int_q P(q) \Big[S_2(\mu_{qp}) \Big(\frac{2}{7} S_2(\mu) - \frac{4}{21}\Big)
        + \frac{8}{63}\Big],

    which :func:`spectrum2_real_tracer` multiplies by ``b3nl`` and :math:`P_L(k)`.

    Integrated on the per-:math:`k` grid of :func:`_loop_grid` (absolute :math:`q \in [q_{\rm min}, q_{\rm max}]`). An
    earlier version integrated ``r = q / k`` over a fixed ``[5e-4, 10]`` with 10 ``mu`` nodes, which truncates the UV at
    low :math:`k`: ``sigma3sq`` 21% low at ``k = 0.02``, ``Pb1bs2`` 8% off at ``k = 0.3``.

    Parameters
    ----------
    k : array, shape (nk,)
        Wavenumbers, :math:`h\,{\rm Mpc}^{-1}`.
    pk_callable : callable
        Linear power spectrum.
    qmin, qmax, size_lnr, size_mu
        As :func:`compute_spt_matter_1loop`.

    Returns
    -------
    bias : dict
        Arrays of shape ``(nk,)``: ``'k'``, ``'Pb1b2'``, ``'Pb1bs2'``, ``'Pb2b2'``, ``'Pb2bs2'``, ``'Pbs2bs2'``,
        ``'Pb2t'``, ``'Pbs2t'``, ``'sigma3sq'``.
    """
    k = jnp.atleast_1d(k)

    def one_k(knorm):
        r, mu, weight = _loop_grid(knorm, qmin=qmin, qmax=qmax, size_lnr=size_lnr, size_mu=size_mu)
        # p = k - q: |p| = k y, mu_qkmq the cosine between q and p, mu_mqk the one between q and k
        y = jnp.sqrt(jnp.maximum(1.0 + r * r - 2.0 * r * mu, 1e-30))
        mu_qkmq = (mu - r) / y
        mu_mqk = mu
        F2_q = F2(r, y, mu_qkmq)
        G2_q = G2(r, y, mu_qkmq)
        S2_q = S2(mu_qkmq)
        S2_mqk = S2(mu_mqk)
        Pq = pk_callable(knorm * r)
        Pp = pk_callable(knorm * y)

        def integ(expr):
            # int_q = k^3 / (4 pi^2) int dr dmu r^2
            return knorm**3 / (4.0 * jnp.pi**2) * jnp.sum(weight * r**2 * expr)

        # Terms linear in the second-order kernels
        Pb1b2 = integ(F2_q * Pq * Pp)
        Pb1bs2 = integ(F2_q * S2_q * Pq * Pp)
        Pb2t = integ(G2_q * Pq * Pp)
        Pbs2t = integ(G2_q * S2_q * Pq * Pp)

        # Quadratic bias terms, with their k -> 0 constants subtracted
        Pb2b2 = 0.5 * integ(Pq * (Pp - Pq))
        Pb2bs2 = 0.5 * integ(Pq * (Pp * S2_q - (2.0 / 3.0) * Pq))
        Pbs2bs2 = 0.5 * integ(Pq * (Pp * S2_q**2 - (4.0 / 9.0) * Pq))

        # sigma_3^2(k), multiplied by b3nl P_L(k) in spectrum2_real_tracer
        sigma3sq = (105.0 / 16.0) * integ(Pq * (S2_q * ((2.0 / 7.0) * S2_mqk - 4.0 / 21.0) + 8.0 / 63.0))

        return {"k": knorm, "Pb1b2": Pb1b2, "Pb1bs2": Pb1bs2, "Pb2b2": Pb2b2, "Pb2bs2": Pb2bs2, "Pbs2bs2": Pbs2bs2,
                "Pb2t": Pb2t, "Pbs2t": Pbs2t, "sigma3sq": sigma3sq}

    out = jax.vmap(one_k)(k)
    return {name: out[name] for name in out}



# Biased real-space spectra for two tracers a, b

def spectrum2_real_tracer(matter, bias, bias_params):
    r"""One-loop real-space spectra of two tracers :math:`a`, :math:`b`.

    .. math::
        P^{ab}_{\delta\delta} = b^a_1 b^b_1 P_{\delta\delta} + (b^a_1 b^b_2 + b^b_1 b^a_2) P_{b_1b_2}
        + (b^a_1 b^b_{s} + b^b_1 b^a_{s}) P_{b_1b_{s^2}} + b^a_2 b^b_2 P_{b_2b_2}
        + (b^a_2 b^b_{s} + b^b_2 b^a_{s}) P_{b_2b_{s^2}} + b^a_s b^b_s P_{b_{s^2}b_{s^2}}
        + (b^a_1 b^b_{3} + b^b_1 b^a_{3}) \sigma_3^2 P_L,

    .. math::
        P^a_{\delta\theta} = b^a_1 P_{\delta\theta} + b^a_2 P_{b_2\theta} + b^a_s P_{b_{s^2}\theta} + b^a_3 \sigma_3^2
        P_L,

    the same for :math:`P^b_{\theta\delta}`, and :math:`P_{\theta\theta}` the matter one. :math:`b_3` is ``b3nl``.

    Parameters
    ----------
    matter : dict
        Output of :func:`compute_spt_matter_1loop`.
    bias : dict
        Output of :func:`compute_bias_terms_1loop`.
    bias_params : dict
        See :func:`_format_bias_params`; each tracer needs ``'b1'``, ``'b2'``, ``'bs'``, ``'b3nl'``.

    Returns
    -------
    real : dict
        Arrays of shape ``(nk,)``: ``'Pdd_ab'``, ``'Pdt_a'``, ``'Ptd_b'``, ``'Ptt'``.
    """
    PL = matter["P11"]
    Pdd_m, Pdt_m, Ptt_m = matter["Pdd"], matter["Pdt"], matter["Ptt"]
    fields, bias_params = _format_bias_params(bias_params, nfields=2)
    a, b = fields
    ba1, ba2, bas2, ba3 = [bias_params[a][name] for name in ['b1', 'b2', 'bs', 'b3nl']]
    bb1, bb2, bbs2, bb3 = [bias_params[b][name] for name in ['b1', 'b2', 'bs', 'b3nl']]
    # Density-density spectrum of tracers a, b
    Pdd_ab = (
        ba1 * bb1 * Pdd_m
        + (ba1 * bb2 + bb1 * ba2) * bias["Pb1b2"]
        + (ba1 * bbs2 + bb1 * bas2) * bias["Pb1bs2"]
        + ba2 * bb2 * bias["Pb2b2"]
        + (ba2 * bbs2 + bb2 * bas2) * bias["Pb2bs2"]
        + bas2 * bbs2 * bias["Pbs2bs2"]
        + (ba1 * bb3 + bb1 * ba3) * bias["sigma3sq"] * PL
    )
    # Density-velocity spectra of each tracer with the matter velocity divergence
    Pdt_a = ba1 * Pdt_m + ba2 * bias["Pb2t"] + bas2 * bias["Pbs2t"] + ba3 * bias["sigma3sq"] * PL
    Ptd_b = bb1 * Pdt_m + bb2 * bias["Pb2t"] + bbs2 * bias["Pbs2t"] + bb3 * bias["sigma3sq"] * PL
    return dict(Pdd_ab=Pdd_ab, Pdt_a=Pdt_a, Ptd_b=Ptd_b, Ptt=Ptt_m)


def compute_sigma2v(pk_callable, integ_k=integration(a=5e-4, b=10., size=100)):
    r"""Linear velocity dispersion, :math:`\sigma_v^2 = \frac{1}{6\pi^2} \int dk\, P(k)`.

    The default rule is 100 Gauss-Legendre nodes on :math:`k \in [5 \times 10^{-4}, 10]\,h\,{\rm Mpc}^{-1}`.

    Parameters
    ----------
    pk_callable : callable
        Linear power spectrum.
    integ_k : Integral1D
        Quadrature rule in :math:`k`.

    Returns
    -------
    sigma2v : float, :math:`({\rm Mpc}/h)^2`
    """
    return (1.0 / (6.0 * jnp.pi**2)) * integ_k(pk_callable(integ_k.x()))


# Main multitracer TNS A and B terms


def compute_tns_A_B_terms(k, Pdd, Pdt=None, Ptt=None, qmin=1e-5, qmax=10., size_lnr=400, size_x=40):
    r"""Multitracer TNS :math:`A` and :math:`B` correction terms (Taruya, Nishimichi & Saito 2010).

    Following Appendix A of arXiv:2007.09011, assuming :math:`c_A = c_B = 1`, organised in powers of :math:`f`,
    :math:`\mu^2` and the linear biases of the two tracers. With :math:`r = p / k`, :math:`x = \hat k \cdot \hat p`,
    :math:`y^2 = 1 + r^2 - 2 r x`, :math:`p = kr`, :math:`q = ky`:

    .. math::
        A(k, \mu) = \sum_{n=1}^{3} \sum_{a,b=1}^{2} \mu^{2n} f^{a + b - 1} \frac{k^3}{4\pi^2} \int dr\, dx\,
        \big[A^n_{ab}(r, x) B_{2ab}(p, q, k) + \tilde A^n_{ab}(r, x) B_{2ab}(q, p, k) + \hat A^n_{ab}(r, x) B_{2ab}(q,
        k, p) \big],

    .. math::
        B(k, \mu) = \sum_{n=1}^{4} \sum_{a,b=1}^{2} \mu^{2n} (-f)^{a + b} \frac{k^3}{4\pi^2} \int dr\, dx\,
        B^n_{ab}(r, x) \frac{P_{a2}(q) P_{b2}(p)}{y^{2a}},

    with field 1 the density, field 2 the velocity divergence, :math:`P_{12} = P_{\delta\theta}`,
    :math:`P_{22} = P_{\theta\theta}`, and :math:`B_{abc}` the tree bispectrum of fields :math:`(a, b, c)` on ``Pdd``,
    :math:`2[K_a(k_2, k_3) P_2 P_3 + {\rm cyc.}]`, :math:`K = F_2` for the density and :math:`G_2` for the velocity
    divergence. The bias dependence is carried by the coefficients (``A_basis_coeffs``, ``B_basis_coeffs``): each is
    tagged with the bias factor it multiplies, :math:`b^a_1 b^b_1` (``'bb'``), :math:`b^a_1` (``'bA'``), :math:`b^b_1`
    (``'bB'``), :math:`b^a_1 + b^b_1` (``'b'``) or 1 (``'0'``), as :func:`spectrum2_redshift_tracer_eft` combines them.

    Integrated on the per-:math:`k` grid of :func:`_loop_grid` (absolute :math:`q \in [q_{\rm min}, q_{\rm max}]`). An
    earlier version integrated ``r = q / k`` over a fixed ``[5e-4, 10]`` with 20 ``x`` nodes: ``A`` 33% off at
    ``k = 0.02``.

    Parameters
    ----------
    k : array, shape (nk,)
        Wavenumbers, :math:`h\,{\rm Mpc}^{-1}`.
    Pdd : callable
        Spectrum entering the tree bispectra of :math:`A` and, by default, the :math:`B` term (the linear spectrum).
    Pdt, Ptt : callable, default=None
        :math:`P_{\delta\theta}`, :math:`P_{\theta\theta}` of the :math:`B` term; ``None`` uses ``Pdd``.
    qmin, qmax : float, default=1e-5, 10.
        Absolute range of the loop momentum.
    size_lnr, size_x : int, default=400, 40
        Number of nodes in :math:`\ln r` and in :math:`x`.

    Returns
    -------
    A_B : dict
        ``{'A': {(fpow, n, bterm): array}, 'B': {(fpow, n, bterm): array}}``, each array of shape ``(nk,)``: the
        integral multiplying :math:`f^{\rm fpow} \mu^{2n}` times the bias factor ``bterm``.
    """
    if Pdt is None:
        Pdt = Pdd
    if Ptt is None:
        Ptt = Pdd

    k = jnp.atleast_1d(k)

    def tree_bispectrum_2ab(k1, k2, k3, mu12, mu23, mu31, P1, P2, P3, a, b):
        # Tree bispectrum of the fields (2, a, b), 2 [K_2(k2, k3) P2 P3 + K_a(k3, k1) P3 P1 + K_b(k1, k2) P1 P2], with
        # K = F_2 for the density (field 1) and G_2 for the velocity divergence (field 2)
        kernel_a = F2 if a == 1 else G2
        kernel_b = F2 if b == 1 else G2
        return 2.0 * (G2(k2, k3, mu23) * P2 * P3 + kernel_a(k3, k1, mu31) * P3 * P1 + kernel_b(k1, k2, mu12) * P1 * P2)

    def A_basis_coeffs(r, x):
        # https://arxiv.org/pdf/2007.09011
        # Appendix A2.2 coefficients: B-term, Eq. (A23)
        y2 = 1.0 + r**2 - 2.0 * r * x
        x2m1 = x**2 - 1.0

        bb, bA_only, bB_only, const = {}, {}, {}, {}

        # Coefficients of B_2ab(p, q, k), keyed ('A', n, a, b)
        bb[("A", 1, 1, 1)] = r * x
        bB_only[("A", 1, 2, 1)] = -r**2 * (-2.0 + 3.0 * r * x) * x2m1 / (2.0 * y2)
        bA_only[("A", 1, 1, 2)] = r * x

        bB_only[("A", 2, 2, 1)] = (
            r * (2.0 * x + r * (2.0 - 6.0 * x**2) + r**2 * x * (-3.0 + 5.0 * x**2))
            / (2.0 * y2)
        )
        const[("A", 2, 2, 2)] = -r**2 * (-2.0 + 3.0 * r * x) * x2m1 / (2.0 * y2)
        const[("A", 3, 2, 2)] = (
            r * (2.0 * x + r * (2.0 - 6.0 * x**2) + r**2 * x * (-3.0 + 5.0 * x**2))
            / (2.0 * y2)
        )

        # Coefficients of B_2ab(q, p, k), keyed ('At', n, a, b)
        bb[("At", 1, 1, 1)] = -r**2 * (-1.0 + r * x) / y2
        const[("At", 1, 2, 2)] = -r**2 * (-1.0 + 3.0 * r * x) * x2m1 / (2.0 * y2)
        const[("At", 2, 2, 2)] = (
            r**2 * (-1.0 + 3.0 * r * x + 3.0 * x**2 - 5.0 * r * x**3)
            / (2.0 * y2)
        )

        # Coefficients of B_2ab(q, k, p), keyed ('Ah', n, a, b)
        bA_only[("Ah", 1, 1, 2)] = r**2 * (-1.0 + 3.0 * r * x) * x2m1 / (2.0 * y2)
        bA_only[("Ah", 2, 1, 2)] = (
            -r**2 * (1.0 - 3.0 * x**2 + r * x * (-3.0 + 5.0 * x**2))
            / (2.0 * y2)
        )
        bB_only[("Ah", 2, 2, 1)] = -r**2 * (-1.0 + r * x) / y2

        return bb, bA_only, bB_only, const

    def B_basis_coeffs(r, x):
        # Appendix A2.2 coefficients: B-term, Eq. (A23), keyed (n, a, b)
        x2m1 = x**2 - 1.0

        bb, b, const = {}, {}, {}

        bb[(1, 1, 1)] = (r**2 / 2.0) * x2m1
        bb[(2, 1, 1)] = (r / 2.0) * (r + 2.0 * x - 3.0 * r * x**2)

        b[(1, 1, 2)] = (3.0 * r**2 / 16.0) * x2m1**2
        b[(1, 2, 1)] = (3.0 * r**4 / 16.0) * x2m1**2
        b[(2, 1, 2)] = (3.0 * r / 8.0) * x2m1 * (r + 2.0 * x - 5.0 * r * x**2)
        b[(2, 2, 1)] = (3.0 * r**2 / 8.0) * x2m1 * (-2.0 + r**2 + 6.0 * r * x - 5.0 * r**2 * x**2)
        b[(3, 1, 2)] = (r / 16.0) * (
            4.0 * x * (3.0 - 5.0 * x**2) + r * (3.0 - 30.0 * x**2 + 35.0 * x**4)
        )
        b[(3, 2, 1)] = (r / 16.0) * (
            -8.0 * x
            + r * (-12.0 + 36.0 * x**2 + 12.0 * r * x * (3.0 - 5.0 * x**2)
                   + r**2 * (3.0 - 30.0 * x**2 + 35.0 * x**4))
        )

        const[(1, 2, 2)] = (5.0 * r**4 / 16.0) * x2m1**3
        const[(2, 2, 2)] = (3.0 * r**2 / 16.0) * x2m1**2 * (
            -6.0 + 5.0 * r**2 + 30.0 * r * x - 35.0 * r**2 * x**2
        )
        const[(3, 2, 2)] = (3.0 * r / 16.0) * x2m1 * (
            -8.0 * x
            + r * (-12.0 + 60.0 * x**2 + 20.0 * r * x * (3.0 - 7.0 * x**2)
                   + 5.0 * r**2 * (1.0 - 14.0 * x**2 + 21.0 * x**4))
        )
        const[(4, 2, 2)] = (r / 16.0) * (
            8.0 * x * (-3.0 + 5.0 * x**2)
            - 6.0 * r * (3.0 - 30.0 * x**2 + 35.0 * x**4)
            + 6.0 * r**2 * x * (15.0 - 70.0 * x**2 + 63.0 * x**4)
            + r**3 * (5.0 - 21.0 * x**2 * (5.0 - 15.0 * x**2 + 11.0 * x**4))
        )

        return bb, b, const

    def one_k(knorm):
        r, x, weight = _loop_grid(knorm, qmin=qmin, qmax=qmax, size_lnr=size_lnr, size_mu=size_x)

        # y^2 = 1 + r^2 - 2 r x, p = k r, q = k y
        y2 = 1.0 + r**2 - 2.0 * r * x
        y = jnp.sqrt(jnp.maximum(y2, 1e-30))
        p = knorm * r
        q = knorm * y
        Pk, Pp, Pq = Pdd(knorm), Pdd(p), Pdd(q)

        # Cosines between the legs p, q, -k of the triangles
        mu_pq = (x - r) / y
        mu_qmk = (r * x - 1.0) / y
        mu_mkp = -x

        prefactor = knorm**3 / (4.0 * jnp.pi**2)

        # A term: sum over the fields a, b of f^(a + b - 1) mu^(2n) times the coefficients of the three tree bispectra,
        # accumulated per (power of f, n, bias factor)
        A_coeffs = dict(zip(['bb', 'bA', 'bB', '0'], A_basis_coeffs(r, x)))
        A_int = {}

        for a in (1, 2):
            for b in (1, 2):
                fpow = a + b - 1
                bispectra = {'A': tree_bispectrum_2ab(p, q, knorm, mu_pq, mu_qmk, mu_mkp, Pp, Pq, Pk, a, b),
                             'At': tree_bispectrum_2ab(q, p, knorm, mu_pq, mu_mkp, mu_qmk, Pq, Pp, Pk, a, b),
                             'Ah': tree_bispectrum_2ab(q, knorm, p, mu_qmk, mu_mkp, mu_pq, Pq, Pk, Pp, a, b)}
                for term_name, bispectrum in bispectra.items():
                    for n in (1, 2, 3):
                        key = (term_name, n, a, b)
                        for bterm in A_coeffs:
                            if key in A_coeffs[bterm]:
                                A_int[fpow, n, bterm] = (A_int.get((fpow, n, bterm), 0.)
                                                         + A_coeffs[bterm][key] * bispectrum)

        # k^3 / (4 pi^2) int dr dx
        for key in A_int:
            A_int[key] = prefactor * jnp.sum(weight * A_int[key])

        # B term: sum over the fields a, b of (-f)^(a + b) mu^(2n) B^n_ab P_a2(q) P_b2(p) / y^(2a)
        P12_p, P12_q = Pdt(p), Pdt(q)
        P22_p, P22_q = Ptt(p), Ptt(q)

        B_coeffs = dict(zip(['bb', 'b', '0'], B_basis_coeffs(r, x)))
        B_int = {}

        for a in (1, 2):
            for b in (1, 2):
                fpow = a + b
                P_a2_q = P12_q if a == 1 else P22_q
                P_b2_p = P12_p if b == 1 else P22_p
                common = (-1)**fpow * P_a2_q * P_b2_p / y2**a
                for bterm in B_coeffs:
                    for n in (1, 2, 3, 4):
                        key = (n, a, b)
                        if key in B_coeffs[bterm]:
                            B_int[fpow, n, bterm] = B_int.get((fpow, n, bterm), 0.) + common * B_coeffs[bterm][key]

        # k^3 / (4 pi^2) int dr dx
        for key in B_int:
            B_int[key] = prefactor * jnp.sum(weight * B_int[key])

        return {'A': A_int, 'B': B_int}

    return jax.vmap(one_k)(k)

# Kaiser + A + D + EFT

def fog_damping(*kmu_X, f=1., sigma2v=1., damping='lor'):
    r"""Fingers-of-God damping kernel :math:`W`, a function of every leg's line-of-sight wavenumber.

    With :math:`\lambda_X^2 = \frac{f^2}{2} \sum_i (k_i \mu_i X_i)^2` and
    :math:`\lambda^2 = \frac{f^2}{2} \sum_i (k_i \mu_i)^2`, :math:`X_i` the leg's ``X_FoG``:

    * ``'exp'``: :math:`W = e^{-\lambda_X^2 \sigma_v^2}`;
    * ``'lor'``: :math:`W = 1 / (1 + \lambda_X^2 \sigma_v^2)`;
    * ``'vdg'``: :math:`W = e^{-\lambda^2 \sigma_v^2 / (1 + \lambda_X^2)} / (1 + \lambda_X^2)^{n - 3/2}`, with :math:`n`
      the number of legs (2 for the power spectrum, 3 for the bispectrum);
    * ``None``: :math:`W = 1`.

    Matches FOLPS's ``fog_damping`` (folps.py). The tree trispectrum with this factor on every leg still behaves like
    mocks without Fingers of God (notes Sec. "The trispectrum failure is Fingers of God"); the vertex model of
    :func:`make_spectrum_redshift_tracer` comes on top of it.

    Parameters
    ----------
    *kmu_X : tuples
        One ``(k * mu, X_FoG)`` pair per spectrum leg: two (identical) pairs for the auto power spectrum, three for the
        bispectrum.
    f : float, default=1.
        Growth rate :math:`f` (each ``k * mu`` is multiplied by ``f``).
    sigma2v : float, default=1.
        Velocity dispersion :math:`\sigma_v^2`.
    damping : {None, 'exp', 'lor', 'vdg'}, default='lor'

    Returns
    -------
    W : array, broadcast shape of the ``k * mu``, or 1. for ``damping=None``
    """
    if damping is None:
        return 1.
    # lambda_X^2 = f^2 / 2 sum_i (k_i mu_i X_i)^2
    lambda2_X = 0.5 * f**2 * sum((kmu * X)**2 for kmu, X in kmu_X)
    if damping == 'lor':
        return 1. / (1. + lambda2_X * sigma2v)
    if damping == 'exp':
        return jnp.exp(-lambda2_X * sigma2v)
    if damping == 'vdg':
        # lambda^2 = f^2 / 2 sum_i (k_i mu_i)^2, without the X_FoG
        lambda2 = 0.5 * f**2 * sum(kmu**2 for kmu, _ in kmu_X)
        denom = 1. + lambda2_X
        return jnp.exp(-lambda2 * sigma2v / denom) / denom**(len(kmu_X) - 1.5)
    raise ValueError(f"damping must be None, 'exp', 'lor' or 'vdg', got {damping!r}")


def spectrum2_redshift_tracer_eft(matter, bias, A_B, sigma2v, mu, f, bias_params, damping='lor'):
    r"""One-loop EFT redshift-space power spectrum of tracers :math:`a`, :math:`b`, before IR resummation.

    .. math::
        P_{ab}(k, \mu) = W \Big[P^{ab}_{\delta\delta} + f\mu^2 (P^a_{\delta\theta} + P^b_{\theta\delta})
        + f^2\mu^4 P_{\theta\theta} + A + B + (\alpha_0 + \alpha_2\mu^2 + \alpha_4\mu^4) k^2 P_L
        + \tilde c\, (f k \mu)^4 P^{ab}_{\rm K} + \delta_{ab} P_\epsilon\Big],

    with the real-space terms from :func:`spectrum2_real_tracer`, :math:`A`, :math:`B` from
    :func:`compute_tns_A_B_terms` (their bias factors evaluated with :math:`b^a_1`, :math:`b^b_1`), the linear Kaiser
    spectrum :math:`P^{ab}_{\rm K} = (b^a_1 + f\mu^2)(b^b_1 + f\mu^2) P_L`, and :math:`W` from :func:`fog_damping` with
    the two tracers' ``X_FoG``.

    The counterterms ``alpha0``, ``alpha2``, ``alpha4``, ``ctilde`` and the stochastic amplitude ``sn0`` come through
    ``bias_params`` like every other parameter, optional (0 if absent). The counterterms are symmetrised over the two
    legs, :math:`\alpha = (\alpha^a + \alpha^b) / 2`, so :math:`P_{ab}` does not depend on the order the legs are named
    in; exact for an auto spectrum. ``sn0`` is :math:`P_\epsilon`, the same :math:`\langle\epsilon\epsilon\rangle` the
    bispectrum's stochastic vertex and constant carry; two points of different tracers are never the same point, so a
    cross spectrum (:math:`a \neq b`) has none. The damping multiplies the whole spectrum, counterterms and stochastic
    term included: it is a property of the line-of-sight velocity field, which every term is observed through, not of
    the perturbative bracket alone.

    Parameters
    ----------
    matter : dict
        Output of :func:`compute_spt_matter_1loop`, arrays of shape ``(nk,)``.
    bias : dict
        Output of :func:`compute_bias_terms_1loop`.
    A_B : dict
        Output of :func:`compute_tns_A_B_terms`.
    sigma2v : float
        Velocity dispersion of the damping.
    mu : array, shape (nmu,)
        Cosines with the line of sight.
    f : float
        Growth rate.
    bias_params : dict
        See :func:`_format_bias_params`; ``'b1'``, ``'b2'``, ``'bs'``, ``'b3nl'``, ``'X_FoG'`` are read directly.
    damping : {None, 'exp', 'lor', 'vdg'}, default='lor'
        See :func:`fog_damping`.

    Returns
    -------
    pk : array, shape (nk, nmu)
    """
    k = matter['k']
    mu = jnp.atleast_1d(mu)
    mu2 = mu[None, :]**2
    PL = matter['P11']

    fields, bias_params = _format_bias_params(bias_params, nfields=2)
    a, b = fields
    # Real-space one-loop spectra of the two tracers
    real = spectrum2_real_tracer(matter, bias, bias_params=bias_params)
    # Bias factors of the TNS A and B coefficients, from the two linear biases
    bA, bB = bias_params[a]["b1"], bias_params[b]["b1"]
    bias_factors = {'bb': bA * bB, 'bA': bA, 'bB': bB, '0': 1., 'b': bA + bB}

    # A and B: sum of f^fpow mu^(2 n) times bias factor times the tabulated integral
    A = sum(f**fpow * mu2**mu2pow * bias_factors[bterm] * value[:, None]
            for (fpow, mu2pow, bterm), value in A_B['A'].items())
    B = sum(f**fpow * mu2**mu2pow * bias_factors[bterm] * value[:, None]
            for (fpow, mu2pow, bterm), value in A_B['B'].items())

    # One-loop bracket P_dd^ab + f mu^2 (P_dt^a + P_td^b) + f^2 mu^4 P_tt + A + B
    Ps = (real['Pdd_ab'][:, None] + f * mu2 * (real['Pdt_a'][:, None] + real['Ptd_b'][:, None])
          + f**2 * mu2**2 * real['Ptt'][:, None] + A + B)

    # Linear Kaiser spectrum (b1^a + f mu^2) (b1^b + f mu^2) P_L
    PkK_lin_ab = bA * bB * PL[:, None] + f * mu2 * (bA + bB) * PL[:, None] + f**2 * mu2**2 * PL[:, None]

    # Counterterms, optional (0 if absent), symmetrised over the two legs so that P_ab does not depend on the order
    # they are named in (exact for an auto spectrum)
    alpha0, alpha2, alpha4, ctilde = (0.5 * (bias_params[a].get(name, 0.) + bias_params[b].get(name, 0.))
                                      for name in ('alpha0', 'alpha2', 'alpha4', 'ctilde'))
    # Stochastic amplitude P_eps = sn0 (optional), the same <eps eps> as the bispectrum's; two points of different
    # tracers are never the same point, so a cross spectrum has none
    shot = bias_params[a].get('sn0', 0.) if a == b else 0.
    # (alpha0 + alpha2 mu^2 + alpha4 mu^4) k^2 P_L
    Pct = (alpha0 + alpha2 * mu2 + alpha4 * mu2**2) * (k[:, None]**2) * PL[:, None]
    # ctilde (f k mu)^4 P_Kaiser
    kmu = k[:, None] * mu[None, :]
    Pnlo = ctilde * (f * kmu)**4 * PkK_lin_ab
    W = fog_damping((kmu, bias_params[a]['X_FoG']), (kmu, bias_params[b]['X_FoG']), f=f, sigma2v=sigma2v,
                    damping=damping)
    # The damping multiplies the whole spectrum, counterterms and stochastic term included: it is a property of the
    # line-of-sight velocity field, which every term is observed through, not of the perturbative bracket alone
    return W * (Ps + Pct + Pnlo + shot)


# IR resummation

def compute_sigma2ir(pk_callable, kbao=1.0 / 105.0, integ_k=integration(a=5e-4, b=0.2, size=100)):
    r"""BAO damping scales of the IR resummation,

    .. math::
        \Sigma^2 = \frac{1}{6\pi^2} \int dq\, P(q) [1 - j_0(q r_{\rm BAO}) + 2 j_2(q r_{\rm BAO})], \qquad
        \delta\Sigma^2 = \frac{1}{2\pi^2} \int dq\, P(q)\, j_2(q r_{\rm BAO}),

    with :math:`r_{\rm BAO} = 1 / k_{\rm BAO}` (105 Mpc/h by default) and :math:`P` meant to be the no-wiggle spectrum.
    The default rule is 100 Gauss-Legendre nodes on :math:`q \in [5 \times 10^{-4}, 0.2]\,h\,{\rm Mpc}^{-1}`, the upper
    limit separating the long modes that are resummed.

    Parameters
    ----------
    pk_callable : callable
        Power spectrum (no-wiggle).
    kbao : float, default=1/105
        :math:`1 / r_{\rm BAO}`, :math:`h\,{\rm Mpc}^{-1}`.
    integ_k : Integral1D
        Quadrature rule in :math:`q`.

    Returns
    -------
    sigma2, sigma2_delta : float
        :math:`\Sigma^2` and :math:`\delta\Sigma^2`, :math:`({\rm Mpc}/h)^2`.
    """
    k = integ_k.x()
    x = k / kbao
    pk_now = pk_callable(k)
    j0, j2 = get_spherical_jn(0), get_spherical_jn(2)
    sigma2 = (1.0 / (6.0 * jnp.pi**2)) * integ_k(pk_now * (1.0 - j0(x) + 2.0 * j2(x)))
    sigma2_delta = (1.0 / (2.0 * jnp.pi**2)) * integ_k(pk_now * j2(x))
    return sigma2, sigma2_delta


def compute_sigma2ir_recon(pk_callable, weights=(1., 1.), kbao=1.0 / 105.0,
                           integ_k=integration(a=5e-4, b=0.2, size=100)):
    r"""IR-resummation damping of :func:`compute_sigma2ir`, two fields displaced by :math:`w_A \Psi`, :math:`w_B \Psi`.

    The pair's relative displacement has the constant part :math:`(w_A^2 + w_B^2) / 2` and the correlated part
    :math:`w_A w_B` (the one with :math:`j_0, j_2`):

    .. math::
        \Sigma^2 = \frac{1}{6\pi^2} \int dq\, P_{\rm nw}(q) \Big[\frac{w_A^2 + w_B^2}{2} - w_A w_B (j_0(q r_{\rm BAO})
        - 2 j_2(q r_{\rm BAO}))\Big], \qquad
        \delta\Sigma^2 = \frac{1}{2\pi^2} \int dq\, P_{\rm nw}(q)\, w_A w_B\, j_2(q r_{\rm BAO}).

    A pre-recon field has :math:`w = 1`, which is :func:`compute_sigma2ir`; a RecSym post-recon one :math:`w = 1 - S`.

    Parameters
    ----------
    pk_callable : callable
        No-wiggle linear power spectrum.
    weights : tuple of two callables or floats, default=(1., 1.)
        :math:`w_A(q)`, :math:`w_B(q)`.
    kbao : float, default=1/105
        :math:`1 / r_{\rm BAO}`.
    integ_k : Integral1D
        Quadrature in :math:`q`.

    Returns
    -------
    sigma2, sigma2_delta : float
    """
    q = integ_k.x()
    x = q / kbao
    pk_now = pk_callable(q)
    weight_a, weight_b = [weight(q) if callable(weight) else weight * jnp.ones_like(q) for weight in weights]
    # constant and correlated parts of the pair's relative displacement
    constant, correlated = 0.5 * (weight_a**2 + weight_b**2), weight_a * weight_b
    j0, j2 = get_spherical_jn(0), get_spherical_jn(2)
    sigma2 = (1.0 / (6.0 * jnp.pi**2)) * integ_k(pk_now * (constant - correlated * (j0(x) - 2.0 * j2(x))))
    sigma2_delta = (1.0 / (2.0 * jnp.pi**2)) * integ_k(pk_now * correlated * j2(x))
    return sigma2, sigma2_delta


# High-level wrapper

def prepare_spectrum2_redshift_tracer(k, pk_callable, pknow_callable, kbao=1.0 / 105.):
    r"""Tabulate the one-loop ingredients of :func:`spectrum2_redshift_tracer` on ``k``.

    For the linear and the no-wiggle spectrum each: :func:`compute_spt_matter_1loop`, :func:`compute_bias_terms_1loop`
    and :func:`compute_tns_A_B_terms`, with their default quadratures. :math:`\sigma_v^2` (:func:`compute_sigma2v`) and
    :math:`\Sigma^2`, :math:`\delta\Sigma^2` (:func:`compute_sigma2ir`) are computed once, from ``pk_callable``.

    Parameters
    ----------
    k : array, shape (nk,)
        Wavenumbers, :math:`h\,{\rm Mpc}^{-1}`; the table is interpolated in ``k`` for a wavevector input.
    pk_callable, pknow_callable : callable
        Linear and no-wiggle linear power spectra.
    kbao : float, default=1/105
        See :func:`compute_sigma2ir`.

    Returns
    -------
    table : dict
        ``'matter'``, ``'bias'``, ``'A_B'`` (linear spectrum), ``'sigma2'``, ``'sigma2_delta'``, ``'sigma2v'``.
    table_now : dict
        ``'matter'``, ``'bias'``, ``'A_B'`` (no-wiggle spectrum).
    """
    sigma2v = compute_sigma2v(pk_callable)
    sigma2, sigma2_delta = compute_sigma2ir(pk_callable, kbao=kbao)
    matter = compute_spt_matter_1loop(k, pk_callable)
    bias = compute_bias_terms_1loop(k, pk_callable)
    A_B = compute_tns_A_B_terms(k, pk_callable)
    table = dict(matter=matter, bias=bias, A_B=A_B, sigma2=sigma2, sigma2_delta=sigma2_delta, sigma2v=sigma2v)
    matter = compute_spt_matter_1loop(k, pknow_callable)
    bias = compute_bias_terms_1loop(k, pknow_callable)
    A_B = compute_tns_A_B_terms(k, pknow_callable)
    table_now = dict(matter=matter, bias=bias, A_B=A_B)
    return table, table_now


def spectrum2_redshift_tracer(mu_or_kvec, table, table_now, f, bias_params, damping='lor'):
    r"""IR-resummed one-loop EFT redshift-space power spectrum of tracers :math:`a`, :math:`b`.

    :func:`spectrum2_redshift_tracer_eft` on the linear and the no-wiggle tables (both with the linear
    :math:`\sigma_v^2`), combined by the IR resummation

    .. math::
        P_{\rm IR}(k, \mu) = e^{-k^2 \Sigma^2_{\rm tot}} P_{\rm EFT} + (1 - e^{-k^2 \Sigma^2_{\rm tot}}) P^{\rm nw}_{\rm
        EFT} + e^{-k^2 \Sigma^2_{\rm tot}} (b^a_1 + f\mu^2)(b^b_1 + f\mu^2) [P_L - P_L^{\rm nw}]\, k^2 \Sigma^2_{\rm
        tot},

    .. math::
        \Sigma^2_{\rm tot}(\mu) = [1 + f\mu^2 (2 + f)] \Sigma^2 + f^2 \mu^2 (\mu^2 - 1)\, \delta\Sigma^2,

    with :math:`\Sigma^2`, :math:`\delta\Sigma^2` from :func:`compute_sigma2ir`. The last term removes the one-loop
    piece of the damping that :math:`P_{\rm EFT}` already contains, so it is not counted twice.

    Parameters
    ----------
    mu_or_kvec : array
        1-D array of :math:`\mu` values, *or* an array of shape ``(..., 3)`` of wavevectors (line of sight ``z``). In
        the wavevector case the model is evaluated on the 10 Gauss-Legendre :math:`\mu` nodes of
        :class:`ProjectToPoles`, not on the wavevectors' :math:`\mu`, projected onto the multipoles
        :math:`\ell = 0, 2, 4, 6`, each interpolated linearly in :math:`k` from the table (constant beyond its ends),
        and :math:`P(\mathbf k) = \sum_\ell P_\ell(k) \mathcal L_\ell(\mu)` is rebuilt; any leading dimensions.
    table, table_now : dict
        From :func:`prepare_spectrum2_redshift_tracer`.
    f : float
        Growth rate.
    bias_params : dict
        See :func:`spectrum2_redshift_tracer_eft`.
    damping : {None, 'exp', 'lor', 'vdg'}, default='lor'
        See :func:`fog_damping`.

    Returns
    -------
    pk : array
        Shape ``(nk, nmu)`` for :math:`\mu` input, ``k`` the table's; shape ``(...)`` for wavevector input.
    """
    mu_or_kvec = jnp.asarray(mu_or_kvec)
    is_kvec = mu_or_kvec.ndim >= 2 and mu_or_kvec.shape[-1] == 3

    if is_kvec:
        kvec = mu_or_kvec
        batch_shape = kvec.shape[:-1]
        knorm = jnp.sqrt(jnp.sum(kvec**2, axis=-1))
        mu_kvec = jnp.where(knorm > 0., kvec[..., 2] / knorm, 0.)
        ells = list(range(0, 8, 2))
        to_poles = ProjectToPoles(mu=10, ells=ells)
        mu = to_poles.mu  # evaluate EFT on integration nodes, not on kvec mu values
    else:
        mu = mu_or_kvec

    fields, bias_params = _format_bias_params(bias_params, nfields=2)
    a, b = fields
    # One-loop EFT spectra of the linear and the no-wiggle tables, both with the linear sigma_v^2
    pk_eft = spectrum2_redshift_tracer_eft(table['matter'], table['bias'], table['A_B'], table['sigma2v'], mu, f,
                                           bias_params, damping=damping)
    pknow_eft = spectrum2_redshift_tracer_eft(table_now['matter'], table_now['bias'], table_now['A_B'],
                                              table['sigma2v'], mu, f, bias_params, damping=damping)

    # IR resummation: Sigma^2_tot(mu) = [1 + f mu^2 (2 + f)] Sigma^2 + f^2 mu^2 (mu^2 - 1) delta Sigma^2
    k_resum = jnp.atleast_1d(table['matter']['k'])
    mu2 = jnp.atleast_1d(mu)[None, :]**2
    sigma2_tot = (1.0 + f * mu2 * (2.0 + f)) * table['sigma2'] + f**2 * mu2 * (mu2 - 1.0) * table['sigma2_delta']
    damping_ir = jnp.exp(-(k_resum[:, None]**2) * sigma2_tot)
    wiggles = table['matter']['P11'] - table_now['matter']['P11']
    kaiser_cross = (bias_params[a]['b1'] + f * mu2) * (bias_params[b]['b1'] + f * mu2)
    # Damped wiggle spectrum plus undamped no-wiggle one, minus the one-loop damping P_EFT already contains
    pk_ir = (damping_ir * pk_eft + (1.0 - damping_ir) * pknow_eft
             + damping_ir * kaiser_cross * wiggles[:, None] * (k_resum[:, None]**2) * sigma2_tot)

    if is_kvec:
        # Wavevector input: Legendre multipoles of the table, interpolated at |k| and summed with L_ell(mu)
        k_table = table['matter']['k']
        poles = to_poles(pk_ir)  # (n_ells, nk_table)
        # vmap over ells; each pole has shape (nk_table,) -> interp to (N_flat,)
        poles_at_k = jax.vmap(lambda pole: jnp.interp(knorm.ravel(), k_table, pole))(poles)  # (n_ells, N_flat)
        pk_ir = sum(poles_at_k[ill].reshape(batch_shape) * get_legendre(ell)(mu_kvec)
                    for ill, ell in enumerate(ells))

    return pk_ir


def prepare_spectrum2_redshift_tracer_recon(k, pk_callable, pknow_callable, f, bias, smoothing=None, kind='post', mu=10,
                                            nq=128, nx=24, nphi=12, qmin=1e-5, qmax=10., b_fid=None, f_fid=None,
                                            kbao=1.0 / 105., batch_size=8, loops=('now',)):
    r"""Tables of the one-loop redshift-space SPT power spectrum of a tracer, pre- or post-reconstruction (RecSym).

    The loops are those of the tree-level kernels -- :func:`make_Zn` pre-recon, :func:`make_Zn_post` post-recon, the
    exact expansion of the shifted field (as Hikage, Koyama & Takahashi 2020, arXiv:1911.06461, for matter, and Zhang et
    al. 2025, arXiv:2503.20574, for the pre, post and cross spectra):

    .. math::

        P_{22}(\mathbf{k}) = 2 \int_q Z_2(\mathbf{q}, \mathbf{k} - \mathbf{q})^2 P(q) P(|\mathbf{k} - \mathbf{q}|),
        \qquad
        P_{13}(\mathbf{k}) = 6 Z_1(\mathbf{k}) P(k) \int_q Z_3(\mathbf{k}, \mathbf{q}, -\mathbf{q}) P(q),

    computed on the no-wiggle spectrum (``loops=('now',)``; add ``'lin'`` for the linear one), on a grid of :math:`k`
    and the :class:`ProjectToPoles` nodes ``mu`` of :math:`\mu \in [0, 1]`. They depend on ``b1``, ``b2``, ``bs``, ``f``
    and the smoothing only; the counterterms, stochastic term and Fingers-of-God are applied by
    :func:`spectrum2_redshift_tracer_recon`. The integral runs in a frame aligned with :math:`\mathbf{k}`,
    :math:`\mathbf{q} = q (x \hat k + \sqrt{1 - x^2} (\cos\phi\, e_1 + \sin\phi\, e_2))`, over absolute
    :math:`q \in [q_{\rm min}, q_{\rm max}]` (the same UV at every :math:`k`, which the renormalisation needs),
    :math:`\ln q` and :math:`x` Gauss-Legendre, :math:`\phi` midpoint; :math:`P_{22}` is symmetrised to
    :math:`|\mathbf{q}| < |\mathbf{k} - \mathbf{q}|`, which keeps the quadrature away from its integrable point
    :math:`\mathbf{q} = \mathbf{k}`.

    The loops are renormalised: the :math:`k \to 0` limit of :math:`P_{13} / (Z_1 P)` is a shift of :math:`b_1` set by
    the cutoff, and that of :math:`P_{22}` a constant (a stochastic term); both are extrapolated to :math:`k = 0` from
    :math:`k_0 = 2 \times 10^{-3}` and :math:`2 k_0` and subtracted (``renorm_*`` in the output).

    Parameters
    ----------
    k : array
        Wavenumbers of the table.
    pk_callable, pknow_callable : callable
        Linear power spectrum and its no-wiggle part.
    f : float
        Growth rate.
    bias : dict
        ``b1``, ``b2``, ``bs``.
    smoothing : callable, optional
        ``S(q)`` of the reconstruction (``kind='post'``).
    kind : {'post', 'pre', 'cross', 'cross_linear'}
        Which spectrum. ``'pre'`` is the same construction on the pre-recon kernels, the check against the matter loops;
        ``'cross'`` the pre x post one, :math:`P_{22} = 2 \int Z_2^{\rm pre} Z_2^{\rm post} P P`,
        :math:`P_{13} = 3 Z_1 P \int (Z_3^{\rm pre} + Z_3^{\rm post}) P`, whose pair displacement does not vanish at
        zero separation: the table then carries ``sigma0sq``, the broadband damping of
        :func:`spectrum2_redshift_tracer_recon`; ``'cross_linear'`` the cross with the post-recon field linear (its
        kernels of degree >= 2 vanish).
    mu : int, default=10
        :class:`ProjectToPoles` nodes in :math:`\mu`.
    nq, nx, nphi : int
        Loop quadrature nodes in :math:`\ln q`, :math:`x` and :math:`\phi`.
    qmin, qmax : float
        Loop integration range, absolute.
    b_fid, f_fid : float, optional
        The reconstruction's fiducial bias and growth rate (default the model's).
    kbao : float
        :math:`1 / r_{\rm BAO}` of the IR resummation.
    batch_size : int, default=8
        Wavevectors per compiled call.
    loops : tuple, default=('now',)
        Linear spectra the loops are computed on: ``'now'`` (no-wiggle) and / or ``'lin'``.

    Returns
    -------
    table : dict
        ``k``, ``mu``, ``pk``, ``pknow`` (on ``k``), ``f``, ``b1``, ``kind``, ``pk_callable``, ``pknow_callable``,
        ``sigma0sq``, ``sigma2``, ``sigma2_delta``, ``sigma2v``, and per loop spectrum ``name``: ``p22_<name>``,
        ``p13_<name>`` (shape ``(len(k), mu)``, renormalised) and ``renorm_<name>`` (the subtracted ``sn0`` and ``b1``
        shifts).
    """
    k = np.atleast_1d(np.asarray(k, dtype='f8'))
    to_poles = ProjectToPoles(mu=mu, ells=(0,))
    mus = np.asarray(to_poles.mu)
    # The tree kernels pre- and post-recon: they depend on b1, b2, bs and f only
    zbias = {name: bias[name] for name in ('b1', 'b2', 'bs') if name in bias}
    pre_kernels = {n: make_Zn(n, f=f, bias=zbias) for n in (2, 3)}
    if kind in ('post', 'cross', 'cross_linear'):
        post_kernels = {n: make_Zn_post(n, f=f, bias=zbias, smoothing=smoothing, b_fid=b_fid, f_fid=f_fid)
                        for n in (2, 3)}
    # Which kernels sit on the two legs of the loop
    if kind == 'pre':
        (Z2_a, Z3_a), (Z2_b, Z3_b) = (pre_kernels[2], pre_kernels[3]), (pre_kernels[2], pre_kernels[3])
    elif kind == 'post':
        (Z2_a, Z3_a), (Z2_b, Z3_b) = (post_kernels[2], post_kernels[3]), (post_kernels[2], post_kernels[3])
    elif kind == 'cross':
        (Z2_a, Z3_a), (Z2_b, Z3_b) = (pre_kernels[2], pre_kernels[3]), (post_kernels[2], post_kernels[3])
    elif kind == 'cross_linear':
        # the post-recon field linear in the initial one: its kernels of degree >= 2 vanish, P22 = 0, P13 the pre-recon
        # Z3 alone
        zero = lambda vs: 0.
        (Z2_a, Z3_a), (Z2_b, Z3_b) = (pre_kernels[2], pre_kernels[3]), (zero, zero)
    else:
        raise ValueError(f"kind must be 'pre', 'post', 'cross' or 'cross_linear', not {kind!r}")
    b1 = zbias.get('b1', 1.)
    # The loop nodes, in the frame of k: |q| absolute (Gauss-Legendre in ln q), x = cos(q, k) Gauss-Legendre, phi
    # midpoint
    log_q, log_q_weights = np.polynomial.legendre.leggauss(nq)
    log_q = 0.5 * (np.log(qmax) - np.log(qmin)) * log_q + 0.5 * (np.log(qmax) + np.log(qmin))
    log_q_weights = 0.5 * (np.log(qmax) - np.log(qmin)) * log_q_weights
    qnorms = np.exp(log_q)
    x, x_weights = np.polynomial.legendre.leggauss(nx)
    phi = 2. * np.pi * (np.arange(nphi) + 0.5) / nphi
    qnorm_grid, x_grid, phi_grid = np.meshgrid(qnorms, x, phi, indexing='ij')
    # d^3q / (2 pi)^3 = q^3 dln q dx dphi / (2 pi)^3
    measure = ((log_q_weights[:, None, None] * qnorms[:, None, None]**3) * x_weights[None, :, None]
               * (2. * np.pi / nphi)
               / (2. * np.pi)**3 * np.ones_like(qnorm_grid))
    nodes = [jnp.asarray(array.ravel()) for array in (qnorm_grid, x_grid, phi_grid, measure)]

    def one(kvec, pk):
        # P22 and P13 at one wavevector
        knorm = _norm(kvec)
        khat = kvec / knorm
        # orthonormal frame (khat, e1, e2)
        e1 = jnp.array([khat[2], 0., -khat[0]])
        e1 = e1 / _norm(e1)
        e2 = jnp.cross(khat, e1)
        node_qnorm, node_x, node_phi, node_measure = nodes
        sin_x = jnp.sqrt(jnp.clip(1. - node_x**2, 0., None))
        qvec = node_qnorm[:, None] * (node_x[:, None] * khat + sin_x[:, None] * (jnp.cos(node_phi)[:, None] * e1
                                                                                  + jnp.sin(node_phi)[:, None] * e2))
        kmq = kvec - qvec
        qnorm, kmq_norm = _norm(qvec), _norm(kmq)
        kvec_nodes = jnp.broadcast_to(kvec, qvec.shape)
        # P22: 2 x int Z2_a Z2_b P(q) P(|k - q|), symmetrised to |q| < |k - q| (hence the second factor 2)
        z2 = Z2_a([qvec, kmq]) * Z2_b([qvec, kmq])
        p22 = 2. * 2. * jnp.sum(node_measure * jnp.where(qnorm < kmq_norm, z2 * pk(qnorm) * pk(kmq_norm), 0.))
        # P13: 3 Z1 P(k) int (Z3_a + Z3_b)(k, q, -q) P(q)
        z3 = Z3_a([kvec_nodes, qvec, -qvec]) + Z3_b([kvec_nodes, qvec, -qvec])
        z1 = b1 + f * khat[2]**2
        p13 = 3. * z1 * pk(knorm) * jnp.sum(node_measure * z3 * pk(qnorm))
        return p22, p13

    # The loops are renormalised: the k -> 0 limit of P13 / (Z1 P) is a shift of b1 set by the cutoff (b2 F2(k, q) and
    # the tidal terms of Z3(k, q, -q), ~ sigma^2 P(k)), and that of P22 a constant -- the (b2 / 2)^2 int P^2 of a
    # stochastic term. Both belong to the renormalised b1 and sn0, as in `compute_bias_terms_1loop`, and are subtracted:
    # computed on the same nodes, extrapolated to k = 0 from k0 and 2 k0 (the limit goes as c0 + c2 k^2; k0 is kept well
    # above qmax / 1e4, where the dipole terms of Z3(k, q, -q) cancel as (q / k)^2 and round-off takes over). Matter
    # loops have neither.
    k0 = 2e-3
    k_all = np.concatenate([[k0, 2. * k0], k])
    kvecs = np.stack([k_all[:, None] * np.sqrt(1. - mus**2)[None, :], np.zeros((len(k_all), len(mus))),
                      k_all[:, None] * mus[None, :]], axis=-1).reshape(-1, 3)
    out = {}
    for name, pk in [(name, {'lin': pk_callable, 'now': pknow_callable}[name]) for name in loops]:
        compiled = jax.jit(jax.vmap(lambda kvec, _pk=pk: one(kvec, _pk)))
        p22, p13 = [], []
        for start in range(0, len(kvecs), batch_size):
            batch_p22, batch_p13 = compiled(jnp.asarray(kvecs[start:start + batch_size]))
            p22.append(np.asarray(batch_p22))
            p13.append(np.asarray(batch_p13))
        p22 = np.concatenate(p22).reshape(len(k_all), len(mus))
        p13 = np.concatenate(p13).reshape(len(k_all), len(mus))
        pk_all = np.asarray(pk(k_all))
        z1 = b1 + f * mus**2
        # P13 / (Z1 P) at k -> 0, per mu: the b1 shift (a mu dependence would be a velocity term, which does not
        # renormalise)
        ratio = p13[:2] / (z1[None, :] * pk_all[:2, None])
        # Richardson extrapolation of c0 + c2 k^2 from k0 and 2 k0
        shift = (4. * ratio[0] - ratio[1]) / 3.
        constant = (4. * p22[0] - p22[1]) / 3.
        out[f'p22_{name}'] = p22[2:] - constant[None, :]
        out[f'p13_{name}'] = p13[2:] - shift[None, :] * z1[None, :] * pk_all[2:, None]
        out[f'renorm_{name}'] = dict(sn0=constant, b1_shift=shift / 2., b1_shift_k0=ratio[0] / 2.,
                                     b1_shift_2k0=ratio[1] / 2.)
    # The removed displacement is (b1 + f mu^2) / (b_fid + f mu^2) S Psi, not S Psi, for an estimator at a fiducial
    # bias; the residual weight takes its mu average (b1 + f / 3) / (b_fid + f / 3)
    ratio = (b1 + f / 3.) / ((b1 if b_fid is None else b_fid) + (f if f_fid is None else f_fid) / 3.)
    post_weight = (lambda q: 1. - ratio * smoothing(q)) if kind in ('post', 'cross', 'cross_linear') else None
    weights = {'pre': (1., 1.), 'post': (post_weight, post_weight), 'cross': (1., post_weight),
               'cross_linear': (1., post_weight)}[kind]
    # IR resummation of the table's own field (the residual displacement (1 - S) Psi post-recon)
    sigma2, sigma2_delta = compute_sigma2ir_recon(pknow_callable, weights=weights, kbao=kbao)
    # The pre x post pair's relative displacement does not vanish at zero separation: (w_pre - w_post)^2 = (ratio S)^2
    # of the displacement variance, the broadband damping D_x of the cross, Sigma0^2 per axis
    sigma0sq = 0.
    if kind in ('cross', 'cross_linear'):
        from scipy import integrate
        qgrid = np.logspace(-4., 1., 4000)
        integrand = np.asarray(pknow_callable(qgrid)) * (ratio * np.asarray(smoothing(qgrid)))**2
        sigma0sq = float(integrate.simpson(integrand, x=qgrid) / (6. * np.pi**2))
    return dict(k=k, mu=mus, pk=np.asarray(pk_callable(k)), pknow=np.asarray(pknow_callable(k)), f=f, b1=b1, kind=kind,
                pk_callable=pk_callable, pknow_callable=pknow_callable, sigma0sq=sigma0sq,
                sigma2=float(sigma2), sigma2_delta=float(sigma2_delta), sigma2v=float(compute_sigma2v(pk_callable)),
                **out)


def spectrum2_redshift_tracer_recon(mu_or_kvec, table, bias_params, damping='lor', sigma0sq=None):
    r"""The one-loop power spectrum of :func:`prepare_spectrum2_redshift_tracer_recon`, IR-resummed, with counterterms
    :math:`(\alpha_0 + \alpha_2 \mu^2 + \alpha_4 \mu^4) k^2 P`, the stochastic ``sn0`` and the Fingers-of-God damping
    ``X_FoG`` (the conventions of :func:`spectrum2_redshift_tracer_eft`):

    .. math::

        P = W \left[Z_1^2 P_{\rm nw} + P_{22} + P_{13} + c(\mu) k^2 P_{\rm nw} + s_0\right]
            + W e^{-k^2 \Sigma^2(\mu)} (1 + k^2 \Sigma^2(\mu)) Z_1^2 P_{\rm w},

    the loops on the no-wiggle spectrum, :math:`P_{\rm w} = P_L - P_{\rm nw}`, :math:`\Sigma^2(\mu)` the damping of the
    table's own field (the residual displacement :math:`(1 - S)\Psi` post-recon). The smooth part is tabulated; the BAO
    part is evaluated exactly at every wavevector -- interpolating it from the table's multipoles (about five nodes per
    BAO period at k = 0.1) smooths the wiggles away. Only the one-loop correction of the wiggles themselves is left out.
    The counterterms act on the smooth part alone: on :math:`P_L` they multiply the wiggles too, and the broadband
    mismatch they absorb (GLAM LRG post-recon: :math:`\alpha_0 = -119`) then cancels the BAO at :math:`k \simeq 0.2`
    (:math:`-119 k^2 \simeq -Z_1^2`).

    A cross table (``kind='cross'``) takes ``bias_params = {'pre': ..., 'post': ...}``, a Fingers-of-God factor per leg,
    the stochastic term :math:`\sqrt{s_0^{\rm pre} s_0^{\rm post}}` of the same galaxies (their Poisson shot noise is
    the covariance's coincidences, or added to compare with a measurement), and its smooth part is damped by the pair's
    non-vanishing relative displacement, :math:`D_\times = e^{-k^2 \Sigma_0^2 (1 + f(2 + f)\mu^2) / 2}` (``sigma0sq``
    overrides the table's), with the first order :math:`(1 + k^2 \Sigma_0^2(\mu) / 2)` that the loops carry added back
    to the tree.

    Parameters
    ----------
    mu_or_kvec : None or array (..., 3)
        ``None`` for the table's :math:`(k, \mu)` grid, or wavevectors.
    table : dict
        From :func:`prepare_spectrum2_redshift_tracer_recon`.
    bias_params : dict
        ``alpha0``, ``alpha2``, ``alpha4``, ``sn0`` (optional, 0 if absent) and ``X_FoG``; or
        ``{'pre': ..., 'post': ...}`` per leg.
    damping : str, default='lor'
        Fingers-of-God form, see :func:`fog_damping`.
    sigma0sq : float, optional
        Overrides the table's cross damping :math:`\Sigma_0^2`.

    Returns
    -------
    power : array
        On the table's grid ``(len(k), len(mu))``, or the shape of ``mu_or_kvec[..., 0]``.
    """
    # One parameter set, or {'pre': ..., 'post': ...} per leg (a cross spectrum; an auto takes either)
    if isinstance(bias_params, dict) and all(isinstance(value, dict) for value in bias_params.values()):
        legs = list(bias_params.values())
        legs = legs + legs[-1:] * (2 - len(legs))
    else:
        legs = [bias_params, bias_params]
    cross = table['kind'] in ('cross', 'cross_linear')
    f, b1 = table['f'], table['b1']
    # Counterterms averaged over the legs, as spectrum2_redshift_tracer_eft. The stochastic term of a pre x post cross
    # is that of the same galaxies, shared: <eps_pre eps_post> = sqrt(sn0_pre sn0_post), damped by D_x with the rest of
    # the smooth part (without it the GLAM LRG cross P0 is 20-60% low at k = 0.08-0.18)
    alpha0, alpha2, alpha4 = (0.5 * (legs[0].get(name, 0.) + legs[1].get(name, 0.))
                              for name in ('alpha0', 'alpha2', 'alpha4'))
    if cross:
        product = legs[0].get('sn0', 0.) * legs[1].get('sn0', 0.)
        sn0 = jnp.sign(legs[0].get('sn0', 0.)) * jnp.sqrt(jnp.abs(product)) * (product > 0)
    else:
        sn0 = legs[0].get('sn0', 0.)
    sigma0sq = table['sigma0sq'] if sigma0sq is None else sigma0sq

    def fog(kmu):
        # Fingers-of-God factor, one per leg
        return fog_damping((kmu, legs[0]['X_FoG']), (kmu, legs[1]['X_FoG']), f=f, sigma2v=table['sigma2v'],
                           damping=damping)

    def broadband(knorm, mu):
        # D_x, and the first order of it that the loops already carry, -1/2 k^2 Sigma0^2(mu) Z1^2 P (added back)
        if not cross:
            return 1., 0.
        half_damping = 0.5 * sigma0sq * knorm**2 * (1. + f * (2. + f) * mu**2)
        return jnp.exp(-half_damping), half_damping

    def counterterm(mu2):
        return alpha0 + alpha2 * mu2 + alpha4 * mu2**2

    def wiggle(knorm, mu):
        # the BAO part, IR-resummed with the table's own displacement, evaluated exactly at (k, mu)
        mu2 = mu**2
        sigma2 = (1.0 + f * mu2 * (2.0 + f)) * table['sigma2'] + f**2 * mu2 * (mu2 - 1.0) * table['sigma2_delta']
        pk_wiggle = table['pk_callable'](knorm) - table['pknow_callable'](knorm)
        return fog(knorm * mu) * jnp.exp(-knorm**2 * sigma2) * (1. + knorm**2 * sigma2) * (b1 + f * mu2)**2 * pk_wiggle

    # The smooth part on the table's (k, mu) grid
    knorm, mu = jnp.asarray(table['k']), jnp.asarray(table['mu'])
    mu2 = mu[None, :]**2
    pknow = jnp.asarray(table['pknow'])[:, None]
    loops = jnp.asarray(table['p22_now']) + jnp.asarray(table['p13_now'])
    damping_cross, first_order = broadband(knorm[:, None], mu[None, :])
    smooth = fog(knorm[:, None] * mu[None, :]) * damping_cross * ((1. + first_order) * (b1 + f * mu2)**2 * pknow + loops
                                                                  + counterterm(mu2) * knorm[:, None]**2 * pknow + sn0)
    if mu_or_kvec is None:
        return smooth + wiggle(knorm[:, None], mu[None, :])
    # At wavevectors: the smooth part through its multipoles, interpolated in k; the wiggles exactly
    kvec = jnp.asarray(mu_or_kvec)
    kvec_norm = jnp.sqrt(jnp.sum(kvec**2, axis=-1))
    mu_kvec = jnp.where(kvec_norm > 0., kvec[..., 2] / kvec_norm, 0.)
    ells = list(range(0, 2 * len(table['mu']), 2))[:5]
    to_poles = ProjectToPoles(mu=len(table['mu']), ells=ells)
    poles = to_poles(smooth)
    pole_at_k = jax.vmap(lambda pole: jnp.interp(kvec_norm.ravel(), knorm, pole))(poles)
    smooth_k = sum(pole_at_k[ill].reshape(kvec_norm.shape) * get_legendre(ell)(mu_kvec) for ill, ell in enumerate(ells))
    return smooth_k + wiggle(kvec_norm, mu_kvec)


class ProjectToPoles:

    r"""Project a function of :math:`\mu` onto its Legendre multipoles.

    .. math::
        P_\ell(k) = (2\ell + 1) \int_0^1 d\mu\, P(k, \mu) \mathcal L_\ell(\mu),

    Gauss-Legendre on :math:`\mu \in [0, 1]`, which assumes :math:`P(k, -\mu) = P(k, \mu)` (even multipoles).

    Parameters
    ----------
    ells : tuple of int, default=(0, 2, 4)
        Multipoles.
    mu : int, default=8
        Number of :math:`\mu` nodes; the nodes are then the attribute ``mu``, shape ``(mu,)``, at which the function
        must be evaluated.
    """

    def __init__(self, ells=(0, 2, 4), mu=8):
        r"""See :class:`ProjectToPoles`."""
        self.ells = list(ells)
        # Gauss-Legendre nodes on mu in [0, 1]; weights (2 ell + 1) w_i L_ell(mu_i) per multipole
        integ = integration(a=0, b=1, size=mu)
        self.mu, weights = integ.x(), integ.w
        self.w = jnp.array([weights * (2 * ell + 1) * get_legendre(ell)(self.mu) for ell in self.ells])

    def __call__(self, f):
        r"""Project ``f``, evaluated at the nodes :attr:`mu` along its last axis.

        Parameters
        ----------
        f : array, shape (..., nmu)

        Returns
        -------
        poles : array, shape (len(ells), ...)
        """
        return jnp.sum(f * self.w[(slice(None),) + (None,) * (f.ndim - 1) + (slice(None),)], axis=-1)


class ProjectToSell:

    r"""Project a bispectrum onto Sugiyama multipoles :math:`B_{\ell_1\ell_2L}(k_1, k_2)`.

    .. math::
        B_{\ell_1\ell_2L}(k_1, k_2) = N_{\ell_1\ell_2L} H^2_{\ell_1\ell_2L} \int \frac{d\Omega_1}{4\pi}
        \frac{d\Omega_2}{4\pi}\, B(\mathbf k_1, \mathbf k_2)\, S_{\ell_1\ell_2L}(\hat k_1, \hat k_2, \hat z),

    :math:`N = (2\ell_1 + 1)(2\ell_2 + 1)(2L + 1)`,
    :math:`H = \begin{pmatrix}\ell_1 & \ell_2 & L\\ 0 & 0 & 0 \end{pmatrix}`, :math:`S` the coupling basis of
    :func:`jaxpower.utils.get_S` with the third direction the line of sight (arXiv:1908.06234 Eq. (34); the closure leg
    free).

    The integral runs over :math:`(\mu, x, \phi)`: :math:`\mu` the line-of-sight cosine of :math:`\hat k_1`,
    :math:`x = \hat k_1 \cdot \hat k_2` the triangle shape, :math:`\phi` the azimuth of :math:`\hat k_2` about
    :math:`\hat k_1`, each with ``size`` Gauss-Legendre nodes. Since the solid angle element is unchanged,
    :math:`d\Omega_2 = d\mu_2 d\phi_2 = dx\, d\phi`, this is the same measure and normalisation as parameterising
    :math:`\hat k_2` by its own line-of-sight angles -- but carrying :math:`x` as a direct integration variable resolves
    the :math:`1 / k_3` structure at the folded configuration :math:`\mathbf k_1 \simeq -\mathbf k_2` far better, and
    that is what limits convergence. Deriving :math:`x` from :math:`(\mu_1, \mu_2, \phi_2)` instead smears it over all
    three variables: at ``size=6`` that costs 10% on :math:`B_{000}` and 11% on :math:`B_{202}` by :math:`k = 0.2`. This
    is FOLPS's parameterisation (folps.py, ``Sugiyama_Bell``, ``precision=[Nphi, Nx, Nmu]``). The measure is normalised,
    :math:`d\mu/2\, dx/2\, d\phi/(2\pi)`, so that a constant bispectrum projects to itself in the :math:`(0, 0, 0)`
    multipole (the raw weights sum to :math:`8\pi`).

    Parameters
    ----------
    ells : sequence of (ell1, ell2, L), default=((0, 0, 0), (2, 0, 2))
        Multipoles.
    size : int, default=6
        Number of nodes per angle; ``size**3`` directions.

    Attributes
    ----------
    k1hat, k2hat : array, shape (size**3, 3)
        The directions at which the bispectrum must be evaluated, flattened in ``(mu, x, phi)`` order.
    w : array, shape (len(ells), size**3)
        Projection weights.
    """

    def __init__(self, ells=((0, 0, 0), (2, 0, 2)), size=6):
        r"""See :class:`ProjectToSell`."""
        self.ells = [tuple(ell) for ell in ells]
        # Integrate over (mu, x, phi): mu the line-of-sight cosine of k1hat, x = k1hat . k2hat the triangle shape, phi
        # the azimuth of k2hat about k1hat (FOLPS's parameterization; see the class docstring for why x is a direct
        # integration variable)
        integ = IntegralND(mu=integration(-1., 1., size=size),
                           x=integration(-1., 1., size=size),
                           phi=integration(0., 2. * np.pi, size=size))

        mu, x, phi = (grid.ravel() for grid in integ.x(['mu', 'x', 'phi'], sparse=False))
        zero, one = np.zeros_like(mu), np.ones_like(mu)
        sin_mu = np.sqrt(np.clip(1. - mu**2, 0., None))
        k1hat = np.stack([sin_mu, zero, mu], axis=-1)
        # Orthonormal frame about k1hat, the second vector perpendicular to the line of sight
        perp1 = np.stack([-mu, zero, sin_mu], axis=-1)
        perp2 = np.stack([zero, -one, zero], axis=-1)
        sin_x = np.sqrt(np.clip(1. - x**2, 0., None))
        k2hat = x[:, None] * k1hat + sin_x[:, None] * (np.cos(phi)[:, None] * perp1 + np.sin(phi)[:, None] * perp2)

        # Normalized angular measure dmu / 2 * dx / 2 * dphi / (2 pi), so that a constant
        # bispectrum projects to itself in the (0, 0, 0) multipole (raw integ.w sums to 8 pi)
        weights = integ.w.ravel() / (8. * np.pi)
        self.k1hat, self.k2hat = k1hat, k2hat
        # Measure times N_{l1 l2 L} = (2 l1 + 1)(2 l2 + 1)(2 L + 1), H^2_{l1 l2 L} and S_{l1 l2 L}(k1hat, k2hat, zhat)
        self.w = np.array([weights * ((2 * ell[0] + 1) * (2 * ell[1] + 1) * (2 * ell[2] + 1))
                           * wigner_3j(*ell, 0, 0, 0)**2 * get_S(ell, z3=True)(k1hat, k2hat) for ell in self.ells])

    def __call__(self, f):
        r"""Project ``f``, evaluated at the directions (:attr:`k1hat`, :attr:`k2hat`) along its last axis.

        Parameters
        ----------
        f : array, shape (..., size**3)

        Returns
        -------
        poles : array, shape (len(ells), ...)
        """
        return jnp.sum(f * self.w[(slice(None),) + (None,) * (f.ndim - 1) + (slice(None),)], axis=-1)



# Note: shot noise formula isn't correct for multitracer, but let's marginalize over it anyway...

def spectrum3_redshift_tracer(k1vec, k2vec, pk_callable, pknow_callable, f, bias_params, sigma2v=None, sigma2=None, sigma2_delta=None, damping='lor', fields=None, shotnoise=0.):
    r"""Tree-level redshift-space cross bispectrum :math:`B^{abc}(k_1, k_2, k_3)`, with :math:`k_3 = -k_1 - k_2`.

    The model is

    .. math::
        B = W_{\rm FoG} \Big[ 2 Z_2^c(k_1, k_2) Z_1^{a,\rm eft}(k_1) Z_1^{b,\rm eft}(k_2)
            P_{\rm IR}(k_1) P_{\rm IR}(k_2)
            + \text{cyc.} + \sum_i \big(b_1 B_\epsilon + P_\epsilon f \mu_i^2\big) Z_1^{\rm eft}(k_i) P_{\rm IR}(k_i)
            + (s + P_\epsilon)^2 - s^2 \Big],

    with the field of each :math:`Z_2` the one of the leg it does not take (``c`` for :math:`(k_1, k_2)`), and

    - :math:`Z_1^{\rm eft} = b_1 + f \mu^2 - (c_0 + c_1 \mu^2 + c_2 \mu^4) k^2`. The counterterms are FOLPS's
      (``folps.py``, ``Z1eft1/2/3``: same :math:`(c_1 \mu^2 + c_2 \mu^4) k^2` basis and sign), independent of the power
      spectrum counterterms ``alpha0``, ``alpha2``, ``alpha4``: P and B carry their own sets, as in FOLPS. ``c0`` is the
      isotropic counterterm :math:`-c_0 k^2` (Ivanov et al. 2021, arXiv:2110.10161, Eq. 3.10), optional, 0 if absent.
    - the second-order redshift-space kernel

      .. math::
          Z_2 = \frac{b_2}{2} + \frac{b_s}{2}\Big(x_{12}^2 - \frac{1}{3}\Big) + b_1 F_2 + f \mu_{12}^2 G_2
                + \frac{f k \mu_{12}}{2} \Big[\frac{\mu_1}{k_1}(b_1 + f \mu_2^2) + \frac{\mu_2}{k_2}(b_1 + f \mu_1^2)\Big]

      (Scoccimarro, Couchman & Frieman 1999), :math:`k \mu_{12} = k_1 \mu_1 + k_2 \mu_2`, :math:`\mu_{12}` that of
      :math:`k_1 + k_2`. A vanishing denominator (e.g. anti-parallel, equal-magnitude legs, :math:`k_1 + k_2 \to 0`, a
      valid folded configuration) drops the term rather than giving 0/0.
    - :math:`P_{\rm IR} = P_{\rm nw} + (P - P_{\rm nw}) e^{-k^2 \Sigma^2_{\rm tot}(\mu)}`,
      :math:`\Sigma^2_{\rm tot} = [1 + f \mu^2 (2 + f)] \Sigma^2 + f^2 \mu^2 (\mu^2 - 1) \delta\Sigma^2`.
    - :math:`W_{\rm FoG}` from :func:`fog_damping` on the three legs' :math:`(k_i \mu_i, X_{\rm FoG})`.

    **Stochastic sector.** :math:`B_\epsilon` (``snb0``) and :math:`P_\epsilon` (``sn0``) are FolpsD's ``Bshot`` and
    ``Pshot``, each carrying its own :math:`1/\bar n`. There is no third shot-noise amplitude: the bispectrum's
    discreteness is these two and nothing else, and the fully coincident partition (three legs on one object) is
    ``sn0**2``, the same parameter as the legs. In the vertex attached to a long mode, :math:`b_1 B_\epsilon` is the
    response of the stochasticity to the long-wavelength density and :math:`f \mu^2 P_\epsilon` the noise carried by the
    redshift-space mapping of the leg it sits on; the remaining long leg is an ordinary :math:`Z_1 P`, hence the
    :math:`Z_1^{\rm eft} P_{\rm IR}` factor.

    **Poisson limit.** At ``snb0 = sn0 = 1 / nbar`` the sector must be the exact discreteness expansion of a Poisson
    sample of the redshift-space field, :math:`\bar n^{-1} \sum_i Z_1^2(k_i) P(k_i) + \bar n^{-2}`. Since
    :math:`Z_1^2 = (b_1 + f \mu^2) Z_1`, each leg is :math:`(b_1 + f \mu_i^2) Z_1 P / \bar n`: the coefficient of
    :math:`f \mu^2` is :math:`P_\epsilon`, **not** :math:`2 P_\epsilon`. FolpsD's original ``2 Pshot f mu^2`` counted
    the redshift-space piece twice (notes, appendix "The bispectrum stochastic terms"); Ivanov et al. 2021 carry
    :math:`(1 + P_{\rm shot}) / \bar n` on it. The constant :math:`\bar n^{-2}` is the three-point self-contraction,
    which is why FolpsD writes it ``Pshot**2``. ``tests/test_pt_stochastic.py`` pins the identity.

    **Damping.** :math:`W_{\rm FoG}` multiplies the whole spectrum, stochastic legs and fully coincident partition
    included: two points at the same place have no relative displacement to be smeared, but they are still observed
    through the same line-of-sight velocity field. This is the one place the function deliberately differs from FolpsD,
    which keeps the stochastic sector outside, :math:`W (B_{12} + B_{23} + B_{31}) + \text{shot}`
    (``folps_bins_beta.py`` damps the three legs per leg and still leaves the constant undamped).

    Multitracer: the constant takes ``sn0`` of field ``a`` only; the shot-noise model is not correct for distinct
    tracers.

    References: Sugiyama et al. arXiv:1908.06234; notes recipe step 1 and appendix "The bispectrum stochastic terms".

    Parameters
    ----------
    k1vec, k2vec : array_like of shape (..., 3)
        Wavevectors of the first two legs, line of sight along the last axis' ``z`` component; the third closes the
        triangle.
    pk_callable : callable
        Linear power spectrum :math:`P(k)`.
    pknow_callable : callable
        No-wiggle linear power spectrum :math:`P_{\rm nw}(k)`.
    f : float
        Growth rate.
    bias_params : dict
        Mapping field -> dict of parameters with keys ``'b1', 'b2', 'bs', 'c1', 'c2', 'snb0', 'sn0', 'X_FoG'`` (all
        required here) and optionally ``'c0'``. With ``fields=None``, a flat dict of these parameters is also accepted,
        as a single tracer.
    sigma2v : float, optional
        Velocity dispersion of the FoG factor; default :func:`compute_sigma2v` of ``pk_callable``.
    sigma2, sigma2_delta : float, optional
        IR-resummation dampings :math:`\Sigma^2`, :math:`\delta\Sigma^2`; default (if either is ``None``)
        :func:`compute_sigma2ir` of ``pknow_callable``.
    damping : {'lor', 'exp', 'vdg'}, default='lor'
        FoG damping form, see :func:`fog_damping`.
    fields : tuple, optional
        Field identifiers ``(a, b, c)`` of the three legs, keys of ``bias_params``; default its keys in order, the last
        repeated.
    shotnoise : float, default=0.
        The Poisson level :math:`s` already subtracted from the measured bispectrum, when ``snb0`` and ``sn0`` are the
        excess above Poisson (a shot-noise-subtracted measurement fitted with the stochastic amplitudes centred on 0).
        The legs are linear in the amplitudes, so the excess carries over to them unchanged; the fully coincident
        partition is quadratic, and its excess is :math:`(s + P_\epsilon)^2 - s^2 = P_\epsilon^2 + 2 s P_\epsilon`, not
        :math:`P_\epsilon^2`. With the halo-model coincidence amplitudes, :math:`P_\epsilon = (A_1 - 1) s` gives
        :math:`(A_1^2 - 1) s^2 = (A_2 - 1) s^2`, of which :math:`P_\epsilon^2` is only :math:`(A_1 - 1)^2 s^2`. The
        default 0 is the total-level convention (``snb0 = sn0 = 1 / nbar`` at Poisson).

    Returns
    -------
    bispectrum : array of shape (...)
        :math:`B^{abc}(k_1, k_2, k_3)`, broadcast over the leading axes of ``k1vec``, ``k2vec``.
    """
    if fields is None:
        fields, bias_params = _format_bias_params(bias_params, nfields=3)
    else:
        fields = list(fields)
    a, b, c = fields

    # Default damping scales: sigma_v^2 of the linear spectrum, Sigma^2 and delta Sigma^2 of the no-wiggle one
    if sigma2v is None:
        sigma2v = compute_sigma2v(pk_callable)
    if sigma2 is None or sigma2_delta is None:
        sigma2, sigma2_delta = compute_sigma2ir(pknow_callable)

    def _Z1eft(field, k, mu):
        # Z_1^eft = b1 + f mu^2 - (c0 + c1 mu^2 + c2 mu^4) k^2: FOLPS's counterterms (folps.py, Z1eft1/2/3, same basis
        # and sign), independent of the power spectrum's alpha0, alpha2, alpha4; c0 the isotropic counterterm
        # (Ivanov et al. 2021, arXiv:2110.10161, Eq. 3.10), optional, 0 if absent
        params = bias_params[field]
        c1, c2 = params['c1'], params['c2']
        c0 = params.get('c0', 0.)
        return params['b1'] + f * mu**2 - (c0 + c1 * mu**2 + c2 * mu**4) * k**2

    def _Z2(field, ki, kj, xij, mui, muj):
        # Second-order redshift-space kernel Z_2(k_i, k_j) (Scoccimarro, Couchman & Frieman 1999); a vanishing
        # denominator (e.g. k_i + k_j -> 0, a valid folded configuration) drops the term rather than giving 0/0
        params = bias_params[field]
        b1, b2, bs = params['b1'], params['b2'], params['bs']
        # k mu_12 = k_i mu_i + k_j mu_j, the line-of-sight component of k_i + k_j
        kmu_ij = ki * mui + kj * muj
        # b2 / 2 + bs / 2 (x_ij^2 - 1/3)
        bias_terms = b2 / 2. + bs / 2. * (xij**2 - 1. / 3.)
        # f k mu_12 / 2 [mu_i / k_i (b1 + f mu_j^2) + mu_j / k_j (b1 + f mu_i^2)]
        velocity_terms = kmu_ij / 2. * (_safe_div(mui, ki) * f * (b1 + f * muj**2)
                                        + _safe_div(muj, kj) * f * (b1 + f * mui**2))
        F2_ij = 5. / 7. + xij / 2. * (_safe_div(ki, kj) + _safe_div(kj, ki)) + 2. / 7. * xij**2
        G2_ij = 3. / 7. + xij / 2. * (_safe_div(ki, kj) + _safe_div(kj, ki)) + 4. / 7. * xij**2
        # mu_12^2 of k_i + k_j
        mu_ij2 = _safe_div(kmu_ij**2, ki**2 + kj**2 + 2. * ki * kj * xij)
        return bias_terms + velocity_terms + b1 * F2_ij + f * mu_ij2 * G2_ij

    def _pk_ir(k, mu):
        # P_IR = P_nw + (P - P_nw) e^{-k^2 Sigma^2_tot(mu)}
        pk = pk_callable(k)
        pknw = pknow_callable(k)
        sigma2_tot = (1. + f * mu**2 * (2. + f)) * sigma2 + (f * mu)**2 * (mu**2 - 1.) * sigma2_delta
        return pknw + (pk - pknw) * jnp.exp(-sigma2_tot * k**2)

    # The three legs, k3 = -k1 - k2, their norms, line-of-sight cosines and mutual cosines
    k1vec = jnp.asarray(k1vec)
    k2vec = jnp.asarray(k2vec)
    k3vec = -k1vec - k2vec

    k1 = _norm(k1vec)
    k2 = _norm(k2vec)
    k3 = _norm(k3vec)

    mu1 = _mu(k1vec, k1)
    mu2 = _mu(k2vec, k2)
    mu3 = _mu(k3vec, k3)

    x12 = _safe_div(jnp.sum(k1vec * k2vec, axis=-1), k1 * k2)
    x23 = _safe_div(jnp.sum(k2vec * k3vec, axis=-1), k2 * k3)
    x31 = _safe_div(jnp.sum(k3vec * k1vec, axis=-1), k3 * k1)

    pkIR1 = _pk_ir(k1, mu1)
    pkIR2 = _pk_ir(k2, mu2)
    pkIR3 = _pk_ir(k3, mu3)

    Z1eft1 = _Z1eft(a, k1, mu1)
    Z1eft2 = _Z1eft(b, k2, mu2)
    Z1eft3 = _Z1eft(c, k3, mu3)

    # 2 Z_2 Z_1 Z_1 P P for each pair of legs, Z_2 taking the field of the third leg
    B12 = 2. * _Z2(c, k1, k2, x12, mu1, mu2) * Z1eft1 * pkIR1 * Z1eft2 * pkIR2
    B23 = 2. * _Z2(a, k2, k3, x23, mu2, mu3) * Z1eft2 * pkIR2 * Z1eft3 * pkIR3
    B31 = 2. * _Z2(b, k3, k1, x31, mu3, mu1) * Z1eft3 * pkIR3 * Z1eft1 * pkIR1

    # Fingers-of-God factor from the three legs' (k_i mu_i, X_FoG)
    X1, X2, X3 = [bias_params[field]['X_FoG'] for field in fields]
    W = fog_damping((k1 * mu1, X1), (k2 * mu2, X2), (k3 * mu3, X3), f=f, sigma2v=sigma2v, damping=damping)

    # Stochastic legs (b1 Bshot + Pshot f mu_i^2) Z1eft_i pkIR_i, FolpsD `folps/folps.py:3108` with one correction:
    # FolpsD writes `2 Pshot f_i mu_i^2`. At Poisson (Bshot = Pshot = 1/nbar) the sector must be the exact
    # discreteness expansion (1/nbar) sum_i Z1(k_i)^2 P(k_i) + 1/nbar^2, and Z1^2 = (b1 + f mu^2) Z1 gives the
    # coefficient 1: the 2 counts the redshift-space piece twice (tests/test_pt_stochastic.py pins the identity).
    # `snb0` is `Bshot` and `sn0` `Pshot`, each carrying its own 1 / nbar.
    def _shot_leg(field, k, mu, Z1eft, pkIR):
        params = bias_params[field]
        b1, snb0, sn0 = params['b1'], params['snb0'], params['sn0']
        return (b1 * snb0 + sn0 * f * mu**2) * Z1eft * pkIR

    legs = (_shot_leg(a, k1, mu1, Z1eft1, pkIR1) + _shot_leg(b, k2, mu2, Z1eft2, pkIR2)
            + _shot_leg(c, k3, mu3, Z1eft3, pkIR3))

    # The fully coincident partition (three legs on one object), the same parameter sn0 as the legs. With sn0 the total
    # shot level it is sn0**2. With sn0 the excess above a Poisson level s already subtracted from the data
    # (`shotnoise`), it is (s + sn0)**2 minus the s**2 the subtraction removed; shotnoise = 0 gives back sn0**2.
    sn0 = bias_params[a]['sn0']
    stochastic = legs + (shotnoise + sn0)**2 - shotnoise**2
    # The damping multiplies the whole spectrum, the stochastic legs and the fully coincident partition included (FolpsD
    # keeps the stochastic sector outside): two points at the same place have no relative displacement to be smeared,
    # but they are still observed through the same line-of-sight velocity field.
    return W * (B12 + B23 + B31 + stochastic)




# ======================================================================================
# Tree-level n-point spectra, n = 2 .. 6, from one labelled-tree construction
#
# This is what Sugiyama, Saito, Beutler & Seo (arXiv:1908.06234) Appendix A writes out term by
# term -- P (A3), B (A5), T (A6-A7), P5 (A8-A9), P6 (A11-A12). Rather than transcribe five lists
# of permutations, all five come out of one statement about labelled trees: at tree level the
# connected n-point spectrum is the sum over all labelled trees on n nodes, one node per external
# leg, each edge a linear propagator,
#
#     P_n(k_1 .. k_n) = sum_trees [prod_i (deg i)!] prod_i Z_{deg i}(..) prod_e P_L(|Q_e|)
#
# with, at node i and incident edge e, the argument -sum_{j in C} k_j where C is the component
# that edge detaches from i. The prod (deg i)! is the leg-pairing multiplicity.
#
# Two things this construction settles that the paper gets wrong, both checked rather than
# assumed: Eq. (A11) is missing a topology at n = 6 (the six labelled stars K_{1,5}, prefactor
# 5!, giving 6^4 = 1296 trees rather than 1290), and Eq. (A9)'s multiplicities at n = 5 are 40
# and 36 against Cayley's 60 and 60. ``paper=True`` reproduces the paper rather than the right
# answer.
#
# F_n and G_n come from the standard recursion, evaluated by dynamic programming over the 2^n
# subsets of the leg set rather than by summing n! orderings. Z_n comes from expanding
# (1 + delta) e^{i f k mu u} and reading off which legs go to the density factor and which to the
# velocity factors. These are the same kernels `spectrum3_redshift_tracer` above writes out by
# hand at n = 3, and they agree with it -- which is what `tests/test_pt.py::test_partition_bias`
# and `tests/test_cov3.py` pin.
# ======================================================================================

#: An edge momentum below this fraction of the largest external leg is treated as identically
#: zero. See the note in :func:`make_spectrum_redshift_tracer`; override for a convergence check.
_ZERO_EDGE = 1e-9


# --------------------------------------------------------------------------------------
# vector helpers. The guards return 0 where a magnitude vanishes; this is the convention
# `jaxpower.pt` uses and the limit the kernels take once the propagators are included.
# --------------------------------------------------------------------------------------

def _norm(v):
    r"""Euclidean norm :math:`|v|` over the last axis."""
    return jnp.sqrt(jnp.sum(v**2, axis=-1))


def _safe_div(num, den):
    r"""``num / den`` where ``den > 0``, 0 elsewhere (no nan, also under differentiation)."""
    return jnp.where(den > 0., num / jnp.where(den > 0., den, 1.), 0.)


def _mu(v, k=None):
    r"""Line-of-sight cosine :math:`\mu = v_z / |v|`, 0 where :math:`|v| = 0`; ``k`` is :math:`|v|` if already computed."""
    if k is None:
        k = _norm(v)
    return _safe_div(v[..., 2], k)


def _sigma2(v1, v2):
    r"""The second Galileon's angular kernel, :math:`\sigma^2(k_1, k_2) = (\hat k_1 \cdot \hat k_2)^2 - 1`.

    This is ``jaxpower.pt``'s ``angK``, with its guard convention: a vanishing magnitude gives :math:`-1`, not a nan.
    """
    return _safe_div(jnp.sum(v1 * v2, axis=-1), _norm(v1) * _norm(v2))**2 - 1.


# --------------------------------------------------------------------------------------
# F_n, G_n by dynamic programming over subsets
# --------------------------------------------------------------------------------------

def fg_tables(vs):
    r"""Symmetrised SPT kernels :math:`F_n^{(s)}`, :math:`G_n^{(s)}` on every subset of the legs ``vs``.

    The standard recursion (Goroff et al. 1986; Bernardeau et al. 2002) is evaluated by dynamic programming over the
    :math:`2^m` subsets of the leg set rather than by summing the :math:`n!` orderings:

    .. math::
        F^{(s)}_n(S) = \frac{1}{(2n + 3)(n - 1)} \sum_{\emptyset \neq A \subsetneq S}
            \frac{G^{(s)}_{|A|}(A)}{\binom{n}{|A|}}
            \Big[(2n + 1)\, \alpha(k_A, k_{S \setminus A}) F^{(s)}(S \setminus A)
                 + 2\, \beta(k_A, k_{S \setminus A}) G^{(s)}(S \setminus A)\Big],

    with :math:`n = |S|`, :math:`k_A` the sum of the legs in :math:`A`, and the same with :math:`(3, 2n)` in place of
    :math:`(2n + 1, 2)` for :math:`G`; :math:`F_1 = G_1 = 1`. The :math:`1/\binom{n}{|A|}` turns the unsymmetrised
    recursion into the symmetric kernel: of the :math:`n!` orderings, :math:`|A|! (n - |A|)!` give the same split.

    Parameters
    ----------
    vs : sequence of m arrays of shape (..., 3)
        The legs.

    Returns
    -------
    F, G, ksum : dict
        Keyed by bitmask over ``range(m)``: ``F[mask]`` is :math:`F^{(s)}_{|mask|}` evaluated on the legs in ``mask``
        (likewise ``G``; a float 1 for single legs, else an array of shape (...)), ``ksum[mask]`` their vector sum,
        shape (..., 3).
    """
    nlegs = len(vs)
    # Vector sum of the legs of every subset: the subset without its lowest leg, plus that leg
    ksum = {}
    for mask in range(1, 1 << nlegs):
        lowest = mask & -mask
        rest = mask ^ lowest
        ksum[mask] = vs[lowest.bit_length() - 1] if not rest else ksum[rest] + vs[lowest.bit_length() - 1]
    # F_1 = G_1 = 1
    F, G = {}, {}
    for leg in range(nlegs):
        F[1 << leg] = G[1 << leg] = 1.
    # Recursion on subsets S of increasing bitmask (every proper subset has a smaller bitmask)
    for mask in range(1, 1 << nlegs):
        n = bin(mask).count('1')
        if n < 2:
            continue
        F_sum = G_sum = 0.
        # Sum over the proper non-empty subsets A of S, in decreasing bitmask order
        sub = (mask - 1) & mask
        while sub:
            comp = mask ^ sub
            ksub, kcomp = ksum[sub], ksum[comp]
            ksub_kcomp = jnp.sum(ksub * kcomp, axis=-1)
            ksub2 = jnp.sum(ksub**2, axis=-1)
            # alpha(k_A, k_{S\A}) = 1 + k_A . k_{S\A} / k_A^2, 0-guarded at k_A = 0
            alpha = 1. + _safe_div(ksub_kcomp, ksub2)
            # beta(k_A, k_{S\A}) = (k_A . k_{S\A}) |k_A + k_{S\A}|^2 / (2 k_A^2 k_{S\A}^2), 0 where either vanishes
            beta = _safe_div(ksub_kcomp * jnp.sum((ksub + kcomp)**2, axis=-1), 2. * ksub2 * jnp.sum(kcomp**2, axis=-1))
            # G_|A|(A) / binomial(n, |A|) symmetrises the recursion
            weight = G[sub] / math.comb(n, bin(sub).count('1'))
            F_sum = F_sum + weight * ((2 * n + 1) * alpha * F[comp] + 2. * beta * G[comp])
            G_sum = G_sum + weight * (3. * alpha * F[comp] + 2 * n * beta * G[comp])
            sub = (sub - 1) & mask
        normalization = float((2 * n + 3) * (n - 1))
        F[mask], G[mask] = F_sum / normalization, G_sum / normalization
    return F, G, ksum


# --------------------------------------------------------------------------------------
# Z_n
# --------------------------------------------------------------------------------------

def _set_partitions(mask):
    r"""Every partition of the bits of ``mask`` into non-empty blocks, as tuples of block masks; ``[()]`` for ``mask =
    0``.

    The lowest bit either starts its own block or joins one of the blocks of a partition of the remaining bits.
    """
    if mask == 0:
        return [()]
    lowest = mask & -mask
    rest = mask ^ lowest
    out = []
    # `lowest` either starts its own block or joins one of the blocks of a partition of `rest`.
    for partition in _set_partitions(rest):
        out.append(partition + (lowest,))
        for iblock in range(len(partition)):
            out.append(partition[:iblock] + (partition[iblock] | lowest,) + partition[iblock + 1:])
    return out


class BiasModel(object):
    r"""The real-space density kernels :math:`K_a` entering :math:`Z_n` (see :func:`make_Zn`).

    :math:`K_1 = b_1`; :math:`K_2 = b_1 F_2 + b_2/2 + b_s/2\,(x^2 - 1/3)`; :math:`K_3` adds the second-order bias
    operators in the form ``jaxpower.pt`` carries them (Philcox's :math:`b_2 F_2 + 2 g_2\, \mathrm{angK}\, G_2` averaged
    over orderings, with :math:`g_2 = b_s/2` and :math:`b_2` shifted to :math:`b_2' = b_2 + 2 b_s/3`). The genuinely
    third-order operators (:math:`b_3`, :math:`g_3`, :math:`g_{21}`) are absent from this basis and are zero.

    Above third order the same second-order sector is carried in full -- both :math:`\delta^2` and the tidal
    :math:`\mathcal{G}_2`, so :math:`b_2` and :math:`b_s` reach :math:`K_4` and :math:`K_5` -- at no new parameter, see
    :meth:`__call__`. There is no knob for this. Truncating to :math:`K_a = b_1 F_a` above third order, which is what
    the paper does, is not a smaller model but an inconsistent one: it keeps the fitted :math:`b_2` and :math:`b_s`
    where the expansion happens to name them and throws them away where it does not. The two truncations also do not
    differ by a normalisation -- they pull generic and degenerate configurations in opposite directions, which is
    exactly what makes a configuration-dependent excess impossible to attribute when the truncation is a free choice.

    The paper's own model (Sugiyama et al. arXiv:1908.06234) is linear bias, :math:`b_2 = b_s = 0`, and then
    :math:`K_a = b_1 F_a` at every order regardless; :attr:`linear` short-circuits to that. The quadratic terms are here
    so the same construction can be validated against ``jaxpower.pt``'s tree bispectrum and trispectrum, which carry
    them.

    Parameters
    ----------
    b1, b2, bs : float or jax array, default=(1., 0., 0.)
        Linear, quadratic and tidal bias.
    """

    def __init__(self, b1=1., b2=0., bs=0.):
        r"""Store the bias parameters and decide :attr:`linear` once.

        The linear short cut is a python branch, so it is decided here. A jax tracer cannot be compared with a float at
        all -- which is what a fit differentiating through these kernels supplies -- so a traced bias takes the general
        branch, which reduces to the same expression when :math:`b_2 = b_s = 0`, at the cost of evaluating it.
        """
        self.b1, self.b2, self.bs = b1, b2, bs
        # Decided once, here (a python branch); a traced bias cannot be compared with a float and takes the general one
        try:
            self._linear = bool(float(b2) == 0.) and bool(float(bs) == 0.)
        except Exception:
            self._linear = False

    @property
    def linear(self):
        r"""Whether :math:`b_2 = b_s = 0` (known at construction, ``False`` for traced values), so that :math:`K_a = b_1
        F_a`.
        """
        return self._linear

    def __call__(self, mask, F, G, ksum, vs):
        r"""The symmetric density kernel :math:`K_a` on the legs in ``mask``, :math:`a = |\mathrm{mask}|`.

        :math:`K_0 = 1`, :math:`K_1 = b_1`; with :math:`b_2' = b_2 + 2 b_s/3`, :math:`g_2 = b_s/2`,

        .. math::
            K_2 = b_1 F_2 + b_2'/2 + g_2 (x_{12}^2 - 1), \qquad
            K_3 = b_1 F_3 + \frac{1}{3!} \sum_{\rm perms} \big[b_2' F_2(k_1, k_2)
                  + 2 g_2\, \sigma^2(k_1, k_2 + k_3)\, G_2(k_2, k_3)\big]

        (Philcox's :math:`K_3` for one ordering, averaged over the :math:`3!` orderings). From :math:`a = 4` on, a
        second-order operator is a product of exactly two fields, so it is one sum over the two-block partitions
        :math:`A | B` of the legs, symmetrised over the :math:`a!` orderings:

        .. math::
            K_a = b_1 F_a + \frac{1}{a!} \sum_{A | B} |A|!\, |B|!\, \big[b_2' F_{|A|}(A) F_{|B|}(B)
                  + 2 g_2\, \sigma^2(k_A, k_B)\, G_{|A|}(A) G_{|B|}(B)\big].

        The tidal term takes :math:`G`, not :math:`F`: :math:`g_2` is the coefficient of :math:`\mathcal{G}_2[\Phi_v]`,
        as Philcox's ``2 g2 angK Gn2`` in :math:`K_3` fixes it, with :math:`\Gamma_3` in the third-order block that is
        zero. Three blocks would need genuinely third-order operators this model does not have.
        ``tests/test_pt.py::test_partition_bias`` checks the partition sum against the explicit :math:`K_2` and
        :math:`K_3` (dropping the block factorials leaves the local part short by 2/3 at :math:`n = 3`; :math:`F` in
        place of :math:`G` leaves the tidal part wrong at :math:`n = 3`).

        Parameters
        ----------
        mask : int
            Bitmask of the legs entering the kernel.
        F, G, ksum : dict
            Tables of :func:`fg_tables` on ``vs``.
        vs : sequence of arrays of shape (..., 3)
            All legs of the enclosing :math:`Z_n`.

        Returns
        -------
        K : float or array of shape (...)
        """
        order = bin(mask).count('1')
        if order == 0:
            return 1.
        # Linear bias, b1 F_a
        out = self.b1 * F[mask]
        if order == 1 or self.linear:
            return out
        legs = [ileg for ileg in range(len(vs)) if mask >> ileg & 1]
        # b2' = b2 + 2 bs / 3, g2 = bs / 2
        b2p, g2 = self.b2 + 2. / 3. * self.bs, self.bs / 2.
        if order == 2:
            # K_2 = b1 F_2 + b2' / 2 + g2 (x12^2 - 1)
            ileg1, ileg2 = legs
            x12 = _safe_div(jnp.sum(vs[ileg1] * vs[ileg2], axis=-1), _norm(vs[ileg1]) * _norm(vs[ileg2]))
            return out + b2p / 2. + g2 * (x12**2 - 1.)
        if order == 3:
            # Philcox's K3 for one ordering, averaged over the 3! orderings. The genuinely
            # third-order bias operators (b3, g3, g21) are absent from this basis and are zero.
            acc = 0.
            for ordering in itertools.permutations(legs):
                mask12 = (1 << ordering[0]) | (1 << ordering[1])
                mask23 = (1 << ordering[1]) | (1 << ordering[2])
                acc = acc + b2p * F[mask12] + 2. * g2 * _sigma2(vs[ordering[0]], ksum[mask23]) * G[mask23]
            return out + acc / 6.
        # A second-order operator is a product of exactly two fields, so at every order it is
        # one sum over the two-block partitions of the legs -- the b2 and b_K^2 already in K_2
        # and K_3 reappear in K_4 and K_5 at no new parameter. Symmetrising over the a! orderings,
        #
        #     K_a |_2nd = (1 / a!) sum_{A|B} |A|! |B|!
        #                 [ b2' F_{|A|}(A) F_{|B|}(B)
        #                   + 2 g2 sigma^2(k_A, k_B) G_{|A|}(A) G_{|B|}(B) ]
        #
        # The tidal term takes G, not F: g2 here is the coefficient of G_2[Phi_v], as Philcox's
        # `2 g2 angK Gn2` in K_3 fixes it, with Gamma_3 in the third-order block that is zero.
        # Three blocks would need genuinely third-order operators this model does not have.
        # `tests/test_pt.py::test_partition_bias` checks all of it against the explicit K_2 and K_3 above.
        local = tidal = 0.
        for partition in _set_partitions(mask):
            if len(partition) != 2:
                continue
            block_a, block_b = partition
            weight = float(math.factorial(bin(block_a).count('1')) * math.factorial(bin(block_b).count('1')))
            local = local + weight * F[block_a] * F[block_b]
            tidal = tidal + weight * _sigma2(ksum[block_a], ksum[block_b]) * G[block_a] * G[block_b]
        return out + (b2p * local + 2. * g2 * tidal) / math.factorial(order)


def make_Zn(n, f=0., bias=None):
    r"""Return ``Z(vs)``, the symmetric tree-level redshift-space kernel :math:`Z_n` (Scoccimarro, Couchman & Frieman
    1999).

    Expanding :math:`(1 + \delta)\, e^{i f k \mu\, u}` and reading off which legs go to the density factor and which to
    the velocity factors gives, with :math:`k = \sum_i k_i` and the line of sight :math:`\hat z`,

    .. math::
        Z_n(k_1, \dots, k_n) = \sum_{D,\, \{V_1, \dots, V_m\}}
            \frac{|D|! \prod_j |V_j|!}{n!}\, K_{|D|}(D) \prod_{j=1}^{m}
            \Big[f k \mu\, \frac{k_{V_j, z}}{k_{V_j}^2}\, G_{|V_j|}(V_j)\Big],

    summed over the density subset :math:`D` (possibly empty, :math:`K_0 = 1`) and the unordered set partitions of the
    remaining legs into velocity blocks (:func:`_set_partitions`), :math:`k_V` the sum of the legs in :math:`V` and
    :math:`K_a` the density kernel of :class:`BiasModel`. At :math:`n = 2, 3` these are the kernels
    :func:`spectrum3_redshift_tracer` writes out by hand.

    Parameters
    ----------
    n : int
        Kernel order.
    f : float, default=0.
        Growth rate.
    bias : BiasModel or dict, optional
        Bias model, or keyword arguments of :class:`BiasModel`; default linear bias :math:`b_1 = 1`.

    Returns
    -------
    Z : callable
        ``Z(vs)`` with ``vs`` a sequence of ``n`` arrays of shape (..., 3), line of sight ``z``; returns an array of
        shape (...).
    """
    bias = bias if isinstance(bias, BiasModel) else BiasModel(**(bias or {}))
    full = (1 << n) - 1
    # Every (density subset D, velocity blocks V_1 .. V_m) split of the legs: D possibly empty, the rest partitioned
    # into blocks, sorted so that each unordered collection appears once
    parts = [(dens, tuple(sorted(blocks))) for dens in range(1 << n) for blocks in _set_partitions(full ^ dens)]
    nfact = float(math.factorial(n))

    def Z(vs):
        vs = list(vs)
        assert len(vs) == n
        F, G, ksum = fg_tables(vs)
        fkmu = f * ksum[full][..., 2]        # f k mu, with k the sum of the legs and mu = khat . zhat
        out = 0.
        for dens, vels in parts:
            # Multiplicity |D|! prod_j |V_j|! / n!
            multiplicity = math.factorial(bin(dens).count('1'))
            for block in vels:
                multiplicity *= math.factorial(bin(block).count('1'))
            # K_|D|(D) prod_j [f k mu k_{V_j,z} / k_{V_j}^2 G_|V_j|(V_j)]
            term = (multiplicity / nfact) * bias(dens, F, G, ksum, vs)
            for block in vels:
                term = term * _safe_div(ksum[block][..., 2], _norm(ksum[block])**2) * G[block]
                term = term * fkmu
            out = out + term
        return out

    return Z


def make_Zn_post(n, f=0., bias=None, smoothing=None, b_fid=None, f_fid=None, kernels=None):
    r"""Return ``Z(vs)``, the order-``n`` kernel of the RecSym post-reconstruction field, from the pre-recon kernels.

    Data and randoms both move by :math:`-R\Psi_s(x)`, read at their own positions, with
    :math:`\Psi_s(p) = i p S(p) \delta_g(p) / [p^2 (b + f \mu_p^2)]` estimated from the (nonlinear) galaxy field. The
    randoms cancel the uniform part, leaving exactly

    .. math::

        \delta_{\rm post}(k) = \int d^3x\, \delta_g(x)\, e^{-i k \cdot x}\, e^{i k \cdot R \Psi_s(x)}
        = \sum_m \frac{(-1)^m}{m!} \int \delta_g(p_0) \prod_{j=1}^m A(p_j) \delta_g(p_j),

    :math:`A(q) = (k \cdot R q) S(q) / [q^2 (b + f \mu_q^2)]` the shift a mode :math:`q` gives a post-recon mode of
    total momentum :math:`k`, with the estimator's fiducial :math:`b, f` in :math:`R = 1 + f \hat z \hat z` and in the
    division. With :math:`\delta_g = \sum Z_m \delta^m`, the order-:math:`n` kernel is a sum over the set partitions of
    the legs with one block :math:`B_0` for the density and the others each a shift factor, weight
    :math:`(-1)^m \prod_B |B|! / n!`:

    .. math::

        Z_n^{\rm post} = \sum_{\{B_0; B_1 .. B_m\}} (-1)^m \frac{\prod_B |B|!}{n!}
            Z_{|B_0|}(B_0) \prod_{j \geq 1} A(k_{B_j}) Z_{|B_j|}(B_j).

    :math:`m = 0` is the pre-recon :math:`Z_n`; the field is unchanged at first order. It is exact at every order, which
    is what keeps the soft advection terms cancelling between the trees of an n-point built on it.

    Parameters
    ----------
    n : int
        Kernel order.
    f : float
        Growth rate.
    bias : dict or BiasModel
        ``b1``, ``b2``, ``bs``.
    smoothing : callable
        :math:`S(q)` of the reconstruction.
    b_fid, f_fid : float, optional
        The estimator's fiducial bias and growth rate (default the model's).
    kernels : dict, optional
        ``{m: Z_m}`` of the field that is shifted, default the tracer's :func:`make_Zn` (``{1: 1}`` alone is the shift
        of a given field, the check against the exact functional).

    Returns
    -------
    Z : callable
        ``Z(vs)`` of the ``n`` legs ``vs`` (arrays ``(..., 3)``).
    """
    bias = bias if isinstance(bias, BiasModel) else BiasModel(**(bias or {}))
    b_fid = bias.b1 if b_fid is None else b_fid
    f_fid = f if f_fid is None else f_fid
    pre_kernels = kernels if kernels is not None else {m: make_Zn(m, f=f, bias=bias) for m in range(1, n + 1)}
    nfact = float(math.factorial(n))
    full = (1 << n) - 1

    def Z(vs):
        vs = list(vs)
        assert len(vs) == n
        # the total momentum k
        kvec = reduce(lambda x, y: x + y, vs)

        def legs(mask):
            return [vs[index] for index in range(n) if mask >> index & 1]

        scale = reduce(jnp.maximum, [_norm(v) for v in vs])
        pre_values = {}

        def pre_kernel(mask):
            # A density block of zero total momentum vanishes: the galaxy field is n / nbar - 1 with nbar measured, so
            # its quadratic operators are mean-subtracted, (delta^2 - sigma^2) -- without this, the block {q, -q}
            # carries b2 / 2 + (tidal constant), and with the external leg as its shift gives -b2 Z1^2 S(k)
            # sigma^2_Lambda P(k), whose S(k) - 1 ~ -k^2 R^2 / 2 part survives the renormalisation as a spurious +b2
            # sigma^2 R^2 k^2 / 2 (2300 k^2 on the GLAM LRG, 6 times the tree at k = 0.1). The same snapping as the
            # shift blocks'.
            if mask not in pre_values:
                order = bin(mask).count('1')
                value = pre_kernels[order](legs(mask)) if order in pre_kernels else 0.
                if order >= 2:
                    block_momentum = reduce(lambda x, y: x + y, legs(mask))
                    value = jnp.where(_norm(block_momentum) > _ZERO_EDGE * scale, value, 0.)
                pre_values[mask] = value
            return pre_values[mask]

        # A block of legs whose momenta cancel -- two internal edges summed in different orders, on a collapsed
        # configuration -- is left with a round-off residual q ~ 1e-17 k, and its shift factor goes as 1/q: 1e26 on a T
        # that is 1e11. The limit is zero (a box has no q = 0 mode), so it is snapped to zero exactly as the trees snap
        # a vanishing edge (`_ZERO_EDGE`).
        shift_values = {}

        def shift_factor(mask):
            if mask not in shift_values:
                block_momentum = reduce(lambda x, y: x + y, legs(mask))
                block_momentum = jnp.where((_norm(block_momentum) > _ZERO_EDGE * scale)[..., None], block_momentum, 0.)
                # A(q) = (k . R q) S(q) / [q^2 (b_fid + f_fid mu_q^2)], R = 1 + f_fid zhat zhat (RecSym)
                qsq = jnp.sum(block_momentum**2, axis=-1)
                k_dot_rq = jnp.sum(kvec * block_momentum, axis=-1) + f_fid * kvec[..., 2] * block_momentum[..., 2]
                linear_kernel = b_fid + f_fid * _safe_div(block_momentum[..., 2]**2, qsq)
                shift_values[mask] = _safe_div(k_dot_rq * smoothing(jnp.sqrt(qsq)), qsq * linear_kernel)
            return shift_values[mask]

        # Sum over set partitions: one density block, the others shift factors
        out = 0.
        for partition in _set_partitions(full):
            block_factorials = [math.factorial(bin(block).count('1')) for block in partition]
            weight = float(reduce(lambda x, y: x * y, block_factorials, 1)) / nfact
            for idensity, density_block in enumerate(partition):
                shift_blocks = partition[:idensity] + partition[idensity + 1:]
                term = (-1.)**len(shift_blocks) * weight * pre_kernel(density_block)
                for block in shift_blocks:
                    term = term * shift_factor(block) * pre_kernel(block)
                out = out + term
        return out

    return Z


# --------------------------------------------------------------------------------------
# labelled trees
# --------------------------------------------------------------------------------------

def labelled_trees(n):
    r"""All :math:`n^{n - 2}` (Cayley) labelled trees on ``range(n)``, as lists of ``n - 1`` edges ``(u, v)``, by Prufer
    decoding.
    """
    if n == 1:
        return [[]]
    if n == 2:
        return [[(0, 1)]]
    out = []
    # One tree per Prufer sequence of length n - 2
    for prufer in itertools.product(range(n), repeat=n - 2):
        # Degree of each node: 1 plus its number of occurrences in the sequence
        degree = [1] * n
        for node in prufer:
            degree[node] += 1
        leaves = [node for node in range(n) if degree[node] == 1]
        heapq.heapify(leaves)
        edges, remaining_degree = [], list(degree)
        # Join the smallest leaf to each entry of the sequence in turn
        for node in prufer:
            leaf = heapq.heappop(leaves)
            edges.append((leaf, node))
            remaining_degree[node] -= 1
            if remaining_degree[node] == 1:
                heapq.heappush(leaves, node)
        # The two remaining leaves make the last edge
        u, v = heapq.heappop(leaves), heapq.heappop(leaves)
        edges.append((u, v))
        out.append(edges)
    return out


def tree_classes(n):
    r"""Group the labelled trees on ``n`` nodes by shape (isomorphism class).

    One traced body per class then covers every labelling of that class, which is what keeps the :math:`n = 6` graph
    (1296 trees, 6 shapes) compilable.

    Parameters
    ----------
    n : int
        Number of nodes.

    Returns
    -------
    classes : list of (list, list)
        ``[(representative_edges, [sigma, ...]), ...]``, where ``sigma[i]`` is the external leg sitting at node ``i`` of
        the representative; the first ``sigma`` of each class is the identity.
    """
    reps, groups = [], []
    for edges in labelled_trees(n):
        placed = False
        # Look for a representative of which this tree is a relabelling
        for iclass, rep in enumerate(reps):
            rep_edges = {frozenset(edge) for edge in rep}
            for perm in itertools.permutations(range(n)):
                if {frozenset((perm[u], perm[v])) for (u, v) in edges} == rep_edges:
                    # Node perm[u] of the representative carries leg u
                    sigma = [0] * n
                    for u in range(n):
                        sigma[perm[u]] = u
                    groups[iclass].append(sigma)
                    placed = True
                    break
            if placed:
                break
        if not placed:
            # A new shape, this tree its representative with the identity labelling
            reps.append(edges)
            groups.append([list(range(n))])
    return list(zip(reps, groups))


# --------------------------------------------------------------------------------------
# the n-point spectra
# --------------------------------------------------------------------------------------

def make_spectrum_redshift_tracer(n, pk_callable, f=0., bias=None, sigma2v=None,
                                  damping='lor', paper=False, jit=True, vertex_damping=0., vertex_k2=0.):
    r"""Return ``P(*legs)``, the connected tree-level redshift-space :math:`n`-point spectrum.

    At tree level the connected :math:`n`-point is the sum over all labelled trees on :math:`n` nodes, one node per
    external leg, each edge a linear propagator,

    .. math::
        P_n(k_1, \dots, k_n) = W_{\rm FoG} \sum_{\rm trees} \Big[\prod_i (\deg i)!\Big]
            \prod_i Z_{\deg i}\big(\{\sigma_{ie} Q_e\}_{e \ni i}\big) \prod_e P_L(|Q_e|),

    where the argument of node :math:`i` on its incident edge :math:`e` is :math:`-\sum_{j \in C} k_j`, :math:`C` the
    component that edge detaches from :math:`i` (the arguments of node :math:`i` thus sum to :math:`k_i`). The product
    of :math:`(\deg i)!` is the leg-pairing multiplicity. This is what Sugiyama et al. (arXiv:1908.06234) Appendix A
    writes term by term -- P (A3), B (A5), T (A6-A7), P5 (A8-A9), P6 (A11-A12) -- from one statement. :math:`Z_m` comes
    from :func:`make_Zn`, the trees from :func:`labelled_trees` grouped by :func:`tree_classes`: one jitted body per
    shape, ``jax.lax.scan`` over its labellings.

    The construction settles two errors of the paper (notes, Sec. "Three published equations that need correcting"): Eq.
    (A11) is missing a topology at :math:`n = 6`, the six labelled stars :math:`K_{1,5}` with prefactor :math:`5!`,
    giving :math:`6^4 = 1296` trees rather than 1290; and Eq. (A9)'s multiplicities at :math:`n = 5` are 40 and 36
    against Cayley's 60 and 60 (the topologies are right). ``paper=True`` reproduces the paper's term list rather than
    the complete one: at :math:`n = 6` it drops the six stars. It changes nothing at :math:`n \leq 5`, where Cayley's
    counts are used either way.

    **Fingers of God.** ``X_FoG`` and ``damping`` mean what they mean in :func:`spectrum2_redshift_tracer` and
    :func:`spectrum3_redshift_tracer`: one factor :math:`W_{\rm FoG}` (:func:`fog_damping`) over the whole
    :math:`n`-point, from every leg's line-of-sight component, the closing one included. ``X_FoG = 0`` gives
    :math:`W = 1` exactly.

    **Vertex model.** ``vertex_damping`` (:math:`\sigma`, Mpc/h) and ``vertex_k2`` (:math:`a`, (Mpc/h)^2) dress every
    nonlinear vertex (notes Eq. (182)),

    .. math::
        Z_m \to Z_m\, e^{-(m - 1) \sigma^2 \lambda^2 / 2} (1 + a K^2)^{m - 1}, \qquad m \geq 2,

    with :math:`K` the vertex's output wavevector (the sum of its arguments) and :math:`\lambda` its line-of-sight
    component: an effective model of the shell-crossing (Fingers-of-God) suppression acting per vertex, and of the loop
    corrections the tree misses, for the connected 4- to 6-points of the covariance. They multiply :math:`W_{\rm FoG}`,
    they do not replace it. Both are calibrated on the data's own soft modes, not fitted to P and B (which do not
    constrain them). :math:`Z_1` is never dressed; at :math:`\sigma = a = 0` both factors are exactly 1 and the tree is
    reproduced bit for bit (``tests/test_pt_vertex.py``).

    **Vanishing internal momenta.** An internal line whose momentum vanishes identically -- the edge separating the two
    closed triangles of a Cov[B, B] configuration, or the :math:`(k, -k)` pair of a Cov[P, B] one -- is snapped to zero
    when :math:`|Q_e|` falls below ``_ZERO_EDGE`` (module constant, 1e-9; override for a convergence check) times the
    largest external leg. Summing the legs in a different order leaves a round-off residual of order :math:`10^{-16} k`,
    and the vertex kernels at each end diverge as :math:`1/q`, so the residual is amplified by
    :math:`(k/q)^2 \sim 10^{32}`: measured, the tree P6 on two closed triangles came out 1e38 instead of 1e22, with the
    three shape classes that can carry such an edge cancelling against each other at that scale. The physical value is
    zero -- a periodic box has no :math:`k = 0` mode, so :math:`P_L(0) = 0` -- and the limit is clean, because a subtree
    whose external momenta sum to zero has soft coefficient :math:`(k_A \cdot q)/q^2 = 0`. The cut is far below any
    configuration with weight: the angular measure near a genuine degeneracy goes as :math:`q^2`.

    Parameters
    ----------
    n : int
        Order of the spectrum, 2 to 6.
    pk_callable : callable
        Linear power spectrum :math:`P_L(k)`, evaluated on arrays of shape (...); must give 0 at :math:`k = 0`.
    f : float, default=0.
        Growth rate.
    bias : dict or BiasModel, optional
        A dict: ``b1``, ``b2``, ``bs`` go to :class:`BiasModel`, ``X_FoG`` (default 0) to the FoG factor, other keys are
        ignored. A :class:`BiasModel`: no FoG factor (``X_FoG = 0``). ``None``: :math:`b_1 = 1`, no FoG factor.
    sigma2v : float, optional
        Velocity dispersion of the FoG factor; default :func:`compute_sigma2v` of ``pk_callable``.
    damping : {'lor', 'exp', 'vdg'}, default='lor'
        FoG damping form, see :func:`fog_damping`.
    paper : bool, default=False
        Reproduce Sugiyama et al.'s term list (no :math:`K_{1,5}` stars at :math:`n = 6`).
    jit : bool, default=True
        ``jax.jit`` the tree sum.
    vertex_damping : float, default=0.
        :math:`\sigma` of the vertex model, Mpc/h.
    vertex_k2 : float, default=0.
        :math:`a` of the vertex model, (Mpc/h)^2.

    Returns
    -------
    P : callable
        ``P(*legs)`` takes the ``n - 1`` independent legs, arrays broadcastable to a common shape (..., 3); the last leg
        closes the sum, :math:`k_n = -\sum_{i<n} k_i`. This is the convention of :func:`spectrum3_redshift_tracer`,
        which takes two wavevectors for the bispectrum: a connected :math:`n`-point lives on :math:`\sum_i k_i = 0`, so
        the closing leg is not an independent argument, and passing it would invite the two to disagree. Returns an
        array of shape (...). Attributes: ``P.ntree``, the number of labelled trees summed (:math:`n^{n-2}`, 1290 at
        :math:`n = 6` with ``paper=True``); ``P.nclass``, the number of tree shapes; ``P.shapes``, a list of
        ``(degree_sequence, prod_i (deg i)!, number_of_labelled_trees)`` per shape, degrees sorted in decreasing order.
        A list, not a dict: at :math:`n = 6` two distinct shapes share the degree sequence (3, 2, 2, 1, 1, 1) -- the
        paper's T322111a and T322111b -- and a dict would merge them.
    """
    # `X_FoG` and `damping` mean here exactly what they mean in `spectrum2_redshift_tracer` and
    # `spectrum3_redshift_tracer`: one Fingers-of-God factor over the whole n-point, built from
    # every leg's line-of-sight component including the closing one. A dict bias carries X_FoG (default 0); a
    # BiasModel or None carries none. `X_FoG = 0` gives `W = 1` exactly.
    X_FoG = bias.get('X_FoG', 0.) if isinstance(bias, dict) else 0.
    if isinstance(bias, dict):
        bias = BiasModel(**{name: value for name, value in bias.items()
                            if name in ('b1', 'b2', 'bs')})
    elif not isinstance(bias, BiasModel):
        bias = BiasModel(**(bias or {}))
    if sigma2v is None:
        sigma2v = compute_sigma2v(pk_callable)

    def dressed_kernel(m):
        # Z_m times exp(-(m - 1) sigma^2 lambda^2 / 2) (1 + a K^2)^(m - 1) (notes Eq. (182)), K the vertex's output
        # momentum (the sum of the incoming ones) and lambda its line-of-sight component. Z_1 is never dressed; at
        # sigma = a = 0 both factors are exactly 1, so the tree is reproduced bit for bit.
        Zm = make_Zn(m, f=f, bias=bias)
        if m == 1:
            return Zm

        def Z(vs):
            K = functools.reduce(operator.add, vs)
            damping_factor = jnp.exp(-0.5 * (m - 1) * vertex_damping**2 * K[..., 2]**2)
            k2_factor = (1. + vertex_k2 * jnp.sum(K**2, axis=-1))**(m - 1)
            return Zm(vs) * damping_factor * k2_factor

        return Z

    # Vertex kernel per node degree
    Z = {m: dressed_kernel(m) for m in range(1, n)}

    # Tree shapes: representative edges, labellings, node degrees and leg-pairing multiplicity prod_i (deg i)!
    shapes = []
    for edges, sigmas in tree_classes(n):
        degrees = [0] * n
        for (u, v) in edges:
            degrees[u] += 1
            degrees[v] += 1
        # paper=True: Sugiyama et al.'s term list, without the stars K_{1,5} (a node of degree n - 1) at n = 6
        if paper and n >= 6 and not max(degrees) < n - 1:
            continue
        multiplicity = reduce(lambda x, y: x * y, [math.factorial(degree) for degree in degrees], 1)
        shapes.append((edges, sigmas, degrees, multiplicity))

    def make_body(edges, degrees, multiplicity):
        # For each edge, the sorted nodes on the side of its second end once it is removed: the component C it detaches
        components = []
        for iedge_dropped, (_, start) in enumerate(edges):
            adjacency = {node: [] for node in range(n)}
            for iedge, (u, v) in enumerate(edges):
                if iedge == iedge_dropped:
                    continue
                adjacency[u].append(v)
                adjacency[v].append(u)
            seen, stack = {start}, [start]
            while stack:
                node = stack.pop()
                for neighbour in adjacency[node]:
                    if neighbour not in seen:
                        seen.add(neighbour)
                        stack.append(neighbour)
            components.append(sorted(seen))
        # Edges incident on each node, with the sign of the edge momentum seen from the node (-1 at the first end)
        incidence = [[(iedge, -1. if node == u else 1.) for iedge, (u, v) in enumerate(edges) if node in (u, v)]
                     for node in range(n)]
        multiplicity = float(multiplicity)

        def body(node_legs):
            # Edge momenta Q_e, the sum of the legs of the component the edge detaches
            Q = [reduce(lambda x, y: x + y, [node_legs[node] for node in component]) for component in components]
            # An internal line whose momentum vanishes IDENTICALLY -- the edge separating the two
            # closed triangles of a Cov[B, B] configuration, or the (k, -k) pair of a Cov[P, B]
            # one -- must be snapped to zero. Summing the legs in a different order leaves a
            # round-off residual of order 1e-16 k, and the vertex kernels at each end diverge as
            # 1/q, so that residual is amplified by (k/q)^2 ~ 1e32: measured, the tree P6 on two
            # closed triangles came out 1e38 instead of 1e22, with the three shape classes that
            # can carry such an edge cancelling against each other at that absurd scale. The
            # physical value is zero -- a periodic box has no k = 0 mode, so P_lin(0) = 0 -- and
            # the limit is clean, because a subtree whose external momenta sum to zero has soft
            # coefficient (k_A . q)/q^2 = 0. The cut is far below any configuration with weight:
            # the angular measure near a genuine degeneracy goes as q^2.
            scale = reduce(jnp.maximum, [_norm(leg) for leg in node_legs])
            Q = [jnp.where((_norm(q) > _ZERO_EDGE * scale)[..., None], q, 0.) for q in Q]
            # prod_i (deg i)! prod_i Z_{deg i}(signed incident edge momenta) prod_e P_L(|Q_e|)
            term = multiplicity
            for node in range(n):
                arguments = [sign * Q[iedge] for (iedge, sign) in incidence[node]]
                term = term * Z[degrees[node]](arguments)
            for q in Q:
                term = term * pk_callable(_norm(q))
            return term

        return body

    tables = [(make_body(edges, degrees, multiplicity), np.asarray(sigmas, dtype=np.int32))
              for edges, sigmas, degrees, multiplicity in shapes]
    ntree = sum(len(sigmas) for _, sigmas, _, _ in shapes)

    def tree_sum(stacked):
        # Sum over the shapes, and over the labellings of each (node i carries leg sigma[i])
        out = 0.
        for body, sigmas in tables:
            if len(sigmas) == 1:
                out = out + body([stacked[ileg] for ileg in sigmas[0]])
                continue

            def step(carry, row, _body=body):
                return carry + _body([jnp.take(stacked, row[node], axis=0) for node in range(n)]), None

            acc, _ = jax.lax.scan(step, jnp.zeros(stacked.shape[1:-1]), jnp.asarray(sigmas))
            out = out + acc
        return out

    tree_sum = jax.jit(tree_sum) if jit else tree_sum

    def P(*legs):
        """The ``n - 1`` independent legs; the last closes the sum.

        This is the convention of :func:`spectrum3_redshift_tracer` above, which takes two wavevectors for the
        bispectrum: a connected n-point lives on ``sum k_i = 0``, so the closing leg is not an independent argument and
        passing it would invite the two to disagree.
        """
        assert len(legs) == n - 1, f'the connected {n}-point takes its {n - 1} independent legs'
        # The closing leg, minus the sum of the others
        legs = [jnp.asarray(leg) for leg in legs]
        legs = legs + [-reduce(lambda x, y: x + y, legs)]
        stacked = jnp.stack(jnp.broadcast_arrays(*legs))
        # `broadcast_arrays` has already put every leg at a common shape, so the line-of-sight
        # components below are contiguous -- the strided views that bit the batched quadrature on
        # GPU cannot arise here.
        W = fog_damping(*[(leg[..., 2], X_FoG) for leg in stacked], f=f, sigma2v=sigma2v,
                        damping=damping)
        return W * tree_sum(stacked)

    P.ntree = ntree
    P.nclass = len(shapes)
    # A list, not a dict: two distinct shapes share the degree sequence (3, 2, 2, 1, 1, 1) at
    # n = 6 -- the paper's T322111a and T322111b -- and a dict would silently merge them.
    P.shapes = [(tuple(sorted(degrees, reverse=True)), int(multiplicity), len(sigmas))
                for _, sigmas, degrees, multiplicity in shapes]
    return P


def make_spectra_redshift_tracer(pk_callable, f=0., bias=None, nmax=6, paper=False, jit=True):
    r"""The tree-level spectra ``{2: P, 3: B, 4: T, 5: P5, 6: P6}`` up to ``nmax``, sharing one bias model.

    Each entry is :func:`make_spectrum_redshift_tracer` with ``f``, ``bias``, ``paper`` and ``jit`` passed through; the
    other arguments (``sigma2v``, ``damping``, ``vertex_damping``, ``vertex_k2``) keep their defaults.

    Parameters
    ----------
    pk_callable : callable
        Linear power spectrum :math:`P_L(k)`.
    f : float, default=0.
        Growth rate.
    bias : dict or BiasModel, optional
        As in :func:`make_spectrum_redshift_tracer`.
    nmax : int, default=6
        Highest order.
    paper : bool, default=False
        Reproduce Sugiyama et al.'s term list at :math:`n = 6`.
    jit : bool, default=True
        ``jax.jit`` each tree sum.

    Returns
    -------
    spectra : dict
        Order :math:`n` -> callable of the :math:`n - 1` independent legs.
    """
    return {n: make_spectrum_redshift_tracer(n, pk_callable, f=f, bias=bias, paper=paper, jit=jit)
            for n in range(2, nmax + 1)}


