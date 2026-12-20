r"""
Exact window matrices of template deprojection: the radial integral constraint (RIC) of shuffled randoms, the angular mode removal (AMR)
of imaging weights fitted on the catalog (linear regression, or a calibrated harmonic response such as SYSNet), and any integral
constraint of the same form, including the global one removed through :math:`\alpha` (the last template), for the power spectrum on the
sphere with the local line of sight. The field is :math:`W \delta`, that of the plain window convolution: :math:`\Delta P` is all the
integral constraints.

The selection of each region :math:`b` is separable, :math:`W_b(\mathbf{x}) = g_b(r) \Theta_b(\hat{\mathbf{x}})`, :math:`\int d^2\hat{x}\, \Theta_b = 1`.
A *removed field* is a sum of templates :math:`a`,

.. math::

    \delta^{\rm t}(\mathbf{x}) = \sum_a g_a(r) \Theta_a(\hat{\mathbf{x}})\, \delta^{\rm t}_a(r),
    \qquad \delta^{\rm t}_a(r) = \int ds\, \Lambda_a(r, s)\, \bar{\delta}_{U_a}(s),
    \qquad \bar{\delta}_{U_a}(s) = \int d^2\hat{x}\, U_a(\hat{\mathbf{x}})\, \delta(s \hat{\mathbf{x}}),

with :math:`\Theta_a` the template's angular window (possibly signed), :math:`U_a` its mean window and :math:`\Lambda_a` its radial response:
diagonal (shell means), dense, or of rank one (:math:`\Lambda(r, s) = \alpha(r) \lambda(s)`: a regression coefficient over a redshift bin,
a cap mean). The cross power spectrum multipoles of two fields (line of sight on the first one) are

.. math::

    P_\ell^{XY}(k) = \frac{4\pi (2\ell + 1)}{\mathcal{N}} \sum_{L, L'} i^{L' - L} h^\ell_{LL'} \int dr\, dr'\, r^2 r'^2 j_L(kr) j_{L'}(kr') S^{XY}_{L'}(r, r'),

where, for the field :math:`\sum_b W_b \delta` and a removed field,
:math:`S_{L'}(r, r') = \sum_{b, a} g_b(r) g_a(r') \int ds\, K^{ba}_{L'}(r, s) \Lambda_a(r', s)`,
:math:`K^{ba}_{L'} = \xi^{\phi\psi}` for :math:`\phi = \Theta_b \sum_{M'} \Theta_{a, L'M'} Y_{L'M'}`, :math:`\psi = U_a`; for two removed fields,
:math:`S_{L'}(r, r') = \sum_{a, a'} (2L' + 1) C^{\Theta_a \Theta_{a'}}_{L'} g_a(r) g_{a'}(r') [\Lambda_a \xi^{U_a U_{a'}} \Lambda_{a'}^T](r, r')`.
The shell kernels :math:`\xi^{\phi\psi}(r, s) = \int d\theta \sin\theta\, \Pi^{\phi\psi}(\theta)\, \xi(r, s, \theta)`
are one angular integral weighted by the pair-count function :math:`\Pi^{\phi\psi}(\theta) = 2\pi \sum_l (2l + 1) C^{\phi\psi}_l \mathcal{L}_l(\cos\theta)`,
:math:`\xi(r, s, \theta)` the theory correlation function, plane parallel for each pair. All terms are linear in the theory multipoles
:math:`P_{\ell'}(q)`: one evaluation per theory band. A white shot noise :math:`N` adds :math:`N \delta_D(r - s) / r^2 \int \phi \psi` to the kernels.

Randoms that copy the data (e.g. shuffled randoms, which take their redshifts) carry the removed field themselves: their window exceeds that
of the selection by the correlation of the copied templates. The window matrix of this excess is subtracted from theirs
(:func:`compute_smooth2_ic_window_excess`; for the bispectrum, :func:`compute_smooth3_ic_window_excess`, the pair excess acting as the
removal kernel of each leg).

Regions of the survey and templates are both :class:`Template`: a HEALPix map of the sky pattern (from the randoms) times a radial
profile on distance shells (shared by all, the model's), plus, for templates, the sky area over which their amplitude is measured and
how it follows the data. Footprints and mean windows are normalized to :math:`\int \Theta = 1`, the pixel window deconvolved; products
and cross-spectra of maps take each map from a different random subset, so that no random pairs with itself. healpy is used for the maps
(harmonic transforms, cls); everything else is JAX.

Nomenclature. Everything that depends on the density is a :math:`\delta`; the rest is geometry, fixed by the randoms and the pipeline.

- Density and fields: :math:`\delta(\mathbf{x})` the density contrast (Gaussian, theory correlation function :math:`\xi`, power spectrum
  :math:`P`); :math:`\delta^{\rm f} = W \delta` the field without any removal (the plain window convolution);
  :math:`\bar{\delta}_W = \int d^3x\, W \delta / \int d^3x\, W` its survey mean (removed through :math:`\alpha`); :math:`\delta^{\rm t}` the
  removed field, :math:`\delta^{\rm obs} = \delta^{\rm f} - \delta^{\rm t}`; :math:`\delta^{\rm t}_a(r)` the amplitude of template :math:`a`;
  :math:`\bar{\delta}_U(s)` the mean of :math:`\delta` over the mean window :math:`U` in shell :math:`s`; :math:`\bar{\delta}^{\rm t}` the
  survey mean of the removed field, removed through :math:`\alpha`; :math:`d_R(\hat{x}) = \sum_s \lambda_R(s)\, \delta(s \hat{x})` the
  density projected over a redshift bin, :math:`d_{R, LM}` its harmonic coefficients; :math:`\epsilon_R` the weight pattern of calibrated
  weights (data weighted by :math:`1 - \epsilon_R`), :math:`\epsilon^\perp_R` its part independent of the density.
- Selection: :math:`b` a survey region, :math:`W_b = g_b \Theta_b`, :math:`W = \sum_b W_b`; :math:`g(r)` a radial profile
  (:attr:`Template.radial`, :math:`g \int r^2 dr` the weighted counts per shell of ``redges``); :math:`\Theta(\hat{\mathbf{x}})` a sky map
  (:attr:`Template.angular`, :math:`\int \Theta = 1` if non-negative); :math:`\mathcal{N}` the normalization (``norm``).
- Templates: :math:`a` a template, :math:`W_a = g_a \Theta_a` its pattern; :math:`U_a` its mean window (:attr:`Template.mean`);
  :math:`\Lambda_a(r, s)` its response (:attr:`Template.response`), from the shell means :math:`s` to the template shells :math:`r`: diagonal
  :math:`f(r)`, dense, or rank one :math:`\alpha(r) \lambda(s)`, with :math:`\lambda(s)` the radial weights (fraction of the data of shell
  :math:`s` in the single amplitude) and :math:`\alpha(r)` the profile; harmonic templates (calibrated weights of region :math:`R`): the
  templates :math:`a = (R, L, M)` of window :math:`W_R Y_{LM}`, mean window :math:`Y^\star_{LM}` and response :math:`\kappa_R(L) \lambda_R(s)`,
  :math:`\delta^{\rm t}_a = \kappa_R(L)\, d_{R, LM}`, with :math:`\kappa_R(L)` the removed fraction of degree :math:`L` and :math:`\lambda_R`
  the radial weights; :math:`C^{\perp\perp}_{R, L}` the angular power of :math:`\epsilon^\perp_R`.
- Degrees and functions: :math:`\ell, \ell'` the multipoles of the measured and of the theory power spectra; :math:`L, L'` angular degrees on
  the sky (:math:`L'` that of a pair of points, :math:`L` that of a removed mode); :math:`l` the degree of a map spectrum;
  :math:`\mathcal{L}_l` the Legendre polynomials, :math:`Y_{LM}` the spherical harmonics, :math:`f_{LM} = \int d^2\hat{x}\, f\, Y^\star_{LM}` the harmonic
  coefficients of a map :math:`f` (:math:`\sum_M f_{LM} Y_{LM}` its degree-:math:`L` part); :math:`j_L` the spherical Bessel functions.
- Geometric factors: :math:`C^{\phi\psi}_l` the cross angular power of maps :math:`\phi`, :math:`\psi`; :math:`\Pi^{\phi\psi}(\theta)` their
  pair-count function; :math:`\xi^{\phi\psi}(r, s)` the shell kernel (pairs of :math:`\phi` at :math:`r`, :math:`\psi` at :math:`s`);
  :math:`K^{ba}_{L'}` the field x template kernel; :math:`M^{bR}_{L'L}` the mode-coupling matrix of two footprints;
  :math:`N^{Ra}_{L'L}` the harmonic x regular coupling; :math:`C^{\delta\delta}_L(r, s)` the theory angular power between shells.
- Spectra: :math:`S^{XY}_{L'}(r, r')` the angular kernel of the cross spectrum of fields :math:`X`, :math:`Y` (line of sight on
  :math:`X`); :math:`P^{XY}_\ell`, :math:`X, Y \in \{{\rm f}, {\rm t}\}`; :math:`\Delta P = -P^{\rm ft} - P^{\rm tf} + P^{\rm tt}`.
- In the code: ``IC2Model.removed['t']`` (regular templates and, with ``gic``, the :math:`\alpha` template, :func:`gic_templates`
  :math:`W (\bar{\delta}_W - \bar{\delta}^{\rm t})`), ``['h']`` (harmonic templates); ``IC2Model.pairs`` keyed by pairs of these and ``'f'``
  (the field).

Bispectrum (:func:`compute_smooth3_ic_window`, Sec. V G of the notes). At first order in the removed field, on one leg at a time,
:math:`\Delta B = W^{BB} B^{\rm th} + (W^{BP} + \bar{n}^{-1} W^{BN}) P^{\rm th}` with :math:`W^{BB} = W^{\rm geo} D^{BB} + C^{BB}` and
likewise for BP and BN (Eq. 154). The :math:`D` act on the theory before the geometry window :math:`W^{\rm geo}` (Eq. 141):

- :math:`D^{BB}` (Eqs. 143-144) replaces each leg :math:`\mathbf{k}_i` of the triangle by the modes :math:`\mathbf{q}` the templates draw on,
  weighted by the removal kernel :math:`\tau(k, \mu; q, \mu')` (Eq. 145), from the window matrix of :math:`-P^{\rm ft}` (Eq. 142), i.e.
  :func:`compute_smooth2_ic_window` with output multipoles :math:`\ell \leq 8`, which :func:`compute_smooth3_ic_window` computes from the
  :class:`IC2Model` on the grid of :func:`get_smooth3_ic_kernel`. :math:`\mathbf{q}` is taken in the plane of
  :math:`\mathbf{k}_i` and the line of sight, :math:`\tau` being averaged over azimuths. The kernel only depends on the geometry and the
  templates, so :math:`D^{BB}` is a theory-independent matrix on the theory's Sugiyama multipoles on the :math:`(k_1', k_2')` grid
  of the geometry window. The two other legs absorb the change of the triangle, half each: one of them, :math:`\mathbf{k}_j`, is kept and
  the last one closes the triangle. The new triangle is read as the pair of :math:`\mathbf{q}` and :math:`\mathbf{k}_j`. The small removed
  leg is then a grid magnitude, and the window's six multipoles nearly suffice (read as the pair of :math:`\mathbf{k}_j` and
  :math:`-(\mathbf{q} + \mathbf{k}_j)`, the squeezed triangle sits in the opening angle, and the multipoles converge very slowly).
- :math:`D^{BP}` (Eqs. 148-149) is the Gaussian four-point term of weights :math:`1 + \eta` that follow the density:
  :math:`P^\eta = \tau^\eta \ast P^{\rm th}` (Eq. 147) on one leg times :math:`P^{\rm th}` on the other two. Examples are FKP weights from each
  catalog's own :math:`n(z)` (RIC; :func:`fkp_modulation_templates`, :func:`compute_smooth2_modulation_window`), or
  :math:`P^\eta = -P^{\rm ft} + P^{\rm tt}` (Eq. 161) for imaging weights.
- :math:`D^{BN}` (Eq. 150), the shot noise of the removal, is the :math:`D^{BP}` form with :math:`P^\eta \to -N`, :math:`N` the shot noise of
  :math:`P^{\rm ft}`.

The composition with :math:`W^{\rm geo}` treats the window and the removal as separable, which holds for the binned legs but not for the
closure (third, unbinned) leg at the window scale, reached by the nearly antipodal pairs of close shells. One rule for every term: the
closure leg carrying the removal (or :math:`P^\eta`, :math:`-N`) is composed for :math:`k_3 \geq q_{\rm split}`, and below replaced by its
exact term, computed with the window :math:`W^2` on the field and the normalization :math:`\int W^3` (the subscript :math:`W^2`):
:math:`C^{BB}` from :math:`\tau_{W^2}` (Eq. 152, :func:`compute_smooth3_closure_window`, ``closure_kernel``), :math:`C^{BP}` and :math:`C^{BN}`
from :math:`P^\eta_{W^2}` and :math:`-N_{W^2}` (Eq. 153, ``closure_modulation``, ``closure_shotnoise``, the same function). Any bins, diagonal or not: the exact
terms vanish for shells further apart than :math:`q_{\rm split}`. Terms with the removed field on two or three legs are neglected (< 2% in
the forward tests). A cut of the window-scale modes applied to the catalogs (e.g. the angular modes of the projected density,
:func:`ellcut_templates`) is a removed field like the others. A fixed data / randoms mismatch (weights that do not restore the counts in the
mocks) is a defect of the catalogs, not modelled here.

In the Scoccimarro basis, the same function applies the same :math:`D` to the multipoles :math:`B_L(k_1, k_2, k_3)`. All three legs are
binned, so that there is no closure leg and no exact term :math:`C`. Any replaced leg is compensated by the two others, half each, which keeps
the symmetry of :math:`B_0` in its three legs.

Angular power spectrum (:func:`compute_angular2_ic_window`). The angular map of the catalog is the same field and removed field summed along
the line of sight, so the same :class:`IC2Model` gives the change of the pseudo-:math:`C_\ell`. In projection every template is of rank one,
with the radial weights :math:`w_a = (V g_a)^T \Lambda_a` (:func:`projected_weights`), and the theory enters through the cross angular
power :math:`C_l(w, w')` of two projections in place of the angular integral of :math:`\xi(r, s, \theta)`. The theory is one reference
spectrum (e.g. :math:`C^{gg}_\ell` or :math:`C^{\kappa g}_\ell`) times a ratio for each pair of projections (:func:`limber_angular_spectrum`).

References to desi-gqc-notes give the equation number in the compiled notes (``ms.pdf`` of 2026-11-18) and its label. Sec. V
(``sections/ric_model.tex``) covers the RIC and the general formalism:

- the removed field, Eq. 122 [eq:ric_template];
- :math:`\Delta P`, Eq. 126 [eq:ric_cross_auto];
- the multipoles, Eq. 130 [eq:ric_poles];
- the leg spectra, Eqs. 132-133 [eq:ric_field_removed, eq:ric_removed_removed];
- the window matrix, Eq. 138 [eq:ric_window_matrix]; the removal kernel from it, Eq. 145 [eq:ric_tau_matrix];
- the bispectrum, Eqs. 141-149 [eq:ric_bispectrum_window, eq:ric_tau_kernel, eq:bispectrum_rem, eq:ric_bispectrum_rem,
  eq:ric_eta_kernel, eq:bispectrum_eta, eq:ric_bispectrum_eta]; the shot noise of the removal, Eq. 150 [eq:ric_bispectrum_shotnoise];
  the closure leg, Eqs. 152-154 [eq:ric_closure_removal, eq:collapsed_multipoles, eq:ric_bispectrum_full].

Sec. VI (``sections/amr_model.tex``) covers the imaging weights: Eq. 157 [eq:amr_regression], Eqs. 159-160 [eq:amr_template]; for
SYSNet (Sec. VI D), Eq. 162 [eq:amr_sysnet_template] and Eq. 166 [eq:amr_sysnet]. If the notes change, the labels stay valid and the
numbers may shift.
"""

import time
import functools
import logging
from dataclasses import dataclass

import numpy as np
import jax
from jax import numpy as jnp

from .mesh3 import _get_scoccimarro_theory_basis, _get_scoccimarro_theory_projection, _get_scoccimarro_basis_weights
from .types import WindowMatrix, Mesh2SpectrumPole, Mesh2SpectrumPoles, ObservableLeaf, ObservableTree
from .mesh import __format_meshes
from .utils import BesselIntegral, get_S, get_Ylm_all, wigner_3j, get_peak_memory, matrix_linear_interp


logger = logging.getLogger('IC')


# Special functions at all orders up to L ~ 800 (lax.scan recurrences; utils.get_legendre_recurrence and utils.get_spherical_jn_all unroll
# the recurrence per order, which is impractical there)


@functools.cache
def _ring_legendre(nside: int, lmax: int) -> jax.Array:
    r"""
    Return the normalized associated Legendre functions :math:`\lambda_{lm}(\theta)` at the colatitudes of the rings of a HEALPix map, as
    a JAX array ``(lmax + 1, nrings, lmax + 1)`` indexed (m, ring, l). All pixels of a ring share the same colatitude :math:`\theta`, and
    there are :math:`n_{\rm rings} = 4 n_{\rm side} - 1` rings. They follow the convention of healpy, :math:`Y_{lm} = \lambda_{lm}(\theta)
    e^{im\phi}`, with the Condon-Shortley phase. The entries with :math:`m > l` are zero. The table is cached per ``(nside, lmax)``, and it
    takes 4.8 GB for nside 256 and lmax 767. It requires JAX in 64-bit mode.
    """
    if not jax.config.jax_enable_x64: raise ValueError('_ring_legendre requires jax_enable_x64')
    import healpy as hp
    cos_theta, sin_theta = hp.ringinfo(nside, np.arange(1, 4 * nside))[2:4]  # the colatitudes of the rings, from the north pole
    m = np.arange(lmax + 1)
    # lambda_mm = (-1)^m sqrt((2m + 1) / 4 pi prod_{k <= m} (2k - 1) / 2k) sin^m theta, computed in logarithm (it underflows to zero near the
    # poles at large m, where it is negligible)
    log_norm = 0.5 * (np.log((2 * m + 1) / (4. * np.pi)) + np.concatenate([[0.], np.cumsum(np.log((2 * m[1:] - 1) / (2. * m[1:])))]))
    with np.errstate(divide='ignore'):
        diagonal = (-1.) ** m[None, :] * np.exp(log_norm[None, :] + m[None, :] * np.log(sin_theta)[:, None])  # (nrings, m)
    x, diagonal, m = jnp.asarray(cos_theta)[:, None], jnp.asarray(diagonal), jnp.arange(lmax + 1.)

    def step(carry, ell):
        # the recurrence in l for all orders m and rings at once, from lambda_{l-1, m} (previous1) and lambda_{l-2, m} (previous2)
        previous1, previous2 = carry
        below = m < ell - 1.  # lambda_lm = sqrt((4l^2 - 1) / (l^2 - m^2)) [x lambda_{l-1,m} - sqrt(((l-1)^2 - m^2) / (4(l-1)^2 - 1)) lambda_{l-2,m}]
        first = jnp.sqrt((4. * ell**2 - 1.) / jnp.where(below, ell**2 - m**2, 1.))
        second = jnp.sqrt(jnp.where(below, (ell - 1.)**2 - m**2, 0.) / jnp.maximum(4. * (ell - 1.)**2 - 1., 1.))
        current = jnp.where(below, first * (x * previous1 - second * previous2), 0.)
        current = jnp.where(m == ell - 1., x * jnp.sqrt(2. * ell + 1.) * previous1, current)  # lambda_{m+1, m} = x sqrt(2m + 3) lambda_mm
        current = jnp.where(m == ell, diagonal, current)
        return (current, previous1), current

    zeros = jnp.zeros((cos_theta.size, lmax + 1))
    table = jax.lax.scan(step, (zeros, zeros), jnp.arange(lmax + 1.))[1]  # (l, ring, m)
    table = jnp.transpose(table, (2, 1, 0))  # (m, ring, l): one matrix per order m
    return table


def _combine_maps(coefficients: np.ndarray, arrays: list, factors: list=None, block: int=32768) -> np.ndarray:
    r"""
    Return ``nout`` linear combinations of ``n`` input maps. Input map :math:`a = 0, \ldots, n - 1` is :math:`m_a` (``arrays[a]``), and
    it is multiplied by the factor :math:`f_a` (``factors[a]``). Output map :math:`p = 0, \ldots, n_{\rm out} - 1` is

    .. math::

        \mathrm{out}_p = \sum_{a=0}^{n-1} c_{pa} f_a m_a,

    with the coefficients :math:`c_{pa}` (``coefficients[p, a]``). For instance, the probes of :func:`sketch_templates` are the
    combinations of the template maps with random signs. The combinations are computed as one matrix product per block of pixels, so
    that each input map is read once and each output pixel written once. The naive sum ``out += c[:, a] * m_a`` instead reads and writes
    the whole output once per input map, which made the probes of 168 templates 7 times slower.

    Parameters
    ----------
    coefficients : array (nout, n)
        The coefficients :math:`c_{pa}`: row :math:`p` gives the weights of the input maps in output map :math:`p`.
    arrays : list of n arrays
        The input maps :math:`m_a`. They share one shape ``(..., npix)`` up to broadcasting, for instance real maps with one row per random
        subset, or harmonic coefficients.
    factors : list of n, optional
        The factors :math:`f_a`, one per input map. Each one broadcasts to the shape of its map without the last axis, plus an axis of
        length 1 (for instance one factor per random subset, ``(nsplit, 1)``). The default is 1.
    block : int, default=32768
        Number of pixels per product. Each product stacks ``n x ... x block`` numbers.

    Returns
    -------
    out : array (nout, ..., npix)
    """
    coefficients = np.asarray(coefficients)
    shape = np.broadcast_shapes(*{np.shape(arr) for arr in arrays})
    if factors is None: factors = [1.] * len(arrays)
    dtype = np.result_type(coefficients.dtype, *{np.asarray(arr).dtype for arr in arrays}, *{np.asarray(factor).dtype for factor in factors})
    out = np.empty((coefficients.shape[0],) + shape, dtype=dtype)
    for start in range(0, shape[-1], block):
        pixels = slice(start, min(start + block, shape[-1]))
        stack = np.stack([np.broadcast_to(np.asarray(arr)[..., pixels] * factor, shape[:-1] + (pixels.stop - start,)) for arr, factor in zip(arrays, factors)])
        out[..., pixels] = np.tensordot(coefficients, stack, axes=1)
    return out


def _theta_grid(lmax_pairs: int, rmax: float, qmax: float, margin: int=64, method: str='gauss') -> tuple:
    r"""
    Return the angular separations of the integrals over pairs of points on the sky, and their quadrature weights.

    With ``method='gauss'``, the separations are the Gauss-Legendre nodes in :math:`\cos\theta`. The pair-count functions are sums of
    Legendre polynomials of degree at most ``lmax_pairs``, the degree of the maps (:math:`3 n_{\rm side} - 1`). The theory correlation
    function between two shells has angular degrees up to :math:`q_{\rm max} r_{\rm max}`, for a power spectrum that vanishes above
    :math:`q_{\rm max}`. :math:`N` nodes therefore integrate their product exactly when :math:`2N - 1 \geq` ``lmax_pairs``
    :math:`+ q_{\rm max} r_{\rm max}`. ``margin`` more nodes absorb the wide-angle line of sight (the bisector) and the linear
    interpolation of the tabulated correlation function. This makes ~1000 nodes for :math:`n_{\rm side} = 256`, :math:`q_{\rm max} = 0.3`
    and :math:`r_{\rm max} = 3800` Mpc/h.

    Parameters
    ----------
    lmax_pairs : int
        Largest degree of the pair-count functions.
    rmax : float
        Largest distance.
    qmax : float
        Largest theory wavenumber integrated exactly.
    margin : int, default=64
        Number of nodes added to the exact number.
    method : str, default='gauss'
        Quadrature rule. Only 'gauss' is implemented.

    Returns
    -------
    theta : array (N,)
        Separations, increasing, in :math:`(0, \pi)`.
    weights : array (N,)
        Quadrature weights of :math:`d\theta \sin\theta = d\cos\theta`.
    """
    if method != 'gauss': raise ValueError(f'unknown method {method}')
    n = int(np.ceil((lmax_pairs + qmax * rmax + 1) / 2.)) + margin
    x, w = np.polynomial.legendre.leggauss(n)  # x = cos(theta) increases, so theta decreases
    return np.arccos(x)[::-1], w[::-1]


def _legendre_matrix(lmax: int, x) -> jax.Array:
    r"""Legendre polynomials :math:`\mathcal{L}_0 .. \mathcal{L}_{lmax}` at ``x``, ``(lmax + 1, x.size)`` (upward recurrence)."""
    x = jnp.asarray(x, dtype='f8')
    p0, p1 = jnp.ones_like(x), x
    if lmax == 0: return p0[None]
    if lmax == 1: return jnp.stack([p0, p1])

    def step(carry, l):
        pm1, p = carry
        pn = ((2 * l + 1) * x * p - l * pm1) / (l + 1)  # Bonnet: (l + 1) L_{l+1} = (2l + 1) x L_l - l L_{l-1}
        return (p, pn), pn

    _, ps = jax.lax.scan(step, (p0, p1), jnp.arange(1, lmax, dtype='f8'))
    return jnp.concatenate([p0[None], p1[None], ps], axis=0)


def _spherical_jn_all(lmax: int, x) -> jax.Array:
    r"""
    Spherical Bessel functions :math:`j_0 .. j_{lmax}` at all ``x > 0``, ``(lmax + 1, x.size)``. Upwards in :math:`l`, the recurrence
    :math:`j_{l+1} = (2l + 1) / x\, j_l - j_{l-1}` is unstable for :math:`l > x`; downwards it is stable. Run downwards on the ratios
    :math:`r_l = j_l / j_{l-1}`, which never overflow, from :math:`l \gg \max(lmax, x)` where :math:`r_l \simeq 0`; then
    :math:`j_l = j_0 r_1 \cdots r_l`, anchored on the exact :math:`j_0` or :math:`j_1`, whichever is farther from a zero.
    """
    xmax = float(np.max(np.asarray(x)))
    x = jnp.asarray(x, dtype='f8')
    lmax1 = max(lmax, 1)
    lstart = int(max(lmax1, xmax)) + 50 + int(2. * np.sqrt(max(lmax1, xmax)))  # far enough above that the start value does not matter

    def step(r, l):  # r_l = x / (2l + 1 - x r_{l+1}), from j_{l-1} + j_{l+1} = (2l + 1) / x j_l divided by j_l
        r = x / (2 * l + 1 - x * r)
        return r, r

    _, ratios = jax.lax.scan(step, jnp.zeros_like(x), jnp.arange(lstart, 0, -1, dtype='f8'))  # r_lstart, ..., r_1
    ratios = ratios[::-1][:lmax1]  # r_1, ..., r_lmax1
    j0, j1 = jnp.sinc(x / np.pi), (jnp.sin(x) / x - jnp.cos(x)) / x
    j0 = jnp.where(jnp.abs(j0) >= jnp.abs(j1), j0, j1 / ratios[0])  # near a zero of j_0, take it from j_1 = j_0 r_1
    out = j0 * jnp.concatenate([jnp.ones_like(x)[None], jnp.cumprod(ratios, axis=0)], axis=0)  # j_l = j_0 r_1 ... r_l
    return out[:lmax + 1]


# Maps and templates

@dataclass(frozen=True, eq=False)
class Template(object):
    r"""
    A pattern on the sky times a profile in distance: either one region of the survey (geometry), or one template of what the pipeline
    removes, :math:`g_a(r) \Theta_a(\hat{x}) \delta^{\rm t}_a(r)` (:math:`a` labels the template),
    :math:`\delta^{\rm t}_a(r) = \int ds\, \Lambda_a(r, s)\, \bar{\delta}_{U_a}(s)` its amplitude, measured from the data,
    :math:`\bar{\delta}_{U_a}(s)` the mean density contrast over the mean window :math:`U_a` in shell :math:`s`. The amplitude itself is never
    given: it is linear in the density, and the model needs only how it is obtained, :math:`U_a` (``mean``) and :math:`\Lambda_a`
    (``response``). Nothing depends on the data realization.

    Parameters
    ----------
    angular : array, (npix,) or (nsplit, npix)
        HEALPix map(s) (ring ordering) of the sky pattern :math:`\Theta`: for a region, its footprint (randoms with the field weights); for a
        template, its sky pattern (e.g. a region's footprint, or a footprint times an imaging map). Several maps are independent random
        subsets: products of maps take each factor from a different subset, so that a random never pairs with itself. With a single map,
        the randoms' own shot noise leaks into the prediction.
    radial : array (nshell,)
        Radial profile :math:`g(r)`, one value per shell of ``redges``, :math:`g \int r^2 dr` the weighted counts per shell:
        the weighted counts per shell of ``redges`` divided by :math:`\int r^2 dr` over the shell, :math:`(r_{i + 1}^3 - r_i^3) / 3`.
    redges : array (nshell + 1,)
        Edges of the distance shells on which ``radial`` and the responses below are tabulated (widths may vary; thin enough to resolve the
        shell means). All the templates of a model share them.
    mean : array, optional
        HEALPix map(s) (same convention) of the sky area, with the data weights, over which the data are averaged to get the template's
        amplitude, :math:`U`; or a linear combination of maps, ``((map, coefficient), ...)``. ``None`` for a region of the geometry.
    response : tuple, optional
        How the amplitude follows the data, :math:`\Lambda`: in
        :math:`\delta^{\rm t}_a(r) = \sum_s \Lambda(r, s) \bar{\delta}_{U_a}(s)`, how the amplitude at template shell :math:`r` is built from
        the shell means :math:`\bar{\delta}_{U_a}(s)` of the data. ``None`` for a region of the geometry.

        .. list-table::
           :header-rows: 1
           :widths: 18 14 34 34

           * - kind
             - :math:`\Lambda(r, s)`
             - amplitude
             - example
           * - ``('diag', f)``
             - :math:`f(r) \delta_{rs}`
             - each shell uses its own shell mean: :math:`\delta^{\rm t}_a(r) = f(r) \bar{\delta}_{U_a}(r)`
             - RIC (:func:`ric_templates`): shuffled randoms follow the mean density of the data shell by shell; :math:`f` the share
               of the shuffle region's data weight in the shell (1 for a region shuffled on its own)
           * - ``('dense', L)``
             - any matrix ``L`` (nshell, nshell)
             - each shell's amplitude mixes the shell means of several shells
             - a response known only as a matrix (e.g. a smoothed :math:`n(z)` fitted on the data); a RIC written as a full matrix
           * - ``('outer', profile, radial_weights)``
             - :math:`\alpha(r) \lambda(s)`, rank one
             - one number for many shells: :math:`\delta^{\rm t}_a(r) = \alpha(r) \sum_s \lambda(s) \bar{\delta}_{U_a}(s)`;
               ``radial_weights`` :math:`\lambda(s)` the share of the data of shell :math:`s` in that number, ``profile``
               :math:`\alpha(r)` how it spreads over the template's shells
             - imaging regression (:func:`amr_templates`): one coefficient per map fitted over the redshift bin, :math:`\lambda(s)` the
               fraction of the bin's randoms in shell :math:`s`, :math:`\alpha = 1`; the survey means removed through :math:`\alpha`.
               The fast case: :math:`\xi` is integrated against :math:`\lambda` first
           * - ``('harmonic', radial_weights, removed_fraction, uncorrelated_power)``
             - :math:`\kappa_R(L) \lambda(s)`, rank one for each harmonic :math:`(L, M)`
             - one template stands for the templates :math:`a = (R, L, M)` of pattern :math:`\Theta_R Y_{LM}` and mean window
               :math:`Y^\star_{LM}` (``mean`` unused): :math:`\delta^{\rm t}_a = \kappa_R(L) \sum_s \lambda(s) \bar{\delta}_{Y^\star_{LM}}(s)`, a
               fraction ``removed_fraction`` :math:`\kappa_R(L)` of each angular mode of the density projected with ``radial_weights``
               :math:`\lambda(s)`; plus a part independent of the density, of angular power ``uncorrelated_power``
             - weights calibrated on mocks, e.g. SYSNet (:func:`harmonic_templates`): the sums over :math:`(L, M)` done analytically,
               through mode-coupling matrices

        In all of them, :math:`U_a` (``mean``) is the sky area, with the data weights, over which the shell means are taken: the shuffle
        region for the RIC, the regression operator applied to the imaging bins for a regression coefficient. ``L`` and ``radial_weights``
        include the shell width.
    group : hashable, optional
        Templates of the same group share ``radial`` and ``response``: their pair-count functions are summed (faster).
    """
    angular: np.ndarray
    radial: np.ndarray
    redges: np.ndarray
    mean: object = None
    response: tuple = None
    group: object = None

    def __post_init__(self):
        object.__setattr__(self, 'radial', np.asarray(self.radial, dtype='f8'))
        object.__setattr__(self, 'redges', np.asarray(self.redges, dtype='f8'))
        if self.redges.ndim != 1 or self.redges.size < 2 or np.any(np.diff(self.redges) <= 0.):
            raise ValueError('redges must be an increasing 1D array of at least two edges')
        mean = self.mean
        if mean is not None and not (isinstance(mean, tuple) and len(mean) and isinstance(mean[0], tuple)):
            mean = ((mean, 1.),)  # stored as a linear combination of maps
        object.__setattr__(self, 'mean', None if mean is None else tuple((m, float(c)) for m, c in mean))
        if self.response is not None:
            kind = self.response[0]
            if kind not in ('diag', 'dense', 'outer', 'harmonic'): raise ValueError(f'unknown response {kind}')
            object.__setattr__(self, 'response', (kind,) + tuple(np.asarray(x, dtype='f8') for x in self.response[1:]))
        # radial profile and responses tabulated on the shells of redges
        nshell = self.redges.size - 1
        shapes = [('radial', self.radial.shape, (nshell,))]
        if self.kind == 'dense': shapes.append(('response', self.response[1].shape, (nshell, nshell)))
        elif self.kind in ('diag', 'outer', 'harmonic'):
            shapes += [('response', x.shape, (nshell,)) for x in self.response[1:3 if self.kind == 'outer' else 2]]
        for what, shape, expected in shapes:
            if shape != expected: raise ValueError(f'{what} has shape {shape}, expected {expected} for the {nshell} shells of redges')

    @property
    def kind(self):
        return None if self.response is None else self.response[0]


def check_common_redges(**templates) -> np.ndarray:
    """The shell edges shared by all templates (keyword: list of templates), else a ValueError naming the first that differs."""
    redges = None
    for name, ts in templates.items():
        for it, t in enumerate(ts):
            if redges is None: redges, first = t.redges, f'{name}[{it}]'
            elif t.redges.shape != redges.shape or not np.allclose(t.redges, redges, rtol=1e-12, atol=0.):
                raise ValueError(f'{name}[{it}].redges ({t.redges.size - 1} shells, [{t.redges[0]:g}, {t.redges[-1]:g}]) differ from '
                                 f'{first}.redges ({redges.size - 1} shells, [{redges[0]:g}, {redges[-1]:g}])')
    return redges


def ric_templates(geometry: list, shuffle: list) -> list:
    r"""
    Templates of the radial integral constraint (RIC) of randoms whose redshifts are drawn from the data. In each thin distance shell, the
    randoms of a region follow the data's mean density in that shell, over the region's shuffle region: the pipeline thus subtracts, in
    each shell, the mean data density of the shuffle region (Eq. 122 [eq:ric_template]). Each region gets one template per part of its
    shuffle region: the region's footprint and radial profile, times the mean density over the part, weighted by the part's share of
    the data weight in the shell.

    Parameters
    ----------
    geometry : list of Template
        The regions of the cap (randoms with the field weights).
    shuffle : list of Template
        For each region, its shuffle region as a :class:`Template`, with the weights the shuffle averages the data with (e.g.
        :math:`w_{\rm tot}`, without FKP weights): ``angular`` the HEALPix map(s), ``radial`` its weighted counts per shell over :math:`\int r^2 dr`. If the
        shuffle region extends beyond the cap (e.g. S, shuffled over both caps), a list of its parts (in the cap, in the other cap): the
        shares of the parts per shell are read from their ``radial`` (Eq. 123).

    Returns
    -------
    ic : list of Template

    Examples
    --------
    North shuffled on its own and South shuffled over both caps, in the North cap:

    >>> geometry = [Template(map_N, g_N, redges), Template(map_S_ngc, g_S_ngc, redges)]  # randoms with the field weights
    >>> shuffle = [Template(mapd_N, gd_N, redges), [Template(mapd_S_ngc, gd_S_ngc, redges), Template(mapd_S_sgc, gd_S_sgc, redges)]]  # data weights
    >>> ic = ric_templates(geometry, shuffle)
    """
    out = []
    for ireg, (reg, parts) in enumerate(zip(geometry, shuffle)):
        parts = [parts] if isinstance(parts, Template) else list(parts)
        check_common_redges(geometry=[reg], shuffle=parts)
        # share of each part in the data weight per shell: r^2 g(r) dr, the common r^2 dr dropping out of the ratio (f_cap of Eq. 123
        # for S over both caps; 1 for a region shuffled on its own)
        weights = np.array([part.radial for part in parts])
        total = weights.sum(axis=0)
        shares = np.where(total > 0., weights / np.where(total > 0., total, 1.), 0.)
        for ipart, (part, share) in enumerate(zip(parts, shares)):
            # Eq. 122 [eq:ric_template] with Lambda(r, s) = share(r) delta_D(r - s): the shell mean over the part, times its share
            out.append(Template(reg.angular, reg.radial, reg.redges, mean=part.angular, response=('diag', share), group=('ric', ireg, ipart)))
    return out


def fkp_modulation_templates(geometry: list, means: list, beta: list, zbin: np.ndarray) -> list:
    r"""
    Templates of the modulation :math:`W \eta` of the field by weights that follow the data's own radial density, e.g. FKP weights
    :math:`1 / (1 + \bar{n} P_{\rm FKP})` with :math:`\bar{n}` from each catalog's own :math:`n(z)` (the shuffled arm of the RIC mocks;
    notes, Eq. 147 [eq:ric_eta_kernel]): :math:`\eta_a(r) = -\beta_a(r)\, \bar{\delta}_{\rm cap}(r)` on region :math:`a`, with
    :math:`\beta = -d \ln w / d \ln \bar{n}` (:math:`\bar{n} P / (1 + \bar{n} P)` for FKP weights; :math:`(1 + 2\beta_{\rm FKP}) / 3` for the
    bispectrum weights :math:`w_{\rm FKP} (\bar{n} w_{\rm FKP})^{-1/3}`) and :math:`\bar{\delta}_{\rm cap}(r)` the mean density contrast of the
    cap over the redshift bin of :math:`\bar{n}` that contains :math:`r` (all regions of the cap, weighted by their randoms in the bin: the
    :math:`n(z)` is the cap's). :math:`\beta_a` is that of the region's own :math:`\bar{n}` (``NX``, the :math:`n(z)` times the completeness
    of the region), which differs between regions; within a region it is taken constant on the sky.
    The weights multiply the data, so :math:`\eta` is a template field like the removed ones, with a dense response; its power spectrum
    with the observed field, :math:`P^\eta`, is :func:`compute_smooth2_modulation_window`, the input ``modulation`` of
    :func:`compute_smooth3_ic_window` (:math:`D^{BP}`).

    Parameters
    ----------
    geometry : list of Template
        The regions of the cap (randoms with the field weights): the pattern and radial profile of :math:`\eta` on each, and, through
        their randoms per shell, the weights of the regions in the cap mean.
    means : list of Template
        For each region, the sky area over which its data are averaged (``angular``: data weights, as the shuffle's mean windows of
        :func:`ric_templates`), one per region of ``geometry``.
    beta : array (nshell,), list
        :math:`\beta_a(r)` on the shells of ``redges`` (zero outside the data), one array per region of ``geometry``; one array: the same
        for every region.
    zbin : array (nshell,)
        Label of the :math:`\bar{n}` bin of each shell (e.g. ``floor(z / dz)``): the cap mean is taken over the shells of the same label.

    Returns
    -------
    eta : list of Template
        One template per (region of the pattern, region of the mean), response ``('dense', L)``,
        :math:`L(r, s) = -\beta_a(r) [Z(r) = Z(s)]\, w_b(s) / \sum_{s' \in Z(r)} w_{\rm tot}(s')`, :math:`w_b` the randoms of region :math:`b`
        in shell :math:`s` (:math:`\int r^2 dr` over the shell times ``radial``).
    """
    redges = check_common_redges(geometry=geometry, means=list(means))
    if len(means) != len(geometry): raise ValueError('one mean window per region of the geometry')
    zbin = np.asarray(zbin)
    betas = [np.asarray(b, dtype='f8') for b in beta] if isinstance(beta, (list, tuple)) else [np.asarray(beta, dtype='f8')] * len(geometry)
    if len(betas) != len(geometry): raise ValueError('one beta per region of the geometry')
    wr = [(np.diff(np.asarray(redges) ** 3) / 3.) * reg.radial for reg in geometry]
    wtot = sum(wr)
    same = (zbin[:, None] == zbin[None, :]).astype('f8')
    total = same @ wtot  # sum of w_tot over the shells of the bin of each shell r
    out = []
    for ia, (reg, beta) in enumerate(zip(geometry, betas)):
        for ib, (mean, w) in enumerate(zip(means, wr)):
            L = -beta[:, None] * same * w[None, :] / np.maximum(total[:, None], 1e-300)
            out.append(Template(reg.angular, reg.radial, redges, mean=mean.angular, response=('dense', L), group=('fkp modulation', ia, ib)))
    return out


def amr_templates(region: Template, maps: np.ndarray, zbin: np.ndarray, counts: np.ndarray, xbar: np.ndarray=None,
                  nbins: int=10, errors: np.ndarray=None) -> list:
    r"""
    Templates of imaging weights from a linear regression, fitted in one imaging region :math:`R` and redshift bin :math:`Z`: the data are
    weighted by :math:`1 - \sum_j c_j (x_j - \bar{x}_j)`, :math:`x_j` the imaging maps (Eq. 159 [eq:amr_template]). The pipeline thus
    subtracts, for each map, the pattern :math:`x_j - \bar{x}_j` on the region, times a coefficient measured from the data: the fit makes
    :math:`c_j = \sum_{i\nu} G_{j, i\nu} d_{i\nu}` (Eq. 157 [eq:amr_regression]), :math:`d_{i\nu}` the mean density contrast of the data in
    bin :math:`\nu` of map :math:`i`, over the whole redshift bin. This function builds the regression operator :math:`G` from the maps and
    the randoms, and returns one template per map.

    Parameters
    ----------
    region : Template
        The region in the cap (footprint of the randoms with the field weights, radial selection on its shells ``redges``).
    maps : array (nmap, npix)
        Imaging maps as fitted, each rescaled onto [0, 1] by the bin edges of the fit (``nbins`` equal bins over the data range); NaN
        where undefined.
    zbin : array (nshell,)
        Indicator of the redshift bin on the shells.
    counts : array (npix,) or (nsplit, npix)
        Weighted counts per pixel of the randoms of the fit (weights of the fit, region and redshift bin, over the whole area of the fit,
        e.g. both caps for a region spanning them), zero in the pixels the fit sets aside (e.g. the tails of the maps). Several maps are
        independent random subsets, as :attr:`Template.angular`; the regression operator uses their sum.
    xbar : array (nmap,), optional
        Means of the maps over the data of the bin, which the randoms inherit with the data's weights; default: over ``counts``.
    nbins : int, default=10
        Number of bins per map in the fit.
    errors : array (nmap, nbins), optional
        Errors of the bin contrasts in the fit. Default: :math:`\propto 1 / \sqrt{R_{i\nu}}`, :math:`R_{i\nu}` the randoms of the bin, the
        pipeline's error for the expected data counts (:math:`G` does not depend on their overall scale).

    Returns
    -------
    ic : list of Template
    """
    redges = region.redges
    maps = np.atleast_2d(np.asarray(maps, dtype='f8'))
    nmap, npix = maps.shape
    pixarea = 4. * np.pi / npix
    counts = np.atleast_2d(np.asarray(counts, dtype='f8'))
    defined = np.all(np.isfinite(maps), axis=0)
    x = np.where(defined, maps, 0.)
    counts = np.where(defined, counts, 0.)
    ibin = np.clip(np.floor(x * nbins).astype(int), 0, nbins - 1)  # bin nu of each pixel in each map i, (nmap, npix)

    def bin_sum(weights):  # sum over the pixels of each bin (i, nu), (nmap, nbins)
        return np.array([np.bincount(ibin[i], weights=weights, minlength=nbins) for i in range(nmap)])

    # Eq. 157 [eq:amr_regression]: c = G d, G = (D^T Sigma^-1 D)^-1 D^T Sigma^-1, rows of D (1, <x_1>_{i nu}, ..., <x_J>_{i nu}) over the randoms
    total = counts.sum(axis=0)
    nrand = bin_sum(total)
    xmean = np.array([bin_sum(total * x[j]) for j in range(nmap)]) / np.maximum(nrand, 1e-300)[None]  # <x_j>_{i nu}, (nmap j, nmap i, nbins)
    D = np.concatenate([np.ones((nmap * nbins, 1)), xmean.reshape(nmap, -1).T], axis=1)
    if errors is None: errors = 1. / np.sqrt(np.maximum(nrand, 1e-300))
    inv_var = np.where(nrand > 0., 1. / np.asarray(errors, dtype='f8')**2, 0.).ravel()  # empty bins do not enter the fit
    G = np.linalg.solve(D.T @ (inv_var[:, None] * D), D.T * inv_var[None, :])  # (1 + nmap, nmap * nbins)
    if xbar is None: xbar = np.sum(total * x, axis=1) / np.sum(total)
    xbar = np.asarray(xbar, dtype='f8')

    # sky patterns Theta_R (x_j - xbar_j), from the normalized footprint (signed maps are used as given by IC2Model)
    footprint = np.atleast_2d(np.asarray(region.angular, dtype='f8'))
    footprint = footprint / (np.sum(footprint, axis=-1, keepdims=True) * pixarea)
    angular = [footprint * np.where(defined, x[j] - xbar[j], 0.) for j in range(nmap)]
    # mean windows sum_{i nu} G_{j, i nu} U_{i nu}, U_{i nu} the normalized density of the randoms of bin (i, nu), per random subset
    per_bin = [np.maximum(bin_sum(c), 1e-300) for c in counts]  # randoms per bin of each subset, which normalize its U_{i nu}
    mean = []
    for j in range(nmap):
        mean.append(np.array([c * sum(G[1 + j, i * nbins + ibin[i]] / n[i, ibin[i]] for i in range(nmap)) / pixarea for c, n in zip(counts, per_bin)]))
    # delta^t_j = c_j: Lambda(r, s) = lambda_RZ(s), the radial distribution of the randoms of the region in the bin, the same for every r (Eq. 160)
    zbin = np.asarray(zbin, dtype='f8')
    radial_weights = (np.diff(np.asarray(redges) ** 3) / 3.) * region.radial * zbin
    radial_weights = radial_weights / np.sum(radial_weights)
    g = region.radial * zbin
    group = ('amr', id(region), zbin.tobytes())  # the templates of one (R, Z) share radial and response
    return [Template(a, g, redges, mean=m, response=('outer', np.ones_like(g), radial_weights), group=group) for a, m in zip(angular, mean)]


def real_harmonic_maps(lcut: int, nside: int, pixels: np.ndarray=None) -> np.ndarray:
    r"""
    Real spherical harmonics of degree :math:`L < l_{\rm cut}` on HEALPix pixels (ring ordering): :math:`Y_{L0}`, and for :math:`M > 0`,
    :math:`\sqrt{2}\, {\rm Re}\, Y_{LM}` and :math:`\sqrt{2}\, {\rm Im}\, Y_{LM}`, ordered by :math:`L`, then :math:`M` (re, im), :math:`l_{\rm cut}^2`
    maps. A map :math:`\sum_a c_a Y_a` is ``healpy.alm2map`` of the complex coefficients of :func:`real_to_complex_alm`.

    Parameters
    ----------
    lcut : int
        Degrees :math:`0 \leq L < l_{\rm cut}`.
    nside : int
        HEALPix resolution.
    pixels : array, optional
        Pixel indices to return (default all).

    Returns
    -------
    Y : array (lcut**2, npix or len(pixels))
    """
    import healpy as hp
    out = []
    lmax = max(lcut - 1, 0)
    nalm = hp.Alm.getsize(lmax)
    for L in range(lcut):
        for M in range(L + 1):
            for value in ([1.] if M == 0 else [1. / np.sqrt(2.), -1j / np.sqrt(2.)]):
                alm = np.zeros(nalm, dtype='c16')
                alm[hp.Alm.getidx(lmax, L, M)] = value
                m = hp.alm2map(alm, nside, lmax=lmax, pixwin=False)
                out.append(m if pixels is None else m[pixels])
    return np.array(out)


def real_to_complex_alm(coeffs: np.ndarray, lcut: int) -> np.ndarray:
    r"""Complex coefficients (``healpy`` layout, ``lmax = lcut - 1``) of :math:`\sum_a c_a Y_a`, :math:`Y_a` the real harmonics of
    :func:`real_harmonic_maps`: :math:`a_{L0} = c_{L0}`, :math:`a_{LM} = (c^{\rm re}_{LM} - i\, c^{\rm im}_{LM}) / \sqrt{2}`."""
    import healpy as hp
    lmax = max(lcut - 1, 0)
    alm = np.zeros(hp.Alm.getsize(lmax), dtype='c16')
    ia = 0
    for L in range(lcut):
        for M in range(L + 1):
            idx = hp.Alm.getidx(lmax, L, M)
            if M == 0:
                alm[idx] = coeffs[ia]; ia += 1
            else:
                alm[idx] = (coeffs[ia] - 1j * coeffs[ia + 1]) / np.sqrt(2.); ia += 2
    return alm


def ellcut_fit(data_counts: np.ndarray, randoms_counts: np.ndarray, lcut: int, rcond: float=1e-10) -> np.ndarray:
    r"""
    The angular cut :math:`L < l_{\rm cut}` (:func:`ellcut_templates`) on a catalog: the coefficients :math:`c` of the real harmonics
    (:func:`real_harmonic_maps`) fitted by weighted least squares to the projected density contrast :math:`d = D / R - 1` over the pixels
    with randoms, weights :math:`R`: :math:`c = (Y^T R Y)^{-1} Y^T (D - R)`, :math:`D` and :math:`R` the weighted counts per pixel of the data
    and of the randoms, :math:`R` normalized to the total of :math:`D` (:math:`\alpha` applied). The pattern
    :math:`\epsilon = \sum_a c_a Y_a` (``healpy.alm2map(real_to_complex_alm(c, lcut), nside)``) is then removed from the field by weighting the
    randoms by :math:`1 + \epsilon`, which leaves their total weight unchanged (:math:`Y_{00}` is in the fit).

    On a cut sky :math:`Y^T R Y` is numerically singular (combinations of the harmonics that nearly vanish on the footprint: for
    :math:`L < 13` on a DESI cap, 20 of its 169 eigenvalues below :math:`10^{-14}` of the largest), and solving it puts round-off noise of
    40-50% of :math:`\epsilon` on the footprint, with outliers of 10x. The fit is the least-squares solution of
    :math:`R^{1/2} Y^T c = R^{-1/2} (D - R)` by singular value decomposition, the singular directions below ``rcond`` times the largest
    dropped (they carry no signal on the footprint): the projection of the contrast on the harmonics restricted to the footprint.
    """
    import healpy as hp
    D, R = (np.asarray(c, dtype='f8') for c in (data_counts, randoms_counts))
    R = R * D.sum() / R.sum()
    pixels = np.flatnonzero(R > 0.)
    Y = real_harmonic_maps(lcut, hp.npix2nside(R.size), pixels=pixels)
    sq = np.sqrt(R[pixels])
    return np.linalg.lstsq((Y * sq).T, (D[pixels] - R[pixels]) / sq, rcond=rcond)[0]


def ellcut_templates(region: Template, lcut: int, counts: np.ndarray, zbin: np.ndarray=None, orthonormal: bool=True, rcond: float=1e-10,
                     nprobe: int=None, seed: int=42) -> list:
    r"""
    Templates of an angular cut. The cut removes from the field all angular modes :math:`L < l_{\rm cut}` of the density projected over
    the redshift bin, on the footprint. :func:`ellcut_fit` fits these modes, and the pipeline applies them to the randoms as weights
    :math:`1 + \epsilon`. The cut is therefore an integral constraint on the projected density. It acts on the field, hence on every leg of
    an :math:`n`-point function, and it is exactly linear in the density.

    On a cut sky, the modes :math:`L < l_{\rm cut}` are the least-squares projection of the projected contrast on the span of the
    :math:`Y_{LM}` restricted to the footprint. Each real harmonic :math:`Y_a` (:func:`real_harmonic_maps`) gives one rank-one template.
    Its pattern is the footprint times :math:`Y_a`. Its mean window is the row :math:`a` of the least-squares operator
    :math:`G = (Y^T N Y)^{-1} Y^T N`, where :math:`N` is the number of randoms per pixel (the weights of the fit). Its response
    :math:`\lambda(s)` is the radial distribution of the randoms in the bin. These templates are built as those of the linear imaging
    regression (:func:`amr_templates`), with the harmonics as maps and no binning. The fit includes :math:`Y_{00}`, so the removed field
    has zero mean, as with the global integral constraint.

    Parameters
    ----------
    region : Template
        The region (footprint of the randoms with the field weights, radial selection on its shells ``redges``).
    lcut : int
        Degrees removed, :math:`0 \leq L < l_{\rm cut}`: :math:`l_{\rm cut}^2` templates.
    counts : array (npix,) or (nsplit, npix)
        Weighted counts per pixel of the randoms of the fit (the weights the fit uses, e.g. the field weights), on the pixels of the
        footprint maps. Several maps are independent random subsets, as :attr:`Template.angular`; the fit uses their sum.
    zbin : array (nshell,), optional
        Indicator of the redshift bin on the shells; default all.
    orthonormal : bool, default=True
        How the removal is split into rank-one templates. The removed pattern is the same either way, the projection of the projected
        contrast on the span of the harmonics :math:`Y` restricted to the footprint, with the projector
        :math:`Y^T (Y^T N Y)^+ Y N`; the two choices differ in numerical conditioning only.

        - ``True``: write the projector with maps :math:`E` that are a Parseval frame of that span with the weights :math:`N`
          (:math:`Y^T (Y^T N Y)^+ Y N = E^T E N`). Template :math:`k` has the pattern :math:`\Theta E_k` (the footprint times the map
          :math:`E_k`) and the mean window :math:`E_k N`. :math:`E_0` is the constant; for the harmonics :math:`Y_a`, :math:`a \geq 1`, once the
          constant is projected out, :math:`\sqrt{N} Y^T = U S V^T` (singular directions above ``rcond``), :math:`E_a` is column :math:`a` of
          :math:`U V^T`: harmonic :math:`a` with its singular values set to 1. There are :math:`l_{\rm cut}^2` templates, template
          :math:`a` that of harmonic :math:`a` (ordered by degree :math:`L`, as :func:`real_harmonic_maps`), the span of the rank of the
          harmonics on the footprint. The frame, unlike the singular vectors :math:`U` (their signs and their rotations within near-equal
          singular values follow the rounding of the inputs), is a smooth function of the harmonics, so that random combinations of the
          templates (:func:`sketch_templates`) are the same on any machine and number of MPI ranks; and random signs over a Parseval
          frame are unbiased for the projector, as over a basis (:math:`V^T V = 1`). Every template but the first has zero mean over the
          footprint, so random combinations of them
          (:func:`sketch_templates` with ``blocks=[[0], arange(1, n)]``) never touch the survey-mean mode. That matters because the
          survey-mean mode couples to the field orders of magnitude more strongly than the modes of the cut.
        - ``False``: one template per real harmonic :math:`Y_a`, with the pattern :math:`\Theta Y_a` and the mean window the row :math:`a`
          of :math:`(Y^T N Y)^+ Y N`. On a cut sky :math:`Y^T N Y` is nearly singular, and these mean windows carry weights up to
          :math:`1 / \mathrm{rcond}^2` along the combinations of harmonics that nearly vanish on the footprint. Those large weights cancel
          only in the sum over templates, which :class:`IC2Model` cannot resolve numerically (:math:`P^{\rm tt}` off by orders of magnitude
          on a DESI cap at :math:`L < 13`). Use it only for small, well-conditioned footprints.
    rcond : float, default=1e-10
        Singular directions of :math:`N^{1/2} Y^T` below ``rcond`` times the largest are dropped, as in :func:`ellcut_fit`.
    nprobe : int, optional
        If given, all templates but the first are replaced by this number of random-sign probes. The first template, the constant, stays
        exact. The probes are those of ``sketch_templates(templates, nprobe, blocks=[[0], np.arange(1, len(templates))], seed=seed)`` to
        rounding, but the maps of the individual templates are never built.
    seed : int, default=42
        Random seed of the signs of the probes, used with ``nprobe``.

    Returns
    -------
    ic : list of Template
    """
    import healpy as hp
    import scipy.linalg
    redges = region.redges
    counts_ndim = np.ndim(counts)
    counts = np.atleast_2d(np.asarray(counts, dtype='f8'))
    nside = hp.npix2nside(counts.shape[-1])
    pixarea = 4. * np.pi / counts.shape[-1]
    total = counts.sum(axis=0)
    pixels = np.flatnonzero(total > 0.)
    Y = real_harmonic_maps(lcut, nside, pixels=pixels)  # (nbasis, npix in the fit)
    # G = (Y^T N Y)^-1 Y^T N, the scale of N dropping out: rows (Y^T N Y)^-1 Y, times N per random subset (each scaled to the total)
    footprint = np.atleast_2d(np.asarray(region.angular, dtype='f8'))
    footprint = footprint / (np.sum(footprint, axis=-1, keepdims=True) * pixarea)
    # the least-squares operator, stably (as ellcut_fit): singular value decomposition of sqrt(N) Y^T, directions below rcond dropped
    sq = np.sqrt(total[pixels])
    Yw = (Y * sq).T  # (npix in the fit, nbasis)
    if orthonormal:  # a Parseval frame of the span on the footprint (weights N): the constant first, then one per harmonic orthogonal to it
        q0 = sq / np.linalg.norm(sq)
        # the harmonics but Y_00 (the constant, q0), the constant projected out: U S V^T
        U, S, Vt = np.linalg.svd(Yw[:, 1:] - q0[:, None] * (q0 @ Yw[:, 1:])[None, :], full_matrices=False)
        kept = S > rcond * S[0]
        # the directions near the cut decide the span: how many are kept, and the singular values on either side of rcond
        logger.info(f'ellcut_templates: {1 + kept.sum()} of {S.size + 1} directions kept; singular values / largest: smallest kept '
                    f'{S[kept][-1] / S[0]:.3e}, largest dropped {S[~kept][0] / S[0] if (~kept).any() else 0.:.3e} (rcond {rcond:.0e})')
        # U V^T on the kept directions (the polar factor of the harmonics): column a is harmonic a with its singular values set to 1. Unlike
        # the singular vectors U, whose signs and rotations within near-equal singular values follow the rounding of the inputs (the MPI
        # reduction order of the maps, the BLAS), it is a smooth function of the harmonics: random combinations of the templates
        # (sketch_templates) do not depend on the machine or the number of MPI ranks
        Q = np.column_stack([q0, U[:, kept] @ Vt[kept]])  # (npix in the fit, lcut^2)
        A = Q.T / sq  # E on the fit's pixels; mean windows E N, patterns E (zero off the fit's pixels)
        Yfull = np.zeros((A.shape[0], footprint.shape[-1]))
        Yfull[:, pixels] = A
    else:  # mean windows (Y^T N Y)^+ Y N, the pseudo-inverse from the same decomposition
        _, S, Vt = np.linalg.svd(Yw, full_matrices=False)
        keep = S > rcond * S[0]
        A = (Vt[keep].T / S[keep]**2) @ Vt[keep] @ Y  # (nbasis, npix in the fit)
        Yfull = real_harmonic_maps(lcut, hp.npix2nside(footprint.shape[-1]))  # the patterns, on the footprint's pixels
    zbin = np.ones(redges.size - 1) if zbin is None else np.asarray(zbin, dtype='f8')
    radial_weights = (np.diff(np.asarray(redges) ** 3) / 3.) * region.radial * zbin
    radial_weights = radial_weights / np.sum(radial_weights)
    g = region.radial * zbin
    group = ('ellcut', id(region), int(lcut))
    # template a has the pattern footprint x Yfull[a] and the mean window A[a] x mean_weights on the pixels of the fit
    mean_weights = counts[:, pixels] * (total.sum() / counts.sum(axis=-1))[:, None] / pixarea  # (nsplit, npix in the fit)
    sketched = nprobe is not None and A.shape[0] - 1 > nprobe  # sketch_templates keeps a block exact when it is no larger than nprobe
    out = []
    for a in range(1 if sketched else A.shape[0]):  # A has one row per harmonic, or per direction of the rank on the footprint (orthonormal)
        mean = np.zeros_like(counts)
        mean[:, pixels] = A[a] * mean_weights
        angular = footprint * Yfull[a]
        out.append(Template(angular.reshape(np.shape(region.angular)), g, redges, mean=mean if counts_ndim > 1 else mean[0],
                            response=('outer', np.ones_like(g), radial_weights), group=group))
    if sketched:
        # these are the signs of sketch_templates with blocks [[0], 1..n - 1], which draws none for the first block
        signs = np.random.default_rng(seed).choice([-1., 1.], size=(nprobe, A.shape[0] - 1)) / np.sqrt(nprobe)

        def unit_scales(rows, weights):
            # Return the factors that sketch_templates applies to the maps rows[a] x weights[s], (n, nsplit). Here rows is (n, npix) and
            # weights is (nsplit, npix), with weights >= 0. A map is non-negative when no pixel has weights > 0 and rows < 0. Such a map is
            # scaled to unit integral, and any other map is kept as it is (factor 1)
            sums = rows @ weights.T * pixarea
            nonnegative = ((rows < 0.).astype('f4') @ (weights > 0.).astype('f4').T) == 0.
            return np.where(nonnegative & (sums > 0.), 1. / np.where(sums > 0., sums, 1.), 1.)

        pattern_scales = unit_scales(Yfull[1:], footprint)
        mean_scales = unit_scales(A[1:], mean_weights)
        # probe p is sum_a signs[p, a] scale[a, s] map_a[s] = weights[s] x (signs scale[:, s]) @ rows, one product per random subset
        angulars = np.stack([footprint[s] * ((signs * pattern_scales[:, s]) @ Yfull[1:]) for s in range(footprint.shape[0])], axis=1)
        means = np.zeros((nprobe,) + counts.shape)
        for s in range(counts.shape[0]): means[:, s, pixels] = ((signs * mean_scales[:, s]) @ A[1:]) * mean_weights[s]
        out += _templates_from_array(angulars.reshape((nprobe,) + np.shape(region.angular)), means if counts_ndim > 1 else means[:, 0], out[0])
    return out


def sketch_templates(templates: list, nprobe: int, blocks: list=None, method: str='sign', seed: int=42) -> list:
    r"""
    Replace many rank-one templates by a few random combinations of them ("probes"), to make :class:`IC2Model` affordable: its cost and
    memory scale with the number of template patterns (two spherical-harmonic transforms per pattern and degree :math:`L'`). The templates
    must share their radial profile and response, e.g. the :math:`l_{\rm cut}^2` templates of :func:`ellcut_templates`.

    Why it works. Template :math:`a` enters the removal through its pattern :math:`\Theta_a` (where it acts on the sky) and its mean window
    :math:`U_a` (where its amplitude is measured), only through the removal kernel
    :math:`S(\hat{n}, \hat{n}') = \sum_a \Theta_a(\hat{n})\, U_a(\hat{n}')`. Each probe :math:`p` combines all templates with random signs,
    :math:`\Theta_p = \sum_a \xi_{pa} \Theta_a` and :math:`U_p = \sum_a \xi_{pa} U_a`, :math:`\xi_{pa} = \pm 1 / \sqrt{n_{\rm probe}}`. Then
    :math:`\sum_p \Theta_p \otimes U_p = \sum_a \Theta_a \otimes U_a + \sum_{a \neq b} (\sum_p \xi_{pa} \xi_{pb})\, \Theta_a \otimes U_b`,
    and the cross terms (:math:`a \neq b`) average to zero over the signs (Hutchinson's estimator): the probes reproduce :math:`S` on
    average.

    What is unbiased. Everything linear in :math:`S`: :math:`P^{\rm ft}` and :math:`P^{\rm tf}` and their shot noise, the closure kernel
    :math:`\tau_{W^2}` and its shot noise :math:`N_{W^2}`, hence :func:`compute_smooth3_ic_window` and :func:`compute_smooth3_closure_window`,
    including the global integral constraint (whose mean window is also linear in the templates'). Not :math:`P^{\rm tt}`, which is quadratic
    in the templates: for the :math:`\Delta P` of the power spectrum, use all templates.

    Scatter. One draw scatters around the truth through the cross terms. With ``blocks``, the signs are drawn within each block only (e.g.
    one block per degree :math:`L` of an angular cut): there are no cross terms between blocks, at the price of ``nprobe`` probes per block.
    Two sets of probes (two values of ``seed``) estimate the scatter.

    ``method='subsample'`` instead keeps ``nprobe`` templates of each block, drawn without replacement, their patterns scaled by the block
    size over ``nprobe``. It is also unbiased and has no cross terms; its scatter is that of the templates' contributions within a block,
    small when they respond alike (e.g. the harmonics of one degree on a wide footprint).

    Parameters
    ----------
    templates : list of Template
        Rank-one (``'outer'``) templates with the same radial profile, response and group.
    nprobe : int
        Number of probes (per block).
    blocks : list of arrays, optional
        Indices of the templates of each block; default one block.
    method : str, default='sign'
        ``'sign'``: random-sign combinations; ``'subsample'``: random subsets of each block.
    seed : int, default=42
        Random seed of the signs.

    Returns
    -------
    probes : list of Template
        ``nprobe`` templates per block, in the same group; a block of at most ``nprobe`` templates is kept as it is (exact).

    Notes
    -----
    Keep the survey mean out of the probes. A template whose pattern has a non-zero mean over the survey leaks, through the cross terms,
    into the survey-mean mode (the global integral constraint, built from the probes), which couples to the field orders of magnitude more
    strongly than the templates themselves: a single draw is then off by orders of magnitude. So probe a basis where all templates but one
    have zero survey mean, e.g. ``ellcut_templates(..., orthonormal=True)``, and keep the constant (first) template as it is, in its own
    block.

    Validation: on the angular cut :math:`L < 13` of a DESI LRG NGC footprint (169 templates), one block of 32 probes plus the constant
    (33 patterns, 5 times cheaper) gives :math:`W^{\rm geo} D^{BB}` within 0.7-1.8% (:math:`B_{000}`) and 3-4% (:math:`B_{202}`) of its peak
    per draw, against all templates, and within 0.6% and 0.5% for the mean of two draws.

    Examples
    --------
    An angular cut, orthonormal basis, the constant kept, one block of the others:

    >>> templates = ellcut_templates(geometry, lcut, counts, orthonormal=True)
    >>> probes = sketch_templates(templates, nprobe=32, blocks=[[0], np.arange(1, len(templates))])
    """
    t0 = templates[0]
    for t in templates:
        if t.kind != 'outer' or not (np.array_equal(t.radial, t0.radial) and all(np.array_equal(a, b) for a, b in zip(t.response[1:], t0.response[1:]))):
            raise ValueError('sketch_templates: rank-one templates with the same radial profile and response only')

    def unit_scales(arr):  # IC2Model scales each non-negative map (each random subset) to unit integral and keeps the others; these are its factors
        rows = np.atleast_2d(arr)
        sums = np.sum(rows, axis=-1)
        scales = np.where(np.all(rows >= 0., axis=-1) & (sums > 0.), rows.shape[-1] / (4. * np.pi) / np.where(sums > 0., sums, 1.), 1.)
        return scales.reshape(np.shape(arr)[:-1] + (1,)) if np.ndim(arr) > 1 else scales[0]

    rng = np.random.default_rng(seed)
    blocks = [np.arange(len(templates))] if blocks is None else [np.asarray(b) for b in blocks]
    out = []
    for block in blocks:
        if block.size <= nprobe:  # no cheaper than the templates themselves: kept, exact
            out += [templates[a] for a in block]
            continue
        if method == 'subsample':  # nprobe templates of the block, patterns scaled by size / nprobe
            for a in rng.choice(block, size=nprobe, replace=False):
                t = templates[a]
                if np.all(np.asarray(t.angular) >= 0.): raise ValueError('sketch_templates: subsample a non-negative pattern (IC2Model would undo its scaling)')
                out.append(Template(np.asarray(t.angular, dtype='f8') * (block.size / nprobe), t.radial, t.redges, mean=t.mean, response=t.response, group=t.group))
            continue
        signs = rng.choice([-1., 1.], size=(nprobe, block.size)) / np.sqrt(nprobe)
        # Each probe is a product of the signs with the maps as IC2Model uses them, computed by blocks of pixels. The mean windows enter
        # through all their maps and coefficients, and each map is read once
        patterns = [templates[a].angular for a in block]
        angulars = _combine_maps(signs, patterns, factors=[unit_scales(pattern) for pattern in patterns])
        mean_maps = [(ia, mm, c) for ia, a in enumerate(block) for mm, c in templates[a].mean]
        means = _combine_maps(signs[:, [ia for ia, _, _ in mean_maps]], [mm for _, mm, _ in mean_maps],
                              factors=[c * unit_scales(mm) for _, mm, c in mean_maps])
        out += _templates_from_array(angulars, means, t0)
    return out


def _templates_from_array(angulars: np.ndarray, means: np.ndarray, like: Template) -> list:
    """Return one template per row of ``angulars`` and ``means``, which hold the pattern and mean-window maps of each template. All
    templates take the radial profile, response and group of ``like``. :func:`sketch_templates` and :func:`ellcut_templates` use it for
    their random-sign probes. A template whose pattern or mean window is non-negative is passed in a form that :class:`IC2Model` does
    not renormalize."""
    out = []
    for angular, mean in zip(angulars, means):
        # IC2Model would renormalize a non-negative pattern, so flip the signs of the pattern and the mean window (their product is unchanged)
        if np.all(angular >= 0.): angular, mean = -angular, -mean
        # IC2Model would also renormalize a non-negative mean window, so pass it at unit integral with its integral as the coefficient
        integral = np.sum(np.atleast_2d(mean), axis=-1) * 4. * np.pi / np.shape(mean)[-1]
        if np.all(mean >= 0.) and np.all(integral > 0.): mean = ((mean / integral[..., None] if np.ndim(mean) > 1 else mean / integral[0], float(np.mean(integral))),)
        if not np.any(angular): raise ValueError('a template pattern is zero')
        out.append(Template(angular, like.radial, like.redges, mean=mean, response=like.response, group=like.group))
    return out


def harmonic_templates(region: Template, zbin: np.ndarray, removed_fraction: np.ndarray, uncorrelated_power: np.ndarray=None,
                       radial_weights: np.ndarray=None) -> list:
    r"""
    Templates of imaging weights calibrated on mocks with a harmonic response (e.g. SYSNet), in one imaging region and redshift bin. As
    every :class:`Template`, they do not hold the weights but describe how they respond to the density (derivation: notes, Eq. 162
    [eq:amr_sysnet_template] and below): the weights remove a fraction ``removed_fraction`` of each angular mode :math:`L` of the density
    projected over the bin, plus a part independent of the density, of angular power ``uncorrelated_power``. Two templates are returned:

    - the harmonic template: footprint and radial profile of the region in the bin, response
      ``('harmonic', radial_weights, removed_fraction, uncorrelated_power)``, ``radial_weights`` the radial distribution of the region's
      randoms in the bin. It stands for one rank-one template per harmonic :math:`Y_{LM}` (pattern the footprint times :math:`Y_{LM}`, mean
      window :math:`Y^\star_{LM}`, amplitude ``removed_fraction`` at :math:`L` times the harmonic coefficient of the projected density),
      summed over :math:`(L, M)` analytically by :class:`IC2Model`;
    - the normalization of the weights to mean 1 over the region, as in the pipeline: footprint of the region, minus its radial profile,
      rank-one response with the same radial weights, and mean window the footprint with each degree :math:`L` multiplied by
      ``removed_fraction`` (the mean of the weights over the region reads the density through this map).

    With the normalization, what the weights remove has zero mean over the region, as for the centred patterns of :func:`amr_templates`:
    the survey mean removed by :math:`\alpha` is zero for these templates (:func:`gic_templates` skips them), and :class:`IC2Model` refuses a
    harmonic template without its normalization. The mean of the part independent of the density, also removed, only changes the additive
    term and is neglected.

    Parameters
    ----------
    region : Template
        The region in the cap (footprint of the randoms with the field weights, radial selection on its shells ``redges``).
    zbin : array (nshell,)
        Indicator of the redshift bin on the shells.
    removed_fraction : array (lmax + 1,)
        :math:`\kappa_R(L)`, the fraction of each angular mode :math:`L` of the projected density removed by the weights (calibrated on
        mocks), zero beyond its last degree.
    uncorrelated_power : array (lmax + 1,), optional
        :math:`C^{\perp\perp}_{R, L}`, added as the power of a pattern independent of the density. In practice it is calibrated on mocks
        as the part of the change of the density contrast caused by the weights that is not correlated with the density at the same
        degree, :math:`(C^{\epsilon\epsilon}_L - (C^{\epsilon d}_L)^2 / C^{dd}_L) / f_{\rm sky}`: the weight pattern independent of the
        density, responses to the density at other degrees, and the weights times the density (a modulation of the field); the weights
        times the data's Poisson noise, white, should be left out (the shot-noise subtraction of the weighted measurement removes it).
        Default: zero.
    radial_weights : array (nshell,), optional
        :math:`\lambda_R(s)`, the radial distribution with which the weights read the density (restricted to the bin and normalized to sum 1
        here). Default: that of the region's randoms in the bin, ``region.radial`` times the shell volumes. Give it when ``region.radial``
        carries other weights than the catalog's (e.g. the optimal weights of one leg of a cross power spectrum): the weights of the catalog
        read its density the same way for every leg, and :class:`IC2Model` pairs the harmonic templates of two legs with the same response.

    Returns
    -------
    ic : list of Template
        The harmonic template and its normalization.
    """
    import healpy as hp
    redges = region.redges
    kappa = np.asarray(removed_fraction, dtype='f8')
    uncorrelated_power = np.zeros_like(kappa) if uncorrelated_power is None else np.asarray(uncorrelated_power, dtype='f8')
    # lambda_RZ(s), the radial distribution of the randoms of the region in the bin, the density being projected with it (Eq. 162)
    zbin = np.asarray(zbin, dtype='f8')
    if radial_weights is None: radial_weights = (np.diff(np.asarray(redges) ** 3) / 3.) * region.radial
    radial_weights = np.asarray(radial_weights, dtype='f8') * zbin
    radial_weights = radial_weights / np.sum(radial_weights)
    g = region.radial * zbin
    harmonic = Template(region.angular, g, redges, response=('harmonic', radial_weights, kappa, uncorrelated_power))
    # Second template: the normalization of the weights to mean 1 over the region. Its amplitude is the mean of the weight pattern over the
    # region, which reads the projected density through one map, U: the region's footprint with each angular degree L multiplied by kappa(L).
    # U is the mean window of this template, built below for each random subset of the footprint.
    U = []
    for m in np.atleast_2d(np.asarray(region.angular, dtype='f8')):
        # the footprint normalized to unit integral, as IC2Model does with every non-negative map
        if np.all(m >= 0.) and np.sum(m) > 0.: m = m / np.sum(m) * m.size / (4. * np.pi)
        nside = hp.npix2nside(m.size)
        lmax = min(kappa.size, 3 * nside) - 1
        # footprint -> harmonic coefficients (map2alm) -> each degree L multiplied by kappa(L), degrees beyond kappa dropped (almxfl) -> map
        # (alm2map). The pixel window is left in: IC2Model removes it from U, as from all maps
        U.append(hp.alm2map(hp.almxfl(hp.map2alm(m, lmax=lmax), kappa[:lmax + 1]), nside, lmax=lmax))
    U, k0 = np.reshape(U, np.shape(region.angular)), float(kappa[0])
    # A mean window is stored as (map, coefficient). IC2Model would rescale U to unit integral if it is non-negative: so pass U divided by
    # its integral, which is kappa(0) (the footprint having unit integral), with kappa(0) as the coefficient; if kappa(0) = 0, U as it is
    mean = ((U / k0, k0),) if k0 != 0. else ((U, 1.),)
    normalization = Template(region.angular, -g, redges, mean=mean, response=('outer', np.ones_like(g), radial_weights),
                             group=('harmonic normalization', id(harmonic)))
    return [harmonic, normalization]


def _is_harmonic_normalization(t: Template) -> bool:
    """Whether ``t`` is the normalization of a harmonic template (:func:`harmonic_templates`), ``group = ('harmonic normalization', id)``."""
    return isinstance(t.group, tuple) and len(t.group) == 2 and t.group[0] == 'harmonic normalization'


def gic_templates(geometry: list, ic: list) -> list:
    r"""
    Templates of the global integral constraint (GIC), what the estimator removes through
    :math:`\alpha = \sum w_{\rm data} / \sum w_{\rm randoms}` (Eqs. 124-125, Sec. V A of the notes, "Integral constraints of both arms").
    :math:`\alpha` is read on the final catalog, after the other templates are removed: it subtracts the survey mean of what they leave,
    :math:`W (\bar{\delta}_W - \bar{\delta}^{\rm t})`, with :math:`\bar{\delta}_W = \int d^3x\, W \delta / \int d^3x\, W` the survey mean of
    the density and :math:`\bar{\delta}^{\rm t} = \int d^3x \sum_a W_a \delta^{\rm t}_a / \int d^3x\, W` that of what the templates remove.
    The amplitude is a single number for the whole survey, linear in the density: rank-one (``'outer'``) templates, of mean windows the
    regions and those of the templates of ``ic``. It depends on all of them, unlike the other templates, whose amplitudes read the density
    itself.

    :class:`IC2Model` adds them by default (``gic=True``). Passed explicitly instead,
    ``IC2Model(geometry, ic + gic_templates(geometry, ic), ..., gic=False)`` is the same model; build them from the final ``ic`` (a
    template added afterwards would be missing from the survey mean).

    Parameters
    ----------
    geometry : list of Template
        The regions of the survey, as passed to :class:`IC2Model`.
    ic : list of Template
        The templates removed before :math:`\alpha`. Harmonic templates and their normalization (:func:`harmonic_templates`) are skipped:
        together they remove :math:`W_R (\epsilon_R - \langle \epsilon_R \rangle)`, of zero mean over the region. With ``ic=[]``, the GIC alone,
        :math:`W \bar{\delta}_W`.

    Returns
    -------
    gic : list of Template
        :math:`-W \bar{\delta}^{\rm t}` (one template per region and group of rank-one templates or other template of ``ic``), then
        :math:`W \bar{\delta}_W` (one per region and region whose mean it reads).
    """
    geometry = list(geometry)
    # harmonic templates and their normalization remove W_R (epsilon_R - <epsilon_R>), of zero mean over the region (exactly): nothing for alpha
    ic = [t for t in ic if t.kind != 'harmonic' and not _is_harmonic_normalization(t)]
    redges = check_common_redges(geometry=geometry, ic=ic)

    out = []
    vol = np.diff(np.asarray(redges) ** 3) / 3.  # int r^2 dr per shell
    wr = [vol * reg.radial for reg in geometry]  # int r^2 dr g_b: the weighted counts of region b per shell
    wtot = sum(np.sum(w) for w in wr)  # int d^3x W, footprints integrating to 1
    ones = np.ones(redges.size - 1)
    # \bar{delta}^t = sum_a [int d^2x Theta_a] [sum_r V_r g_a(r) delta^t_a(r)] / int W (V_r = int r^2 dr), with
    # delta^t_a(r) = sum_s Lambda_a(r, s) \bar{delta}_{U_a}(s): \bar{delta}^t = sum_a sum_s w_a(s) \bar{delta}_{U_a}(s), w_a(s) = [int Theta_a]
    # sum_r V_r g_a(r) Lambda_a(r, s) / int W the weights with which the survey mean reads the shell means of template a: a single number,
    # rank one in the sense of the 'outer' response, with radial weights w_a. Write it as few templates as possible.
    # Recap of Template.response, the map Lambda_a(r, s) from the shell means \bar{delta}_{U_a}(s) to the amplitude delta^t_a(r) at template shell r:
    # - ('diag', f): Lambda_a(r, s) = f(r) delta_rs, f = response[1] (RIC: the share of the shuffle part in shell r; 1 for a region
    #   shuffled on its own);
    # - ('dense', L): Lambda_a(r, s) = L(r, s), L = response[1] a full matrix (shell width included);
    # - ('outer', profile, radial_weights): rank one, Lambda_a(r, s) = alpha_a(r) lambda_a(s). The amplitude is a single number,
    #   c_a = sum_s lambda_a(s) \bar{delta}_{U_a}(s), with lambda_a = radial_weights = response[2] (how much each shell s counts in it, e.g.
    #   the fraction of the randoms of an imaging-regression bin in shell s, summing to 1), spread over the template shells with
    #   alpha_a = profile = response[1] (usually ones: the same coefficient at every r, the redshift bin being in g_a = Template.radial).
    merged, rows = {}, []  # rank one: {group: (radial weights, [(map, coefficient)])}; other responses: [(row of Lambda, mean)]
    for it, t in enumerate(ic):
        # int d^2x Theta_a of the map as IC2Model uses it: 1 if non-negative (normalized), else as given (first random subset)
        m = np.atleast_2d(np.asarray(t.angular, dtype='f8'))[0]
        integral = 1. if np.all(m >= 0.) and np.sum(m) > 0. else np.sum(m) * 4. * np.pi / m.size
        if t.kind == 'outer':
            # Lambda_a(r, s) = alpha_a(r) lambda_a(s), lambda_a the template's own radial weights (e.g. the fraction of the randoms of an
            # imaging-regression bin in shell s): w_a(s) = scale_a lambda_a(s), scale_a = [int Theta_a] sum_r V_r g_a(r) alpha_a(r) / int W.
            # Templates of a group share lambda_a (e.g. the maps of one imaging regression): sum_a scale_a \bar{delta}_{U_a} = \bar{delta}_U for the
            # single mean window U = sum_a scale_a U_a, so the whole group gives one template, of mean window that linear combination
            profile, radial_weights = t.response[1:]  # alpha_a(r), lambda_a(s)
            scale = integral * np.sum(vol * t.radial * profile) / wtot
            key = t.group if t.group is not None else ('_single', it)
            weights0, spec = merged.setdefault(key, (radial_weights, []))
            if not np.array_equal(weights0, radial_weights): raise ValueError(f'templates of group {key} must share their response')
            spec += [(m, scale * c) for m, c in t.mean]  # U += scale_a U_a (U_a itself possibly a combination of maps)
        else:
            # diagonal or dense Lambda_a (e.g. the RIC shell means, Lambda_a(r, s) = share(r) delta_rs): w_a(s) differs from one template to
            # the next (for the RIC, the survey fraction of the weighted randoms of region a in shell s, times the share), so each gives its
            # own rank-one template, of mean window U_a and radial weights w_a
            L = np.diag(t.response[1]) if t.kind == 'diag' else t.response[1]  # Lambda_a(r, s) as a matrix
            rows.append(((vol * t.radial) @ L * integral / wtot, t.mean))
    # -W \bar{delta}^t = -sum_b W_b \bar{delta}^t: on every region b, pattern Theta_b and radial profile -g_b (minus: the estimator adds the mean back to
    # what the templates remove), amplitude \bar{delta}^t the same for all r (profile ones), measured with the radial weights w found above
    for ib, reg in enumerate(geometry):
        for key, (radial_weights, spec) in merged.items():
            out.append(Template(reg.angular, -reg.radial, redges, mean=tuple(spec), response=('outer', ones, radial_weights),
                                group=('mean', ib, key)))
        for ir, (row, spec) in enumerate(rows):
            out.append(Template(reg.angular, -reg.radial, redges, mean=spec, response=('outer', ones, row), group=('mean', ib, ir)))
    # W \bar{delta}_W = sum_b W_b sum_jb int d^3x W_jb delta / int W, the survey mean of the density: on region b, profile +g_b, one
    # template per region jb whose mean it reads, of mean window Theta_jb and radial weights V g_jb / int W (the regions read the
    # same mean with different radial weights, so they are not merged)
    out += [Template(reg.angular, reg.radial, redges, mean=other.angular, response=('outer', ones, wr[jb] / wtot), group=('fieldmean', ib, jb))
            for ib, reg in enumerate(geometry) for jb, other in enumerate(geometry)]
    return out


# Model

@dataclass(frozen=True, init=False)
class IC2Model(object):
    r"""
    Survey geometry needed to predict how a mode-removing step biases the measured power spectrum.

    Context. Some steps of the catalog pipeline subtract from the observed density field quantities measured on the data themselves.
    Randoms whose redshifts are drawn from the data remove, in each thin redshift shell, the mean density of the data; imaging weights
    fitted on the data remove the part of the density that correlates with maps of the observing conditions. In both cases the removed
    part is a sum of *templates*: a fixed pattern on the sky and in distance (e.g. "region N, shell 12"), multiplied by a number measured
    from the data (e.g. the mean density of region N in shell 12). The power spectrum of what is left differs from that of the full field,
    by an amount that is linear in the theory power spectrum and is computed exactly here, for a Gaussian field. Everything that depends
    only on the survey geometry and on the templates is computed once, when the model is built; applying a theory is then cheap
    (:func:`compute_smooth2_ic_window`).

    Parameters
    ----------
    geometry : list of Template
        The survey regions (e.g. North, South): ``angular`` the footprint (randoms with the field weights), ``radial`` the randoms density
        per shell. The selection of a region is :math:`W = g(r) \Theta(\hat{x})`, its amplitude carried by ``radial``: non-negative maps
        (footprints, mean windows) are normalized to :math:`\int \Theta = 1`, each random subset on its own; signed maps (e.g. the
        patterns and mean windows of :func:`amr_templates`) are used as given, and must be built from normalized ones. All templates
        (geometry and ``ic``) must share their shells ``redges``, which are the model's.
    ic : list of Template
        What the pipeline removes (:func:`ric_templates`, :func:`amr_templates`, :func:`harmonic_templates`, or any list of templates).
        Weights calibrated on mocks (e.g. SYSNet) are built with :func:`harmonic_templates`, one per region :math:`R`, with
        ``response=('harmonic', radial_weights, removed_fraction, uncorrelated_power)``: each stands for the templates :math:`a = (R, L, M)`
        of pattern :math:`\Theta_R Y_{LM}`, mean window :math:`Y^\star_{LM}` and response :math:`\kappa_R(L) \lambda_R(s)`
        (``removed_fraction`` (lmax + 1,), ``radial_weights`` (nshell,)), plus a part independent of the density, of angular power
        ``uncorrelated_power`` :math:`C^{\perp\perp}_{R, L}` (lmax + 1,). They can be mixed with the other templates (e.g. SYSNet weights
        and the RIC). :func:`harmonic_templates` adds the normalization of the weights to mean 1 over the region, as in the pipeline (a
        harmonic template without it is refused): their survey mean is then zero.
    norm : float
        Normalization of the measured power spectrum (e.g. its ``norm``), so that :math:`\Delta P` is normalized as the measurement. The
        measurement normalizes the data-weighted field, the model :math:`W \delta`, with :math:`W` the selection of ``geometry``: their
        amplitudes differ by :math:`\alpha = w_{\rm sum} / \int d^3x\, W`, and ``norm`` is divided by :math:`\alpha^2` (what both share is
        :math:`(\sum w)^2 / \mathcal{N}`, the power of the window at :math:`k = 0`).
    wsum : float, optional
        Sum of the weights of the data of the measurement, :math:`w_{\rm sum}`. If not given, ``norm`` is taken as already in the units of
        ``geometry`` (normalizing :math:`W \delta`, e.g. :math:`\int d^3x\, W^2` for a toy).
    lmax : int
        Finest angular scale (spherical harmonic degree) kept for the templates: the largest :math:`k` times the largest distance, plus 20;
        capped, with a warning, at :math:`3 N_{\rm side} - 1`, the largest degree the maps resolve.
    gic : bool, default=True
        Add the global integral constraint (GIC), what the estimator removes through :math:`\alpha`, as the last templates
        (:func:`gic_templates`): the survey mean of what the other templates leave, :math:`W (\bar{\delta}_W - \bar{\delta}^{\rm t})`
        (zero for the harmonic templates, normalized over their region). With ``ic=[]``, the GIC alone. ``gic=False``
        with ``ic + gic_templates(geometry, ic)`` is the same model. :math:`\Delta P` is relative to the field without any removal, :math:`W \delta` (the
        plain window convolution); relative to the field with :math:`\alpha` only (the merged arm of the mocks), subtract the model with
        ``ic=[]``.
    deconvolve : bool, default=True
        Remove the HEALPix pixel window from the maps.
    qmax : float, default=0.5
        The largest theory wavenumber that the angular integrals treat exactly. The integrals over the separation of two points on the sky
        use the Gauss-Legendre nodes in :math:`\cos\theta` (:func:`_theta_grid`), and the theory bands of
        :func:`compute_smooth2_ic_window` must stay below ``qmax``.
    ds : float, default=0.25
        Spacing of the separations at which the theory correlation function is tabulated.
    splits : tuple, default=(0, 1, 2)
        Which independent subsets of randoms are used for (template pattern, region footprint / first mean window, second mean window), so
        that a random is never paired with itself (which would add the randoms' own shot noise to the prediction).
    lexact : int, default=100
        Template degree above which the field x template pair counts use the narrow-window approximation (``iter=0`` only). For
        :math:`L' >` ``lexact``, the coupling :math:`C_{L'l}` of the degree-:math:`L'` part of the pattern (times the field footprint) to
        degree :math:`l` of the mean window is put at :math:`l = L'`. Its sum over :math:`l` is kept exact. This sum is the zero-separation
        term :math:`\sum_l (2l + 1) C_{L'l} = \int d^2n\, \Theta_b \Theta_{a, L'} U_a`, which equals :math:`(2L' + 1)` times the cross power
        of :math:`\Theta_a` and :math:`\Theta_b U_a` at :math:`L'`. The approximation holds because the coupling spreads over
        :math:`|l - L'|` no larger than the bandwidth of the footprints, and the theory, read at :math:`k_\perp \simeq l / r`, changes little
        over that range when :math:`L'` is well above the bandwidth (the flat-sky, distant-observer limit). With ``None``, all degrees are
        exact. With 100, the B(k) IC window of the DR2 LRG NGC with the angular cut is within 0.003 sigma_DR2 of the exact one (0.006 with
        50, 0.001 with 200).
    iter : int, default=0
        Jacobi iterations of the HEALPix analysis (``healpy.map2alm``) of the products of maps in the pair-count functions of the field
        and the templates, one per template pattern, degree and region, the dominant cost of the model: each iteration adds a synthesis and
        an analysis. With 0, the analysis is the sum over the pixels, the same quadrature as the zero-separation pairs (``auto_pairs``); 3
        changes the windows by ~2e-4 (relative) and doubles the time of the model.
    mpicomm : MPI communicator, optional
        Split the costly loops (over the template patterns, and over the mean windows for the harmonic x regular coupling) over the MPI
        ranks, the results summed over them; all ranks get the same model.
    cache : dict, optional
        Shared by several models (e.g. those of the power spectrum and bispectrum windows of one measurement, or of the templates of the
        imaging weights alone): the field x template pair-count functions, the dominant cost, keyed by the content of the three maps (field
        footprint, template pattern, mean window) and the options that change them (``splits``, ``deconvolve``, ``iter``, ``nside``), each
        computed once, for the largest ``lmax`` asked (a smaller one takes its first degrees). The same on all MPI ranks.

    Attributes
    ----------
    redges : array (nshell + 1,)
        The shells of the templates.
    geometry, norm, lmax, theta, qmax, ds, splits
        As the parameters (``qmax`` None for a given ``theta``).
    gic, deconvolve, iter, lexact, mpicomm, cache
        As the parameters, so that a model of the same geometry can be built from this one (e.g. that of :math:`\alpha` alone, the
        reference of the shot noise of the removal in :func:`compute_smooth3_ic_window`).
    wtheta : array
        Quadrature weights of :math:`d\theta \sin\theta` at ``theta``.
    separations : array
        Separations, spaced by ``ds``, at which the theory correlation function multipoles are tabulated, from 0 to beyond the largest
        distance between two shells.
    removed : dict
        ``{name: list of Template}``, the removed fields of Eq. 126 [eq:ric_cross_auto], the field being :math:`\delta^{\rm f} = W \delta`.
        ``'t'``: the removed field :math:`\delta^{\rm t}`, the templates of the pipeline and, unless ``gic=False``, the :math:`\alpha`
        template, :math:`W \bar{\delta}_W` (one template per region and region whose mean it reads) and :math:`-W \bar{\delta}^{\rm t}` (one per
        region and group of rank-one templates or other template); ``'h'``: the templates with a harmonic response, also part of
        :math:`\delta^{\rm t}`.
    pairs : dict
        Precomputed geometric factors, one entry per pair of fields whose cross power spectrum is needed (theory independent):

        - ``('f', 't')``: the full field against the removed field. ``cross_pairs`` (nregion, ngroup, lmax + 1, ntheta) counts, at each angular
          separation, the pairs (point of a region, point used to measure a template), resolved by the angular scale of the template's sky
          pattern: it fixes how much of the field correlates with each template. It is only the angular factor of the kernel
          :math:`K^{ba}_{L'}(r, s) = \int d\theta\, \Pi^{ba}_{L'}(\theta)\, \xi(r, s, \theta)` of Eq. 132 [eq:ric_field_removed]; the distances
          (:math:`\xi`, then :math:`g_b(r)`, :math:`g_a(r')`, :math:`\Lambda_a(r', s)`, giving :math:`S^{\rm ft}_{L'}(r, r')`) enter later, in
          :func:`compute_smooth2_ic_window`. The ``lmax + 1`` axis is the degree :math:`L' = 0..\,lmax` of :math:`S_{L'}(r, r')` (Eq. 130
          [eq:ric_poles]): only the degree-:math:`L'` part of the pattern, :math:`\sum_{M'} \Theta_{a, L'M'} Y_{L'M'}`, is kept at the field point; :math:`L'`
          enters the multipoles through :math:`j_{L'}(kr')`, negligible beyond :math:`L' \sim k r'`, hence ``lmax``. The degree of the pair
          counts themselves is summed into ``ntheta``. ``auto_pairs`` (same shape without ``ntheta``) is the same at zero separation, for the shot
          noise. ``groups`` lists the templates that share their radial behaviour and are summed together.
        - ``('t', 't')``: the removed field against itself, one entry per pair of templates (not per group), ``n1 = n2 = len(removed['t'])``:
          the regular templates of ``ic`` plus, if ``gic``, the :math:`\alpha` template (nregion x (nregion + one per group of
          ``'outer'`` templates + one per ``'diag'`` / ``'dense'`` template)). ``cross_pairs`` (n1, n2, ntheta) counts, at each angular separation,
          the pairs of points used to measure two templates: it fixes how the measured template numbers correlate with each other;
          ``auto_pairs`` (n1, n2) is the same at zero separation, for the shot noise; ``C`` (n1, n2, 3 nside) is the overlap of the two
          templates' sky patterns at each degree :math:`L'` up to that of the maps, :math:`3 n_{\rm side} - 1`,
          :math:`C_{L'}[\Theta_{a_1}, \Theta_{a_2}]`: the windows use :math:`L' \leq` ``lmax``, the excess of the window of shuffled
          randoms (:func:`compute_smooth2_ic_window_excess`) all degrees.
        - ``('f', 'h')``, ``('h', 'h')``, ``kind='harmonic'``: ``M`` (nregion, nh, lmax + 1, lmax + 1) and (npairs, lmax + 1, lmax + 1), how the
          footprints mix the angular modes of the field and of the harmonic templates: last two axes (:math:`L'`, :math:`L`), the degree of
          the pair and that of the removed mode, both ``0..lmax``. ``('h', 'h')`` has all pairs of harmonic templates (``index``), as they
          all read the same density, and ``same`` (npairs,) marks the pairs that describe the same weights, which share
          :math:`C^{\perp\perp}`.
        - ``('h', 't')``, ``kind='harmonic'``: ``N`` (nh, nt, lmax + 1, lmax + 1), how the angular modes the harmonic templates remove
          (degree :math:`L`) reach a regular template, through its mean window, at degree :math:`L'` of the pair:
          :math:`N^{Ra}_{L'L} = C_{L'}[\Theta_R \sum_M U_{a, LM} Y_{LM}, \Theta_a]`, with the degree-:math:`L` part of the mean window.
    """
    redges: np.ndarray
    geometry: list
    removed: dict
    norm: float
    lmax: int
    theta: np.ndarray
    lexact: int
    wtheta: np.ndarray
    qmax: float
    ds: float
    splits: tuple
    separations: np.ndarray
    pairs: dict
    cross: bool = False
    gic: bool = True
    deconvolve: bool = True
    iter: int = 0
    mpicomm: object = None
    cache: dict = None

    def __init__(self, geometry: list, ic: list, norm: float, lmax: int, wsum: float=None, gic: bool=True,
                 deconvolve: bool=True, qmax: float=0.5, ds: float=0.25, splits: tuple=(0, 1, 2), iter: int=0, lexact: int=100, mpicomm=None,
                 cache: dict=None):
        import hashlib
        import healpy as hp
        t0 = time.time()
        if iter != 0: lexact = None  # the narrow-window approximation is that of the pixel-sum products (iter=0)
        # One leg (auto power spectrum), or two legs A and B (cross power spectrum, e.g. two tracers, or two weightings of one catalog), given
        # as pairs: geometry = (geometry_A, geometry_B), ic = (ic_A, ic_B), wsum = (wsum_A, wsum_B)
        cross = isinstance(geometry, tuple)
        if cross:
            if not (len(geometry) == 2 and isinstance(ic, tuple) and len(ic) == 2):
                raise ValueError('cross power spectrum: geometry and ic must both be pairs (leg A, leg B)')
            if wsum is not None and not (isinstance(wsum, tuple) and len(wsum) == 2): raise ValueError('cross power spectrum: wsum must be a pair')
            legs_geometry, legs_ic = tuple(list(g) for g in geometry), tuple(list(t) for t in ic)
            legs_wsum = wsum if wsum is not None else (None, None)
        else:
            legs_geometry, legs_ic, legs_wsum = (list(geometry),), (list(ic),), (wsum,)
        redges = check_common_redges(geometry=sum(legs_geometry, []), ic=sum(legs_ic, []))  # everything radial is tabulated on these shells
        for leg_ic in legs_ic:
            normalized = {t.group[1] for t in leg_ic if _is_harmonic_normalization(t)}
            if any(t.kind == 'harmonic' and id(t) not in normalized for t in leg_ic):
                raise ValueError('a harmonic template must come with the normalization of the weights to mean 1 over its region: build it with harmonic_templates')
        # Global integral constraint (gic=True, gic_templates): alpha, read on the final catalog, removes the survey mean of what the other
        # templates leave, as rank-one templates added last. The field is then W delta, the plain window convolution: Delta P includes the GIC
        # (with ic=[], it is the GIC alone). Built first: the survey means of harmonic templates have their own mean windows. One alpha per leg
        legs_alpha = tuple(gic_templates(leg_geometry, leg_ic) if gic else [] for leg_geometry, leg_ic in zip(legs_geometry, legs_ic))
        # The sky maps ready for the model, {id(array): (alms, maps, integrals)}, with one entry per random subset. Non-negative maps
        # (footprints, mean windows) are normalized to int Theta = 1, and signed maps are kept as given. The pixel window is deconvolved,
        # and the maps are resynthesized from the deconvolved harmonics. The integrals are those of the input maps. Rank i % size processes
        # array i and broadcasts it, so that all ranks hold the same bits
        maps = {}
        all_templates = sum(legs_geometry, []) + sum(legs_ic, []) + sum(legs_alpha, [])
        arrays = list({id(arr): arr for arr in [t.angular for t in all_templates] + [m for t in all_templates if t.mean is not None for m, _ in t.mean]}.values())
        rank, size = (0, 1) if mpicomm is None else (mpicomm.rank, mpicomm.size)
        for iarr, arr in enumerate(arrays):
            subsets = np.atleast_2d(np.asarray(arr, dtype='f8'))  # the random subsets, (nsplit, npix)
            nside = hp.npix2nside(subsets.shape[-1])
            pixwin = hp.pixwin(nside, lmax=3 * nside - 1)
            alms, ms, integrals = [], [], []
            for m in subsets:
                # int d^2x Theta = 1 for non-negative maps (footprints, mean windows: the amplitude of W = g Theta is in g, a mean window averages)
                if np.all(m >= 0.) and np.sum(m) > 0.: m = m / np.sum(m) * m.size / (4. * np.pi)
                integrals.append(np.sum(m) * 4. * np.pi / m.size)
                if iarr % size != rank:  # another rank's array: buffers for its broadcast
                    alms.append(np.empty(hp.Alm.getsize(3 * nside - 1), dtype='c16'))
                    ms.append(np.empty(m.size, dtype='f8'))
                    continue
                alm = hp.map2alm(m, lmax=3 * nside - 1)
                if deconvolve:  # pixel window (notes, Sec. V E, "Numerical evaluation", maps)
                    alm = hp.almxfl(alm, 1. / pixwin)
                    m = hp.alm2map(alm, nside, lmax=3 * nside - 1)
                alms.append(np.ascontiguousarray(alm, dtype='c16'))
                ms.append(np.ascontiguousarray(m, dtype='f8'))
            maps[id(arr)] = (alms, ms, integrals)
        if size > 1:  # broadcast the raw buffers, which avoids pickled copies
            for iarr, arr in enumerate(arrays):
                for alm, m in zip(*maps[id(arr)][:2]):
                    mpicomm.Bcast(alm, root=iarr % size)
                    mpicomm.Bcast(m, root=iarr % size)
        logger.info(f'sky maps: {len(maps)} arrays processed (normalization, harmonic analysis, pixel window) over {size} ranks in {time.time() - t0:.0f} s')

        def get(arr, split):  # (alm, map) of a random subset of a map (the first one if there are fewer)
            alms, ms, _ = maps[id(arr)]
            split = split if split < len(alms) else 0
            return alms[split], ms[split]

        nside = hp.npix2nside(get(legs_geometry[0][0].angular, 0)[1].size)
        if lmax > 3 * nside - 1:  # the maps resolve degrees up to 3 nside - 1 only
            logger.warning(f'lmax = {lmax} capped at 3 nside - 1 = {3 * nside - 1} (nside = {nside} of the maps): the angular modes above are not modelled')
            lmax = 3 * nside - 1
        lm, pixarea = 3 * nside - 1, 4. * np.pi / (12 * nside**2)
        # the integrals over the pair separations run over theta, with weights wtheta of dtheta sin(theta)
        # the Gauss-Legendre nodes in cos(theta), exact for pair counts of degree <= lm and theory bands up to qmax
        theta, wtheta = _theta_grid(lm, redges[-1], qmax, method='gauss')
        s0, s1, s2 = splits
        # separations at which the theory xi_ell(s) is tabulated: up to the largest distance between two shells, plus margin
        separations = np.arange(0., redges[-1] + redges[-2] + 4. * ds, ds)
        # the measured normalization, of the data-weighted fields, in the units of W delta: divided by alpha_A alpha_B (alpha^2 for one leg)
        for leg_geometry, leg_wsum in zip(legs_geometry * (1 if cross else 2), legs_wsum * (1 if cross else 2)):
            if leg_wsum is None: continue
            integral = sum(np.sum((np.diff(np.asarray(redges) ** 3) / 3.) * reg.radial) for reg in leg_geometry)  # int d^3x W, footprints integrating to 1
            norm = norm * (integral / leg_wsum)
        attrs = dict(redges=redges, geometry=legs_geometry if cross else legs_geometry[0], norm=float(norm), lmax=lmax, theta=theta, wtheta=wtheta, qmax=qmax, lexact=lexact, ds=float(ds),
                     splits=tuple(splits), separations=separations, cross=cross, gic=gic, deconvolve=deconvolve, iter=iter, mpicomm=mpicomm,
                     cache=cache)

        # Nothing here depends on the data realization. A template is not given by its measured amplitude delta^t_a but by how that amplitude
        # is obtained from the density: delta^t_a(r) = int ds Lambda_a(r, s) \bar{delta}_{U_a}(s), \bar{delta}_{U_a}(s) = int d^2x U_a delta(s x) the
        # mean of the density over the mean window U_a in shell s. This is linear in delta, and the model only needs the linear map
        # (U_a, Lambda_a): for a Gaussian field, the expected power spectrum of what is removed is a quadratic form of that map with the theory
        # correlation function. For two legs, the density of each leg is its own (two tracers) or the same (two weightings): all terms are
        # then linear in the cross correlation function of the two legs.
        legs_removed = []
        for leg_ic, leg_alpha in zip(legs_ic, legs_alpha):
            leg_removed = {'t': [t for t in leg_ic if t.kind != 'harmonic'] + leg_alpha}
            harmonic = [t for t in leg_ic if t.kind == 'harmonic']  # calibrated harmonic responses, handled at the end
            if harmonic: leg_removed['h'] = harmonic
            legs_removed.append(leg_removed)
        # the field of leg A against what is removed from leg B, and vice versa; one leg: the same
        (geometry_a, removed_a), (geometry_b, removed_b) = (zip(legs_geometry, legs_removed) if cross else [(legs_geometry[0], legs_removed[0])] * 2)
        pairs = {}

        # Mean windows. Template.mean stores a mean window U_a as a linear combination of maps, ((map, coefficient), ...): a single map for
        # most templates (e.g. a shuffle region), several for the survey means of a group of rank-one templates built above
        # (U = sum_a scale_a U_a) or for imaging-regression templates. The maps were processed one by one (IC2Model.__init__: normalized if
        # non-negative, pixel window removed), and harmonic transforms are linear, so the harmonic coefficients and the map of the combination
        # are the same combination of those of its maps. A mean window is used by several templates and regions: built once per random subset.
        means = {}  # cache: {(mean key, split): (alm, map)}
        mean_key = lambda spec: tuple((id(m), c) for m, c in spec)  # identifies a mean window: its maps (by identity) and coefficients

        def get_mean(spec, split):  # (alm, map) of the mean window spec = ((map, coefficient), ...) from random subset split
            key = (mean_key(spec), split)
            if key not in means:
                alms, ms = zip(*[get(m, split) for m, _ in spec])  # each map, processed
                coefficients = np.array([[c for _, c in spec]])
                means[key] = (_combine_maps(coefficients, alms)[0], _combine_maps(coefficients, ms)[0])  # sum_i c_i map_i, each map read once
            return means[key]

        # Geometric factors of the regular templates (all but the harmonic ones), theory independent. Each term of Delta P, ('f', 't') and
        # ('t', 't'), correlates the density at the directions n seen by one field with the density at the directions m
        # seen by the other, e.g. a point of region b with a point of the mean window U_a over which a template amplitude is measured. The
        # theory xi only depends on the angle theta between n and m (and on the two distances), so all the sky geometry reduces to one function
        # of theta: the two sky maps phi(n), psi(m) multiplied and integrated over all pairs of directions at angle theta,
        #     Pi^{phi psi}(theta) dtheta = int d^2n d^2m phi(n) psi(m) [angle(n, m) in dtheta],
        # (the pair-count function: with maps of randoms, the weighted number of random pairs at that separation). It follows from the cross
        # angular power of the two maps, C^{phi psi}_l (pair_counts below). The theory enters later, in compute_smooth2_ic_window:
        # xi^{phi psi}(r, s) = int dtheta Pi^{phi psi}(theta) xi(r, s, theta).
        wtheta = jnp.asarray(wtheta)  # dtheta sin(theta): the measure of the integrals over theta

        # Pi^{phi psi}(theta) dtheta sin(theta): the number of phi--psi pairs at angle theta, 2 pi sum_l (2l + 1) C^{phi psi}_l L_l(cos theta), with
        # which the shell kernels xi^{phi psi}(r, s) are one integral over theta (Eq. 131; Sec. V E, "Numerical evaluation", shell kernels)
        def pair_counts(cls):  # dtheta sin(theta) 2 pi sum_l (2l + 1) C_l L_l(cos theta), (..., lmax + 1) -> (..., ntheta)
            cls = jnp.asarray(cls)
            ell = jnp.arange(cls.shape[-1])
            return np.asarray(wtheta * (2. * np.pi * ((2 * ell + 1) * cls) @ _legendre_matrix(cls.shape[-1] - 1, np.cos(theta))))

        contents = {}  # {id(array): hash of its content}, for the cache keys

        def field_template_pairs(geometry, templates):
            # Field x removed (Eq. 132 [eq:ric_field_removed]). The field in region b correlates with template a through the points of the mean
            # window U_a, where the template's amplitude is measured; at degree L' of the template leg (S_{L'}, Eq. 130), only the degree-L' part
            # of the pattern Theta_a enters. With the two sky maps
            #     phi = Theta_b sum_M' Theta_{a, L'M'} Y_{L'M'},   psi = U_a,
            # the code below computes, for each region b, template a and degree L' (theory independent; summed over the templates of a group):
            #     C^{phi psi}_l = sum_m phi_lm psi*_lm / (2l + 1), their cross angular power  -> cross_pairs = pair_counts(C^{phi psi}),
            #                                                                                   the pair-count function of phi and psi;
            #     int d^2n phi psi, the pairs at zero separation (shot noise)                   -> auto_pairs.
            # The theory enters in compute_smooth2_ic_window, which integrates cross_pairs against xi(r, s, theta). One SHT per pattern and degree L'. The
            # three maps come from different random subsets (s0: Theta_a, s1: Theta_b, s2: U_a), so that no random pairs with itself
            needed = {}  # each pattern once: {id(Theta_a): (Theta_a, {(region b, mean window key): mean window})}
            for t in templates:
                entry = needed.setdefault(id(t.angular), (t.angular, {}))
                for ib in range(len(geometry)): entry[1][ib, mean_key(t.mean)] = t.mean
            # cache keys: the content of the maps (the same maps of another model, built anew, share them) and the options that change them
            def content(arr):
                if id(arr) not in contents: contents[id(arr)] = hashlib.sha1(np.ascontiguousarray(arr, dtype='f8').tobytes()).hexdigest()
                return contents[id(arr)]

            options_key = (tuple(splits), bool(deconvolve), iter, nside, lexact)
            cache_key = lambda ib, pattern, spec: ('K', content(geometry[ib].angular), content(pattern), tuple((content(m), c) for m, c in spec), options_key)
            shared = cache if cache is not None else {}
            # {(b, id(Theta_a), mean key): (C^{phi psi}_l for each L' (lmax + 1, lm + 1), int phi psi for each L' (lmax + 1,))}
            cls = {}
            missing = [(pattern, region_means) for pattern, region_means in needed.values()
                       if any(cache_key(ib, pattern, spec) not in shared or shared[cache_key(ib, pattern, spec)][1].size < lmax + 1
                              for (ib, mk), spec in region_means.items())]
            computed = {}  # this rank's patterns: {cache key: (cl, auto)}
            # the time spent in the ring sums, in the sums over the rings and in the products with the mean windows
            timing = {'ring sums': 0., 'Legendre sums': 0., 'mean windows': 0.}
            mean_windows = {'computed': 0, 'distinct': set()}
            if iter == 0 and missing:
                # the ring and Legendre sums run on the GPU if there is one, and with numpy otherwise (JAX in 64-bit mode either way, for the table)
                xp = jnp if jax.config.jax_enable_x64 and jax.default_backend() == 'gpu' else np
                # the first pixel, the number of pixels and the azimuth of the first pixel of each ring (RING ordering)
                ring_start, ring_size, _, _, ring_shifted = hp.ringinfo(nside, np.arange(1, 4 * nside))
                ring_phi0 = np.where(ring_shifted, np.pi / ring_size, 0.)
                # the table lambda_lm(theta_ring), (m, ring, l), holds one matrix per order m and is cached on the device
                table = xp.asarray(_ring_legendre(nside, lm))
                # For real maps, sum_{m=-l}^{l} phi_lm U*_lm = sum_{m >= 0} w_m Re(phi_lm U*_lm), with w_0 = 1 and w_{m > 0} = 2. The
                # coefficients of the mean windows are therefore laid out as (m, l) and multiplied by w_m
                ell, emm = hp.Alm.getlm(lm)
                order_weights = np.where(emm > 0, 2., 1.)
                # the degrees L' <= lexact are exact (all of them if lexact is None), and those above use the narrow-window approximation
                n_exact = lmax + 1 if lexact is None else min(lmax, int(lexact)) + 1
                pattern_table = xp.transpose(table[:n_exact, :, :n_exact], (2, 1, 0))  # lambda_{L'M}(theta_ring), (L', ring, M >= 0)
                # The ring sums of each field footprint are B_b(ring, k) = sum_{n in ring} pixarea Theta_b(n) e^{-ik varphi_n}, for k from
                # -(n_exact - 1) to lm + n_exact - 1. Since Theta_b is real, B_b(ring, -k) = B_b*(ring, k)
                t1 = time.time()
                ring_sums = {}
                frequencies = np.arange(lm + n_exact)  # k >= 0
                for ib in sorted(set(ib for _, region_means in missing for ib, _ in region_means)):
                    footprint = get(geometry[ib].angular, s1)[1] * pixarea
                    positive = np.empty((ring_start.size, frequencies.size), dtype='c16')
                    for iring, (start, size, phi0) in enumerate(zip(ring_start, ring_size, ring_phi0)):
                        # the pixels of a ring sit at varphi_j = phi0 + 2 pi j / size, so that the ring sum at k is e^{-ik phi0} times the
                        # discrete Fourier transform at k modulo size
                        positive[iring] = np.fft.fft(footprint[start:start + size])[frequencies % size] * np.exp(-1j * frequencies * phi0)
                    ring_sums[ib] = xp.asarray(np.concatenate([np.conj(positive[:, n_exact - 1:0:-1]), positive], axis=1))
                # The convolution runs over the orders M of the pattern, by blocks of 64. It reads B_b(ring, m - M) for m <= lm at index
                # m - M + n_exact - 1
                orders = np.arange(-(n_exact - 1), n_exact)
                order_blocks = [orders[start:start + 64] for start in range(0, orders.size, 64)]
                shifts = [xp.asarray(np.arange(lm + 1)[None, :] - block[:, None] + n_exact - 1) for block in order_blocks]
                timing['ring sums'] += time.time() - t1
            for ipat, (pattern, region_means) in enumerate(missing):  # one template pattern Theta_a at a time
                if mpicomm is not None and ipat % mpicomm.size != mpicomm.rank: continue  # another rank's pattern
                alm_a = get(pattern, s0)[0]  # the harmonic coefficients Theta_{a, LM} of the pattern, from random subset s0
                # For each (region b, mean window) that this pattern is used with, the output holds C^{phi psi}_l and the zero-separation
                # term, for each L'
                out = {(ib, mk): (np.zeros((lmax + 1, lm + 1)), np.zeros(lmax + 1)) for ib, mk in region_means}
                if iter == 0:
                    # With iter=0, the analysis of phi = Theta_b Theta_{a, L'} is the pixel sum phi_lm = sum_rings lambda_lm(theta_ring)
                    # sum_{n in ring} pixarea phi(n) e^{-im varphi_n}, since Y_lm = lambda_lm(theta) e^{im varphi}. On a ring, the degree-L' part
                    # of the pattern is Theta_{a, L'} = sum_{|M| <= L'} A_{L'M} e^{iM varphi}, with A_{L'M} = Theta_{a, L'M} lambda_{L'M}(theta_ring)
                    # and A_{L',-M} = A*_{L'M}. The ring sums of phi are therefore the convolution sum_M A_{L'M} B_b(ring, m - M) with the ring
                    # sums of the footprint. The sums over the rings are then one matrix product per order m, for all L' <= lexact and l <= lm.
                    # A mean window U_a enters only through its own coefficients, as (2l + 1) C^{phi psi}_l = sum_m phi_lm U*_lm
                    degrees = np.arange(n_exact)
                    coefficients = np.where(degrees[None, :] <= degrees[:, None],  # Theta_{a, L'M}, (L', M >= 0), set to zero for M > L'
                                            alm_a[np.minimum(degrees[None, :] * (2 * lm + 1 - degrees[None, :]) // 2 + degrees[:, None], alm_a.size - 1)], 0.)
                    positive = xp.asarray(coefficients)[:, None, :] * pattern_table  # A_{L'M}, (L', ring, M >= 0)
                    pattern_rings = xp.concatenate([xp.conj(positive[..., :0:-1]), positive], axis=-1)  # M runs from -(n_exact - 1), (L', ring, 2 n_exact - 1)
                    del positive
                    for ib in sorted(set(ib for ib, _ in region_means)):  # each region b the field is in
                        t1 = time.time()
                        leg = 0.
                        for block, shift in zip(order_blocks, shifts):
                            columns = slice(block[0] + n_exact - 1, block[-1] + n_exact)
                            leg = leg + xp.matmul(xp.transpose(pattern_rings[..., columns], (1, 0, 2)), ring_sums[ib][:, shift])  # (ring, L', m)
                        leg = xp.transpose(leg, (2, 1, 0))  # the ring sums of phi pixarea, (m, L', ring)
                        if xp is jnp: leg.block_until_ready()
                        timing['ring sums'] += time.time() - t1
                        t1 = time.time()
                        phi_real, phi_imag = leg.real @ table, leg.imag @ table  # phi_lm, (m, L', l)
                        del leg
                        if xp is jnp: phi_imag.block_until_ready()
                        timing['Legendre sums'] += time.time() - t1
                        t1 = time.time()
                        footprint = get(geometry[ib].angular, s1)[1]  # Theta_b, random subset s1
                        for (jb, mk), spec in region_means.items():  # each mean window U_a used with this pattern and region b
                            if jb != ib: continue
                            alm_U, map_U = get_mean(spec, s2)  # psi = U_a, from random subset s2 (a merged mean window is a linear combination of maps)
                            mean_windows['computed'] += 1
                            mean_windows['distinct'].add(mk)
                            mean_real, mean_imag = np.zeros((2, lm + 1, lm + 1))
                            mean_real[emm, ell], mean_imag[emm, ell] = order_weights * alm_U.real, order_weights * alm_U.imag
                            # (2l + 1) C^{phi psi}_l for each L' <= lexact, (n_exact, lm + 1)
                            cross = np.asarray(xp.einsum('mLl,ml->Ll', phi_real, xp.asarray(mean_real)) + xp.einsum('mLl,ml->Ll', phi_imag, xp.asarray(mean_imag)))
                            out[ib, mk][0][:n_exact] = cross / (2 * np.arange(lm + 1) + 1)
                            # The pairs at zero separation, int d^2n phi psi, give the shot noise: the same galaxy can be in the field and in the
                            # mean, which adds N delta_D(r - s) / r^2 int phi psi to K^{ba}_{L'} (Eq. 137, "Shot noise"). This pixel sum equals
                            # sum_l (2l + 1) C^{phi psi}_l, because the mean window is band-limited to lm (deconvolve=True resynthesizes its map
                            # from its coefficients)
                            out[ib, mk][1][:n_exact] = cross.sum(axis=-1)
                            if n_exact <= lmax:
                                # Above lexact, the narrow-window approximation puts C_{L'l} at l = L' with its exact sum. That sum is
                                # int Theta_b Theta_{a, L'} U_a = sum_M Theta_{a, L'M} (Theta_b U_a)*_{L'M} = (2L' + 1) C_{L'}[Theta_a, Theta_b U_a],
                                # with the pixel sum as analysis (no iteration)
                                alm_product = hp.map2alm(footprint * map_U, lmax=lm, iter=0)
                                cross = hp.alm2cl(alm_a, alm_product)[n_exact:lmax + 1]
                                high = np.arange(n_exact, lmax + 1)
                                out[ib, mk][0][high, high] = cross
                                out[ib, mk][1][n_exact:] = (2 * high + 1) * cross
                        timing['mean windows'] += time.time() - t1
                        del phi_real, phi_imag
                    del pattern_rings
                for Lp in (range(lmax + 1) if iter != 0 else []):  # degree L' of S_{L'}(r, r') (Eq. 130), angular factor only; lmax set by the largest k r
                    # sum_M' Theta_{a, L'M'} Y_{L'M'}: the degree-L' part of the pattern, as a map; synthesized up to degree L' only (the same
                    # map, the cost of the synthesis growing with the degree)
                    alm_Lp = hp.almxfl(hp.resize_alm(alm_a, lm, lm, Lp, Lp), np.eye(Lp + 1)[Lp])
                    pattern_Lp = hp.alm2map(alm_Lp, nside, lmax=Lp)
                    for ib in sorted(set(ib for ib, _ in region_means)):  # each region b the field is in
                        # phi = Theta_b sum_M' Theta_{a, L'M'} Y_{L'M'}: footprint of b (random subset s1) times the degree-L' part of the pattern, on the pixels
                        prod = get(geometry[ib].angular, s1)[1] * pattern_Lp
                        alm_prod = hp.map2alm(prod, lmax=lm, iter=iter)  # phi_{lm}, all degrees l (the product mixes degrees)
                        for (jb, mk), spec in region_means.items():  # each mean window U_a used with this pattern (and region b)
                            if jb != ib: continue
                            alm_U, map_U = get_mean(spec, s2)  # psi = U_a, from random subset s2 (a merged mean window is a linear combination of maps)
                            # C^{phi psi}_l = sum_m phi_{lm} psi*_{lm} / (2l + 1): turned into the pair-count function of phi and psi at each
                            # angle theta by pair_counts, then into K^{ba}_{L'}(r, s) with the theory xi in compute_smooth2_ic_window
                            out[ib, mk][0][Lp] = hp.alm2cl(alm_prod, alm_U)
                            # pairs at zero separation, int d^2n phi psi: the shot noise, which adds N delta_D(r - s) / r^2 int phi psi to
                            # K^{ba}_{L'} (Eq. 137, "Shot noise"; the same galaxy in the field and in the mean)
                            out[ib, mk][1][Lp] = np.sum(prod * map_U) * pixarea
                for (ib, mk), spec in region_means.items(): computed[cache_key(ib, pattern, spec)] = out[ib, mk]
                logger.info(f'pair-count functions: template pattern {ipat + 1} / {len(missing)} ({time.time() - t0:.0f} s)')
            if missing:
                logger.info(f'pair-count functions, this rank: ' + ', '.join(f'{name} {value:.0f} s' for name, value in timing.items())
                            + f'; mean windows: {mean_windows["computed"]} products with {len(mean_windows["distinct"])} distinct ones')
            if len(missing) < len(needed): logger.info(f'pair-count functions: {len(needed) - len(missing)} / {len(needed)} template patterns from the cache')
            # every rank gets all patterns' functions (from the other ranks, and the cache)
            if mpicomm is not None:
                for part in mpicomm.allgather(computed): computed.update(part)
            shared.update(computed)
            for pattern, region_means in needed.values():
                for (ib, mk), spec in region_means.items():
                    c, tr = shared[cache_key(ib, pattern, spec)]
                    cls[ib, id(pattern), mk] = (c[:lmax + 1], tr[:lmax + 1])
            # templates of a group share g_a and Lambda_a: S^ft is linear in K^{ba}, so their cls add
            groups = {}
            for t in templates: groups.setdefault(t.group if t.group is not None else ('_single', id(t)), []).append(t)
            groups = [(members[0], members) for members in groups.values()]
            cl, auto = np.zeros((len(geometry), len(groups), lmax + 1, lm + 1)), np.zeros((len(geometry), len(groups), lmax + 1))
            for ib in range(len(geometry)):
                for ig, (_, members) in enumerate(groups):
                    for t in members:
                        key = (ib, id(t.angular), mean_key(t.mean))
                        c, tr = cls[key]
                        cl[ib, ig] += c
                        auto[ib, ig] += tr
            return dict(kind='K', groups=groups, cross_pairs=pair_counts(cl), auto_pairs=auto)

        def template_template_pairs(templates1, templates2):
            # This is the removed x removed term, Eq. 133 [eq:ric_removed_removed]. Its shell kernel is xi^{uu'} = xi^{phi psi} for phi = U_a
            # and psi = U_a', so it needs the pair counts of the mean windows. The patterns enter through sum_M Theta_{a, L'M} Theta*_{a', L'M}
            # = (2L' + 1) C^{Theta_a Theta_a'}_{L'}, and int U_a U_a' gives the shot noise.
            # All pairs are computed at once. For real maps, (2l + 1) C^{fg}_l = f_l0 g_l0 + 2 sum_{m > 0} Re(f_lm g*_lm), as in hp.alm2cl.
            # The coefficients are therefore scaled by sqrt(2) for m > 0 and sorted by degree, and each degree l is one real matrix product
            # of the stacked templates
            ell, emm = hp.Alm.getlm(lm)

            def cross_cls(alms1, alms2, ellmax):  # return C^{fg}_l for all pairs (f, g), (n1, n2, ellmax + 1)
                keep = np.flatnonzero(ell <= ellmax)
                keep = keep[np.argsort(ell[keep], kind='stable')]
                scale = np.where(emm[keep] > 0, np.sqrt(2.), 1.)
                stacked = [np.array(alms)[:, keep].T * scale[:, None] for alms in (alms1, alms2)]  # (n_alm, n), contiguous per degree
                (real1, imag1), (real2, imag2) = [(np.ascontiguousarray(arr.real), np.ascontiguousarray(arr.imag)) for arr in stacked]
                bounds = np.concatenate([[0], np.cumsum(np.bincount(ell[keep], minlength=ellmax + 1))])
                out = np.empty((len(alms1), len(alms2), ellmax + 1))
                for degree in range(ellmax + 1):
                    block = slice(bounds[degree], bounds[degree + 1])
                    out[..., degree] = (real1[block].T @ real2[block] + imag1[block].T @ imag2[block]) / (2 * degree + 1)
                return out

            means1, means2 = [get_mean(a1.mean, s1) for a1 in templates1], [get_mean(a2.mean, s2) for a2 in templates2]
            cl = cross_cls([U[0] for U in means1], [U[0] for U in means2], lm)
            # to the degree of the maps: the windows use L' <= lmax, the excess of the window of shuffled randoms all degrees
            C = cross_cls([get(a1.angular, s0)[0] for a1 in templates1], [get(a2.angular, s1)[0] for a2 in templates2], lm)
            auto = np.array([U[1] for U in means1]) @ np.array([U[1] for U in means2]).T * pixarea
            return dict(kind='M', cross_pairs=pair_counts(cl), auto_pairs=auto, C=C)

        # ('f', 't'): the field of leg A against the templates of leg B; ('t', 'f') (two legs only): the field of leg B against the templates of
        # leg A, for P^tf (one leg: the transpose of ('f', 't')); ('t', 't'): the templates of leg A against those of leg B
        if removed_b['t']: pairs['f', 't'] = field_template_pairs(geometry_a, removed_b['t'])
        if cross and removed_a['t']: pairs['t', 'f'] = field_template_pairs(geometry_b, removed_a['t'])
        if removed_a['t'] and removed_b['t']:
            t1 = time.time()
            pairs['t', 't'] = template_template_pairs(removed_a['t'], removed_b['t'])
            logger.info(f'pair-count functions: t x t done in {time.time() - t1:.0f} s ({time.time() - t0:.0f} s since the start of the model)')
        if 'h' in removed_a or 'h' in removed_b:
            # Calibrated harmonic response (Eq. 162 [eq:amr_sysnet_template]): the sums over the harmonics are analytic, through the mode-coupling
            # matrices M^{bR}_{L'L} of the footprints, Eq. 166 [eq:amr_sysnet] (their survey mean is a regular template, gic_templates)
            harmonic_a, harmonic_b = removed_a.get('h', []), removed_b.get('h', [])

            # Mode-coupling matrix of two footprints, M^{bR}_{L'L} (Eq. 165, in Eq. 166 [eq:amr_sysnet]):
            #     M_{L'L} = (2L + 1) / 2 int dx L_L'(x) L_L(x) xi(x),   xi(x) = sum_l (2l + 1) / (4 pi) C_l L_l(x),
            # with C_l the cross angular power of the two footprints, xi their correlation function and L the Legendre polynomials; the integral
            # by Gauss-Legendre quadrature. It satisfies sum_MM' (Theta_b Y_LM)*_{L'M'} (Theta_R Y_LM)_{L'M'} = (2L' + 1) M_{L'L}
            x, wx = np.polynomial.legendre.leggauss(2 * lmax + 10)
            PL = _legendre_matrix(lmax, x)

            def coupling(arr1, arr2):
                # only l <= L + L' <= 2 lmax contributes to M_{L'L}: C_l cut there, so that the quadrature (exact up to degree 4 lmax + 19) is exact
                cl = jnp.asarray(hp.alm2cl(get(arr1, s0)[0], get(arr2, s1)[0]), dtype='f8')[:2 * lmax + 1]
                xi = ((2 * jnp.arange(cl.size) + 1) / (4. * np.pi) * cl) @ _legendre_matrix(cl.size - 1, x)
                return np.asarray((PL * (wx * xi)[None, :]) @ PL.T * (2 * jnp.arange(lmax + 1) + 1)[None, :] / 2.)

            def harmonic_regular_coupling(harmonic, templates):
                # Harmonic x regular templates (beyond Eq. 166): <W_R(x) epsilon_R(x) W_a(x') delta^t_a(r')> = g_R(r) g_a(r') Theta_R(n) Theta_a(n')
                # sum_L kappa_R(L) c_L(r') sum_M U_{a, LM} Y_LM(n), the degree-L part of the mean window of a, and
                # c_L(r') = int ds' Lambda_a(r', s') int ds lambda_R(s) C_L(s', s); the product of the two angular factors projects on degree L'
                # as sum_M' (Theta_R sum_M U_{a, LM} Y_LM)_{L'M'} Theta*_{a, L'M'} = (2L' + 1) N^{Ra}_{L'L}. One SHT per mean window, degree and region
                resize = lambda alm: hp.resize_alm(alm, lm, lm, lmax, lmax)
                N = np.zeros((len(harmonic), len(templates), lmax + 1, lmax + 1))
                by_mean = {}
                for ia, a in enumerate(templates): by_mean.setdefault(mean_key(a.mean), (a.mean, []))[1].append(ia)
                theta_a = [resize(get(a.angular, s1)[0]) for a in templates]
                theta_R = [get(t.angular, s0)[1] for t in harmonic]
                for imean, (spec, members) in enumerate(by_mean.values()):
                    if mpicomm is not None and imean % mpicomm.size != mpicomm.rank: continue  # another rank's mean window
                    alm_U = resize(get_mean(spec, s2)[0])
                    for L in range(lmax + 1):
                        fl = np.zeros(lmax + 1)
                        fl[L] = 1.
                        U_L = hp.alm2map(hp.almxfl(alm_U, fl), nside, lmax=lmax)
                        for iR, m_R in enumerate(theta_R):
                            alm_prod = hp.map2alm(m_R * U_L, lmax=lmax)
                            for ia in members: N[iR, ia, :, L] = hp.alm2cl(alm_prod, theta_a[ia])
                    logger.info(f'harmonic x regular templates: mean window {imean + 1} / {len(by_mean)} ({time.time() - t0:.0f} s)')
                if mpicomm is not None: N = mpicomm.allreduce(N)  # each entry computed by one rank, zero elsewhere
                return dict(kind='harmonic', N=N)

            # ('f', 'h'): the footprints of leg A against the harmonic templates of leg B; ('h', 'f') (two legs only): leg B against leg A
            if harmonic_b: pairs['f', 'h'] = dict(kind='harmonic', M=np.array([[coupling(reg.angular, t.angular) for t in harmonic_b] for reg in geometry_a]))
            if cross and harmonic_a:
                pairs['h', 'f'] = dict(kind='harmonic', M=np.array([[coupling(reg.angular, t.angular) for t in harmonic_a] for reg in geometry_b]))
            # ('h', 'h'): a harmonic template removes a fraction of the angular modes of the density with its own radial weights. All the
            # templates read the same density, so every pair is correlated as kappa_R(L) kappa_R'(L) C_L(lambda_R, lambda_R'), also between
            # regions (N x S at large separations) and between redshift bins. index lists all the pairs (iA, iB), and M is the coupling of
            # their footprints. same marks the pairs that describe the same weights, which alone share the part independent of the density,
            # C^perp. For one leg these are the templates with themselves; for two legs they have the same radial weights and removed
            # fraction (e.g. two weightings of one catalog).
            index = [(ia, ib) for ia in range(len(harmonic_a)) for ib in range(len(harmonic_b))]
            if cross:
                same = [all(np.array_equal(ra, rb) for ra, rb in zip(harmonic_a[ia].response[1:3], harmonic_b[ib].response[1:3])) for ia, ib in index]
            else:
                same = [ia == ib for ia, ib in index]
            if index:
                pairs['h', 'h'] = dict(kind='harmonic', index=index, same=np.array(same),
                                       M=np.array([coupling(harmonic_a[ia].angular, harmonic_b[ib].angular) for ia, ib in index]))
            # ('h', 't'): the harmonic templates of leg A against the regular templates of leg B; ('t', 'h') (two legs only): those of leg B
            # against the regular templates of leg A
            if harmonic_a and removed_b['t']: pairs['h', 't'] = harmonic_regular_coupling(harmonic_a, removed_b['t'])
            if cross and harmonic_b and removed_a['t']: pairs['t', 'h'] = harmonic_regular_coupling(harmonic_b, removed_a['t'])
        self.__dict__.update(removed=tuple(legs_removed) if cross else legs_removed[0], pairs=pairs, **attrs)

    def legs(self):
        """((geometry, removed) of leg A, (geometry, removed) of leg B): the same for one leg (auto power spectrum)."""
        if self.cross: return tuple(zip(self.geometry, self.removed))
        return ((self.geometry, self.removed),) * 2


# Theory-dependent part (JAX)

def _correlation_rows(r, shell_centers, theta, separations, xi, ellsin):
    r"""
    Correlation function xi_t(r, s, theta) = sum_l xi_{t, l}(|Delta x|) L_l(mu) of several theories t, between the points at distances
    ``r`` (a few shells) and ``shell_centers`` (all shells s) separated by the angles ``theta``, plane parallel for each pair of points, mu the
    cosine to the bisector of the two lines of sight (Eq. 136); ``xi`` (n_theories, len(ellsin), n_separations) is tabulated at the uniformly
    spaced ``separations``, linearly interpolated in between. Returns (n_theories, r.size, n_shells, n_theta).
    """
    r, s = r[:, None, None], shell_centers[None, :, None]
    cos_theta, cos_half_theta = jnp.cos(theta), jnp.cos(theta / 2.)
    # separation |Delta x|^2 = r^2 + s^2 - 2 r s cos(theta), and mu = (r - s) cos(theta / 2) / |Delta x| (Eq. 136)
    separation = jnp.sqrt(jnp.maximum(r**2 + s**2 - 2. * r * s * cos_theta, 0.))
    mu = (r - s) * cos_half_theta / jnp.maximum(separation, 1e-10)
    legendre = [jnp.ones_like(mu), mu]  # Legendre polynomials L_l(mu), l = 0 .. max(ellsin), upward recurrence
    for ell in range(1, max(ellsin)): legendre.append(((2 * ell + 1) * mu * legendre[ell] - ell * legendre[ell - 1]) / (ell + 1))
    # linear interpolation of xi_{t, l} at |Delta x| in the table of separations, uniformly spaced: the bracketing index and the weight follow
    # from the spacing (a search in the table is ~70 times slower), once for all theories and multipoles; outside the table, the end values
    position = (separation - separations[0]) / (separations[1] - separations[0])
    index = jnp.clip(jnp.floor(position).astype(jnp.int32), 0, separations.size - 2)
    fraction = jnp.clip(position - index, 0., 1.)
    return sum((xi[:, il][:, index] * (1. - fraction) + xi[:, il][:, index + 1] * fraction) * legendre[ell] for il, ell in enumerate(ellsin))


def _angular_kernels(shell_centers, theta, separations, xi, ellsin, full_pair_counts=None, radial_weights=None, rank_one_pair_counts=None,
                     rows_per_chunk: int=8):
    r"""
    Angular integrals of the theory correlation function, for several theories at once:

        full_kernels[t, r, s, c] = sum_theta full_pair_counts[theta, c] xi_t(r, s, theta),
        rank_one_kernels[t, w, r, c] = sum_s radial_weights[w, s] sum_theta rank_one_pair_counts_w[theta, c] xi_t(r, s, theta),

    with xi_t(r, s, theta) the correlation function of theory t between the points at distances r, s (shell centres) separated by the angle
    theta: sum_l xi_{t, l}(|Delta x|) L_l(mu), plane parallel for each pair of points, mu the cosine to the bisector of the two lines of
    sight (Eq. 136). Each column c is one pair-count function of theta.

    Parameters
    ----------
    shell_centers : array (n_shells,)
        Distances r, s.
    theta : array (n_theta,)
        Angles at which the pair-count functions are tabulated.
    separations : array (n_separations,)
        Separations at which ``xi`` is tabulated, uniformly spaced (``IC2Model.separations``); linearly interpolated in between.
    xi : array (n_theories, len(ellsin), n_separations)
        Correlation function multipoles xi_{t, l} of each theory.
    ellsin : tuple
        Multipoles l of ``xi``.
    full_pair_counts : array (n_theta, n_full), optional
        The pair-count functions of the n_full "full" columns.
    radial_weights : array (n_weights, n_shells), optional
        The radial weights lambda_w(s) of the "rank-one" columns.
    rank_one_pair_counts : array (n_theta, n_columns) or list of arrays (n_theta, n_columns_w), optional
        The pair-count functions of the rank-one columns: the same for all radial weights (one array), or one array per radial weight w
        (a list, each its own number of columns n_columns_w; the output is padded with zeros to n_columns, the largest).
    rows_per_chunk : int, default=8
        Number of shells r processed together (memory).

    Returns
    -------
    full_kernels : array (n_theories, n_shells, n_shells, n_full), or None if no full columns
    rank_one_kernels : array (n_theories, n_weights, n_shells, n_columns), or None if no rank-one columns

    xi_t(r, s, theta) is evaluated once per chunk of shells r and contracted with all the columns at once: it is the costly part.
    """
    shell_centers = jnp.asarray(shell_centers)
    n_shells = shell_centers.size
    n_chunks = -(-n_shells // rows_per_chunk)
    # shell indices of each chunk, the last chunk padded with the last shell
    chunk_shells = jnp.concatenate([jnp.arange(n_shells), jnp.full(n_chunks * rows_per_chunk - n_shells, n_shells - 1)]).reshape(n_chunks, rows_per_chunk)
    has_full = full_pair_counts is not None and full_pair_counts.shape[-1] > 0
    has_rank_one = rank_one_pair_counts is not None and radial_weights is not None and radial_weights.shape[0] > 0
    shared_columns = has_rank_one and not isinstance(rank_one_pair_counts, (list, tuple))  # the same columns for all radial weights
    if has_rank_one and not shared_columns:
        if len(rank_one_pair_counts) != radial_weights.shape[0]:
            raise ValueError(f'one block of pair-count columns per radial weight: {len(rank_one_pair_counts)} != {radial_weights.shape[0]}')
        n_rank_one_columns = max(columns.shape[-1] for columns in rank_one_pair_counts)

    def integrate_chunk(ishells):  # a few shells r at a time, all shells s and angles theta
        xi_rs = _correlation_rows(shell_centers[ishells], shell_centers, theta, separations, xi, ellsin)  # (n_theories, rows_per_chunk, n_shells, n_theta)
        out = []
        # full columns: sum over theta of the pair counts times xi(r, s, theta)
        if has_full: out.append(jnp.einsum('trsq,qc->trsc', xi_rs, full_pair_counts))
        # rank-one columns: sum over s against lambda(s) first, then over theta (Sec. VI A, "Numerical evaluation": ~200 times faster)
        if has_rank_one:
            xi_weighted = jnp.einsum('trsq,ws->twrq', xi_rs, radial_weights)  # (n_theories, n_weights, rows_per_chunk, n_theta)
            if shared_columns: out.append(jnp.einsum('twrq,qc->twrc', xi_weighted, rank_one_pair_counts))
            else:  # each radial weight with its own columns, padded to the largest number of columns
                out.append(jnp.stack([jnp.pad(xi_weighted[:, iw] @ columns, ((0, 0), (0, 0), (0, n_rank_one_columns - columns.shape[-1])))
                                      for iw, columns in enumerate(rank_one_pair_counts)], axis=1))
        return tuple(out)

    results = list(jax.lax.map(integrate_chunk, chunk_shells))
    full_kernels = rank_one_kernels = None
    if has_full:  # (n_chunks, n_theories, rows_per_chunk, n_shells, n_full) -> (n_theories, n_shells, n_shells, n_full)
        full_kernels = results.pop(0)
        full_kernels = jnp.moveaxis(full_kernels, 0, 1).reshape(full_kernels.shape[1], n_chunks * rows_per_chunk, n_shells, -1)[:, :n_shells]
    if has_rank_one:  # (n_chunks, n_theories, n_weights, rows_per_chunk, n_columns) -> (n_theories, n_weights, n_shells, n_columns)
        rank_one_kernels = results.pop(0)
        rank_one_kernels = jnp.moveaxis(rank_one_kernels, 0, 2).reshape(rank_one_kernels.shape[1], rank_one_kernels.shape[2],
                                                                         n_chunks * rows_per_chunk, -1)[:, :, :n_shells]
    return full_kernels, rank_one_kernels


def _bessel_projector(redges, lmax: int, norm: float, k, ells):
    r"""
    Function ``project(S, V, transpose=False)`` projecting an :math:`S_{L'}(r, r')` stack ``(nL, nr, nr)`` (degrees L' < nL <= lmax + 1) onto the power spectrum
    multipoles ``ells`` at ``k``, and the table ``V`` of :math:`r^2 dr\, j_L(kr)` it takes (an argument, not a constant of the function:
    XLA compiles large constants slowly):
    :math:`\frac{4\pi (2\ell + 1)}{\mathcal{N}} \sum_{L, L'} i^{L' - L} h^\ell_{LL'} \int dr\, dr'\, r^2 r'^2 j_L(kr) j_{L'}(kr') S_{L'}(r, r')`,
    with :math:`h^\ell_{LL'} = (2L + 1) / 2 \int dx \mathcal{L}_\ell \mathcal{L}_L \mathcal{L}_{L'}` (:math:`\mathcal{L}` the Legendre
    polynomials; Gauss-Legendre, exact); rows of :math:`S` carry the line of sight (``transpose=True``: the columns).
    """
    # Eq. 130 [eq:ric_poles]. L' <= lmax on the template leg, L = L' + d with |d| <= ell on the other (h^ell_{LL'} = 0 otherwise)
    nL, lmaxV = lmax + 1, lmax + max(ells)
    rc = (redges[1:] + redges[:-1]) / 2.
    k = jnp.asarray(k)
    k = jnp.where(k > 0, k, 1e-6)
    V = _spherical_jn_all(lmaxV, (k[:, None] * rc[None, :]).ravel()).reshape(lmaxV + 1, k.size, rc.size)
    V = jnp.transpose(V, (0, 2, 1)) * (np.diff(np.asarray(redges) ** 3) / 3.)[None, :, None]  # int r^2 dr j_L(kr), j_L at the shell centre, (lmaxV + 1, nr, nk)
    # padded with max(ells) zero degrees in front: the degrees L = L' + d of an offset d are the slice V[pad + d:pad + d + nL'], zero for L < 0
    pad = max(ells)
    V = jnp.pad(V, ((pad, 0), (0, 0), (0, 0)))
    offsets = sorted({d for ell in ells for d in range(-ell, ell + 1, 2)})
    coefs = []  # for each ell, {offset d: c^ell_{L' + d, L'}, (nL,)}
    for ell in ells:
        x, w = np.polynomial.legendre.leggauss(lmaxV + ell + 10)
        P = _legendre_matrix(max(lmaxV, ell), x)
        # h^ell_{LL'} = (2L + 1) / 2 int dx L_ell L_L L_L' (Gauss-Legendre, exact for these degrees)
        h = (2 * jnp.arange(lmaxV + 1)[:, None] + 1) / 2. * jnp.einsum('x,ix,jx->ij', w * P[ell], P[:lmaxV + 1], P[:lmaxV + 1])
        Lp = np.arange(nL)
        row = {}
        for d in range(-ell, ell + 1, 2):  # L = L' + d
            L = np.clip(Lp + d, 0, lmaxV)
            valid = (Lp + d >= 0) & (Lp + d <= lmaxV)
            row[d] = jnp.where(valid, (2 * ell + 1) * 4. * np.pi / norm * (-1)**(abs(d) // 2) * h[L, Lp], 0.)  # i^(L' - L)
        coefs.append(row)

    def project(S, V, transpose=False, rows=None):
        # S (nL', n_rows, nr): the rows ``rows`` (indices) of S_L'(r, r'), all rows if None. Returns (len(ells), nk), the contribution of
        # these rows: summed over blocks of rows, the projection of the whole S.
        nL = S.shape[0]
        shifted = lambda d: V[pad + d:pad + d + nL]  # int r^2 dr j_{L' + d}(kr), (nL', nr, nk)
        if rows is None and transpose: S = jnp.swapaxes(S, 1, 2)
        if rows is None or not transpose:
            # Q_L'(r, k) = int dr' r'^2 j_L'(kr') S_L'(r, r'), then sum_{L, L'} c^ell_{LL'} int dr r^2 j_L(kr) Q_L'(r, k), r over the rows
            Q = jnp.einsum('lrs,lsk->lrk', S, shifted(0))
            leg = (lambda d: shifted(d)) if rows is None else (lambda d: shifted(d)[:, rows])
            return jnp.array([sum(jnp.einsum('l,lrk,lrk->k', c[:nL], leg(d), Q) for d, c in row.items()) for row in coefs])
        # transpose, by rows: the rows of S are the leg r' of the transposed S; sum_{r' in rows} r'^2 j_L'(kr') sum_r r^2 j_L(kr) S_L'(r', r)
        T = {d: jnp.einsum('lsr,lrk->lsk', S, shifted(d)) for d in offsets}
        leg = shifted(0)[:, rows]
        return jnp.array([sum(jnp.einsum('l,lsk,lsk->k', c[:nL], leg, T[d]) for d, c in row.items()) for row in coefs])

    return project, V


# Window matrices

def _get_theory_bands(theory: ObservableTree, ninsub: int=10):
    r"""
    The top-hat bands ``(nband, 2)`` over which the windows integrate a theory of power spectrum multipoles (lsstypes, e.g. the theory of a
    window), and the matrix ``(nband, npoint)`` of the theory values at its points in the bands, or None. With edges, the theory is constant in
    its bands. At points, it is linear in between, equal to the first value below the first point and zero above the last one (the rule of
    :func:`utils.matrix_linear_interp`); these hat functions are integrated over ``ninsub`` bands of each interval between the points, and
    from 0 to the first point.
    """
    pole = next(iter(theory))
    k, edges = np.asarray(pole.coords('k'), dtype='f8'), pole.edges('k', default=None)
    if not all(np.shape(other.coords('k')) == k.shape and np.allclose(other.coords('k'), k) for other in theory):
        raise ValueError('the theory multipoles must share their wavenumbers')
    if edges is not None:
        edges = np.asarray(edges, dtype='f8')
        return (np.column_stack([edges[:-1], edges[1:]]) if edges.ndim == 1 else edges), None
    knots = np.concatenate([[0.], k]) if k[0] > 0. else k
    edges = np.concatenate([np.linspace(klo, khi, ninsub + 1)[:-1] for klo, khi in zip(knots[:-1], knots[1:])] + [knots[-1:]])
    edges = np.column_stack([edges[:-1], edges[1:]])
    return edges, np.asarray(matrix_linear_interp(np.mean(edges, axis=-1), k))


def compute_smooth2_ic_window(model: IC2Model, window: WindowMatrix, terms: tuple=('total',), shotnoise: bool=True, batch_size: int=4,
                              radial_groups: int=4, noutsub: int=1, ninsub: int=10, mpicomm=None) -> dict:
    r"""
    Window matrices of the change of the measured power spectrum when the templates are removed:
    :math:`\Delta P_\ell = P_\ell^{\rm obs\,obs} - P_\ell^{\rm ff} = -P^{\rm ft}_\ell - P^{\rm tf}_\ell + P^{\rm tt}_\ell`, with
    :math:`\delta^{\rm f} = W \delta` the field and :math:`\delta^{\rm t}` what the templates remove (with the global integral constraint, see
    :class:`IC2Model`), on the observable and the theory of ``window``. Add it to the geometry window, applied to the same theory.

    For harmonic templates (weights calibrated on mocks, see :class:`IC2Model`), the sums over the harmonics are done analytically:

    .. math::

        S^{\rm ft}_{L'}(r, r') = \sum_{b, R} g_b(r) g_R(r') (2L' + 1) \sum_L M^{bR}_{L'L} \kappa_R(L) \int ds \lambda_R(s) C^{\delta\delta}_L(r, s),
        \qquad
        S^{\rm tt}_{L'}(r, r') = \sum_{R, R'} g_R(r) g_{R'}(r') (2L' + 1) \sum_L M^{RR'}_{L'L} [\kappa_R(L) \kappa_{R'}(L) C^{dd}_{RR', L}
        + \delta_{RR'} C^{\perp\perp}_{R, L}],

    :math:`C^{\delta\delta}_L(r, s) = 2\pi \int d\theta \sin\theta \mathcal{L}_L(\cos\theta) \xi(r, s, \theta)` (with the white shot noise),
    :math:`C^{dd}_{RR', L} = \int\int \lambda_R \lambda_{R'} C^{\delta\delta}_L`. All pairs of harmonic templates enter, as they read the
    same density (regions at large separations, overlapping redshift bins); the part independent of the density enters only for the same
    weights. Mixed with regular templates :math:`a`, :math:`P^{\rm tt}` also gets the two orderings of

    .. math::

        S^{\rm ht}_{L'}(r, r') = \sum_{R, a} g_R(r) g_a(r') (2L' + 1) \sum_L N^{Ra}_{L'L} \kappa_R(L) \int ds' \Lambda_a(r', s')
        \int ds \lambda_R(s) C^{\delta\delta}_L(s', s),

    :math:`N^{Ra}_{L'L}` (see :class:`IC2Model`); :math:`P^{\rm ft}` is the sum of both kinds of templates.

    Parameters
    ----------
    model : IC2Model
    window : WindowMatrix
        The windows are on its observable and act on its theory (values ignored): the geometry window of the measurement, or a template
        built for them. The observable multipoles (even) at its wavenumbers: averaged over its bins with the measure :math:`k^2 dk` if it
        has edges (``noutsub``), as :func:`mesh2.compute_smooth2_spectrum_window` (the windows are quadratic in :math:`j_L(kr)`, so the average is
        over the windows at points of the bin, not over the Bessel functions); else taken at its wavenumbers, e.g. the removal kernels of
        :func:`compute_smooth3_ic_window`, which reads them as functions of :math:`k` (:math:`\ell \leq 8`). The theory multipoles
        :math:`\ell'` (even, any; the correlation function is rebuilt as :math:`\sum_{\ell'} \xi_{\ell'} \mathcal{L}_{\ell'}`): piecewise
        constant in its bands if it has edges; else linear between its wavenumbers, zero above the last one and equal to the first value below
        the first one, one theory column per point instead of one per band (the cost scales with the number of columns, so points are cheaper
        than fine bands).
    terms : tuple, default=('total',)
        Among ``'total'`` (:math:`\Delta P`), ``'ft'`` (:math:`P^{\rm ft}`, line of sight on the field), ``'tf'``, ``'tt'``.
    shotnoise : bool, default=True
        Also return the shot noise removed with the templates, per unit shot noise, entries ``(term, 'shotnoise')``.
    batch_size : int, default=4
        Theory columns evaluated together (they share the geometry of the angular integrals: more is faster on CPU, at the cost of memory).
    radial_groups : int, default=4
        Speeds up the field x template terms, without changing them. A shell at distance :math:`r` needs the template degrees :math:`L'` up
        to about :math:`k_{\rm max} r` only, since :math:`j_{L'}(kr)` vanishes above. The shells are cut into this many groups of
        consecutive shells, and each group keeps the degrees :math:`L' \leq k_{\rm max} r + 20 + \max(\ell)` of its farthest shell. With 1,
        every shell keeps all degrees up to ``lmax``.
    noutsub : int, default=1
        With output bins, the number of Gauss-Legendre points of each bin, weighted by :math:`k^2`, as ``noutsub`` of
        :func:`mesh2.compute_smooth2_spectrum_window` (1: the centre of the bin). The cost of the projection scales with the number of points.
    ninsub : int, default=10
        With a theory at points, the number of top-hat bands of each interval between them over which their hat functions are integrated.
    mpicomm : MPI communicator, optional
        Split the theory columns over the MPI ranks; all ranks get the whole result.

    Returns
    -------
    out : dict
        ``{term: WindowMatrix}``, and arrays (nell, nk) for ``(term, 'shotnoise')``; for harmonic templates, ``(term, 'additive')`` for
        ``'tt'`` and ``'total'``, the template of the part of the weights independent of the density. The prediction for a theory is the
        window applied to the theory multipoles averaged in the bands, plus the shot noise and additive terms.

    Examples
    --------
    RIC of shuffled randoms in a cap with two photometric regions, each shuffled on its own. ``randoms`` lists three independent random
    subsets (so that no random pairs with itself), each with ``ra``, ``dec`` (degrees), comoving distance ``r``, field weight ``w``
    (:math:`w_{\rm tot} w_{\rm FKP}`), data weight ``wd`` (:math:`w_{\rm tot}`, which the shuffle averages with) and region label ``region``.

    >>> redges = np.arange(rmin, rmax + 2., 2.)  # thin distance shells, as the shuffle
    >>> def get_template(name, weight):  # sky maps of the three subsets and radial selection of the randoms of a region
    ...     sel = [rand['region'] == name for rand in randoms]
    ...     angular = np.array([np.bincount(hp.ang2pix(256, rand['ra'][s], rand['dec'][s], lonlat=True), weights=rand[weight][s],
    ...                                     minlength=hp.nside2npix(256)) for rand, s in zip(randoms, sel)])
    ...     counts = np.histogram(randoms[0]['r'][sel[0]], bins=redges, weights=randoms[0][weight][sel[0]])[0]
    ...     return Template(angular, counts / (np.diff(np.asarray(redges) ** 3) / 3.), redges)
    >>> geometry = [get_template(name, 'w') for name in ['N', 'S']]  # the regions, with the field weights
    >>> shuffle = [get_template(name, 'wd') for name in ['N', 'S']]  # each region shuffled on its own, with the data weights
    >>> ic = ric_templates(geometry, shuffle)  # shell means of each shuffle region
    >>> norm, wsum = spectrum.norm, np.sum(data['w'])  # the measured spectrum's normalization and the sum of its data weights
    >>> model = IC2Model(geometry, ic, norm=norm, wsum=wsum, lmax=int(0.2 * rmax) + 20)  # adds the global integral constraint
    >>> out = compute_smooth2_ic_window(model, wgeo)  # wgeo: the geometry window of the measured power spectrum
    >>> pth = ...  # theory P_ell'(q) on the theory of wgeo (averaged in its bands), (nell', nband)
    >>> dP = (np.asarray(out['total'].value()) @ pth.ravel()).reshape(3, -1) + shotnoise * out['total', 'shotnoise']

    The window of the theory of the geometry window can be computed on coarser theory bands, or at points, then mapped onto the theory of
    the geometry window: the template ``WindowMatrix(observable=wgeo.observable, theory=coarse, value=np.zeros(...))``, with ``coarse`` the
    theory multipoles at points (lsstypes, e.g. :class:`Mesh2SpectrumPoles` with ``k`` only), gives the windows on these points.

    A shuffle region spanning both caps is given to :func:`ric_templates` as the list of its parts (in this cap and in the other one);
    imaging-regression templates come from :func:`amr_templates`. For the bispectrum, ``out['ft']`` with ``terms=('ft',)`` on a template
    whose observable has the multipoles 0 to 8 at points ``k`` (no edges) and whose theory has the multipoles 0, 2, 4 in bands or at points
    ``q`` is the removal kernel of :func:`compute_smooth3_ic_window`, which computes it on the template of :func:`get_smooth3_ic_kernel`:

    >>> kernel = get_smooth3_ic_kernel(wgeo3)  # wgeo3: the geometry window of the bispectrum
    >>> ft = compute_smooth2_ic_window(model, kernel, terms=('ft',), shotnoise=False)['ft']
    """
    # the output: the multipoles of the observable of window, at its wavenumbers, or with bins at noutsub Gauss-Legendre points of each,
    # averaged below with the weights k^2 dk
    pole = next(iter(window.observable))
    ells, k, kedges = [int(ell) for ell in window.observable.ells], np.asarray(pole.coords('k'), dtype='f8'), pole.edges('k', default=None)
    if not all(np.shape(other.coords('k')) == k.shape and np.allclose(other.coords('k'), k) for other in window.observable):
        raise ValueError('the observable multipoles of window must share their wavenumbers')
    kweights = None
    if kedges is not None:
        from .pt import integration
        kedges = np.asarray(kedges, dtype='f8')
        quadrature = integration(kedges[:, :1], kedges[:, 1:], size=noutsub)
        k = np.asarray(quadrature.x())  # (nk, noutsub)
        kweights = quadrature.w * k**2
        kweights, k = kweights / np.sum(kweights, axis=-1, keepdims=True), k.ravel()
    # the theory of window: its bands, or the bands integrating the hat functions of its points
    ellsin = [int(ell) for ell in window.theory.ells]
    edgesin, hats = _get_theory_bands(window.theory, ninsub=ninsub)
    if getattr(model, 'qmax', None) is not None and np.max(edgesin) > model.qmax * (1. + 1e-9):
        logger.warning(f'theory bands up to q = {np.max(edgesin):.3f} > qmax = {model.qmax} of the model\'s angular quadrature: not integrated exactly')
    # the phases i^(L' - L) of the projection (_bessel_projector) and i^ell' of the correlation multipoles are taken real: even multipoles only
    if any(int(ell) % 2 for ell in list(ells) + list(ellsin)): raise ValueError('only even multipoles ells, ellsin are supported')
    # the projection takes j_L(kr) at the centre of each shell (midpoint rule): the shells must be thin compared to 1 / k
    kr_shell = float(np.max(k)) * float(np.max(np.diff(np.asarray(model.redges))))
    if kr_shell > 0.5: logger.warning(f'k max(dr) = {kr_shell:.2f} > 0.5: the shells are too wide for the midpoint rule in j_L(kr)')
    s = jnp.asarray(model.separations)
    # Eq. 138 [eq:ric_window_matrix]: a column of W^PP is the model for P^th_ell'(q) = 1 in one band of q, i.e. the correlation multipoles xi_ell'(s)
    # = i^ell' int q^2 dq / (2 pi^2) P_ell'(q) j_ell'(qs) (Eq. 135), integrated exactly over the band
    nin = len(ellsin)
    xi = jnp.zeros((nin, len(edgesin), nin, s.size))  # (theory multipole of the column, band, multipole of xi, separation)
    for ill, ell in enumerate(ellsin):
        w = BesselIntegral(jnp.asarray(edgesin), s, ell=ell, edges=True, method='exact', mode='backward', volume=True).w  # (ns, nband)
        xi = xi.at[ill, :, ill].set(w.T)
    xi = xi.reshape(nin * len(edgesin), nin, s.size)
    if hats is not None:  # the hat functions of the theory points, from the bands (the window is linear in xi): (nin * npoint, nin, ns)
        xi = jnp.einsum('bn,ibjs->injs', hats, xi.reshape(nin, len(edgesin), nin, s.size)).reshape(nin * hats.shape[1], nin, s.size)
    if shotnoise: xi = jnp.concatenate([jnp.zeros((1, nin, s.size)), xi], axis=0)  # W^N of Eq. 138 [eq:ric_window_matrix]: zero correlation function, unit noise
    noise = jnp.zeros(len(xi)).at[:int(shotnoise)].set(1.)

    def map_columns(run, *args):
        # Run run(xi, noise, *args) over the theory columns. With mpicomm, the columns are split over the MPI ranks and gathered in order.
        # The memory that XLA plans is logged before the run
        index = np.arange(len(xi)) if mpicomm is None else np.array_split(np.arange(len(xi)), mpicomm.size)[mpicomm.rank]
        local = None
        if index.size:
            t0 = time.time()
            lowered = run.lower(xi[index], noise[index], *args)
            t1 = time.time()
            compiled = lowered.compile()
            logger.info(f'theory columns: traced in {t1 - t0:.0f} s, compiled in {time.time() - t1:.0f} s')
            memory = compiled.memory_analysis()
            if memory is not None:
                logger.info(f'theory columns: XLA plans {memory.temp_size_in_bytes / 1e9:.1f} GB of temporaries, {memory.argument_size_in_bytes / 1e9:.1f} GB '
                            f'of arguments, {memory.output_size_in_bytes / 1e9:.1f} GB of outputs (peak memory so far {get_peak_memory()})')
            local = np.asarray(compiled(xi[index], noise[index], *args))
        if mpicomm is None: return local
        return np.concatenate([part for part in mpicomm.allgather(local) if part is not None], axis=0)
    additive = None

    ft = tf = tt = np.zeros((len(xi), len(ells), len(k)))
    # the two legs A and B of the measured spectrum (one leg: twice the same), the line of sight on leg A
    (geometry_a, removed_a), (geometry_b, removed_b) = model.legs()
    if any(pair in model.pairs for pair in [('f', 't'), ('t', 'f'), ('t', 't')]):
        # Regular templates: P^ft, P^tf and P^tt from the angular kernels S_L'(r, r') of the pairs of fields, field x template and
        # template x template (notes Eqs. 130-133). The field is W delta; the global integral constraint is among the templates. Two legs:
        # P^ft = <field A, templates B> (line of sight on the field), P^tf = <templates A, field B>, the transposed kernel of (field B,
        # templates A) with the line of sight on the templates, P^tt = <templates A, templates B>; one leg: P^tf from the kernel of P^ft
        shell_centers = (model.redges[1:] + model.redges[:-1]) / 2.
        # number of shells, of degrees L' = 0..lmax, of angular separations theta at which the pair-count functions are tabulated
        n_shells, n_degrees, n_theta = shell_centers.size, model.lmax + 1, model.theta.size
        templates_a, templates_b = removed_a['t'], removed_b['t']
        # the field x template pairs of each orientation: 'ft' (field A, templates B), 'tf' (field B, templates A; two legs only)
        orientations = {'ft': (geometry_a, model.pairs.get(('f', 't'), None))}
        if model.cross: orientations['tf'] = (geometry_b, model.pairs.get(('t', 'f'), None))
        template_template = model.pairs.get(('t', 't'), None)

        # The theory enters through angular integrals: for each pair-count function c(theta) of the geometric factors (a "column"),
        #     K_c(r, s) = sum_theta c(theta) xi(r, s, theta)   for all pairs of shells (r, s).
        # When a template's response is rank one, Lambda(r', s) = alpha(r') lambda(s), only sum_s K_c(r, s) lambda(s) is needed: such "rank-one"
        # columns are integrated against lambda during the angular integral, which is much cheaper. The other columns are "full": K_c(r, s).
        # Memory: the full kernels of field x template, (n_shells, n_shells, n_degrees) per region and group, are never held for all shells r.
        # The shells r are taken a block at a time (rows_per_chunk): xi(r, s, theta) of the block, then the kernels of its rows K_c(r, .), the
        # rows r of S^ft_L'(r, r') they give, projected at once (P^ft and P^tf are sums over the rows). Only the template x template kernels
        # (one column per pair of templates) are kept for all shells: S^tt needs the whole covariance M(s, s') of the template means; S^tt is
        # then projected a block of rows at a time too.
        # The columns are stored in batches: an array (n, n_theta), n columns, n_degrees (one per L') for field x template, 1 for template x
        # template; separately for the two kinds of pairs ('ft': field x template, both orientations; 'tt').
        full_columns = {'ft': [], 'tt': []}  # batches of full columns
        radial_weights_list = []  # the distinct lambda(s), each (n_shells,)
        rank_one_columns = {'ft': {}, 'tt': {}}  # {index in radial_weights_list: list of batches of rank-one columns}

        def add_full_columns(pairs, pair_counts):
            # store the batch pair_counts (n, n_theta) as full columns of pairs ('ft' or 'tt'); return the index of its first column among them
            first = sum(len(columns) for columns in full_columns[pairs])
            full_columns[pairs].append(pair_counts)
            return first

        def add_rank_one_columns(pairs, radial_weights, pair_counts):
            # store the batch pair_counts (n, n_theta) as columns of pairs to integrate against radial_weights; return the index of
            # radial_weights and that of the batch's first column in the block of rank-one kernels of these pairs and radial weights
            iweights = next((i for i, w in enumerate(radial_weights_list) if w.shape == radial_weights.shape and np.array_equal(w, radial_weights)),
                            None)
            if iweights is None:
                radial_weights_list.append(radial_weights)
                iweights = len(radial_weights_list) - 1
            first = sum(len(columns) for columns in rank_one_columns[pairs].get(iweights, []))
            rank_one_columns[pairs].setdefault(iweights, []).append(pair_counts)
            return iweights, first

        # Field x template: one pair-count function per region of the field, group of templates (same radial profile and response, their
        # pair counts summed in IC2Model) and degree L'. Record, for each orientation, where the columns of each (region, group) are.
        # with the narrow-window approximation (IC2Model(lexact=)), the per-group columns of the exact degrees L' <= lexact only (n_exact); above,
        # the pair counts are auto_{L'} 2 pi dtheta sin(theta) L_{L'}(cos theta): one block of columns shared by all groups (high_columns),
        # each group's kernel being auto_{L'} times it
        n_exact = n_degrees if getattr(model, 'lexact', None) is None else min(n_degrees, int(model.lexact) + 1)
        high_columns = np.asarray((2. * np.pi * jnp.asarray(model.wtheta)[None, :] * _legendre_matrix(model.lmax, np.cos(model.theta)))[n_exact:].T)
        field_template_terms = {name: [] for name in orientations}  # {orientation: [(region index, group index, index of lambda or None if full, first column)]}
        for name, (geometry, field_template) in orientations.items():
            if field_template is None: continue
            for iregion in range(len(geometry)):
                for igroup, (template, _) in enumerate(field_template['groups']):
                    pair_counts = field_template['cross_pairs'][iregion, igroup][:n_exact]  # (n_exact, n_theta)
                    if template.kind == 'outer':
                        iweights, first = add_rank_one_columns('ft', template.response[2], pair_counts)
                    else:
                        iweights, first = None, add_full_columns('ft', pair_counts)
                    field_template_terms[name].append((iregion, igroup, iweights, first))

        # Template x template: one pair-count function per pair of templates (leg A, leg B), that of their mean windows, giving the
        # covariance M(s, s') of their shell means. S needs Lambda_1 M Lambda_2^T: a rank-one response on either side is summed over during the
        # angular integral (M(s, s') = M(s', s) with the mean windows swapped: the same pair-count function). Record which side is rank one.
        template_template_terms = []  # (template index 1 (A), index 2 (B), rank-one side 'both' / 'first' / 'second' / None, index of lambda, first column)
        if template_template is not None:
            for i1, template1 in enumerate(templates_a):
                for i2, template2 in enumerate(templates_b):
                    pair_counts = template_template['cross_pairs'][i1, i2][None, :]  # (1, n_theta): the degree L' enters through the overlap C, not here
                    if template2.kind == 'outer':  # M lambda_2
                        side = 'both' if template1.kind == 'outer' else 'second'
                        iweights, first = add_rank_one_columns('tt', template2.response[2], pair_counts)
                    elif template1.kind == 'outer':  # M lambda_1
                        side = 'first'
                        iweights, first = add_rank_one_columns('tt', template1.response[2], pair_counts)
                    else:  # M(s, s')
                        side, iweights, first = None, None, add_full_columns('tt', pair_counts)
                    template_template_terms.append((i1, i2, side, iweights, first))

        # the columns as arguments of the jitted function: for each pair of fields, all full columns (n_theta, n_full), and the rank-one
        # columns, one array (n_theta, n) per lambda (each its own width: the cost scales with the number of columns); the lambdas (n_lambda, n_shells)
        stacked_full_columns = {pairs: jnp.asarray(np.concatenate(columns, axis=0).T if columns else np.zeros((n_theta, 0)))
                                for pairs, columns in full_columns.items()}
        stacked_rank_one_columns = {pairs: [jnp.asarray(np.concatenate(columns[i], axis=0).T if i in columns else np.zeros((n_theta, 0)))
                                            for i in range(len(radial_weights_list))] for pairs, columns in rank_one_columns.items()}
        radial_weights_array = jnp.asarray(np.array(radial_weights_list) if radial_weights_list else np.zeros((0, n_shells)))
        # responses that are not rank one, as matrices Lambda(r, s)
        response_matrix = {id(t): np.diag(t.response[1]) if t.kind == 'diag' else t.response[1] for t in templates_a + templates_b if t.kind in ('diag', 'dense')}
        shotnoise_kernel = jnp.asarray(1. / (np.diff(np.asarray(model.redges) ** 3) / 3.))  # shot noise per unit amplitude: delta_D(r - s) / r^2 on the shells
        degree_weights = 2 * jnp.arange(n_degrees) + 1  # 2L' + 1
        project, bessel_table = _bessel_projector(model.redges, model.lmax, model.norm, k, ells)
        separations, shell_centers = jnp.asarray(model.separations), jnp.asarray(shell_centers)
        # blocks of rows_per_chunk shells r, the last one padded with the last shell; valid: 0 for the padding, which must not be summed
        rows_per_chunk = 8
        n_chunks = -(-n_shells // rows_per_chunk)
        chunk_shells = np.concatenate([np.arange(n_shells), np.full(n_chunks * rows_per_chunk - n_shells, n_shells - 1)]).reshape(n_chunks, rows_per_chunk)
        chunk_valid = (np.arange(n_chunks * rows_per_chunk) < n_shells).reshape(n_chunks, rows_per_chunk).astype('f8')
        chunks = (jnp.asarray(chunk_shells), jnp.asarray(chunk_valid))
        # degrees of the field x template kernels per group of consecutive blocks: L' <= kmax r + 20 + max(ells) at the farthest shell r of the
        # group (j_L'(kr) of the projection vanishes above), at most lmax; each group is a scan of its own, with the full and rank-one field x
        # template columns cut to its degrees (the columns of a (region, group of templates) are n_degrees consecutive ones)
        chunk_degrees = np.minimum(n_degrees, (float(np.max(k)) * np.asarray(model.redges)[1:][chunk_shells].max(axis=-1)).astype(int)
                                   + 21 + max(ells))
        radial_group_chunks = [np.asarray(index) for index in np.array_split(np.arange(n_chunks), max(min(radial_groups, n_chunks), 1)) if len(index)]
        radial_group_degrees = [int(chunk_degrees[index].max()) for index in radial_group_chunks]

        def cut_degrees(columns, n):  # the first n degrees of each block of n_exact columns, (n_theta, n_blocks * n)
            n_blocks = columns.shape[-1] // n_exact
            if n_blocks * n_exact != columns.shape[-1]: raise ValueError('field x template columns must come in blocks of n_exact')
            return columns[:, (np.arange(n_blocks)[:, None] * n_exact + np.arange(n)[None, :]).ravel()]

        # per radial group: the per-group columns of its exact degrees, and the shared columns of its degrees above lexact
        group_columns = [({'ft': cut_degrees(stacked_full_columns['ft'], min(n, n_exact)), 'tt': stacked_full_columns['tt'],
                           'high': jnp.asarray(high_columns[:, :max(n - n_exact, 0)])},
                          {'ft': [cut_degrees(c, min(n, n_exact)) for c in stacked_rank_one_columns['ft']], 'tt': stacked_rank_one_columns['tt']})
                         for n in radial_group_degrees]
        group_chunks = [(chunks[0][index], chunks[1][index]) for index in radial_group_chunks]

        def rank_one_rows(xi_weighted, columns):
            # sum_s K_c(r, s) lambda_w(s) for each lambda w and its columns c, padded with zeros to the largest number: (n_lambda, n_rows, n_max)
            n_max = max(c.shape[-1] for c in columns)
            return jnp.stack([jnp.pad(xi_weighted[iw] @ c, ((0, 0), (0, n_max - c.shape[-1]))) for iw, c in enumerate(columns)])

        def shotnoise_rows(ishells):  # the rows ishells of diag(shotnoise_kernel), (n_rows, n_shells)
            return jnp.where(ishells[:, None] == jnp.arange(n_shells)[None, :], shotnoise_kernel[None, :], 0.)

        def spectra(args, arrays):
            # P^ft, P^tf and P^tt, (3, len(ells), nk), for one theory: its correlation function multipoles and its shot-noise amplitude noise
            (xi_theory, noise), (group_columns, radial_weights_array, bessel_table) = args, arrays
            has_rank_one = radial_weights_array.shape[0] > 0

            def field_template_kernel_rows(name, ishells, kernels, rank_one_kernels, n):
                # degrees L' < n: the exact ones (n_e, from the per-group columns) then those above lexact (auto_{L'} times the shared kernels)
                n_e = min(n, n_exact)
                # rows r of S^{field x template}_L'(r, r') = sum_{b, a} g_b(r) g_a(r') sum_s K^{ba}_L'(r, s) Lambda_a(r', s), (n_degrees, n_rows,
                # n_shells) (Eq. 132), for the orientation name: b the regions of its field, a the groups of templates of the other leg; the
                # first n degrees (the columns cut to them: those of a (region, group) start at first // n_degrees * n)
                geometry, field_template = orientations[name]
                S = jnp.zeros((n, rows_per_chunk, n_shells))
                for iregion, igroup, iweights, first in field_template_terms[name]:
                    region, template = geometry[iregion], field_template['groups'][igroup][0]
                    region_radial = jnp.asarray(region.radial)[ishells]
                    first = first // n_exact * n_e
                    zero_separation = jnp.asarray(field_template['auto_pairs'][iregion, igroup])[:n]  # (n,), for the shot noise
                    if iweights is not None:  # rank one, Lambda_a(r', s) = alpha(r') lambda(s)
                        profile, radial_weights = template.response[1:]
                        # sum_s K(r, s) lambda(s), from the angular integral, plus the shot noise: (n_degrees, n_rows)
                        kernel = rank_one_kernels['ft'][iweights, :, first:first + n_e].T
                        if n > n_e: kernel = jnp.concatenate([kernel, zero_separation[n_e:, None] * rank_one_kernels['high'][iweights].T], axis=0)
                        kernel = kernel + noise * zero_separation[:, None] * (shotnoise_kernel * radial_weights)[ishells][None, :]
                        S = S + (region_radial[None, :, None] * kernel[:, :, None]) * (profile * template.radial)[None, None, :]
                    else:  # diagonal or dense Lambda_a(r', s)
                        # K(r, s), from the angular integral, plus the shot noise: (n_degrees, n_rows, n_shells)
                        kernel = jnp.moveaxis(kernels['ft'][:, :, first:first + n_e], -1, 0)
                        if n > n_e: kernel = jnp.concatenate([kernel, zero_separation[n_e:, None, None] * jnp.moveaxis(kernels['high'], -1, 0)], axis=0)
                        kernel = kernel + noise * zero_separation[:, None, None] * shotnoise_rows(ishells)[None]
                        # sum_s K(r, s) Lambda(r', s)
                        if template.kind == 'diag': kernel = kernel * template.response[1][None, None, :]
                        else: kernel = jnp.einsum('lrs,us->lru', kernel, template.response[1])
                        S = S + region_radial[None, :, None] * kernel * template.radial[None, None, :]
                return S

            def field_template_rows(carry, chunk, full_pair_counts, rank_one_pair_counts, n):
                # the angular integrals of the theory for the rows r of the block, all columns in one pass, the first n degrees
                ishells, valid = chunk
                xi_rs = _correlation_rows(shell_centers[ishells], shell_centers, model.theta, separations, xi_theory[None], ellsin)[0]  # (n_rows, n_shells, n_theta)
                # K_c(r, s), (n_rows, n_shells, n_full); 'high': Xi_{L'}(r, s) of the degrees above lexact, shared by all groups
                kernels = {pairs: jnp.einsum('rsq,qc->rsc', xi_rs, full_pair_counts[pairs]) for pairs in ['ft', 'tt', 'high']}
                rank_one_kernels = {}
                if has_rank_one:  # sum over s against lambda(s) first, then over theta (Sec. VI A, "Numerical evaluation": ~200 times faster)
                    xi_weighted = jnp.einsum('rsq,ws->wrq', xi_rs, radial_weights_array)  # (n_lambda, n_rows, n_theta)
                    rank_one_kernels = {pairs: rank_one_rows(xi_weighted, rank_one_pair_counts[pairs]) for pairs in ['ft', 'tt']}
                    rank_one_kernels['high'] = jnp.einsum('wrq,qc->wrc', xi_weighted, full_pair_counts['high'])  # (n_lambda, n_rows, n_high)
                S_ft = field_template_kernel_rows('ft', ishells, kernels, rank_one_kernels, n) * valid[None, :, None]
                # P^tf: the line of sight on the templates, S^tf_L'(r, r') = S^{field B x templates A}_L'(r', r); one leg: S^ft_L'(r', r)
                S_tf = field_template_kernel_rows('tf', ishells, kernels, rank_one_kernels, n) * valid[None, :, None] if model.cross else S_ft
                carry = carry + jnp.stack([project(S_ft, bessel_table, rows=ishells), project(S_tf, bessel_table, transpose=True, rows=ishells)])
                return carry, (kernels['tt'], rank_one_kernels.get('tt', None))

            # one scan per radial group of blocks, each with its degrees; the template x template kernels of all blocks, in order
            ft_tf, tt_parts = jnp.zeros((2, len(ells), len(k))), []
            for (full_pair_counts, rank_one_pair_counts), group_chunk, n in zip(group_columns, group_chunks, radial_group_degrees):
                ft_tf, part = jax.lax.scan(functools.partial(field_template_rows, full_pair_counts=full_pair_counts, rank_one_pair_counts=rank_one_pair_counts, n=n),
                                           ft_tf, group_chunk)
                tt_parts.append(part)
            tt_kernels = jnp.concatenate([part[0] for part in tt_parts], axis=0)
            tt_rank_one_kernels = jnp.concatenate([part[1] for part in tt_parts], axis=0) if has_rank_one else None
            if not template_template_terms: return jnp.concatenate([ft_tf, jnp.zeros((1, len(ells), len(k)))], axis=0)
            # the template x template kernels of all rows: (n_shells, n_shells, n_full) and (n_lambda, n_shells, n_max)
            tt_kernels = tt_kernels.reshape(n_chunks * rows_per_chunk, n_shells, tt_kernels.shape[-1])[:n_shells]
            if has_rank_one:
                tt_rank_one_kernels = jnp.moveaxis(tt_rank_one_kernels, 0, 1).reshape(len(radial_weights_list), n_chunks * rows_per_chunk, tt_rank_one_kernels.shape[-1])[:, :n_shells]

            # S^tt_L'(r, r') = sum_{a1, a2} (2L' + 1) C_{a1 a2, L'} g_a1(r) g_a2(r') [Lambda_a1 M Lambda_a2^T](r, r'), (Eq. 133), a1 the templates of
            # leg A, a2 those of leg B, M(s, s') the covariance of the shell means of the two templates, plus the shot noise
            overlap = jnp.asarray(template_template['C'][:, :, :n_degrees])  # C_{a1 a2, L'}: overlap of the two patterns at degree L'
            # both responses rank one, all such pairs at once: the amplitude covariance lambda_a1^T M lambda_a2 times alpha_a1(r) alpha_a2(r')
            both = [term for term in template_template_terms if term[2] == 'both']
            if both:
                i1, i2, _, iweights, first = (np.array(x) for x in zip(*both))
                weights1 = np.array([templates_a[i].response[2] for i in i1])
                weights2 = np.array([templates_b[i].response[2] for i in i2])
                # M lambda_a2, from the angular integral, plus the shot noise: (n_pairs, n_shells)
                covariance_weights2 = tt_rank_one_kernels[iweights, :, first]
                covariance_weights2 = covariance_weights2 + noise * template_template['auto_pairs'][i1, i2][:, None] * shotnoise_kernel[None, :] * weights2
                amplitude_covariance = jnp.zeros((len(templates_a), len(templates_b))).at[i1, i2].set(jnp.sum(covariance_weights2 * weights1, axis=-1))
                # alpha_a g_a of the templates of each leg
                profiles_a, profiles_b = (jnp.asarray(np.array([t.response[1] * t.radial if t.kind == 'outer' else np.zeros(n_shells) for t in templates]))
                                          for templates in (templates_a, templates_b))
                both_columns = jnp.einsum('ijl,ij,js->ils', overlap, amplitude_covariance, profiles_b)  # (n_templates A, n_degrees, n_shells)
            # one rank-one side: [Lambda_a1 M Lambda_a2^T](r, r') = left(r) right(r'), stacked over the pairs, with their degree weights
            # (2L' + 1) C_{a1 a2, L'}; no rank-one side: the matrices g_a1(r) [Lambda_a1 M Lambda_a2^T](r, r') g_a2(r'), one per pair
            left, right, pair_weights, dense_terms = [], [], [], []
            for i1, i2, side, iweights, first in template_template_terms:
                if side is not None: continue
                # M(s, s') comes from the angular integral, plus the shot noise
                template1, template2 = templates_a[i1], templates_b[i2]
                shell_covariance = tt_kernels[:, :, first] + noise * template_template['auto_pairs'][i1, i2] * jnp.diag(shotnoise_kernel)
                covariance = response_matrix[id(template1)] @ shell_covariance @ response_matrix[id(template2)].T
                dense_terms.append((degree_weights * overlap[i1, i2], template1.radial[:, None] * covariance * template2.radial[None, :]))
            # In a 'second' pair, Lambda_a2 = alpha_a2 lambda_a2 is rank one, so left = g_a1 Lambda_a1 (M lambda_a2) and right = alpha_a2 g_a2.
            # In a 'first' pair, Lambda_a1 = alpha_a1 lambda_a1 is rank one, so left = alpha_a1 g_a1 and right = g_a2 Lambda_a2 (M lambda_a1),
            # since M is symmetric. All the pairs of one template that is not rank one (e.g. a RIC part against all the others) are computed
            # at once, so that the size of the traced program does not grow with the number of pairs
            for side, owner in [('second', 0), ('first', 1)]:
                terms = [term for term in template_template_terms if term[2] == side]
                for iowner in sorted(set(term[owner] for term in terms)):
                    i1, i2, _, iweights, first = (np.array(x) for x in zip(*[term for term in terms if term[owner] == iowner]))
                    template = (templates_a, templates_b)[owner][iowner]
                    others = [templates_b[i] for i in i2] if owner == 0 else [templates_a[i] for i in i1]  # the rank-one template of each pair
                    other_profiles = np.array([t.response[1] * t.radial for t in others])  # alpha g of each rank-one template, (n_pairs, n_shells)
                    other_weights = np.array([t.response[2] for t in others])  # lambda of each rank-one template, (n_pairs, n_shells)
                    # M lambda of each rank-one template comes from the angular integral, plus the shot noise, (n_pairs, n_shells)
                    covariance_weights = (tt_rank_one_kernels[iweights, :, first]
                                          + noise * template_template['auto_pairs'][i1, i2][:, None] * shotnoise_kernel[None, :] * other_weights)
                    applied = template.radial[None, :] * (covariance_weights @ jnp.asarray(response_matrix[id(template)]).T)  # g Lambda (M lambda) for each pair
                    left.append(applied if owner == 0 else jnp.asarray(other_profiles))
                    right.append(jnp.asarray(other_profiles) if owner == 0 else applied)
                    pair_weights.append(degree_weights[None, :] * overlap[i1, i2])
            if left: left, right, pair_weights = jnp.concatenate(left), jnp.concatenate(right), jnp.concatenate(pair_weights)

            def template_template_rows(carry, chunk):
                # rows r of S^tt_L'(r, r'), (n_degrees, n_rows, n_shells), projected at once
                ishells, valid = chunk
                S_tt = jnp.zeros((n_degrees, rows_per_chunk, n_shells))
                if both: S_tt = S_tt + degree_weights[:, None, None] * jnp.einsum('ir,ils->lrs', profiles_a[:, ishells], both_columns)
                if len(left): S_tt = S_tt + jnp.einsum('plr,ps->lrs', pair_weights[:, :, None] * left[:, None, ishells], right)
                for weights, matrix in dense_terms: S_tt = S_tt + weights[:, None, None] * matrix[ishells][None]
                return carry + project(S_tt * valid[None, :, None], bessel_table, rows=ishells), None

            tt = jax.lax.scan(template_template_rows, jnp.zeros((len(ells), len(k))), chunks)[0]
            return jnp.concatenate([ft_tf, tt[None]], axis=0)

        t0 = time.time()
        # all theories (the columns of the window matrix) in one jitted map; the large arrays are arguments, not constants of the compiled code
        arrays = (group_columns, radial_weights_array, bessel_table)
        run = jax.jit(lambda xis, noises, arrays: jax.lax.map(lambda args: spectra(args, arrays), (xis, noises), batch_size=batch_size))
        ft, tf, tt = np.moveaxis(map_columns(run, arrays), 1, 0)  # each (ncol, len(ells), nk)
        logger.info(f'regular templates: {len(xi)} theory columns in {time.time() - t0:.0f} s (including compilation; degrees per radial group '
                    f'{radial_group_degrees} of {n_degrees}, {n_exact} exact), peak memory {get_peak_memory()}')

    if 'h' in removed_a or 'h' in removed_b:
        rc = (model.redges[1:] + model.redges[:-1]) / 2.
        nL = model.lmax + 1
        Lp = jnp.arange(nL)
        harmonic_a, harmonic_b = removed_a.get('h', []), removed_b.get('h', [])
        # the harmonic templates of both legs, once each (one leg: those of leg A); offset of those of leg B in the list
        harmonic = harmonic_a + harmonic_b if model.cross else harmonic_a
        offset_b = len(harmonic_a) if model.cross else 0
        # Eq. 166 [eq:amr_sysnet]. Columns 2 pi dtheta sin(theta) L_L(cos theta): C^{delta delta}_L(r, s), integrated against lambda_R (Eq. 164)
        pw = (2. * np.pi * jnp.asarray(model.wtheta)[None, :] * _legendre_matrix(model.lmax, np.cos(model.theta))).T
        project, V = _bessel_projector(model.redges, model.lmax, model.norm, k, ells)
        diag = jnp.asarray(1. / (np.diff(np.asarray(model.redges) ** 3) / 3.))
        dense = {'diag': lambda t: np.diag(t.response[1]), 'dense': lambda t: t.response[1], 'outer': lambda t: np.outer(*t.response[1:])}

        def regular_arrays(templates):  # responses Lambda_a(r', s') as dense matrices and radial profiles g_a of regular templates
            return jnp.asarray(np.array([dense[t.kind](t) for t in templates])), jnp.asarray(np.array([t.radial for t in templates]))

        # arguments of the jitted functions, not constants: the harmonic templates (lambda_R(s) ds, kappa_R(L), C^perp_R(L), g_R), the
        # footprints of each leg (g_b), and the couplings of each pair of fields present
        arrays = dict(pw=pw, V=V, radial_weights=jnp.asarray(np.array([t.response[1] for t in harmonic])),
                      removed_fraction=jnp.asarray(np.array([t.response[2][:nL] for t in harmonic])),
                      uncorrelated_power=jnp.asarray(np.array([t.response[3][:nL] for t in harmonic])),
                      gR=jnp.asarray(np.array([t.radial for t in harmonic])),
                      gb_a=jnp.asarray(np.array([reg.radial for reg in geometry_a])), gb_b=jnp.asarray(np.array([reg.radial for reg in geometry_b])))
        if ('f', 'h') in model.pairs: arrays['M_fh'] = jnp.asarray(model.pairs['f', 'h']['M'])  # field A x harmonic B, (nb, nR, nL', nL)
        if ('h', 'f') in model.pairs: arrays['M_hf'] = jnp.asarray(model.pairs['h', 'f']['M'])  # field B x harmonic A
        hh_index = model.pairs['h', 'h']['index'] if ('h', 'h') in model.pairs else []
        if hh_index:  # harmonic A x harmonic B, all pairs, (npairs, nL', nL); hh_same marks the pairs of the same weights, which share C^perp
            arrays['M_hh'] = jnp.asarray(model.pairs['h', 'h']['M'])
            arrays['hh_same'] = jnp.asarray(model.pairs['h', 'h']['same'], dtype='f8')
        if ('h', 't') in model.pairs:  # harmonic A x regular B
            arrays['N_ht'] = jnp.asarray(model.pairs['h', 't']['N'])
            arrays['Lam_b'], arrays['ga_b'] = regular_arrays(removed_b['t'])
        if ('t', 'h') in model.pairs:  # harmonic B x regular A (two legs only)
            arrays['N_th'] = jnp.asarray(model.pairs['t', 'h']['N'])
            arrays['Lam_a'], arrays['ga_a'] = regular_arrays(removed_a['t'])
        index_a, index_b = np.arange(len(harmonic_a)), offset_b + np.arange(len(harmonic_b))

        def column(args, arrays, with_uncorrelated=False):
            # P^ft, P^tf and P^tt of the harmonic templates, (3, len(ells), nk), for one theory column
            x, nn = args
            # (nR, nr, nL): int ds lambda_R(s) C_L(r, s), for all harmonic templates (both legs)
            proj = _angular_kernels(rc, model.theta, jnp.asarray(model.separations), x[None], ellsin, radial_weights=arrays['radial_weights'],
                                    rank_one_pair_counts=arrays['pw'])[1][0]
            proj = proj + nn * (diag[None, :, None] * arrays['radial_weights'][:, :, None])  # shot noise N delta_D(r - s) / r^2 in C^{delta delta}_L
            # Memory: each contraction below has two operands, one matrix product (dot_general); an einsum of three or four operands may be
            # evaluated through an intermediate with all their indices, e.g. (nR, na, nL', nr', nL) for Y below: ~200 GB per MPI rank for the
            # DR2 ELG at z 1.1-1.6
            kappa_proj = arrays['removed_fraction'][:, None, :] * proj  # kappa_R(L) int ds lambda_R(s) C_L(r, s), (nR, nr, nL)
            gR, V = arrays['gR'], arrays['V']

            def field_harmonic(M, gb, index):
                # Eq. 166 [eq:amr_sysnet], first line: S^fh_L'(r, r') = sum_{b, R} g_b(r) g_R(r') (2L' + 1) sum_L M^{bR}_{L'L} kappa_R(L)
                # int ds lambda_R C_L(r, s), b the regions of a field, R the harmonic templates (index) of the other leg
                coupled = jnp.einsum('bRml,Rrl->bRrm', M, kappa_proj[index])  # sum_L M_{L'L} kappa_L proj_L(r), (nb, nR, nr, nL')
                field_sum = jnp.einsum('br,bRrm->Rmr', gb, coupled)  # sum_b g_b(r) coupled, (nR, nL', nr)
                return (2 * Lp + 1)[:, None, None] * jnp.einsum('Rmr,Rs->mrs', field_sum, gR[index])

            def harmonic_regular(N, Lam, ga, index):
                # S^ht_L'(r, r') = sum_{R, a} g_R(r) g_a(r') (2L' + 1) sum_L N^{Ra}_{L'L} kappa_R(L) c_{Ra, L}(r'), with
                # c_{Ra, L}(r') = sum_s' Lambda_a(r', s') int ds lambda_R(s) C_L(s', s); R the harmonic templates (index) of one leg, a the regular
                # templates of the other
                c_ht = jnp.einsum('aus,RsL->RauL', Lam, kappa_proj[index]) * ga[None, :, :, None]  # g_a(r') kappa_R(L) c_{Ra, L}(r'), (nR, na, nr', nL)
                Y = jnp.einsum('RaML,RauL->RMu', N, c_ht)  # sum_a g_a(r') sum_L N_{L'L} kappa_L c_L(r'), (nR, nL', nr'): contracted over (a, L)
                return (2 * Lp + 1)[:, None, None] * jnp.einsum('Rr,RMu->Mru', gR[index], Y)

            zero = jnp.zeros((len(ells), len(k)))
            # P^ft: field A x harmonic templates of leg B; P^tf: harmonic templates of leg A x field B (one leg: the transpose of the former)
            S_ft = field_harmonic(arrays['M_fh'], arrays['gb_a'], index_b) if 'M_fh' in arrays else None
            ft = project(S_ft, V) if S_ft is not None else zero
            if model.cross: tf = project(field_harmonic(arrays['M_hf'], arrays['gb_b'], index_a), V, transpose=True) if 'M_hf' in arrays else zero
            else: tf = project(S_ft, V, transpose=True) if S_ft is not None else zero
            tt = zero
            if hh_index:
                # second line of Eq. 166: kappa_RA(L) kappa_RB(L) C^dd_L (C^dd_L = int int lambda_RA lambda_RB C_L) for all pairs (RA, RB) of
                # harmonic templates, + C^perp_{R, L} for the additive template, on the pairs of the same weights only
                ia, ib = (np.array(x) for x in zip(*hh_index))
                ia, ib = index_a[ia], index_b[ib]
                c = (arrays['removed_fraction'][ia] * arrays['removed_fraction'][ib] * jnp.einsum('prl,pr->pl', proj[ia], arrays['radial_weights'][ib])
                     + (arrays['hh_same'][:, None] * arrays['uncorrelated_power'][ia] if with_uncorrelated else 0.))
                template_sum = jnp.einsum('pml,pl->pm', arrays['M_hh'], c)[:, :, None] * gR[ia][:, None, :]  # (npairs, nL', nr)
                tt = tt + project((2 * Lp + 1)[:, None, None] * jnp.einsum('pmr,ps->mrs', template_sum, gR[ib]), V)
            # harmonic x regular templates, in P^tt with both orderings, the line of sight on leg A: harmonic A x regular B, and regular A x
            # harmonic B (the transpose of harmonic B x regular A; one leg: of harmonic A x regular A)
            S_ht = harmonic_regular(arrays['N_ht'], arrays['Lam_b'], arrays['ga_b'], index_a) if 'N_ht' in arrays else None
            if S_ht is not None: tt = tt + project(S_ht, V)
            if model.cross:
                if 'N_th' in arrays: tt = tt + project(harmonic_regular(arrays['N_th'], arrays['Lam_a'], arrays['ga_a'], index_b), V, transpose=True)
            elif S_ht is not None: tt = tt + project(S_ht, V, transpose=True)
            return jnp.stack([ft, tf, tt])

        t0 = time.time()
        vals = map_columns(jax.jit(lambda xs, ns, arrays: jax.lax.map(lambda args: column(args, arrays), (xs, ns), batch_size=batch_size)), arrays)
        ft, tf, tt = ft + vals[:, 0], tf + vals[:, 1], tt + vals[:, 2]  # (ncol, nell, nk), added to the regular templates'
        additive = np.asarray(jax.jit(lambda x, arrays: column((x, 0.), arrays, with_uncorrelated=True))(jnp.zeros((nin, s.size)), arrays))[2]
        logger.info(f'{len(xi)} theory columns in {time.time() - t0:.0f} s (including compilation), peak memory {get_peak_memory()}')
    allterms = {'ft': ft, 'tf': tf, 'tt': tt, 'total': -ft - tf + tt}  # Eq. 126 [eq:ric_cross_auto]

    # the observable multipoles averaged over the bins, on the observable and the theory of window
    if kweights is not None:
        average = lambda value: np.sum(np.reshape(value, np.shape(value)[:-1] + kweights.shape) * kweights, axis=-1)
        allterms = {term: average(value) for term, value in allterms.items()}
        if additive is not None: additive = average(additive)
    nk, nkin = len(pole.coords('k')), len(edgesin) if hats is None else hats.shape[1]
    out = {}
    for term in terms:
        val = allterms[term]  # (ncol, nell, nk)
        W = val[int(shotnoise):].reshape(len(ellsin), nkin, len(ells), nk)
        out[term] = WindowMatrix(observable=window.observable, theory=window.theory, value=np.transpose(W, (2, 3, 0, 1)).reshape(len(ells) * nk, -1))
        if shotnoise: out[term, 'shotnoise'] = val[0]
        if additive is not None and term in ('tt', 'total'): out[term, 'additive'] = additive
    return out


def compute_smooth2_ic_window_excess(model: IC2Model, theory: ObservableTree, window: WindowMatrix=None, separations: np.ndarray=None,
                                     shotnoise: float=0., flags: tuple=('quadrature',), return_correlation: bool=False, nquad: int=4,
                                     ninsub: int=10, batch_size: int=8, mpicomm=None) -> WindowMatrix:
    r"""
    Window matrix of the expected excess of the window of randoms that follow the data, e.g. shuffled randoms, which take the redshifts of the
    data. Their density is :math:`W (1 + \delta^{\rm t})`, with :math:`\delta^{\rm t}` the field of the templates they copy from the data, so
    their window correlation multipoles are those of the selection :math:`W` plus the correlation function of the copied field, the expected
    excess of the random pairs (:math:`IC^{ic,ic}` of Eq. 3.2 of arXiv:1904.08851). Over the pairs of points at distances :math:`r_1, r_2` from
    the observer and separated by :math:`s`,

    .. math::

        \Delta Q_\ell(s) = \frac{2\ell + 1}{4\pi \mathcal{N} s} \sum_{a_1, a_2} \int dr_1\, dr_2\, r_1 r_2\, g_{a_1}(r_1) g_{a_2}(r_2)
        [\Lambda_{a_1} M_{a_1 a_2} \Lambda_{a_2}^T](r_1, r_2)\, \Pi_{a_1 a_2}(\cos\theta)\, \mathcal{L}_\ell(\mu_1),

    with :math:`\theta` the angle between the two points, :math:`\mu_1` the cosine of their separation to the line of sight of the first one,
    and :math:`\mathcal{N}` the normalization of ``model``. For each pair of templates :math:`(a_1, a_2)`, :math:`g` are their radial profiles,
    :math:`\Lambda` their responses, :math:`M_{a_1 a_2}(s, s')` the covariance of the means of the density over their mean windows in the
    shells :math:`s, s'` at the fiducial power spectrum ``theory``, plus the shot noise of the data, and :math:`\Pi_{a_1 a_2}` the pair counts
    of their sky patterns per unit :math:`\cos\theta`, to the degree of the maps, :math:`3 n_{\rm side} - 1`. These are the quantities of the
    template auto term :math:`P^{\rm tt}` of :func:`compute_smooth2_ic_window`, here in configuration space, with no wavenumbers. The template
    field is constant within each shell, so over a pair of shells the integral runs over :math:`r_2 - r_1`, whose distribution is linear on at
    most three pieces. :math:`\Delta Q_\ell` multiplies the theory correlation function as the window does (a term of second order in the power
    spectrum, taken at the fiducial one). Its window matrix is built as the geometry window (:func:`mesh2.compute_smooth2_spectrum_window`), and
    the window of the selection is the window of these randoms minus it.

    Parameters
    ----------
    model : IC2Model
        The templates the randoms copy from the data alone, e.g. those of the RIC without the global integral constraint (the normalization
        of the window cancels it), with the normalization ``norm`` of the window. Regular templates only, not harmonic ones.
    theory : ObservableTree
        The fiducial power spectrum multipoles, labelled by ``ells`` (even), all on the same ``k`` bins, over each of which it is constant (top
        hats), as the geometry window reads its theory, e.g. a model on the theory bins of that window. Up to the ``qmax`` of ``model``, the
        largest wavenumber its angular integrals treat exactly.
    window : WindowMatrix
        The window matrix is on its observable and acts on its theory (values ignored), as :func:`compute_smooth2_ic_window`: the geometry
        window of the measurement, or a template, e.g. at points ``k`` (no edges) for a removal kernel, with a theory in bands or at points.
        Not needed with ``return_correlation``.
    separations : array, optional
        Separations at which :math:`\Delta Q_\ell` is computed, and from which its window matrix is integrated. Default: 4096 separations spaced
        logarithmically from 0.01 to twice the largest distance of the shells of ``model``, the largest separation of a pair. The multipoles
        are the even ones the window matrix reads, up to the largest observable plus the largest theory multipole of ``window``; 0 to 8
        without ``window``.
    shotnoise : float, default=0.
        Shot noise of the data the templates are measured from (e.g. that of the measured power spectrum).
    flags : tuple, default=('quadrature',)
        As :func:`mesh2.compute_smooth2_spectrum_window`, e.g. those of the geometry window.
    return_correlation : bool, default=False
        Return :math:`\Delta Q_\ell(s)` instead of its window matrix (``window`` is then not needed).
    nquad : int, default=4
        Gauss-Legendre points on each linear piece of the distribution of :math:`r_2 - r_1` over a pair of shells.
    ninsub : int, default=10
        With a theory of ``window`` at points, as :func:`compute_smooth2_ic_window`.
    batch_size : int, default=8
        Separations evaluated together, each on about :math:`3\, n_{\rm quad}\, n_{\rm shell}^2` points per pair of templates (memory).
    mpicomm : MPI communicator, optional
        Splits the separations over the MPI ranks; all ranks get the result.

    Returns
    -------
    excess : WindowMatrix
        The window matrix of :math:`\Delta Q_\ell`, or with ``return_correlation`` :math:`\Delta Q_\ell(s)` (ObservableTree of the multipoles
        ``ells`` on the separations ``s``, with the line of sight of the first point).

    Examples
    --------
    The window matrix of the selection from randoms shuffled from the data, with ``correlation`` their window correlation multipoles (e.g.
    from :func:`mesh2.compute_mesh2_correlation_window`), ``bin`` the binning of the power spectrum, ``edgesin`` the theory bins, ``theory``
    the fiducial power spectrum on them and ``shotnoise`` that of the measured power spectrum (the excess has the normalization of ``model``,
    which must be that of ``wgeo``):

    >>> wgeo = compute_smooth2_spectrum_window(correlation, edgesin=edgesin, ellsin=(0, 2, 4), bin=bin)
    >>> model = IC2Model(geometry, ric_templates(geometry, shuffle), norm=norm, lmax=lmax, wsum=wsum, gic=False)
    >>> excess = compute_smooth2_ic_window_excess(model, theory, wgeo, shotnoise=shotnoise)
    >>> wselection = wgeo.clone(value=wgeo.value() - excess.value())
    """
    if not return_correlation and window is None: raise ValueError('the window matrix needs window')
    (_, removed_a), (_, removed_b) = model.legs()
    if 'h' in removed_a or 'h' in removed_b: raise NotImplementedError('harmonic templates: randoms copy the regular templates only')
    if ('t', 't') not in model.pairs: raise ValueError('the model has no templates')
    t0 = time.time()
    redges = np.asarray(model.redges, dtype='f8')
    separations = np.geomspace(1e-2, 2. * redges[-1], 4096) if separations is None else np.asarray(separations, dtype='f8')
    # the multipoles of Delta Q that the window matrix reads: up to the largest output plus the largest theory multipole
    ellmax = 8
    if window is not None:
        ellmax = max(int(ell) for ell in window.observable.ells) + max(int(ell[0] if isinstance(ell, tuple) else ell) for ell in window.theory.ells)
    ells = list(range(0, ellmax + 1, 2))
    # the fiducial correlation function multipoles at the separations of the model, from the theory constant in each of its bins, as the
    # geometry window reads it
    theory_ells = list(theory.ells)
    theory_edges = theory.get(ells=theory_ells[0]).edges('k')
    if not all(np.shape(theory.get(ells=ell).edges('k')) == theory_edges.shape and np.allclose(theory.get(ells=ell).edges('k'), theory_edges) for ell in theory_ells):
        raise ValueError('theory: the multipoles must share their k bins')
    if np.any(np.diff(theory_edges, axis=-1) <= 0.): raise ValueError('theory: its k bins must have a width (top hats)')
    if getattr(model, 'qmax', None) is not None and np.max(theory_edges) > model.qmax * (1. + 1e-9):
        logger.warning(f'theory up to k = {np.max(theory_edges):.3f} > qmax = {model.qmax} of the model\'s angular quadrature: not integrated exactly')
    model_separations = jnp.asarray(model.separations)
    xi = jnp.array([BesselIntegral(jnp.asarray(theory_edges), model_separations, ell=ell, edges=True, method='exact', mode='backward', volume=True)(theory.get(ells=ell).value())
                    for ell in theory_ells])  # (len(theory_ells), n_separations)

    # g_a1(r1) [Lambda_a1 M Lambda_a2^T](r1, r2) g_a2(r2) of each pair of templates, M(s, s') the covariance of their means in the shells s, s':
    # the angular integral of the theory against the pair counts of their mean windows (as for P^tt), plus the shot noise
    template_template = model.pairs['t', 't']
    templates_a, templates_b = removed_a['t'], removed_b['t']
    pairs = [(i1, i2) for i1 in range(len(templates_a)) for i2 in range(len(templates_b))]
    shell_centers = (redges[1:] + redges[:-1]) / 2.
    pair_counts = jnp.asarray(np.array([template_template['cross_pairs'][i1, i2] for i1, i2 in pairs]).T)  # (n_theta, n_pairs)
    covariances = np.asarray(_angular_kernels(shell_centers, model.theta, model_separations, xi[None], theory_ells, full_pair_counts=pair_counts)[0][0])
    responses = {'diag': lambda t: np.diag(t.response[1]), 'dense': lambda t: t.response[1], 'outer': lambda t: np.outer(*t.response[1:])}
    radial_weights = []
    for ipair, (i1, i2) in enumerate(pairs):
        template1, template2 = templates_a[i1], templates_b[i2]
        covariance = covariances[..., ipair] + shotnoise * template_template['auto_pairs'][i1, i2] * np.diag(3. / np.diff(redges**3))
        covariance = responses[template1.kind](template1) @ covariance @ responses[template2.kind](template2).T
        radial_weights.append(template1.radial[:, None] * covariance * template2.radial[None, :])
    radial_weights = jnp.asarray(np.array(radial_weights))  # (n_pairs, n_shells, n_shells)

    # the pair counts of the sky patterns per unit cos(theta), 2 pi sum_L (2L + 1) C_L L_L(cos theta), on a grid of theta fine enough for
    # linear interpolation: 16 points per pi / (L_max + 1), about 32 per oscillation of the highest degree
    overlaps = np.array([template_template['C'][i1, i2] for i1, i2 in pairs])  # (n_pairs, L_max + 1)
    degrees = np.arange(overlaps.shape[-1])
    theta = np.linspace(0., np.pi, 16 * degrees.size + 1)
    theta_step = theta[1] - theta[0]
    patterns = jnp.asarray(2. * np.pi * ((2 * degrees + 1) * overlaps) @ np.asarray(_legendre_matrix(degrees[-1], np.cos(theta))))  # (n_pairs, n_theta)

    # Over the pair of shells (i, j), d = r2 - r1 has the density T(d), the length of the overlap of [a_i, b_i] + d and [a_j, b_j]. It is
    # linear between the breaks a_j - b_i, then a_j - a_i and b_j - b_i (in increasing order), then b_j - a_i
    lower, upper = redges[:-1], redges[1:]
    breaks = jnp.asarray(np.stack([lower[None, :] - upper[:, None], np.minimum(lower[None, :] - lower[:, None], upper[None, :] - upper[:, None]),
                                   np.maximum(lower[None, :] - lower[:, None], upper[None, :] - upper[:, None]), upper[None, :] - lower[:, None]]))
    nodes, node_weights = np.polynomial.legendre.leggauss(nquad)
    ell_weights = (2 * np.array(ells) + 1) / (4. * np.pi * model.norm)

    def excess_at(separation, arrays):
        # Delta Q_ell at one separation s, (len(ells),); s = 0 is the limit, taken just above
        breaks, radial_weights, patterns = arrays
        separation = jnp.maximum(separation, 1e-8 * redges[-1])
        low, high = jnp.clip(breaks[:-1], -separation, separation), jnp.clip(breaks[1:], -separation, separation)  # the pieces within |d| <= s
        half = (high - low)[..., None] / 2.
        difference = (low + high)[..., None] / 2. + half * nodes  # d at the Gauss-Legendre points of each piece, (3, n_shells, n_shells, nquad)
        # at d, r1 runs over the overlap of [a_i, b_i] and [a_j, b_j] - d, of length T(d); r1 r2 is taken at its centre
        start = jnp.maximum(lower[:, None, None], lower[None, :, None] - difference)
        stop = jnp.minimum(upper[:, None, None], upper[None, :, None] - difference)
        r1 = (start + stop) / 2.
        r2 = r1 + difference
        sin2 = (separation**2 - difference**2) / (4. * r1 * r2)  # sin^2(theta / 2), from s^2 = d^2 + 4 r1 r2 sin^2(theta / 2)
        valid = (stop > start) & (sin2 <= 1.)
        sin2 = jnp.where(valid, sin2, 0.)
        mu = (difference - 2. * r2 * sin2) / separation  # (x2 - x1) . x1^ / s = (r2 cos(theta) - r1) / s
        # the pattern pair counts at theta, linearly interpolated
        position = 2. * jnp.arcsin(jnp.sqrt(sin2)) / theta_step
        index = jnp.clip(jnp.floor(position).astype(jnp.int32), 0, theta.size - 2)
        fraction = position - index
        pattern = patterns[:, index] * (1. - fraction) + patterns[:, index + 1] * fraction  # (n_pairs, 3, n_shells, n_shells, nquad)
        integrand = jnp.einsum('pij,pkijq->kijq', radial_weights, pattern) * jnp.where(valid, (stop - start) * r1 * r2, 0.) * half * node_weights
        return jnp.sum(_legendre(ells, mu) * integrand, axis=(1, 2, 3, 4)) * ell_weights / separation

    index = np.arange(separations.size) if mpicomm is None else np.array_split(np.arange(separations.size), mpicomm.size)[mpicomm.rank]
    run = jax.jit(lambda separations, arrays: jax.lax.map(lambda separation: excess_at(separation, arrays), separations, batch_size=batch_size))
    values = np.asarray(run(jnp.asarray(separations[index]), (breaks, radial_weights, patterns))) if index.size else np.zeros((0, len(ells)))
    if mpicomm is not None: values = np.concatenate(mpicomm.allgather(values), axis=0)
    logger.info(f'window excess: {separations.size} separations, {len(pairs)} pairs of templates, {redges.size - 1} shells, in {time.time() - t0:.0f} s')
    excess = ObservableTree([ObservableLeaf(value=values[:, ill], s=separations, coords=['s'], attrs=dict(los='firstpoint')) for ill in range(len(ells))],
                            ells=ells)
    if return_correlation: return excess
    from .mesh2 import compute_smooth2_spectrum_window
    # built as the geometry window, on the observable of window and its theory: its bands, or the hat functions of its points
    edgesin, hats = _get_theory_bands(window.theory, ninsub=ninsub)
    if hats is None:
        value = compute_smooth2_spectrum_window(excess, edgesin=window.theory, bin=window.observable, flags=flags).value()
    else:
        ellsin = [int(ell) for ell in window.theory.ells]
        value = np.asarray(compute_smooth2_spectrum_window(excess, edgesin=edgesin, ellsin=ellsin, bin=window.observable, flags=flags).value())
        value = (value.reshape(len(value), len(ellsin), len(edgesin)) @ hats).reshape(len(value), -1)
    return WindowMatrix(observable=window.observable, theory=window.theory, value=value)


def get_smooth3_ic_kernel(window: WindowMatrix, kmax: float=None, dk: float=0.002, qnodes: np.ndarray | str='auto', dq: float=0.005,
                          qmax: float=None, ells: tuple=(0, 2, 4, 6, 8), ellsin: tuple=(0, 2, 4)) -> WindowMatrix:
    r"""
    The grid of the removal kernels of :func:`compute_smooth3_ic_window`: a window matrix of zeros, on which :func:`compute_smooth2_ic_window`
    computes the window of :math:`P^{\rm ft}` (or of another power spectrum the bispectrum window reads, e.g. :math:`P^\eta` with
    ``ells=(0, 2, 4)``). Its observable has the multipoles ``ells`` at the points :math:`k` spaced by ``dk`` from ``dk / 2`` to ``kmax``, without
    edges (the kernels are read as functions of :math:`k`, linear in between); its theory has the multipoles ``ellsin`` at the nodes ``qnodes``,
    or in the top-hat bands of width ``dq``.

    Parameters
    ----------
    window : WindowMatrix
        The geometry window of the bispectrum, which sets the defaults of ``kmax`` and ``qmax``.
    kmax : float, optional
        Largest leg removed, at most the largest wavenumber of the theory of ``window``. Default: the largest leg edge of the observable of
        ``window`` (its largest point if it has no edges), so that every measured triangle has all its legs removed (e.g. 0.205 for the Sugiyama-diagonal LRG bispectrum, 0.4 for the
        Scoccimarro one). Below that, the larger legs of a triangle get no removal.
    dk : float, default=0.002
        Spacing of the points :math:`k`, finer than the variation of the kernel.
    qnodes : array, 'auto' or None, default='auto'
        Nodes of :math:`q` between which the theory is linear (a theory at points of :func:`compute_smooth2_ic_window`, one theory column per
        node). With 'auto', from 0, spaced 0.005 below :math:`q = 0.06`, where the kernels vary on the window scale, and 0.01 above, up to
        ``qmax`` (37 nodes at ``kmax`` 0.2); on the B(k) IC window of the DR2 LRG 0.4-0.6 NGC with the angular cut, these nodes are within
        0.002 sigma_DR2 of bands of 0.005. With None, the theory is constant in the bands of width ``dq``.
    dq : float, default=0.005
        With ``qnodes=None``, the width of the theory bands, from 0 to ``qmax``.
    qmax : float, optional
        Largest :math:`q` of the theory, the modes the removal reads in the theory bispectrum. Default: 1.5 ``kmax``, at most the largest
        wavenumber of the theory of ``window``.
    ells, ellsin : tuple, default=(0, 2, 4, 6, 8), (0, 2, 4)
        Multipoles of the observable and of the theory.

    Returns
    -------
    kernel : WindowMatrix
    """
    kmax_theory = np.max(next(iter(window.theory)).coords('k'))
    if kmax is None:  # the largest leg edge of the observable (its largest point without edges)
        poles = [window.observable.get(**label) for label in window.observable.labels()]
        kmax = max(np.max(pole.coords('k') if pole.edges('k', default=None) is None else pole.edges('k')) for pole in poles)
    kmax = min(kmax, kmax_theory)
    if qmax is None: qmax = min(1.5 * kmax, kmax_theory)
    if isinstance(qnodes, str) and qnodes == 'auto':
        qnodes = np.unique(np.round(np.concatenate([np.arange(0., 0.06, 0.005), np.arange(0.06, qmax + 1e-9, 0.01)]), 10))
        qnodes = qnodes[qnodes <= qmax + 1e-9]
    if qnodes is None:
        qedges = np.arange(0., qmax + 1e-9, dq)
        coords = dict(k=(qedges[:-1] + qedges[1:]) / 2., k_edges=np.column_stack([qedges[:-1], qedges[1:]]))
    else:
        coords = dict(k=np.asarray(qnodes, dtype='f8'))
    k = np.arange(dk / 2., kmax + dk, dk)
    observable = Mesh2SpectrumPoles([Mesh2SpectrumPole(k=k, num_raw=np.zeros_like(k), ell=ell) for ell in ells])
    theory = Mesh2SpectrumPoles([Mesh2SpectrumPole(**coords, num_raw=np.zeros_like(coords['k']), ell=ell) for ell in ellsin])
    return WindowMatrix(observable=observable, theory=theory, value=np.zeros((observable.size, theory.size)))


def compute_smooth3_ic_window_excess(model: IC2Model, theory: ObservableTree, window: WindowMatrix, shotnoise: float=0., kmax: float=None,
                                     dk: float=0.002, qnodes: np.ndarray | str='auto', dq: float=0.005, qmax: float=None, ninsub: int=10,
                                     batch_size: int=8, mpicomm=None, **kwargs) -> WindowMatrix:
    r"""
    Window matrix of the expected excess of the bispectrum window of randoms that follow the data, e.g. shuffled randoms, which take the
    redshifts of the data: the bispectrum window of the selection is the window of these randoms minus it. Their triplets are those of the
    selection times :math:`1 + \sum_{i < j} \delta^{\rm t}_i \delta^{\rm t}_j` (the cubic term neglected), with :math:`\delta^{\rm t}` the
    field of the templates they copy. On the pair of legs :math:`(i, j)`, the third leg :math:`m` unchanged, the excess acts on the bispectrum
    as the excess of the pairs :math:`\Delta Q_\ell(s)` acts on the power spectrum, through its window matrix :math:`E(k, q)`
    (:func:`compute_smooth2_ic_window_excess`). This is the form of the removal of one leg, with :math:`E` in place of the window of
    :math:`P^{\rm ft}`. :func:`compute_smooth3_ic_window` with :math:`E` as ``model`` (the same for the three legs) reads the removal kernel
    :math:`\tau = -E` on each leg, the triangle of the replaced leg and either of the two others, half each, so that each pair :math:`(i, j)` is
    counted once, as leg :math:`i` and as leg :math:`j` replaced with :math:`m` kept, half each. Its ``'BB'``, composed with the geometry window
    as the removal is (the same approximations), is minus the window matrix of the excess.

    Parameters
    ----------
    model : IC2Model
        The templates the randoms copy from the data alone, e.g. those of the RIC without the global integral constraint (the normalization
        of the window cancels it), with the field weights and the normalization of the integral-constraint window of the bispectrum.
    theory : ObservableTree
        The fiducial power spectrum multipoles, as :func:`compute_smooth2_ic_window_excess` (on their own bins, not those of the kernel).
    window : WindowMatrix
        The geometry window of the bispectrum, as :func:`compute_smooth3_ic_window`: the output is on its observable and acts on its theory.
    shotnoise : float, default=0.
        Shot noise of the data the templates are measured from (e.g. that of the measured power spectrum).
    kmax, dk, qnodes, dq, qmax : as :func:`get_smooth3_ic_kernel`, the grid of :math:`E`, as that of a removal kernel.
    ninsub, batch_size, mpicomm : as :func:`compute_smooth2_ic_window_excess` (``batch_size``: separations of the pair excess evaluated
        together; ``mpicomm`` splits them over the MPI ranks, and all ranks get the result).
    **kwargs : dict
        Other arguments of :func:`compute_smooth3_ic_window`, e.g. its quadrature ``nmu``, ``nc``, ``npsi``, ``nx``.

    Returns
    -------
    excess : WindowMatrix

    Examples
    --------
    The bispectrum window matrix of the selection from randoms shuffled from the data, with ``wgeo`` the geometry window of the bispectrum
    (computed with the theory multipoles the removal needs), ``theory`` the fiducial power spectrum and ``shotnoise`` that of the measured
    power spectrum:

    >>> model = IC2Model(geometry, ric_templates(geometry, shuffle), norm=norm, lmax=lmax, wsum=wsum, gic=False)
    >>> excess = compute_smooth3_ic_window_excess(model, theory, wgeo, shotnoise=shotnoise)
    >>> wselection = wgeo.clone(value=wgeo.value() - excess.value())
    """
    kernel = get_smooth3_ic_kernel(window, kmax=kmax, dk=dk, qnodes=qnodes, dq=dq, qmax=qmax)
    excess = compute_smooth2_ic_window_excess(model, theory, kernel, shotnoise=shotnoise, ninsub=ninsub, batch_size=batch_size, mpicomm=mpicomm)
    excess = compute_smooth3_ic_window(excess, window, **kwargs)['BB']
    return excess.clone(value=-excess.value())

# Angular power spectrum

def projected_weights(template: Template) -> np.ndarray:
    r"""
    Radial weights :math:`w(s)` with which the projection of a region or a template along the line of sight reads the density on the shells.

    A region projects its field as :math:`\sum_r V_r g(r) \delta(r \hat{x})`, so its weights are :math:`w = V g`, with :math:`V_r` the volume
    :math:`\int r^2 dr` of shell :math:`r`. The amplitude of a template reads the density with :math:`w_a = (V g_a)^T \Lambda_a`, whatever its
    response. A harmonic template reads it with :math:`w_R = (\sum_r V_r g_R(r)) \lambda_R`, and its removed fraction is kept apart.

    Parameters
    ----------
    template : Template
        A region of the geometry, or a template.

    Returns
    -------
    weights : array (nshell,)
    """
    volume_radial = np.diff(template.redges**3) / 3. * template.radial  # V_r g(r)
    kind = template.kind
    if kind is None: return volume_radial
    if kind == 'diag': return volume_radial * template.response[1]
    if kind == 'dense': return volume_radial @ template.response[1]
    if kind == 'outer': return np.sum(volume_radial * template.response[1]) * template.response[2]
    return np.sum(volume_radial) * template.response[1]  # 'harmonic'


def limber_angular_spectrum(redges: np.ndarray, power, reference: tuple=None):
    r"""
    Theory angular power spectrum of two projections of the density on the shells ``redges`` in the Limber approximation, the
    ``angular_spectrum`` input of :func:`compute_angular2_ic_window`.

    .. math::

        C_\ell(w_1, w_2) = \sum_r \frac{w_1(r) w_2(r)}{r^2 \Delta r} P\left(\frac{\ell + 1/2}{r}, r\right),

    where :math:`w_1`, :math:`w_2` are the radial weights per shell (summing to 1 for a normalized redshift distribution) and :math:`r`,
    :math:`\Delta r` are the centre and width of each shell.

    Parameters
    ----------
    redges : array (nshell + 1,)
        Edges of the distance shells, those of the model.
    power : callable
        ``power(k, r)``, the theory power spectrum at the wavenumbers ``k`` (nshell, nell) and distances ``r`` (nshell, 1), broadcast.
    reference : tuple, optional
        Radial weights ``(w_1, w_2)`` of the reference spectrum, e.g. those of the sample twice for :math:`C^{gg}_\ell`
        (:func:`projected_weights`). If given, the ratio :math:`C_\ell(w_1, w_2) / C_\ell({\rm reference})` is returned instead, and
        :func:`compute_angular2_ic_window` then gives the window on the reference theory spectrum, with the other spectra fixed relative to
        it by ``power`` (e.g. at the fiducial cosmology).

    Returns
    -------
    angular_spectrum : callable
        ``angular_spectrum(kernel1, kernel2, ell)``.
    """
    redges = np.asarray(redges, dtype='f8')
    centers, widths = (redges[1:] + redges[:-1]) / 2., np.diff(redges)

    def spectrum(kernel1, kernel2, ell):
        power_columns = power((ell[None, :] + 0.5) / centers[:, None], centers[:, None])  # P((l + 1/2) / r, r), (nshell, nell)
        return np.sum((kernel1 * kernel2 / (centers**2 * widths))[:, None] * power_columns, axis=0)

    if reference is None: return spectrum

    def ratio(kernel1, kernel2, ell):
        return spectrum(kernel1, kernel2, ell) / spectrum(*reference, ell)

    return ratio


def compute_angular2_ic_window(model: IC2Model, angular_spectrum=None, terms: tuple=('total',), shotnoise: bool=True) -> dict:
    r"""
    Window matrices of the change of the measured angular power spectrum (pseudo-:math:`C_\ell`) of a projected sample when the templates
    are removed.

    The change is :math:`\Delta \tilde{C}_{L'} = -\tilde{C}^{\rm ft}_{L'} - \tilde{C}^{\rm tf}_{L'} + \tilde{C}^{\rm tt}_{L'}`, for the field
    and templates of ``model`` (the same :class:`IC2Model` as for the 3D power spectrum) projected along the line of sight. The angular map of a
    catalog, data weights minus :math:`\alpha` randoms, is the field :math:`W \delta` minus what the templates remove, summed over the shells,
    :math:`f(\hat{x}) = \sum_b \Theta_b(\hat{x}) \sum_r V_r g_b(r) \delta(r \hat{x})`, where :math:`V_r = \int r^2 dr` over shell :math:`r`.
    ``model.norm`` (with ``wsum``) is the normalization of the measured spectrum, e.g. :math:`\int d^2\hat{x}\, \bar{n}_1 \bar{n}_2 / (4\pi)`
    with :math:`\bar{n}` the density of the randoms per steradian. Add the result to the window of the plain pseudo-:math:`C_\ell` estimator,
    before binning and decoupling.

    In projection every template is of rank one. Its amplitude reads the density through its mean window :math:`U_a` with the radial weights
    :math:`w_a` (:func:`projected_weights`), and the field of region :math:`b` reads it with :math:`w_b = V g_b`. With :math:`C_l(w, w')` the
    theory cross angular power of two projections :math:`\sum_s w(s) \delta(s \hat{x})`,

    .. math::

        \tilde{C}^{\rm ft}_{L'} = \frac{1}{2L' + 1} \sum_{b, a} \sum_l (2l + 1) C_l[\Theta_b \Theta_{a, L'}, U_a]\, C_l(w_b, w_a),
        \qquad
        \tilde{C}^{\rm tt}_{L'} = \sum_{a, a'} C_{L'}[\Theta_a, \Theta_{a'}] \sum_l (2l + 1) C_l[U_a, U_{a'}]\, C_l(w_a, w_{a'}),

    where :math:`\Theta_{a, L'}` is the degree-:math:`L'` part of the pattern and :math:`C_l[\phi, \psi]` is the cross angular power of two
    maps, the geometric factors of :attr:`IC2Model.pairs`. Harmonic templates (SYSNet) add
    :math:`\sum_L M^{bR}_{L'L} \kappa_R(L) C_L(w_b, w_R)` to :math:`\tilde{C}^{\rm ft}`, and
    :math:`\sum_{R'} \sum_L M^{RR'}_{L'L} [\kappa_R(L) \kappa_{R'}(L) C_L(w_R, w_{R'}) + \delta_{RR'} C^{\perp\perp}_{R, L}]` and twice
    :math:`\sum_L N^{Ra}_{L'L} \kappa_R(L) C_L(w_a, w_R)` to :math:`\tilde{C}^{\rm tt}`. These are the projections of Eq. 166 [eq:amr_sysnet].

    The theory is one reference spectrum :math:`C^{\rm ref}_l` (e.g. :math:`C^{gg}_l` of the sample, or :math:`C^{\kappa g}_l`). Each pair of
    projections takes :math:`C_l(w, w') = C^{\rm ref}_l\, \rho_l(w, w')`, where ``angular_spectrum`` gives :math:`\rho_l`. For a cross spectrum
    of two legs (e.g. CMB lensing and galaxies), :math:`w` is that of leg A and :math:`w'` that of leg B.

    Parameters
    ----------
    model : IC2Model
        The survey geometry and templates, as for the 3D power spectrum. One leg gives the auto spectrum, two legs the cross spectrum. For CMB
        lensing x galaxies, leg A is the lensing map (``geometry`` is its mask, with ``radial`` such that :math:`\sum_r V_r g(r)` is the
        integral of the mask, and no template) and leg B the galaxies. As the lensing map has no :math:`\alpha`, build the model with
        ``gic=False`` and the templates ``ic + gic_templates(geometry_B, ic)`` of the galaxies. The theory columns are exact if the model has
        at least :math:`3 n_{\rm side}` angular nodes, i.e. ``qmax`` :math:`\geq (3 n_{\rm side} - 128) / r_{\rm max}`.
    angular_spectrum : callable, optional
        ``angular_spectrum(kernel1, kernel2, ell)`` is the ratio :math:`\rho_\ell` of the theory cross spectrum of the projections with the radial
        weights ``kernel1``, ``kernel2`` (normalized to sum 1) to the reference spectrum, at the degrees ``ell`` (0 .. :math:`3 n_{\rm side} - 1`).
        It may return a scalar. For a lensing leg, the kernel is that of its geometry, which the callable may ignore. If ``None``, all
        projections have the same spectrum (:math:`\rho = 1`). :func:`limber_angular_spectrum` with ``reference`` builds it at a fiducial
        cosmology. Without ``reference``, it gives the theory spectra themselves, and the prediction is then the window applied to ones.
    terms : tuple, default=('total',)
        Among ``'total'`` (:math:`\Delta \tilde{C}`), ``'ft'`` (the field of leg A and the templates of leg B), ``'tf'``, ``'tt'``.
    shotnoise : bool, default=True
        Also return the shot noise removed with the templates, per unit shot noise of the density (the :math:`N` of :math:`P(k) + N`), in the
        entries ``(term, 'shotnoise')``. It arises when the same galaxy is in the field and in the amplitude of a template.

    Returns
    -------
    out : dict
        ``{term: WindowMatrix}``, whose observable is :math:`\Delta \tilde{C}_{L'}` at :math:`L' = 0 ..` ``model.lmax`` and theory
        :math:`C^{\rm ref}_l` at :math:`l = 0 .. 3 n_{\rm side} - 1`, both unbinned. The entries ``(term, 'shotnoise')`` are arrays
        ``(model.lmax + 1,)``. With harmonic templates, the entries ``(term, 'additive')`` for ``'tt'`` and ``'total'`` are the part of the
        weights independent of the density.
    """
    import healpy as hp
    from .types import Angular2Spectrum
    (geometry_a, removed_a), (geometry_b, removed_b) = model.legs()
    harmonic_a, harmonic_b = removed_a.get('h', []), removed_b.get('h', [])
    lmax_theory = 3 * hp.npix2nside(np.shape(geometry_a[0].angular)[-1]) - 1  # the degrees of the maps, those of the theory columns
    nell = model.lmax + 1  # the observed degrees L'
    if model.theta.size < lmax_theory + 1:
        logger.warning(f'{model.theta.size} Gauss-Legendre nodes < 3 nside = {lmax_theory + 1}: the theory columns at high degrees are not '
                       f'integrated exactly; build the IC2Model with qmax >= {(lmax_theory + 1 - 128) / model.redges[-1]:.3f}')
    ell = np.arange(lmax_theory + 1)
    shell_volumes = np.diff(model.redges**3) / 3.
    # The pair-count function c(theta) = dtheta sin(theta) 2 pi sum_l (2l + 1) C_l[phi, psi] L_l(cos theta), summed against the angular
    # correlation (2l + 1) / (4 pi) L_l(cos theta) of a unit C_l, gives (2l + 1) C_l[phi, psi], exactly on the Gauss-Legendre nodes
    unit_correlation = np.asarray(_legendre_matrix(lmax_theory, np.cos(model.theta))).T * ((2 * ell + 1) / (4. * np.pi))  # (ntheta, lmax_theory + 1)
    degree_weights = 2. * np.arange(nell) + 1.  # 2L' + 1
    theory_columns = {}

    def theory(weights1, weights2):
        # C_l(w, w') per unit reference spectrum, (lmax_theory + 1,): the amplitudes sum(w) sum(w') times rho_l of the normalized weights
        key = (weights1.tobytes(), weights2.tobytes())
        if key not in theory_columns:
            amplitude1, amplitude2 = np.sum(weights1), np.sum(weights2)
            if amplitude1 == 0. or amplitude2 == 0.: raise ValueError('a projection has radial weights summing to zero')
            rho = 1. if angular_spectrum is None else angular_spectrum(weights1 / amplitude1, weights2 / amplitude2, ell)
            theory_columns[key] = amplitude1 * amplitude2 * np.broadcast_to(np.asarray(rho, dtype='f8'), ell.shape)
        return theory_columns[key]

    def projected_noise(weights1, weights2):
        # The shot noise N delta_D(r - s) / r^2 of the density, projected, is sum_s w(s) w'(s) / V_s
        return np.sum(weights1 * weights2 / shell_volumes)

    def padded(array):
        # An array over the degrees L, cut or padded with zeros to the observed degrees 0 .. lmax
        return np.pad(array[:nell], (0, max(nell - array.size, 0)))

    def zeros():
        # The window (nell, lmax_theory + 1) and the shot noise (nell,) of a term
        return [np.zeros((nell, lmax_theory + 1)), np.zeros(nell)]

    def add(term, other, factor=1.):
        term[0] += factor * other[0]
        term[1] += factor * other[1]

    def field_template(geometry, pairs, field_first=True):
        # C^ft_{L'} for the field of the regions of geometry and the templates (groups) of pairs['groups']; with field_first=False, the field
        # is that of leg B, and the theory is taken in the order (template, field)
        window, noise = zeros()
        for iregion, region in enumerate(geometry):
            weights_region = projected_weights(region)
            for igroup, (template, _) in enumerate(pairs['groups']):
                weights_template = projected_weights(template)
                columns = theory(weights_region, weights_template) if field_first else theory(weights_template, weights_region)
                window += (pairs['cross_pairs'][iregion, igroup] @ unit_correlation) * columns / degree_weights[:, None]
                noise += pairs['auto_pairs'][iregion, igroup] * projected_noise(weights_region, weights_template) / degree_weights
        return [window, noise]

    def harmonic_coupled(coupling, harmonic, others, harmonic_first=True):
        # sum_R sum_L coupling[R, o]_{L'L} kappa_R(L) C_L(w_R, w_o) for the harmonic templates R and the regions or regular templates o; the
        # couplings M and N of IC2Model already carry the degree L' of the pair-count functions (no 1 / (2L' + 1)), and the theory columns
        # are the degrees L <= lmax of the removed fraction; with harmonic_first=False, the theory is taken in the order (o, R)
        window, noise = zeros()
        for iharmonic, template in enumerate(harmonic):
            weights_harmonic, removed_fraction = projected_weights(template), padded(template.response[2])
            for iother, other in enumerate(others):
                weights_other = projected_weights(other)
                columns = theory(weights_harmonic, weights_other) if harmonic_first else theory(weights_other, weights_harmonic)
                window[:, :nell] += coupling[iharmonic, iother] * (removed_fraction * columns[:nell])
                noise += coupling[iharmonic, iother] @ removed_fraction * projected_noise(weights_harmonic, weights_other)
        return [window, noise]

    # field x templates: the field of leg A and the templates of leg B (ft), the field of leg B and the templates of leg A (tf)
    ft = field_template(geometry_a, model.pairs['f', 't']) if ('f', 't') in model.pairs else zeros()
    tf = field_template(geometry_b, model.pairs['t', 'f'], field_first=False) if model.cross and ('t', 'f') in model.pairs else zeros()
    if ('f', 'h') in model.pairs:  # the field of leg A x the harmonic templates of leg B, M (nregion, nh, nL', nL)
        add(ft, harmonic_coupled(np.swapaxes(model.pairs['f', 'h']['M'], 0, 1), harmonic_b, geometry_a, harmonic_first=False))
    if model.cross and ('h', 'f') in model.pairs:  # the harmonic templates of leg A x the field of leg B
        add(tf, harmonic_coupled(np.swapaxes(model.pairs['h', 'f']['M'], 0, 1), harmonic_a, geometry_b, harmonic_first=True))
    if not model.cross: tf = ft  # the pseudo-spectrum of real fields is symmetric
    # templates x templates
    tt = zeros()
    if ('t', 't') in model.pairs:
        pairs = model.pairs['t', 't']
        weights_a = [projected_weights(template) for template in removed_a['t']]
        weights_b = [projected_weights(template) for template in removed_b['t']]
        # sum_l (2l + 1) C_l[U_a, U_a'] C_l(w_a, w_a') per theory column l, then times the overlap C_{L'}[Theta_a, Theta_a'] of the patterns
        covariance = np.einsum('abq,ql->abl', pairs['cross_pairs'], unit_correlation)
        covariance *= np.array([[theory(weights1, weights2) for weights2 in weights_b] for weights1 in weights_a])
        overlap = pairs['C'][:, :, :nell]
        tt[0] += np.einsum('abL,abl->Ll', overlap, covariance)
        noise = pairs['auto_pairs'] * np.array([[projected_noise(weights1, weights2) for weights2 in weights_b] for weights1 in weights_a])
        tt[1] += np.einsum('abL,ab->L', overlap, noise)
    additive = None
    if harmonic_a or harmonic_b:
        additive = np.zeros(nell)
        if ('h', 'h') in model.pairs:
            pairs = model.pairs['h', 'h']
            for (ia, ib), same, coupling in zip(pairs['index'], pairs['same'], pairs['M']):
                template_a, template_b = harmonic_a[ia], harmonic_b[ib]
                weights1, weights2 = projected_weights(template_a), projected_weights(template_b)
                removed_fractions = padded(template_a.response[2]) * padded(template_b.response[2])
                tt[0][:, :nell] += coupling * (removed_fractions * theory(weights1, weights2)[:nell])
                tt[1] += coupling @ removed_fractions * projected_noise(weights1, weights2)
                # the part of the weights independent of the density, of power C^perp_R per unit amplitude of the projection, is shared
                # by the pairs of the same weights only
                if same: additive += np.sum(weights1) * np.sum(weights2) * (coupling @ padded(template_a.response[3]))
        # both orderings of harmonic x regular templates: harmonic A x regular B, and regular A x harmonic B (one leg: twice the former)
        if ('h', 't') in model.pairs:
            add(tt, harmonic_coupled(model.pairs['h', 't']['N'], harmonic_a, removed_b['t']), factor=1. if model.cross else 2.)
        if model.cross and ('t', 'h') in model.pairs:
            add(tt, harmonic_coupled(model.pairs['t', 'h']['N'], harmonic_b, removed_a['t'], harmonic_first=False))
    windows = {'ft': ft, 'tf': tf, 'tt': tt}
    windows['total'] = [-term_ft - term_tf + term_tt for term_ft, term_tf, term_tt in zip(ft, tf, tt)]

    def unit_bins(ells):  # the spectrum at the degrees ells, one degree per bin
        ells = ells.astype('f8')
        return Angular2Spectrum(ell=ells, ell_edges=np.column_stack([ells, ells + 1.]), num_raw=np.zeros_like(ells), nmodes=2. * ells + 1.)

    observable, theory_spectrum = unit_bins(np.arange(nell)), unit_bins(ell)
    out = {}
    for term in terms:
        window, noise = windows[term]
        out[term] = WindowMatrix(observable=observable, theory=theory_spectrum, value=window / model.norm)
        if shotnoise: out[term, 'shotnoise'] = noise / model.norm
        if additive is not None and term in ('tt', 'total'): out[term, 'additive'] = additive / model.norm
    return out


def compute_smooth2_modulation_window(geometry: list, eta: list, removed: list, norm: float, lmax: int, window: WindowMatrix, wsum: float=None,
                                      shotnoise: bool=True, batch_size: int=4, noutsub: int=1, ninsub: int=10, mpicomm=None) -> dict:
    r"""
    Window matrix :math:`\tau^\eta` of :math:`P^\eta = \tau^\eta \ast P^{\rm th}` (notes, Eq. 147 [eq:ric_eta_kernel]), the input of
    :math:`D^{BP}`.

    :math:`P^\eta` is the cross power spectrum of the weight modulation :math:`W \eta` (weights that follow the density,
    :func:`fkp_modulation_templates`) with the observed field :math:`\delta^{\rm obs} = \delta^{\rm f} - \delta^{\rm r}`: :math:`\delta^{\rm f} = W \delta`
    the field, :math:`\delta^{\rm r}` what the templates ``removed`` take out (e.g. :func:`ric_templates` plus their :func:`gic_templates`, for
    the shuffled arm). It has two parts:

    - :math:`\langle W \eta\, \delta^{\rm f} \rangle`: :math:`W \eta` in the place of a removed field, crossed with the field, the window
      ``'ft'`` of an :class:`IC2Model` whose templates are ``eta``;
    - :math:`\langle W \eta\, \delta^{\rm r} \rangle`: the cross of two template fields. :class:`IC2Model` gives only the auto power
      :math:`P^{\rm tt}` of all its templates together, so the cross follows by polarization:
      :math:`P^{\rm tt}[{\rm removed} + \eta] - P^{\rm tt}[{\rm removed}] - P^{\rm tt}[\eta]` is twice the cross (both orderings averaged).

    Hence, from three :class:`IC2Model` windows without automatic global constraint (``removed`` gives it explicitly):

    .. math::

        P^\eta = P^{\rm ft}[\eta] - \tfrac{1}{2} \left( P^{\rm tt}[{\rm removed} + \eta] - P^{\rm tt}[{\rm removed}] - P^{\rm tt}[\eta] \right).

    Uses:

    - applied to the fiducial theory (plus the shot noise): the ``modulation`` of :func:`compute_smooth3_ic_window`, for :math:`D^{BP}`
      (Eq. 149 [eq:ric_bispectrum_eta]);
    - with the geometry :math:`W^2` and ``norm`` :math:`\int W^3` (as the closure kernel of :func:`compute_smooth3_closure_window`):
      :math:`\tau^\eta_{W^2}`, giving :math:`P^\eta_{W^2}`, the ``closure_modulation``, for :math:`C^{BP}` (Eq. 153 [eq:collapsed_multipoles]).

    Not needed for imaging weights fitted on the data: :math:`\eta = -\epsilon` is then the removed field itself, and
    :math:`P^\eta = -P^{\rm ft} + P^{\rm tt}` of the regression templates (Eq. 161).

    Parameters
    ----------
    geometry : list of Template
    eta : list of Template
        Templates of :math:`W \eta`.
    removed : list of Template
        Templates removed from the observed field (with the global integral constraint given explicitly if it applies).
    norm, lmax, wsum : as :class:`IC2Model`.
    window, shotnoise, batch_size, noutsub, ninsub, mpicomm : as :func:`compute_smooth2_ic_window` (``window`` a template at points ``k`` for
        :math:`D^{BP}`, read as a function of :math:`k`).

    Returns
    -------
    out : dict
        ``'eta'``: :class:`WindowMatrix` of :math:`P^\eta`; ``('eta', 'shotnoise')`` (nell, nk) per unit shot noise if ``shotnoise``.
    """
    kw = dict(norm=norm, lmax=lmax, wsum=wsum, gic=False, mpicomm=mpicomm)
    wkw = dict(shotnoise=shotnoise, batch_size=batch_size, noutsub=noutsub, ninsub=ninsub, mpicomm=mpicomm)
    w_eta = compute_smooth2_ic_window(IC2Model(geometry, list(eta), **kw), window, terms=('ft', 'tt'), **wkw)
    w_rem = compute_smooth2_ic_window(IC2Model(geometry, list(removed), **kw), window, terms=('tt',), **wkw)
    w_both = compute_smooth2_ic_window(IC2Model(geometry, list(removed) + list(eta), **kw), window, terms=('tt',), **wkw)
    value = lambda w, t: np.asarray(w[t].value())
    out = {'eta': w_eta['ft'].clone(value=value(w_eta, 'ft') - 0.5 * (value(w_both, 'tt') - value(w_rem, 'tt') - value(w_eta, 'tt')))}
    if shotnoise:
        sn = lambda w, t: np.asarray(w[t, 'shotnoise'])
        out['eta', 'shotnoise'] = sn(w_eta, 'ft') - 0.5 * (sn(w_both, 'tt') - sn(w_rem, 'tt') - sn(w_eta, 'tt'))
    return out


def compute_smooth3_ic_window(model: IC2Model | WindowMatrix | tuple, window: WindowMatrix, closure_kernel: WindowMatrix=None, modulation: ObservableTree | dict=None,
                              closure_modulation: ObservableTree=None, shotnoise: bool | ObservableTree | dict=None, closure_shotnoise: ObservableTree=None,
                              qsplit: float=0.02, pin: ObservableTree | dict=None, fields: tuple=None, fieldsin: list=None, kmax: float=None, dk: float=0.002,
                              qnodes: np.ndarray | str='auto', dq: float=0.005, qmax: float=None, nmu: int=16, nc: int=64, npsi: int=16, nx: int=6,
                              batch_size: int=8, kernel_batch_size: int=4, mpicomm=None) -> dict:
    r"""
    The window matrices of the change of the measured bispectrum when the templates are removed (notes, Sec. V G), at first order in the
    removed field, on one leg at a time, linear in the theory:

    .. math::

        \Delta B = W^{BB} B^{\rm th} + \left(W^{BP} + \bar{n}^{-1} W^{BN}\right) P^{\rm th},
        \qquad W^{BB} = W^{\rm geo} D^{BB} + C^{BB}, \quad W^{BP} = W^{\rm geo} D^{BP} + C^{BP}, \quad W^{BN} = W^{\rm geo} D^{BN} + C^{BN}

    (Eq. 154 [eq:ric_bispectrum_full]), the outputs ``'BB'``, ``'BP'``, ``'BN'``. :math:`W^{\rm geo}` is the geometry window (``window``);
    the :math:`D` act on the theory before it, the :math:`C` are the exact terms of the closure leg below :math:`q_{\rm split}`.

    - :math:`D^{BB}` (Eq. 144 [eq:ric_bispectrum_rem]), the removal: each leg :math:`\mathbf{k}_i` of the triangle is replaced by the modes
      :math:`\mathbf{q}` the templates draw on, weighted by the removal kernel :math:`\tau` (Eq. 145 [eq:ric_tau_matrix]),

      .. math::

          D^{BB}[B](k_1, k_2) = \sum_{i=1}^3 \left\langle w \int dq\, \frac{d\mu'}{2}\, \tau(k_i, \mu_i; q, \mu')\, B|_{\mathbf{k}_i \to \mathbf{q}} \right\rangle,
          \qquad
          \tau(k, \mu; q, \mu') = -\sum_{\ell \ell'} W^{\rm ft}_{\ell \ell'}(k, q)\, \mathcal{L}_\ell(\mu)\, (2\ell' + 1)\, \mathcal{L}_{\ell'}(\mu'),

      :math:`W^{\rm ft}` the window of :math:`P^{\rm ft}` (of ``model``; with ``gic=True`` it includes the global integral constraint, so that
      :math:`\Delta B` is relative to the bispectrum of :math:`W \delta`). :math:`\mathbf{q}` has the norm of the band centre and lies in the
      plane of :math:`\mathbf{k}_i` and the line of sight (:math:`\tau` is averaged over azimuths). Each of the two other legs absorbs the
      change, half each, whatever the leg replaced: the triangles are :math:`(\mathbf{q}, \mathbf{k}_j, -\mathbf{q} - \mathbf{k}_j)`, :math:`j \neq i`,
      read from the theory as the pair of :math:`\mathbf{q}` and the kept leg :math:`\mathbf{k}_j`. When a binned leg absorbs the change, the
      closure leg takes its place in this pair. For a cross bispectrum, where these two legs have different fields (tracers), these triangles need the
      theory with the two legs swapped, so that each leg keeps its field: it is taken with the fields in that order (``fieldsin``). If it is not given
      and the closure leg has the field of a binned leg (:math:`B^{ABB}`, :math:`B^{ABA}`), it is computed from the theory given (with the theory at
      the last node for legs above the grid), which is less accurate at low :math:`k` (:math:`B_{202}` up to 20% off below :math:`k = 0.02` on the
      DR2 LRG kernel). Otherwise (:math:`B^{AAB}`, :math:`B^{ABC}`), the field of the closure leg is on the closure leg only, so that a small
      :math:`\mathbf{q}` replacing it would be read in the opening angle, where the multipoles do not converge (the change of the bispectrum would be up
      to 50% to 70% too small): the theory in the swapped orders is required. Where the closure leg :math:`k_3` is above the theory grid, the other binned leg is kept
      instead, with all the weight. Legs below the smallest :math:`k` of :math:`W^{\rm ft}` take its kernel there, legs above the largest are not removed.
    - :math:`D^{BP}` (Eq. 149 [eq:ric_bispectrum_eta]), the modulation: data weights that follow the density, the observed field
      :math:`(1 + \eta)\, \delta^{\rm obs}` (FKP weights from the data's own :math:`n(z)`, :math:`\eta = -\beta \bar{\delta}_{\rm cap}`,
      :func:`fkp_modulation_templates`; imaging weights fitted on the data, :math:`\eta = -\epsilon`), one leg carrying
      :math:`P^\eta = \tau^\eta \ast P^{\rm th}` (Eq. 147 [eq:ric_eta_kernel], ``modulation``, at the fiducial theory) and the two others the
      theory :math:`P`:

      .. math::

          D^{BP}[P](k_1, k_2) = \sum_{j=1}^3 \left\langle w\, P^\eta(k_j, \mu_j) \left[P(k_i, \mu_i) + P(k_l, \mu_l)\right] \right\rangle.

    - :math:`D^{BN}` (Eq. 150 [eq:ric_bispectrum_shotnoise]), the shot noise of the removal: the removed field is measured on the data and
      carries their shot noise; the estimator subtracts the coincidences of two legs, not those of a leg's particle with the points the
      templates are measured on (leg :math:`i` carries the removal of the noise of the particle at leg :math:`j`, which clusters with leg
      :math:`l`). It is :math:`D^{BP}` with :math:`P^\eta \to -N`, :math:`N` the shot noise of :math:`P^{\rm ft}` per unit shot noise
      (``shotnoise``), :math:`\Delta B^N = \bar{n}^{-1} D^{BN} P`.
    - :math:`C^{BB}` (Eq. 152 [eq:ric_closure_removal], ``closure_kernel``, :func:`compute_smooth3_closure_window`), :math:`C^{BP}` and
      :math:`C^{BN}` (Eq. 153 [eq:collapsed_multipoles], ``closure_modulation``, ``closure_shotnoise``, the same function): the
      composition with :math:`W^{\rm geo}` treats the window and the removal as separable, which holds for legs well above the window scale.
      The binned legs always are; the closure leg is not when the two shells are close and the pairs nearly antipodal (the diagonal bins and
      the adjacent ones), where the composition undercounts the removal of angular templates by 25% to a factor 2-3. One rule for every
      term: the closure leg carrying the removal (or :math:`P^\eta`, :math:`-N`) is composed for :math:`k_3 \geq q_{\rm split}` (``qsplit``),
      and below replaced by its exact term, computed with the window :math:`W^2` on the field and the normalization :math:`\int W^3`:
      :math:`\tau_{W^2}`, :math:`P^\eta_{W^2}`, :math:`N_{W^2}`. Without an exact term, its closure leg is composed at all :math:`k_3`. The
      closure leg carrying the theory :math:`P` while a binned leg carries the removal stays composed.

    The theory bispectrum is given by its Sugiyama multipoles :math:`B_{\ell_1 \ell_2 L}(k_1', k_2')` on a grid of :math:`(k_1', k_2')`
    nodes, the theory power spectrum by its multipoles on the grid of ``pin``. One rule for every function tabulated in :math:`k` (the theory
    on its nodes, the removal kernel, :math:`P^\eta`, :math:`N`): linear interpolation between the nodes, the first value below them, zero
    above them. The corrected multipoles are projected with the weights :math:`w = \Phi / \langle \Phi^2 \rangle` (Eqs. 139-140,
    :func:`utils.get_S`).

    Scoccimarro basis (that of the observable of ``window``). The theory is given by its multipoles at the points :math:`(k_1', k_2', k_3')` of
    the theory of ``window``, :math:`B = \sum_L B_L \mathcal{L}_L(\mu_3)`, plus, for the multipoles given as tuples :math:`(L, M)`,
    :math:`B_{LM}\, \mathrm{Re}\, Y_{LM}` of the line of sight in the frame of the triangle (as in :func:`mesh3.compute_smooth3_spectrum_window`).
    :math:`D^{BB}`, :math:`D^{BP}` and :math:`D^{BN}` are the sums above, averaged over the orientation of the triangle at fixed :math:`(k_1, k_2, k_3)`.
    It differs from the Sugiyama basis in two ways.

    - There is no closure leg: all legs are binned, and all are composed with the geometry window. The exact terms do not apply. The composition is
      inaccurate in bins with a leg at the window scale (below about 0.02), as it is for the closure leg of the Sugiyama basis.
    - The theory between the points of ``window`` is that of the geometry window, a cubic spline on its theory cells. Legs below the
      first edge take the theory there, and the theory is zero above the last edge. The removal of a leg at low :math:`k` draws on squeezed triangles
      with :math:`q` around 0.01, so that the theory cells of ``window`` must resolve the theory there. Close to folded triangles, the multipoles of odd :math:`M` vary as a
      square root, which the spline follows to a few percent only.

    Parameters
    ----------
    model : IC2Model, WindowMatrix or tuple
        The templates removed: their window of :math:`P^{\rm ft}` (``compute_smooth2_ic_window(model, kernel, terms=('ft',))['ft']``) is
        the removal kernel, computed on the grid ``kernel`` of :func:`get_smooth3_ic_kernel` (``kmax``, ``dk``, ``qnodes``, ``dq``, ``qmax``).
        Or that window itself, on such a grid (the multipoles 0 to 8 at points :math:`k` covering the legs to remove, finer than the variation
        of the kernel; the theory multipoles in bands or at points :math:`q`), e.g. the window of the excess of
        :func:`compute_smooth3_ic_window_excess`. For a cross bispectrum (e.g. B^{ABB}), one per leg (k1, k2, the closure leg), each the model
        of the field (tracer) of that leg (its own templates: the removal of a leg reads the density of its own tracer), the windows all on
        the same grid; ``None`` for a leg of the same field as the previous one, e.g. ``(model_a, model_b, None)`` for B^{ABB}, as the meshes
        of :func:`mesh3.compute_fkp3_normalization`.
    fields : tuple, optional
        The field of each leg (k1, k2, the closure leg), any hashable labels, e.g. ``('A', 'B', 'B')``. The legs of one field take the ``model``
        of its first leg. Default as the meshes of :func:`mesh3.compute_fkp3_normalization`: one model is one field; with a tuple of models,
        a new field for each model, the previous one for ``None``. Legs 1 and 2 of different fields: B is not symmetric in its two binned legs, and
        the theory of ``window`` must list the multipoles :math:`(\ell_2, \ell_1, L)` itself.
    fieldsin : list of tuples, optional
        The fields of the theory bispectra the window acts on, one tuple per theory, the fields of its leg 1, leg 2 and closure leg, e.g.
        ``[('A', 'B', 'B'), ('B', 'B', 'A')]`` for B^{ABB}. Sugiyama basis, cross bispectrum: besides ``fields``, the theory of the legs in the
        orders where the closure leg is swapped with a binned leg of another field, :math:`B^{X_c X_2 X_a}` (swapped with leg 1) and
        :math:`B^{X_a X_c X_b}` (with leg 2), for ``fields`` :math:`(a, b, c)`. These theories are not symmetric in their two legs: they take
        the theory multipoles of ``window`` and their :math:`(\ell_2, \ell_1, L)`, on the same grid. Default: all
        of them. Without one of these, it is computed from the theory of ``fields``, which is less accurate (see above) and not possible for
        B^{AAB}, B^{ABC}. Scoccimarro basis: ``fields`` only, the theory being a function of the three binned legs.
    window : WindowMatrix
        Geometry window of the bispectrum (from :func:`mesh3.compute_smooth3_spectrum_window`). It decides the output and the theory: the
        windows are on its observable (bins, multipoles and basis, Sugiyama or Scoccimarro) and act on its theory (grid, multipoles, and in the
        Scoccimarro basis the theory cells, from which the spline of the theory is rebuilt to the last digit: :func:`mesh3.compute_smooth3_spectrum_window`
        stores them since 2026-12-20). The removal moves power between multipoles, so that the geometry window must be computed with the theory
        multipoles the removal needs, even those it barely depends on itself. For the RIC of BGS (tree level), adding :math:`(0, 4, 4), (2, 2, 4),
        (2, 4, 2)` to the six Sugiyama multipoles brings :math:`W^{\rm geo} D^{BB}` within 1% of the full theory for :math:`k < 0.11` (the six
        alone: 3% on :math:`B_{000}`, 7% on :math:`B_{202}`). Sugiyama multipoles :math:`(\ell_2, \ell_1, L)` not listed are taken from
        :math:`(\ell_1, \ell_2, L)` at :math:`(k_2', k_1')`, as in the geometry window. Scoccimarro basis: the replaced triangles have other
        orientations than the observed one, so that the multipoles :math:`(L, M)`, :math:`M \neq 0`, of the theory contribute, even to the output
        :math:`L = 0`; with integer multipoles only, they are neglected.
    closure_kernel : WindowMatrix, optional
        :math:`W^{\rm ft}_{W^2}`, the window of :math:`P^{\rm ft}` with the field leg :math:`W^2`, giving :math:`\tau_{W^2}` and :math:`C^{BB}`
        below ``qsplit``, see :func:`compute_smooth3_closure_window`.
    modulation : ObservableTree, optional
        :math:`P^\eta`, for weights that depend on the density (see above), as lsstypes multipoles (e.g. :class:`Mesh2SpectrumPoles`, its
        multipoles on the same ``k``). :math:`P^\eta` is the cross power spectrum
        of :math:`W \eta` with the observed field :math:`\delta^{\rm obs}`, at the fiducial theory. :math:`\eta` is linear in the density,
        so it is a template field: for the FKP example, shell means of the cap (as :func:`ric_templates`) with response
        :math:`-\beta(r)`; for imaging weights, :math:`W \eta = -\delta^{\rm t}` and :math:`P^\eta = -P^{\rm ft} + P^{\rm tt}`, the windows
        ``'ft'`` and ``'tt'`` of :func:`compute_smooth2_ic_window` applied to the fiducial theory (with its shot noise). If given, also
        return :math:`D^{BP}`. For a cross bispectrum, a dict over the ordered pairs of fields ``(a, b)`` of the legs (those of the six
        ordered pairs of legs, e.g. ``('A', 'B')``, ``('B', 'A')``, ``('B', 'B')`` for B^{ABB}) of :math:`P^{\eta_a X_b}`: the cross power
        spectrum of the weights of field :math:`a` with field :math:`b` (the weights of a leg of field :math:`a` multiply that leg; another leg,
        of field :math:`b`, carries their cross power with its own field, the third leg the theory :math:`P^{X_a X_c}`, :math:`c` its field).
    closure_modulation : ObservableTree, optional
        With ``modulation`` and ``window``: :math:`C^{BP}` below ``qsplit`` (Eq. 153), from :math:`P^\eta_{W^2}`, the :math:`P^\eta` of
        ``modulation`` with the window :math:`W^2` on the field and the normalization :math:`\int W^3` (the window of
        :func:`compute_smooth2_modulation_window` with the geometry :math:`W^2`, as the closure kernel, applied to the fiducial theory), as
        lsstypes multipoles at points ``q`` fine at the window scale (see :func:`compute_smooth3_closure_window`).
    shotnoise : bool, ObservableTree or dict, optional
        :math:`N`, the shot noise removed with the templates per unit shot noise, that of :math:`P^{\rm ft}`. With True, from ``model``
        (``compute_smooth2_ic_window(model, kernel, terms=('ft',), shotnoise=True)['ft', 'shotnoise']``), relative to the reference of the
        measurement: if ``model`` has the global integral constraint, minus the same of the model of :math:`\alpha` alone,
        ``IC2Model(model.geometry, [], ...)`` (one field only). Or given, as lsstypes multipoles (e.g. on the observable of the window of
        :math:`P^{\rm ft}`). If any, also return :math:`D^{BN}`, per unit shot noise: :math:`\Delta B^N = \bar{n}^{-1} D^{BN} P`.
    closure_shotnoise : ObservableTree, optional
        With ``shotnoise`` and ``window``: :math:`C^{BN}` below ``qsplit`` (Eq. 153 with :math:`P^\eta_{W^2} \to -N_{W^2}`), from
        :math:`N_{W^2}`, the shot noise of the closure kernel (an
        :class:`IC2Model` with the field leg :math:`W^2`, see :func:`compute_smooth3_closure_window`) per unit shot noise, in the
        plane-parallel limit: the angle between the line of sight of the pair (the noise point) and that of the estimator (the closure leg)
        is neglected, which overcounts the anisotropic part (:math:`B_{202}` 2.5x on a synthetic angular cut, :math:`B_{000}` unaffected). As
        lsstypes multipoles: the ``'shotnoise'`` entry of the kernel's :func:`compute_smooth2_ic_window` (``shotnoise=True``) on the points
        ``q`` of the kernel, relative to :math:`\alpha` as the kernel.
        For a cross bispectrum, ``shotnoise`` as ``modulation``, a dict over the ordered pairs of fields (the closure terms are for one field only).
    qsplit : float, default=0.02
        :math:`q_{\rm split}`: the closure leg is composed with the window above ``qsplit``, and given by the exact terms below (when
        given): a few times the window scale, above which the composition holds on the closure leg as on the binned legs.
    pin : ObservableTree, optional
        With ``modulation`` or ``shotnoise``: the grid (``k`` and multipoles; values ignored) on which :math:`D^{BP}` (:math:`D^{BN}`) takes the
        theory power spectrum :math:`P`, e.g. the fiducial power spectrum itself, so that ``out['BP'].dot(pin)`` applies it; default the
        multipoles 0, 2, 4 at the :math:`k_1'` nodes. For a cross bispectrum, a dict over the ordered pairs of fields ``(a, c)`` of the legs, of
        the theory :math:`P^{X_a X_c}`; ``'BP'`` (``'BN'``) is then a dict over the same pairs:
        ``sum(out['BP'][pair].dot(pin[pair]) for pair in out['BP'])``.
    nmu, nc, npsi : int, default=16, 64, 16
        Directions: Gauss-Legendre in :math:`\mu_1` and in the cosine of the angle between :math:`\hat{k}_1` and :math:`\hat{k}_2`, on
        sub-intervals clustered at :math:`\cos\theta_{12} = -1` (which resolves the squeezed third leg down to :math:`k_3 / k \sim 0.03`),
        uniform in the azimuth of :math:`\hat{k}_2` around :math:`\hat{k}_1`.
        Scoccimarro basis: Gauss-Legendre in :math:`\mu_3`, uniform in the azimuth of the line of sight around :math:`\hat{k}_3` (``npsi`` over
        the full circle, even); ``nc`` is not used.
    nx : int, default=6
        Gauss-Legendre nodes in :math:`\mu'`.
    batch_size : int, default=8
        Grid points evaluated together.
    kmax, dk, qnodes, dq, qmax : optional
        With an :class:`IC2Model` ``model``: the grid of the removal kernel, as :func:`get_smooth3_ic_kernel`; ``qmax`` by default at most
        that of the models, the largest :math:`q` their angular quadrature treats exactly.
    kernel_batch_size : int, default=4
        Theory columns of the removal kernel evaluated together (``batch_size`` of :func:`compute_smooth2_ic_window`).
    mpicomm : MPI communicator, optional
        Split the theory columns of the removal kernel over the MPI ranks: all ranks call this function, and all get the result.

    Returns
    -------
    out : dict
        ``'BB'``, with ``modulation`` ``'BP'``, with ``shotnoise`` ``'BN'``: :class:`WindowMatrix`, on the observable of ``window``, the theory being
        that of ``window`` for ``'BB'`` and ``pin`` for ``'BP'``, ``'BN'``. For a cross bispectrum (more than one field), ``'BB'`` is a dict over
        ``fieldsin``, the theory of these fields being applied to its block: ``sum(out['BB'][fields].value() @ bth[fields].ravel() for fields in out['BB'])``.
        Sugiyama basis: ``'BB'`` includes :math:`C^{BB}` with ``closure_kernel``, also returned alone, ``'CBB'``; ``'BP'``, ``'BN'`` include the
        collapsed terms :math:`C^{BP}`, :math:`C^{BN}` of the closure leg, also returned alone, ``'CBP'``, ``'CBN'`` (without them, the closure leg
        at :math:`k_3 \geq` ``qsplit`` only).

    Examples
    --------
    >>> out = compute_smooth3_ic_window(model, window=wgeo)  # model: IC2Model; wgeo: read('window_mesh3_spectrum_sugiyama-diagonal_poles_*.h5')
    >>> dB = out['BB'].value() @ bth.ravel()  # bth: theory multipoles on the grid of wgeo's theory, (len(ells), npoint)

    With the exact closure leg, ``wft_w2`` the window of :math:`P^{\rm ft}` with the field leg :math:`W^2` (see
    :func:`compute_smooth3_closure_window`):

    >>> out = compute_smooth3_ic_window(model, window=wgeo, closure_kernel=wft_w2)

    With the shot noise of the removal, ``n_w2`` the ``'shotnoise'`` entry of ``wft_w2`` on its observable, ``sn`` the shot noise of the power
    spectrum, ``pth`` its theory multipoles (lsstypes):

    >>> out = compute_smooth3_ic_window(model, window=wgeo, closure_kernel=wft_w2, shotnoise=True,
    ...                                 closure_shotnoise=wft_w2.observable.clone(value=n_w2.ravel()), pin=pth)
    >>> dB = out['BB'].value() @ bth.ravel() + sn * out['BN'].dot(pth)

    For :math:`B^{AAB}`, ``bth`` a dict of the theory multipoles of the fields in each order of the legs (``out['BB']``: ``('A', 'A', 'B')``,
    ``('B', 'A', 'A')``, ``('A', 'B', 'A')``, see ``fieldsin``):

    >>> out = compute_smooth3_ic_window((model_a, None, model_b), window=wgeo, fields=('A', 'A', 'B'))
    >>> dB = sum(out['BB'][fields].value() @ bth[fields].ravel() for fields in out['BB'])

    In the Scoccimarro basis, the geometry window computed with the multipoles :math:`M \neq 0` the removal reads:

    >>> wgeo = compute_smooth3_spectrum_window(window, edgesin=edgesin, ellsin=(0, 2, (2, 1), (2, 2), 4), bin=bin)
    >>> out = compute_smooth3_ic_window(model, window=wgeo)
    """
    # the field of each leg (k1, k2, closure leg), as the meshes of the FKP functions: one model is one field, a tuple a new field per model, None
    # the previous field; the legs of one field take the removal kernel of its first leg
    models = model if isinstance(model, tuple) else (model,)
    if len(models) > 3: raise ValueError('model: one model, or one per leg (k1, k2, the closure leg)')
    models, fields = __format_meshes(*models, fields=fields, nmeshes=3)
    crossed = len(set(fields)) > 1
    with_noise = shotnoise is True  # N from the models
    if shotnoise is False: shotnoise = None
    if with_noise and crossed: raise NotImplementedError('the shot noise of the removal of a cross bispectrum: give it as a dict over the ordered pairs of fields')
    if with_noise and not isinstance(models[0], IC2Model): raise ValueError('shotnoise=True reads the shot noise of the removal from the IC2Model: give the model')
    if (crossed or any(isinstance(term, dict) for term in [modulation, shotnoise, pin])) and any(term is not None for term in [closure_kernel, closure_modulation, closure_shotnoise]):
        raise NotImplementedError('the exact closure terms are for one field only')
    if closure_shotnoise is not None and shotnoise is None: raise ValueError('closure_shotnoise requires shotnoise')
    if closure_modulation is not None and modulation is None: raise ValueError('closure_modulation requires modulation')
    scoccimarro = 'scoccimarro' in next(iter(window.observable)).basis
    if scoccimarro:
        if any(term is not None for term in [closure_kernel, closure_modulation, closure_shotnoise]):
            raise ValueError('the scoccimarro basis has no closure leg: the exact closure terms do not apply')
        if fieldsin is not None and [tuple(fieldin) for fieldin in fieldsin] != [fields]:
            raise ValueError(f'fieldsin: the theory of the scoccimarro basis is a function of the three legs, of the fields {fields} only')
        # the theory edges: the cells of the theory points of the window, each 1D cell of edgesin on some leg of some point
        kedges = next(iter(window.theory)).edges('k', default=None)
        if kedges is None:
            raise ValueError('the theory of window has no edges: compute it with mesh3.compute_smooth3_spectrum_window, which stores them since 2026-12-20')
        edgesin = np.unique(np.reshape(kedges, (-1, 2)), axis=0)
    # the removal kernel of each field: the window of P^ft of its model, on the grid of get_smooth3_ic_kernel, the theory read up to the qmax of
    # the models' angular quadrature
    fts = {}
    ic_models = [leg_model for leg_model in models if isinstance(leg_model, IC2Model)]
    if ic_models:
        kernel = get_smooth3_ic_kernel(window, kmax=kmax, dk=dk, qnodes=qnodes, dq=dq, qmax=qmax)
        qmax_models = min(leg_model.qmax for leg_model in ic_models)
        if qmax is None and np.max(_get_theory_bands(kernel.theory)[0]) > qmax_models * (1. + 1e-9):
            kernel = get_smooth3_ic_kernel(window, kmax=kmax, dk=dk, qnodes=qnodes, dq=dq, qmax=qmax_models)
    for field in dict.fromkeys(fields):
        leg_model = models[fields.index(field)]
        if not isinstance(leg_model, IC2Model):
            fts[field] = leg_model
            continue
        windows = compute_smooth2_ic_window(leg_model, kernel, terms=('ft',), shotnoise=with_noise, batch_size=kernel_batch_size, mpicomm=mpicomm)
        fts[field] = windows['ft']
        if with_noise:
            # N, relative to the reference of the measurement, which has alpha: minus the shot noise of the model of alpha alone, on one theory
            # band (its shot noise does not depend on the theory)
            noise = windows['ft', 'shotnoise']
            if leg_model.gic:
                reference = IC2Model(leg_model.geometry, [], norm=leg_model.norm, lmax=leg_model.lmax, gic=True, deconvolve=leg_model.deconvolve,
                                     qmax=leg_model.qmax, ds=leg_model.ds, splits=leg_model.splits, iter=leg_model.iter, lexact=leg_model.lexact,
                                     mpicomm=leg_model.mpicomm, cache=leg_model.cache)
                qband = _get_theory_bands(kernel.theory)[0][:1]
                theory = Mesh2SpectrumPoles([Mesh2SpectrumPole(k=np.mean(qband, axis=-1), k_edges=qband, num_raw=np.zeros(1), ell=0)])
                band = WindowMatrix(observable=kernel.observable, theory=theory, value=np.zeros((kernel.observable.size, 1)))
                noise = noise - compute_smooth2_ic_window(reference, band, terms=('ft',), shotnoise=True, batch_size=kernel_batch_size, mpicomm=mpicomm)['ft', 'shotnoise']
            shotnoise = fts[field].observable.clone(value=np.ravel(noise))
    fts = [fts[field] for field in fields]
    if scoccimarro:
        return _compute_smooth3_ic_window_scoccimarro(fts, fields, window, edgesin, modulation=modulation, shotnoise=shotnoise, pin=pin,
                                                      nmu=nmu, npsi=npsi, nx=nx, batch_size=batch_size)
    return _compute_smooth3_ic_window_sugiyama(fts, fields, window, fieldsin=fieldsin, closure_kernel=closure_kernel,
                                               modulation=modulation, closure_modulation=closure_modulation, shotnoise=shotnoise,
                                               closure_shotnoise=closure_shotnoise, qsplit=qsplit, pin=pin, nmu=nmu, nc=nc, npsi=npsi, nx=nx,
                                               batch_size=batch_size)


def _compute_smooth3_ic_window_sugiyama(fts, fields, window, fieldsin=None, closure_kernel=None, modulation=None,
                                        closure_modulation=None, shotnoise=None, closure_shotnoise=None, qsplit=0.02, pin=None, nmu=16, nc=64, npsi=16,
                                        nx=6, batch_size=8):
    r"""
    :func:`compute_smooth3_ic_window` in the Sugiyama basis. ``fts`` holds the window of :math:`P^{\rm ft}` of each leg, ``fields`` its field.
    It returns the dictionary of :func:`compute_smooth3_ic_window`.
    """
    crossed = len(set(fields)) > 1
    # The binned legs of another field than the closure leg: the triangles where the closure leg takes the place of such a leg (exchanged_leg) need the
    # theory with that leg and the closure leg swapped, read from fieldsin, or computed from the theory of fields by get_exchange if the closure leg has
    # the field of the other binned leg
    exchanged = [exchanged_leg for exchanged_leg in range(2) if fields[exchanged_leg] != fields[2]]
    swapped_fields = {}  # the fields of the legs of these theories, for each leg of exchanged
    for exchanged_leg in exchanged:
        order = [0, 1, 2]
        order[exchanged_leg], order[2] = 2, exchanged_leg
        swapped_fields[exchanged_leg] = tuple(fields[leg] for leg in order)
    if fieldsin is None: fieldsin = [fields] + list(swapped_fields.values())
    fieldsin = [tuple(fieldin) for fieldin in fieldsin]
    if fields not in fieldsin: raise ValueError(f'fieldsin must hold the fields of the legs, {fields}')
    unused = [fieldin for fieldin in fieldsin if fieldin != fields and fieldin not in swapped_fields.values()]
    if unused: raise ValueError(f'fieldsin: the removal does not read the theories {unused} (fields {fields})')
    swapped_fields = {exchanged_leg: fieldin for exchanged_leg, fieldin in swapped_fields.items() if fieldin in fieldsin}
    if fields[2] not in fields[:2] and len(swapped_fields) < len(exchanged):
        raise NotImplementedError(f'B^{{AAB}}, B^{{ABC}}: the closure leg has a field of its own, the theory multipoles of {fields} do not describe the triangles '
                                  'where it is replaced by small q, so that the theory is required in the other orders of the legs (fieldsin)')
    # the closure leg: composed with the window (in D^BB, D^BP, D^BN) for k3 >= qsplit, and below qsplit too unless its exact term is given
    # the theory grid and multipoles of the window (all its theory multipoles on the same grid): the theory of the output
    pole = next(iter(window.theory))
    kin, ells = np.asarray(pole.coords('k')), [tuple(map(int, ell)) for ell in window.theory.ells]
    if not all(np.shape(other.coords('k')) == kin.shape and np.allclose(other.coords('k'), kin) for other in window.theory):
        raise ValueError('the theory multipoles of window must share their grid')
    ellsin = ells
    # The theory grid: npoint points (k1', k2'), all pairs of the nodes k1n (n1 values) and k2n (n2 values); i1, i2 the node indices of each
    # point, index[i1, i2] the point at given nodes
    npoint = len(kin)
    k1n, i1 = np.unique(kin[:, 0], return_inverse=True)
    k2n, i2 = np.unique(kin[:, 1], return_inverse=True)
    index = np.full((k1n.size, k2n.size), -1)
    index[i1, i2] = np.arange(npoint)
    if np.any(index < 0): raise ValueError('the theory grid of window must hold all pairs of the k1\' and k2\' nodes')
    # the terms of the D^BP form: D^BP, Eq. 149 [eq:ric_bispectrum_eta], and D^BN, Eq. 150 [eq:ric_bispectrum_shotnoise]; pin defaults to the k1' nodes
    _, pin_keys, pins, pin_index, pin_grids, power_terms = _get_smooth3_BP_terms(k1n, fields, pin=pin, modulation=modulation, shotnoise=shotnoise)
    # multipoles (l2, l1, L) not given are those of (l1, l2, L) at (k2', k1'), B being symmetric in its two legs (as in the geometry window)
    # ellsfull: the theory multipoles the integrand needs, ellsin and these swapped ones; source[f] = (index in ellsin, swapped or not)
    ellsfull, source = list(ellsin), [(ill, False) for ill in range(len(ellsin))]
    for ill, ell in enumerate(ellsin):
        if ell[0] != ell[1] and (ell[1], ell[0], ell[2]) not in ellsin:
            ellsfull.append((ell[1], ell[0], ell[2]))
            source.append((ill, True))
    if len(ellsfull) > len(ellsin) and fields[0] != fields[1]:
        raise ValueError(f'legs 1 and 2 of different fields: B is not symmetric in its two legs, compute the geometry window with the theory multipoles {ellsfull[len(ellsin):]}')
    if len(ellsfull) > len(ellsin) and not (k1n.size == k2n.size and np.allclose(k1n, k2n)):
        raise ValueError('the k1\' and k2\' nodes must be the same to take the multipoles (l2, l1, L) from (l1, l2, L)')

    # directions of k1^, k2^ about the line of sight z, and the weights projecting on the Sugiyama basis, <S_ell f> / <S_ell^2>: the multipoles
    # average over the orientation and the opening angle theta_12, uniform in cos(theta_12), with w = Phi / <Phi^2> (Eqs. 139-140)
    # mu1 = cos(k1^, line of sight): Gauss-Legendre nodes and weights
    mu1_nodes, wmu1_nodes = np.polynomial.legendre.leggauss(nmu)
    # c12 = cos(k1^, k2^): nodes and weights (summing to 2), Gauss-Legendre on the sub-intervals 1 + c12 in [0, 1e-3], [1e-3, 1e-2],
    # [1e-2, 1e-1], [1e-1, 2], with nc / 8, nc / 8, nc / 4 and the rest of the nodes, which resolves the squeezed third leg
    # (1 + c12 ~ k3^2 / (2 k1 k2)) down to k3 / k ~ 0.03
    c12_edges = np.array([0., 1e-3, 1e-2, 1e-1, 2.]) - 1.
    nsub = [max(nc // 8, 1), max(nc // 8, 1), max(nc // 4, 1)]
    nsub.append(nc - sum(nsub))
    if nsub[-1] < 1: raise ValueError('nc too small for the clustered nodes')
    c12_nodes, wc12_nodes = [], []
    for lo, hi, nn in zip(c12_edges[:-1], c12_edges[1:], nsub):
        nodes, weights = np.polynomial.legendre.leggauss(nn)
        c12_nodes.append(lo + (hi - lo) * (nodes + 1.) / 2.)
        wc12_nodes.append(weights * (hi - lo) / 2.)
    c12_nodes, wc12_nodes = np.concatenate(c12_nodes), np.concatenate(wc12_nodes)
    psi_nodes = (np.arange(npsi) + 0.5) * 2. * np.pi / npsi  # azimuth of k2^ around k1^: uniform
    # all ndir = nmu * nc * npsi directions, flattened, and their weights, summing to 1
    mu1, c12, psi = (x.ravel() for x in np.meshgrid(mu1_nodes, c12_nodes, psi_nodes, indexing='ij'))
    wdir = np.prod(np.meshgrid(wmu1_nodes, wc12_nodes, np.ones(npsi), indexing='ij'), axis=0).ravel()
    wdir = wdir / wdir.sum()
    sin1, sin12, zeros = np.sqrt(1. - mu1**2), np.sqrt(1. - c12**2), np.zeros_like(mu1)
    khat1 = np.stack([sin1, zeros, mu1], axis=-1)  # unit vector k1^, in the x-z plane, (ndir, 3)
    ehat1, ehat2 = np.stack([mu1, zeros, -sin1], axis=-1), np.stack([zeros, zeros + 1., zeros], axis=-1)  # orthonormal to k1^
    khat2 = c12[:, None] * khat1 + sin12[:, None] * (np.cos(psi)[:, None] * ehat1 + np.sin(psi)[:, None] * ehat2)  # unit vector k2^, (ndir, 3)
    khat1, khat2 = jnp.asarray(khat1), jnp.asarray(khat2)
    zhat = jnp.array([0., 0., 1.])  # the line of sight

    def sugiyama(ells, xhat1, xhat2):  # (len(ells), ...)
        xhat1, xhat2 = jnp.broadcast_arrays(xhat1, xhat2)
        return jnp.stack([jnp.broadcast_to(get_S(ell, z3=True)(xhat1, xhat2), xhat1.shape[:-1]) for ell in ells])

    # projection weights: sum over the directions of Sw[ill] f gives the multipole ells[ill] of f, (nell, ndir), with S_ell(k1^, k2^) and
    # <S_ell^2> analytic (_sugiyama_norm)
    Sw = sugiyama(ells, khat1, khat2) * wdir / jnp.asarray(_sugiyama_norm(ells))[:, None]

    # removal kernel, Eq. 142 [eq:ric_tau_kernel]: -P^ft(k, mu) = int dq dmu' / 2 tau(k, mu; q, mu') P^th(q, mu'), i.e. tau the window of -P^ft with
    # the Legendre factors, Eq. 145 [eq:ric_tau_matrix]: tau(k, mu; q_b, mu'_j) = sum_l L_l(mu) T[k, l, b, j], the Gauss-Legendre weights of mu'_j included (P^ft for all legs;
    # the line of sight on the removed field, P^tf, differs by 0.3%)
    ellsft, qmid, mup, tau_at = _get_smooth3_removal_kernel(fts, nx=nx)

    def rotate(leg):  # unit vectors at angle arccos(mu'_j) to the line of sight, in the plane of the leg and the line of sight: (ndir, nx, 3)
        perp = leg.at[..., 2].set(0.)
        nperp = jnp.sqrt(jnp.sum(perp**2, axis=-1))[:, None]
        ehat = jnp.where(nperp > 1e-12, perp / jnp.maximum(nperp, 1e-12), jnp.array([1., 0., 0.]))
        return np.sqrt(1. - mup**2)[None, :, None] * ehat[:, None, :] + mup[None, :, None] * zhat

    # Eq. 144 [eq:ric_bispectrum_rem]: sum_i < w int dq dmu' / 2 tau(k_i, mu_i; q, mu') B^th |_{k_i -> q} >, q in the plane of k_i and the line of
    # sight (tau being averaged over azimuths), the theory B from its multipoles, B = sum_ell B_ell(k1', k2') S_ell, interpolated on the nodes
    nell, nellin, nellfull, grid = len(ells), len(ellsin), len(ellsfull), (nmu, nc, npsi)
    nodes = [jnp.asarray(k1n), jnp.asarray(k2n)]
    qmid_on_nodes = [matrix_linear_interp(qmid, node) for node in nodes]  # band centres on the k1' and k2' nodes, (nb, n1), (nb, n2)
    c12_nodes = jnp.asarray(c12_nodes)
    # A triangle is known by the replaced leg and the kept one. When a binned leg absorbs the change, they are the closure leg and the other binned leg,
    # and the theory is read with the closure leg in place of the absorbing leg, which requires the same field. Otherwise, it is read from the
    # multipoles of B with the absorbing leg and leg 2 swapped, given (fieldsin) or computed by get_exchange from those of the theory

    def fold(matrix):  # sum the theory multipoles ellsfull (axis 1) into ellsin, the swapped ones being transposed back
        toret = jnp.zeros((matrix.shape[0], nellin, k1n.size, k2n.size))
        for ifull, (ill, swapped) in enumerate(source):
            toret = toret.at[:, ill].add(jnp.swapaxes(matrix[:, ifull], -1, -2) if swapped else matrix[:, ifull])
        return toret

    if qmid[0] < k1n[0]:
        logger.warning(f'the bands of q below the first theory node k = {k1n[0]:.4f} take the theory at that node')
    # each term of the D^BP form: name, the function carried by each leg, and whether the closure leg below qsplit is left to its exact term,
    # C^BP with closure_modulation, C^BN with closure_shotnoise
    exact = {'DBP': closure_modulation is not None, 'DBN': closure_shotnoise is not None}
    etas = [(name, term, exact[name]) for name, term in power_terms.items()]

    def one_point(k1, k2):
        # The entries of one grid point (k1', k2'): of D^BB, on all the theory points, (nell, nellin, n1, n2), then on the multipoles of the theory with
        # the closure leg in place of each leg of exchanged, (nell, nellfull, n1, n2); and of each term of the D^BP form, one block (nell, len(ellspin), nkp)
        # per distinct theory P
        kvec3 = -(k1 * khat1 + k2 * khat2)  # third leg, closing the triangle, for each direction (ndir, 3)
        knorm3 = jnp.sqrt(jnp.sum(kvec3**2, axis=-1))
        khats = [khat1, khat2, kvec3 / jnp.maximum(knorm3, 1e-10)[:, None]]
        # the three legs: cosines to the line of sight, norms per direction, and norms per c12 (that of the third leg depends on c12 only)
        mus = [khat[:, 2] for khat in khats]
        knorms = [k1, k2, knorm3]
        knorms_c12 = [jnp.broadcast_to(k1, c12_nodes.shape), jnp.broadcast_to(k2, c12_nodes.shape), jnp.sqrt(k1**2 + k2**2 + 2. * k1 * k2 * c12_nodes)]
        dbbs = [0.] * (1 + len(exchanged))
        for i in range(3):
            # leg i replaced by q (Eq. 143 [eq:bispectrum_rem]), one of the two others being kept and the last one absorbing the change, half each. The
            # triangle is read as the pair of q and the kept leg, so that q, small where the kernel is largest, is a grid magnitude (as a pair with the
            # leg absorbing the change, the multipoles converge slowly: the squeezed triangle is then in the opening angle)
            qhat = rotate(khats[i])  # directions of q, (ndir, nx, 3)
            Sw_legendre = (Sw[:, None] * _legendre(ellsft, mus[i])[None]).reshape((nell, len(ellsft)) + grid)  # Sw_e L_l(mu_i), (e, l, mu1, c12, psi)
            tau = tau_at(knorms_c12[i], i)  # the kernel at leg i, (nc, nl, nb, nx)
            if i == 2 and closure_kernel is not None: tau = tau * (knorms_c12[i] >= qsplit)[:, None, None, None]  # below qsplit: C^BB instead (Eq. 154)
            for j in range(3):  # leg j is kept
                if j == i: continue
                absorbing = 3 - i - j  # the leg absorbing the change
                iq = i if i < 2 else absorbing  # the axis of q: that of the binned leg it replaces, or that of the absorbing leg for the closure leg; the kept leg is on the other one
                share = jnp.full(c12_nodes.shape, 0.5)
                if i < 2:  # where the third leg is above the theory nodes, the other binned leg is kept, with all the weight
                    within = knorms_c12[2] <= nodes[1 - i][-1]
                    share = jnp.where(within, 0.5, 0. if j == 2 else 1.)
                legs = (qhat, khats[j][:, None, :])
                angular = sugiyama(ellsfull, *(legs if iq == 0 else legs[::-1])).reshape((nellfull,) + grid + (nx,))
                # sum over mu1 and psi at each c12 (the norms depend on c12 only), then contracted with the kernel and put on the nodes
                proj = jnp.einsum('elacp,macpj->celmj', Sw_legendre, angular)
                entries = jnp.einsum('celmj,clbj->cemb', proj, tau * share[:, None, None, None]) @ qmid_on_nodes[iq]
                kept_on_nodes = matrix_linear_interp(knorms_c12[j], nodes[1 - iq])  # (nc, number of nodes)
                itheory = 1 + exchanged.index(absorbing) if absorbing in exchanged else 0
                dbbs[itheory] += jnp.einsum('cemq,ck->emqk' if iq == 0 else 'cemq,ck->emkq', entries, kept_on_nodes)
        dbbs[0] = fold(dbbs[0])
        # modulation, Eq. 149 [eq:ric_bispectrum_eta]: sum_j < w P^eta(k_j, mu_j) [P^th(k_i, mu_i) + P^th(k_l, mu_l)] > (Eq. 148 [eq:bispectrum_eta],
        # the Gaussian four-point term of the weights 1 + eta), P^eta = tau^eta * P^th at the fiducial theory (Eq. 147 [eq:ric_eta_kernel]), the
        # theory P interpolated on the nodes kpin; the shot noise of the removal has the same form
        bps = []
        for _, peta_pairs, cut3 in etas:
            bp = [0.] * len(pin_grids)  # one block per distinct theory P
            for i in range(3):  # leg i carries P^eta
                for j in range(3):  # leg j carries P
                    if j == i: continue
                    weighted = 3 - i - j  # the leg of the weights, for P^{eta_weighted X_i}(k_i) P^{X_weighted X_j}(k_j), P^eta(k_i) P(k_j) for one field
                    kmod, ellseta, peta = peta_pairs[weighted, i]
                    # P^eta(k_i, mu_i), from its multipoles, its first value below kmod, zero above
                    peta_i = jnp.sum((matrix_linear_interp(knorms[i], kmod) @ peta.T).T * _legendre(ellseta, mus[i]), axis=0)
                    if i == 2 and cut3: peta_i = peta_i * (knorms[2] >= qsplit)  # the closure leg below qsplit: C^BP or C^BN instead (Eq. 154)
                    ipin = pin_index[weighted, j]
                    kpin, ellspin = pin_grids[ipin]
                    # multipole e of P^eta(k_i, mu_i) L_l'(mu_j), per c12 (summed over mu1 and psi: the third leg's norm depends on c12 only),
                    # (nell, len(ellspin), nc); P_l'(k_j) interpolated on the nodes kpin
                    proj = (Sw[:, None] * (peta_i * _legendre(ellspin, mus[j]))[None]).reshape((nell, len(ellspin)) + grid).sum(axis=(-3, -1))
                    bp[ipin] = bp[ipin] + jnp.einsum('epc,cn->epn', proj, matrix_linear_interp(knorms_c12[j], kpin))
            bps.append(bp)
        return dbbs, bps

    def get_exchange(exchanged_leg):
        # The multipoles ellsfull, at one grid point (k1', k2'), of B with the closure leg in place of exchanged_leg, from those of the theory: the function
        # of (k1', k2') returning the matrix (nellfull, nellin, n1, n2). exchanged_leg closes the triangle. The two others have the same field, and the smaller one is
        # taken as the other leg of the pair, as the multipoles converge fast then
        projection = sugiyama(ellsfull, khat1, khat2) * wdir / jnp.asarray(_sugiyama_norm(ellsfull))[:, None]

        def one_point(k1, k2):
            knorms, khats = [k1, k2], [khat1, khat2]
            kvec3 = -(k1 * khat1 + k2 * khat2)
            khat3 = kvec3 / jnp.maximum(jnp.linalg.norm(kvec3, axis=-1, keepdims=True), 1e-10)
            # exchanged_leg above the theory nodes takes the theory at the last one
            knorm3_on_nodes = matrix_linear_interp(jnp.minimum(jnp.sqrt(k1**2 + k2**2 + 2. * k1 * k2 * c12_nodes), nodes[exchanged_leg][-1]), nodes[exchanged_leg])
            smaller = knorms[exchanged_leg] < knorms[1 - exchanged_leg]
            other_on_nodes = matrix_linear_interp(jnp.where(smaller, knorms[exchanged_leg], knorms[1 - exchanged_leg]), nodes[1 - exchanged_leg])[0]
            legs = [jnp.where(smaller, khats[exchanged_leg], khats[1 - exchanged_leg])] * 2
            legs[exchanged_leg] = khat3
            # sum over mu1 and psi at each c12, on which only the norm of exchanged_leg depends
            proj = jnp.einsum('eacp,macp->emc', projection.reshape((nellfull,) + grid), sugiyama(ellsfull, *legs).reshape((nellfull,) + grid))
            entries = jnp.einsum('emc,ck->emk', proj, knorm3_on_nodes)
            return fold(jnp.einsum('emk,q->emkq' if exchanged_leg == 0 else 'emk,q->emqk', entries, other_on_nodes))

        return one_point

    @jax.jit
    def add_batch(totals, knorms, wgeo):  # wgeo: the geometry window on the points of the batch, (nobs, nell, batch_size)
        dbbs, bps = jax.vmap(one_point)(*knorms.T)
        return [total + jnp.tensordot(wgeo, jnp.moveaxis(dbb, 0, 1), axes=2) for total, dbb in zip(totals, dbbs)], bps

    # Eqs. 141 [eq:ric_bispectrum_window] and 154 [eq:ric_bispectrum_full], W^BB = W^geo D^BB (+ C^BB below): summed over the grid points batch by batch, as
    # D^BB is dense, too large to be stored for a production grid
    t0 = time.time()
    wgeo = np.asarray(window.value()).reshape(-1, nell, npoint)
    totals, res = [jnp.zeros((len(wgeo), n, k1n.size, k2n.size)) for n in [nellin] + [nellfull] * len(exchanged)], []
    for start in range(0, npoint, batch_size):
        # the last batch is filled with points of zero weight, such that the function is compiled once
        points = np.arange(start, start + batch_size)
        totals, bps = add_batch(totals, jnp.asarray(kin[np.minimum(points, npoint - 1)]), jnp.asarray(wgeo[..., np.minimum(points, npoint - 1)] * (points < npoint)))
        res.append(jax.tree.map(lambda block: np.asarray(block)[:npoint - start], bps))
    res = jax.tree.map(lambda *blocks: np.concatenate(blocks), *res)  # each block of the terms of the D^BP form, (npoint, nell, len(ellspin), nkp)
    total, swapped_totals = totals[0], {}
    for exchanged_leg, weights in zip(exchanged, totals[1:]):  # from the multipoles with the closure leg in place of exchanged_leg to those of the theory
        if exchanged_leg in swapped_fields:  # the theory with exchanged_leg and leg 2 swapped is given, of the fields in that order
            swapped_totals[swapped_fields[exchanged_leg]] = weights
            continue
        exchange = get_exchange(exchanged_leg)

        @jax.jit
        def add_exchange(total, knorms, weights):
            return total + jnp.tensordot(weights, jnp.moveaxis(jax.vmap(exchange)(*knorms.T), 0, 1), axes=2)

        for start in range(0, npoint, batch_size):
            points = np.minimum(np.arange(start, start + batch_size), npoint - 1)
            total = add_exchange(total, jnp.asarray(kin[points]), weights[:, :, i1[points], i2[points]] * (np.arange(start, start + batch_size) < npoint))

    def to_points(matrix):  # (nobs, nmultipole, n1, n2) on the nodes to (nobs, nmultipole * npoint) on the theory points
        value = np.zeros(matrix.shape[:2] + (npoint,))
        value[..., index.ravel()] = np.asarray(matrix).reshape(matrix.shape[:2] + (-1,))
        return value.reshape(len(matrix), -1)

    value = to_points(total)
    # a cross bispectrum: one block per theory of fieldsin, in its order
    if crossed: value = {fieldin: value if fieldin == fields else to_points(swapped_totals[fieldin]) for fieldin in fieldsin}
    logger.info(f'{npoint} grid points in {time.time() - t0:.1f} s (including compilation)')
    out, dbps = {}, {}
    for ieta, (name, *_) in enumerate(etas):
        # (ell, point), (ell', node) for each distinct theory P
        blocks = [np.transpose(res[ieta][ipin], (1, 0, 2, 3)).reshape(nell * npoint, -1) for ipin in range(len(pins))]
        dbps[name] = blocks[0] if pin_keys is None else dict(zip(pin_keys, blocks))

    t0 = time.time()
    theory = window.theory
    if crossed:  # the theories in the other orders of the legs take ellsfull, not being symmetric in their two legs
        swapped = ObservableTree([pole] * nellfull, ells=ellsfull)
        out['BB'] = {fieldin: WindowMatrix(observable=window.observable, theory=theory if fieldin == fields else swapped, value=block) for fieldin, block in value.items()}
    else:
        out['BB'] = WindowMatrix(observable=window.observable, theory=theory, value=value)
    for name, *_ in etas:  # the theory power spectrum on the grid of pin (of each distinct pin of a cross bispectrum)
        if pin_keys is not None:
            out[name[1:]] = {key: WindowMatrix(observable=window.observable, theory=pins[ipin], value=window.value() @ dbps[name][key])
                             for ipin, key in enumerate(pin_keys)}
        else:
            out[name[1:]] = WindowMatrix(observable=window.observable, theory=pins[0], value=window.value() @ dbps[name])
    logger.info(f'composed with the geometry window in {time.time() - t0:.1f} s')
    # the closure leg below qsplit, Eqs. 152-153: C^BB added to 'BB', C^BP to 'BP', C^BN to 'BN'
    if any(term is not None for term in [closure_kernel, closure_modulation, closure_shotnoise]):
        t0 = time.time()
        closure = compute_smooth3_closure_window(window, kernel=closure_kernel, modulation=closure_modulation, shotnoise=closure_shotnoise,
                                                 pin=pins[0], qmax=qsplit)  # one field: one theory P, pin or its default
        for name, value in closure.items():
            out[name] = out[name[1:]].clone(value=value.value())
            out[name[1:]] = out[name[1:]].clone(value=out[name[1:]].value() + value.value())
        logger.info(f'closure leg below qsplit (exact) in {time.time() - t0:.1f} s')
    return out


def _get_smooth3_removal_kernel(fts, nx=6):
    r"""
    The removal kernel of each leg of the bispectrum, Eq. 145 [eq:ric_tau_matrix], from its window of :math:`P^{\rm ft}`:
    :math:`\tau(k, \mu; q_b, \mu'_j) = \sum_\ell \mathcal{L}_\ell(\mu) T_{\ell b j}(k)`.

    Parameters
    ----------
    fts : list of 3 WindowMatrix
        Window of :math:`P^{\rm ft}` of each leg, all on the same ``k``, multipoles and theory bands (checked).
    nx : int, default=6
        Number of Gauss-Legendre nodes :math:`\mu'_j`.

    Returns
    -------
    ellsft : list
        The multipoles :math:`\ell`.
    qmid : array (nb,)
        The theory wavenumbers: the centres of the (non-empty) theory bands, or the points of a theory at points.
    mup : array (nx,)
        The nodes :math:`\mu'_j`.
    tau_at : callable
        ``tau_at(k, leg)``: :math:`T` of leg ``leg`` at the wavenumbers ``k``, ``(k.size, nl, nb, nx)``, with the weights of the :math:`\mu'`
        average included. It is linear within the table, with its first value below it and zero above.
    """
    kft, ellsft, _ = _spectrum_poles(fts[0].observable, 'ft (observable)')  # k and multipoles l of W^ft
    ellsq = [int(ell) for ell in fts[0].theory.ells]  # its theory multipoles l', in bands or at points in q (the same for all, checked)
    qcoords, qedges = np.asarray(next(iter(fts[0].theory)).coords('k')), next(iter(fts[0].theory)).edges('k', default=None)
    band = np.diff(qedges, axis=-1)[:, 0] > 0. if qedges is not None else np.ones(qcoords.size, dtype=bool)  # non-empty bands
    qmid = jnp.asarray(qcoords[band])  # band coordinates q_b
    mup, wmup = np.polynomial.legendre.leggauss(nx)  # mu'_j and their Gauss-Legendre weights
    taus = {}  # the kernel of each distinct window of the legs
    for leg_ft in fts:
        if id(leg_ft) in taus: continue
        leg_kft, leg_ellsft, _ = _spectrum_poles(leg_ft.observable, 'ft (observable)')
        if not (leg_kft.shape == kft.shape and np.allclose(leg_kft, kft) and list(leg_ellsft) == list(ellsft) and [int(ell) for ell in leg_ft.theory.ells] == ellsq):
            raise ValueError('the windows ft of the legs must share their k, multipoles and theory multipoles')
        if not all(np.shape(pole.coords('k')) == qcoords.shape and np.allclose(pole.coords('k'), qcoords) for pole in leg_ft.theory):
            raise ValueError('the theory multipoles of ft must share their wavenumbers')
        wft = leg_ft.value().reshape(len(ellsft), kft.size, len(ellsq), len(qcoords))
        # tau(k, mu; q_b, mu'_j) = sum_l L_l(mu) tau[k, l, b, j], (nk, nl, nb, nx), with (2l' + 1) L_l'(mu'_j) w_j / 2
        taus[id(leg_ft)] = jnp.asarray(-np.einsum('lkpb,pj->klbj', wft[..., band], np.asarray(_legendre(ellsq, mup)) * (2 * np.array(ellsq) + 1)[:, None] * wmup / 2.))
    leg_taus = [taus[id(leg_ft)] for leg_ft in fts]

    def tau_at(k, leg):
        return jnp.tensordot(matrix_linear_interp(k, kft), leg_taus[leg], axes=1)

    return ellsft, qmid, mup, tau_at


def _get_smooth3_BP_terms(knodes, fields, pin=None, modulation=None, shotnoise=None):
    r"""
    The inputs of the terms of the bispectrum of the :math:`D^{BP}` form, :math:`\sum_i P^\eta(k_i, \mu_i) [P(k_j, \mu_j) + P(k_l, \mu_l)]`, for the
    six ordered pairs of legs.

    Parameters
    ----------
    knodes : array
        Wavenumbers of the default ``pin``, with the multipoles 0, 2, 4.
    fields : tuple
        The field of each leg.
    pin, modulation, shotnoise : ObservableTree or dict, optional
        As in :func:`compute_smooth3_ic_window`: one for all, or a dict over the ordered pairs of fields of the legs.

    Returns
    -------
    pairs : list
        The ordered pairs of legs ``(weighted, leg)``, ``weighted != leg``.
    pin_keys : list or None
        With a dict ``pin``, the ordered pairs of fields of the theory power spectra it gives, in the order of the pairs of legs; else ``None``.
    pins : list
        The theory power spectra, those of ``pin_keys``, or ``pin`` (or its default).
    pin_index : dict
        Index in ``pins`` of each pair of legs.
    pin_grids : list
        ``(k, multipoles)`` of each of ``pins``.
    terms : dict
        ``{'DBP': term, 'DBN': term}``, those given. ``term[weighted, leg]`` is ``(k, multipoles, values)`` of the function carried by ``leg`` for the weights of
        ``weighted``: :math:`P^\eta` for 'DBP' (Eq. 149), :math:`-N` for 'DBN' (Eq. 150).
    """
    if pin is None:
        pin = ObservableTree([Mesh2SpectrumPole(k=knodes, num_raw=np.zeros(knodes.size)) for _ in range(3)], ells=[0, 2, 4])
    pairs = [(weighted, leg) for weighted in range(3) for leg in range(3) if weighted != leg]
    field_pairs = {pair: (fields[pair[0]], fields[pair[1]]) for pair in pairs}  # the ordered pair of fields of each ordered pair of legs

    def as_pairs(value, name):  # {(weighted, leg): value} for the six ordered pairs of legs, from one value or a dict over the ordered pairs of fields
        if not isinstance(value, dict): return {pair: value for pair in pairs}
        missing = [field_pair for field_pair in dict.fromkeys(field_pairs.values()) if field_pair not in value]
        if missing: raise ValueError(f'{name}: the ordered pairs of fields {missing} are missing')
        return {pair: value[field_pair] for pair, field_pair in field_pairs.items()}

    as_pairs(pin, 'pin')  # checks the pairs of fields
    pin_keys = list(dict.fromkeys(field_pairs.values())) if isinstance(pin, dict) else None
    pins = [pin[key] for key in pin_keys] if pin_keys is not None else [pin]
    pin_index = {pair: pin_keys.index(field_pair) if pin_keys is not None else 0 for pair, field_pair in field_pairs.items()}
    pin_grids = [(jnp.asarray(kpin), ellspin) for kpin, ellspin, _ in (_spectrum_poles(value, 'pin') for value in pins)]
    terms = {}
    for name, value, label, sign in [('DBP', modulation, 'modulation', 1.), ('DBN', shotnoise, 'shotnoise', -1.)]:
        if value is None: continue
        terms[name], done = {}, {}
        for pair, spectrum in as_pairs(value, label).items():
            if id(spectrum) not in done:
                kmod, ellseta, values = _spectrum_poles(spectrum, label)
                done[id(spectrum)] = (jnp.asarray(kmod), ellseta, sign * jnp.asarray(values))
            terms[name][pair] = done[id(spectrum)]
    return pairs, pin_keys, pins, pin_index, pin_grids, terms


def _compute_smooth3_ic_window_scoccimarro(fts, fields, window, edgesin, modulation=None, shotnoise=None, pin=None, nmu=16, npsi=16, nx=6, batch_size=8):
    r"""
    :func:`compute_smooth3_ic_window` in the Scoccimarro basis. ``fts`` holds the window of :math:`P^{\rm ft}` of each leg, ``fields`` its field.
    It returns the dictionary of :func:`compute_smooth3_ic_window`.
    """
    if npsi % 2: raise ValueError('npsi must be even')
    # 1. The theory: multipoles at the points of the geometry window, a cubic spline in between, whose coefficients are given by project
    basis = _get_scoccimarro_theory_basis(edgesin, basis='cubic')
    kpoints, project = _get_scoccimarro_theory_projection(basis)
    if not all(np.shape(pole.coords('k')) == kpoints.shape and np.allclose(pole.coords('k'), kpoints) for pole in window.theory):
        raise ValueError('the theory edges of window do not give its theory points: rounding changes the points of the cells at the triangle limit')
    shape, inodes = basis['shape'], basis['inodes']
    node_index = jnp.asarray((inodes[:, 0] * shape[1] + inodes[:, 1]) * shape[2] + inodes[:, 2])
    edgesin = np.asarray(edgesin, dtype='f8')
    if edgesin.ndim == 1: edgesin = np.column_stack([edgesin[:-1], edgesin[1:]])
    klo, khi = edgesin[0, 0], edgesin[-1, 1]
    ells = [tuple(map(int, ell)) if np.ndim(ell) else int(ell) for ell in window.theory.ells]  # the multipoles on which the geometry window acts
    ellsin = ells
    nell, nellin, npoint = len(ells), len(ellsin), len(kpoints)

    ellsft, qmid, mup, tau_at = _get_smooth3_removal_kernel(fts, nx=nx)
    pairs, pin_keys, pins, pin_index, pin_grids, power_terms = _get_smooth3_BP_terms(edgesin.mean(axis=-1), fields, pin=pin, modulation=modulation, shotnoise=shotnoise)

    # 2. Orientations. The triangle is fixed, with k3 along z and k1 in the half-plane xz (x > 0), and the line of sight takes all directions,
    # Gauss-Legendre in mu3 and uniform in its azimuth over [0, pi], as the reflection through the plane of the triangle leaves all integrands unchanged
    mu, wmu = np.polynomial.legendre.leggauss(nmu)
    phi = (np.arange(npsi // 2) + 0.5) * 2. * np.pi / npsi
    mu3, phi = (x.ravel() for x in np.meshgrid(mu, phi, indexing='ij'))
    wdir = np.repeat(wmu / 2., npsi // 2) / (npsi // 2)  # sums to 1
    los = jnp.asarray(np.stack([np.sqrt(1. - mu3**2) * np.cos(phi), np.sqrt(1. - mu3**2) * np.sin(phi), mu3], axis=-1))  # (ndir, 3)

    def multipoles(ells, mu3, cosphi):
        # the angular functions multiplying the multipoles, (len(ells),) + mu3.shape: L_L(mu3) or Re Y_LM(mu3, phi)
        ylms = get_Ylm_all(max(ell[0] if np.ndim(ell) else ell for ell in ells))(mu3)
        toret = []
        for ell in ells:
            L, M = ell if np.ndim(ell) else (ell, 0)
            ylm = ylms[L**2 + L + M] * jnp.cos(M * jnp.arccos(jnp.clip(cosphi, -1., 1.)))
            toret.append(ylm if np.ndim(ell) else np.sqrt(4. * np.pi / (2 * L + 1)) * ylm)
        return jnp.stack(toret)

    # projection weights: the sum over directions of Sw[ill] f is the multipole ells[ill] of f, (nell, ndir). The averages of the squares over the
    # directions are 1 / (2L + 1) for L_L, 1 / (4 pi) for Y_L0 and 1 / (8 pi) for Re Y_LM
    norm = np.array([(1. if ell[1] == 0 else 0.5) / (4. * np.pi) if np.ndim(ell) else 1. / (2 * ell + 1) for ell in ells])
    Sw = multipoles(ells, jnp.asarray(mu3), jnp.asarray(np.cos(phi))) * wdir / norm[:, None]
    q_basis = _get_scoccimarro_basis_weights(jnp.clip(qmid, klo), basis, shape[0]) * (qmid <= khi)[:, None]  # the bands on the nodes of a leg, (nb, nnode)
    if qmid[0] < klo: logger.warning(f'the bands of q below the first theory edge k = {klo:.4f} take the theory at that edge')

    def one_point(knorms):
        # The entries of one theory point, a triangle (k1, k2, k3): of D^BB, (nell, nellin, nnode), and of each term of the D^BP form
        cos13 = (knorms[1]**2 - knorms[0]**2 - knorms[2]**2) / (2. * knorms[0] * knorms[2])
        kvec1 = knorms[0] * jnp.stack([jnp.sqrt(jnp.clip(1. - cos13**2, 0.)), 0. * cos13, cos13])
        kvec3 = knorms[2] * jnp.array([0., 0., 1.])
        kvecs = jnp.stack([kvec1, -kvec1 - kvec3, kvec3])
        mus = (kvecs @ los.T) / knorms[:, None]  # cosines of the legs to the line of sight, (3, ndir)
        leg_basis = _get_scoccimarro_basis_weights(knorms, basis, shape[0])  # (3, nnode)
        dbb = 0.
        for i in range(3):  # Eq. 144 [eq:ric_bispectrum_rem]: leg i replaced by q, in the plane of k_i and the line of sight
            perp = kvecs[i] - knorms[i] * mus[i][:, None] * los
            perp = perp / jnp.maximum(jnp.linalg.norm(perp, axis=-1, keepdims=True), 1e-12 * knorms[i])
            qhat = mup[None, :, None] * los[:, None, :] + np.sqrt(1. - mup**2)[None, :, None] * perp[:, None, :]  # (ndir, nx, 3)
            qvec = qhat[:, :, None, :] * qmid[:, None]  # (ndir, nx, nb, 3)
            tau = jnp.einsum('ld,lbj->djb', _legendre(ellsft, mus[i]), tau_at(knorms[i], i)[0])
            for j in range(3):  # leg j is kept, the last one absorbs the change
                if j == i: continue
                absorbing = 3 - i - j
                triangle = {i: qvec, j: jnp.broadcast_to(kvecs[j], qvec.shape)}
                triangle[absorbing] = -triangle[i] - triangle[j]
                # the line of sight in the frame of the new triangle: z along its third leg, its first leg in the half-plane xz (x > 0)
                knorm3 = jnp.linalg.norm(triangle[2], axis=-1, keepdims=True)
                zhat = triangle[2] / jnp.maximum(knorm3, 1e-12)
                xvec = triangle[0] - jnp.sum(triangle[0] * zhat, axis=-1, keepdims=True) * zhat
                xlos = jnp.sum(xvec * los[:, None, None, :], axis=-1)
                new_mu3 = jnp.clip(jnp.sum(zhat * los[:, None, None, :], axis=-1), -1., 1.)
                rho = jnp.linalg.norm(xvec, axis=-1) * jnp.sqrt(1. - new_mu3**2)
                cosphi = jnp.where(rho > 0., xlos / jnp.where(rho > 0., rho, 1.), 1.)
                knorm_absorbing = jnp.linalg.norm(triangle[absorbing], axis=-1)
                absorbing_basis = _get_scoccimarro_basis_weights(jnp.clip(knorm_absorbing, klo), basis, shape[0])  # (ndir, nx, nb, nnode)
                # sum over the directions, then over the bands: the theory basis is the product of those of the three legs
                weights = 0.5 * tau * (knorm_absorbing <= khi) * multipoles(ellsin, new_mu3, cosphi)  # (nellin, ndir, nx, nb)
                entries = jnp.einsum('ed,mdjb,djbn->embn', Sw, weights, absorbing_basis, optimize='optimal')
                entries = jnp.einsum('embn,bi->emin', entries, q_basis)
                # (node of leg i, of leg j, of the absorbing leg), in the order of the legs
                entries = entries[..., None, :] * leg_basis[j][:, None]
                dbb = dbb + jnp.transpose(entries, (0, 1) + tuple(2 + [i, j, absorbing].index(leg) for leg in range(3)))
        dbb = dbb.reshape(nell, nellin, -1)[..., node_index]
        # Eqs. 149 [eq:ric_bispectrum_eta] and 150 [eq:ric_bispectrum_shotnoise]: leg i carries P^eta (or -N), leg j the theory P
        power = []
        for term in power_terms.values():
            entries = [0.] * len(pins)  # one block per distinct theory P
            for weighted, i in pairs:  # the weights of leg weighted, leg i carrying P^eta (or -N), leg j the theory P
                j = 3 - weighted - i
                kmod, ellseta, peta = term[weighted, i]
                peta_i = (matrix_linear_interp(knorms[i], kmod) @ peta.T)[0] @ _legendre(ellseta, mus[i])  # (ndir,)
                kpin, ellspin = pin_grids[pin_index[weighted, j]]
                entries[pin_index[weighted, j]] += ((Sw * peta_i) @ _legendre(ellspin, mus[j]).T)[..., None] * matrix_linear_interp(knorms[j], kpin)[0]
            power.append([entry.reshape(nell, -1) for entry in entries])
        return dbb, power

    @jax.jit
    def add_batch(carry, knorms, wgeo):  # wgeo: the geometry window on the points of the batch, (nobs, nell, batch_size)
        return jax.tree.map(lambda total, entries: total + jnp.tensordot(wgeo, jnp.moveaxis(entries, 0, 1), axes=2), carry, jax.vmap(one_point)(knorms))

    # 3. Eqs. 141 [eq:ric_bispectrum_window] and 154 [eq:ric_bispectrum_full]: W^geo D, summed over the points batch by batch, as D^BB is too large to be stored
    t0 = time.time()
    wgeo = window.value().reshape(-1, nell, npoint)
    carry = (jnp.zeros((len(wgeo), nellin, len(inodes))), [[jnp.zeros((len(wgeo), len(ellspin) * kpin.size)) for kpin, ellspin in pin_grids] for _ in power_terms])
    for start in range(0, npoint, batch_size):
        # the last batch is filled with points of zero weight, such that the function is compiled once
        points = np.arange(start, start + batch_size)
        carry = add_batch(carry, jnp.asarray(kpoints[np.minimum(points, npoint - 1)]), jnp.asarray(wgeo[..., np.minimum(points, npoint - 1)] * (points < npoint)))
    dbb, power = jax.tree.map(np.asarray, carry)
    # the theory: from the coefficients of the spline to the values at the theory points
    value = np.concatenate([project(dbb[:, ill]) for ill in range(nellin)], axis=1)
    logger.info(f'{npoint} theory points composed with the geometry window in {time.time() - t0:.1f} s (including compilation)')
    theory = window.theory
    out = {'BB': WindowMatrix(observable=window.observable, theory=theory, value=value)}
    if len(set(fields)) > 1: out['BB'] = {fields: out['BB']}  # a cross bispectrum: keyed by the fields of the theory, as in the sugiyama basis
    for name, blocks in zip(power_terms, power):
        blocks = [WindowMatrix(observable=window.observable, theory=theory, value=block) for theory, block in zip(pins, blocks)]
        # with a dict pin, one window for each theory P, with its ordered pair of fields as key
        out[name[1:]] = dict(zip(pin_keys, blocks)) if pin_keys is not None else blocks[0]
    return out


def _legendre(ells, x):
    """Legendre polynomials :math:`\\mathcal{L}_\\ell(x)` for :math:`\\ell` in ``ells``, ``(len(ells),) + x.shape``."""
    return _legendre_matrix(max(ells), x)[np.array(ells)]


def _spectrum_poles(spectrum, name='spectrum'):
    """
    ``(k, ells, values)`` of a power spectrum given as lsstypes multipoles (e.g. :class:`Mesh2SpectrumPoles`), whose multipoles share the same
    strictly increasing ``k`` (checked): ``k`` ``(nk,)``, the multipoles (int), the values ``(len(ells), nk)``.
    """
    ells = [int(ell) for ell in spectrum.ells]
    ks = [np.asarray(spectrum.get(ells=ell).coords('k'), dtype='f8').ravel() for ell in ells]
    if not all(k.shape == ks[0].shape and np.allclose(k, ks[0]) for k in ks): raise ValueError(f'{name}: the multipoles must share their k')
    if np.any(np.diff(ks[0]) <= 0.): raise ValueError(f'{name}: k must be strictly increasing')
    return ks[0], ells, np.array([np.asarray(spectrum.get(ells=ell).value(), dtype='f8').ravel() for ell in ells])


def _sugiyama_norm(ells):
    r"""
    :math:`\langle \Phi_e^2 \rangle` of the Sugiyama multipoles ``ells`` (third leg on the line of sight, :func:`utils.get_S` with
    ``z3=True``), over independent directions of :math:`\hat{\mathbf{k}}_1`, :math:`\hat{\mathbf{k}}_2`: the projection weight is
    :math:`w_e = \Phi_e / \langle \Phi_e^2 \rangle` (notes, Eqs. 139-140). With
    :math:`\Phi_{\ell_1 \ell_2 L} = \sum_m [(\ell_1\, \ell_2\, L; m\, {-m}\, 0) / H]\, y_{\ell_1}^m(\hat{\mathbf{k}}_1)\, y_{\ell_2}^{-m}(\hat{\mathbf{k}}_2)`,
    :math:`y_\ell^m = \sqrt{4\pi / (2\ell + 1)}\, Y_\ell^m`, :math:`H = (\ell_1\, \ell_2\, L; 0\, 0\, 0)`, the terms of different :math:`m` average
    to zero, :math:`\langle |y_\ell^m|^2 \rangle = 1 / (2\ell + 1)` and :math:`\sum_m (\ell_1\, \ell_2\, L; m\, {-m}\, 0)^2 = 1 / (2L + 1)`, so
    that :math:`\langle \Phi^2 \rangle = 1 / [(2\ell_1 + 1)(2\ell_2 + 1)(2L + 1) H^2]` (infinite if :math:`H = 0`, where :math:`\Phi = 0`).
    """
    out = []
    for ell1, ell2, ell3 in ells:
        H = float(wigner_3j(ell1, ell2, ell3, 0, 0, 0))
        out.append(1. / ((2 * ell1 + 1) * (2 * ell2 + 1) * (2 * ell3 + 1) * H**2) if abs(H) > 1e-12 else np.inf)
    return np.array(out)


def compute_smooth3_closure_window(window: WindowMatrix, kernel: WindowMatrix=None, modulation: ObservableTree=None,
                                   shotnoise: ObservableTree=None, pin: ObservableTree=None, qmax: float=0.02, nmu: int=32, nmuq: int=16, nphi: int=32, nx: int=6) -> dict:
    r"""
    The closure (third, unbinned) leg of the Sugiyama bispectrum where it is at the window scale, :math:`q < q_{\rm split}` (``qmax``): the
    exact terms :math:`C^{BB}`, :math:`C^{BP}`, :math:`C^{BN}` of Eq. 154 [eq:ric_bispectrum_full], with the window acting on the binned legs;
    the exact counterparts of that part of the closure leg of :math:`W^{\rm geo} D^{BB}`, :math:`W^{\rm geo} D^{BP}`, :math:`W^{\rm geo} D^{BN}`
    (:func:`compute_smooth3_ic_window`, which calls it with ``closure_kernel``, ``closure_modulation``, ``closure_shotnoise`` and
    ``qmax = qsplit``). With :math:`\delta^{\rm t} = \sum_a W_a c_a` the removed field (Eq. 151), the windows of the two binned legs combine into
    that of :math:`W^2`, and the observed closure :math:`\mathbf{q} = -(\mathbf{k}_1 + \mathbf{k}_2)` sees the true long mode :math:`\mathbf{p}`
    through :math:`\tau_{W^2}`, the removal kernel :math:`\tau` (Eq. 145 [eq:ric_tau_matrix]) with the window :math:`W^2` on the field and the
    normalization :math:`\int W^3` (Eq. 152 [eq:ric_closure_removal]):

    .. math::

        C^{BB}_e[B](k_1, k_2) = \frac{1}{V_{k_1} V_{k_2}} \int_{S_{k_1}} d^3k_1 \int_{S_{k_2}} d^3k_2\, \Theta(q_{\rm split} - q)\,
        w_e(\hat{\mathbf{k}}_1, \hat{\mathbf{k}}_2) \int dp\, \frac{d\mu'}{2}\, \tau_{W^2}(q, \mu_q; p, \mu')\,
        \frac{B(p \hat{\mathbf{p}}, \mathbf{k}_1) + B(p \hat{\mathbf{p}}, \mathbf{k}_2)}{2},

    :math:`w_e` the projection weight of the multipole :math:`e`, :math:`\hat{\mathbf{p}}` at cosine :math:`\mu'` to the line of sight in the
    plane of :math:`\hat{\mathbf{q}}` and the line of sight (:math:`\tau_{W^2}` being averaged over azimuths, as :math:`\tau` in
    :math:`D^{BB}`); the closure leg of the terms of the :math:`D^{BP}` form carries :math:`P^\eta_{W^2}` (:math:`P^\eta` with the window
    :math:`W^2` on the field and the normalization :math:`\int W^3`), the two binned legs the theory :math:`P` (Eq. 153
    [eq:collapsed_multipoles]):

    .. math::

        C^{BP}_e[P](k_1, k_2) = \frac{1}{V_{k_1} V_{k_2}} \int_{S_{k_1}} d^3k_1 \int_{S_{k_2}} d^3k_2\, \Theta(q_{\rm split} - q)\,
        w_e(\hat{\mathbf{k}}_1, \hat{\mathbf{k}}_2) \left[P(k_1, \mu_1) + P(k_2, \mu_2)\right] P^\eta_{W^2}(q, \mu_q),

    and :math:`C^{BN}` (per unit shot noise) the same with :math:`P^\eta_{W^2} \to -N_{W^2}`. All are evaluated alike: one binned leg at its
    bin centre, integrated over its directions, the other leg :math:`-(\mathbf{k} + \mathbf{q})` through the shell overlap
    :math:`\Lambda_{k_1 k_2}`, half for each choice of the leg at its bin centre; :math:`B` read from the theory
    multipoles at the pair (long mode, that leg), bilinear on the nodes, each :math:`P` at the bin centre of its leg on the grid of ``pin``, with
    the one rule of :func:`compute_smooth3_ic_window` (linear between the nodes, the first value below, zero above). The shell overlap is
    exact for :math:`q \leq k_{\rm lo}` the lower edge of the reference shell, approximate (a warning) in the bins where the closure range
    reaches it. Observed-level terms (the observed shells), not composed with the geometry window; linear in the theory, nothing depends on a
    theory spectrum.

    Parameters
    ----------
    window : WindowMatrix
        Geometry window of the bispectrum: the output is on its observable (bins, diagonal or not, and multipoles), and :math:`C^{BB}` acts on
        its theory (grid and multipoles, ``(l2, l1, L)`` not given being taken from ``(l1, l2, L)`` at ``(k2', k1')``).
    kernel : WindowMatrix, optional
        For :math:`C^{BB}`: :math:`W^{\rm ft}_{W^2}(q; p)`, the window of :math:`P^{\rm ft}` with the field leg :math:`W^2` (:math:`\tau_{W^2}`
        is minus it, with the Legendre factors of Eq. 145):
        ``compute_smooth2_ic_window(model, template, terms=('ft',), shotnoise=False)['ft']`` of an :class:`IC2Model` whose
        field leg is :math:`W^2`: ``geometry`` of patterns :math:`\Theta^2` built from random subsets disjoint from those of the templates (else
        the randoms' self-pairs bias it), radial :math:`g^2 \int \Theta^2`, ``norm`` :math:`\int W^3`. The removal is relative to the reference
        measurement, which has the global integral constraint too: the window of the templates with their :func:`gic_templates` minus that of
        :func:`gic_templates` alone, both passed explicitly with ``gic=False`` and built from the geometry :math:`W` (the :math:`\alpha`
        template has the pattern :math:`W`, not :math:`W^2`); each alone holds the cross with the survey-mean mode, orders of magnitude larger
        at the window scale. ``template`` (see :func:`compute_smooth2_ic_window`): an observable with the multipoles 0, 2, 4 at points ``q``
        fine at the window scale (e.g. steps of 0.001 to 0.05), a theory with the multipoles 0, 2, 4 in bands or at points fine there too.

        >>> removed = templates + gic_templates([geometry], templates)  # geometry: W; geometry2: W^2 (disjoint random subsets)
        >>> ft = lambda ic: compute_smooth2_ic_window(IC2Model([geometry2], ic, norm=w3, lmax=lmax, gic=False), template, terms=('ft',), shotnoise=False)['ft']
        >>> with_templates, alpha_only = ft(removed), ft(gic_templates([geometry], []))
        >>> kernel = with_templates.clone(value=with_templates.value() - alpha_only.value())
    modulation : ObservableTree, optional
        For :math:`C^{BP}`: :math:`P^\eta_{W^2}` as lsstypes multipoles at points ``q`` (e.g. :class:`Mesh2SpectrumPoles`).
    shotnoise : ObservableTree, optional
        For :math:`C^{BN}`: the same with :math:`N_{W^2}` (the ``'shotnoise'`` entry of the window of ``kernel``, on its observable).
    pin : ObservableTree, optional
        For :math:`C^{BP}`, :math:`C^{BN}`: the grid (``k`` and multipoles; values ignored) of the theory power spectrum; default the
        multipoles 0, 2, 4 at the bin centres.
    qmax : float, default=0.02
        :math:`q_{\rm split}`: largest observed closure of the exact terms. The points ``q`` of the kernel, :math:`P^\eta_{W^2}`,
        :math:`N_{W^2}` are given at points (their observables carry no bands): the band of each extends half-way to its neighbours (the
        first one down to 0 at most), cut at ``qmax``, so that the exact terms and the composed closure leg (:math:`k_3 \geq q_{\rm split}`)
        partition the closure range.
    nmu, nmuq, nphi, nx : int, default=32, 16, 32, 6
        Quadrature: Gauss-Legendre in the cosines of the reference leg and of :math:`\hat{\mathbf{q}}` to the line of sight, uniform in their
        relative azimuth; Gauss-Legendre in the cosine :math:`\mu'` of the true long mode.

    Returns
    -------
    out : dict
        ``'CBB'`` (with ``kernel``), ``'CBP'`` (with ``modulation``), ``'CBN'`` (with ``shotnoise``): :class:`WindowMatrix` on the observable
        of ``window``, the theory being that of ``window`` (``'CBB'``) or ``pin``.
    """

    def closure_bands(q):  # the points q whose band, extending half-way to the neighbours (the first one down to 0 at most) and cut at qmax,
        # is not empty; d^3q / (2 pi)^3 of their bands; the largest band edge
        mid = 0.5 * (q[1:] + q[:-1])
        qlo, qhi = np.concatenate([[max(2. * q[0] - mid[0], 0.)], mid]), np.minimum(np.concatenate([mid, [2. * q[-1] - mid[-1]]]), qmax)
        keep = qhi > qlo
        return keep, (q[keep], (qhi[keep]**3 - qlo[keep]**3) / (6. * np.pi**2), qhi[keep].max(initial=0.))

    # observed bins, per output multipole: the centres (nk_e, 2) and edges (nk_e, 2, 2) of the two binned legs (one leg given: diagonal bins)
    ells = [tuple(map(int, ell)) for ell in window.observable.ells]
    poles = [window.observable.get(ells=ell) for ell in ells]
    bins = [(np.asarray(pole.coords('k'), dtype='f8'), np.asarray(pole.edges('k'), dtype='f8')) for pole in poles]
    bins = [(np.column_stack([kbin, kbin]), np.stack([kbin_edges, kbin_edges], axis=1)) if kbin.ndim == 1 else (kbin, kbin_edges)
            for kbin, kbin_edges in bins]
    norm = _sugiyama_norm(ells)

    # directions: the reference binned leg k^ at cosine mu to the line of sight z, in the x-z plane (the integrands being invariant about z),
    # Gauss-Legendre (nmu, 3); the observed closure q^, Gauss-Legendre in mu_q and uniform in its azimuth phi relative to k^, (nmuq, nphi, 3)
    mu, wmu = np.polynomial.legendre.leggauss(nmu)
    khat = np.stack([np.sqrt(1. - mu**2), np.zeros_like(mu), mu], axis=-1)
    muq, wmuq = np.polynomial.legendre.leggauss(nmuq)
    phi = (np.arange(nphi) + 0.5) * 2. * np.pi / nphi
    sinq = np.sqrt(1. - muq**2)
    qhat = np.stack([sinq[:, None] * np.cos(phi), sinq[:, None] * np.sin(phi), np.broadcast_to(muq[:, None], (nmuq, nphi))], axis=-1)
    cosqk = np.einsum('ix,jpx->ijp', khat, qhat)  # q^ . k^, (nmu, nmuq, nphi)

    terms = {}  # name: (the points q, the volumes of their bands, the largest band edge)
    if kernel is not None:  # C^BB
        # the observed closure q: the kernel's output points; the true long-mode bands p: its theory (the same for all multipoles, checked)
        qkernel, ellsq, _ = _spectrum_poles(kernel.observable, 'kernel (observable)')
        keep, terms['CBB'] = closure_bands(qkernel)
        ellsp = [int(ell) for ell in kernel.theory.ells]
        pmid = np.asarray(next(iter(kernel.theory)).coords('k'), dtype='f8')
        if not all(np.shape(pole.coords('k')) == pmid.shape and np.allclose(pole.coords('k'), pmid) for pole in kernel.theory):
            raise ValueError('the theory multipoles of kernel must share their wavenumbers')
        wft_w2 = np.nan_to_num(np.asarray(kernel.value(), dtype='f8')).reshape(len(ellsq), qkernel.size, len(ellsp), pmid.size)[:, keep]
        mup, wmup = np.polynomial.legendre.leggauss(nx)  # mu', the cosine of the true long mode to the line of sight, and its weights
        # Eq. 145 [eq:ric_tau_matrix] with the field leg W^2: tau_W2(q, mu_q; p, mu'_j) = -sum_{l, l'} W^ft_W2_{l l'}(q; p) L_l(mu_q) (2 l' + 1) L_l'(mu'_j),
        # times the Gauss-Legendre weight w_j / 2 of the mu' average, all the input multipoles: (nq, nmuq, np, nx)
        tau_w2 = -np.einsum('lbsp,lm,sj->bmpj', wft_w2, _legendre(ellsq, muq), _legendre(ellsp, mup) * (2 * np.array(ellsp) + 1)[:, None] * wmup / 2.)
        # the true long mode p^, at cosine mu'_j to the line of sight in the plane of q^ (azimuth phi) and the line of sight: (nphi, nx, 3)
        sinp = np.sqrt(1. - mup**2)
        phat = np.stack([sinp * np.cos(phi)[:, None], sinp * np.sin(phi)[:, None], np.broadcast_to(mup, (nphi, nx))], axis=-1)
        # theory grid and multipoles, with the swapped ones (l2, l1, L) at (k2', k1'): full = (index in ellsin, multipole, swapped)
        kin = np.asarray(next(iter(window.theory)).coords('k'))
        if not all(np.shape(pole.coords('k')) == kin.shape and np.allclose(pole.coords('k'), kin) for pole in window.theory):
            raise ValueError('the theory multipoles of window must share their grid')
        ellsin = [tuple(map(int, ell)) for ell in window.theory.ells]
        nodes, i1 = np.unique(kin[:, 0], return_inverse=True)
        nodes2, i2 = np.unique(kin[:, 1], return_inverse=True)
        if not np.allclose(nodes, nodes2): raise ValueError('the theory grid must have the same nodes on both legs')
        npoint = len(kin)
        index = np.full((nodes.size, nodes.size), -1)
        index[i1, i2] = np.arange(npoint)
        if np.any(index < 0): raise ValueError('the theory grid must hold all pairs of its nodes')
        full = [(ill, ell, False) for ill, ell in enumerate(ellsin)]
        for ill, ell in enumerate(ellsin):
            if ell[0] != ell[1] and (ell[1], ell[0], ell[2]) not in ellsin: full.append((ill, (ell[1], ell[0], ell[2]), True))
        # the theory basis S_m(p^, k^) of each full multipole: B read at the pair (p, k), the long mode and the reference leg, (nfull, nmu, nphi, nx)
        shape = (nmu, nphi, nx, 3)
        phat_b, khat_b = jnp.asarray(np.broadcast_to(phat[None], shape)), jnp.asarray(np.broadcast_to(khat[:, None, None, :], shape))
        sugiyama_pk = np.array([np.asarray(get_S(ell, z3=True)(phat_b, khat_b)) for _, ell, _ in full])
        pmid_on_nodes = np.asarray(matrix_linear_interp(pmid, nodes))  # the long-mode bands on the nodes, (np, nnodes)

    peta_q = {}  # name: P^eta_W2 (or -N_W2) at (q_b, mu_q), (nq, nmuq)
    for name, term, sign in [('CBP', modulation, 1.), ('CBN', shotnoise, -1.)]:
        if term is None: continue
        q, ellseta, peta = _spectrum_poles(term, name)
        keep, terms[name] = closure_bands(q)
        peta_q[name] = np.einsum('lb,lj->bj', sign * np.nan_to_num(peta)[:, keep], _legendre(ellseta, muq))
    if peta_q:
        if pin is None:  # default: the multipoles 0, 2, 4 at the bin centres
            kpin = np.unique(np.concatenate([kbin.ravel() for kbin, _ in bins]))
            pin = ObservableTree([Mesh2SpectrumPole(k=kpin, num_raw=np.zeros(kpin.size)) for _ in range(3)], ells=[0, 2, 4])
        kpin, ellspin, _ = _spectrum_poles(pin, 'pin')
        legendre_ref = _legendre(ellspin, mu)  # P on the reference leg, (nellp, nmu)

    # the shell overlap is exact for q <= k_lo of the reference shell: count the bins where the closure range reaches it
    qrange = max([qhi for _, _, qhi in terms.values()], default=0.)
    approximate = sum(int(min(kbin_edges[ik, 0, 0], kbin_edges[ik, 1, 0]) < qrange and max(kbin_edges[ik, 1, 0] - kbin_edges[ik, 0, 1], kbin_edges[ik, 0, 0] - kbin_edges[ik, 1, 1]) < qrange)
                      for _, kbin_edges in bins for ik in range(len(kbin_edges)))
    if approximate: logger.warning(f'{approximate:d} bins with a lower edge below the closure range {qrange:.4f}: their shell overlap is approximate')

    rows = {name: [] for name in terms}
    for ill, ell in enumerate(ells):
        kbin, kbin_edges = bins[ill]
        value = {name: np.zeros((len(kbin), len(ellsin), npoint) if name == 'CBB' else (len(kbin), len(ellspin), kpin.size)) for name in terms}
        for ik in range(len(kbin)):
            (klo1, khi1), (klo2, khi2) = kbin_edges[ik]
            gap = max(klo2 - khi1, klo1 - khi2)  # the smallest closure of the two shells
            # each binned leg in turn the reference (at its bin centre, integrated over its directions), the other one -(k_ref + q), half each,
            # which keeps the terms symmetric in the two legs
            for kref, (klo, khi), kother, (klo_o, khi_o), first in [(kbin[ik, 0], (klo1, khi1), kbin[ik, 1], (klo2, khi2), True),
                                                                    (kbin[ik, 1], (klo2, khi2), kbin[ik, 0], (klo1, khi1), False)]:
                for name, (q, vol, qhi) in terms.items():
                    if gap >= qhi: continue  # shells further apart than the closure range
                    # The shell overlap Lambda_{ref, other}(q, c), c = q^ . k^ (notes, below Eq. 153), with which the pair integrals are evaluated:
                    # changing variables from the other leg to the closure q = -(k_ref + k_other), with f evaluated at k_ref at its bin centre,
                    # int_{S_ref} d^3k_ref int_{S_other} d^3k_other f = int d^3q int_{S_ref} d^3k_ref 1[|k_ref + q| in S_other] f
                    # ~ V_ref int d^3q < Lambda_{ref, other}(q, q^ . k_ref^) f >_{k_ref^}, Lambda_{ref, other} the fraction of the reference shell
                    # [klo, khi] (measure k^2 dk) whose |k + q| lies in the other shell [klo_o, khi_o]. |k + q| increases with k when q <= k, so
                    # these k are an interval, [g(klo_o), g(khi_o)] cut to the reference shell, g(K) = -q c + sqrt(K^2 - q^2 (1 - c^2)) (no k
                    # reaches K < q sqrt(1 - c^2)): exact for q <= klo. Either leg can be the reference, V_ref Lambda_{ref, other} =
                    # V_other Lambda_{other, ref} (the pairs of the two shells with closure q): half of each
                    qb, c = q[:, None, None, None], cosqk[None]
                    qperp2 = qb**2 * (1. - c**2)  # the minimum of |k + q|^2 over k
                    g = lambda K: -qb * c + np.sqrt(np.clip(K**2 - qperp2, 0., None))
                    lo = np.where(klo_o**2 > qperp2, np.maximum(g(klo_o), klo), klo)  # all k reach klo_o if klo_o < q sqrt(1 - c^2)
                    hi = np.where(khi_o**2 > qperp2, np.minimum(g(khi_o), khi), -np.inf)  # none stays below khi_o if khi_o < q sqrt(1 - c^2)
                    lam = (np.maximum(hi, lo)**3 - lo**3) / (khi**3 - klo**3)  # (nq, nmu, nmuq, nphi)
                    if not np.any(lam): continue
                    kvec_other = -(kref * khat[None, :, None, None, :] + q[:, None, None, None, None] * qhat[None, None])  # (nq, nmu, nmuq, nphi, 3)
                    khat_other = kvec_other / np.sqrt(np.sum(kvec_other**2, axis=-1))[..., None]
                    khat_ref = np.broadcast_to(khat[None, :, None, None, :], khat_other.shape)
                    xhats = (khat_ref, khat_other) if first else (khat_other, khat_ref)
                    # Eqs. 152-153: pairs V_ref Lambda_{ref, other} over V_{k1} V_{k2}, half for this choice of the reference leg, times the
                    # projection weight w_e and the quadrature weights, (nq, nmu, nmuq, nphi)
                    weight = (0.5 * (2. * np.pi)**3 / (4. * np.pi / 3. * (khi_o**3 - klo_o**3)) * (wmu / 2.)[None, :, None, None]
                              * vol[:, None, None, None] * (wmuq / 2.)[None, None, :, None] / nphi * lam
                              * np.asarray(get_S(ell, z3=True)(*(jnp.asarray(xhat) for xhat in xhats))) / norm[ill])
                    if name == 'CBB':
                        # contracted with tau_W2 over q and mu_q, then with the theory basis over the reference leg's directions and mu': (nfull, np)
                        contracted = np.einsum('ifpj,nifj->np', np.einsum('bimf,bmpj->ifpj', weight, tau_w2, optimize=True), sugiyama_pk, optimize=True)
                        kref_on_nodes = np.asarray(matrix_linear_interp(kref, nodes))[0]
                        for (illin, _, swapped), entries in zip(full, contracted):
                            on_grid = np.einsum('p,pa,b->ab', entries, pmid_on_nodes, kref_on_nodes)  # (long-mode node, reference node)
                            value[name][ik, illin][index] += on_grid.T if swapped else on_grid
                    else:
                        # [P(k1, mu1) + P(k2, mu2)] P^eta_W2(q, mu_q): the reference leg and the other one, each P at the bin centre of its leg
                        weight = weight * peta_q[name][:, None, :, None]
                        p_ref = np.einsum('bimf,pi->p', weight, legendre_ref)
                        p_other = np.einsum('bimf,pbimf->p', weight, _legendre(ellspin, khat_other[..., 2]))
                        value[name][ik] += p_ref[:, None] * np.asarray(matrix_linear_interp(kref, kpin))[0] + p_other[:, None] * np.asarray(matrix_linear_interp(kother, kpin))[0]
        for name in terms: rows[name].append(value[name].reshape(len(kbin), -1))
    return {name: WindowMatrix(observable=window.observable, theory=window.theory if name == 'CBB' else pin, value=np.concatenate(rows[name], axis=0))
            for name in terms}
