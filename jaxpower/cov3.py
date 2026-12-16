r"""Analytic covariance of the power spectrum and bispectrum multipoles, in a periodic box or with a survey window.

This is arXiv:1908.06234 (Sugiyama, Saito, Beutler & Seo) implemented term by term, written from the paper rather than
from an earlier implementation, then extended to several tracers, survey windows, non-Poisson shot noise and
pre-/post-reconstruction fields.

REFERENCES
----------
"notes" below is ``desi-cov3-notes/ms.pdf`` (the LaTeX sources in ``desi-cov3-notes/``); equation numbers are those of
the build of 2026-11-22. The derivations are in its Sec. "Cross-field power-spectrum and bispectrum covariance"
(``covariance.tex``); the term-by-term correspondence with the paper, and the paper's errata, in Sec. "Periodic-box
limit: correspondence with Sugiyama et al." (``sugiyama_box.tex``); the covariance as used, with its validation, in Sec.
"The covariance of record" (``recipe.tex``). ``desi-gqc-notes/ms.tex`` holds an older copy of the covariance sections
that is *not* kept in step and still carries corrected errors (the ``Cov^PPP`` prefactor, the ``PT`` tie sign, the
window-multipole normalisation): do not consult it for these equations.

ENTRY POINTS
------------
* :func:`compute_spectrum3_covariance` -- the covariance of an observable tree of power spectrum and bispectrum
  multipoles, in a box (``window2`` a :class:`MeshAttrs`) or a survey (the windows below), term by term.
* :func:`compute_fkp2_covariance_window`, :func:`compute_fkp3_covariance_window` -- the two- and three-anchor covariance
  windows of a survey from its randoms (and, with ``shot=True``, the windows of merged points for the shot-noise lines).
  Build them with ``split=<seed>``: unsplit, the randoms' self-pairs inflate :math:`1/Q_{\mathcal W}(s \to 0)` by 12%
  (2|2) to 33% (3|3).
* :class:`Spectra`, :class:`BoxGeometry`, :class:`SurveyGeometry` -- the theory with its discreteness, and the two
  geometries every block is written against.

WHAT IS COMPUTED
----------------
With :math:`\hat P^{ab}_\ell(k)` and :math:`\hat B^{abc}_{\ell_1\ell_2L}(k_1, k_2)` the FKP estimators (notes Eqs.
28-29; the bispectrum in the Sugiyama basis :math:`S_{\ell_1\ell_2L}`, closure leg free, arXiv:1908.06234 Eq. 34), the
covariance is the sum of eight terms (:data:`TERMS`). The notes column gives the term's form, then its multipole or
windowed multipole form (the bispectrum-bispectrum decomposition is notes Eqs. 75, 79):

====================  ============  ====================  ============================================
block                 notes Eq.     arXiv:1908.06234      box function (survey: ``..._window``)
====================  ============  ====================  ============================================
``PP``  Cov[P, P]     38, 40        (43)                  :func:`_block_pp_gaussian`
``T``   Cov[P, P]     39, 41-47     (13), (14), (36)      :func:`_block_pp_trispectrum`
``PB``  Cov[P, B]     50, 52-57     (48)                  :func:`_block_pb_unconnected`
``P5``  Cov[P, B]     51            (26), (27), (36)      :func:`_block_pb_p5`
``PPP`` Cov[B, B]     66-68, 80     (B7)                  :func:`_block_bb_ppp`
``BB``  Cov[B, B]     69-70, 81     (B8)                  :func:`_block_bb_bb`
``PT``  Cov[B, B]     71-72, 82-83  (B9)                  :func:`_block_bb_pt`
``P6``  Cov[B, B]     73            (33), (B4)-(B6)       :func:`_block_bb_p6`
====================  ============  ====================  ============================================

``T``, ``P5`` and ``P6`` have no ``_window`` variant: the window enters them as :math:`1/V^{(4)}`, :math:`1/V^{(5)}`,
:math:`1/V^{(6)}`.

The :math:`n`-point spectra come from ``theory``, which must return *connected* spectra with no stochastic terms of
their own, as callables of the ``n - 1`` independent legs (:func:`jaxpower.pt.make_spectrum_redshift_tracer`; the
tree-level ones of the paper, optionally with the vertex model of notes Eq. 182). Every discreteness term is rebuilt
here from the connected spectra and the pair coincidence amplitude (:class:`Spectra`): :math:`P^{(N)}`, :math:`B^{(N)}`,
:math:`T^{(N)}`, :math:`P_5^{(N)}` and the shot lines of :math:`P_6^{(N)}` as sums over set partitions of the legs
(notes Eqs. 33-37). Each line with :math:`m` coincidences carries the shot level to the power :math:`m`, which is what
makes the covariance splittable by coincidence order (``coincidence_orders``) and re-weightable by non-Poisson
amplitudes (``coincidence_amplitudes``: the halo model's :math:`A_1, A_2 = A_1^2, A_3`, notes Sec. "The covariance of
record", step 3).

Several tracers are supported throughout: ``theory`` is keyed by a field tuple, and the routes the paper folds into a
leading factor -- the two Wick pairings of ``PP``, the two straddle choices of ``PB``, the per-pairing ties of ``PPP``
--
are written out, because cross-spectra break the degeneracy that made them equal. ``shotnoise`` may be a callable of two
fields, nonzero across fields that share objects (pre- and post-reconstruction), with ``coincidence_damping`` the
average phase of their relative displacement.

THE SURVEY WINDOW
-----------------
:class:`SurveyGeometry` supplies the two things a window changes (notes Sec. "Window functions", Eqs. 88-124):
:math:`1/V^{(n)}`, the integral of the window fields :math:`\mathcal W = \bar n w` over the *cross* pairing of the two
groups, and the kernel :math:`Q_{\mathcal W}(\mathbf k - \mathbf k')` that replaces a radial delta.

* ``T``, ``P5``, ``P6`` are purely connected: their angular measure is the box's, and the window enters through
  :math:`1/V^{(4)}`, :math:`1/V^{(5)}`, :math:`1/V^{(6)}` alone.
* ``PP``, ``PB``, ``PPP``, ``BB`` lose their delta to a window kernel and gain back the integral the delta had removed.
  ``PP`` and ``PB`` stay cheap: ``PP``'s integrand is separable in the two line-of-sight cosines, and ``PB``'s
  :math:`\hat k` integral is Legendre orthogonality,
  :math:`\int (d\mu/2)\, \mathcal L_\ell \mathcal L_{L_1} = \delta_{\ell L_1}/(2\ell + 1)`, which collapses it back to
  the triangle's three angles. ``BB`` and ``PPP`` end up on ``P6``'s seven angles across the two triangles, the real
  cost of the cutsky path. Kernels: ``BB`` takes :math:`Q^{(2)}_{\mathcal W}` between two 3-field groups, ``PB`` between
  a 2- and a 3-field group, ``PPP`` the three-anchor :math:`Q^{(3)}_{\mathcal W}` with four momentum arguments.
* ``PT``'s tie, and ``BB``'s doubly-derived ``(2, 2)`` pairing, fix a *direction*, which a kernel truncated in
  :math:`(L, L')` cannot represent (it constrains two magnitudes and two line-of-sight cosines): the trispectrum lives
  on the closed configuration only. The tie is consumed as a vector (notes Eqs. 82-83; :func:`_block_bb_pt_window`,
  :func:`_c22_tie`). Where both tied legs are binned (four pairings), ``tie_window=True`` (the default) replaces the
  box's bin-overlap selector by the orientation-averaged :math:`Q_{\mathcal W}(k_i, k'_j)` with the primed multipole at
  0 (:func:`_tie_window_table`, notes Eq. 74); a tie through a closure leg takes the effective tie volume alone.
* The estimator weights stay :math:`S_{\ell_1\ell_2L}` on each triangle's **literal** legs, never permuted by which leg
  is contracted; every sign flip and dependent momentum belongs to :math:`Q_{\mathcal W}`. Tie signs: ``PPP`` ties
  :math:`k'_{\sigma(i)}` to :math:`\pm k_i`, ``BB`` to :math:`+k_i` and ``PT`` to :math:`-k_i` (the ``sign`` argument of
  :func:`_bb_tie_terms`); the two triangles' relative orientation matters in ``PT`` through sums like
  :math:`k_r + k'_s`.
* A tied leg that is a triangle's *closure* leg has a magnitude that varies with the quadrature node, so its window
  table carries a node axis and is contracted inside the angular integral; only a tied leg with its own bin edges gives
  a table that can be multiplied outside.

Two approximations the survey path makes and the box path does not:

1. **The two-anchor kernel is truncated to its** :math:`m = 0` **part.** The exact kernel is
   :math:`\sum_{LL'q} Q_{LL'q}(k, k')\, S_{LL'q}(\hat k, \hat k', \hat n)` (notes Eqs. 102-103); :func:`compute_QW_AB`
   keeps :math:`m = 0`, of the form :math:`\mathcal L_L(\mu)\mathcal L_{L'}(\mu')` (notes Eq. 106). For ``PP`` and the
   spectrum side of ``PB`` this is exact. For ``BB`` and ``PT`` the :math:`m \neq 0` channels survive formally, carrying
   the relative azimuth of the two anchors; measured, they are worth :math:`\sim 10^{-4}` (the median ratio over the
   eight served tie pairings moved 0.7601 -> 0.7600 at ``order5 = 6``), so the exact path was removed as unused.
2. **One window for clustering and shot noise** by default: :math:`Q_{\mathcal W}` multiplies the whole of
   :math:`P^{(N)}`, :math:`B^{(N)}`, :math:`T^{(N)}`, exact only if the shot-noise window is proportional to the
   clustering one (notes Eq. 88), i.e. a constant shot-noise level over the survey. ``shot_windows=True`` lifts it: each
   shot line takes the window of its own merged points (windows built with ``shot=True``), exactly for ``PP``, and for
   ``T``, ``P5``, ``P6`` through the per-order ratios of :meth:`SurveyGeometry.shot_ratios`.

QUADRATURE
----------
Every block reduces to an angular integral of 3, 5 or 7 dimensions once the radial deltas are resolved.

*The sharp bin windows are integrated exactly, not sampled.* Wherever arXiv:1908.06234 Eq. (45)'s top-hat
:math:`W(k, k')` acts on a continuous leg -- the closure leg :math:`k_3 = |k_1 + k_2|` of a bispectrum bin, or the
:math:`k_\alpha`, :math:`k_\beta` of Eqs. (B8), (B9) -- its argument depends on one integration variable through
:math:`k_c^2 = k_a^2 + k_b^2 + 2 k_a k_b x`, so the window is an interval in :math:`x`, solved in closed form by
:func:`_window_interval`, and the quadrature is placed inside it. A top-hat sampled on a fixed grid converges as
:math:`1/n` and is the largest source of error in these blocks. With a survey window there is no interval to solve for:
a tie on a closure leg gets its :math:`Q_{\mathcal W}` *cell-averaged* over each node's :math:`x` cell
(:func:`_closure_measure`), the cells proportional to the Gauss-Legendre weights so that
:math:`\sum_i w_i \langle f\rangle_i = \frac{1}{2}\int f\, dx` exactly. Worth ~0.5% on ``BB``, ~1% on ``PPP``, nothing
measurable on ``PT``: a leg carrying bin edges is already integrated over its bin by the rebin matrix.

*The 7-dimensional* :math:`P_6` *block is sampled, not gridded.* Its integrand is a sign-changing sum over 1296 trees
whose structure lives on joint diagonals :math:`|k_i + k'_j| \to 0` that no tensor lattice resolves (a product grid is
still ~50% wrong at 10 nodes per axis, wrong-signed at 4). Scrambled Sobol points shared across every bin pair and
multipole pair converge as :math:`\sim 1/N` and, being shared, leave the correlation matrix far cleaner than independent
sampling would. Defaults in :data:`DEFAULTS`.

THREE PLACES THE PUBLISHED EQUATIONS NEED CORRECTING
----------------------------------------------------
Each is used here in the corrected form, checked against the paper's source (arXiv:1908.06234, both versions); notes
Sec. "Three published equations that need correcting".

1. **The** :math:`M` **of Eqs. (B7)-(B9) carries** :math:`H^2 H'^2`, **not** :math:`H H'`: Eq. (34) defines the
   multipole with :math:`N H^2`, Eq. (36) propagates :math:`N N' H^2 H'^2`, and Eq. (49), the same ``PPP`` term in the
   main text, writes :math:`H^2 H'^2`.
2. **Eq. (A11) misses a topology**: the six labelled stars :math:`K_{1,5}`, prefactor :math:`5!`.
3. **Eq. (A9)'s multiplicities are wrong** (40 and 36 against 60 and 60).

Items 2 and 3 live in ``theory``: :func:`jaxpower.pt.make_spectrum_redshift_tracer` builds the complete tree sums, and
``paper=True`` reproduces the paper's :math:`P_6`. A tree-level connected :math:`n`-point function is a sum over
labelled trees on its :math:`n` legs, a leg's kernel order being its degree, with :math:`(n-2)!/\prod_i (d_i - 1)!`
labelled trees per degree sequence: :math:`60 + 60 + 5 = 125 = 5^3` at :math:`n = 5`,
:math:`360 + 720 + 90 + 120 + 6 = 1296 = 6^4` at :math:`n = 6`, the missing six being the stars. Eq. (23) is *not* in
error: it reads :math:`2 (2\pi)^3 \delta_D(k + k_1)/V` in both versions; a spurious :math:`1/V^2` came from this
project's own write-up. Do not re-add it.
"""

from functools import partial

import functools
import itertools
import threading

import numpy as np
import jax
from jax import numpy as jnp

from .mesh import MeshAttrs, split_particles
from .mesh2 import get_smooth2_window_bin_attrs
from .mesh3 import (BinMesh3CorrelationPoles, compute_mesh3, FKPField,
                    get_smooth3_window_bin_attrs, get_sugiyama_window_convolution_coeffs)
from .types import CovarianceMatrix, ObservableTree
from .utils import get_legendre, get_S, legendre_product, wigner_3j, wigner_9j
from .cov2 import Correlation2Spectrum, matrix_rebin


TWO_PI3 = (2. * np.pi)**3


# ======================================================================================
# geometry
# ======================================================================================

def _frame(a):
    r"""An orthonormal pair :math:`(\hat e_2, \hat e_3)` perpendicular to the unit vector ``a``.

    .. math::

        \hat e_2 = \frac{\hat r \times \hat a}{|\hat r \times \hat a|}, \qquad \hat e_3 = \hat a \times \hat e_2,

    with :math:`\hat r = \hat z` if :math:`|a_z| < 0.9` and :math:`\hat x` otherwise.

    Any frame gives the same integral -- the azimuth it references is integrated over a full period -- so the branch
    only has to be non-degenerate, not continuous. The azimuthal rule is the uniform midpoint one, which is exact for
    the band-limited azimuthal dependence these integrands have, and so is insensitive to the frame's origin.

    Parameters
    ----------
    a : array, shape (..., 3)
        Unit vectors.

    Returns
    -------
    e2, e3 : arrays, shape (..., 3)
    """
    # Reference axis: z, unless `a` is within ~25 degrees of it, then x (any non-degenerate choice integrates the same)
    reference = jnp.where(jnp.abs(a[..., 2:3]) < 0.9,
                          jnp.asarray([0., 0., 1.]), jnp.asarray([1., 0., 0.]))
    # e2 = reference x a, normalised
    e2 = jnp.cross(reference, a)
    e2 = e2 / jnp.clip(jnp.linalg.norm(e2, axis=-1), 1e-30, None)[..., None]
    # e3 = a x e2 completes the right-handed frame
    return e2, jnp.cross(a, e2)


def _bhat(ahat, x, phi):
    r"""Unit vector at cosine ``x`` from ``ahat`` and azimuth ``phi`` about it.

    .. math::

        \hat b = x\,\hat a + \sqrt{1 - x^2}\,(\cos\phi\,\hat e_2 + \sin\phi\,\hat e_3),

    with :math:`(\hat e_2, \hat e_3)` the frame of :func:`_frame`.

    Parameters
    ----------
    ahat : array, shape (..., 3)
        Reference unit vectors.
    x : array, shape (...)
        Cosine :math:`\hat a \cdot \hat b`.
    phi : array, shape (...)
        Azimuth about ``ahat``.

    Returns
    -------
    bhat : array, shape (..., 3)
    """
    e2, e3 = _frame(ahat)
    # sqrt(1 - x^2), clipped against rounding just outside [-1, 1]
    sin_angle = jnp.sqrt(jnp.clip(1. - x**2, 0., None))
    # x ahat + sqrt(1 - x^2) (cos phi e2 + sin phi e3)
    return (x[..., None] * ahat
            + sin_angle[..., None] * (jnp.cos(phi)[..., None] * e2 + jnp.sin(phi)[..., None] * e3))


def _window_interval(ka, kb, kt, dk):
    r"""The interval in :math:`x = \hat k_a \cdot \hat k_b` where :math:`|\mathbf k_a + \mathbf k_b|` falls in the
    bin ``(kt, dk)``.

    With :math:`k_c^2 = k_a^2 + k_b^2 + 2 k_a k_b x`, the top-hat :math:`|k_c - k_t| < \Delta k / 2` is

    .. math::

        x_{\rm lo} = \frac{\max(k_t - \Delta k/2, 0)^2 - k_a^2 - k_b^2}{2 k_a k_b}, \qquad
        x_{\rm hi} = \frac{(k_t + \Delta k/2)^2 - k_a^2 - k_b^2}{2 k_a k_b},

    both clipped to ``[-1, 1]``. This is the top-hat :math:`W(k, k')` of arXiv:1908.06234 Eq. (45) (notes Eq. (132)),
    solved rather than sampled: a top-hat sampled on a fixed grid converges as :math:`1/n` (module docstring,
    "Quadrature").

    Parameters
    ----------
    ka, kb : array
        Magnitudes of the two legs whose sum is the continuous (closure) leg; broadcastable.
    kt : float or array
        Centre of the bin the closure leg must fall in.
    dk : float or array
        Width of that bin.

    Returns
    -------
    lo, hi : arrays, broadcast shape of the inputs
        ``hi <= lo`` means the configuration does not contribute.
    """
    # k_c^2 = ka^2 + kb^2 + 2 ka kb x, solved for x at the two bin edges k_t -+ dk / 2 (notes Eq. (132))
    denominator = 2. * ka * kb
    lo = (jnp.maximum(kt - dk / 2., 0.)**2 - ka**2 - kb**2) / denominator
    hi = ((kt + dk / 2.)**2 - ka**2 - kb**2) / denominator
    # Restricted to the physical range of a cosine
    return jnp.clip(lo, -1., 1.), jnp.clip(hi, -1., 1.)


def _inv_nmode(ka, kb, dk, volume, count=None):
    r""":math:`1 / \tilde N_{\rm mode}(k_a, k_b)`, arXiv:1908.06234 Eq. (47) (notes Eq. (132)).

    .. math::

        \frac{1}{\tilde N_{\rm mode}(k_a, k_b)} = \frac{(2\pi)^3}{4 \pi k_a k_b \Delta k V}
        = \frac{1}{\sqrt{N_{\rm mode}(k_a) N_{\rm mode}(k_b)}}.

    Eq. (47) is exactly the geometric mean of Eq. (43)'s continuum counts, which is what lets the same expression serve
    a leg tied to a bin and a closure leg whose magnitude is continuous. Written that way it also says how to stop using
    the continuum: pass ``count``, a function giving the number of grid modes in a shell of width ``dk`` about ``k``,
    and the same geometric mean :math:`1/\sqrt{n(k_a) n(k_b)}` carries the measured count through both cases. See
    :class:`ModeCount` for why that matters.

    A shell holding no modes returns 0 rather than a division by zero: such a configuration is not measurable and
    contributes nothing, which is the discreteness effect itself.

    Parameters
    ----------
    ka, kb : array
        The two magnitudes; broadcastable.
    dk : float or array
        Shell width :math:`\Delta k`.
    volume : float
        Box volume :math:`V`.
    count : callable, default=None
        ``count(k)`` the number of grid modes in the shell of width ``dk`` about ``k`` (e.g. a :class:`ModeCount`);
        ``None`` uses the continuum count.

    Returns
    -------
    inv_nmode : array, broadcast shape of ``ka``, ``kb``
    """
    # Continuum count: (2 pi)^3 / (4 pi ka kb dk V), arXiv:1908.06234 Eq. (47)
    if count is None:
        return TWO_PI3 / (4. * np.pi * ka * kb * dk * volume)
    # Grid count: 1 / sqrt(n(ka) n(kb)), zero for a shell holding no modes
    count_a, count_b = count(ka), count(kb)
    count_product = count_a * count_b
    return jnp.where(count_product > 0., 1. / jnp.sqrt(jnp.where(count_product > 0., count_product, 1.)), 0.)


class ModeCount(object):
    r"""The number of grid modes in a shell of width :math:`\Delta k` about :math:`k`.

    arXiv:1908.06234 Eq. (43) counts modes as :math:`4 \pi k^2 \Delta k V / (2\pi)^3`, the continuum volume of the shell
    (notes Eq. (134)). A real measurement counts the grid modes that actually fall in it, and the two part company
    exactly where the paper's own comparison is worst: a bin of width :math:`\Delta k = 0.02` at :math:`k = 0.02` in a
    1.76 (Gpc/h)^3 box is 3.8 fundamentals wide, so it holds 713 modes by the continuum formula against a discrete count
    that differs by tens of per cent, and its effective wavenumber is 0.023 rather than 0.020. Measured against 600
    Gaussian box mocks, the continuum count leaves the two lowest bins 20-70% high while every other bin is within the
    mock scatter.

    The count is exact, not modelled: the grid magnitudes are sorted once and the shell population
    :math:`n(k) = \#\{\mathbf q : \max(k - \Delta k/2, 0) \le |\mathbf q| \le k + \Delta k/2\}` read off by binary
    search, then tabulated so that a traced (closure-leg) magnitude can be interpolated. Because a bin's centre plus and
    minus :math:`\Delta k / 2` *are* its edges, evaluating this at a bin centre returns that bin's own population.

    Only the modes a shell below ``kmax`` can hold are enumerated (each axis is bounded before the product), so the cost
    is proportional to the question rather than to the mesh. Above ``kmax`` the shells are densely populated and the
    continuum count is accurate to far better than a per cent, so :meth:`__call__` falls back to it. The discreteness
    correction is a low-k effect: on a 500 Mpc/h box it is worth 10-15% in the first bin and nothing above k ~ 0.09.

    Parameters
    ----------
    mattrs : MeshAttrs
        Mesh whose Fourier grid is counted (``boxsize``, ``meshsize``).
    dk : float
        Shell width :math:`\Delta k`; one instance per distinct width.
    nk : int, default=8192
        Number of points of the uniform table on ``[0, kmax + dk]``.
    kmax : float, default=None
        Largest shell centre to tabulate; ``None`` is the mesh's largest :math:`|\mathbf k|`.
    """

    def __init__(self, mattrs, dk, nk=8192, kmax=None):
        r"""See :class:`ModeCount`."""
        boxsize = np.asarray(mattrs.boxsize) * np.ones(3)
        meshsize = np.asarray(mattrs.meshsize) * np.ones(3, dtype=int)
        # Fourier wavenumbers of each axis of the mesh
        axes = [np.fft.fftfreq(int(size), d=float(length) / int(size)) * 2. * np.pi
                for size, length in zip(meshsize, boxsize)]
        self.volume = float(np.prod(boxsize))
        if kmax is None:
            kmax = float(np.sqrt(sum(np.abs(axis).max()**2 for axis in axes)))
        self.kmax = float(kmax) + float(dk)
        # Only enumerate the modes a shell below `kmax` can hold: each axis is bounded before the product, so the cost
        # is proportional to the question (a few 10^4 modes at k < 0.2) rather than to the mesh (16.7M magnitudes at
        # 256^3), and with sub-binning there is one of these objects per distinct bin width. Above `kmax` the continuum
        # count is accurate to far better than a per cent, and `__call__` falls back to it.
        bounded_axes = [axis[np.abs(axis) <= self.kmax] for axis in axes]
        knorm = np.sqrt(sum(component**2 for component in np.meshgrid(*bounded_axes, indexing='ij'))).ravel()
        knorm = knorm[knorm <= self.kmax]
        knorm.sort()
        self.knorm, self.dk = knorm, float(dk)
        # Shell population n(k) = #{q : max(k - dk/2, 0) <= |q| <= k + dk/2} on a uniform table, by binary search
        self.k = np.linspace(0., self.kmax, nk)
        lo = np.searchsorted(knorm, np.maximum(self.k - dk / 2., 0.), side='left')
        hi = np.searchsorted(knorm, self.k + dk / 2., side='right')
        self.table = (hi - lo).astype(float)
        self._k, self._table = jnp.asarray(self.k), jnp.asarray(self.table)

    def __call__(self, k):
        r"""Number of grid modes :math:`n(k)` in the shell ``[k - dk/2, k + dk/2]``, linearly interpolated in the table.

        Returns the continuum count :math:`4 \pi k^2 \Delta k V / (2\pi)^3` for ``k >= kmax - dk/2`` (the ``- dk/2`` so
        a shell that only partly reaches past the enumerated range is not read off a table missing its upper half), and
        0 for a non-finite ``k``, as for a shell holding no modes.

        Trap: degenerate quadrature configurations reach this with a non-finite magnitude -- the ``PT`` tie is where it
        happens -- and their contribution is discarded by a ``jnp.where`` further down. ``jnp.interp`` would resolve its
        index through a searchsorted whose result, for a non-finite or out-of-range input, indexes outside the table: on
        GPU an illegal memory access that aborts the process with no Python frame, blamed on whatever transfer
        synchronises next; on CPU a quiet read. The table being uniform, the index here is arithmetic and is clipped
        into range before the gather.

        Parameters
        ----------
        k : array, shape (...)
            Shell centres.

        Returns
        -------
        count : array, shape (...)
        """
        k = jnp.asarray(k)
        # A non-finite magnitude (degenerate `PT` tie configurations, discarded further down) must not reach the gather:
        # an out-of-bounds index there is an illegal memory access on GPU (see the docstring)
        finite = jnp.isfinite(k)
        # Linear interpolation in the uniform table, its index computed arithmetically and clipped into range before
        # the gather (`jnp.interp` would search, and index outside the table for a non-finite input)
        size = self._table.shape[0]
        position = jnp.where(finite, k, 0.) / self.kmax * (size - 1)
        position = jnp.clip(position, 0., size - 1.)
        index = jnp.clip(jnp.floor(position).astype(jnp.int32), 0, size - 2)
        fraction = position - index
        counted = self._table[index] * (1. - fraction) + self._table[index + 1] * fraction
        # Above the enumerated range, the continuum count 4 pi k^2 dk V / (2 pi)^3 (notes Eq. (134)); `- dk/2` so that a
        # shell only partly past the enumerated range is not read off a table missing its upper half
        out = jnp.where(k < self.kmax - self.dk / 2., counted,
                        4. * np.pi * k**2 * self.dk * self.volume / TWO_PI3)
        # Zero, as for a shell holding no modes: such a configuration is not measurable
        return jnp.where(finite, out, 0.)

    def exact(self, lo, hi):
        r"""Exact mode population and mode-weighted mean magnitude of the shell ``[lo, hi]``.

        .. math::

            n = \#\{\mathbf q : lo \le |\mathbf q| \le hi\}, \qquad
            \bar k = \frac{1}{n} \sum_{lo \le |\mathbf q| \le hi} |\mathbf q|,

        with :math:`\bar k = 0` for an empty shell. Read off the sorted grid magnitudes by binary search and a
        cumulative sum; only magnitudes up to ``kmax + dk`` were enumerated.

        Parameters
        ----------
        lo, hi : array
            Shell edges, same shape.

        Returns
        -------
        n : array of float, shape of ``lo``
        kbar : array, shape of ``lo``
        """
        # Cumulative sum of the sorted grid magnitudes, built on first use
        if getattr(self, '_cum', None) is None:
            self._cum = np.concatenate([[0.], np.cumsum(self.knorm)])
        # Range of sorted magnitudes in [lo, hi], by binary search
        start = np.searchsorted(self.knorm, np.asarray(lo), side='left')
        stop = np.searchsorted(self.knorm, np.asarray(hi), side='right')
        nmodes = (stop - start).astype(float)
        # Mode-weighted mean magnitude, 0 for an empty shell
        kbar = np.where(nmodes > 0, (self._cum[stop] - self._cum[start]) / np.where(nmodes > 0, nmodes, 1.), 0.)
        return nmodes, kbar

    def subbins(self, edges, nsub):
        r"""Split each bin radially into ``nsub`` sub-shells of equal *width*.

        Sub-shell :math:`i` of bin :math:`[e_0, e_1]` is :math:`[e_0 + i \delta, e_0 + (i + 1) \delta]`,
        :math:`\delta = (e_1 - e_0) / \mathrm{nsub}`; its weight is :math:`n_i / \sum_{i'} n_{i'}`, its magnitude the
        mode-weighted mean :math:`\bar k_i` of :meth:`exact`. Equal width rather than equal population, so that every
        sub-shell of every leg has the same :math:`\Delta k` and one mode counter serves them all; a sub-shell holding
        no modes simply gets weight zero, which is the right answer and not a special case. An empty sub-shell is placed
        at its midpoint, and a bin with no modes at all gets uniform weights ``1 / nsub``.

        Parameters
        ----------
        edges : array, shape (nbins, 2)
            Bin edges.
        nsub : int
            Number of sub-shells per bin.

        Returns
        -------
        kbar : array, shape (nbins, nsub)
            Mode-weighted mean magnitude of each sub-shell.
        weight : array, shape (nbins, nsub)
            Share of the bin's modes; sums to 1 over the last axis.
        sub_edges : array, shape (nbins, nsub, 2)
        """
        edges = np.asarray(edges)
        # Sub-shell edges: nsub sub-shells of equal width per bin
        lo = edges[:, 0][:, None] + np.arange(nsub)[None, :] * (
            (edges[:, 1] - edges[:, 0]) / nsub)[:, None]
        hi = lo + ((edges[:, 1] - edges[:, 0]) / nsub)[:, None]
        nmodes, kbar = self.exact(lo, hi)
        # Weights: each sub-shell's share of the bin's modes, uniform for a bin with no modes at all
        total = nmodes.sum(axis=-1, keepdims=True)
        weight = np.where(total > 0, nmodes / np.where(total > 0, total, 1.), 1. / nsub)
        # An empty sub-shell is placed at its midpoint
        kbar = np.where(nmodes > 0, kbar, 0.5 * (lo + hi))
        return kbar, weight, np.stack([lo, hi], axis=-1)


# ======================================================================================
# quadrature
# ======================================================================================

def quad_nodes(kinds, order, seed=0, size=None):
    r"""Nodes and weights on the angular variables named by ``kinds``.

    The integral :math:`\int \prod_d d\mu_d\, f` is approximated as :math:`\sum_n w_n f(x_n)`, each axis normalised to
    unit measure. ``kinds`` is a string, one character per axis:

    - ``'m'`` (or any other character not listed): a cosine axis, Gauss-Legendre on ``[-1, 1]``, measure ``dx / 2``;
    - ``'p'``: an azimuth, uniform midpoint on ``[0, 2 pi)``, measure ``dphi / 2 pi``;
    - ``'M'``: a cosine axis whose range is set per bin pair by a window (:func:`_window_interval`), returned on
      ``[0, 1]`` for the caller to map, with the ``dx / 2`` Jacobian left out.

    ``size`` switches to scrambled Sobol sampling with that many points, which is what the 7-dimensional :math:`P_6`
    block needs (a product grid aliases its joint-diagonal structure; module docstring, "Quadrature"); the measure is
    then uniform and the weights are ``1 / size``.

    Parameters
    ----------
    kinds : str
        One character per axis.
    order : int
        Nodes per axis of the product grid; ignored with ``size``.
    seed : int, default=0
        Sobol scrambling seed.
    size : int, default=None
        Number of Sobol points; ``None`` for the product grid.

    Returns
    -------
    nodes : array, shape (npoints, len(kinds))
        ``npoints = order**len(kinds)``, or ``size``.
    weights : array, shape (npoints,)
        Sum to 1.
    """
    if size is not None:
        # Scrambled Sobol points on the unit cube, mapped axis by axis; uniform measure, weights 1 / size
        from scipy.stats import qmc
        samples = qmc.Sobol(d=len(kinds), scramble=True, seed=seed).random(size)
        columns, weights = [], np.full(size, 1. / size)
        for axis, kind in enumerate(kinds):
            if kind == 'p':
                columns.append(2. * np.pi * samples[:, axis])
            elif kind == 'M':
                columns.append(samples[:, axis])
            else:
                columns.append(2. * samples[:, axis] - 1.)
        return np.stack(columns, axis=-1), weights
    # Product grid: one 1D rule per axis
    axes = []
    for kind in kinds:
        if kind == 'p':
            # Azimuth: uniform midpoint rule on [0, 2 pi), measure dphi / 2 pi
            step = 2. * np.pi / order
            axes.append(((np.arange(order) + 0.5) * step, np.full(order, 1. / order)))
        elif kind == 'M':
            roots, gauss_weights = np.polynomial.legendre.leggauss(order)
            axes.append((0.5 * (roots + 1.), 0.5 * gauss_weights))       # on [0, 1], sum of weights = 1
        else:
            roots, gauss_weights = np.polynomial.legendre.leggauss(order)
            axes.append((roots, 0.5 * gauss_weights))                    # dx / 2, sum of weights = 1
    # Tensor product of the nodes, and of the weights
    node_grids = np.meshgrid(*[axis[0] for axis in axes], indexing='ij')
    weight_grids = np.meshgrid(*[axis[1] for axis in axes], indexing='ij')
    weights = np.ones(node_grids[0].size)
    for weight_grid in weight_grids:
        weights = weights * weight_grid.ravel()
    return np.stack([grid.ravel() for grid in node_grids], axis=-1), weights


# ======================================================================================
# the spectra, dressed with discreteness
# ======================================================================================

def sum_over_terms(spectrum, terms):
    r""":math:`\sum_t A_t\, \mathrm{spectrum}(f_t, \mathbf k_{t,1}, \ldots)`, traced once per field tuple.

    The permutation sums of arXiv:1908.06234 Eqs. (14), (27) and (B4)-(B6) (notes Eqs. (127), (128), (148)) are the same
    spectrum evaluated on 4, 6, 9 or 18 relabelled configurations; written as a Python loop they trace one copy of the
    kernel per term, and for the 1296-tree :math:`P_6` line that is a graph XLA spends longer compiling than running.
    Stacking the configurations on a new leading axis traces one copy, and the spectra are elementwise in their leading
    axes, so this is exact.

    Field tuples are Python objects and cannot ride that stacking axis, so terms are grouped by field tuple and each
    group is stacked on its own. With one tracer there is a single group; with several, the cost grows with the number
    of distinct cross-spectra rather than with the number of terms. Terms of static zero amplitude are dropped, so a
    cross-spectrum that cannot contribute is never traced; a traced amplitude (the coincidence-order split) cannot be
    tested and is kept.

    Parameters
    ----------
    spectrum : callable
        ``spectrum(fields, *momenta)``, e.g. :meth:`Spectra.connected` or :meth:`Spectra.power`.
    terms : list of tuple
        ``(amplitude, fields, momenta)``; ``momenta`` a tuple of arrays of shape (..., 3), broadcast within a term. An
        amplitude may be a scalar or an array (a damped coincidence, ``coincidence_damping``), broadcast to the shape of
        one value.

    Returns
    -------
    total : array, shape of one spectrum value, or ``0.`` if every term was dropped
    """
    # Group the terms by field tuple, which cannot ride the stacking axis
    grouped = {}
    for amplitude, fields, momenta in terms:
        # A traced amplitude (the coincidence-order split) cannot be tested; static zeros are still dropped
        if not isinstance(amplitude, jax.core.Tracer) and amplitude == 0.:
            continue
        configurations, amplitudes = grouped.setdefault(tuple(fields), ([], []))
        configurations.append(tuple(momenta))
        amplitudes.append(amplitude)
    total = 0.
    for fields, (configurations, amplitudes) in grouped.items():
        # One evaluation per field tuple, the configurations stacked leg by leg on a new leading axis
        stacked = [jnp.stack(jnp.broadcast_arrays(*leg)) for leg in zip(*configurations)]
        values = spectrum(fields, *stacked)
        # An amplitude may be an array (a damped coincidence, `coincidence_damping`): broadcast each to a value's shape
        amplitudes = jnp.stack([jnp.broadcast_to(amplitude, jnp.shape(values)[1:]) for amplitude in amplitudes])
        total = total + (amplitudes * values).sum(axis=0)
    return total


#: The coincidence-order split of :func:`compute_spectrum3_covariance` (``coincidence_orders``): every pair-coincidence
#: amplitude is multiplied by ``scale``, and :func:`_run` evaluates its physics at all ``levels`` of that scale in one
#: pass (the connected spectra do not depend on it, so the vectorisation computes them once), caching the results by
#: call order so that the repeated assemblies read them back. Idle outside that function.
class _CoincidenceState(threading.local):
    r"""Per-thread state of the coincidence-order split of :func:`compute_spectrum3_covariance`.

    With ``coincidence_orders``, every pair-coincidence amplitude is multiplied by ``scale``
    (:meth:`Spectra.coincidence`), so a line with :math:`m` coincidences goes as :math:`\mathrm{scale}^m`, and
    :func:`_run` evaluates its physics at all ``levels`` of that scale in one pass (the connected spectra do not depend
    on it, so the vectorisation computes them once), caching the results by call order (``counter``) in ``cache`` so
    that the repeated assemblies, one per ``level``, read them back. Idle outside that function (``scale=1``,
    ``levels=None``).

    Per-thread, so that terms computed concurrently on several devices (``devices``) keep their own levels. Attributes
    are read and written as items (``state['scale']``).
    """

    def __init__(self):
        r"""Idle state: ``scale=1.``, ``levels=None``, ``level=0``, ``counter=0``, empty ``cache``."""
        self.__dict__.update(scale=1., levels=None, level=0, counter=0, cache={})

    def __getitem__(self, name):
        r"""The current thread's attribute ``name``."""
        return self.__dict__[name]

    def __setitem__(self, name, value):
        r"""Set the current thread's attribute ``name``."""
        self.__dict__[name] = value

    def update(self, **kwargs):
        r"""Set several of the current thread's attributes at once."""
        self.__dict__.update(kwargs)


_COINCIDENCE = _CoincidenceState()


class Spectra(object):
    r""":math:`P^{(N)}`, :math:`B^{(N)}`, :math:`T^{(N)}`, :math:`P_5^{(N)}` and the :math:`P_6` shot lines.

    notes Eqs. (125)-(128) and (148) (arXiv:1908.06234 Eqs. (11), (24), (14), (27), (33) with (B4)-(B6)), multitracer.
    ``theory(fields)`` returns the connected :math:`n`-point for ``n = len(fields)``, as a callable of the :math:`n - 1`
    independent wavevectors -- one for :math:`P`, whose second leg is :math:`-\mathbf k` -- or ``None`` if that order is
    not modelled. ``shotnoise`` is the coincidence amplitude :math:`s_{ab}`, :math:`1/\bar n` in a box and the measured
    :math:`N_{ab}/I_{ab}` on a survey (notes Eq. (33)), and is both what is added to :math:`P` to make :math:`P^{(N)}`
    and what every coincidence structure above is built from. A tracer whose stochasticity is not Poisson cannot be
    described by one amplitude at all, and the excess belongs in ``theory``; ``theory`` must return connected spectra
    with no stochastic terms of its own.

    **Only the pair amplitude enters.** ``shotnoise`` may be given as ``{2: sn2}``, but not with the higher weight
    moments :math:`sn_3 = V^2 \sum w^3 / (\sum w)^3` or :math:`sn_4 = V^3 \sum w^4 / (\sum w)^4`, because no term here
    is a triple or quadruple coincidence. The powers of ``sn`` look like moments and are not: they are products of
    *independent, disjoint pair* coincidences, so they stay :math:`sn_2^2` and :math:`sn_2^3` whatever the weight
    distribution. Eq. (14)'s :math:`sn^2` is two disjoint cross pairs, Eq. (B6)'s :math:`sn^3` is three of them. Any
    genuine triple would put two of its points in the same estimator, and Sugiyama's :math:`i \neq j` estimators exclude
    that -- which is why Eqs. (14) and (27) carry no :math:`sn_3` at all.

    The higher moments do enter for an FFT estimator whose bispectrum has never had its contact terms subtracted; that
    convention is not implemented here, so supplying them raises rather than being silently ignored.

    Parameters
    ----------
    theory : callable, default=None
        ``theory(fields) -> callable or None``, as above; ``None`` models nothing (shot noise only).
    shotnoise : float, dict or callable, default=0.
        Pair amplitude: a float (same-field pairs only, zero across distinct fields), ``{(a, b): value}`` (looked up in
        either order, 0 if absent), ``{2: sn2}``, or ``shotnoise(first, second)``.
    count_power_shot : bool, default=True
        Whether the constant of :math:`P^{(N)}` follows the coincidence-order scale (``coincidence_orders`` of
        :func:`compute_spectrum3_covariance`); irrelevant otherwise.
    coincidence_damping : callable, default=None
        ``coincidence_damping(first, second, kfirst, ksecond)``: the factor of a coincidence between two fields whose
        points are the same objects displaced (pre- and post-reconstruction), as a function of the two legs' momenta;
        :math:`D_\times` of notes Eq. (169).

    Raises
    ------
    ValueError
        If ``shotnoise`` is a ``{order: moment}`` dict with an order other than 2.
    """

    def __init__(self, theory=None, shotnoise=0., count_power_shot=True, coincidence_damping=None):
        r"""See :class:`Spectra`."""
        self._theory = theory if theory is not None else (lambda fields: None)
        # `coincidence_damping(first, second, kfirst, ksecond)`: the factor of a coincidence between two fields whose
        # points are the same objects displaced -- pre- and post-reconstruction -- as a function of the legs' momenta
        self._coincidence_damping = coincidence_damping
        # Whether the constant of P^(N) = P + 1/nbar follows the coincidence-order scale (see
        # `compute_spectrum3_covariance`'s `coincidence_orders`); it does not matter otherwise
        self._count_power_shot = bool(count_power_shot)
        self._cache = {}
        # A `{order: moment}` dict is the one spelling that is refused rather than used: no term
        # here is a triple or quadruple coincidence, so `{3: ..., 4: ...}` would be silently
        # dropped. A `{(a, b): value}` cross-field dict and a callable both pass through.
        if isinstance(shotnoise, dict) and shotnoise and all(
                isinstance(order, (int, np.integer)) for order in shotnoise):
            above_pairs = sorted(order for order in shotnoise if int(order) != 2)
            if above_pairs:
                raise ValueError(
                    f'shotnoise={shotnoise}: the weight moments {above_pairs} do not enter this '
                    'covariance. Every power of the shot noise here is a product of disjoint '
                    'pair coincidences, not a higher coincidence, because Sugiyama\'s i != j '
                    'estimators exclude any coincidence within an estimator. Pass the pair '
                    'amplitude alone.')
            shotnoise = float(shotnoise[2]) if 2 in shotnoise else 0.
        self._shotnoise = shotnoise

    # ---- theory, keyed by field tuple -------------------------------------------------
    def get(self, fields):
        r"""The connected ``len(fields)``-point for this field tuple, or ``None``.

        Cached, because the assembly asks for the same cross-spectrum once per term and a theory built on ``pt.py`` does
        real work -- building tables -- when it is constructed.

        Parameters
        ----------
        fields : sequence
            One field label per leg.

        Returns
        -------
        spectrum : callable or None
            Callable of the ``len(fields) - 1`` independent wavevectors, each of shape (..., 3).
        """
        fields = tuple(fields)
        if fields not in self._cache:
            self._cache[fields] = self._theory(fields)
        return self._cache[fields]

    def has(self, fields):
        r"""Whether ``theory`` models the connected ``len(fields)``-point of this field tuple."""
        return self.get(fields) is not None

    # ---- shot noise -------------------------------------------------------------------
    def coincidence(self, first, second, kfirst=None, ksecond=None, scaled=True):
        r"""The amplitude of a pair of points, one from each estimator, landing on top of one another.

        .. math::

            c_{ab}(\mathbf k_a, \mathbf k_b) = s_{ab}\, D_{ab}(\mathbf k_a, \mathbf k_b)\, \sigma,

        with :math:`s_{ab}` from ``shotnoise`` (:math:`\delta_{ab}/\bar n` in a box, notes Eqs. (25), (33)),
        :math:`D_{ab}` the ``coincidence_damping`` (1 if not given; :math:`D_\times` of notes Eq. (169)) and
        :math:`\sigma` the coincidence-order scale (1 outside the split).

        This is both the constant added to :math:`P_{ab}` to make :math:`P^{(N)}_{ab}` and what every coincidence
        structure in :math:`B^{(N)}`, :math:`T^{(N)}`, :math:`P_5^{(N)}` and the :math:`P_6` shot lines is built from.
        It is zero across distinct tracers: two points of different types are never the same point. Two fields of the
        same objects displaced (pre- and post-recon) do coincide, and ``coincidence_damping`` then gives the factor of
        the displacement between the two copies, from the momenta ``kfirst``, ``ksecond`` of the two legs. Under the
        coincidence-order split a line with :math:`m` coincidences goes as :math:`\sigma^m`. A static zero (distinct
        tracers) is returned unchanged, so that :func:`sum_over_terms` can still drop it.

        Parameters
        ----------
        first, second : hashable
            Field labels of the two points.
        kfirst, ksecond : array, shape (..., 3), default=None
            Momenta of the two legs, used only by ``coincidence_damping``.
        scaled : bool, default=True
            Whether to apply the coincidence-order scale :math:`\sigma`.

        Returns
        -------
        amplitude : float, or array of shape (...) when damped
        """
        # The pair amplitude s_ab: callable, {(a, b): value} in either order, or a float on same-field pairs only
        shotnoise = self._shotnoise
        if callable(shotnoise):
            value = shotnoise(first, second)
        elif isinstance(shotnoise, dict):
            value = shotnoise.get((first, second), shotnoise.get((second, first), 0.))
        else:
            value = shotnoise if first == second else 0.
        # A static zero (distinct tracers) stays a static zero, so that `sum_over_terms` can still drop it
        if _static_zero(value):
            return value
        # Damping D_ab of the displacement between two copies of the same objects (notes Eq. (169))
        if self._coincidence_damping is not None and kfirst is not None:
            value = value * self._coincidence_damping(first, second, kfirst, ksecond)
        if not scaled:
            return value
        # Scaled for the coincidence-order split (1 otherwise): a line with m coincidences goes as scale^m
        return value * _COINCIDENCE['scale']

    # ---- the connected spectra, on the n - 1 independent momenta (see `power`) ----------
    def power(self, fields, k):
        r"""The connected power spectrum :math:`P_{ab}(\mathbf k)`, its second leg at :math:`-\mathbf k`.

        ``fields`` names one tracer per leg and is as long as the configuration; the momenta are the ``n - 1``
        *independent* ones, the convention ``pt.py`` uses throughout. A connected :math:`n`-point lives on
        :math:`\sum_i \mathbf k_i = 0`, so the closing leg is not an independent argument, and passing it invites the
        caller's idea of it to disagree with the callee's.

        An order the theory does not model gives a zero of the configuration's shape rather than a bare ``0.``, which
        would propagate as a rank-0 array and fail to broadcast against the node and bin axes in :func:`_run`.

        Parameters
        ----------
        fields : tuple
            ``(a, b)``.
        k : array, shape (..., 3)

        Returns
        -------
        power : array, shape (...)
        """
        spectrum = self.get(fields)
        # An unmodelled order gives a zero of the configuration's shape, not a bare 0.
        return spectrum(k) if spectrum is not None else jnp.zeros_like(jnp.asarray(k)[..., 0])

    def connected(self, fields, *momenta):
        r"""The connected ``len(fields)``-point on ``len(fields) - 1`` independent momenta.

        The closing leg is :math:`-\sum_i \mathbf k_i` and is not passed (see :meth:`power`). An order the theory does
        not model gives a zero of the configuration's shape, not a bare ``0.``.

        Parameters
        ----------
        fields : tuple
            One field label per leg.
        *momenta : arrays, shape (..., 3)
            The first ``len(fields) - 1`` legs.

        Returns
        -------
        value : array, shape (...)
        """
        spectrum = self.get(fields)
        # An unmodelled order gives a zero of the configuration's shape, not a bare 0.
        if spectrum is None:
            return jnp.zeros_like(jnp.asarray(momenta[0])[..., 0])
        return spectrum(*momenta)

    # ---- Eq. (11) --------------------------------------------------------------------
    def power_shot(self, fields, k):
        r""":math:`P^{(N)}_{ab}(\mathbf k) = P_{ab}(\mathbf k) + c_{ab}(\mathbf k, -\mathbf k)`.

        notes Eqs. (125), (33); arXiv:1908.06234 Eq. (11). In a box :math:`c_{ab} = \delta_{ab}/\bar n`.

        Only ever a factor of a product (PP, PB, PPP, PT); the coincidences of the higher spectra are built on the plain
        :meth:`power`. With ``count_power_shot=False`` its constant stays at the nominal amplitude under the
        coincidence-order split, so that the orders count the coincidences of B, T, P5, P6 alone.

        Parameters
        ----------
        fields : tuple
            ``(a, b)``.
        k : array, shape (..., 3)

        Returns
        -------
        power : array, shape (...)
        """
        # P^(N)_ab = P_ab + c_ab (notes Eq. (125))
        return self.power(fields, k) + self.coincidence(*fields, k, -k, scaled=self._count_power_shot)

    def power_shot_parts(self, fields, k):
        r""":meth:`power_shot` as ``[(None, P), ((0, 1), constant)]``: each piece with the pair of legs it merges.

        The coincidence piece is left out where it is a static zero (distinct tracers). The pieces sum to
        :meth:`power_shot`; with ``shot_windows`` each takes the window of its own points (notes Sec. "Shot-noise
        windows in cov3").

        Parameters
        ----------
        fields : tuple
            ``(a, b)``.
        k : array, shape (..., 3)

        Returns
        -------
        parts : list of (merge, value)
            ``merge`` is ``None`` for the clustering piece, ``(0, 1)`` for the coincidence; ``value`` of shape (...).
        """
        # Clustering piece, no merge
        parts = [(None, self.power(fields, k))]
        # Coincidence piece, merging legs 0 and 1, unless it is a static zero
        constant = self.coincidence(*fields, k, -k, scaled=self._count_power_shot)
        if not _static_zero(constant):
            parts.append(((0, 1), constant * jnp.ones_like(parts[0][1])))
        return parts

    def bispectrum_shot_parts(self, fields, k1, k2, k3):
        r""":meth:`bispectrum_shot` as ``[(None, B), ((0, 1), ...), ((0, 2), ...)]``, each with the legs it merges.

        The pieces are :math:`B_{abc}`, :math:`c_{ab} P_{ac}(\mathbf k_3)` and :math:`c_{ac} P_{ab}(\mathbf k_2)`; a
        coincidence piece is left out where its amplitude is a static zero. They sum to :meth:`bispectrum_shot`; with
        ``shot_windows`` each takes the window of its own points (notes Sec. "Shot-noise windows in cov3").

        Parameters
        ----------
        fields : tuple
            ``(a, b, c)``, leg 1 the tied one.
        k1, k2, k3 : arrays, shape (..., 3)
            The triangle, :math:`\mathbf k_1 + \mathbf k_2 + \mathbf k_3 = 0`.

        Returns
        -------
        parts : list of (merge, value)
            ``value`` of shape (...).
        """
        a, b, c = fields
        # Connected B, no merge
        parts = [(None, self.connected(fields, k1, k2))]
        # The two cross coincidences (1, 2) and (1, 3), each leaving a power spectrum on the merged point and free leg
        for merge, amplitude, power_fields, k in (((0, 1), self.coincidence(a, b, k1, k2), (a, c), k3),
                                                  ((0, 2), self.coincidence(a, c, k1, k3), (a, b), k2)):
            if not _static_zero(amplitude):
                parts.append((merge, amplitude * self.power(power_fields, k)))
        return parts

    # ---- Eq. (24) --------------------------------------------------------------------
    def bispectrum_shot(self, fields, k1, k2, k3):
        r""":math:`B^{(N)}_{abc}(\mathbf k_1, \mathbf k_2, \mathbf k_3)`, notes Eq. (126) (arXiv:1908.06234 Eq. (24)).

        .. math::

            B^{(N)}_{abc} = B_{abc}(\mathbf k_1, \mathbf k_2, \mathbf k_3)
            + c_{ab}(\mathbf k_1, \mathbf k_2)\, P_{ac}(\mathbf k_3) + c_{ac}(\mathbf k_1, \mathbf k_3)\, P_{ab}(\mathbf
            k_2).

        Leg 1 is the one tied to whatever the bispectrum is paired with, and the two surviving coincidences are the
        *cross* pairs (1, 2) and (1, 3): Sugiyama's :math:`i \neq j` estimators exclude the within-estimator pair (2,
        3), which is why the familiar bispectrum shot noise -- all three pairs plus a constant -- never appears here.
        When points 1 and 2 coincide the surviving two-point runs between the merged point and leg 3, so it carries
        fields ``(a, c)`` and momentum ``k3``.

        Parameters
        ----------
        fields : tuple
            ``(a, b, c)``.
        k1, k2, k3 : arrays, shape (..., 3)
            The triangle, :math:`\mathbf k_1 + \mathbf k_2 + \mathbf k_3 = 0`; the connected :math:`B` receives ``k1``,
            ``k2`` only.

        Returns
        -------
        bispectrum : array, shape (...)
        """
        a, b, c = fields
        # B_abc + c_ab P_ac(k3) + c_ac P_ab(k2), notes Eq. (126)
        return (self.connected(fields, k1, k2)
                + self.coincidence(a, b, k1, k2) * self.power((a, c), k3)
                + self.coincidence(a, c, k1, k3) * self.power((a, b), k2))

    # ---- Eq. (14) --------------------------------------------------------------------
    def trispectrum_shot(self, fields, k1, k2, k1p, k2p):
        r""":math:`T^{(N)}` with ``(k1, k2)`` one estimator's pair and ``(k1p, k2p)`` the other's.

        notes Eq. (127) (arXiv:1908.06234 Eq. (14)), with fields ``(a, b, c, d)`` on ``(k1, k2, k1p, k2p)``:

        .. math::

            T^{(N)}_{abcd} ={}& T_{abcd}(\mathbf k_1, \mathbf k_2, \mathbf k'_1, \mathbf k'_2)
            + c_{ac} B_{abd}(\mathbf k_1 + \mathbf k'_1, \mathbf k_2, \mathbf k'_2)
            + c_{ad} B_{abc}(\mathbf k_1 + \mathbf k'_2, \mathbf k_2, \mathbf k'_1) \\
            &+ c_{bc} B_{bad}(\mathbf k_2 + \mathbf k'_1, \mathbf k_1, \mathbf k'_2)
            + c_{bd} B_{bac}(\mathbf k_2 + \mathbf k'_2, \mathbf k_1, \mathbf k'_1)
            + c_{ac} c_{bd} P_{ab}(\mathbf k_1 + \mathbf k'_1) + c_{ad} c_{bc} P_{ab}(\mathbf k_1 + \mathbf k'_2).

        Only cross coincidences survive, giving the four single-cross-pair :math:`B` terms and the two double-cross-pair
        :math:`P` terms. The latter carry :math:`sn^2` because they are *two disjoint pairs*, not a triple coincidence
        -- any triple would contain a within-estimator pair. The other two pair sums are minus the ones written, and
        ``P``, ``B`` are even, so the paper's "2 P" is the whole of that line.

        Each :math:`B` line is the set-partition form of notes Eq. (34): the merged point carries the sum of the two
        coinciding legs' momenta, the other two points keep their own. The paper writes its Eq. (14) for the
        ``Cov[P, P]`` configuration :math:`\mathbf k_2 = -\mathbf k_1`, :math:`\mathbf k'_2 = -\mathbf k'_1`, on the
        triangles :math:`(-\mathbf k_1 - \mathbf k'_1, \mathbf k_1, \mathbf k'_1)`, which are the same up to parity
        there only. ``PT`` evaluates :math:`T^{(N)}` on general legs, where the paper's triangles pair each coincidence
        with its complementary pair's triangle: the four lines then hold the right triangles permuted, so a single
        tracer with momentum-independent coincidences got the right sum, while several tracers, or pre- and
        post-reconstruction fields with ``coincidence_damping``, got field labels and amplitudes on the wrong triangles
        (fixed 2026-11-22; ``tests/test_cov3.py::test_trispectrum_shot_partitions``).

        Parameters
        ----------
        fields : tuple
            ``(a, b, c, d)``.
        k1, k2, k1p, k2p : arrays, shape (..., 3)
            The four legs, summing to zero; the connected :math:`T` receives the first three.

        Returns
        -------
        trispectrum : array, shape (...)
        """
        a, b, c, d = fields
        total = self.connected(fields, k1, k2, k1p)
        # One cross pair coincides; the merged point plus the two free legs make a bispectrum.
        total = total + sum_over_terms(self.connected, [
            (self.coincidence(a, c, k1, k1p), (a, b, d), (k1 + k1p, k2)),
            (self.coincidence(a, d, k1, k2p), (a, b, c), (k1 + k2p, k2)),
            (self.coincidence(b, c, k2, k1p), (b, a, d), (k2 + k1p, k1)),
            (self.coincidence(b, d, k2, k2p), (b, a, c), (k2 + k2p, k1))])
        # Two disjoint cross pairs coincide; one power spectrum is left.
        total = total + sum_over_terms(self.power, [
            (self.coincidence(a, c, k1, k1p) * self.coincidence(b, d, k2, k2p), (a, b), (k1 + k1p,)),
            (self.coincidence(a, d, k1, k2p) * self.coincidence(b, c, k2, k1p), (a, b), (k1 + k2p,))])
        return total

    def trispectrum_shot_parts(self, fields, k1, k2, k1p, k2p):
        r""":meth:`trispectrum_shot` as ``[(merges, value)]``, ``merges`` the tuple of leg pairs each line merges.

        Legs ``(0, 1)`` are one estimator's pair and ``(2, 3)`` the other's, as in :meth:`trispectrum_shot`; the lines
        are the connected :math:`T` (``merges = ()``), its four single cross pairs ``((0, 2),)``, ``((0, 3),)``,
        ``((1, 2),)``, ``((1, 3),)`` and two double ones ``((0, 2), (1, 3))``, ``((0, 3), (1, 2))``, static zeros
        dropped. They sum to :meth:`trispectrum_shot`; with ``shot_windows`` each takes the window of its own points
        (notes Sec. "Shot-noise windows in cov3").

        Parameters
        ----------
        fields : tuple
            ``(a, b, c, d)``.
        k1, k2, k1p, k2p : arrays, shape (..., 3)

        Returns
        -------
        parts : list of (merges, value)
            ``value`` of shape (...).
        """
        a, b, c, d = fields
        # Connected T, no merge
        parts = [((), self.connected(fields, k1, k2, k1p))]
        # One cross pair coincides: a bispectrum on the merged point and the two free legs
        singles = (((0, 2), self.coincidence(a, c, k1, k1p), (a, b, d), (k1 + k1p, k2)),
                   ((0, 3), self.coincidence(a, d, k1, k2p), (a, b, c), (k1 + k2p, k2)),
                   ((1, 2), self.coincidence(b, c, k2, k1p), (b, a, d), (k2 + k1p, k1)),
                   ((1, 3), self.coincidence(b, d, k2, k2p), (b, a, c), (k2 + k2p, k1)))
        for pair, amplitude, bispectrum_fields, momenta in singles:
            if not _static_zero(amplitude):
                parts.append(((pair,), amplitude * self.connected(bispectrum_fields, *momenta)))
        # Two disjoint cross pairs coincide: one power spectrum is left
        doubles = ((((0, 2), (1, 3)), self.coincidence(a, c, k1, k1p) * self.coincidence(b, d, k2, k2p), k1 + k1p),
                   (((0, 3), (1, 2)), self.coincidence(a, d, k1, k2p) * self.coincidence(b, c, k2, k1p), k1 + k2p))
        for pairs, amplitude, k in doubles:
            if not _static_zero(amplitude):
                parts.append((pairs, amplitude * self.power((a, b), k)))
        return parts

    # ---- Eq. (27) --------------------------------------------------------------------
    def five_point_shot(self, fields, k, k1, k2, k3):
        r""":math:`P_5^{(N)}(\mathbf k, -\mathbf k, \mathbf k_1, \mathbf k_2, \mathbf k_3)` with
        :math:`\mathbf k_1 + \mathbf k_2 + \mathbf k_3 = 0`.

        notes Eq. (128) (arXiv:1908.06234 Eq. (27)), entering :math:`\mathrm{Cov}^{P_5}`, notes Eq. (51). With fields
        ``(a, b)`` on :math:`(\mathbf k, -\mathbf k)` and ``(c_1, c_2, c_3)`` on the triangle, :math:`\{i, j, l\}` a
        permutation of the triangle's legs:

        .. math::

            P_5^{(N)} ={}& P_5 + \sum_{(f, \pm) \in \{(a, +), (b, -)\}} \sum_i c_{f c_i}(\pm\mathbf k, \mathbf k_i)\,
            T(\pm\mathbf k + \mathbf k_i, \mp\mathbf k, \mathbf k_j, \mathbf k_l) \\
            &+ \sum_{i < j} \sum_\pm c_{a c_i}(\pm\mathbf k, \mathbf k_i)\, c_{b c_j}(\mp\mathbf k, \mathbf k_j)\,
            B(\mathbf k_i \pm \mathbf k, \mathbf k_j \mp \mathbf k, \mathbf k_l),

        with the roles of ``a``, ``b`` swapped together with the sign in the second line (six :math:`T` and six
        :math:`B` lines). Tying one power spectrum leg to a bispectrum leg merges the two momenta and leaves a
        trispectrum on the merged point, the free power spectrum leg and the two untied bispectrum legs; tying both to
        different bispectrum legs leaves a bispectrum on the two merged points and the untied leg.

        Parameters
        ----------
        fields : tuple
            The power spectrum's pair first, then the bispectrum's triangle: ``(a, b, c1, c2, c3)``.
        k : array, shape (..., 3)
        k1, k2, k3 : arrays, shape (..., 3)
            The triangle; the connected :math:`P_5` receives ``k, -k, k1, k2``.

        Returns
        -------
        value : array, shape (...)
        """
        pair, triangle = fields[:2], fields[2:]
        legs = (k1, k2, k3)
        # Connected P5 on (k, -k, k1, k2)
        total = self.connected(fields, k, -k, k1, k2)

        # One cross pair. `tied` indexes the power spectrum leg, `other` the bispectrum leg; the
        # trispectrum runs over the merged point, the free power spectrum leg and the two
        # untied bispectrum legs.
        terms = []
        for tied, sign in enumerate((1., -1.)):
            for other in range(3):
                free = [index for index in range(3) if index != other]
                terms.append((self.coincidence(pair[tied], triangle[other], sign * k, legs[other]),
                              (pair[tied], pair[1 - tied], triangle[free[0]], triangle[free[1]]),
                              (sign * k + legs[other], -sign * k, legs[free[0]])))
        total = total + sum_over_terms(self.connected, terms)

        # Two disjoint cross pairs, one per power spectrum leg: a bispectrum is left, on the two
        # merged points and the untied bispectrum leg.
        terms = []
        for first, second in ((0, 1), (0, 2), (1, 2)):
            for tied, sign in enumerate((1., -1.)):
                amplitude = (self.coincidence(pair[tied], triangle[first], sign * k, legs[first])
                             * self.coincidence(pair[1 - tied], triangle[second], -sign * k, legs[second]))
                terms.append((amplitude,
                              (triangle[first], triangle[second], triangle[3 - first - second]),
                              (sign * k + legs[first], legs[second] - sign * k)))
        return total + sum_over_terms(self.connected, terms)

    # ---- Eq. (33) with Eqs. (B4)-(B6) ------------------------------------------------
    def six_point_shot(self, fields, unprimed, primed):
        r""":math:`P_6^{(N)}` on the two triangles ``unprimed`` and ``primed``.

        notes Eq. (148) (arXiv:1908.06234 Eq. (33), written out in Eqs. (B4)-(B6)):

        .. math::

            P_6^{(N)} ={}& P_6(\mathbf k_1, \mathbf k_2, \mathbf k_3, \mathbf k'_1, \mathbf k'_2, \mathbf k'_3)
            + \sum_{i, j} c_{ij}\, P_5(\mathbf k_i + \mathbf k'_j, \ldots) \\
            &+ \sum_{i < i',\, j \neq j'} c_{ij} c_{i'j'}\, T(\mathbf k_i + \mathbf k'_j, \mathbf k_{i'} + \mathbf
            k'_{j'},
            \ldots)
            + \sum_{\sigma \in S_3} c_{1\sigma(1)} c_{2\sigma(2)} c_{3\sigma(3)}\,
            B(\mathbf k_1 + \mathbf k'_{\sigma(1)}, \mathbf k_2 + \mathbf k'_{\sigma(2)}, \ldots),

        with :math:`c_{ij} = c_{f_i f'_j}(\mathbf k_i, \mathbf k'_j)` and the dots the untied legs: 9, 18 and 6 terms.
        Only cross ties between the two triangles survive, one, two or three at a time, leaving a five-point, a
        trispectrum and a bispectrum respectively.

        Parameters
        ----------
        fields : tuple
            The unprimed triangle's three labels first, then the primed one's.
        unprimed, primed : sequences of 3 arrays, shape (..., 3)
            Each a closed triangle; the connected :math:`P_6` receives the three unprimed legs and ``primed[0]``,
            ``primed[1]``.

        Returns
        -------
        value : array, shape (...)
        """
        left, right = fields[:3], fields[3:]
        # Connected P6 on the three unprimed legs and the first two primed ones
        total = self.connected(fields, *unprimed, primed[0], primed[1])

        # Eq. (B4), 9 terms: one cross tie.
        terms = []
        for i in range(3):
            for j in range(3):
                free_left = [index for index in range(3) if index != i]
                free_right = [index for index in range(3) if index != j]
                terms.append((self.coincidence(left[i], right[j], unprimed[i], primed[j]),
                              (left[i], left[free_left[0]], left[free_left[1]],
                               right[free_right[0]], right[free_right[1]]),
                              (unprimed[i] + primed[j], unprimed[free_left[0]],
                               unprimed[free_left[1]], primed[free_right[0]])))
        total = total + sum_over_terms(self.connected, terms)

        # Eq. (B5), 18 terms: two cross ties, leaving one free leg on each side.
        terms = []
        for i, i2 in ((0, 1), (0, 2), (1, 2)):
            for j in range(3):
                for j2 in range(3):
                    if j2 == j:
                        continue
                    amplitude = (self.coincidence(left[i], right[j], unprimed[i], primed[j])
                                 * self.coincidence(left[i2], right[j2], unprimed[i2], primed[j2]))
                    terms.append((amplitude,
                                  (left[i], left[i2], left[3 - i - i2], right[3 - j - j2]),
                                  (unprimed[i] + primed[j], unprimed[i2] + primed[j2],
                                   unprimed[3 - i - i2])))
        total = total + sum_over_terms(self.connected, terms)

        # Eq. (B6), 6 terms: all three legs tied, leaving a bispectrum on the merged points.
        terms = []
        for j in range(3):
            for j2 in range(3):
                if j2 == j:
                    continue
                amplitude = (self.coincidence(left[0], right[j], unprimed[0], primed[j])
                             * self.coincidence(left[1], right[j2], unprimed[1], primed[j2])
                             * self.coincidence(left[2], right[3 - j - j2], unprimed[2], primed[3 - j - j2]))
                terms.append((amplitude, left,
                              (unprimed[0] + primed[j], unprimed[1] + primed[j2])))
        return total + sum_over_terms(self.connected, terms)


# ======================================================================================
# multipole weights
# ======================================================================================

def _NH2(ells):
    r"""Bispectrum multipole prefactor :math:`N_{\ell_1\ell_2L} H^2_{\ell_1\ell_2L}`.

    .. math::

        N_{\ell_1\ell_2L} H^2_{\ell_1\ell_2L} = (2\ell_1 + 1)(2\ell_2 + 1)(2L + 1)
        \begin{pmatrix} \ell_1 & \ell_2 & L \\ 0 & 0 & 0 \end{pmatrix}^2,

    notes Eq. (129) (arXiv:1908.06234 Eq. (34)). :math:`H^2`, not :math:`H`: the :math:`M` of the paper's Eqs. (B7)-(B9)
    must carry :math:`H^2 H'^2` (notes Sec. "Three published equations that need correcting", item 1).

    Parameters
    ----------
    ells : tuple
        ``(ell1, ell2, L)``.

    Returns
    -------
    prefactor : float
    """
    ell1, ell2, L = ells
    # (2 ell1 + 1)(2 ell2 + 1)(2 L + 1) (ell1 ell2 L; 0 0 0)^2, notes Eq. (129)
    return (2 * ell1 + 1) * (2 * ell2 + 1) * (2 * L + 1) * wigner_3j(ell1, ell2, L, 0, 0, 0)**2


def _dirhat(mu, phi):
    r"""Unit vector from its line-of-sight cosine and azimuth, :math:`(\sqrt{1-\mu^2}\cos\phi,
    \sqrt{1-\mu^2}\sin\phi, \mu)`.

    Parameters
    ----------
    mu, phi : arrays, shape (...)

    Returns
    -------
    khat : array, shape (..., 3)
    """
    # sin(theta) = sqrt(1 - mu^2), clipped against rounding just outside [-1, 1]
    sin_theta = jnp.sqrt(jnp.clip(1. - mu**2, 0., None))
    return jnp.stack([sin_theta * jnp.cos(phi), sin_theta * jnp.sin(phi), mu], axis=-1)


# ======================================================================================
# drivers
# ======================================================================================

def _run(term_fn, nodes, weights, batch_size, shape, ells_u, ells_p, kind_u, kind_p):
    r"""Integrate one term over the angular nodes, for every multipole pair at once.

    .. math::

        C_{ij} = \sum_n w_n\, \mathcal N_i\, \Pi_i(\hat{\mathbf u}_n)\, \mathcal N'_j\, \Pi'_j(\hat{\mathbf p}_n)\,
        V(x_n),

    with, for a power spectrum (kind 2), :math:`\mathcal N = 2\ell + 1` and
    :math:`\Pi = \mathcal L_\ell(\hat{\mathbf k} \cdot \hat{\mathbf z})`, and for a bispectrum (kind 3),
    :math:`\mathcal N = N_{\ell_1\ell_2L} H^2_{\ell_1\ell_2L}` and
    :math:`\Pi = S_{\ell_1\ell_2L}(\hat{\mathbf k}_1, \hat{\mathbf k}_2, \hat{\mathbf z})`: the projection of notes Eq.
    (131) (arXiv:1908.06234 Eq. (36)), with notes Eqs. (129), (130) and, for the power spectrum, notes Eqs. (40), (42).

    ``term_fn(node)`` returns ``(value, *hats)``: the physics :math:`V`, which does not depend on the multipoles, and
    the unit vectors the projection bases need -- one for a power spectrum (:math:`\hat k`), two for a bispectrum
    (:math:`\hat k_1, \hat k_2`), row observable first. Evaluating the physics once and contracting it against every
    multipole pair is what makes the expensive blocks affordable: the 1296-tree :math:`P_6` is paid once for all ten
    pairs of ``(B000, B202, B110, B220)``.

    Under the coincidence-order split (:class:`_CoincidenceState` with ``levels``), every level is computed in one pass
    on the first assembly, cached by call order, and read back on the others; the current ``level`` is returned.

    Parameters
    ----------
    term_fn : callable
        ``term_fn(node) -> (value, *hats)``, ``node`` of shape (d,), ``value`` of shape ``shape`` (or broadcastable),
        each hat of shape (..., 3); vectorised with :func:`jax.vmap`.
    nodes : array, shape (nnodes, d)
    weights : array, shape (nnodes,)
    batch_size : int or None
        Nodes per compiled call; ``None`` for all at once.
    shape : tuple
        Shape of the bin axes of the result.
    ells_u, ells_p : lists
        Multipoles of the row and column observables: ``ell`` for a power spectrum, ``(ell1, ell2, L)`` for a
        bispectrum.
    kind_u, kind_p : int
        2 for a power spectrum, 3 for a bispectrum.

    Returns
    -------
    out : list of lists of arrays
        ``out[i][j]`` of shape ``shape``, for ``ells_u[i]`` and ``ells_p[j]``.
    """
    if _COINCIDENCE['levels'] is not None:
        # Coincidence-order split: every level in one pass on the first assembly, read back on the others
        key = _COINCIDENCE['counter']
        _COINCIDENCE['counter'] += 1
        if key not in _COINCIDENCE['cache']:
            _COINCIDENCE['cache'][key] = _run_levels(term_fn, nodes, weights, batch_size, shape,
                                                     ells_u, ells_p, kind_u, kind_p, _COINCIDENCE['levels'])
        return _COINCIDENCE['cache'][key][_COINCIDENCE['level']]
    # Single evaluation at the current coincidence scale
    return _run_levels(term_fn, nodes, weights, batch_size, shape, ells_u, ells_p, kind_u, kind_p, None)


def _run_shot(term_fn, nodes, weights, batch_size, shape, ells_u, ells_p, kind_u, kind_p, rho):
    r""":func:`_run`, with the lines carrying :math:`m` coincidences weighted by :math:`\rho_m` (``rho=None``:
    :func:`_run`).

    Every coincidence carries the coincidence scale :math:`s`, so the integrand is a polynomial
    :math:`I(s) = \sum_{m=0}^{3} c_m s^m`. It is evaluated at :math:`s = 0, \ldots, 3` in one pass, the :math:`c_m` read
    off the Vandermonde system :math:`I(s_\lambda) = \sum_m s_\lambda^m c_m`, and the result is

    .. math::

        \sum_m \rho_m\, c_m\, s_*^m,

    :math:`s_*` the coincidence-order split's current scale (1 outside it). This is how the purely connected blocks (T,
    P5, P6) take their shot windows: :math:`\rho_m = \int \tilde S^m W^{n - 2m} / \int W^n`
    (:meth:`SurveyGeometry.shot_ratios`; notes Sec. "Shot-noise windows in cov3"). Under the split the per-order
    integrals are computed once and cached by call order, as in :func:`_run`.

    Parameters
    ----------
    term_fn, nodes, weights, batch_size, shape, ells_u, ells_p, kind_u, kind_p
        As in :func:`_run`.
    rho : sequence of float or None
        :math:`\rho_m` for :math:`m = 0, 1, \ldots`; orders not given are weighted by 1.

    Returns
    -------
    out : list of lists of arrays
        ``out[i][j]`` of shape ``shape``.
    """
    if rho is None:
        return _run(term_fn, nodes, weights, batch_size, shape, ells_u, ells_p, kind_u, kind_p)
    # The integrand is a cubic in the coincidence scale s: evaluated at s = 0..3, orders not given in rho weighted by 1
    scales = np.arange(4.)
    rho = np.concatenate([np.asarray(rho, dtype='f8'), np.ones(4 - len(rho))])
    # Inverse Vandermonde matrix: integrals at scales 0..3 -> per-order coefficients c_m
    inverse_vandermonde = np.linalg.solve(np.vander(scales, 4, increasing=True), np.eye(4))

    def orders():
        # Per-order integrals c_m, out[m][i][j]
        integrals = _run_levels(term_fn, nodes, weights, batch_size, shape, ells_u, ells_p, kind_u, kind_p,
                                list(scales))
        return [[[sum(inverse_vandermonde[m, level] * integrals[level][i][j] for level in range(4))
                  for j in range(len(ells_p))] for i in range(len(ells_u))] for m in range(4)]

    if _COINCIDENCE['levels'] is not None:
        # Coincidence-order split in progress: the per-order integrals once (cached by call order, as `_run` does),
        # weighted by rho_m and evaluated at the split's current scale s, sum_m rho_m c_m s^m
        key = ('shot', _COINCIDENCE['counter'])
        _COINCIDENCE['counter'] += 1
        if key not in _COINCIDENCE['cache']:
            _COINCIDENCE['cache'][key] = orders()
        coefficients, scale = _COINCIDENCE['cache'][key], _COINCIDENCE['scale']
    else:
        coefficients, scale = orders(), 1.
    # sum_m rho_m c_m s^m
    return [[sum(rho[m] * scale**m * coefficients[m][i][j] for m in range(4)) for j in range(len(ells_p))]
            for i in range(len(ells_u))]


def _run_levels(term_fn, nodes, weights, batch_size, shape, ells_u, ells_p, kind_u, kind_p, levels):
    r""":func:`_run`'s integral; with ``levels``, at every coincidence scale of ``levels`` at once, as a list over them.

    .. math::

        C_{ij}(s) = \sum_n w_n\, \mathcal N_i \Pi_i\, \mathcal N'_j \Pi'_j\, V_s(x_n),

    the projection of :func:`_run` (notes Eq. (131)), accumulated over batches of ``batch_size`` nodes. The node
    function is vectorised over the scale :math:`s` inside the same compiled call; operations that do not depend on it
    (the connected spectra, the geometry) are not batched by :func:`jax.vmap`, so they are paid once. The unit vectors
    do not depend on the scale, and the first level's are used.

    Parameters
    ----------
    term_fn, nodes, weights, batch_size, shape, ells_u, ells_p, kind_u, kind_p
        As in :func:`_run`.
    levels : sequence of float or None
        Coincidence scales; ``None`` for a single evaluation at the current scale.

    Returns
    -------
    out : list of lists of arrays, or a list of those over ``levels``
        ``out[i][j]`` (``out[level][i][j]``) of shape ``shape``.
    """
    nells_rows, nells_columns = len(ells_u), len(ells_p)
    # Projection bases Pi: Legendre L_ell(mu) for a power spectrum, S_{ell1 ell2 L} (notes Eq. (130)) for a bispectrum
    projections_rows = [get_legendre(ell) if kind_u == 2 else get_S(tuple(ell), z3=True) for ell in ells_u]
    projections_columns = [get_legendre(ell) if kind_p == 2 else get_S(tuple(ell), z3=True) for ell in ells_p]
    # Prefactors N: 2 ell + 1 for a power spectrum, N H^2 (notes Eq. (129)) for a bispectrum
    prefactors_rows = [(2 * ell + 1) if kind_u == 2 else _NH2(ell) for ell in ells_u]
    prefactors_columns = [(2 * ell + 1) if kind_p == 2 else _NH2(ell) for ell in ells_p]
    nodes, weights = np.asarray(nodes), np.asarray(weights)
    nnodes = len(weights)
    nodes_per_batch = nnodes if batch_size is None else min(batch_size, nnodes)
    nlevels = 1 if levels is None else len(levels)
    outs = [[[jnp.zeros(shape) for _ in range(nells_columns)] for _ in range(nells_rows)] for _ in range(nlevels)]
    # Number of unit vectors the row projection consumes: k for a power spectrum, (k1, k2) for a bispectrum
    nhats_rows = 1 if kind_u == 2 else 2

    if levels is None:
        @jax.jit
        def evaluate_batch(batch_nodes):
            # The physics V and the unit vectors at every node; a leading level axis of length 1 on V
            evaluated = jax.vmap(term_fn)(batch_nodes)
            return (evaluated[0][None],) + tuple(evaluated[1:])
    else:
        scales = jnp.asarray(levels, dtype='f8')

        def evaluate_at_scale(scale, batch_nodes):
            # The physics at coincidence scale `scale`, restoring the current one afterwards
            previous = _COINCIDENCE['scale']
            _COINCIDENCE['scale'] = scale
            try:
                return jax.vmap(term_fn)(batch_nodes)
            finally:
                _COINCIDENCE['scale'] = previous

        @jax.jit
        def evaluate_batch(batch_nodes):
            # Vectorised over the scales: what does not depend on them (connected spectra, geometry) is paid once
            evaluated = jax.vmap(evaluate_at_scale, in_axes=(0, None))(scales, batch_nodes)
            # The unit vectors do not depend on the scale: any level's will do
            return (evaluated[0],) + tuple(hat[0] for hat in evaluated[1:])

    for start in range(0, nnodes, nodes_per_batch):
        batch = slice(start, min(start + nodes_per_batch, nnodes))
        evaluated = evaluate_batch(jnp.asarray(nodes[batch]))
        values, hats = evaluated[0], evaluated[1:]
        batch_weights = jnp.asarray(weights[batch])
        hats_rows, hats_columns = hats[:nhats_rows], hats[nhats_rows:]
        ndim = 1 + len(shape)
        for i in range(nells_rows):
            # N_i Pi_i of the row observable at each node: Legendre of the line-of-sight cosine, or S(khat1, khat2)
            projection_row = (projections_rows[i](hats_rows[0][..., 2]) if kind_u == 2
                              else projections_rows[i](*hats_rows)) * prefactors_rows[i]
            if jnp.ndim(projection_row):
                projection_row = jnp.broadcast_to(projection_row,
                                                  jnp.shape(values)[1:2] + jnp.shape(projection_row)[1:])
                # Singleton axes just after the node axis, so that bin-dependent trailing axes align with the value's
                extra = ndim - jnp.ndim(projection_row)
                if extra > 0:
                    projection_row = jnp.reshape(projection_row, jnp.shape(projection_row)[:1] + (1,) * extra
                                                 + jnp.shape(projection_row)[1:])
            for j in range(nells_columns):
                # N'_j Pi'_j of the column observable, aligned the same way
                projection_column = (projections_columns[j](hats_columns[0][..., 2]) if kind_p == 2
                                     else projections_columns[j](*hats_columns)) * prefactors_columns[j]
                if jnp.ndim(projection_column):
                    extra = ndim - jnp.ndim(projection_column)
                    if extra > 0:
                        projection_column = jnp.reshape(projection_column, jnp.shape(projection_column)[:1]
                                                        + (1,) * extra + jnp.shape(projection_column)[1:])
                # C_ij += sum_n w_n N_i Pi_i N'_j Pi'_j V(x_n), notes Eq. (131)
                for level in range(nlevels):
                    outs[level][i][j] = outs[level][i][j] + jnp.tensordot(
                        batch_weights, projection_row * projection_column * values[level], axes=(0, 0))
    return outs[0] if levels is None else outs


# ======================================================================================
# Cov[P, P]
# ======================================================================================

class BoxGeometry(object):
    r"""The periodic box, as a covariance block sees it: one volume and one mode count.

    Every place geometry enters a block goes through this object, so that a survey window (:class:`SurveyGeometry`) is
    dropped in beside it rather than threaded through as a second code path. Two things are needed:

    ``inverse_volume``
        the :math:`(2\pi)^3 \delta_D(0) = V` substitution every connected :math:`n`-point carries. For a box it is
        :math:`1/V` whatever the legs are; for a survey it is the window integral :math:`1/V^{(n)}` (notes Eqs.
        (89)-(91)), which depends on which fields sit on which side -- and the pairing is the *cross* one,
        :math:`\int W_a W_b W_c W_d / (I_{ab} I_{cd})`, not the product of each spectrum's own normalisation.

    ``pair_weight``
        :math:`1/\tilde N_{\rm mode}(k, k')` of arXiv:1908.06234 Eq. (47) (notes Eq. (132)). For a box it is diagonal in
        the bins and depends only on the two magnitudes; for a survey it is a dense mixing matrix that also depends on
        the two directions, which is why the survey version takes the vectors and the bin edges rather than the
        magnitudes alone.

    Class attributes: ``directional = False``, whether :meth:`pair_weight` depends on the leg *directions*. A box's does
    not -- the delta ties the two directions together and one shared line-of-sight integral survives -- so the blocks
    hoist it out of the quadrature. ``shot_windows = False``: a box has one shot-noise level, so its shot lines need no
    window of their own.

    Parameters
    ----------
    volume : float
        Box volume :math:`V`.
    count : callable, default=None
        Grid mode count (:class:`ModeCount`) used by :meth:`pair_weight`; ``None`` for the continuum count.
    """

    #: Whether :meth:`pair_weight` depends on the leg *directions*. A box's does not -- the delta
    #: ties the two directions together and one shared line-of-sight integral survives -- so the
    #: blocks hoist it out of the quadrature. A survey window's does, which is why the windowed
    #: blocks are separate integrals rather than the same one reweighted.
    directional = False
    #: A box has one shot-noise level, so its shot lines need no window of their own.
    shot_windows = False

    def __init__(self, volume, count=None):
        r"""See :class:`BoxGeometry`."""
        self.volume = volume
        self.count = count

    def inverse_volume(self, rows, cols):
        r"""``1 / V``, the box limit of notes Eqs. (89)-(91).

        The field groups ``rows``, ``cols`` are ignored here and are what a survey window keys on.

        Returns
        -------
        inverse_volume : float
        """
        del rows, cols
        return 1. / self.volume

    def pair_weight(self, ka, kb, dk, count=None):
        r""":math:`1/\tilde N_{\rm mode}(k_a, k_b)`, arXiv:1908.06234 Eq. (47) (notes Eq. (132)); see
        :func:`_inv_nmode`.

        .. math::

            \frac{1}{\tilde N_{\rm mode}(k_a, k_b)} = \frac{(2\pi)^3}{4 \pi k_a k_b \Delta k V}
            \quad\text{or}\quad \frac{1}{\sqrt{n(k_a)\, n(k_b)}}

        with the grid count :math:`n` when one is given.

        Parameters
        ----------
        ka, kb : array
            Magnitudes; broadcastable.
        dk : float or array
            Shell width.
        count : callable, default=None
            Overrides the instance's ``count``.

        Returns
        -------
        weight : array, broadcast shape of ``ka``, ``kb``
        """
        # 1 / N_mode(ka, kb), with the instance's mode count unless overridden
        return _inv_nmode(ka, kb, dk, self.volume, self.count if count is None else count)


class SurveyGeometry(object):
    r"""A survey window, in the same two methods :class:`BoxGeometry` provides.

    ``window2`` and ``window3`` are what :func:`compute_fkp2_covariance_window` and
    :func:`compute_fkp3_covariance_window` return: configuration-space covariance-window multipoles labelled by *groups*
    of fields, because the mixed terms need :math:`Q_W^{(ac)(bde)}` and the like rather than one field per anchor.

    The two replacements for the box's single volume and single mode count (notes Sec. "Window functions"):

    * :math:`1/V^{(4)}_{ab,cd} = \int W_a W_b W_c W_d / (I_{ab} I_{cd})` (notes Eq. (89)) is the *monopole* of the
      two-anchor window, and :math:`1/V^{(6)}` (notes Eq. (91)) the monopole of the three-anchor one. Note the cross
      pairing in the denominator -- not the product of each spectrum's own normalisation.
    * :math:`Q_W(\mathbf k - \mathbf k')` expanded in the two line-of-sight angles (notes Eqs. (105), (106)), which is
      :func:`compute_QW_AB`. It mixes bins and depends on both directions, so it cannot be hoisted out of the angular
      quadrature the way the box's mode count can (``directional = True``). That expansion is the :math:`m = 0`
      truncation of the exact kernel, exact for ``PP`` and ``PB`` and not for ``BB``/``PT`` (measured worth
      :math:`\sim 10^{-4}`); see approximation 1 in the module docstring.

    Both of these are built from one window field per tracer, :math:`W = \bar n w`, so the shot-noise parts of
    :math:`P^{(N)}`, :math:`B^{(N)}`, :math:`T^{(N)}` are given the clustering window's shape rather than their own --
    approximation 2 in the module docstring, notes Eq. (88) -- unless ``shot_windows`` is set.

    Parameters
    ----------
    window2 : ObservableTree
        Two-anchor covariance windows, from :func:`compute_fkp2_covariance_window`.
    window3 : ObservableTree, default=None
        Three-anchor covariance windows, from :func:`compute_fkp3_covariance_window`.
    cache : dict, default=None
        Cache shared by the window tables and :meth:`shot_ratios`; a new one if ``None``.
    shot_windows : bool, default=False
        Give every shot line the window of its merged points (approximation 2 lifted; notes Sec. "Shot-noise windows in
        cov3"). The windows must then have been built with ``compute_fkp2_covariance_window(..., shot=True)``.
    """

    directional = True

    def __init__(self, window2, window3=None, cache=None, shot_windows=False):
        r"""See :class:`SurveyGeometry`."""
        self.window2 = window2
        self.window3 = window3
        self.cache = {} if cache is None else cache
        # With shot_windows, every shot line takes the window of its merged points (approximation 2 lifted):
        # the windows must have been built with compute_fkp2_covariance_window(..., shot=True)
        self.shot_windows = bool(shot_windows)

    def inverse_volume(self, rows, cols):
        r"""The window monopole, which *is* :math:`1/V^{(4)}` for two anchors.

        .. math::

            \frac{1}{V^{(4)}_{ab,cd}} = \frac{\int d^3x\, W_a W_b W_c W_d}{I_{ab} I_{cd}},

        notes Eq. (89): the first separation bin of the monopole of ``window2`` for the groups ``rows`` and ``cols`` (a
        group with merged entries is looked up under its canonical label).

        Parameters
        ----------
        rows, cols : tuple
            Field groups of the two anchors, e.g. ``(a, b)`` and ``(c, d)``.

        Returns
        -------
        inverse_volume : float
        """
        # First separation bin of the window2 monopole of the two groups, notes Eq. (89)
        return self.window2.get(fields1=_lookup_label(rows), fields2=_lookup_label(cols), ells=0).value()[0]

    def shot_ratios(self, first, second, degree=3):
        r""":math:`\rho_m`, ``m = 0 .. degree``: the zero-lag window of the grouping ``(first, second)`` with ``m`` of
        its pairs merged into single points, over the unmerged one.

        .. math::

            \rho_m = \Big\langle \frac{1/V^{(n)}[g_1, g_2]}{1/V^{(n)}[\mathrm{first}, \mathrm{second}]} \Big\rangle_{m\
            \text{merges}} = \frac{\int \tilde S^m W^{n - 2m}}{\int W^n}.

        A purely connected block (``T``, ``P5``, ``P6``) sees the window only through :math:`1/V^{(n)}`, so a shot line
        with ``m`` coincidences takes :math:`\int \tilde S^m W^{n - 2m}` where approximation 2 gives it
        :math:`\int W^n`, and :math:`\rho_m` is the whole correction (notes Sec. "Shot-noise windows in cov3"; consumed
        by :func:`_run_shot`). ``first`` and ``second`` must be a grouping of the block's fields in which every pair of
        one group is a pair that can coincide (one point from each estimator). The merged and unmerged windows share
        their flattened fields, hence their normalisation, which cancels. All the variants with ``m`` merges are
        averaged; they are one number when the merged fields share one window (one tracer, or two weightings /
        displacements of one catalogue), which is the case this is for. An order with no variant has no lines either:
        its coefficient is zero and its ratio, set to 1, is immaterial.

        Parameters
        ----------
        first, second : tuple
            The two field groups.
        degree : int, default=3
            Highest number of merges.

        Returns
        -------
        rho : list of float, length ``degree + 1``
            Cached per ``(first, second, degree)``.
        """
        key = ('shot_ratios', tuple(first), tuple(second), degree)
        if key not in self.cache:
            # 1/V^(n) of the unmerged grouping, the reference
            unmerged = self.inverse_volume(first, second)
            sums, counts = [0.] * (degree + 1), [0] * (degree + 1)
            # Average, per number m of merged pairs, the ratio of the merged grouping's 1/V^(n) to the unmerged one
            for merged_first in merged_group_variants(first):
                for merged_second in merged_group_variants(second):
                    nmerged = (sum(isinstance(entry, tuple) for entry in merged_first)
                               + sum(isinstance(entry, tuple) for entry in merged_second))
                    if nmerged > degree:
                        continue
                    sums[nmerged] = sums[nmerged] + self.inverse_volume(merged_first, merged_second) / unmerged
                    counts[nmerged] += 1
            # an order with no variant has no lines either: its coefficient is zero, the ratio immaterial
            self.cache[key] = [np.real(total / count) if count else 1. for total, count in zip(sums, counts)]
        return self.cache[key]

def _block_pp_gaussian(spectra, rows, columns, geometry, order, count=None):
    r"""Gaussian ``Cov[P, P]`` in the periodic box: diagonal in the bins, one line-of-sight integral left.

    .. math::
        {\rm Cov}^{PP}[P^{ab}_\ell(k), P^{cd}_{\ell'}(k')]
        = (2\ell + 1)(2\ell' + 1)\, \frac{\delta^K_{kk'}}{\tilde N_{\rm mode}(k, k')}
          \int \frac{d\mu}{2}\, \mathcal{L}_\ell(\mu)\, \mathcal{L}_{\ell'}(\mu)
          \Big[ P^{(N)}_{ac}(\mathbf k) P^{(N)}_{bd}(\mathbf k) + P^{(N)}_{ad}(\mathbf k) P^{(N)}_{bc}(\mathbf k) \Big]

    :math:`\delta^K_{kk'}` is 1 where the row and column bins have identical edges, :math:`1/\tilde N_{\rm mode}` is
    ``geometry.pair_weight`` (arXiv:1908.06234 Eq. (47), notes Eq. (132)), :math:`P^{(N)}` is
    :meth:`Spectra.power_shot`. This is notes Eq. (38) (Sec. II B 2) projected on multipoles, i.e. notes Eq. (134) =
    arXiv:1908.06234 Eq. (43), from the paper's Eq. (10) (notes Eq. (133)).

    The two Wick routes are written out rather than folded into a leading factor 2. They tie :math:`\hat k' = +\hat k`
    and :math:`-\hat k`, pairing the unprimed fields :math:`(a, b)` with the primed :math:`(c, d)` as :math:`(ac)(bd)`
    and :math:`(ad)(bc)`; for one tracer the two are the same number and the paper's 2 is recovered, for cross-spectra
    they are not. Since the delta ties :math:`\hat k' = \pm \hat k`, both multipoles are projected on the same
    direction.

    Parameters
    ----------
    spectra : Spectra
        Connected spectra from ``theory`` and the discreteness-dressed :math:`P^{(N)}`, :math:`B^{(N)}`,
        :math:`T^{(N)}`, :math:`P_5^{(N)}` built from them, keyed by field tuple.
    rows : dict
        Row observable group, as built by :func:`_group`: ``fields`` (field tuple), ``k`` (bin centres, shape
        ``(nbins,)`` for a power spectrum, ``(2, nbins)`` for a bispectrum), ``dk`` (bin widths, ``(nbins,)``),
        ``edges`` (``(nbins, 2)`` or ``(nbins, 2, 2)``) and ``ells`` (list of :math:`\ell`, or of
        :math:`(\ell_1, \ell_2, L)` for a bispectrum).
    columns : dict
        Column observable group, same layout as ``rows``. Here two power spectra, ``rows['fields'] = (a, b)``,
        ``columns['fields'] = (c, d)``.
    geometry : BoxGeometry
        The periodic box: :math:`1/V` and Eq. (47)'s :math:`1/\tilde N_{\rm mode}` (``pair_weight``, magnitudes only).
    order : int
        Quadrature order: Gauss-Legendre nodes per cosine axis and midpoint nodes per azimuth (:func:`quad_nodes`).
    count : callable, default=None
        Number of grid modes in a shell (:class:`ModeCount`); ``None`` uses ``geometry.count``, or the continuum count
        :math:`4\pi k^2 \Delta k V / (2\pi)^3` of Eq. (43) if that is ``None`` too.

    Returns
    -------
    out : list of list of array
        ``out[i][j]`` is the block for multipoles ``rows['ells'][i]`` and ``columns['ells'][j]``, shape
        ``(nbins_rows, nbins_columns)``.
    """
    # bin centres of the two power spectra, broadcast against each other: shapes (nbins_rows, 1) and (1, nbins_columns)
    k_rows, k_columns = np.asarray(rows['k'])[:, None], np.asarray(columns['k'])[None, :]
    (field_a, field_b), (field_c, field_d) = rows['fields'], columns['fields']
    # the Kronecker delta of notes Eq. (134): 1 where the row and column bins have identical edges
    same_bin = np.all(np.isclose(rows['edges'][:, None, :], columns['edges'][None, :, :]), axis=-1)
    # delta / N_mode(k, k') (arXiv:1908.06234 Eq. (47), notes Eq. (132)); off the diagonal the column k is replaced
    # by 1., only to keep the zeroed entries finite
    prefactor = same_bin * geometry.pair_weight(k_rows, np.where(same_bin, k_columns, 1.), rows['dk'][:, None], count)
    nodes, weights = quad_nodes('m', order)

    def term(node):
        # one line-of-sight cosine, azimuth zero
        khat = _dirhat(node[0], 0.)
        kvec = k_rows[..., None] * khat
        # the two Wick routes (ac)(bd) + (ad)(bc) of notes Eq. (38)
        routes = (spectra.power_shot((field_a, field_c), kvec) * spectra.power_shot((field_b, field_d), kvec)
                  + spectra.power_shot((field_a, field_d), kvec) * spectra.power_shot((field_b, field_c), kvec))
        # The delta ties khat' = +- khat, so both multipoles are projected on the same direction.
        return routes * prefactor, khat, khat

    # project on the two Legendre multipoles, notes Eq. (134)
    return _run(term, nodes, weights, None, (len(rows['k']), len(columns['k'])),
                rows['ells'], columns['ells'], 2, 2)


def _static_zero(value):
    r"""Whether a coincidence amplitude is the static zero of two distinct tracers (never coincident).

    Such a piece has no points to give a window to, so the shot-window decompositions drop it. A traced (``jax.Array``)
    amplitude is never treated as zero.

    Parameters
    ----------
    value : float, array or jax.Array
        The amplitude, as returned by :meth:`Spectra.coincidence` with ``scaled=False``.

    Returns
    -------
    zero : bool
    """
    return not isinstance(value, jax.Array) and np.all(np.asarray(value) == 0.)


def _block_pp_gaussian_window(spectra, rows, columns, geometry, order, window_ells=(0, 2, 4)):
    r"""Gaussian ``Cov[P, P]`` with a survey window.

    .. math::
        {\rm Cov}^{PP}[P^{ab}_\ell(k), P^{cd}_{\ell'}(k')]
        = (2\ell + 1)(2\ell' + 1)
          \int \frac{d\mu}{2} \mathcal{L}_\ell(\mu) \int \frac{d\mu'}{2} \mathcal{L}_{\ell'}(\mu')
          \Big[ Q_{\mathcal W}^{(ac)(bd)}(k, k') P^{(N)}_{ac}(k) P^{(N)}_{bd}(-k')
              + Q_{\mathcal W}^{(ad)(bc)}(k, -k') P^{(N)}_{ad}(k) P^{(N)}_{bc}(k') \Big]

    This is notes Eq. (41), the explicit form of Eq. (40) (Sec. II B 4). The window is the double line-of-sight
    expansion of notes Eqs. (105), (106),

    .. math::
        Q_{\mathcal W}(k, k') = \sum_{\ell_1 \ell_2} (2\ell_1 + 1)(2\ell_2 + 1)(-1)^{\ell_1/2}(-1)^{\ell_2/2}\,
        Q_{\ell_1 \ell_2}(k, k')\, \mathcal{L}_{\ell_1}(\mu) \mathcal{L}_{\ell_2}(\mu'),

    with :math:`Q_{\ell_1 \ell_2}` from :func:`compute_spectrum2_covariance_window_block`. Its :math:`m = 0` truncation
    is exact here, not an approximation: the integrand depends on :math:`\hat k`, :math:`\hat k'` only through
    :math:`\mathcal{L}_\ell`, :math:`\mathcal{L}_{\ell'}` (notes Sec. II F). It reduces to :func:`_block_pp_gaussian` in
    the box limit.

    Two things make this cheaper than it looks, and both come from the window already being expanded in the two
    line-of-sight angles:

    * there is no azimuth left to integrate, so this is two one-dimensional quadratures rather than the
      three-dimensional one the box's :math:`T` term needs;
    * the integrand is *separable* -- one factor depends on :math:`(k, \mu)` and the other on :math:`(k', \mu')` -- so
      the double integral factorises into a product of one-dimensional ones,
      :math:`A_{\ell \ell_1}(k) = \int \frac{d\mu}{2} \mathcal{L}_\ell \mathcal{L}_{\ell_1} P^{(N)}`, contracted against
      :math:`Q_{\ell_1 \ell_2}`. Nothing is evaluated per node pair.

    The second route's window is :math:`Q_{\mathcal W}(k, -k')`, which is :math:`\mu' \to -\mu'`; the stored window
    multipoles are even, so it is numerically the first route's and the two differ only by which fields are grouped
    together. The sign is kept explicit in the code rather than cancelled, because it is a property of the window, not
    of this block.

    With ``geometry.shot_windows``, a pair that can coincide is split into its clustering :math:`P` on the pair's window
    and its coincidence constant :math:`P^{(N)} - P` on the merged point's window (notes App. A 4); the WW/WS/SS pieces
    match :mod:`jaxpower.cov2`'s independent implementation (WW to :math:`2 \times 10^{-4}`).

    Parameters
    ----------
    spectra : Spectra
        Connected spectra from ``theory`` and the discreteness-dressed :math:`P^{(N)}`, :math:`B^{(N)}`,
        :math:`T^{(N)}`, :math:`P_5^{(N)}` built from them, keyed by field tuple.
    rows : dict
        Row observable group, as built by :func:`_group`: ``fields`` (field tuple), ``k`` (bin centres, shape
        ``(nbins,)`` for a power spectrum, ``(2, nbins)`` for a bispectrum), ``dk`` (bin widths, ``(nbins,)``),
        ``edges`` (``(nbins, 2)`` or ``(nbins, 2, 2)``) and ``ells`` (list of :math:`\ell`, or of
        :math:`(\ell_1, \ell_2, L)` for a bispectrum).
    columns : dict
        Column observable group, same layout as ``rows``. Here two power spectra, ``rows['fields'] = (a, b)``,
        ``columns['fields'] = (c, d)``.
    geometry : SurveyGeometry
        The survey window: ``window2`` (two-anchor covariance-window multipoles keyed by field groups), ``cache``,
        ``shot_windows``.
    order : int
        Gauss-Legendre nodes on each line-of-sight cosine.
    window_ells : tuple, default=(0, 2, 4)
        Window multipoles :math:`\ell_1, \ell_2` the kernel :math:`Q_{\mathcal W}` is summed over.

    Returns
    -------
    out : list of list of array
        ``out[i][j]`` is the block for multipoles ``rows['ells'][i]`` and ``columns['ells'][j]``, shape
        ``(nbins_rows, nbins_columns)``.
    """
    (field_a, field_b), (field_c, field_d) = rows['fields'], columns['fields']
    k_rows, k_columns = np.asarray(rows['k']), np.asarray(columns['k'])
    # Gauss-Legendre nodes on the line-of-sight cosine, and the unit vectors there (azimuth zero)
    nodes, weights = quad_nodes('m', order)
    mu = nodes[:, 0]
    khat = _dirhat(jnp.asarray(mu), 0.)

    def angular(fields, knorm, ells, sign, part):
        """``int dmu/2 L_ell(mu) L_ellw(mu) X_fields(sign * k)``, keyed by ``(ell, ellw)``.

        ``X`` is ``P^(N)`` (``part='all'``), or its two pieces apart: the clustering ``P`` and the coincidence constant
        ``P^(N) - P``, which take different windows with ``shot_windows``.
        """
        kvec = sign * knorm[:, None, None] * khat[None, :, :]
        if part == 'all':
            power = spectra.power_shot(fields, kvec)
        elif part == 'power':
            power = spectra.power(fields, kvec)
        else:
            power = spectra.power_shot(fields, kvec) - spectra.power(fields, kvec)
        # the one-dimensional factor A_{ell ellw}(k) of the separable integrand, one per (ell, ellw)
        return {(ell, ellw): np.asarray(jnp.tensordot(
                    power, jnp.asarray(weights * get_legendre(ell)(sign * mu)
                                       * get_legendre(ellw)(sign * mu)), axes=(1, 0)))
                for ell in ells for ellw in window_ells}

    def pieces(group):
        """``(window group, part)``: one window for the whole ``P^(N)``, or, with shot windows and a pair that can
        coincide, the clustering on the pair's window and the coincidence on the merged point's."""
        if geometry.shot_windows and not _static_zero(spectra.coincidence(*group, scaled=False)):
            return [(tuple(group), 'power'), (((group[0], group[1]),), 'shot')]
        return [(tuple(group), 'all')]

    out = [[0. for _ in columns['ells']] for _ in rows['ells']]
    # the two Wick routes of notes Eq. (41): (ac)(bd) with the window at (k, -k'), (ad)(bc) at (k, k')
    for left_fields, right_fields, sign in (((field_a, field_c), (field_b, field_d), -1.),
                                            ((field_a, field_d), (field_b, field_c), 1.)):
        for left_window, left_part in pieces(left_fields):
            for right_window, right_part in pieces(right_fields):
                # the row factor at +k, the column factor at sign * k'
                left = angular(left_fields, k_rows, rows['ells'], 1., left_part)
                right = angular(right_fields, k_columns, columns['ells'], sign, right_part)
                for ell1 in window_ells:
                    for ell2 in window_ells:
                        # Q_{ell1 ell2}(k, k') with its expansion factors, notes Eqs. (105), (106)
                        block = compute_spectrum2_covariance_window_block(
                            (geometry.window2, geometry.window2), rows['edges'], columns['edges'], ell1, ell2,
                            fields1=_lookup_label(left_window), fields2=_lookup_label(right_window),
                            cache=geometry.cache)
                        block = np.asarray(block) * ((2 * ell1 + 1) * (2 * ell2 + 1)
                                                     * (-1)**(ell1 // 2) * (-1)**(ell2 // 2))
                        # contract the window against the two one-dimensional factors
                        for i, ell in enumerate(rows['ells']):
                            for j, ellp in enumerate(columns['ells']):
                                out[i][j] = out[i][j] + ((2 * ell + 1) * (2 * ellp + 1) * block
                                                         * left[ell, ell1][:, None]
                                                         * right[ellp, ell2][None, :])
    return out


def _block_pp_trispectrum(spectra, rows, columns, geometry, order, batch_size=None):
    r"""Connected ``Cov[P, P]``: the trispectrum term, three angles and no delta to resolve.

    .. math::
        {\rm Cov}^{T}[P^{ab}_\ell(k), P^{cd}_{\ell'}(k')]
        = (2\ell + 1)(2\ell' + 1) \int \frac{d\Omega_{\hat k}}{4\pi} \mathcal{L}_\ell(\mu)
          \int \frac{d\Omega_{\hat k'}}{4\pi} \mathcal{L}_{\ell'}(\mu')\,
          \frac{1}{V^{(4)}_{ab,cd}}\, T^{(N)}_{abcd}(\mathbf k, -\mathbf k, \mathbf k', -\mathbf k')

    Notes Eq. (39) (box, Sec. II B 3) and Eq. (42) (multipoles), with :math:`1/V^{(4)}_{ab,cd}` of notes Eq. (89) from
    ``geometry.inverse_volume`` (:math:`1/V` in the box). This is arXiv:1908.06234 Eqs. (13), (14) projected with Eq.
    (36) (notes Eqs. (135), (127), (131)). :math:`T^{(N)}` is :meth:`Spectra.trispectrum_shot`. The quadrature axes are
    :math:`\mu`, :math:`\mu'` and the relative azimuth.

    A window enters through :math:`1/V^{(4)}` alone. With ``geometry.shot_windows`` the lines of :math:`T^{(N)}` with
    :math:`m` coincidences are weighted by :math:`\rho_m` (:meth:`SurveyGeometry.shot_ratios`, applied by
    :func:`_run_shot`) over the grouping :math:`(ac)(bd)`, whose cross pairs :math:`(ac)`, :math:`(bd)`, :math:`(ad)`,
    :math:`(bc)` are the coincidences; degree 2. This is notes Eq. (35) at zero lag (notes App. A 4).

    Parameters
    ----------
    spectra : Spectra
        Connected spectra from ``theory`` and the discreteness-dressed :math:`P^{(N)}`, :math:`B^{(N)}`,
        :math:`T^{(N)}`, :math:`P_5^{(N)}` built from them, keyed by field tuple.
    rows : dict
        Row observable group, as built by :func:`_group`: ``fields`` (field tuple), ``k`` (bin centres, shape
        ``(nbins,)`` for a power spectrum, ``(2, nbins)`` for a bispectrum), ``dk`` (bin widths, ``(nbins,)``),
        ``edges`` (``(nbins, 2)`` or ``(nbins, 2, 2)``) and ``ells`` (list of :math:`\ell`, or of
        :math:`(\ell_1, \ell_2, L)` for a bispectrum).
    columns : dict
        Column observable group, same layout as ``rows``.
    geometry : BoxGeometry or SurveyGeometry
        Supplies :math:`1/V^{(n)}` (``inverse_volume``) and, with ``shot_windows``, the ratios :math:`\rho_m`
        (``shot_ratios``).
    order : int
        Quadrature order: Gauss-Legendre nodes per cosine axis and midpoint nodes per azimuth (:func:`quad_nodes`).
    batch_size : int, default=None
        Quadrature nodes evaluated per jitted batch; ``None`` evaluates them all at once.

    Returns
    -------
    out : list of list of array
        ``out[i][j]`` is the block for multipoles ``rows['ells'][i]`` and ``columns['ells'][j]``, shape
        ``(nbins_rows, nbins_columns)``.
    """
    k_rows, k_columns = np.asarray(rows['k'])[:, None], np.asarray(columns['k'])[None, :]
    fields = tuple(rows['fields']) + tuple(columns['fields'])
    # quadrature axes: mu, mu' and the relative azimuth
    nodes, weights = quad_nodes('mmp', order)

    def term(node):
        # khat at azimuth zero, khat' at the relative azimuth
        khat, khat_prime = _dirhat(node[0], 0.), _dirhat(node[1], node[2])
        kvec, kvec_prime = k_rows[..., None] * khat, k_columns[..., None] * khat_prime
        # T^(N)(k, -k, k', -k') / V^(4), notes Eqs. (39), (42), (89)
        return (spectra.trispectrum_shot(fields, kvec, -kvec, kvec_prime, -kvec_prime)
                * geometry.inverse_volume(rows['fields'], columns['fields'])), khat, khat_prime

    # the coincidences are the cross pairs (a c), (b d), (a d), (b c): grouped (a c)(b d)
    (field_a, field_b), (field_c, field_d) = rows['fields'], columns['fields']
    rho = geometry.shot_ratios((field_a, field_c), (field_b, field_d), degree=2) if geometry.shot_windows else None
    return _run_shot(term, nodes, weights, batch_size, (len(rows['k']), len(columns['k'])),
                     rows['ells'], columns['ells'], 2, 2, rho)


# ======================================================================================
# Cov[P, B]
# ======================================================================================

def _triangle(k1, k2, mu, x, phi):
    r"""The three legs of a bispectrum bin, leg 1 at line-of-sight cosine ``mu``, azimuth zero.

    :math:`\mathbf K_1 = k_1 \hat a(\mu)`, :math:`\mathbf K_2 = k_2 \hat b` at cosine :math:`x` from :math:`\hat a` and
    azimuth :math:`\phi` about it (:func:`_bhat`), :math:`\mathbf K_3 = -\mathbf K_1 - \mathbf K_2`. The line of sight
    is :math:`\hat z`.

    Parameters
    ----------
    k1, k2 : array
        Leg magnitudes, broadcastable against ``x``.
    mu : array
        Line-of-sight cosine of leg 1.
    x : array
        :math:`\hat k_1 \cdot \hat k_2`.
    phi : array
        Azimuth of leg 2 about leg 1.

    Returns
    -------
    K1, K2, K3 : array
        Leg vectors, shape ``broadcast + (3,)``.
    """
    # leg 1 at azimuth zero, leg 2 at cosine x from it and azimuth phi about it
    khat1 = _dirhat(mu, 0.)
    khat2 = _bhat(jnp.broadcast_to(khat1, jnp.shape(x) + (3,)), x, phi)
    K1, K2 = k1[..., None] * khat1, k2[..., None] * khat2
    # the closure leg closes the triangle
    return K1, K2, -K1 - K2


def _block_pb_unconnected(spectra, rows, columns, geometry, order, count=None, closure_min=None):
    r"""Disconnected ``Cov[P, B]`` (``PB``) in the periodic box; the closure-leg route has its top-hat solved exactly.

    .. math::
        {\rm Cov}^{PB}[P^{ab}_\ell(k), B^{cde}_{\ell_1\ell_2L}(k_1, k_2)]
        = (2\ell + 1) N_{\ell_1\ell_2L} H^2_{\ell_1\ell_2L}
          \int \frac{d\mu_1}{2} \int \frac{dx\, d\phi}{4\pi} S_{\ell_1\ell_2L}(\hat k_1, \hat k_2, \hat n)
          \sum_{i=1}^{3} \frac{W(k, k_i)}{\tilde N_{\rm mode}(k, k_i)} \mathcal{L}_\ell(\hat k_i \cdot \hat n)
          \sum_{\sigma} P^{(N)}_{f_\sigma f'_i}(\mathbf k_i)\,
          B^{(N)}_{f_{\bar\sigma} f'_{r_1} f'_{r_2}}(\mathbf k_i, \mathbf k_{r_1}, \mathbf k_{r_2})

    with :math:`(f_1, f_2) = (a, b)`, :math:`(f'_1, f'_2, f'_3) = (c, d, e)`, :math:`\sigma \in \{1, 2\}` the straddling
    power spectrum leg and :math:`\bar\sigma` the other, :math:`(r_1, r_2)` the untied bispectrum legs. This is notes
    Eq. (50) (Sec. II C 1), projected as arXiv:1908.06234 Eq. (48) (notes Eq. (137), Sec. III C), with the paper's
    leading 2 written out as the sum over :math:`\sigma`. :math:`W/\tilde N_{\rm mode}` is the bin selector
    :math:`|k - k_i| < \Delta k/2` times ``geometry.pair_weight`` (paper Eqs. (45)-(47), notes Eq. (132)).

    The five points split into a power spectrum that straddles the two estimators and a bispectrum on what is left. One
    power spectrum leg pairs with one bispectrum leg -- which is what the radial delta enforces -- and the *other* power
    spectrum leg joins the two untied bispectrum legs, at the same momentum as the tied one and so in the same slot.
    Which of the two power spectrum legs straddles is a free choice, and the paper's leading 2 is those two terms
    coinciding for one tracer; for cross-spectra they carry different fields.

    Slots 0 and 1 tie a binned leg; slot 2 ties the closure leg :math:`k_3 = |\mathbf k_1 + \mathbf k_2|`, whose top-hat
    is the interval in :math:`x` of :func:`_window_interval`, with the quadrature placed inside it.

    Parameters
    ----------
    spectra : Spectra
        Connected spectra from ``theory`` and the discreteness-dressed :math:`P^{(N)}`, :math:`B^{(N)}`,
        :math:`T^{(N)}`, :math:`P_5^{(N)}` built from them, keyed by field tuple.
    rows : dict
        Row observable group, as built by :func:`_group`: ``fields`` (field tuple), ``k`` (bin centres, shape
        ``(nbins,)`` for a power spectrum, ``(2, nbins)`` for a bispectrum), ``dk`` (bin widths, ``(nbins,)``),
        ``edges`` (``(nbins, 2)`` or ``(nbins, 2, 2)``) and ``ells`` (list of :math:`\ell`, or of
        :math:`(\ell_1, \ell_2, L)` for a bispectrum).
    columns : dict
        Column observable group, same layout as ``rows``. Here ``rows`` is the power spectrum, fields ``(a, b)``, and
        ``columns`` the bispectrum, fields ``(c, d, e)``.
    geometry : BoxGeometry
        The periodic box: :math:`1/V` and Eq. (47)'s :math:`1/\tilde N_{\rm mode}` (``pair_weight``, magnitudes only).
    order : int
        Quadrature order: Gauss-Legendre nodes per cosine axis and midpoint nodes per azimuth (:func:`quad_nodes`).
    count : callable, default=None
        Number of grid modes in a shell (:class:`ModeCount`); ``None`` uses ``geometry.count``, or the continuum count
        :math:`4\pi k^2 \Delta k V / (2\pi)^3` of Eq. (43) if that is ``None`` too.
    closure_min : float, default=None
        Smallest magnitude an unconstrained closure leg may take, imposed as an exact interval in :math:`x`
        (:func:`_closure_x_floor`). It floors the bispectrum's closure leg in slots 0 and 1, which tie a binned leg and
        so leave it free while :math:`B^{(N)}`'s shot line evaluates a power spectrum on it. Slot 2 ties the closure leg
        itself, into the power spectrum's bin, and is already bounded. See ``closure_min`` on :func:`_bb_tie_terms` for
        the branch point; here it costs convergence rather than existence -- one power of :math:`P(k_3)`, not two -- and
        unfloored the block drifts 1.290e15 to 1.442e15 over ``order3`` 8 to 48 instead of settling. ``None`` takes
        :func:`_closure_floor` of :math:`1/` ``geometry.inverse_volume`` of the two field groups, the fundamental of the
        volume the block is normalised in; ``0.`` switches it off.

    Returns
    -------
    out : list of list of array
        ``out[i][j]`` is the block for multipoles ``rows['ells'][i]`` and ``columns['ells'][j]``, shape
        ``(nbins_rows, nbins_columns)``.
    """
    # the power spectrum's bins along the rows, the triangle's two binned legs along the columns
    k, k1, k2 = rows['k'][:, None], columns['k'][0][None, :], columns['k'][1][None, :]
    dk = rows['dk'][:, None]
    pair, triangle = rows['fields'], columns['fields']
    # floor on the free closure leg, at the fundamental of the block's volume by default
    if closure_min is None:
        closure_min = _closure_floor(1. / geometry.inverse_volume(rows['fields'], columns['fields']))
    x_floor = _closure_x_floor(k1, k2, closure_min)

    def straddle(slot, tie, others):
        """The two ways to choose the straddling power spectrum leg, summed."""
        untied = tuple(triangle[index] for index in range(3) if index != slot)
        # P^(N) across the two estimators times B^(N) on what is left, notes Eq. (50)
        return sum(spectra.power_shot((pair[which], triangle[slot]), tie)
                   * spectra.bispectrum_shot((pair[1 - which],) + untied, tie, *others)
                   for which in (0, 1))

    out = None
    for slot in (0, 1, 2):
        if slot < 2:
            # slots 0, 1 tie a binned leg: W / N_mode is the bin selector times the mode count
            k_tie = (k1, k2)[slot]
            selector = np.abs(k - k_tie) < dk / 2.
            if not selector.any():
                continue
            tie_weight = selector * geometry.pair_weight(k, k_tie, dk, count)
            nodes, weights = quad_nodes('m{}p'.format('m' if x_floor is None else 'M'), order)

            def term(node, _slot=slot, _tie_weight=tie_weight, _x_floor=x_floor):
                mu = jnp.broadcast_to(node[0], k1.shape)
                # x placed above the floor that keeps the free closure leg above closure_min
                x, x_jacobian = _map_axis(node[1], _x_floor, k1.shape)
                legs = _triangle(k1, k2, mu, x, node[2])
                tie = legs[_slot]
                others = [legs[index] for index in range(3) if index != _slot]
                value = _tie_weight * x_jacobian * straddle(_slot, tie, others)
                khat1, khat2 = legs[0] / k1[..., None], legs[1] / k2[..., None]
                return value, tie / jnp.linalg.norm(tie, axis=-1)[..., None], khat1, khat2
        else:
            # slot 2 ties the closure leg into the power spectrum's bin: an exact interval in x
            x_lower, x_upper = _window_interval(k1, k2, k, dk)
            if not (x_upper > x_lower).any():
                continue
            nodes, weights = quad_nodes('mMp', order)

            def term(node, _x_lower=x_lower, _x_upper=x_upper):
                mu = jnp.broadcast_to(node[0], _x_lower.shape)
                x = _x_lower + (_x_upper - _x_lower) * node[1]
                x_jacobian = jnp.where(_x_upper > _x_lower, (_x_upper - _x_lower) / 2., 0.)
                legs = _triangle(k1, k2, mu, x, node[2])
                # the mode count at the continuous closure magnitude
                k3 = jnp.linalg.norm(legs[2], axis=-1)
                tie_weight = geometry.pair_weight(k, k3, dk, count)
                value = x_jacobian * tie_weight * straddle(2, legs[2], [legs[0], legs[1]])
                khat1, khat2 = legs[0] / k1[..., None], legs[1] / k2[..., None]
                return value, legs[2] / jnp.clip(k3, 1e-30, None)[..., None], khat1, khat2

        # project (notes Eq. (137)) and sum the three slots
        block = _run(term, nodes, weights, None, (len(rows['k']), columns['k'].shape[1]),
                     rows['ells'], columns['ells'], 2, 3)
        out = block if out is None else [[out_entry + block_entry for out_entry, block_entry in zip(out_row, block_row)]
                                         for out_row, block_row in zip(out, block)]
    return out


def _block_pb_unconnected_window(spectra, rows, columns, geometry, order, window_ells=(0, 2, 4),
                                 closure_min=None):
    r"""Disconnected ``Cov[P, B]`` (``PB``) with a survey window.

    .. math::
        {\rm Cov}^{PB}[P^{ab}_\ell(k), B^{cde}_{\ell_1\ell_2L}(k_1, k_2)]
        = \sum_{L_2} (2\ell + 1)(2L_2 + 1)(-1)^{\ell/2}(-1)^{L_2/2}\, N_{\ell_1\ell_2L} H^2_{\ell_1\ell_2L}
          \int \frac{d\mu_1}{2} \int \frac{dx\, d\phi}{4\pi} S_{\ell_1\ell_2L}(\hat k_1, \hat k_2, \hat n)
          \sum_{i=1}^{3} \sum_{\sigma} Q^{(f_\sigma f'_i)(f_{\bar\sigma} f'_{r_1} f'_{r_2})}_{\ell L_2}(k, k_i)\,
          \mathcal{L}_{L_2}(\hat k_i \cdot \hat n)\,
          P^{(N)}_{f_\sigma f'_i}(\mathbf k_i)\,
          B^{(N)}_{f_{\bar\sigma} f'_{r_1} f'_{r_2}}(\mathbf k_i, \mathbf k_{r_1}, \mathbf k_{r_2})

    with the notation of :func:`_block_pb_unconnected`, :math:`L_2` running over ``window_ells`` and
    :math:`Q_{\ell L_2}` from :func:`compute_spectrum2_covariance_window_block`. This is notes Eqs. (53), (55) (Sec. II
    C 3) after the :math:`\hat k` integral is done.

    The box has a radial delta tying the power spectrum's :math:`k` to one bispectrum leg, which removes an integral and
    confines the block to the diagonal. A window replaces the delta by :math:`Q_{\mathcal W}(\pm k, k_i)` and the
    :math:`\hat k` integral returns -- but it is free: the only :math:`\hat k` dependence left is the window's own
    :math:`\mathcal{L}_{L_1}(\hat k \cdot \hat n)`, so

    .. math::
        \int \frac{d\mu}{2} \mathcal{L}_\ell(\mu) \mathcal{L}_{L_1}(\mu) = \frac{\delta_{\ell L_1}}{2\ell + 1},

    the window's :math:`(2L_1 + 1)` cancels it, and what is left is the triangle's own three-dimensional integral with
    the window channel :math:`L_1` pinned to the observable multipole :math:`\ell` (notes Sec. II E 5 a); an
    :math:`\ell` not in ``window_ells`` gets nothing. The :math:`m = 0` kernel is exact on this spectrum side (notes
    Sec. II F). The two straddle choices differ only by field grouping: their windows are
    :math:`Q_{\mathcal W}(+k, k_i)` and :math:`Q_{\mathcal W}(-k, k_i)`, equal because the stored window multipoles are
    even.

    Since the surviving channel depends on :math:`\ell`, the physics cannot be evaluated once and contracted against
    every multipole pair as :func:`_run` does it, so the loop is explicit.

    The tied leg's window table is node-independent when that leg carries its own bin edges, and is then simply
    multiplied on. When the tied leg is the triangle's *closure* leg its magnitude :math:`k_3 = |k_1 + k_2|` varies over
    the integral and the table has to be contracted inside it -- but :math:`k_3` depends only on
    :math:`x = \hat k_1 \cdot \hat k_2`, so it takes only ``order`` distinct values per bin pair rather than one per
    node, and the nodes sharing an :math:`x` are summed before the contraction. The table is cell-averaged over each
    node's :math:`x` cell (:func:`_closure_measure`), not sampled at the node: the window is narrower in :math:`k` than
    a cell, so point sampling draws one streak :math:`k = k_3(x_i)` per node across the block.

    With ``geometry.shot_windows`` each piece takes the window of its own points: the tied pair merged or not
    (:meth:`Spectra.power_shot_parts`), and the bispectrum's tied leg merged with either untied one or not
    (:meth:`Spectra.bispectrum_shot_parts`).

    Parameters
    ----------
    spectra : Spectra
        Connected spectra from ``theory`` and the discreteness-dressed :math:`P^{(N)}`, :math:`B^{(N)}`,
        :math:`T^{(N)}`, :math:`P_5^{(N)}` built from them, keyed by field tuple.
    rows : dict
        Row observable group, as built by :func:`_group`: ``fields`` (field tuple), ``k`` (bin centres, shape
        ``(nbins,)`` for a power spectrum, ``(2, nbins)`` for a bispectrum), ``dk`` (bin widths, ``(nbins,)``),
        ``edges`` (``(nbins, 2)`` or ``(nbins, 2, 2)``) and ``ells`` (list of :math:`\ell`, or of
        :math:`(\ell_1, \ell_2, L)` for a bispectrum).
    columns : dict
        Column observable group, same layout as ``rows``. Here ``rows`` is the power spectrum, fields ``(a, b)``, and
        ``columns`` the bispectrum, fields ``(c, d, e)``.
    geometry : SurveyGeometry
        The survey window: ``window2`` (two-anchor covariance-window multipoles keyed by field groups), ``cache``,
        ``shot_windows``.
    order : int
        Quadrature order: Gauss-Legendre nodes per cosine axis and midpoint nodes per azimuth (:func:`quad_nodes`).
    window_ells : tuple, default=(0, 2, 4)
        Window multipoles :math:`\ell_1, \ell_2` the kernel :math:`Q_{\mathcal W}` is summed over.
    closure_min : float, default=None
        Smallest magnitude an unconstrained closure leg may take, imposed as an exact interval in :math:`x`
        (:func:`_closure_x_floor`). Same free closure leg as the box block's slots 0 and 1, and the same floor -- see
        ``closure_min`` on :func:`_block_pb_unconnected`. Slot 2's leg is not tied to a bin here either, the window
        having replaced that delta, so it is floored along with the rest. ``None`` takes :func:`_closure_floor` of
        :math:`1/` ``geometry.inverse_volume`` of the two field groups, the fundamental of the volume the block is
        normalised in; ``0.`` switches it off.

    Returns
    -------
    out : list of list of array
        ``out[i][j]`` is the block for multipoles ``rows['ells'][i]`` and ``columns['ells'][j]``, shape
        ``(nbins_rows, nbins_columns)``.
    """
    k = np.asarray(rows['k'])
    k1, k2 = np.asarray(columns['k'][0]), np.asarray(columns['k'][1])
    pair, triangle = rows['fields'], columns['fields']
    # the two binned legs' own edges, for the window tables of slots 0 and 1
    edges = np.asarray(columns['edges'])
    leg_edges = [edges[:, 0, :], edges[:, 1, :]]
    # Same free closure leg as the box block's slots 0 and 1, and the same floor -- see
    # `closure_min` on `_block_pb_unconnected`. Slot 2's leg is not tied to a bin here either,
    # the window having replaced that delta, so it is floored along with the rest.
    if closure_min is None:
        closure_min = _closure_floor(1. / geometry.inverse_volume(rows['fields'], columns['fields']))
    x_floor = _closure_x_floor(jnp.asarray(k1), jnp.asarray(k2), closure_min)
    nodes, weights = quad_nodes('m{}p'.format('m' if x_floor is None else 'M'), order)
    nbins = len(k1)

    # the triangle's legs at every node and bin, shape (nnodes, nbins, 3), and their unit vectors
    x, x_jacobian = _map_axis(jnp.asarray(nodes[:, 1])[:, None],
                              None if x_floor is None else x_floor[None, :],
                              (len(weights), nbins))
    legs = _triangle(jnp.asarray(k1)[None, :], jnp.asarray(k2)[None, :],
                     jnp.asarray(nodes[:, 0])[:, None], x,
                     jnp.asarray(nodes[:, 2])[:, None])
    khats = [leg / jnp.clip(jnp.linalg.norm(leg, axis=-1), 1e-30, None)[..., None] for leg in legs]
    # x is the second axis of the 'mmp' grid, which `quad_nodes` builds with indexing='ij'.
    x_nodes = np.polynomial.legendre.leggauss(order)[0]
    if x_floor is not None:
        # The mapped axis: the same nodes, placed in each bin's own admitted range.
        x_nodes = (np.asarray(x_floor)[None, :]
                   + (1. - np.asarray(x_floor))[None, :] * ((x_nodes[:, None] + 1.) / 2.))
    else:
        x_nodes = x_nodes[:, None]
    # which x node each quadrature node sits on, and the closure magnitude there
    x_index = (np.arange(len(weights)) // order) % order
    closure = np.sqrt(k1**2 + k2**2 + 2. * k1 * k2 * x_nodes)
    # The closure leg's window table, cell-averaged over each x node's own cell rather than sampled at the node: the
    # window is narrower in k than a cell, so point sampling draws one streak k = k3(x_i) per node across the block (as
    # BB, PT and PPP already avoid). One row per (x node, bin), as `closure.ravel()`.
    measure_closure = _closure_measure(k1, k2, order, np.arange(order), closure_min)

    # the bispectrum's projection N H^2 S_{ell1 ell2 L}(khat1, khat2, z), one per column multipole
    projections = [(get_S(tuple(ell), z3=True)(khats[0], khats[1]) * _NH2(ell)) for ell in columns['ells']]
    out = [[0. for _ in columns['ells']] for _ in rows['ells']]

    for slot in range(3):
        untied = tuple(triangle[index] for index in range(3) if index != slot)
        others = [legs[index] for index in range(3) if index != slot]
        tie_cosine = khats[slot][..., 2]
        # the two choices of the straddling power spectrum leg
        for which in (0, 1):
            tied_pair = (pair[which], triangle[slot])
            untied_triple = (pair[1 - which],) + untied
            if geometry.shot_windows:
                # each piece on the window of its own points: the tied pair merged or not, and the bispectrum's
                # tied leg merged with either untied one or not
                pieces = [(_merge_group(tied_pair, merge_pair), _merge_group(untied_triple, merge_triple),
                           value_pair * value_triple)
                          for merge_pair, value_pair in spectra.power_shot_parts(tied_pair, legs[slot])
                          for merge_triple, value_triple in spectra.bispectrum_shot_parts(untied_triple, legs[slot],
                                                                                          *others)]
            else:
                pieces = [(tied_pair, untied_triple, spectra.power_shot(tied_pair, legs[slot])
                           * spectra.bispectrum_shot(untied_triple, legs[slot], *others))]
            for window_pair, window_triple, physics in pieces:
                for iell, ell in enumerate(rows['ells']):
                    if ell not in window_ells:
                        # Orthogonality leaves nothing: the window carries no such channel.
                        continue
                    # the window channel L1 is pinned to ell; sum the tied leg's channel L2, notes Eqs. (53), (55)
                    for ellw in window_ells:
                        coefficient = ((2 * ell + 1) * (2 * ellw + 1)
                                       * (-1)**(ell // 2) * (-1)**(ellw // 2))
                        weighted = (jnp.asarray(weights)[:, None] * jnp.asarray(x_jacobian)
                                    * get_legendre(ellw)(tie_cosine) * physics)
                        # Q_{ell L2}(k, k_i): on the binned leg's edges, or at the closure magnitudes (slot 2)
                        table = compute_spectrum2_covariance_window_block(
                            geometry.window2, rows['edges'],
                            leg_edges[slot] if slot < 2 else closure.ravel(), ell, ellw,
                            fields1=_lookup_label(window_pair), fields2=_lookup_label(window_triple),
                            cache=geometry.cache,
                            k2_is_points=slot == 2, k2_measure=measure_closure if slot == 2 else None)
                        table = np.asarray(table)
                        for jell, projection in enumerate(projections):
                            integrand = np.asarray(projection * weighted)
                            if slot < 2:
                                # node-independent table: multiply on the integrated physics
                                block = table * integrand.sum(axis=0)[None, :]
                            else:
                                # sum the nodes sharing an x node, then contract with the closure table
                                grouped = np.zeros((order, nbins))
                                np.add.at(grouped, x_index, integrand)
                                block = np.einsum('kxb,xb->kb',
                                                  table.reshape(len(k), order, nbins), grouped)
                            out[iell][jell] = out[iell][jell] + coefficient * block
    return out


def _block_pb_p5(spectra, rows, columns, geometry, order, batch_size=None, size=None, seed=0,
                 closure_min=None):
    r"""Connected ``Cov[P, B]``: the five-point term, five angles and no window kernel.

    .. math::
        {\rm Cov}^{P_5}[P^{ab}_\ell(k), B^{cde}_{\ell_1\ell_2L}(k_1, k_2)]
        = (2\ell + 1) N_{\ell_1\ell_2L} H^2_{\ell_1\ell_2L}
          \int \frac{d\Omega_{\hat k}}{4\pi} \mathcal{L}_\ell(\hat k \cdot \hat n)
          \int \frac{d\Omega_{\hat k_1} d\Omega_{\hat k_2}}{(4\pi)^2} S_{\ell_1\ell_2L}(\hat k_1, \hat k_2, \hat n)\,
          \frac{1}{V^{(5)}_{ab,cde}}\, P^{(N)}_{5,abcde}(\mathbf k, -\mathbf k, \mathbf k_1, \mathbf k_2, \mathbf k_3)

    Notes Eq. (51) (box, Sec. II C 2) and Eq. (57) (multipoles), :math:`1/V^{(5)}_{ab,cde}` of notes Eq. (90) from
    ``geometry.inverse_volume`` (:math:`1/V` in the box). This is arXiv:1908.06234 Eqs. (26), (27) projected with Eq.
    (36) (notes Eqs. (138), (128), (131)). :math:`P_5^{(N)}` is :meth:`Spectra.five_point_shot`. The quadrature axes are
    :math:`\mu_1`, :math:`x`, :math:`\phi_2` for the triangle and the power spectrum's own direction
    :math:`(\mu, \phi)`.

    With ``geometry.shot_windows`` the lines with :math:`m` coincidences are weighted by :math:`\rho_m`
    (:meth:`SurveyGeometry.shot_ratios`) over the grouping :math:`(b e)(a c d)`, a coincidence pairing a power spectrum
    point with a bispectrum one, up to two merges.

    Parameters
    ----------
    spectra : Spectra
        Connected spectra from ``theory`` and the discreteness-dressed :math:`P^{(N)}`, :math:`B^{(N)}`,
        :math:`T^{(N)}`, :math:`P_5^{(N)}` built from them, keyed by field tuple.
    rows : dict
        Row observable group, as built by :func:`_group`: ``fields`` (field tuple), ``k`` (bin centres, shape
        ``(nbins,)`` for a power spectrum, ``(2, nbins)`` for a bispectrum), ``dk`` (bin widths, ``(nbins,)``),
        ``edges`` (``(nbins, 2)`` or ``(nbins, 2, 2)``) and ``ells`` (list of :math:`\ell`, or of
        :math:`(\ell_1, \ell_2, L)` for a bispectrum).
    columns : dict
        Column observable group, same layout as ``rows``. Here ``rows`` is the power spectrum, fields ``(a, b)``, and
        ``columns`` the bispectrum, fields ``(c, d, e)``.
    geometry : BoxGeometry or SurveyGeometry
        Supplies :math:`1/V^{(n)}` (``inverse_volume``) and, with ``shot_windows``, the ratios :math:`\rho_m`
        (``shot_ratios``).
    order : int
        Quadrature order: Gauss-Legendre nodes per cosine axis and midpoint nodes per azimuth (:func:`quad_nodes`).
    batch_size : int, default=None
        Quadrature nodes evaluated per jitted batch; ``None`` evaluates them all at once.
    size : int, default=None
        Number of scrambled Sobol points instead of the tensor grid (:func:`quad_nodes`).
    seed : int, default=0
        Sobol scrambling seed.
    closure_min : float, default=None
        Smallest magnitude an unconstrained closure leg may take, imposed as an exact interval in :math:`x`
        (:func:`_closure_x_floor`). It floors the bispectrum's closure leg :math:`\mathbf K_3`, which is derived,
        unconstrained, and carries a power spectrum through :math:`P_5^{(N)}`'s shot lines -- see ``closure_min`` on
        :func:`_bb_tie_terms`. Unfloored the block does not settle: 2.974e24 / 3.091e24 / 3.163e24 / 3.249e24 at
        ``order5`` 8 / 12 / 16 / 24, still rising 2.7% per step, against a constant theory that gives exactly
        :math:`1/V` at every order. ``None`` takes :func:`_closure_floor` of :math:`1/` ``geometry.inverse_volume`` of
        the two field groups, the fundamental of the volume the block is normalised in; ``0.`` switches it off.

    Returns
    -------
    out : list of list of array
        ``out[i][j]`` is the block for multipoles ``rows['ells'][i]`` and ``columns['ells'][j]``, shape
        ``(nbins_rows, nbins_columns)``.
    """
    k, k1, k2 = rows['k'][:, None], columns['k'][0][None, :], columns['k'][1][None, :]
    fields = tuple(rows['fields']) + tuple(columns['fields'])
    # floor on the free closure leg K3, at the fundamental of the block's volume by default
    if closure_min is None:
        closure_min = _closure_floor(1. / geometry.inverse_volume(rows['fields'], columns['fields']))
    x_floor = _closure_x_floor(k1, k2, closure_min)
    # quadrature axes: mu1, x, phi2 for the triangle, then (mu, phi) for the power spectrum's direction
    kinds = 'm{}pmp'.format('m' if x_floor is None else 'M')
    nodes, weights = quad_nodes(kinds, order, size=size, seed=seed)

    def term(node, _x_floor=x_floor):
        x, x_jacobian = _map_axis(node[1], _x_floor, jnp.shape(k1 * k2))
        # the triangle: leg 1 at azimuth zero, leg 2 at cosine x and azimuth phi2 about it, K3 closing it
        khat1 = jnp.broadcast_to(_dirhat(node[0], 0.), jnp.shape(x) + (3,))
        khat2 = _bhat(khat1, x, node[2])
        khat = _dirhat(node[3], node[4])
        K1, K2 = k1[..., None] * khat1, k2[..., None] * khat2
        K3 = -K1 - K2
        kvec = k[..., None] * khat
        # P_5^(N)(k, -k, K1, K2, K3) / V^(5), notes Eqs. (51), (57), (90)
        return (spectra.five_point_shot(fields, kvec, K1, K2, K3) * x_jacobian
                * geometry.inverse_volume(rows['fields'], columns['fields'])), khat, khat1, khat2

    # coincidences pair a power-spectrum point with a bispectrum one: grouped (b e)(a c d), up to two merges
    (field_a, field_b), (field_c, field_d, field_e) = rows['fields'], columns['fields']
    rho = (geometry.shot_ratios((field_b, field_e), (field_a, field_c, field_d), degree=2)
           if geometry.shot_windows else None)
    return _run_shot(term, nodes, weights, batch_size, (len(rows['k']), columns['k'].shape[1]),
                     rows['ells'], columns['ells'], 2, 3, rho)


# ======================================================================================
# Cov[B, B]
# ======================================================================================

def _block_bb_ppp(spectra, rows, columns, geometry, order, count=None, closure_min=None):
    r"""Gaussian ``Cov[B, B]`` (``PPP``) in the periodic box: six ways to pair the two triangles' legs, two radial
    deltas each.

    .. math::
        {\rm Cov}^{PPP}[B_{\ell_1\ell_2L}(k_1, k_2), B_{\ell'_1\ell'_2L'}(k'_1, k'_2)]
        = N N' H^2 H'^2\, V \sum_{(\alpha, \beta)}
          \int \frac{d\mu_1}{2} \int \frac{dx\, d\phi}{4\pi}
          S_{\ell_1\ell_2L}(\hat k_1, \hat k_2, \hat n)\, S_{\ell'_1\ell'_2L'}(\hat k_\alpha, \hat k_\beta, \hat n)
          \frac{W(k_\alpha, k'_1)}{\tilde N_{\rm mode}(k_\alpha, k'_1)}
          \frac{W(k_\beta, k'_2)}{\tilde N_{\rm mode}(k_\beta, k'_2)}
          P^{(N)}_{f_\alpha f'_1}(\mathbf k_\alpha) P^{(N)}_{f_\beta f'_2}(\mathbf k_\beta)
          P^{(N)}_{f_\gamma f'_3}(\mathbf k_\gamma)

    with :math:`N H^2 = N_{\ell_1\ell_2L} H^2_{\ell_1\ell_2L}`, :math:`(\alpha, \beta)` the six ordered pairs of
    distinct unprimed legs tied to primed legs 1 and 2 (:math:`\mathbf k'_1 = \mathbf k_\alpha`,
    :math:`\mathbf k'_2 = \mathbf k_\beta`) and :math:`\gamma` the remaining one. This is notes Eq. (66) (Sec. II E 1),
    projected as arXiv:1908.06234 Eq. (49) (notes Eq. (140)) and its six terms, Eq. (B7), with :math:`H^2 H'^2` and not
    the appendix's :math:`H H'` (notes Sec. III I, item 1). The prefactor is :math:`1/V` before the deltas are resolved,
    not :math:`1/V^2` (notes Eqs. (66)-(68)); ``1 / geometry.inverse_volume`` is the :math:`V` above.

    The four pairings that tie the closure leg (``2 in (alpha, beta)``, 0-based) carry one window on the continuous
    :math:`k_3`, solved as an interval in :math:`x` (:func:`_window_interval`); the other is a bin selector.

    Parameters
    ----------
    spectra : Spectra
        Connected spectra from ``theory`` and the discreteness-dressed :math:`P^{(N)}`, :math:`B^{(N)}`,
        :math:`T^{(N)}`, :math:`P_5^{(N)}` built from them, keyed by field tuple.
    rows : dict
        Row observable group, as built by :func:`_group`: ``fields`` (field tuple), ``k`` (bin centres, shape
        ``(nbins,)`` for a power spectrum, ``(2, nbins)`` for a bispectrum), ``dk`` (bin widths, ``(nbins,)``),
        ``edges`` (``(nbins, 2)`` or ``(nbins, 2, 2)``) and ``ells`` (list of :math:`\ell`, or of
        :math:`(\ell_1, \ell_2, L)` for a bispectrum).
    columns : dict
        Column observable group, same layout as ``rows``. Here two bispectra, ``rows['fields'] = (a, b, c)``,
        ``columns['fields'] = (a', b', c')``.
    geometry : BoxGeometry
        The periodic box: :math:`1/V` and Eq. (47)'s :math:`1/\tilde N_{\rm mode}` (``pair_weight``, magnitudes only).
    order : int
        Quadrature order: Gauss-Legendre nodes per cosine axis and midpoint nodes per azimuth (:func:`quad_nodes`).
    count : callable, default=None
        Number of grid modes in a shell (:class:`ModeCount`); ``None`` uses ``geometry.count``, or the continuum count
        :math:`4\pi k^2 \Delta k V / (2\pi)^3` of Eq. (43) if that is ``None`` too.
    closure_min : float, default=None
        Smallest magnitude an unconstrained closure leg may take, imposed as an exact interval in :math:`x`
        (:func:`_closure_x_floor`). It floors the unprimed closure leg in the two pairings that leave it unconstrained
        -- the ones where leg 2 (0-based) is neither tied leg. All six evaluate a power spectrum on it, but the other
        four tie it into a primed bin, which already bounds it below. Left to run to zero it makes the integrand go as
        :math:`k_3^{-0.5}`: finite, but a square-root branch point, and the block then converges as a slow power of
        ``order`` rather than settling -- 5.79e20 to 6.45e20 between ``order3`` 8 and 48, still moving 1.7% per step,
        where the same block with a *constant* theory is exact at order 8. The floor is solved, not masked: the branch
        point is exactly where the weight is. ``None`` takes :func:`_closure_floor` of the volume the block is
        normalised in, which is the fundamental below which the estimator has no modes.

    Returns
    -------
    out : list of list of array
        ``out[i][j]`` is the block for multipoles ``rows['ells'][i]`` and ``columns['ells'][j]``, shape
        ``(nbins_rows, nbins_columns)``.
    """
    # the two triangles' binned legs, unprimed along the rows and primed along the columns
    k1_rows, k2_rows = rows['k'][0][:, None], rows['k'][1][:, None]
    k1_columns, k2_columns = columns['k'][0][None, :], columns['k'][1][None, :]
    dk_columns = columns['dk'][None, :]
    unprimed, primed = rows['fields'], columns['fields']
    shape = (rows['k'].shape[1], columns['k'].shape[1])
    if closure_min is None:
        closure_min = _closure_floor(1. / geometry.inverse_volume(unprimed, primed))
    out = None
    # the six ordered pairs (alpha, beta) of unprimed legs tied to primed legs 0 and 1, notes Eq. (66)
    for alpha, beta in ((0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)):
        closure_tied = 2 in (alpha, beta)
        if closure_tied:
            # The closure leg carries one of the two windows; the other is a bin selector.
            slot = 0 if alpha == 2 else 1
            k_tie = (k1_columns, k2_columns)[slot]
            x_lower, x_upper = _window_interval(k1_rows, k2_rows, k_tie, dk_columns)
            other_row, other_column = (beta if alpha == 2 else alpha), (1 - slot)
            selector = (np.abs((k1_rows, k2_rows)[other_row] - (k1_columns, k2_columns)[other_column])
                        < dk_columns / 2.)
            if not ((x_upper > x_lower) & selector).any():
                continue
            nodes, weights = quad_nodes('mMp', order)
        else:
            # both tied legs binned: two bin selectors
            selector = ((np.abs((k1_rows, k2_rows)[alpha] - k1_columns) < dk_columns / 2.)
                        & (np.abs((k1_rows, k2_rows)[beta] - k2_columns) < dk_columns / 2.))
            if not selector.any():
                continue
            # Nothing ties the closure leg here, and a power spectrum sits on it: place the
            # quadrature above `closure_min` rather than let it run to k_3 = 0. Solved, not
            # masked -- the branch point is exactly where the weight is.
            x_lower = jnp.clip((closure_min**2 - k1_rows**2 - k2_rows**2) / (2. * k1_rows * k2_rows), -1., 1.)
            x_upper = None
            nodes, weights = quad_nodes('mMp', order)

        def term(node, _alpha=alpha, _beta=beta, _x_lower=x_lower, _x_upper=x_upper, _selector=selector,
                 _closure_tied=closure_tied):
            mu = jnp.broadcast_to(node[0], shape)
            # x on the closure leg's bin interval, or above its floor
            if _closure_tied:
                x = _x_lower + (_x_upper - _x_lower) * node[1]
                x_jacobian = jnp.where(_x_upper > _x_lower, (_x_upper - _x_lower) / 2., 0.)
            else:
                x = jnp.broadcast_to(_x_lower + (1. - _x_lower) * node[1], shape)
                x_jacobian = (1. - _x_lower) / 2.
            legs = _triangle(k1_rows, k2_rows, mu, x, node[2])
            knorms = [jnp.linalg.norm(leg, axis=-1) for leg in legs]
            # the two W / N_mode of the ties, and the prefactor V (1 / V before the deltas, notes Eqs. (66)-(68))
            weight = (x_jacobian * _selector * geometry.pair_weight(knorms[_alpha], k1_columns, dk_columns, count)
                      * geometry.pair_weight(knorms[_beta], k2_columns, dk_columns, count)
                      / geometry.inverse_volume(unprimed, primed))
            # Unprimed leg `_alpha` is tied to primed leg 0, `_beta` to primed leg 1, and whichever is
            # left to primed leg 2; each tie is one cross power spectrum at the unprimed momentum.
            gamma = 3 - _alpha - _beta
            value = weight * (spectra.power_shot((unprimed[_alpha], primed[0]), legs[_alpha])
                              * spectra.power_shot((unprimed[_beta], primed[1]), legs[_beta])
                              * spectra.power_shot((unprimed[gamma], primed[2]), legs[gamma]))
            khats = [leg / jnp.clip(knorm, 1e-30, None)[..., None] for leg, knorm in zip(legs, knorms)]
            # the primed triangle's legs are the tied unprimed ones
            return value, khats[0], khats[1], khats[_alpha], khats[_beta]

        # project (notes Eq. (140)) and sum the pairings
        block = _run(term, nodes, weights, None, shape, rows['ells'], columns['ells'], 3, 3)
        out = block if out is None else [[out_entry + block_entry for out_entry, block_entry in zip(out_row, block_row)]
                                         for out_row, block_row in zip(out, block)]
    return out


def _tie_window_table(geometry, uedges, pedges, groups, window_ells):
    r"""Window tables :math:`Q_{\mathcal W}(k_i, k'_j)` for a tie between two *binned* legs, one per unprimed window
    multipole.

    .. math::
        \frac{W(k_i, k'_j)}{\tilde N_{\rm mode}(k_i, k'_j)}
        \;\to\; \sum_{\ell_1} (2\ell_1 + 1)(-1)^{\ell_1/2}\, Q_{\ell_1 0}(k_i, k'_j)\, \mathcal{L}_{\ell_1}(\mu_i)

    The box ties two binned legs with :math:`\delta_D(k_i \mp k'_j)`, and :func:`_bb_tie_terms` consumes it as the hard
    selector ``|k_i - k'_j| < dk'/2`` times arXiv:1908.06234 Eq. (47)'s mode count (notes Eq. (132)). That selector is
    the delta, and a survey does not have one: the window replaces it by :math:`Q_{\mathcal W}`, which is dense in the
    two bins. Returned here is the same expansion the ``PP`` block uses (notes Eqs. (105), (106)),

    .. math::
        Q_{\mathcal W}(k_i, k'_j) = \sum_{\ell_1 \ell_2} Q_{\ell_1 \ell_2}(k_i, k'_j)\,
            \mathcal L_{\ell_1}(\mu)\, \mathcal L_{\ell_2}(\mu'),

    **but with the primed index held at** :math:`\ell_2 = 0`, so the caller supplies one line-of-sight cosine, the
    unprimed tied leg's, at each quadrature node. It occupies exactly the slot ``_inv_nmode * sel`` did, with the same
    normalisation -- which is what :func:`_block_pp_gaussian_window` rests on, validated there against
    :mod:`jaxpower.cov2`.

    **Why the primed index is zero.** notes Eq. (74) splits the box's tie into a radial delta and an angular one, and
    says that replacing the delta by :math:`Q_{\mathcal W}` does both at once: it substitutes the radial coupling *and*
    gives back the angular integral the delta had removed. A tie term cannot take the second half -- the trispectrum has
    support only on the closed configuration, so the tie direction stays pinned at :math:`\hat k'_j = -\hat k_i` (notes
    Sec. II E 5 a). What is computed here is therefore the *orientation-averaged* redistribution, notes Eq. (83): how
    the tie's total weight, which is :math:`1/V_{\rm tie}` whatever the bins, is shared out over the primed bins by the
    spread of :math:`|k_i + q|` as :math:`q` runs over the window's support. That average over :math:`\hat k'_j` is what
    sets :math:`\ell_2 = 0`.

    **What happens if it is not.** Summing :math:`\ell_2` over ``window_ells`` as well, with :math:`\mu'` sampled at the
    pinned direction instead of averaged, is wrong by a factor of about four, and not subtly: for an isotropic window
    the stored multipole is the monopole alone, the 3j-squared of notes Eq. (106) then forces :math:`\ell_1 = \ell_2`,
    and :math:`\sum_\ell (2\ell+1) \mathcal L_\ell(\mu) \mathcal L_\ell(\mu')` at :math:`\mu' = \mu` is a truncated
    :math:`\delta(\mu - \mu')` rather than a window. Measured on ``claude_cov3_window/box_limit.py --term PT``: 3.99
    against the 1.027 the unwindowed tie gives.

    **What this does not repair.** The tie's *direction* stays exact -- the primed leg vector is still set to
    :math:`\pm` the unprimed one, so the trispectrum is evaluated on the ridge where it is a peak rather than over the
    ridge's width. That is deliberate, and :func:`_block_bb_pt_window` says why at length: an :math:`m = 0`
    double-Legendre kernel cannot localise a direction, so freeing the tie is not an option here. What is repaired is
    the *magnitude* mismatch, the part the paper's own top-hat represents and the part a bin can see.

    Parameters
    ----------
    geometry : SurveyGeometry
        The survey window: ``window2`` (two-anchor covariance-window multipoles keyed by field groups), ``cache``,
        ``shot_windows``.
    uedges, pedges : array
        The two tied legs' own bin edges, shape ``(nbins, 2)`` and ``(nbinsp, 2)``: the caller picks the leg out of the
        bispectrum bin's ``(nbins, 2, 2)`` edge array.
    groups : tuple
        The two field groups of the pairing's window, possibly with merged entries. Equal sizes (by points, a merged
        entry counting two) use the window as ``(window2, window2)``, mixed sizes (``PT``'s pair against a quadruple) as
        ``window2``.
    window_ells : tuple
        Unprimed window multipoles :math:`\ell_1`.

    Returns
    -------
    tables : list of tuple
        ``(ell1, table)``, ``table`` of shape ``(nbins, nbinsp)``, real, already multiplied by
        :math:`(2\ell_1 + 1)(-1)^{\ell_1/2}`.
    """
    # by points, not entries: a merged entry is two points (and a merged group's label may be a bare string)
    npoints = [sum(len(entry) if isinstance(entry, tuple) else 1 for entry in group) for group in groups[:2]]
    window = (geometry.window2, geometry.window2) if npoints[0] == npoints[1] else geometry.window2
    tables = []
    # Q_{ell1 0}(k_i, k'_j) times (2 ell1 + 1) i^ell1, one per unprimed window multipole
    for ell1 in window_ells:
        block = compute_spectrum2_covariance_window_block(
            window, np.asarray(uedges), np.asarray(pedges), ell1, 0,
            fields1=_lookup_label(groups[0]), fields2=_lookup_label(groups[1]), cache=geometry.cache)
        tables.append((ell1, np.asarray(block).real * (2 * ell1 + 1) * (-1)**(ell1 // 2)))
    return tables


def _bb_tie_terms(spectra, rows, columns, geometry, order, sign, kind, batch_size=None, count=None,
                  pairs=None, tie_volume=None, closure_min=None, qmin=None, qwidth=0.,
                  tie_window=True, window_ells=(0, 2, 4)):
    r"""The nine leg pairings of the ``BB`` and ``PT`` terms, which differ only in ``sign`` and the inner product.

    .. math::
        {\rm Cov}^{X}[B_{\ell_1\ell_2L}(k_1, k_2), B_{\ell'_1\ell'_2L'}(k'_1, k'_2)]
        = N N' H^2 H'^2 \sum_{i,j} \int d\Omega_5\,
          S_{\ell_1\ell_2L}(\hat k_1, \hat k_2, \hat n)\, S_{\ell'_1\ell'_2L'}(\hat k'_1, \hat k'_2, \hat n)\,
          \frac{W(k_i, k'_j)}{\tilde N_{\rm mode}(k_i, k'_j)}\, I^X_{ij},

    .. math::
        I^{BB}_{ij} = B^{(N)}_{f_i f_{r_1} f_{r_2}}(\mathbf k_i, \mathbf k_{r_1}, \mathbf k_{r_2})\,
                      B^{(N)}_{f'_j f'_{s_1} f'_{s_2}}(\mathbf k'_j, \mathbf k'_{s_1}, \mathbf k'_{s_2}),
        \qquad \mathbf k'_j = +\mathbf k_i,

    .. math::
        I^{PT}_{ij} = P^{(N)}_{f_i f'_j}(\mathbf k_i)\,
                      T^{(N)}_{f_{r_1} f_{r_2} f'_{s_1} f'_{s_2}}(\mathbf k_{r_1}, \mathbf k_{r_2},
                      \mathbf k'_{s_1}, \mathbf k'_{s_2}),
        \qquad \mathbf k'_j = -\mathbf k_i,

    with :math:`(r_1, r_2)`, :math:`(s_1, s_2)` each triangle's untied legs and :math:`d\Omega_5` the five angles left
    once the tie is resolved. ``sign = +1`` is ``BB``, whose delta is :math:`\delta_D(k_i - k'_j)`; ``sign = -1`` is
    ``PT``, with :math:`\delta_D(k_i + k'_j)` -- the relative orientation of the two triangles matters in ``PT``, since
    it enters :math:`T^{(N)}` through sums like :math:`k_r + k'_s`. This is notes Eqs. (69) and (71) (Sec. II E 2, 3),
    projected as arXiv:1908.06234 Eqs. (B8) and (B9) (notes Eqs. (143), (147)), from the paper's Eqs. (31), (32) (notes
    Eqs. (141), (145)), with :math:`H^2 H'^2` in :math:`M` (notes Sec. III I, item 1). :math:`W/\tilde N_{\rm mode}` is
    the paper's Eqs. (45)-(47) (notes Eq. (132)), a bin selector on a binned leg and an exact interval on a continuous
    one. Under a window, ``tie_volume`` and ``tie_window`` turn the same routine into the windowed ``PT`` and ``BB`` tie
    terms (notes Eqs. (81), (82)).

    The pairing indices ``(i, j)`` are 0-based here and in ``pairs``: the paper's :math:`(i + 1, j + 1)`, leg 2 being
    the closure leg. Three geometries cover the nine:

    * ``i`` any, ``j in (0, 1)`` (case A) -- the unprimed triangle is built in the standard way and the primed one hangs
      off the tied leg. Six terms.
    * ``i in (0, 1)``, ``j = 2`` (case B) -- the roles swap, the *primed* triangle is the standard one and its closure
      leg is what the unprimed triangle hangs off. Two terms.
    * ``i = j = 2`` (case C) -- both closure legs are tied, so the primed triangle's first leg is forced to the paper's
      :math:`k_\alpha = k_1 + k_2 - k'_2` (``BB``) or :math:`-k_\beta = -(k_1 + k_2 + k'_2)` (``PT``), notes Eqs. (142),
      (146), and its magnitude carries the window. One term.

    The quadrature axes are :math:`\mu_1`, :math:`x` and :math:`\phi` for the standard triangle, then the cosine
    :math:`y` of the derived leg to the tie and its azimuth about it. Axis 1 and axis 3 are each an exact bin interval,
    an exact floor on a closure magnitude, or free; a mapped axis (``'M'``, on :math:`[0, 1]`) serves the first two
    alike (:func:`_map_axis`).

    ``BB`` writes each bispectrum on its *own* triangle with its own triangle's field labels, tied leg first. The Wick
    contractions produce factors that mix unprimed and primed labels, e.g. :math:`B_{a b b'}(k_1, k_2, k'_2)`; on the
    delta support the two agree for one tracer, so this is exact for an auto-covariance and an approximation otherwise,
    through the field-dependent shot-noise pieces of :math:`B^{(N)}` and, under a window, through the field groups
    (own-triangle :math:`(abc)(a'b'c')` rather than the mixed Wick triples). See notes Sec. II E 2, "Note the two
    organizations of the BB term". ``PT``'s groups are the tied pair :math:`(f_i f'_j)` against the four untied legs.

    With ``geometry.shot_windows`` and a ``tie_volume``, each line of the inner product (the pieces of
    :meth:`Spectra.bispectrum_shot_parts`, or of :meth:`Spectra.power_shot_parts` times
    :meth:`Spectra.trispectrum_shot_parts`) is weighted by the window of its own points: the merged groups' tie volume,
    as a ratio to the plain one, or, for a tie between two binned legs, their own :func:`_tie_window_table`, prebuilt in
    a :class:`_ShotTables` outside the traced integrand (notes App. A 4).

    Parameters
    ----------
    spectra : Spectra
        Connected spectra from ``theory`` and the discreteness-dressed :math:`P^{(N)}`, :math:`B^{(N)}`,
        :math:`T^{(N)}`, :math:`P_5^{(N)}` built from them, keyed by field tuple.
    rows : dict
        Row observable group, as built by :func:`_group`: ``fields`` (field tuple), ``k`` (bin centres, shape
        ``(nbins,)`` for a power spectrum, ``(2, nbins)`` for a bispectrum), ``dk`` (bin widths, ``(nbins,)``),
        ``edges`` (``(nbins, 2)`` or ``(nbins, 2, 2)``) and ``ells`` (list of :math:`\ell`, or of
        :math:`(\ell_1, \ell_2, L)` for a bispectrum).
    columns : dict
        Column observable group, same layout as ``rows``. Here two bispectra, ``rows['fields'] = (a, b, c)``,
        ``columns['fields'] = (a', b', c')``.
    geometry : BoxGeometry or SurveyGeometry
        The box, or a survey window; with a survey window ``tie_volume`` must be given.
    order : int
        Quadrature order: Gauss-Legendre nodes per cosine axis and midpoint nodes per azimuth (:func:`quad_nodes`).
    sign : float
        ``+1.`` for ``BB`` (:math:`k'_j = +k_i`), ``-1.`` for ``PT`` (:math:`k'_j = -k_i`).
    kind : str
        ``'BB'`` or ``'PT'``: which inner product, and which field groups.
    batch_size : int, default=None
        Quadrature nodes evaluated per jitted batch; ``None`` evaluates them all at once.
    count : callable, default=None
        Number of grid modes in a shell (:class:`ModeCount`); ``None`` uses ``geometry.count``, or the continuum count
        :math:`4\pi k^2 \Delta k V / (2\pi)^3` of Eq. (43) if that is ``None`` too.
    pairs : list of tuple, default=None
        Restrict the sum to these 0-based pairings ``(i, j)``, the way ``tie_legs`` restricts the windowed ``BB``. The
        block is the sum over all nine; a subset is a diagnostic, not an answer. ``None`` takes all nine.
    tie_volume : callable, default=None
        ``tie_volume(first_fields, second_fields) -> V``, the volume Eq. (47)'s mode count is taken in. ``None`` is the
        periodic box, where it is ``geometry``'s own. A survey passes the *integrated tie strength*
        :math:`1 / Q_{\mathcal W}(s \to 0)` of the two field groups instead (:func:`_tie_volume`), which is what turns
        this routine -- unchanged otherwise -- into the exact vector-tie treatment of a windowed block: the tie is
        consumed as a vector, and the window enters only through how much volume it leaves the tie. What that neglects
        is the finite width of the window's ridge, which the box makes a delta and no box-limit test can therefore see.
    closure_min : float, default=None
        Smallest magnitude an *unconstrained* closure leg may take. Every pairing evaluates a power spectrum on at least
        one closure leg -- through :math:`B^{(N)}`'s shot line for ``BB``, through the trispectrum's untied legs for
        ``PT`` -- and where nothing bounds that leg it runs to zero. There :math:`P(k_3) \sim k_3^{-1.5}` meets the
        ``x``-measure's :math:`k_3 dk_3 / (k_1 k_2)`, leaving :math:`k_3^{-0.5}`: integrable once, **divergent twice**,
        and ``(2, 2)`` is the twice -- it locks the two closure legs to each other, so both bispectra squeeze on the
        same soft leg and the integrand carries :math:`P(k_3)^2`.

        Measured on the box ``BB`` block at one bin, over ``order5`` 8 / 16 / 24 / 32:

        ==========  =========  =========  =========  =========
        variant     8          16         24         32
        ==========  =========  =========  =========  =========
        floored     1.348e21   1.418e21   1.428e21   1.426e21
        free        1.695e21   2.301e21   2.850e21   3.376e21
        ==========  =========  =========  =========  =========

        -- the free column still rising 18% per step at order 32 and already 2.4x the floored one, the floored column
        settled to 0.12%. With a *constant* theory both are flat to four digits, which is what says this is the spectral
        edge and not the geometry. A box-limit ratio hides all of it, because the windowed block diverges in step with
        the box one.

        Four pairings already bound their closure leg and are left alone: case A with ``i = 2`` and case B tie it into a
        bin through :func:`_window_interval`. The rest are floored here -- the standard triangle's own closure leg, and
        the *derived* triangle's, whose magnitude :math:`k_{\rm tie}^2 + k_o^2 + 2 k_{\rm tie} k_o y` makes the free
        cosine ``y`` the axis to solve on. In case C both closure legs are the tie, so flooring the unprimed one floors
        both.

        The estimator these stand for is finite because its closure leg is a mesh mode, and that is the floor: nothing
        below the fundamental exists to be averaged. ``None`` derives it (:func:`_closure_floor`) from the volume the
        pairing is weighted in -- the box's, or the pairing's own field grouping's tie volume under a window -- which is
        the right one in both paths and is what every caller wants. ``0.`` switches the floors off exactly, reproducing
        the free axis node for node, which is how the table above was measured.

        Every floor is an exact interval with the quadrature placed inside, never a mask on a fixed grid; a mask would
        converge as :math:`1/n` on exactly the edge that carries the integrand's weight.
    qmin : float, default=None
        ``PT`` only: the floor below which the trispectrum's internal pair and triple sums are masked out
        (:func:`_soft_momentum_mask`). The tie fixes :math:`k_i + k'_j` and nothing else, so every *other* internal
        momentum is off shell and free to vanish, taking :math:`P(q)/q^2` with it. Unmasked, the block does not converge
        at all: with the tree theory it runs 3.230e28 / 1.463e28 / 8.308e27 / 5.349e27 at ``order5`` 8 / 12 / 16 / 20, a
        clean :math:`{\rm order}^{-2}`, while a constant theory is flat to four digits. Masked at the fundamental it
        settles.

        Unlike the closure floors this *is* a mask, because the excluded region is a union of surfaces in five angles
        and there is no interval to solve for. It therefore converges as :math:`1/n` rather than spectrally -- which is
        still a convergence, against none.

        ``None`` uses the same fundamental the closure legs are floored at, on the same argument: an internal momentum
        is a mesh mode too. ``0.`` masks nothing, which is how the numbers above were measured.
    qwidth : float, default=0.
        Width of a smooth edge on that mask, as a fraction of ``qmin``; ``0.`` is a hard cut. A hard cut is the honest
        statement of the physics and is the default. The cost it carries is the discontinuity: the block converges as
        :math:`1/n` rather than spectrally, and the residue leaks into the otherwise exact isotropy identity of
        ``test_isotropic_kills_b000_b202`` through :func:`_frame`, whose azimuth origin for a derived leg is chosen by a
        line-of-sight-dependent branch.

        **A taper does not buy them back, and this was measured rather than assumed.** On the box block at one bin, over
        ``order5`` 8 / 12 / 16 / 24:

        ========  ============  =============  ==============
        qwidth    limit         change at 24   isotropy leak
        ========  ============  =============  ==============
        0         2.458e21      0.0117         2.10e-3
        0.5       2.126e21      0.0272         2.42e-3
        1.0       1.840e21      0.0074         2.88e-3
        2.0       1.418e21      0.0014         4.34e-3
        ========  ============  =============  ==============

        The taper costs 13% to 42% of the block, and the leak it was meant to cure gets *worse* with it, monotonically.
        That is not a paradox: widening the ramp gives the frame's line-of-sight dependence more support to act on,
        rather than less. Only the convergence rate improves, and only at widths where the bias is already unusable.
        ``qwidth`` is kept so the dead end stays measured instead of being tried again.
    tie_window : bool, default=True
        With a directional geometry (a survey window), replace the box's bin-overlap selector of the four pairings that
        tie two binned legs (``i, j < 2``) by the dense :func:`_tie_window_table`, evaluated at the unprimed tied leg's
        line-of-sight cosine (the primed one is averaged over, :math:`\ell_2 = 0`). The selector is dropped entirely
        rather than multiplied in: :math:`Q_{\mathcal W}` already carries the bin overlap, and keeping it would
        re-impose the delta the window is there to remove. Ignored for the box.
    window_ells : tuple, default=(0, 2, 4)
        Window multipoles :math:`\ell_1` summed on the *unprimed* tied leg when ``tie_window`` applies; the primed one
        is held at zero, see :func:`_tie_window_table`.

    Returns
    -------
    out : list of list of array
        ``out[i][j]`` is the block for multipoles ``rows['ells'][i]`` and ``columns['ells'][j]``, shape
        ``(nbins_rows, nbins_columns)``.
    """
    unprimed, primed = rows['fields'], columns['fields']
    # the two triangles' binned legs, unprimed along the rows and primed along the columns
    k_rows = [rows['k'][0][:, None], rows['k'][1][:, None]]
    k_columns = [columns['k'][0][None, :], columns['k'][1][None, :]]
    dk_rows, dk_columns = rows['dk'][:, None], columns['dk'][None, :]
    shape = (rows['k'].shape[1], columns['k'].shape[1])
    out = None

    for i in range(3):
        for j in range(3):
            # `pairs` restricts the nine leg pairings the way `tie_legs` restricts the windowed
            # BB. The block is the sum over all of them; a subset is a diagnostic, not an answer.
            if pairs is not None and (i, j) not in pairs:
                continue
            untied_rows = [index for index in range(3) if index != i]
            untied_columns = [index for index in range(3) if index != j]
            # the pairing's two field groups: each triangle with its tied leg first (BB), or the tied pair against the
            # four untied legs (PT)
            if kind == 'BB':
                groups = ((unprimed[i],) + tuple(unprimed[index] for index in untied_rows),
                          (primed[j],) + tuple(primed[index] for index in untied_columns))
            else:
                groups = ((unprimed[i], primed[j]),
                          tuple(unprimed[index] for index in untied_rows)
                          + tuple(primed[index] for index in untied_columns))
            # the volume Eq. (47)'s mode count is taken in: the box's, or the groups' tie volume under a window
            volume = geometry.volume if tie_volume is None else tie_volume(*groups)
            # With shot windows, each line of the inner product is weighted by the window of its own points: the merged
            # groups' tie volume (a ratio to the plain one) or, for a tie between two binned legs, their own table.
            shot_lines = geometry.shot_windows and tie_volume is not None
            if tie_volume is None:
                pair_weight = partial(geometry.pair_weight, count=count)
            else:
                pair_weight = partial(_inv_nmode, volume=volume, count=count)
            # the floors on free closure legs and (PT only) on the trispectrum's internal momenta
            closure_kmin = _closure_floor(volume) if closure_min is None else closure_min
            soft_kmin = (_closure_floor(volume) if qmin is None else qmin) if kind != 'BB' else None
            # Axis 1 carries the standard triangle's shape, axis 3 the derived leg's
            # direction. Each is either an exact bin interval, an exact floor on a closure
            # magnitude, or free -- and a mapped axis ('M', on [0, 1]) serves the first two
            # alike. `closure_kmin` is None only when a caller switches the floors off.
            x_lower = x_upper = selector = tie_table = None
            if j < 2:                                                            # case A
                if i < 2:
                    selector = np.abs(k_rows[i] - k_columns[j]) < dk_columns / 2.
                    if tie_window and geometry.directional:
                        # Both tied legs are binned, so the box's delta is the `selector` top-hat and
                        # the window's replacement is a dense Q_W over the same two bins. The
                        # selector is dropped entirely rather than multiplied in: Q_W already
                        # carries the bin overlap, and keeping `selector` would re-impose the delta
                        # the window is there to remove.
                        tie_table = _tie_window_table(geometry, rows['edges'][:, i, :],
                                                      columns['edges'][:, j, :], groups, window_ells)
                        if shot_lines:
                            # built here, outside the traced integrand: FFTLog's setup cannot run under jit
                            tie_table = _ShotTables(lambda merged, _i=i, _j=j: _tie_window_table(
                                geometry, rows['edges'][:, _i, :], columns['edges'][:, _j, :], merged, window_ells),
                                groups, tie_table, _tie_merged_variants(spectra, kind, groups))
                    elif not selector.any():
                        continue
                    # The unprimed closure leg is free here, and carries a power spectrum.
                    x_lower = _closure_x_floor(k_rows[0], k_rows[1], closure_kmin)
                    kinds = 'm{}p{}p'.format('m' if x_lower is None else 'M',
                                             'm' if closure_kmin is None else 'M')
                else:
                    # the unprimed closure leg is tied into primed bin j: an exact interval in x
                    x_lower, x_upper = _window_interval(k_rows[0], k_rows[1], k_columns[j], dk_columns)
                    if not (x_upper > x_lower).any():
                        continue
                    kinds = 'mMp{}p'.format('m' if closure_kmin is None else 'M')
            elif i < 2:                                                          # case B
                # the primed closure leg is tied into unprimed bin i: an exact interval in the primed x
                x_lower, x_upper = _window_interval(k_columns[0], k_columns[1], k_rows[i], dk_rows)
                if not (x_upper > x_lower).any():
                    continue
                kinds = 'mMp{}p'.format('m' if closure_kmin is None else 'M')
            else:                                                                # case C
                # Both closure legs are the tie, so flooring the unprimed one floors both.
                x_lower = _closure_x_floor(k_rows[0], k_rows[1], closure_kmin)
                kinds = 'm{}pMp'.format('m' if x_lower is None else 'M')
            nodes, weights = quad_nodes(kinds, order)

            # shot lines: the tie volume of a line's merged groups, as a ratio to the plain one
            volume_ratio = (lambda merged, _volume=volume: _volume / tie_volume(*merged)) if shot_lines else None

            def term(node, _i=i, _j=j, _x_lower=x_lower, _x_upper=x_upper, _selector=selector,
                     _pair_weight=pair_weight, _untied_rows=untied_rows, _untied_columns=untied_columns,
                     _closure_kmin=closure_kmin, _soft_kmin=soft_kmin, _qwidth=qwidth, _tie_table=tie_table,
                     _groups=groups, _volume_ratio=volume_ratio):
                mu = jnp.broadcast_to(node[0], shape)
                if _j < 2:                                                       # case A
                    # the standard unprimed triangle, x above its closure floor or in its closure bin
                    if _i < 2:
                        x, x_jacobian = _map_axis(node[1], _x_lower, shape)
                    else:
                        x = _x_lower + (_x_upper - _x_lower) * node[1]
                        x_jacobian = jnp.where(_x_upper > _x_lower, (_x_upper - _x_lower) / 2., 0.)
                    legs_rows = _triangle(k_rows[0], k_rows[1], mu, x, node[2])
                    # the primed triangle hangs off the tied leg, k'_j = sign * k_i
                    tie_leg = legs_rows[_i]
                    knorm_tie = jnp.linalg.norm(tie_leg, axis=-1)
                    tie_hat = sign * tie_leg / jnp.clip(knorm_tie, 1e-30, None)[..., None]
                    other = 1 - _j
                    # The primed closure leg is |tie + other leg|, so the free cosine is what decides
                    # whether it reaches zero: floor it on the same identity.
                    y, y_jacobian = _map_axis(node[3], _closure_x_floor(knorm_tie, k_columns[other], _closure_kmin),
                                              shape)
                    other_leg = k_columns[other][..., None] * _bhat(tie_hat, y, node[4])
                    legs_columns = [None, None, None]
                    legs_columns[_j], legs_columns[other] = sign * tie_leg, other_leg
                    legs_columns[2] = -legs_columns[0] - legs_columns[1]
                    if _tie_table is None:
                        # W / N_mode: the mode count, times the bin selector when both tied legs are binned
                        tie_weight = _pair_weight(knorm_tie, k_columns[_j], dk_columns) * (1. if _i == 2 else _selector)
                    else:
                        # The unprimed tied leg is `sign * tie_hat`, and its line-of-sight cosine
                        # is the only one the window sees here: the primed one is averaged over,
                        # which is `_tie_window_table`'s ell2 = 0. The stored multipoles are even,
                        # so the sign is immaterial numerically; it is written out because it is a
                        # property of the tie, not of the window.
                        mu_tie = sign * tie_hat[..., 2]

                        def tie_weight_of(tables):
                            # sum_ell1 Q_{ell1 0}(k_i, k'_j) L_ell1(mu_tie), notes Eqs. (74), (83)
                            total = 0.
                            for ell1, table in tables:
                                total = total + table * get_legendre(ell1)(mu_tie)
                            return total
                        tie_weight = tie_weight_of(_tie_table.plain if isinstance(_tie_table, _ShotTables)
                                                   else _tie_table)
                    tie_weight = tie_weight * x_jacobian * y_jacobian
                elif _i < 2:                                                     # case B
                    # the standard primed triangle, its x on the interval tying its closure leg into unprimed bin i
                    x_primed = _x_lower + (_x_upper - _x_lower) * node[1]
                    x_jacobian = jnp.where(_x_upper > _x_lower, (_x_upper - _x_lower) / 2., 0.)
                    legs_columns = _triangle(k_columns[0], k_columns[1], mu, x_primed, node[2])
                    tie_leg = legs_columns[2]
                    knorm_tie = jnp.linalg.norm(tie_leg, axis=-1)
                    tie_hat = sign * tie_leg / jnp.clip(knorm_tie, 1e-30, None)[..., None]
                    other = 1 - _i
                    # Mirror of case A: here the *unprimed* closure leg is the derived one.
                    y, y_jacobian = _map_axis(node[3], _closure_x_floor(knorm_tie, k_rows[other], _closure_kmin),
                                              shape)
                    other_leg = k_rows[other][..., None] * _bhat(tie_hat, y, node[4])
                    legs_rows = [None, None, None]
                    legs_rows[_i], legs_rows[other] = sign * tie_leg, other_leg
                    legs_rows[2] = -legs_rows[0] - legs_rows[1]
                    tie_weight = _pair_weight(k_rows[_i], knorm_tie, dk_rows) * x_jacobian * y_jacobian
                else:                                                            # case C
                    # the standard unprimed triangle, above its closure floor
                    x, x_jacobian = _map_axis(node[1], _x_lower, shape)
                    legs_rows = _triangle(k_rows[0], k_rows[1], mu, x, node[2])
                    knorm3 = jnp.linalg.norm(legs_rows[2], axis=-1)
                    tie_hat = sign * legs_rows[2] / jnp.clip(knorm3, 1e-30, None)[..., None]
                    # primed leg 1 at cosine y to the tie, on the interval that puts primed leg 0 in its bin
                    y_lower, y_upper = _window_interval(knorm3, k_columns[1], k_columns[0], dk_columns)
                    y = y_lower + (y_upper - y_lower) * node[3]
                    y_jacobian = jnp.where(y_upper > y_lower, (y_upper - y_lower) / 2., 0.)
                    column_leg2 = k_columns[1][..., None] * _bhat(tie_hat, y, node[4])
                    # primed leg 0 is forced by the closure tie (notes Eqs. (142), (146))
                    column_leg1 = -sign * legs_rows[2] - column_leg2
                    legs_columns = [column_leg1, column_leg2, -column_leg1 - column_leg2]
                    tie_weight = (_pair_weight(jnp.linalg.norm(column_leg1, axis=-1), k_columns[0], dk_columns)
                                  * y_jacobian * x_jacobian)
                # the unit vectors the two projections S_{ell1 ell2 L} need
                khat_rows = [leg / jnp.clip(jnp.linalg.norm(leg, axis=-1), 1e-30, None)[..., None]
                             for leg in legs_rows[:2]]
                khat_columns = [leg / jnp.clip(jnp.linalg.norm(leg, axis=-1), 1e-30, None)[..., None]
                                for leg in legs_columns[:2]]
                if _volume_ratio is not None:
                    # the lines of the inner product, each with its own merged groups and geometry weight
                    if kind == 'BB':
                        parts_rows = spectra.bispectrum_shot_parts(
                            (unprimed[_i],) + tuple(unprimed[index] for index in _untied_rows),
                            legs_rows[_i], *[legs_rows[index] for index in _untied_rows])
                        parts_columns = spectra.bispectrum_shot_parts(
                            (primed[_j],) + tuple(primed[index] for index in _untied_columns),
                            legs_columns[_j], *[legs_columns[index] for index in _untied_columns])
                        lines = [((_merge_group(_groups[0], merge_rows), _merge_group(_groups[1], merge_columns)),
                                  value_rows * value_columns)
                                 for (merge_rows, value_rows), (merge_columns, value_columns)
                                 in itertools.product(parts_rows, parts_columns)]
                    else:
                        untied_legs = ([legs_rows[index] for index in _untied_rows]
                                       + [legs_columns[index] for index in _untied_columns])
                        parts_tie = spectra.power_shot_parts((unprimed[_i], primed[_j]), legs_rows[_i])
                        parts_quad = spectra.trispectrum_shot_parts(
                            tuple(unprimed[index] for index in _untied_rows)
                            + tuple(primed[index] for index in _untied_columns), *untied_legs)
                        mask = _soft_momentum_mask(_soft_kmin, *untied_legs, qwidth=_qwidth)
                        lines = [((_merge_group(_groups[0], merge_tie), _merge_pairs(_groups[1], merge_quad)),
                                  value_tie * value_quad * mask)
                                 for (merge_tie, value_tie), (merge_quad, value_quad)
                                 in itertools.product(parts_tie, parts_quad)]
                    value = 0.
                    for merged, line in lines:
                        if isinstance(_tie_table, _ShotTables) and _j < 2 and _i < 2:
                            # a tie between two binned legs: the merged groups' own window table
                            weight = tie_weight_of(_tie_table.get(merged)) * x_jacobian * y_jacobian
                        else:
                            # otherwise the plain weight rescaled by the merged groups' tie volume
                            weight = tie_weight * _volume_ratio(merged)
                        value = value + weight * line
                    return value, khat_rows[0], khat_rows[1], khat_columns[0], khat_columns[1]
                if kind == 'BB':
                    # Eq. (B2): the tied leg leads each bispectrum, and each factor is written on
                    # its *own* triangle with its own triangle's field labels. The Wick
                    # contractions actually produce factors that mix unprimed and primed labels,
                    # e.g. B_{a b b'}(k1, k2, k2'); on the delta support the two agree for one
                    # tracer, so this is exact for an auto-covariance and an approximation
                    # otherwise, differing through the field-dependent shot-noise pieces of
                    # B^(N). See desi-cov3-notes/covariance.tex, "Note the two organizations of the BB
                    # term" -- the own-triangle form is what the multipole boxes there use.
                    inner = (spectra.bispectrum_shot(
                                 (unprimed[_i],) + tuple(unprimed[index] for index in _untied_rows),
                                 legs_rows[_i], *[legs_rows[index] for index in _untied_rows])
                             * spectra.bispectrum_shot(
                                 (primed[_j],) + tuple(primed[index] for index in _untied_columns),
                                 legs_columns[_j], *[legs_columns[index] for index in _untied_columns]))
                else:
                    # Eq. (B3): the tie is a cross power spectrum between the two estimators, and
                    # the four untied legs make one trispectrum.
                    untied_legs = ([legs_rows[index] for index in _untied_rows]
                                   + [legs_columns[index] for index in _untied_columns])
                    inner = (spectra.power_shot((unprimed[_i], primed[_j]), legs_rows[_i])
                             * spectra.trispectrum_shot(
                                 tuple(unprimed[index] for index in _untied_rows)
                                 + tuple(primed[index] for index in _untied_columns), *untied_legs)
                             * _soft_momentum_mask(_soft_kmin, *untied_legs, qwidth=_qwidth))
                return tie_weight * inner, khat_rows[0], khat_rows[1], khat_columns[0], khat_columns[1]

            # project (notes Eqs. (143), (147)) and sum the pairings
            block = _run(term, nodes, weights, batch_size, shape, rows['ells'], columns['ells'], 3, 3)
            out = block if out is None else [[out_entry + block_entry
                                              for out_entry, block_entry in zip(out_row, block_row)]
                                             for out_row, block_row in zip(out, block)]
    return out


class _ShotTables(object):
    r"""The tie-window tables of a pairing's merged group variants, all built at construction.

    The integrand that reads them is traced, and the tables' FFTLog setup cannot run under jit, so every variant a line
    can take (:func:`_tie_merged_variants`) is built up front.

    Parameters
    ----------
    build : callable
        ``build(merged) -> tables``, the :func:`_tie_window_table` of a merged group pair.
    groups : tuple
        The pairing's unmerged field groups.
    plain : list of tuple
        The tables of the unmerged groups, already built.
    variants : list of tuple
        The merged group pairs to build tables for; the unmerged one is served by ``plain``.
    """

    def __init__(self, build, groups, plain, variants):
        r"""See :class:`_ShotTables`."""
        self._groups, self.plain = tuple(groups), plain
        self._tables = {tuple(tuple(group) for group in merged): build(merged) for merged in variants
                        if tuple(tuple(group) for group in merged) != self._groups}

    def get(self, merged):
        r"""Return the tables of the merged group pair ``merged``: ``plain`` if it is the unmerged pairing.

        Parameters
        ----------
        merged : tuple
            A pair of field groups, as produced by :func:`_merge_group` / :func:`_merge_pairs`.

        Returns
        -------
        tables : list of tuple
            ``(ell1, table)`` as returned by :func:`_tie_window_table`.
        """
        merged = tuple(tuple(group) for group in merged)
        if merged == self._groups:
            return self.plain
        return self._tables[merged]


def _tie_merged_variants(spectra, kind, groups):
    r"""The merged group pairs a tie term's lines can take: those whose coincidences are not static zeros.

    For ``BB`` each triple merges nothing, or its tied leg (entry 0) with untied entry 1 or 2 -- the two cross
    coincidences of :math:`B^{(N)}` (notes Eq. (126)). For ``PT`` the tied pair merges or not (the constant of
    :math:`P^{(N)}`), and the untied quadruple merges nothing, one of its four cross pairs, or two disjoint cross pairs
    --
    the lines of :math:`T^{(N)}` (notes Eq. (127)). A merge is kept only if :meth:`Spectra.coincidence` of its fields is
    not a static zero (:func:`_static_zero`).

    Parameters
    ----------
    spectra : Spectra
        Supplies the coincidence amplitudes.
    kind : str
        ``'BB'`` or ``'PT'``.
    groups : tuple
        The pairing's two unmerged field groups, as built in :func:`_bb_tie_terms`.

    Returns
    -------
    variants : list of tuple
        ``(first_group, second_group)`` pairs, the unmerged one included.
    """
    def can_merge(group, pairs):
        # every merged pair must be able to coincide
        return all(not _static_zero(spectra.coincidence(group[i], group[j], scaled=False)) for i, j in pairs)
    first_group, second_group = tuple(groups[0]), tuple(groups[1])
    if kind == 'BB':
        # each triple: no merge, or its tied leg (entry 0) with untied entry 1 or 2
        options = [None, (0, 1), (0, 2)]
        return [(_merge_group(first_group, merge_first), _merge_group(second_group, merge_second))
                for merge_first in options for merge_second in options
                if (merge_first is None or can_merge(first_group, [merge_first]))
                and (merge_second is None or can_merge(second_group, [merge_second]))]
    # PT: the tied pair merged or not; the untied quadruple with no, one or two disjoint cross-pair merges
    quad_merges = [(), ((0, 2),), ((0, 3),), ((1, 2),), ((1, 3),), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
    return [(_merge_group(first_group, merge_tie), _merge_pairs(second_group, merge_quad))
            for merge_tie in (None, (0, 1)) for merge_quad in quad_merges
            if (merge_tie is None or can_merge(first_group, [merge_tie])) and can_merge(second_group, merge_quad)]


def _closure_x_floor(ka, kb, closure_min):
    r"""The smallest :math:`x = \hat k_a \cdot \hat k_b` with :math:`|k_a + k_b| \ge` ``closure_min``.

    .. math::
        x_{\rm floor} = {\rm clip}\left(\frac{k_{\rm min}^2 - k_a^2 - k_b^2}{2 k_a k_b}, -1, 1\right)

    This is :func:`_window_interval`'s identity with only a lower edge: the closure magnitude obeys
    :math:`k_c^2 = k_a^2 + k_b^2 + 2 k_a k_b x`, so a floor on it is an exact floor on ``x``.

    Parameters
    ----------
    ka, kb : array
        Magnitudes of the two legs whose sum is the closure leg.
    closure_min : float or None
        The floor on :math:`|k_a + k_b|`.

    Returns
    -------
    x_floor : array or None
        ``None`` when no floor is asked for, which the caller reads as "leave the axis free".
    """
    if closure_min is None:
        return None
    return jnp.clip((closure_min**2 - ka**2 - kb**2)
                    / jnp.clip(2. * ka * kb, 1e-30, None), -1., 1.)


def _soft_momentum_mask(qmin, *legs, qwidth=0.):
    r"""Which configurations keep every internal momentum of a trispectrum above ``qmin``.

    .. math::
        \Theta = \prod_{i < j} e(|\mathbf k_i + \mathbf k_j|)
                 \prod_{i < j < l} e(|\mathbf k_i + \mathbf k_j + \mathbf k_l|),

    with :math:`e(q)` the step :math:`q \ge q_{\rm min}`, or the C1 smoothstep :math:`t^2 (3 - 2t)`,
    :math:`t = {\rm clip}((q - q_{\rm min}) / (q_{\rm width} q_{\rm min}), 0, 1)`, when ``qwidth > 0``.

    The pair sums :math:`k_i + k_j` are the ``alpha``/``beta``/:math:`Z_2` denominators and the squeezed
    :math:`T \sim P(q)/q^2`; the triple sums are the :math:`F_3` recursion's :math:`1/|q_1 + q_2 + q_3|^2`, which on
    shell equals the fourth leg. Off shell -- which is what an untied leg of this quadrature is -- either can vanish.
    See :func:`_bb_tie_terms`'s ``qmin`` for what happens when they are not masked. The smoothstep restores the
    quadrature's rate at the price of removing more than the excluded region -- see :func:`_bb_tie_terms`'s ``qwidth``.

    Parameters
    ----------
    qmin : float or None
        The floor; ``None`` or ``0.`` masks nothing.
    *legs : array
        The trispectrum's leg vectors, shape ``(..., 3)``.
    qwidth : float, default=0.
        Ramp width as a fraction of ``qmin``; ``0.`` is a hard cut.

    Returns
    -------
    mask : array or float
        Product of the edges, broadcast over the legs' leading shape; ``1.`` when nothing is masked.
    """
    if not qmin:
        return 1.

    def edge(q):
        # the hard step q >= qmin, or the C1 smoothstep over a ramp of width qwidth * qmin
        if not qwidth:
            return (q >= qmin).astype(legs[0].dtype)
        t = jnp.clip((q - qmin) / (qwidth * qmin), 0., 1.)
        return t**2 * (3. - 2. * t)

    weight = 1.
    # the pair sums |k_i + k_j|
    for index, first in enumerate(legs):
        for second in legs[index + 1:]:
            weight = weight * edge(jnp.linalg.norm(first + second, axis=-1))
    # the triple sums |k_i + k_j + k_l|
    for left in range(len(legs)):
        for middle in range(left + 1, len(legs)):
            for right in range(middle + 1, len(legs)):
                weight = weight * edge(jnp.linalg.norm(legs[left] + legs[middle] + legs[right], axis=-1))
    return weight


def _map_axis(node, lo, shape):
    r"""Place a mapped (``'M'``) node in ``[lo, 1]``, or pass a free (``'m'``) one through.

    A mapped node :math:`t \in [0, 1]` becomes :math:`x = lo + (1 - lo) t` with Jacobian :math:`(1 - lo)/2`, which
    restores the :math:`dx/2` measure of a free cosine axis. ``lo = None`` is the free axis, whose node already spans
    ``[-1, 1]`` with a ``dx/2`` measure and so needs no Jacobian.

    Parameters
    ----------
    node : array
        Quadrature node, on ``[0, 1]`` if mapped and ``[-1, 1]`` if free.
    lo : array or None
        Lower edge per bin pair, typically :func:`_closure_x_floor`.
    shape : tuple
        Shape to broadcast the value to.

    Returns
    -------
    value : array
    jacobian : array or float
    """
    if lo is None:
        return jnp.broadcast_to(node, shape), 1.
    return jnp.broadcast_to(lo + (1. - lo) * node, shape), (1. - lo) / 2.


def _closure_floor(volume):
    r"""``2 pi / V^(1/3)``: the fundamental of a box of volume ``V``.

    The floor below which a closure leg has no modes to average. See ``closure_min`` on :func:`_bb_tie_terms` for why
    the ``(2, 2)`` pairing needs one at all.

    Parameters
    ----------
    volume : float
        The volume the block is normalised in: :math:`V`, :math:`1/V^{(n)}`'s inverse, or a tie volume.

    Returns
    -------
    kmin : float
    """
    return 2. * np.pi / volume**(1. / 3.)


def _tie_volume(geometry):
    r"""Return ``V_tie(A, B) = 1 / Q_W^{AB}(s -> 0)``, the volume a window leaves a tie, as a callable.

    :meth:`SurveyGeometry.inverse_volume` returns exactly the :math:`s = 0` monopole of the two-anchor covariance window
    for the field groups ``A``, ``B`` -- the :math:`1/V^{(4)}` of notes Eq. (89) for two pairs -- which is the survey's
    replacement for the box's :math:`V` in arXiv:1908.06234 Eq. (47) and in the :math:`(2\pi)^3 \delta_D / V` of notes
    Eq. (74). The groups keep their roles: ``BB`` pairs two triples, ``PT`` a pair against a quadruple, and a mixed-size
    lookup must not be swapped.

    Parameters
    ----------
    geometry : SurveyGeometry

    Returns
    -------
    volume : callable
        ``volume(first, second) -> 1 / geometry.inverse_volume(first, second)``, the ``tie_volume`` argument of
        :func:`_bb_tie_terms`.
    """
    def volume(first, second):
        return 1. / geometry.inverse_volume(first, second)
    return volume


def _c22_tie(spectra, rows, columns, geometry, order, sign, kind, batch_size=None, count=None,
             tie_volume=None, closure_min=None):
    r"""The doubly-derived pairing ``(i, j) = (2, 2)`` (0-based), averaged over which side is anchored.

    .. math::
        C_{(2,2)} = \tfrac{1}{2} \Big[ C_{(2,2)}[u \mid p] + C_{(2,2)}[p \mid u]^{\rm T} \Big]

    with :math:`C_{(2,2)}[u \mid p]` the closure-closure term of :func:`_bb_tie_terms` (case C) with ``rows`` as
    the standard triangle. In the paper this is the last line of arXiv:1908.06234 Eq. (B8) (``BB``, through
    :math:`k_\alpha`) or Eq. (B9) (``PT``, through :math:`k_\beta`), notes Eqs. (142)-(147).

    Both tied legs are closure legs, so which triangle supplies the free shape integral and which one is reconstructed
    is genuinely ambiguous: the tie :math:`k'_3 = s\,k_3` leaves one triangle parametrised by its own orientation nodes
    and the other solved for, and the two choices are different quadratures of the same integral. In the periodic box
    they agree, which is what makes this an identity there and only an ansatz under a window -- nothing in the box limit
    can test the averaging itself.

    The windowed blocks route this pairing here rather than through a multipole kernel: a double-Legendre kernel
    truncated in :math:`(L, L')` enforces only :math:`|k_3| = |k'_3|`, not the vector tie, and summing the pair in the
    channel expansion overshoots the box limit by a factor 3.6 whether or not the :math:`m \neq 0` channels are kept
    (notes Sec. II F). :func:`_block_bb_bb_window` leaves it out of its channel sum and adds this instead;
    :func:`_block_bb_pt_window` does the same.

    The primed-anchored half is the unprimed-anchored one with the two observables exchanged, so it is the same routine
    called the other way round and transposed back; there is no second construction to keep in step with the first.
    ``PT``'s field groups are mixed in size (:math:`(f_3 f'_3)` against the four untied legs) and stay in their roles
    under the exchange, so the same ``tie_volume`` serves both halves.

    Parameters
    ----------
    spectra : Spectra
        Connected spectra from ``theory`` and the discreteness-dressed :math:`P^{(N)}`, :math:`B^{(N)}`,
        :math:`T^{(N)}`, :math:`P_5^{(N)}` built from them, keyed by field tuple.
    rows : dict
        Row observable group, as built by :func:`_group`: ``fields`` (field tuple), ``k`` (bin centres, shape
        ``(nbins,)`` for a power spectrum, ``(2, nbins)`` for a bispectrum), ``dk`` (bin widths, ``(nbins,)``),
        ``edges`` (``(nbins, 2)`` or ``(nbins, 2, 2)``) and ``ells`` (list of :math:`\ell`, or of
        :math:`(\ell_1, \ell_2, L)` for a bispectrum).
    columns : dict
        Column observable group, same layout as ``rows``. Here two bispectra.
    geometry : BoxGeometry or SurveyGeometry
        As in :func:`_bb_tie_terms`.
    order : int
        Quadrature order: Gauss-Legendre nodes per cosine axis and midpoint nodes per azimuth (:func:`quad_nodes`).
    sign : float
        ``+1.`` for ``BB``, ``-1.`` for ``PT``.
    kind : str
        ``'BB'`` or ``'PT'``.
    batch_size : int, default=None
        Quadrature nodes evaluated per jitted batch; ``None`` evaluates them all at once.
    count : callable, default=None
        Number of grid modes in a shell (:class:`ModeCount`); ``None`` uses ``geometry.count``, or the continuum count
        :math:`4\pi k^2 \Delta k V / (2\pi)^3` of Eq. (43) if that is ``None`` too.
    tie_volume : callable, default=None
        As in :func:`_bb_tie_terms`; :func:`_tie_volume` under a window.
    closure_min : float, default=None
        As in :func:`_bb_tie_terms`.

    Returns
    -------
    out : list of list of array
        ``out[i][j]`` is the block for multipoles ``rows['ells'][i]`` and ``columns['ells'][j]``, shape
        ``(nbins_rows, nbins_columns)``.
    """
    # the unprimed-anchored half, and the primed-anchored one: the same routine with the two observables exchanged
    first = _bb_tie_terms(spectra, rows, columns, geometry, order, sign, kind, batch_size, count,
                          pairs=[(2, 2)], tie_volume=tie_volume, closure_min=closure_min)
    second = _bb_tie_terms(spectra, columns, rows, geometry, order, sign, kind, batch_size, count,
                           pairs=[(2, 2)], tie_volume=tie_volume, closure_min=closure_min)
    # average the two, the exchanged half transposed back
    return [[0.5 * (first[i][j] + second[j][i].T) for j in range(len(columns['ells']))]
            for i in range(len(rows['ells']))]


def _ppp_channels(lmax=2):
    r"""S-basis channels :math:`(L_1, L_2, J)` in which the three-anchor window kernel is reconstructed.

    The kernel :math:`Q_{\mathcal W}^{ABC}(\mathbf k_1, \mathbf k'_1, \mathbf k_2, \mathbf k'_2)` of notes Eqs.
    (118)-(121) is expanded as
    :math:`\sum_{c, c'} Q_{cc'}(k_1, k_2; k'_1, k'_2)\, S_c(\hat k_1, \hat k_2)\, S_{c'}(\hat k'_1, \hat k'_2)`, the
    :math:`N = 0` term of the angular coefficient of notes Eq. (123). This returns the channel list
    :math:`c = (L_1, L_2, J)`: every :math:`L_1, L_2 \le` ``lmax`` with :math:`J` even, :math:`L_1 + L_2 + J` even and
    :math:`H_{L_1 L_2 J} \neq 0`.

    The list is independent of which multipoles the 3-point window actually stores: the stored monopole alone feeds
    every diagonal channel, with the Parseval weight :math:`(2L_1+1)(2L_2+1)(2J+1) H^2 = 1/\|S_\ell\|^2`. Tying the list
    to the stored multipoles instead nearly cancels the Gaussian variance of an anisotropic pole such as ``(2, 0, 2)``.

    Parameters
    ----------
    lmax : int, default=2
        Largest :math:`L_1`, :math:`L_2`. ``2`` covers the standard poles and is the largest alias-free order at the
        default quadrature: by ``lmax = 3`` the channels are no longer numerically orthogonal to the lower ones, so
        raise ``order`` with it.

    Returns
    -------
    channels : list of tuple
        The :math:`(L_1, L_2, J)` triplets.

    Notes
    -----
    The list must be closed under exchange of the first two indices, because the primed side's :math:`S` is evaluated at
    permuted legs and a mirror-asymmetric list unbalances the six-permutation Wick sum.
    """
    channels = []
    for ell1, ell2 in itertools.product(range(lmax + 1), repeat=2):
        # Every J allowed by the triangle inequality for (L1, L2), of the parity of L1 + L2
        for ell in range(abs(ell1 - ell2), ell1 + ell2 + 1, 2):
            # Keep J even and L1 + L2 + J even
            if (ell1 + ell2 + ell) % 2 or ell % 2:
                continue
            # Drop the channels whose H_{L1 L2 J} vanishes
            if abs(wigner_3j(ell1, ell2, ell, 0, 0, 0)) < 1e-12:
                continue
            channels.append((ell1, ell2, ell))
    return channels


def _block_bb_ppp_window(spectra, rows, columns, geometry, order, channel_lmax=2, closure_min=None):
    r"""The Gaussian ``Cov[B, B]`` ``PPP`` term with a survey window.

    .. math::
        {\rm Cov}^{PPP} = \mathfrak{A} \sum_{\sigma \in S_3}
            Q_{\mathcal W}^{(a f'_{\sigma(1)})(b f'_{\sigma(2)})(c f'_{\sigma(3)})}
            (\mathbf k_1, \mathbf k'_{\sigma(1)}, \mathbf k_2, \mathbf k'_{\sigma(2)})
            \prod_{m=1}^{3} \tfrac{1}{2}\big[P^{(N)}_{f_m f'_{\sigma(m)}}(k_m)
            + P^{(N)}_{f_m f'_{\sigma(m)}}(k'_{\sigma(m)})\big]

    with :math:`\mathfrak{A}` the estimator measure of notes Eq. (79): each triangle integrated over its own orientation
    with :math:`N_{\ell_1\ell_2L} H^2_{\ell_1\ell_2L} S_{\ell_1\ell_2L}` on its literal legs (``project_u``,
    ``project_p``). The box's two radial deltas become the **three-anchor** kernel, whose anchors are *pairs* -- one
    unprimed and one primed field each -- and which therefore carries four momentum arguments rather than two. It is
    reconstructed in the S-basis of :func:`_ppp_channels`,

    .. math::
        Q_{\mathcal W}^{ABC} \simeq \sum_{c, c'} Q_{cc'}(k_1, k_2; k'_{\sigma(1)}, k'_{\sigma(2)})\,
            S_c(\hat k_1, \hat k_2)\, S_{c'}(\hat k'_{\sigma(1)}, \hat k'_{\sigma(2)}),

    with :math:`Q_{cc'}` the table of :func:`compute_spectrum3_covariance_window_block` (``channel_left``,
    ``channel_right``). Each :math:`P^{(N)}` is symmetrised over its two tied momenta, and the product of the three
    expands into eight terms (``mask``) weighted :math:`1/8`, one per way of sending each factor to the unprimed or the
    primed side. The physics on each side, the estimator weight and the channel basis factorise, so each side is reduced
    separately and contracted with the table at the end.

    References: notes Eq. (80) (multipole form; written out in Eq. (85)), Eq. (66) (unwindowed, Sec. II E 1), Eqs.
    (107)-(111) and (118)-(123) (three-anchor kernel, Sec. II F); box limit notes Eqs. (139)-(140), arXiv:1908.06234
    Eqs. (29), (49), (B7), with the :math:`H^2 H'^2` correction of notes Sec. III I.

    Parameters
    ----------
    spectra : Spectra
        Theory and discreteness: connected spectra by field tuple, and the coincidence amplitude building
        :math:`P^{(N)}`.
    rows, columns : dict
        Unprimed (rows) and primed (columns) bispectrum groups of :func:`_group`: ``fields`` (three fields), ``k``
        (shape ``(2, nbins)``), ``edges`` (``(nbins, 2, 2)``), ``ells`` (list of :math:`(\ell_1, \ell_2, L)`).
    geometry : SurveyGeometry
        Supplies ``window3`` (three-anchor covariance window), the cache, ``inverse_volume`` and ``shot_windows``.
    order : int
        Gauss-Legendre nodes per angular axis (``order5`` of :data:`DEFAULTS`); ``'mmp'`` on the unprimed triangle,
        ``'mpmp'`` on the primed one.
    channel_lmax : int, default=2
        ``lmax`` of :func:`_ppp_channels`.
    closure_min : float, optional
        Floor on the unprimed closure leg; ``None`` is :func:`_closure_floor` of the volume :math:`1/V^{(6)}` of the two
        groups.

    Returns
    -------
    out : list of list of array
        ``out[iell][jell]``, shape ``(nbins_u, nbins_p)``, for every pair of ``rows['ells']``, ``columns['ells']``.

    Notes
    -----
    **Evaluating all three spectra at the unprimed legs is not a harmless choice.** It was made here once on the
    argument that the final ``(value + value.T) / 2`` of :func:`compute_spectrum3_covariance` restores what it costs
    (the paragraph after notes Eq. (85) now records why not). It does not: with all the physics on one side the primed
    integral is a pure orthogonality relation, which collapses ``channel_right`` onto the estimator's own multipole and
    kills every off-diagonal channel pair on that side. Measured against the retired implementation (``_cov3_legacy``,
    no longer shipped) on a varying ``P``, the one-sided form is 25% low on ``(2, 0, 2) x (2, 0, 2)`` and 6% low on
    ``(0, 0, 0) x (0, 0, 0)``. The error is proportional to :math:`dP/dk`, hence identically zero for a constant theory
    -- which is how it survived a constant-theory comparison that agreed to 0.1%. The orthogonality is computed rather
    than assumed, since the quadrature makes it exact only to the extent it is converged.

    The primed channel basis is evaluated at the permutation's anchored primed legs ``paxes = (sigma(1), sigma(2))``, as
    ``_cov3_legacy``'s ``_Sp_cache`` is. Reusing legs (1, 2) for every permutation is exact for ``(0, 0, 0)`` -- a
    constant -- and wrong for every anisotropic channel, which is how it hid behind a validating ``sigma(B000)``. A
    permutation that ties the primed *closure* leg evaluates the window at that leg's per-node magnitudes, cell-averaged
    over each node's :math:`x` sweep (:func:`_closure_measure`), which gives the table an extra node axis.

    The *unprimed* closure leg is floored in every permutation: all three spectra sit on unprimed legs, one of them is
    always the closure leg, and nothing here ties it to a primed bin -- unlike the box block, where four of the six
    pairings do. See ``closure_min`` on :func:`_triangle_nodes` for the branch point, and :func:`_block_bb_ppp` for its
    cost on the box block: drifting 5.79e20 to 6.45e20 between ``order3`` 8 and 48 instead of settling by 24. The primed
    side is not floored: no spectrum sits on a primed leg, and its closure magnitude enters only through the window,
    which is finite there.

    With ``geometry.shot_windows``, each anchor's :math:`P^{(N)}` is split into its clustering part, on the anchor
    pair's window, and its coincidence constant, on the merged anchor's window: one window per subset of merged anchors.

    .. warning::
        **This block is about 8% low against its box limit, and the cause is not known.** Three explanations have been
        measured and refuted:

        *Not the quadrature.* With a constant theory -- no soft spectral edge anywhere, and the box side exact at any
        order -- the ratio is 0.9180 at ``order5`` 6, 8, 12, 16 and 20 alike.

        *Not the window's mesh resolution.* The three-anchor window integrates six window fields, and on a 64^3 mesh of
        a 2000 box a uniform box of side 1000 is 32 cells across. Refining to 128^3, with the binning held fixed, moves
        the ratio the **wrong way**, 0.918 to 0.892, while over the same step the two-anchor window's self-consistency
        improves, ``V Q_W(0)`` for the 3|3 grouping going 1.038 to 0.980.

        *Not the random catalogue's sparsity.* Ten times the density gives 0.925 at mesh 64 and 0.887 at mesh 128 -- the
        same numbers and the same backwards trend.

        That the ratio *worsens* as the window is better resolved is the clue: this block reads the interpolated window,
        so the mesh reaches it only through how well small separations are measured, which points at the small-``s``
        behaviour of the three-anchor path -- :func:`compute_spectrum3_covariance_window_block`, or the channel
        reconstruction above it -- rather than at this function.
    """
    unprimed, primed = rows['fields'], columns['fields']
    # Floor on the unprimed closure leg: the fundamental of the volume 1/V^(6) of the two groups
    if closure_min is None:
        closure_min = _closure_floor(1. / geometry.inverse_volume(unprimed, primed))
    # Orientation quadrature of the estimator measure (notes Eq. (79)): the unprimed triangle with its azimuth fixed
    # ('mmp'), the primed one with its own ('mpmp')
    nodes_u, weights_u = quad_nodes('mmp', order)
    nodes_p, weights_p = quad_nodes('mpmp', order)
    legs_u, hats_u, _, jacobian_u = _triangle_nodes(rows['k'][0], rows['k'][1], nodes_u, False,
                                                    closure_min)
    # The primed side is not floored: no power spectrum sits on a primed leg at all here, and its
    # closure magnitude enters only through the window, which is finite there.
    legs_p, hats_p, norms_p, _ = _triangle_nodes(columns['k'][0], columns['k'][1], nodes_p, True)
    # All three primed directions. Which two the window's channel basis is expanded in is decided
    # by the Wick permutation, not fixed at legs 1 and 2 -- see the note on `paxes` below. The
    # third is the closure leg, whose direction depends on the bin.
    hats_p_all = [leg / jnp.clip(norm, 1e-30, None)[..., None]
                  for leg, norm in zip(legs_p, norms_p)]
    channels = _ppp_channels(channel_lmax)

    # Estimator weights N H^2 S_{l1 l2 L} of the two triangles, on their literal legs
    project_u = [np.asarray(get_S(tuple(ell), z3=True)(*hats_u)) * _NH2(ell) for ell in rows['ells']]
    # The primed hats carry a bin axis they do not need -- nothing on that side depends on the
    # bin -- and the contractions below want a plain node vector, so take one column.
    project_p = [np.asarray(get_S(tuple(ell), z3=True)(*hats_p))[:, 0] * _NH2(ell) for ell in columns['ells']]
    # Channel basis S_c(k1, k2) of the window kernel on the unprimed triangle (notes Eq. (123))
    channel_u = {ell: np.asarray(get_S(tuple(ell), z3=True)(*hats_u)) for ell in channels}
    # Keyed on the permutation's anchored primed legs, as `_cov3_legacy`'s `_Sp_cache` is: the
    # basis is evaluated at `hats_p_all[paxes[0]], hats_p_all[paxes[1]]`, and reusing legs (1, 2)
    # for every permutation is exact for `(0, 0, 0)` -- a constant -- and wrong for every
    # anisotropic channel, which is how this hid behind a validating sigma(B000).
    channel_p_cache = {}

    def channels_primed(paxes):
        if paxes not in channel_p_cache:
            pair = (hats_p_all[paxes[0]], hats_p_all[paxes[1]])
            channel_p_cache[paxes] = {ell: np.asarray(get_S(tuple(ell), z3=True)(*pair)) for ell in channels}
        return channel_p_cache[paxes]
    closure_p = np.asarray(norms_p[2])
    # A permutation that ties the primed closure leg sweeps its magnitude across the quadrature,
    # so the window is cell-averaged over each node's own sweep rather than sampled at the node --
    # see `_closure_measure`. x is axis 2 of 'mpmp', of stride `order` in the raveled node grid.
    measure_p = _closure_measure(columns['k'][0], columns['k'][1], order,
                                 (np.arange(len(weights_p)) // order) % order)

    out = [[0. for _ in columns['ells']] for _ in rows['ells']]
    # Wick sum over the six pairings sigma of unprimed legs with primed legs
    for permutation in itertools.permutations(range(3)):
        anchors = [(unprimed[leg], primed[permutation[leg]]) for leg in range(3)]
        paxes = (permutation[0], permutation[1])
        # With shot windows, each anchor's P^(N) is split into its clustering part (on the anchor pair's window) and its
        # coincidence constant (on the merged anchor's): one window per subset of merged anchors.
        if geometry.shot_windows:
            merge_sets = [merged for merged in itertools.product((False, True), repeat=3)
                          if all(not merged[leg] or not _static_zero(spectra.coincidence(*anchors[leg], scaled=False))
                                 for leg in range(3))]
        else:
            merge_sets = [None]
        for merged in merge_sets:
            # The anchor spectrum P^(N) (or its clustering / coincidence piece) and the window label of each anchor;
            # a merged anchor is one window entry (first, second)
            if merged is None:
                anchor_spectrum = lambda leg, k: spectra.power_shot(anchors[leg], k)
                labels = anchors
            else:
                anchor_spectrum = lambda leg, k: ((spectra.power_shot(anchors[leg], k) - spectra.power(anchors[leg], k))
                                                  if merged[leg] else spectra.power(anchors[leg], k))
                labels = [(anchors[leg],) if merged[leg] else anchors[leg] for leg in range(3)]
            # Each factor is (P(k_m) + P(k'_m)) / 2, so it is evaluated at *both* ends of its tie:
            # the unprimed leg m and the primed leg the permutation pairs it with. The product of
            # the three expands into the eight `mask` terms below, each weighted 1/8.
            anchor_spectra_u = [np.asarray(anchor_spectrum(leg, legs_u[leg])) for leg in range(3)]
            anchor_spectra_p = [np.asarray(anchor_spectrum(leg, legs_p[permutation[leg]])) for leg in range(3)]
            channel_p = channels_primed(paxes)
            # Closure-leg magnitudes per node, when the permutation anchors the primed closure leg
            closure_points = closure_p if 2 in paxes else None
            for channel_left in channels:
                # The unprimed side depends on the mask only through which factors land on it, and
                # not on `channel_right`, so it is built once per mask here.
                weighted_u = {}
                for mask in range(8):
                    # Product of the factors sent to the unprimed side (bit set in `mask`)
                    physics_u = 1.
                    for leg in range(3):
                        if (mask >> leg) & 1:
                            physics_u = physics_u * anchor_spectra_u[leg]
                    # Unprimed side reduced over its nodes: weight x estimator projection x channel x Jacobian x physics
                    weighted_u[mask] = [(np.asarray(weights_u)[:, None] * projection
                                         * channel_u[channel_left] * np.asarray(jacobian_u)
                                         * physics_u).sum(axis=0)
                                        for projection in project_u]
                for channel_right in channels:
                    # Three-anchor window table Q_{cc'} (notes Eqs. (118)-(123)) for this channel pair
                    table = np.asarray(compute_spectrum3_covariance_window_block(
                        geometry.window3, rows['edges'], columns['edges'], channel_left, channel_right,
                        fields1=_lookup_label(labels[0]), fields2=_lookup_label(labels[1]),
                        fields3=_lookup_label(labels[2]),
                        cache=geometry.cache, paxes=paxes, kp_points=closure_points,
                        kp_measure=measure_p if closure_points is not None else None)).real
                    for mask in range(8):
                        # Product of the factors sent to the primed side (bit not set in `mask`)
                        physics_p = 1.
                        for leg in range(3):
                            if not (mask >> leg) & 1:
                                physics_p = physics_p * anchor_spectra_p[leg]
                        for jell, projection in enumerate(project_p):
                            # The estimator's own weight stays at its own legs -- it does not
                            # permute -- while the channel basis does, so this carries the primed
                            # bin axis, and so does the physics that now sits on this side.
                            weighted_p = (np.asarray(weights_p)[:, None] * projection[:, None]
                                          * channel_p[channel_right] * physics_p)
                            for iell, reduced_u in enumerate(weighted_u[mask]):
                                # A points axis is appended only when the window block actually
                                # carries one; the primed closure sweep may collapse it.
                                if table.ndim == 2:
                                    block = table * reduced_u[:, None] * weighted_p.sum(axis=0)[None, :]
                                else:
                                    block = np.einsum('bcn,b,nc->bc', table, reduced_u, weighted_p)
                                # Contract with the table, weight 1/8 per mask term
                                out[iell][jell] = out[iell][jell] + 0.125 * block
    return out


def _triangle_nodes(k1, k2, nodes, free_azimuth, closure_min=None):
    r"""One triangle's three legs, its two unit vectors and its leg magnitudes, at every quadrature node.

    .. math::
        \mathbf k_1 = k_1 \hat k_1, \qquad \mathbf k_2 = k_2 \hat k_2, \qquad \mathbf k_3 = -\mathbf k_1 - \mathbf k_2,
        \qquad \hat k_1 \cdot \hat k_2 = x,

    with :math:`\hat k_1` set by its line-of-sight cosine (and azimuth if ``free_azimuth``) and :math:`\hat k_2` by
    :math:`x` and an azimuth about :math:`\hat k_1` (:func:`_bhat`). This is the orientation integral of the estimator
    measure :math:`\mathfrak A`, notes Eq. (79).

    Parameters
    ----------
    k1, k2 : array
        Leg magnitudes per bin, shape ``(nbins,)``.
    nodes : array
        Quadrature nodes, ``(nnodes, 3)`` from ``quad_nodes('mmp', ...)`` (cosine, :math:`x`, azimuth) or
        ``(nnodes, 4)`` from ``quad_nodes('mpmp', ...)`` when ``free_azimuth`` (cosine, azimuth, :math:`x`, azimuth).
    free_azimuth : bool
        Give the first leg an azimuth of its own. Only one of the two triangles of a ``Cov[B, B]`` block needs it: the
        integrand is invariant under a common rotation about the line of sight, so fixing the other triangle's azimuth
        to zero removes exactly that freedom.
    closure_min : float, optional
        Place the :math:`x` quadrature above the value that makes :math:`|\mathbf k_1 + \mathbf k_2| =` ``closure_min``,
        :math:`x_{\rm lo} = (k_{\rm min}^2 - k_1^2 - k_2^2) / (2 k_1 k_2)` clipped to :math:`[-1, 1]`, instead of
        letting the closure leg run to zero. Any block that evaluates a power spectrum on an *unconstrained* closure leg
        needs this: with :math:`P(k_3) \sim k_3^{-1.5}` against the measure's :math:`k_3 dk_3 / (k_1 k_2)` the integrand
        goes as :math:`k_3^{-0.5}`, a square-root branch point that leaves the block converging as a slow power of the
        quadrature order rather than settling. The floor is the fundamental, below which the estimator has no modes to
        average; see :func:`_closure_floor`.

    Returns
    -------
    legs : list of array
        The three leg vectors, each ``(nnodes, nbins, 3)``.
    hats : tuple of array
        :math:`(\hat k_1, \hat k_2)`, each ``(nnodes, nbins, 3)``.
    norms : list of array
        The three magnitudes, each ``(nnodes, nbins)``.
    jacobian : float or array
        ``1.`` without a floor; ``(1 - x_lo) / 2`` per bin, shape ``(nbins,)``, with one.

    Notes
    -----
    Once floored the :math:`x` range is per bin, so the hats -- and every projection built from them -- genuinely depend
    on the bin, which they do not otherwise (they are then broadcast along it). Callers that pass a floor have to
    contract with the per-bin Jacobian accordingly.
    """
    k1, k2 = jnp.asarray(k1), jnp.asarray(k2)
    # Node columns: (cosine, x, azimuth) for 'mmp', (cosine, azimuth, x, azimuth) for 'mpmp'
    x_axis = 2 if free_azimuth else 1
    # First unit vector, from its line-of-sight cosine (and its own azimuth if free)
    if free_azimuth:
        khat1 = _dirhat(jnp.asarray(nodes[:, 0]), jnp.asarray(nodes[:, 1]))
    else:
        khat1 = _dirhat(jnp.asarray(nodes[:, 0]), 0.)
    x, phi = jnp.asarray(nodes[:, x_axis]), jnp.asarray(nodes[:, x_axis + 1])
    if closure_min is None:
        # Unfloored: the directions do not depend on the bin, broadcast along it
        khat2 = _bhat(khat1, x, phi)
        khat1 = jnp.broadcast_to(khat1[:, None, :], (len(x), len(k1), 3))
        khat2 = jnp.broadcast_to(khat2[:, None, :], khat1.shape)
        jacobian = 1.
    else:
        # Floored: x mapped per bin onto [x_lo, 1], x_lo setting |k1 + k2| = closure_min
        x_lo = jnp.clip((closure_min**2 - k1**2 - k2**2) / (2. * k1 * k2), -1., 1.)
        jacobian = (1. - x_lo) / 2.
        # The 'm' axis arrives on [-1, 1] with a dx/2 measure, so the map to [lo, 1] goes
        # through (x + 1) / 2; the Jacobian is the same (1 - lo) / 2 either way.
        x = x_lo[None, :] + (1. - x_lo)[None, :] * ((x[:, None] + 1.) / 2.)
        khat1 = jnp.broadcast_to(khat1[:, None, :], x.shape + (3,))
        khat2 = _bhat(khat1, x, jnp.broadcast_to(phi[:, None], x.shape))
    # The three legs, k3 = -k1 - k2, and their magnitudes
    kvec1 = k1[None, :, None] * khat1
    kvec2 = k2[None, :, None] * khat2
    legs = [kvec1, kvec2, -kvec1 - kvec2]
    return legs, (khat1, khat2), [jnp.linalg.norm(leg, axis=-1) for leg in legs], jacobian


def _block_bb_bb_window(spectra, rows, columns, geometry, order, window_ells=(0, 2, 4),
                        tie_legs=(0, 1, 2), batch_size=None, double_closure=True,
                        closure_min=None, floor_closure=True):
    r"""The connected ``Cov[B, B]`` ``BB`` term with a survey window.

    .. math::
        {\rm Cov}^{BB} = \mathfrak{A} \sum_{i,j=1}^{3}
            Q_{\mathcal W}^{(f_i f_{r_1} f_{r_2})(f'_j f'_{s_1} f'_{s_2})}(\mathbf k_i, \mathbf k'_j)\,
            B^{(N)}_{f_i f_{r_1} f_{r_2}}(\mathbf k_i, \mathbf k_{r_1}, \mathbf k_{r_2})\,
            B^{(N)}_{f'_j f'_{s_1} f'_{s_2}}(\mathbf k'_j, \mathbf k'_{s_1}, \mathbf k'_{s_2}),

        Q_{\mathcal W}(\mathbf k_i, \mathbf k'_j) = \sum_{\ell_1, \ell_2 \in {\rm window\_ells}}
            (2\ell_1+1)(2\ell_2+1)(-1)^{\ell_1/2}(-1)^{\ell_2/2}\, Q_{\ell_1\ell_2}(k_i, k'_j)\,
            \mathcal L_{\ell_1}(\hat k_i \cdot \hat n)\, \mathcal L_{\ell_2}(\hat k'_j \cdot \hat n),

    with :math:`\mathfrak{A}` the estimator measure of notes Eq. (79) -- both triangles integrated over their own
    orientations, :math:`N H^2 S_{\ell_1\ell_2L}` on each one's literal legs -- and :math:`Q_{\ell_1\ell_2}` the
    two-anchor table of :func:`compute_spectrum2_covariance_window_block`, i.e. the :math:`m = 0` kernel of notes Eqs.
    (105)-(106) (approximation 1 of the module docstring). Each bispectrum is written with its tied leg first, on its
    own triangle with its own triangle's field labels. The doubly-derived pairing :math:`(i, j) = (3, 3)` (``(2, 2)`` in
    the code's 0-based legs) is **not** summed in this expansion; it is added by :func:`_c22_tie`, which consumes the
    tie as a vector with the mode count taken in :math:`V_{\rm tie} = 1/Q_{\mathcal W}(s \to 0)` (:func:`_tie_volume`).

    The box ties :math:`\mathbf k'_j = +\mathbf k_i` with a radial delta, which removes two integrals; the window
    replaces the delta by :math:`Q_{\mathcal W}` and gives them back (notes Eq. (74)), so both triangles are integrated
    freely: eight angles at fixed line of sight, less the one common rotation about it, seven axes split three
    (``'mmp'``) and four (``'mpmp'``). This is affordable because everything factorises between the two triangles --
    each bispectrum lives on its own triangle, the estimator weights do, and :math:`Q_{\mathcal W}` is a table in the
    two legs' bins -- so the two sides are reduced separately and contracted at the end. Node axes survive only for a
    tied leg that is a triangle's *closure* leg, whose magnitude varies over the integral and is therefore interpolated
    per node (cell-averaged over its :math:`x` cell by :func:`_closure_measure`) rather than rebinned.

    References: notes Eq. (81) (Sec. II E 5; written out in Eq. (86)), Eq. (69) (unwindowed, Sec. II E 2); box limit
    notes Eqs. (141), (143), arXiv:1908.06234 Eqs. (31), (B8).

    Parameters
    ----------
    spectra : Spectra
        Theory and discreteness; supplies :math:`B^{(N)}` (and its shot parts with shot windows).
    rows, columns : dict
        Unprimed (rows) and primed (columns) bispectrum groups of :func:`_group`.
    geometry : SurveyGeometry
        Supplies ``window2``, the cache, ``inverse_volume`` and ``shot_windows``.
    order : int
        Gauss-Legendre nodes per angular axis (``order5``).
    window_ells : tuple, default=(0, 2, 4)
        Window multipoles :math:`\ell_1`, :math:`\ell_2` summed on the two tied legs.
    tie_legs : tuple, default=(0, 1, 2)
        Restricts which legs (0-based, 2 the closure leg) the tie sum runs over. A subset is a diagnostic, not an
        answer.
    batch_size : int, optional
        Quadrature nodes per compiled call, passed to :func:`_c22_tie`.
    double_closure : bool, default=True
        Whether to add the ``(2, 2)`` pairing through :func:`_c22_tie`. Off is the state this block was in before that
        routine existed, and is what the few per cent quoted below are measured against.
    closure_min : float, optional
        Floor on both triangles' closure legs (each carries a power spectrum through its :math:`B^{(N)}` shot line, and
        neither is tied here); ``None`` is :func:`_closure_floor` of :math:`1/V^{(6)}` of the two groups.
    floor_closure : bool, default=True
        ``False`` leaves both closure legs free in this expansion (``closure_min`` is still passed to :func:`_c22_tie`);
        a diagnostic.

    Returns
    -------
    out : list of list of array
        ``out[iell][jell]``, shape ``(nbins_u, nbins_p)``.

    Notes
    -----
    **Why the (3, 3) pairing is not in the channel sum.** It is not a matter of resolution: the double-Legendre channels
    enforce only :math:`|\mathbf k_3| = |\mathbf k'_3|`, not the vector tie, so the pair converges to the wrong number
    however fine the quadrature. Summed here it takes the box-limit ratio to 1.14 / 1.35 / 1.22 at ``order5`` 6 / 8 / 10
    with the spread reaching [0.31, 2.90]; dropped, the same ratio converges smoothly to 0.979 / 0.963 / 0.957 with the
    spread tightening to [0.84, 0.99]. The residual few per cent *is* that missing term, which :func:`_c22_tie`
    supplies. It is the truncation in :math:`(L, L')` that does this, **not** the :math:`m = 0` truncation of the
    kernel, and that was measured: summing the :math:`m \neq 0` channels as well, with this pair included, gives a
    median box-limit ratio of 3.5830 against the truncated kernel's 3.5998 -- a factor 3.6 either way (notes Sec. II F
    c). Both tied legs being closure legs, the kernel is asked to localise a vector mismatch, and an angular delta has
    flat Legendre content: no finite :math:`(L, L')` sum represents it, exactly as for the ``PT`` tie
    (:func:`_block_bb_pt_window`). Skipping it also removes the memory ceiling of the block: it is the only pairing
    whose table would carry node axes on both sides, :math:`(q^3 n_{\rm bins})^2`, tens of GB at a production
    quadrature, whereas the exact substitution needs the window at :math:`s \to 0` alone, one number.

    **The seventh axis is redundant.** With the :math:`m = 0` kernel nothing in the integrand carries the two triangles'
    relative azimuth, so they may be rotated about the line of sight independently: the primed triangle's absolute
    azimuth integrates a constant to the :math:`10^{-4}` the :math:`m \neq 0` channels are worth, and six axes would do
    -- ``'mmp'`` in place of ``'mpmp'`` is a free factor ``order`` on the primed side. It is kept as a convergence
    diagnostic (notes Sec. II E 5).

    **Field labels.** The Wick contractions produce bispectra that mix unprimed and primed labels and window groups
    :math:`(f'_j f_{r_1} f_{r_2})`, :math:`(f_i f'_{s_1} f'_{s_2})`; the own-triangle form used here is exact for a
    single tracer and an approximation for multi-tracer covariances (notes Sec. II E 2).

    With ``geometry.shot_windows``, :math:`B^{(N)}` is split into pieces (:meth:`Spectra.bispectrum_shot_parts`) and
    each pair of pieces takes the window of its own merged points. Same-size field groups are symmetrised by handing
    :func:`compute_spectrum2_covariance_window_block` a pair of windows; mixed sizes keep fixed roles.
    """
    unprimed, primed = rows['fields'], columns['fields']
    if closure_min is None:
        closure_min = _closure_floor(1. / geometry.inverse_volume(unprimed, primed))
    # Both triangles carry their own B^(N), whose shot line evaluates a power spectrum on that
    # triangle's closure leg, and neither leg is tied here -- both orientations are free. So both
    # need the floor; see `closure_min` on `_triangle_nodes` for what it is worth.
    floor = closure_min if floor_closure else None
    # Both triangles integrated freely (notes Eq. (74)): three axes unprimed ('mmp'), four primed ('mpmp')
    nodes_u, weights_u = quad_nodes('mmp', order)
    nodes_p, weights_p = quad_nodes('mpmp', order)
    legs_u, hats_u, norms_u, jacobian_u = _triangle_nodes(rows['k'][0], rows['k'][1], nodes_u, False,
                                                          floor)
    legs_p, hats_p, norms_p, jacobian_p = _triangle_nodes(columns['k'][0], columns['k'][1], nodes_p, True,
                                                          floor)
    edges_u, edges_p = np.asarray(rows['edges']), np.asarray(columns['edges'])
    nbins_u, nbins_p = edges_u.shape[0], edges_p.shape[0]

    # Estimator weights N H^2 S_{l1 l2 L} of the two triangles, on their literal legs
    project_u = [get_S(tuple(ell), z3=True)(*hats_u) * _NH2(ell) for ell in rows['ells']]
    project_p = [get_S(tuple(ell), z3=True)(*hats_p) * _NH2(ell) for ell in columns['ells']]
    out = [[0. for _ in columns['ells']] for _ in rows['ells']]

    # A tie on a closure leg sweeps its magnitude across the quadrature, and the window is
    # narrower than a cell is wide, so it is cell-averaged rather than sampled at the node -- see
    # `_closure_measure`. The x axis is axis 1 of 'mmp' for the unprimed triangle and axis 2 of
    # 'mpmp' for the primed one, both of stride `order` in the C-order raveled node grid.
    x_index_u = (np.arange(len(weights_u)) // order) % order
    x_index_p = (np.arange(len(weights_p)) // order) % order
    measure_u = _closure_measure(rows['k'][0], rows['k'][1], order, x_index_u, floor)
    measure_p = _closure_measure(columns['k'][0], columns['k'][1], order, x_index_p, floor)

    # Sum over the tied legs (i, j), notes Eq. (81)
    for i in tie_legs:
        # Unprimed bispectrum B^(N) with its tied leg i first, on its own triangle with its own field labels
        rest_u = [index for index in range(3) if index != i]
        fields_u = (unprimed[i],) + tuple(unprimed[index] for index in rest_u)
        if geometry.shot_windows:
            parts_u = spectra.bispectrum_shot_parts(fields_u, legs_u[i], *[legs_u[index] for index in rest_u])
        else:
            parts_u = [(None, spectra.bispectrum_shot(fields_u, legs_u[i], *[legs_u[index] for index in rest_u]))]
        # Line-of-sight cosine of the tied leg, and its magnitudes for the window table: the bin edges of a binned
        # leg, the per-node magnitudes of the closure leg
        cosine_u = np.asarray(legs_u[i][..., 2] / jnp.clip(norms_u[i], 1e-30, None))
        tie_k_u = (edges_u[:, i, :] if i < 2 else np.asarray(norms_u[2]).ravel())
        for j in tie_legs:
            if i == 2 and j == 2:
                # The doubly-derived tie is not representable this way at all. The double
                # Legendre channels the window is expanded in enforce only |k3| = |k3'|, not the
                # vector tie k3 = k3', so summing this pair here does not converge to the right
                # answer however fine the quadrature -- it converges to a different one. It is
                # added below by `_c22_tie`, which consumes the tie as a vector. That also
                # removes what would otherwise be the memory ceiling of the whole block: this is
                # the only pairing whose Q_W table would carry node axes on both sides,
                # (q^3 nbins)^2, tens of GB at a production quadrature. The exact substitution
                # needs the window at s -> 0 alone, which is one number.
                continue
            # Primed bispectrum with its tied leg j first
            rest_p = [index for index in range(3) if index != j]
            fields_p = (primed[j],) + tuple(primed[index] for index in rest_p)
            if geometry.shot_windows:
                parts_p = spectra.bispectrum_shot_parts(fields_p, legs_p[j], *[legs_p[index] for index in rest_p])
            else:
                parts_p = [(None, spectra.bispectrum_shot(fields_p, legs_p[j], *[legs_p[index] for index in rest_p]))]
            cosine_p = np.asarray(legs_p[j][..., 2] / jnp.clip(norms_p[j], 1e-30, None))
            tie_k_p = (edges_p[:, j, :] if j < 2 else np.asarray(norms_p[2]).ravel())
            # with shot windows, each (B^(N) piece, B^(N) piece) on the window of its own points
            for (merge_u, value_u), (merge_p, value_p) in itertools.product(parts_u, parts_p):
                # Window multipoles (l1, l2) of the m = 0 two-anchor kernel Q_W(k_i, k'_j)
                for ell1 in window_ells:
                    for ell2 in window_ells:
                        # Same-size field groups: the swap A <-> B is an equivalent relabelling, so
                        # the window is symmetrized by handing the block a pair. Mixed sizes have
                        # fixed roles and must not be swapped -- see `compute_QW_AB`.
                        table = np.asarray(compute_spectrum2_covariance_window_block(
                            (geometry.window2, geometry.window2), tie_k_u, tie_k_p, ell1, ell2,
                            fields1=_lookup_label(_merge_group(fields_u, merge_u)),
                            fields2=_lookup_label(_merge_group(fields_p, merge_p)), cache=geometry.cache,
                            k1_is_points=i == 2, k2_is_points=j == 2,
                            k1_measure=measure_u if i == 2 else None,
                            k2_measure=measure_p if j == 2 else None)).real
                        # A leg with its own bin edges gives a table with no node axis, and its
                        # side of the integral is summed over nodes first; a closure leg keeps one.
                        axes_u = 'nb' if i == 2 else 'b'
                        axes_p = 'mc' if j == 2 else 'c'
                        table = table.reshape(((len(weights_u), nbins_u) if i == 2 else (nbins_u,))
                                              + ((len(weights_p), nbins_p) if j == 2 else (nbins_p,)))
                        # (2 l1 + 1)(2 l2 + 1)(-1)^{l1/2}(-1)^{l2/2} L_{l1}(khat_i . n) L_{l2}(khat'_j . n)
                        coefficient = ((2 * ell1 + 1) * (2 * ell2 + 1)
                                       * (-1)**(ell1 // 2) * (-1)**(ell2 // 2))
                        legendre_u = np.asarray(get_legendre(ell1)(cosine_u))
                        legendre_p = np.asarray(get_legendre(ell2)(cosine_p))
                        contraction = f'{axes_u}{axes_p},{axes_u},{axes_p}->bc'
                        for iell, projection_u in enumerate(project_u):
                            # The projections depend on the triangle's directions alone, which carry
                            # no bin axis -- the bins only set the leg magnitudes -- so they broadcast
                            # in explicitly.
                            side_u = (np.asarray(weights_u)[:, None]
                                      * np.asarray(projection_u) * np.asarray(jacobian_u)
                                      * legendre_u * np.asarray(value_u))
                            if i != 2:
                                side_u = side_u.sum(axis=0)
                            for jell, projection_p in enumerate(project_p):
                                side_p = (np.asarray(weights_p)[:, None]
                                          * np.asarray(projection_p) * np.asarray(jacobian_p)
                                          * legendre_p * np.asarray(value_p))
                                if j != 2:
                                    side_p = side_p.sum(axis=0)
                                # Contract the two reduced sides with the window table
                                out[iell][jell] = out[iell][jell] + coefficient * np.einsum(
                                    contraction, table, side_u, side_p)
    # The doubly-derived (3, 3) pairing, by the exact vector tie in the tie volume
    if double_closure and 2 in tie_legs:
        doubly_derived = _c22_tie(spectra, rows, columns, geometry, order, 1., 'BB', batch_size=batch_size,
                                  tie_volume=_tie_volume(geometry), closure_min=closure_min)
        out = [[value + np.asarray(added) for value, added in zip(out_row, added_row)]
               for out_row, added_row in zip(out, doubly_derived)]
    return out


def _block_bb_pt_window(spectra, rows, columns, geometry, order, batch_size=None, pairs=None,
                        closure_min=None, tie_window=True):
    r"""The connected ``Cov[B, B]`` ``PT`` term with a survey window, by the exact vector tie.

    .. math::
        {\rm Cov}^{PT} = \mathfrak{A} \sum_{i,j=1}^{3} \bar Q_{ij}(k_i, k'_j)\,
            P^{(N)}_{f_i f'_j}(k_i)\, T^{(N)}_{f_{r_1} f_{r_2} f'_{s_1} f'_{s_2}}
            (\mathbf k_{r_1}, \mathbf k_{r_2}, \mathbf k'_{s_1}, \mathbf k'_{s_2})
            \Big|_{\mathbf k'_j = -\mathbf k_i},

    with :math:`\mathfrak{A}` the estimator measure of notes Eq. (79), the tie :math:`\mathbf k'_j = -\mathbf k_i`
    consumed as a *vector* at every node exactly as in the box, and the partner triangle's residual freedom solved
    against its own bins in closed form. The tie weight :math:`\bar Q_{ij}` is arXiv:1908.06234 Eq. (47)'s mode count
    with one substitution, plus a window table where the tie joins two binned legs:

    * the four pairings :math:`i, j \in \{1, 2\}` with ``tie_window`` (default): the window averaged over the tied
      primed direction, notes Eq. (83), which keeps the :math:`L_2 = 0` channel alone (:func:`_tie_window_table`,
      ``window_ells = (0, 2, 4)``),

      .. math::
          \bar Q_{ij} = \sum_{\ell_1} (2\ell_1+1)(-1)^{\ell_1/2}\, Q_{\ell_1 0}(k_i, k'_j)\,
              \mathcal L_{\ell_1}(\hat k_i \cdot \hat n);

    * every other pairing, and those four with ``tie_window=False``: the box's
      :math:`W(k_i, k'_j) / \tilde N_{\rm mode}(k_i, k'_j)` (notes Eq. (132)) with
      :math:`V \to V_{\rm tie} = 1 / Q_{\mathcal W}^{(f_i f'_j)(f_{r_1} f_{r_2} f'_{s_1} f'_{s_2})}(s \to 0)`
      (:func:`_tie_volume`);
    * the doubly-derived :math:`(3, 3)` (``(2, 2)`` in the code's 0-based legs): :func:`_c22_tie`, which averages the
      two anchorings of arXiv:1908.06234 Eq. (B9)'s :math:`\mathbf k_\beta` line.

    This is :func:`_bb_tie_terms` -- the periodic-box block -- with those substitutions and ``sign = -1``.

    References: notes Eq. (82) (Sec. II E 5; written out in Eq. (87)), Eq. (83) and Sec. II E 5 a (why the substitution
    cannot be completed), Eq. (71) (unwindowed, Sec. II E 3); box limit notes Eqs. (145)-(147) and Sec. III F a,
    arXiv:1908.06234 Eqs. (32), (B9).

    Parameters
    ----------
    spectra : Spectra
        Theory and discreteness; supplies :math:`P^{(N)}` and :math:`T^{(N)}`.
    rows, columns : dict
        Unprimed (rows) and primed (columns) bispectrum groups of :func:`_group`.
    geometry : SurveyGeometry
        Supplies ``window2``, ``inverse_volume`` (hence the tie volumes) and ``shot_windows``.
    order : int
        Gauss-Legendre nodes per angular axis (``order5``).
    batch_size : int, optional
        Quadrature nodes per compiled call.
    pairs : list of tuple, optional
        Restrict the nine pairings ``(i, j)`` (0-based). A subset is a diagnostic, not an answer.
    closure_min : float, optional
        Floor on unconstrained closure legs; ``None`` is :func:`_closure_floor` of each pairing's tie volume. See
        :func:`_bb_tie_terms`.
    tie_window : bool, default=True
        Give the four pairings whose two tied legs are both *binned* the window's own bin coupling, through
        :func:`_tie_window_table`, instead of the box's hard selector. The tie **direction** stays exact either way;
        what is restored is only the redistribution of the tie's weight over the primed bins. The window multipoles
        summed on the unprimed tied leg are :func:`_bb_tie_terms`' ``window_ells = (0, 2, 4)`` (not an argument here);
        the primed one is held at zero, and :func:`_tie_window_table` says why. ``False`` reproduces covariances
        computed before this became the default (2026-09-23) and isolates this block's contribution; it is not the
        better default (see Notes).

    Returns
    -------
    out : list of list of array
        ``out[iell][jell]``, shape ``(nbins_u, nbins_p)``.

    Notes
    -----
    **The vector tie is the only representation this term has.** The multipole-kernel version was measured and removed
    (``claude_cov3_window/removed_block_bb_pt_window_channels.py`` keeps its account of five refuted hypotheses). ``PT``
    takes two legs from each triangle into one trispectrum, and those four sum to :math:`-(\mathbf k_i + \mathbf k'_j)`,
    which is zero only on the tie -- a connected trispectrum exists nowhere else. So the tie cannot be freed, and it
    cannot be smeared either: :math:`T` is a *peak* at the tied orientation, :math:`400\times` its average over a freed
    one. Localising a direction is what the :math:`m = 0` double-Legendre kernel provably cannot do -- it constrains the
    two magnitudes and the two line-of-sight cosines only, and an angular delta has flat Legendre content in :math:`L`.
    The channel block's box limit ran 3.89 / 2.27 / 0.99 / 0.77 / 0.45 at ``order5`` 4 / 6 / 8 / 10 / 12, passing
    through one rather than settling at it. Summing :math:`\ell_2` over the window multipoles too, with :math:`\mu'`
    sampled at the pinned direction instead of averaged, is a truncated :math:`\delta(\mu - \mu')`: the notes measure a
    factor 2.07 on their uniform-box window, this codebase's harness gives 3.99 against the unwindowed tie's 1.027.

    **What the substitution neglects is the width of the window's ridge**, which the box makes a delta. Visibly,
    pairings that tie into a primed bin keep the box's bin-overlap selector where a window would couple bins; invisibly,
    every pairing's amplitude is off by however much the ridge's finite width matters, which the retired implementation
    put at 20-50% on a single tie. **No box-limit test can see either** -- the box is the limit in which both vanish --
    so the box-limit 1.027 bounds this block's bookkeeping, not its accuracy on a real survey.

    **Measured on mocks, the bin coupling is the larger effect.** 500 AbacusSummit boxes measured twice -- periodically
    and carved into a cutsky -- against this code with each arm's own box limit removed
    (``claude_cov3_cutsky_mocks/window_offdiag.py``, ``box_limit.py``), with ``tie_window=False``: ``B000``'s
    *window-induced* first off-diagonal correlation is +0.124 against the mocks' +0.236, while the box limits agree to
    1.5% (+0.269 vs +0.273). Term by term, this block and ``P6`` come out as their box blocks times a single constant,
    1.03 and 1.04 at every bin separation, and together they are 55% of ``Cov[B000, B000]`` one bin off the diagonal.
    ``sigma(B000)`` is unaffected (0.958 of the mocks), which is why no variance check found it. With ``tie_window``:

    =========================  ==========  ==========  =========
    quantity                   off         on          mocks
    =========================  ==========  ==========  =========
    ``B000`` induced, d = 1    +0.124      **+0.240**  +0.236
    ``B000`` induced, d = 2    +0.069      +0.118      +0.135
    ``B202`` induced, d = 1    +0.093      **+0.210**  +0.092
    ``sigma(B000)`` / mock     0.958       0.901       --
    ``sigma(B202)`` / mock     0.968       0.901       --
    =========================  ==========  ==========  =========

    ``B000`` lands on the mocks at every separation; ``B202`` overshoots by 2.3x and both variances lose 6-7% to the
    bins the weight moves into.

    **The B202 overshoot is this redistribution, not the theory's anisotropy**
    (``claude_cov3_cutsky_mocks/b202_offdiag.py``). The test is the box limit, which ``tie_window`` does not touch: if
    the ``Z3``/``Z4``/``Z5`` over-anisotropy were behind it, ``B202``'s off-diagonal would already overshoot there. It
    does the opposite -- analytic minus 500 periodic mocks is -0.037, -0.017, -0.004, -0.034 at d = 1..4, i.e. -2.1
    sigma at d = 1, against an induced overshoot of +4.9 sigma. ``B000``'s box limit is clean (-0.2, +0.8, +1.2, +0.9
    sigma). Nor is it the window's multipoles: restricting ``window_ells`` to ``(0,)`` moves ``B202``'s induced
    correlation by 0.009.

    **Notes Eq. (83) predicts where it fails.** It is the leading term of an expansion in the window's angular width
    :math:`\theta_{\mathcal W}`, with corrections :math:`\mathcal O(\theta_{\mathcal W}^2 \nabla^2 G)`. The estimator
    weight carries an :math:`\ell` on the tied leg, and :math:`\nabla^2` on the sphere has eigenvalue
    :math:`-\ell(\ell+1)`: identically zero for ``B000``'s :math:`(0,0,0)`, :math:`-6` for the :math:`\ell = 2` index of
    ``B202``'s :math:`(2,0,2)`. The correction thus goes as :math:`3(k_{\mathcal W}/k)^2` for the anisotropic channel,
    and the block-averaged 2.3x is the two lowest bins. Per bin, with :math:`k_{\mathcal W} = 2\pi/V^{1/3} = 0.0185` on
    this cutsky (excess over the mocks in bootstrap sigma):

    ============================  =====  =====  =====  =====  =====  =====  =====  =====
    k                             0.033  0.051  0.071  0.091  0.111  0.130  0.150  0.170
    ============================  =====  =====  =====  =====  =====  =====  =====  =====
    :math:`3\theta_W^2`            0.97   0.39   0.21   0.12   0.08   0.06   0.05   0.04
    ``B000`` r(k,k+dk), tie off    +0.2   -2.4   -4.5   -2.1   -2.9   -4.8   -6.2   -5.0
    ``B000`` r(k,k+dk), tie on     +1.9   +0.1   -0.9   +1.1   +0.5   -0.8   -1.8   -1.2
    ``B202`` r(k,k+dk), tie on     +3.0   +3.7   +0.8   +1.9   -0.1   +1.7   +1.6   +1.4
    ============================  =====  =====  =====  =====  =====  =====  =====  =====

    ``B000`` is 2 to 6 sigma low at seven of eight bins without ``tie_window`` and within 1.9 sigma at every bin with
    it. ``B202`` overshoots only where :math:`3\theta_W^2 \gtrsim 0.4`, where the expansion stops converging, and is
    within ~2 sigma from ``k = 0.07`` up. The repair for those two bins is the second-order term, not a redesign of this
    block.

    **Two bookkeeping suspects are dead.** *The primed tied leg carries bin i's magnitude, not bin j's*: true, and it
    matters nowhere. :func:`get_S` takes unit vectors, so the projection is magnitude-blind, and the only other use is
    the primed closure leg inside :math:`T`, where :math:`k_i` is the *required* value. Three things are wanted -- the
    primed triangle closes, :math:`T` closes, leg :math:`j` sits in bin :math:`j` -- and they are two constraints on one
    vector; the primed triangle's closure is the estimator's own, and pinning the tie takes :math:`T`'s, so "unpin the
    tie" is not an option. *The tie's cross spectrum is evaluated one-sidedly*, at :math:`k_i` rather than
    :math:`(P(k_i) + P(k'_j))/2` -- the asymmetry worth 25% / 6% in :func:`_block_bb_ppp_window`. Implemented here it
    moves ``B202``'s induced correlation from +0.267 to +0.266 and costs 3x the runtime: ``PPP`` chooses a side for each
    of three spectra, this block has one spectrum whose two ends differ only by the bin mismatch.

    **The 6% variance loss is not explained by** :math:`\theta_{\mathcal W}`: it is flat in ``k`` (``B000``
    0.98/0.91/0.99/... -> 0.95/0.86/0.93/...), so it is the redistribution moving weight off the diagonal. The ``B000``
    ``PT`` row sum is conserved to a few per cent above the lowest bin (0.88, 1.15, 1.08, 1.07, 1.05, ..., 1.00);
    whether the diagonal should fall that far is open, and ``PPP`` is independently 20-40% *short* on its own row sum.
    That loss is the one reason to keep ``tie_window=False`` within reach.

    On the uniform-box window of ``claude_cov3_window/box_limit.py --term PT`` the diagonal goes to 0.76-0.85 of the
    periodic answer with ``tie_window``, against 1.027 with the selector -- not a failure by itself, since a box-shaped
    *window* does couple bins, but ``test_cov3.py::test_window_periodic_approximation`` should leave it off.

    **The trispectrum's soft internal momenta are masked** (``qmin`` on :func:`_bb_tie_terms`), and the block does not
    work without it: the tie fixes :math:`\mathbf k_i + \mathbf k'_j` alone, so every other internal pair and triple sum
    is free to vanish, taking :math:`P(q)/q^2` with it; unmasked the *box* block is about :math:`10^7` too large and
    falls as :math:`{\rm order}^{-2}`. A box-limit ratio cannot show this -- the windowed block is the box block with
    one volume swapped, so the two diverge together and their ratio converges onto nothing. Only an absolute convergence
    scan shows it.
    """
    # Tie volume V_tie = 1 / Q_W(s -> 0)
    volume = _tie_volume(geometry)
    selected = [(i, j) for i in range(3) for j in range(3)
                if pairs is None or (i, j) in pairs]
    out = None
    # Every pairing but (3, 3): the box tie terms with the window substitutions
    single_pairs = [pair for pair in selected if pair != (2, 2)]
    if single_pairs:
        out = _bb_tie_terms(spectra, rows, columns, geometry, order, -1., 'PT', batch_size, None, single_pairs,
                            tie_volume=volume, closure_min=closure_min, tie_window=tie_window)
    # The doubly-derived (3, 3) pairing
    if (2, 2) in selected:
        doubly_derived = _c22_tie(spectra, rows, columns, geometry, order, -1., 'PT', batch_size,
                                  tie_volume=volume, closure_min=closure_min)
        out = doubly_derived if out is None else [[value + added for value, added in zip(out_row, added_row)]
                                                  for out_row, added_row in zip(out, doubly_derived)]
    return out




def _block_bb_bb(spectra, rows, columns, geometry, order, batch_size=None, count=None, pairs=None,
                 closure_min=None):
    r"""The connected ``Cov[B, B]`` ``BB`` term in a periodic box.

    .. math::
        {\rm Cov}^{BB} = \mathfrak{A} \sum_{i,j=1}^{3} \frac{W(k_i, k'_j)}{\tilde N_{\rm mode}(k_i, k'_j)}\,
            B^{(N)}_{f_i f_{r_1} f_{r_2}}(\mathbf k_i, \mathbf k_{r_1}, \mathbf k_{r_2})\,
            B^{(N)}_{f'_j f'_{s_1} f'_{s_2}}(\mathbf k'_j, \mathbf k'_{s_1}, \mathbf k'_{s_2})
            \Big|_{\mathbf k'_j = +\mathbf k_i},

    the nine tie pairings of :func:`_bb_tie_terms` with ``sign = +1``: :math:`\mathfrak A` the estimator measure (notes
    Eq. (79)), :math:`W / \tilde N_{\rm mode}` the top-hat and mode count of notes Eq. (132) (arXiv:1908.06234 Eqs.
    (45)-(47)), :math:`B^{(N)}` with its tied leg first (notes Eq. (126)). Five angles remain after the tie.

    References: notes Eqs. (141), (143) (Sec. III E), Eq. (69) (Sec. II E 2); arXiv:1908.06234 Eqs. (31), (B8), with the
    :math:`H^2 H'^2` correction of notes Sec. III I.

    Parameters
    ----------
    spectra : Spectra
        Theory and discreteness; supplies :math:`B^{(N)}`.
    rows, columns : dict
        Unprimed (rows) and primed (columns) bispectrum groups of :func:`_group`.
    geometry : BoxGeometry
        Supplies the volume :math:`V` and the mode count.
    order : int
        Gauss-Legendre nodes per angular axis (``order5``).
    batch_size : int, optional
        Quadrature nodes per compiled call.
    count : ModeCount, optional
        Discrete mode counter for ``nmodes='mesh'``; ``None`` is the continuum count.
    pairs : list of tuple, optional
        Restrict the nine pairings ``(i, j)`` (0-based, 2 the closure leg). A subset is a diagnostic.
    closure_min : float, optional
        Floor on unconstrained closure legs; ``None`` is the box fundamental. See :func:`_bb_tie_terms`.

    Returns
    -------
    out : list of list of array
        ``out[iell][jell]``, shape ``(nbins_u, nbins_p)``.
    """
    # The nine tie pairings, tie sign +1
    return _bb_tie_terms(spectra, rows, columns, geometry, order, 1., 'BB', batch_size, count, pairs,
                         closure_min=closure_min)


def _block_bb_pt(spectra, rows, columns, geometry, order, batch_size=None, count=None, pairs=None,
                 closure_min=None, qmin=None, qwidth=0.):
    r"""The connected ``Cov[B, B]`` ``PT`` term in a periodic box.

    .. math::
        {\rm Cov}^{PT} = \mathfrak{A} \sum_{i,j=1}^{3} \frac{W(k_i, k'_j)}{\tilde N_{\rm mode}(k_i, k'_j)}\,
            P^{(N)}_{f_i f'_j}(k_i)\, T^{(N)}_{f_{r_1} f_{r_2} f'_{s_1} f'_{s_2}}
            (\mathbf k_{r_1}, \mathbf k_{r_2}, \mathbf k'_{s_1}, \mathbf k'_{s_2})
            \Big|_{\mathbf k'_j = -\mathbf k_i},

    the nine tie pairings of :func:`_bb_tie_terms` with ``sign = -1``. The tie sign is opposite to ``BB`` and is
    physical: the four untied legs close only on :math:`\mathbf k'_j = -\mathbf k_i`, and the relative orientation of
    the two triangles enters :math:`T^{(N)}` (notes Eq. (127)) through sums such as :math:`\mathbf k_r + \mathbf k'_s`.

    References: notes Eqs. (145)-(147) (Sec. III F), Eq. (71) (Sec. II E 3); arXiv:1908.06234 Eqs. (32), (B9), with the
    :math:`H^2 H'^2` correction of notes Sec. III I.

    Parameters
    ----------
    spectra : Spectra
        Theory and discreteness; supplies :math:`P^{(N)}` and :math:`T^{(N)}`.
    rows, columns : dict
        Unprimed (rows) and primed (columns) bispectrum groups of :func:`_group`.
    geometry : BoxGeometry
        Supplies the volume :math:`V` and the mode count.
    order : int
        Gauss-Legendre nodes per angular axis (``order5``).
    batch_size : int, optional
        Quadrature nodes per compiled call.
    count : ModeCount, optional
        Discrete mode counter for ``nmodes='mesh'``; ``None`` is the continuum count.
    pairs : list of tuple, optional
        Restrict the nine pairings ``(i, j)`` (0-based, 2 the closure leg). A subset is a diagnostic.
    closure_min : float, optional
        Floor on unconstrained closure legs; ``None`` is the box fundamental.
    qmin : float, optional
        Mask on the trispectrum's soft internal momenta; ``None`` is the box fundamental, ``0.`` masks nothing. Without
        it the block does not converge. See :func:`_bb_tie_terms`.
    qwidth : float, default=0.
        Width of a smooth edge on that mask, as a fraction of ``qmin``; a taper was measured to bias the block and is
        not recommended. See :func:`_bb_tie_terms`.

    Returns
    -------
    out : list of list of array
        ``out[iell][jell]``, shape ``(nbins_u, nbins_p)``.
    """
    # The nine tie pairings, tie sign -1
    return _bb_tie_terms(spectra, rows, columns, geometry, order, -1., 'PT', batch_size, count, pairs,
                         closure_min=closure_min, qmin=qmin, qwidth=qwidth)


def _block_bb_p6(spectra, rows, columns, geometry, order, batch_size=None, size=None, seed=0,
                 closure_min=None):
    r"""The connected six-point ``Cov[B, B]`` ``P6`` term: seven angles, no delta and no window kernel left.

    .. math::
        {\rm Cov}^{P_6} = \mathfrak{A}\, \frac{1}{V^{(6)}_{abc,a'b'c'}}\,
            P^{(N)}_{6,abc\,a'b'c'}(\mathbf k_1, \mathbf k_2, \mathbf k_3, \mathbf k'_1, \mathbf k'_2, \mathbf k'_3),

    with :math:`\mathfrak A` the estimator measure (notes Eq. (79)) and :math:`P_6^{(N)}` the connected :math:`P_6` plus
    its three shot lines -- one, two and three cross coincidences, built from the five-, four- and three-point spectra
    (:meth:`Spectra.six_point_shot`). :math:`1/V^{(6)}` is ``geometry.inverse_volume`` of the two field triples:
    :math:`1/V` in a box, :math:`\int W^6 / (I_{abc} I_{a'b'c'})` on a survey (notes Eq. (91)), the angular measure
    being the box's unchanged. Both triangles are integrated freely (``'m?pmp?p'`` nodes, three axes unprimed and four
    primed), sampled by scrambled Sobol points when ``size`` is set.

    References: notes Eq. (84) (Sec. II E 5), Eq. (73) (Sec. II E 4); box limit notes Eq. (148) (Sec. III G),
    arXiv:1908.06234 Eqs. (33), (B4)-(B6), with the missing six-star topology of Eq. (A11) supplied by ``theory`` (notes
    Sec. III I).

    Parameters
    ----------
    spectra : Spectra
        Theory and discreteness; supplies :math:`P_6^{(N)}`.
    rows, columns : dict
        Unprimed (rows) and primed (columns) bispectrum groups of :func:`_group`.
    geometry : BoxGeometry or SurveyGeometry
        Supplies :math:`1/V^{(6)}` and, with shot windows, the coincidence-order ratios.
    order : int
        Nodes per angular axis when gridded (``order7``).
    batch_size : int, optional
        Quadrature nodes per compiled call.
    size : int, optional
        Number of scrambled Sobol points (``p6_size``); ``None`` grids the seven axes instead.
    seed : int, default=0
        Sobol scrambling seed.
    closure_min : float, optional
        Floor on both closure legs; ``None`` is :func:`_closure_floor` of :math:`1/V^{(6)}`.

    Returns
    -------
    out : list of list of array
        ``out[iell][jell]``, shape ``(nbins_u, nbins_p)``.

    Notes
    -----
    Both triangles' closure legs are derived and unconstrained here, and :math:`P_6`'s shot lines put power spectra on
    them, so both are floored -- see ``closure_min`` on :func:`_bb_tie_terms`. Sobol sampling makes this block's own
    convergence rate hard to read, but it has the same two legs as the blocks where the effect was measured.

    A product grid aliases this integrand badly -- a sign-changing sum over 1296 trees whose structure lives on joint
    diagonals :math:`|\mathbf k_i + \mathbf k'_j| \to 0` (measured: still ~50% wrong at 10 nodes per axis, wrong-signed
    at 4) -- which is why Sobol is the default; see the module docstring.

    With ``geometry.shot_windows``, the lines with ``m`` coincidences are weighted by the ratios of
    :meth:`SurveyGeometry.shot_ratios` for the grouping :math:`(c\,c')(a\,a'\,b\,b')`, up to three cross ties
    (:func:`_run_shot`).
    """
    # Binned leg magnitudes: unprimed along the row axis, primed along the column axis
    k1_u, k2_u = rows['k'][0][:, None], rows['k'][1][:, None]
    k1_p, k2_p = columns['k'][0][None, :], columns['k'][1][None, :]
    fields = tuple(rows['fields']) + tuple(columns['fields'])
    block_shape = (rows['k'].shape[1], columns['k'].shape[1])
    # Floor on both closure legs: lower bound x_lo of each triangle's x axis
    if closure_min is None:
        closure_min = _closure_floor(1. / geometry.inverse_volume(rows['fields'], columns['fields']))
    x_floor_u = _closure_x_floor(k1_u, k2_u, closure_min)
    x_floor_p = _closure_x_floor(k1_p, k2_p, closure_min)
    # 'M' marks an x axis on [0, 1], mapped per bin onto [x_lo, 1] by `_map_axis`
    x_kind = 'm' if x_floor_u is None else 'M'
    nodes, weights = quad_nodes('m{}pmp{}p'.format(x_kind, x_kind), order, size=size, seed=seed)

    # Each triangle carries its own bin axis and no more: the unprimed legs broadcast to
    # (nbin_u, 1), the primed to (1, nbin_p). Using the full block shape here instead costs a
    # factor nbin_p in every intermediate of the 1296-tree six-point sum.
    shape_u, shape_p = jnp.shape(k1_u * k2_u), jnp.shape(k1_p * k2_p)

    def term(node, x_lo_u=x_floor_u, x_lo_p=x_floor_p):
        # Unprimed triangle: azimuth fixed, (cosine, x, azimuth) = node[0:3]
        x_u, jacobian_u = _map_axis(node[1], x_lo_u, shape_u)
        khat1_u = jnp.broadcast_to(_dirhat(node[0], 0.), shape_u + (3,))
        khat2_u = _bhat(khat1_u, x_u, node[2])
        # Primed triangle: (cosine, azimuth, x, azimuth) = node[3:7]
        x_p, jacobian_p = _map_axis(node[5], x_lo_p, shape_p)
        khat1_p = jnp.broadcast_to(_dirhat(node[3], node[4]), shape_p + (3,))
        khat2_p = _bhat(khat1_p, x_p, node[6])
        kvec1_u, kvec2_u = k1_u[..., None] * khat1_u, k2_u[..., None] * khat2_u
        kvec1_p, kvec2_p = k1_p[..., None] * khat1_p, k2_p[..., None] * khat2_p
        # P_6^(N) on the six legs (closure legs -k1 - k2), times the x Jacobians and 1/V^(6), notes Eq. (84)
        value = (spectra.six_point_shot(fields, [kvec1_u, kvec2_u, -kvec1_u - kvec2_u],
                                        [kvec1_p, kvec2_p, -kvec1_p - kvec2_p])
                 * jacobian_u * jacobian_p
                 * geometry.inverse_volume(rows['fields'], columns['fields']))
        return value, khat1_u, khat2_u, khat1_p, khat2_p

    # cross ties between the two triangles, up to three: grouped (c f)(a d b e)
    (field_a, field_b, field_c), (field_d, field_e, field_f) = rows['fields'], columns['fields']
    shot_ratios = (geometry.shot_ratios((field_c, field_f), (field_a, field_d, field_b, field_e), degree=3)
                   if geometry.shot_windows else None)
    return _run_shot(term, nodes, weights, batch_size, block_shape, rows['ells'], columns['ells'], 3, 3, shot_ratios)


# ======================================================================================
# entry point
# ======================================================================================

#: Blocks, in the paper's own naming. ``compute_spectrum3_covariance(..., terms=...)`` selects a
#: subset, which is how the per-term curves of the paper's Figures 1-4 are produced.
TERMS = ('PP', 'T', 'PB', 'P5', 'PPP', 'BB', 'PT', 'P6')

#: Quadrature defaults. ``order`` is the number of nodes per angular axis for the gridded blocks;
#: ``p6_size`` and ``p5_size`` switch those blocks to scrambled Sobol with that many points
#: (``None`` grids them instead). Every one of these is scanned in ``test_convergence.py``.
DEFAULTS = dict(order3=16, order5=8, order7=6, p5_size=None, p6_size=1 << 13, seed=0,
                tie_window=True)


def _group(observable):
    r"""Group the observable's leaves by field tuple and binning.

    Multipoles sharing a field tuple and a binning are integrated together: the angular integrand is the same for all of
    them and only the projection weight differs, so the expensive spectra are evaluated once per group pair rather than
    once per multipole pair. The field tuple is part of the key: two tracers binned the same way are different
    observables.

    Parameters
    ----------
    observable : ObservableTree
        Power spectrum (2 fields) and/or bispectrum (3 fields) multipoles.

    Returns
    -------
    groups : list of dict
        One per group, with ``key``, ``nfields``, ``fields``, ``k`` (bin coordinates, ``(nbins,)`` for a spectrum,
        ``(2, nbins)`` for a bispectrum), ``dk`` (bin width per bin), ``edges`` (``(nbins, 2)`` or ``(nbins, 2, 2)``),
        ``ells`` (the leaves' multipoles), ``index`` (the leaves' positions in ``observable``) and ``size`` (``nbins``).

    Raises
    ------
    ValueError
        For a bispectrum binning whose two legs have different widths -- the top-hat of arXiv:1908.06234 Eq. (45) (notes
        Eq. (132)) assumes one -- and for any observable that is not 2- or 3-point.
    """
    groups = []
    for index, (label, leaf) in enumerate(observable.items(level=None)):
        nfields = len(label['fields'])
        edges = np.asarray(leaf.edges('k'))
        coords = np.asarray(leaf.coords('k', center='mid_if_edges_and_nan')).T
        # Bin width per bin; a bispectrum needs one width on both legs
        if nfields == 2:
            dk = edges[:, 1] - edges[:, 0]
        elif nfields == 3:
            widths = edges[..., 1] - edges[..., 0]
            dk = widths[:, 0]
            if not np.allclose(widths, dk[:, None]):
                raise ValueError('the paper\'s Eq. (45) top-hat assumes one bin width; this '
                                 'bispectrum binning has different widths on its two legs')
        else:
            raise ValueError(f'unsupported {nfields}-point observable')
        # The field tuple is part of the key, not just carried along: two tracers binned the same
        # way are different observables, and merging them would evaluate one's spectra for the
        # other's covariance.
        fields = tuple(label['fields'])
        key = (fields, edges.shape, edges.tobytes())
        # Append the leaf to its group, or open a new group
        for group in groups:
            if group['key'] == key:
                group['ells'].append(label['ells'])
                group['index'].append(index)
                break
        else:
            groups.append(dict(key=key, nfields=nfields, fields=fields, k=coords, dk=dk,
                               edges=edges, ells=[label['ells']], index=[index],
                               size=len(coords.T)))
    return groups


def _subbin_group(g, count, nsub):
    r"""A radially sub-binned copy of a group, and the matrix that contracts back to the original bins.

    arXiv:1908.06234 Eq. (43) (notes Eq. (134)) evaluates the spectra at one representative :math:`k` per bin. What an
    estimator averages is the bin's modes, and for a Gaussian term that is :math:`\langle P^2 \rangle`, not
    :math:`P(\bar k)^2` -- the two differ by the variance of :math:`P` across the bin, which is large wherever the bin
    is wide compared with :math:`k`. Splitting each bin into ``nsub`` radial shells and contracting the sub-binned
    covariance with the mode weights recovers it exactly, because sub-shells at different radii are disjoint sets of
    modes:

    .. math::
        \sum_r (N_r/N)^2 \, 2 P_r^2/N_r = (2/N) \langle P^2\rangle.

    For a bispectrum bin the expansion runs over **both** binned legs, so the coarse bin's :math:`k_1 \neq k_2`
    triangles are included -- which is exactly what a coarse ``sugiyama-diagonal`` bin contains and what rebinning a
    finer *diagonal* covariance would miss. Used for ``PP`` and ``PPP`` in a box with ``nmodes='mesh'``.

    Parameters
    ----------
    g : dict
        A group of :func:`_group`.
    count : ModeCount
        Mode counter of the coarse bin width; :meth:`ModeCount.subbins` gives the sub-shell centres, mode weights and
        edges.
    nsub : int
        Sub-shells per binned leg.

    Returns
    -------
    sub : dict
        The sub-binned group, ``nbins * nsub`` bins for a spectrum, ``nbins * nsub**2`` for a bispectrum.
    W : array
        Contraction matrix, shape ``(nbins, sub['size'])``: the coarse covariance is ``W @ C_sub @ W'.T``.
    """
    nbins, nfields = g['size'], g['nfields']
    if nfields == 2:
        # Power spectrum: nsub sub-shells per bin, with their centres, mode weights and edges
        ksub, mode_weights, edges_sub = count.subbins(np.asarray(g['edges']), nsub)
        sub = dict(g, k=ksub.ravel(), edges=edges_sub.reshape(-1, 2),
                   dk=(edges_sub[..., 1] - edges_sub[..., 0]).ravel(), size=nbins * nsub)
        # Each coarse bin is the mode-weighted sum of its own sub-shells
        contraction = np.zeros((nbins, nbins * nsub))
        for ibin in range(nbins):
            contraction[ibin, ibin * nsub:(ibin + 1) * nsub] = mode_weights[ibin]
        return sub, contraction
    # Bispectrum: nsub sub-shells on each of the two binned legs
    edges = np.asarray(g['edges'])                               # (nbins, 2, 2)
    k1, mode_weights1, edges1 = count.subbins(edges[:, 0], nsub)
    k2, mode_weights2, edges2 = count.subbins(edges[:, 1], nsub)
    # All nsub x nsub (k1, k2) sub-bin pairs of each coarse bin, k1 the slow index
    ksub = np.stack([np.repeat(k1, nsub, axis=1), np.tile(k2, (1, nsub))], axis=0)
    edges_sub = np.stack([np.repeat(edges1, nsub, axis=1), np.tile(edges2, (1, nsub, 1))], axis=2)
    sub = dict(g, k=ksub.reshape(2, -1), edges=edges_sub.reshape(-1, 2, 2),
               dk=(edges1[..., 1] - edges1[..., 0]).reshape(nbins, nsub).repeat(nsub, axis=1).ravel(),
               size=nbins * nsub * nsub)
    # Each coarse bin is the sum of its sub-bin pairs weighted by the product of the two legs' mode weights
    contraction = np.zeros((nbins, nbins * nsub * nsub))
    for ibin in range(nbins):
        contraction[ibin, ibin * nsub * nsub:(ibin + 1) * nsub * nsub] = np.outer(mode_weights1[ibin],
                                                                                  mode_weights2[ibin]).ravel()
    return sub, contraction


def compute_spectrum3_covariance(window2, window3, observable, theory=None, shotnoise: float=0.,
                                 cache=None, batch_size=None,
                                 terms=TERMS, nmodes='continuum', nsub=(4, 2), coincidence_orders=None,
                                 count_power_shot=True, devices=None, coincidence_damping=None, shot_windows=False,
                                 coincidence_amplitudes=None, **options):
    r"""Analytic covariance of power spectrum and bispectrum multipoles, in a periodic box or on a survey window.

    arXiv:1908.06234 term by term, generalised to multiple fields and to a survey window following the notes
    (desi-cov3-notes/ms.pdf). The block :math:`{\rm Cov}[X, Y]` of every pair of observable leaves is the sum of the
    requested ``terms``:

    ==========  ===================  ==================================  ======================================
    term        block                notes (unwindowed / windowed)       arXiv:1908.06234
    ==========  ===================  ==================================  ======================================
    ``PP``      ``Cov[P, P]``        Eq. (38); window: Sec. II B 4       Eqs. (10), (43)
    ``T``       ``Cov[P, P]``        Eq. (39); :math:`1/V^{(4)}` (89)    Eqs. (13), (14), (36)
    ``PB``      ``Cov[P, B]``        Eq. (50); window: Sec. II C 3       Eqs. (23), (48)
    ``P5``      ``Cov[P, B]``        Eq. (51); :math:`1/V^{(5)}` (90)    Eqs. (26), (27), (36)
    ``PPP``     ``Cov[B, B]``        Eq. (66) / Eq. (80)                 Eqs. (29), (49), (B7)
    ``BB``      ``Cov[B, B]``        Eq. (69) / Eq. (81)                 Eqs. (31), (B8)
    ``PT``      ``Cov[B, B]``        Eq. (71) / Eqs. (82), (83)          Eqs. (32), (B9)
    ``P6``      ``Cov[B, B]``        Eq. (73) / Eq. (84)                 Eqs. (33), (B4)-(B6)
    ==========  ===================  ==================================  ======================================

    (:data:`TERMS`; ``Cov[B, P]`` is ``Cov[P, B]`` transposed). Each bispectrum block is projected with the estimator
    measure :math:`\mathfrak A` of notes Eq. (79), the box limit of every block is collected in notes Sec. III, and the
    :math:`M` of Eqs. (B7)-(B9) is used with :math:`H^2 H'^2` (notes Sec. III I). The discreteness lines
    :math:`P^{(N)}`, :math:`B^{(N)}`, :math:`T^{(N)}`, :math:`P_5^{(N)}` and the :math:`P_6` shot lines (notes Eqs.
    (33), (126)-(128), (148)) are rebuilt here from the connected spectra and the pair amplitude ``shotnoise``.

    **Box or survey** is decided by the type of ``window2``. A :class:`MeshAttrs` is a periodic box: one volume
    :math:`V = \prod {\rm boxsize}`, the radial deltas resolved exactly into :math:`W/\tilde N_{\rm mode}` (notes Eq.
    (132)) by :class:`BoxGeometry`. Anything else is a survey window, handled by :class:`SurveyGeometry`: ``PP``,
    ``PB``, ``PPP``, ``BB`` and ``PT`` take their windowed integrals (:func:`_block_pp_gaussian_window`,
    :func:`_block_pb_unconnected_window`, :func:`_block_bb_ppp_window`, :func:`_block_bb_bb_window`,
    :func:`_block_bb_pt_window`), while ``T``, ``P5``, ``P6`` are purely connected and keep the box's angular measure,
    the window entering only as :math:`1/V^{(n)}` (notes Eqs. (89)-(91)). The final matrix is symmetrised,
    :math:`(C + C^T)/2`.

    **Coincidence amplitudes** (notes Sec. VII B, step 3): with :math:`(A_1, A_2, A_3)` the whole covariance is
    evaluated at the pair level :math:`A_1 s`, which puts :math:`A_1^m` on every line with :math:`m` pair coincidences,
    :math:`P^{(N)}` and :math:`B^{(N)}` included, and :math:`(A_3/A_1^3 - 1)` times the order-3 lines of ``T``, ``P5``,
    ``P6`` and ``PT`` is added (``PT``'s with ``count_power_shot=False``, its :math:`P^{(N)}` constant left at
    :math:`A_1`):

    .. math::
        C = C\big|_{s \to A_1 s} + \Big(\frac{A_3}{A_1^3} - 1\Big)
            \sum_{X \in \{T, P_5, P_6, PT\}} C_X^{(m=3)}\big|_{s \to A_1 s}.

    This requires :math:`A_2 = A_1^2`: the constant of :math:`B^{(N)}` is the square of its pair level, so a separate
    :math:`A_2` has no place in ``PB``, ``PPP``, ``BB``. The halo model satisfies it exactly.

    Parameters
    ----------
    window2 : MeshAttrs or covariance window
        The box, or the two-anchor covariance window of :func:`compute_fkp2_covariance_window`. Of a box only
        ``boxsize`` is used, and ``meshsize`` with ``nmodes='mesh'``. Build a survey window with ``split=<seed>``
        (disjoint random subsamples, notes Eq. (31)), or the randoms' self-pairs inflate
        :math:`1/Q_{\mathcal W}(s \to 0)` by up to 33%.
    window3 : MeshAttrs, covariance window or None
        For a box, the same box (checked to agree) or ``None``, meaning ``window2``. For a survey, the three-anchor
        window of :func:`compute_fkp3_covariance_window`, required by ``PPP`` only.
    observable : ObservableTree
        Power spectrum and/or bispectrum multipoles, giving the fields, multipoles and binning. Bispectrum leaves carry
        ``(k1, k2)`` per bin with the closure leg free (arXiv:1908.06234 Eq. (34)), with one bin width on both legs.
    theory : callable, optional
        ``theory(fields)`` returns the **connected** ``len(fields)``-point spectrum as a callable of ``len(fields) - 1``
        independent wavevectors, or ``None`` if that order is not modelled;
        :func:`jaxpower.pt.make_spectrum_redshift_tracer` supplies the tree-level ones (optionally with the vertex model
        of notes Eq. (182)). It must carry no stochastic terms: all discreteness is added here. ``None``: no clustering,
        shot noise only.
    shotnoise : float, dict or callable, default=0.
        The pair coincidence amplitude :math:`1/\bar n` in a box, :math:`N_{ab}/I_{ab}` on a survey (notes Eq. (33));
        the higher coincidences are its powers (products of disjoint pairs). A ``{(a, b): value}`` dict gives
        cross-field amplitudes, a callable ``shotnoise(first, second)`` any pair of fields (e.g. pre- and
        post-reconstruction copies of one catalogue); ``{2: sn2}`` is accepted, higher weight moments are refused (see
        :class:`Spectra`).
    cache : dict, optional
        Reused across calls: window tables (Hankel and rebinning matrices) and :class:`ModeCount` counters.
    batch_size : int, optional
        Quadrature nodes per compiled call.
    terms : tuple, default=TERMS
        Which blocks to include; this is how the per-term curves of the paper's Figures 1-4 are produced.
    nmodes : str, default='continuum'
        ``'continuum'`` uses Eq. (43)'s :math:`4 \pi k^2 \Delta k V / (2\pi)^3`, what the paper does and what
        reproducing it needs. ``'mesh'`` counts the grid modes of ``window2`` (:class:`ModeCount`), what a measurement
        on that mesh actually averages over: use it whenever the covariance is compared with mocks measured on a known
        grid, with ``window2.meshsize`` that grid's. Box only, and one bin width per observable leaf.
    nsub : tuple, default=(4, 2)
        Radial sub-shells per bin for power spectrum and bispectrum legs (:func:`_subbin_group`), applied to ``PP`` and
        ``PPP``. Effective only in a box with ``nmodes='mesh'``, which then needs one bin width for the whole
        observable.
    coincidence_orders : int, optional
        Split the covariance by the number of pair coincidences its lines carry: return ``{m: CovarianceMatrix}`` for
        ``m = 0 .. coincidence_orders``, the lines with ``m`` powers of ``shotnoise``, which sum to the covariance.
        Every term is a polynomial of degree at most 3 in the pair amplitude (six points hold at most three disjoint
        pairs), so 3 splits all of them; one extra level checks the degree. The terms built on :func:`_run` (``T``,
        ``P5``, ``P6``, ``PT``, and ``PB``, ``PPP`` in a box) evaluate every level in one pass, the connected spectra
        computed once; the others are assembled once per level. Without ``shot_windows`` the box weights
        :math:`\bar n^{-(4-m)}` are kept on a survey, short of notes Eq. (35) by :math:`n_m (N/I)^{-(4-m)}` order by
        order (notes Eq. (36)); this split exposes each order.
    count_power_shot : bool, default=True
        With ``coincidence_orders``: whether the constant of :math:`P^{(N)} = P + 1/\bar n` in ``PP``, ``PB``, ``PPP``,
        ``PT`` counts as a coincidence. ``False`` keeps it at order 0, so that the orders count the coincidences inside
        :math:`B^{(N)}, T^{(N)}, P_5^{(N)}, P_6^{(N)}` alone -- what a per-order amplitude of the tracer multiplies,
        ``PT`` then carrying :math:`T`'s coincidences only. The orders still sum to the covariance.
    devices : str, int or list, optional
        Compute the terms concurrently, one per device: ``'all'`` (every local device), a count, or a list of devices.
        Each term runs in its own thread pinned to a free device with :func:`jax.default_device`, the longest first
        (``_TERM_COST``), and the terms are summed -- they partition the covariance (``test_terms_are_additive``). The
        wall time is then about that of the longest term. Combines with ``coincidence_orders``.
    coincidence_damping : callable, optional
        ``coincidence_damping(first, second, kfirst, ksecond)``, the factor of every coincidence between the fields
        ``first`` and ``second`` given the momenta of the two coinciding legs. For fields that are the same objects
        displaced -- pre- and post-reconstruction, with ``shotnoise`` nonzero across them -- it is the average phase of
        the displacement between the two copies. ``None``: 1.
    shot_windows : bool, default=False
        Give every shot line the window of its own merged points rather than the clustering window (approximation 2 of
        the module docstring, notes Eq. (88), lifted). The survey windows must have been built with
        ``compute_fkp2_covariance_window(..., shot=True)``. Exact for ``PP``; for the purely connected ``T``, ``P5``,
        ``P6`` through the coincidence-order ratios of :meth:`SurveyGeometry.shot_ratios`, exact for them since they see
        the window only through :math:`1/V^{(n)}`; ``PPP``, ``BB``, ``PT`` split their spectra into pieces on merged
        windows. Ignored in a box, which has one shot-noise level. Combines with ``coincidence_orders``.
    coincidence_amplitudes : tuple, optional
        :math:`(A_1, A_2, A_3)`, the non-Poisson amplitudes of the lines with 1, 2, 3 pair coincidences (Poisson: all
        1), e.g. the halo model's :math:`A_1 = 1 + x`, :math:`A_2 = (1 + x)^2`,
        :math:`A_3 = 1 + 3x + \bar n^{-1} \int dn \langle N(N-1)(N-2) \rangle`, :math:`x = \bar n P_{1h}(0)`. ``theory``
        must then be the clustering part only: every coincidence is added here, once. Construction above; raises unless
        :math:`A_2 = A_1^2` (relative tolerance 1e-3).
    **options
        Quadrature settings, defaults :data:`DEFAULTS`: ``order3`` (16; nodes per axis of ``PP``, ``T``, ``PB``, and of
        ``PPP`` in a box), ``order5`` (8; ``P5``, ``BB``, ``PT``, and ``PPP`` on a survey), ``order7`` (6; ``P6`` when
        gridded), ``p5_size`` (``None``: ``P5`` gridded; else that many scrambled Sobol points), ``p6_size`` (8192 Sobol
        points for ``P6``; ``None`` grids it), ``seed`` (0, Sobol scrambling), ``tie_window`` (``True``; survey ``PT``
        only, see :func:`_block_bb_pt_window`). Each is scanned in ``test_convergence.py``.

    Returns
    -------
    covariance : CovarianceMatrix or dict
        The covariance of ``observable``, blocks of excluded terms zero; with ``coincidence_orders``, a dict
        ``{m: CovarianceMatrix}``.

    Raises
    ------
    ValueError
        If ``coincidence_amplitudes`` has :math:`A_2 \neq A_1^2`; if the two box windows differ; if ``PPP`` is requested
        on a survey with ``window3=None``; if ``nmodes`` is not ``'continuum'``/``'mesh'``, or ``'mesh'`` on a survey or
        with several bin widths.
    """
    if coincidence_amplitudes is not None:
        A1, A2, A3 = (float(amplitude) for amplitude in coincidence_amplitudes)
        if not np.isclose(A2, A1**2, rtol=1e-3, atol=0.):
            raise ValueError(f'coincidence_amplitudes needs A_2 = A_1^2 (got A_1 = {A1}, A_2 = {A2}): the constant of B^(N) is '
                             'the square of its pair level, so a separate A_2 cannot be represented')
        # 1. Every pair coincidence at the level A_1 / nbar: a line with m coincidences then carries A_1^m, which is the right
        #    amplitude for m = 1 and, since A_2 = A_1^2, for m = 2 -- in P^(N), B^(N) and the connected terms alike.
        if callable(shotnoise):
            raised_shotnoise = lambda first, second: A1 * shotnoise(first, second)
        else:
            raised_shotnoise = A1 * shotnoise
        common = dict(theory=theory, shotnoise=raised_shotnoise, batch_size=batch_size, nmodes=nmodes, nsub=nsub, devices=devices,
                      coincidence_damping=coincidence_damping, shot_windows=shot_windows, **options)
        covariance = compute_spectrum3_covariance(window2, window3, observable, terms=terms, cache=cache,
                                                  coincidence_orders=coincidence_orders, count_power_shot=count_power_shot, **common)
        # 2. The three-coincidence lines of the connected terms carry A_1^3 after step 1, but should carry A_3: add
        #    (A_3 / A_1^3 - 1) times them. In PT only T^(N)'s coincidences count, hence count_power_shot=False there.
        connected_terms = [term for term in ('T', 'P5', 'P6', 'PT') if term in terms]
        if connected_terms and not np.isclose(A3, A1**3, rtol=1e-12, atol=0.):
            third_order = 0.
            for term in connected_terms:
                orders = compute_spectrum3_covariance(window2, window3, observable, terms=(term,), cache={}, coincidence_orders=3,
                                                      count_power_shot=False, **common)
                third_order = third_order + np.asarray(orders[3].value())
            correction = (A3 / A1**3 - 1.) * third_order
            if coincidence_orders is None:
                covariance = covariance.clone(value=np.asarray(covariance.value()) + correction)
            else:
                covariance = dict(covariance)
                covariance[3] = covariance[3].clone(value=np.asarray(covariance[3].value()) + correction)
        return covariance
    if devices is not None:
        # The devices `devices` names: 'all' (every local device), a count (the first that many) or an explicit list
        if isinstance(devices, str):
            if devices != 'all':
                raise ValueError(f"devices must be 'all', a count or a list of devices, not {devices!r}")
            device_list = list(jax.local_devices())
        elif isinstance(devices, (int, np.integer)):
            device_list = list(jax.local_devices())[:int(devices)]
        else:
            device_list = list(devices)
        # Several devices: one term per device, concurrently, and the terms summed
        if len(device_list) > 1:
            selected = [term for term in TERMS if term in terms]
            return _terms_on_devices(lambda term: compute_spectrum3_covariance(
                window2, window3, observable, theory=theory, shotnoise=shotnoise, cache={}, batch_size=batch_size,
                terms=(term,), nmodes=nmodes, nsub=nsub, coincidence_orders=coincidence_orders,
                count_power_shot=count_power_shot, devices=None, coincidence_damping=coincidence_damping,
                shot_windows=shot_windows, **options), selected, device_list)
    # Split by coincidence order: the covariance assembled at several coincidence scales
    if coincidence_orders is not None:
        return _coincidence_orders(lambda: compute_spectrum3_covariance(
            window2, window3, observable, theory=theory, shotnoise=shotnoise, cache=cache, batch_size=batch_size,
            terms=terms, nmodes=nmodes, nsub=nsub, count_power_shot=count_power_shot, coincidence_damping=coincidence_damping,
            shot_windows=shot_windows, **options), int(coincidence_orders))
    # The periodic box is selected by passing a MeshAttrs, exactly as the retired implementation
    # did; anything else is a survey window. This is the `use_window_kernels` branch of
    # `_cov3_legacy.py`, expressed as which geometry object the blocks are handed.
    survey = not isinstance(window2, MeshAttrs)
    if window3 is None and not survey:
        # The box needs no 3-point window, and callers of the retired implementation passed None
        # rather than repeat the mesh. Both spellings work.
        window3 = window2
    if survey:
        # The blocks that are not yet written must refuse rather than fall through and return
        # box numbers for a survey.
        # The three purely connected terms need nothing but the right normalisation: their
        # angular measure is the box's unchanged and the window enters only as 1/V^(n), which
        # `inverse_volume` supplies -- 1/V^(4) for T, 1/V^(5) for P5, 1/V^(6) for P6, each the
        # integral of the window fields over the cross pairing of the two groups. `PP`, `PB`,
        # `PPP` and `BB` each have their own windowed integral, because each carries a radial
        # delta that a window smears into a dense bin coupling.
        # `PPP` is the only windowed block that needs the *three*-anchor window: its kernel has
        # three anchor pairs, not two. Say so here rather than let `window3.get(...)` fail with an
        # AttributeError six frames down -- `window3=None` is legal for a box, where it means the
        # box of `window2`, so it is an easy thing to pass by accident.
        if 'PPP' in terms and window3 is None:
            raise ValueError(
                'the cutsky PPP term needs the three-anchor covariance window: pass window3 from '
                'compute_fkp3_covariance_window. window3=None means "the box of window2", which '
                'is meaningful only for a periodic box.')
        volume = None
    else:
        if not np.allclose(np.asarray(window2.boxsize), np.asarray(window3.boxsize)):
            raise ValueError('window2 and window3 describe different boxes')
        volume = float(np.prod(np.asarray(window2.boxsize)))
    # Quadrature settings, and the theory and discreteness lines
    settings = dict(DEFAULTS, **options)
    spectra = Spectra(theory=theory, shotnoise=shotnoise, count_power_shot=count_power_shot,
                      coincidence_damping=coincidence_damping)
    groups = _group(observable)
    if nmodes not in ('continuum', 'mesh'):
        raise ValueError(f"nmodes must be 'continuum' or 'mesh', not {nmodes!r}")
    counts = {}
    if nmodes == 'mesh' and survey:
        raise ValueError("nmodes='mesh' counts the grid modes of a periodic box and means "
                         'nothing for a survey window, whose mode coupling is the window itself')
    if nmodes == 'mesh':
        # One counter per distinct bin width; the shell width is what defines the count.
        cache = {} if cache is None else cache
        # Every magnitude a block asks about is a bin edge or a closure leg built from two of
        # them, so twice the largest edge bounds the lot; `ModeCount` answers above it from the
        # continuum anyway, so this only sets where the discrete count is available.
        kmax = 2. * max(float(np.max(np.asarray(group['edges']))) for group in groups)
        for group in groups:
            for dk in np.unique(np.round(np.asarray(group['dk']), 12)):
                key = ('modecount', float(dk), float(kmax),
                       tuple(np.atleast_1d(window2.meshsize).tolist()))
                # Not `setdefault`: its default argument is evaluated whether or not the key is
                # present, so the counter would be rebuilt on every call and the cache would buy
                # nothing but memory.
                if key not in cache:
                    cache[key] = ModeCount(window2, float(dk), kmax=kmax)
                counts.setdefault(float(dk), cache[key])
        if any(np.ptp(np.round(np.asarray(group['dk']), 12)) > 0 for group in groups):
            raise ValueError("nmodes='mesh' needs one bin width per observable leaf")
    # Round the lookup the same way the keys were rounded: 0.03 - 0.01 is not 0.02 in binary.
    count = counts.get(round(float(np.asarray(groups[0]['dk']).ravel()[0]), 12),
                       None) if counts else None
    # Radial sub-binning of PP and PPP (box, nmodes='mesh'): sub-shell counters and sub-binned groups
    subcount, subgroups = None, None
    if count is not None and max(nsub) > 1 and not survey:
        widths = {float(width) for group in groups for width in np.atleast_1d(np.round(group['dk'], 12)).ravel()}
        if len(widths) > 1:
            raise ValueError("nmodes='mesh' with nsub > 1 needs one bin width for the whole "
                             'observable')
        dk = widths.pop()
        nsub_by_nfields = {2: nsub[0], 3: nsub[1]}
        subcount = {}
        for nfields, nsub_fields in nsub_by_nfields.items():
            if nsub_fields <= 1:
                continue
            key = ('modecount', float(dk / nsub_fields), float(kmax),
                   tuple(np.atleast_1d(window2.meshsize).tolist()))
            if key not in cache:
                cache[key] = ModeCount(window2, dk / nsub_fields, kmax=kmax)
            subcount[nfields] = cache[key]
        subgroups = [_subbin_group(group, count, nsub_by_nfields[group['nfields']])
                     if nsub_by_nfields[group['nfields']] > 1
                     else (group, np.eye(group['size'])) for group in groups]
    # Everything geometric the blocks touch goes through here; a survey window replaces this
    # object rather than adding a branch inside each block.
    geometry = (SurveyGeometry(window2, window3, cache, shot_windows=shot_windows) if survey
                else BoxGeometry(volume, count))
    nleaves = sum(len(group['index']) for group in groups)
    blocks = [[None] * nleaves for _ in range(nleaves)]

    # Block dispatcher: every pair of groups (upper triangle), the requested terms summed
    for igroup1, group1 in enumerate(groups):
        for igroup2, group2 in enumerate(groups):
            if igroup2 < igroup1:
                continue
            # Only the (2, 3) orientation is implemented, so a bispectrum group sitting before a
            # power spectrum group is computed the other way round and transposed. Relying on
            # some later (2, 3) pair to fill this in by symmetry only works while every power
            # spectrum leaf precedes every bispectrum one, which stops being true as soon as the
            # observable holds more than one tracer.
            swapped = (group1['nfields'], group2['nfields']) == (3, 2)
            row_group, column_group = (group2, group1) if swapped else (group1, group2)
            irow_group, icolumn_group = (igroup2, igroup1) if swapped else (igroup1, igroup2)
            nfields_pair = (row_group['nfields'], column_group['nfields'])
            group_value = None
            # The blocks of each term, with their quadrature settings: windowed integrals when the geometry is a
            # survey window (`geometry.directional`), the box blocks otherwise
            if nfields_pair == (2, 2):
                gaussian = (_block_pp_gaussian_window if geometry.directional
                            else _block_pp_gaussian)
                block_terms = [('PP', gaussian, dict(order=settings['order3'])
                                if geometry.directional else dict(order=settings['order3'], count=count)),
                               ('T', _block_pp_trispectrum,
                                dict(order=settings['order3'], batch_size=batch_size))]
            elif nfields_pair == (2, 3):
                unconnected = (_block_pb_unconnected_window if geometry.directional
                               else _block_pb_unconnected)
                block_terms = [('PB', unconnected, dict(order=settings['order3'])
                                if geometry.directional else dict(order=settings['order3'], count=count)),
                               ('P5', _block_pb_p5, dict(order=settings['order5'], batch_size=batch_size,
                                                         size=settings['p5_size'], seed=settings['seed']))]
            elif nfields_pair == (3, 3):
                bb = _block_bb_bb_window if geometry.directional else _block_bb_bb
                ppp = _block_bb_ppp_window if geometry.directional else _block_bb_ppp
                block_terms = [('PPP', ppp, dict(order=settings['order5']) if geometry.directional
                                else dict(order=settings['order3'], count=count)),
                               ('BB', bb, dict(order=settings['order5'], batch_size=batch_size)
                                if geometry.directional
                                else dict(order=settings['order5'], batch_size=batch_size, count=count)),
                               ('PT', _block_bb_pt_window if geometry.directional else _block_bb_pt,
                                dict(order=settings['order5'], batch_size=batch_size,
                                     tie_window=settings['tie_window'])
                                if geometry.directional
                                else dict(order=settings['order5'], batch_size=batch_size, count=count)),
                               ('P6', _block_bb_p6, dict(order=settings['order7'], batch_size=batch_size,
                                                         size=settings['p6_size'], seed=settings['seed']))]
            else:
                block_terms = []
            for term, block, kwargs in block_terms:
                if term not in terms:
                    continue
                if subgroups is not None and term in ('PP', 'PPP'):
                    # On the sub-binned groups, contracted back to the coarse bins: W C_sub W'^T
                    sub_rows, contraction_rows = subgroups[irow_group]
                    sub_columns, contraction_columns = subgroups[icolumn_group]
                    term_value = block(spectra, sub_rows, sub_columns, geometry,
                                       **dict(kwargs, count=subcount.get(row_group['nfields'], count)))
                    term_value = [[contraction_rows @ np.asarray(value) @ contraction_columns.T for value in value_row]
                                  for value_row in term_value]
                else:
                    term_value = block(spectra, row_group, column_group, geometry, **kwargs)
                if term_value is None:
                    continue
                group_value = term_value if group_value is None else [
                    [value + added for value, added in zip(value_row, added_row)]
                    for value_row, added_row in zip(group_value, term_value)]
            # No requested term: a zero block
            if group_value is None:
                group_value = [[jnp.zeros((row_group['size'], column_group['size'])) for _ in column_group['ells']]
                               for _ in row_group['ells']]
            # Scatter the multipole blocks to the leaves' positions, and their transposes
            for iell, ileaf_row in enumerate(row_group['index']):
                for jell, ileaf_column in enumerate(column_group['index']):
                    leaf_block = np.asarray(group_value[iell][jell])
                    blocks[ileaf_row][ileaf_column] = leaf_block
                    blocks[ileaf_column][ileaf_row] = leaf_block.T

    # Leaf sizes, and zero blocks wherever nothing was computed
    sizes = [None] * nleaves
    for group in groups:
        for ileaf in group['index']:
            sizes[ileaf] = group['size']
    for ileaf in range(nleaves):
        for jleaf in range(nleaves):
            if blocks[ileaf][jleaf] is None:
                blocks[ileaf][jleaf] = np.zeros((sizes[ileaf], sizes[jleaf]))
    # Assemble and symmetrise, (C + C^T) / 2
    value = np.block(blocks)
    value = (value + value.T) / 2.
    out = CovarianceMatrix(observable=observable, value=value)
    return out


#: Relative cost of each term on a survey window at the default quadrature (A100, batch_size 1024), to start the
#: longest first when the terms are spread over devices.
_TERM_COST = {'PT': 8, 'P6': 7, 'P5': 5, 'BB': 4, 'PPP': 3, 'PB': 2, 'T': 1, 'PP': 1}


def _terms_on_devices(compute, terms, devices):
    r"""Sum ``compute(term)`` over ``terms``, the terms run concurrently, one per free device.

    Each term runs in its own thread, pinned with :func:`jax.default_device` to a device taken from a pool of free
    devices and returned when the term is done; the terms are started longest first, by the relative costs
    ``_TERM_COST`` (PT, P6, P5, BB, PPP, PB, T, PP), so that the wall time is about that of the longest term. The terms
    partition the covariance, so their sum is the covariance of all of them.

    Parameters
    ----------
    compute : callable
        ``compute(term)`` returns the covariance of the single term ``term``: a :class:`CovarianceMatrix`, or a dict
        ``{m: CovarianceMatrix}`` with ``coincidence_orders``. It must come back assembled on the host.
    terms : list of str
        The terms, names of :data:`TERMS`.
    devices : list
        The devices, as resolved from ``devices`` by :func:`compute_spectrum3_covariance`.

    Returns
    -------
    CovarianceMatrix or dict
        The sum over terms, with the structure (single matrix or per-order dict) of ``compute``'s output.
    """
    import queue
    from concurrent.futures import ThreadPoolExecutor
    # Pool of free devices
    free_devices = queue.Queue()
    for device in devices:
        free_devices.put(device)

    def work(term):
        # Take a free device, compute the term on it, give the device back
        device = free_devices.get()
        try:
            # The covariance comes back assembled on the host (np.block), so the device is done when this returns
            with jax.default_device(device):
                return compute(term)
        finally:
            free_devices.put(device)

    # Longest term first, by _TERM_COST
    ordered_terms = sorted(terms, key=lambda term: -_TERM_COST.get(term, 0))
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        results = list(executor.map(work, ordered_terms))
    # The terms partition the covariance: sum them, per coincidence order if split
    if isinstance(results[0], dict):
        return {coincidence_order: results[0][coincidence_order].clone(
                    value=sum(np.asarray(result[coincidence_order].value()) for result in results))
                for coincidence_order in results[0]}
    return results[0].clone(value=sum(np.asarray(result.value()) for result in results))


def _coincidence_orders(assemble, degree):
    r"""Split one covariance into its parts with :math:`m = 0, \ldots,` ``degree`` pair coincidences.

    Every line with :math:`m` coincidences goes as :math:`\lambda^m` in the coincidence scale :math:`\lambda` (the
    module-level, per-thread ``_COINCIDENCE`` state, which multiplies every pair amplitude), so

    .. math::
        C(\lambda) = \sum_{m=0}^{\rm degree} \lambda^m C_m .

    ``assemble`` is evaluated at :math:`\lambda = 0, 1, \ldots, {\rm degree} + 1` and the :math:`C_m` are the
    least-squares solution of that Vandermonde system; :math:`C(1) = \sum_m C_m` is the usual covariance. The terms
    built on ``_run`` evaluate every level in one pass (cached in ``_COINCIDENCE['cache']``), the others are assembled
    once per level. The one extra level is a check: if it is not reproduced to :math:`10^{-8}` of the largest entry, the
    covariance has higher powers of the pair amplitude and a ``ValueError`` asks to raise ``coincidence_orders``. A
    covariance is a polynomial of degree at most 3 in the pair amplitude (six points hold at most three disjoint pairs).

    These are the coincidence orders of the shot-noise lines of :math:`T^{(N)}`, :math:`P_5^{(N)}`, :math:`P_6^{(N)}`,
    notes Eqs. (34)-(37); in a survey each order takes its own volume factor, notes Eqs. (35), (36).

    Parameters
    ----------
    assemble : callable
        ``assemble()`` returns one :class:`CovarianceMatrix` at the current coincidence scale.
    degree : int
        Highest coincidence order kept.

    Returns
    -------
    dict
        ``{m: CovarianceMatrix}`` for ``m = 0 .. degree``.

    Raises
    ------
    RuntimeError
        If a split is already in progress in this thread (they do not nest).
    """
    # Coincidence scales lambda = 0, 1, ..., degree + 1: one level more than unknowns, as a check
    levels = np.arange(degree + 2, dtype='f8')
    if _COINCIDENCE['levels'] is not None:
        raise RuntimeError('coincidence-order split already in progress')
    _COINCIDENCE.update(levels=levels, cache={})
    values = []
    try:
        # Assemble the covariance at each scale
        for level, scale in enumerate(levels):
            _COINCIDENCE.update(level=level, counter=0, scale=float(scale))
            covariance = assemble()
            values.append(np.asarray(covariance.value()))
    finally:
        _COINCIDENCE.update(scale=1., levels=None, level=0, counter=0, cache={})
    values = np.array(values)
    # Least-squares solution of the Vandermonde system C(lambda) = sum_m lambda^m C_m
    vandermonde = levels[:, None] ** np.arange(degree + 1)[None, :]
    coefficients = np.linalg.lstsq(vandermonde, values.reshape(len(levels), -1), rcond=None)[0]
    # The extra level must be reproduced: otherwise the covariance has higher powers of the pair amplitude
    residual = values.reshape(len(levels), -1) - vandermonde @ coefficients
    largest = np.abs(values).max()
    if np.abs(residual).max() > 1e-8 * largest:
        raise ValueError(f'coincidence orders above {degree} are present '
                         f'(residual {np.abs(residual).max() / largest:.1e}); raise coincidence_orders')
    coefficients = coefficients.reshape((degree + 1,) + values.shape[1:])
    # One CovarianceMatrix per order, cloned from the last assembled one
    return {coincidence_order: covariance.clone(value=coefficients[coincidence_order])
            for coincidence_order in range(degree + 1)}


# --------------------------------------------------------------------------------------
# survey-window construction
#
# Carried over unchanged from the retired implementation (`_cov3_legacy.py`). These build the
# covariance window multipoles from catalogues -- catalogue -> mesh -> multipoles, with no
# covariance algebra in them -- so they are independent of how the blocks above are written, and
# they are what the cutsky path will consume once it is ported. `compute_fkp2_covariance_window`
# shares its name with the one in `cov2`, which is the exported one and a different object;
# neither of these is exported.
# --------------------------------------------------------------------------------------
def _canonical_group(group):
    r"""The canonical order of a window group: the plain entries sorted (as before merged entries existed, so that
    existing labels are unchanged), then the merged entries, each canonical and sorted.
    """
    group = tuple(group)
    plain = sorted(entry for entry in group if not isinstance(entry, tuple))
    # A merged entry (a, b) is canonical with its two fields sorted
    merged = sorted(tuple(sorted(entry)) for entry in group if isinstance(entry, tuple))
    return tuple(plain) + tuple(merged)


def _lookup_label(group):
    r"""A group as it is passed to ``window.get``: a plain group exactly as given, a group with a merged entry by its
    stored label, :func:`window_label`.
    """
    group = tuple(group)
    return window_label(group) if any(isinstance(entry, tuple) for entry in group) else group


def _merge_group(group, pair):
    r"""``group`` with its entries ``pair = (i, j)`` merged into one point, appended last; ``pair=None``: unchanged."""
    group = tuple(group)
    if pair is None:
        return group
    i, j = pair
    return tuple(entry for index, entry in enumerate(group) if index not in (i, j)) + ((group[i], group[j]),)


def _merge_pairs(group, pairs):
    r"""``group`` with each of the disjoint index pairs ``pairs`` merged into one point, appended last."""
    group = tuple(group)
    merged_indices = {index for pair in pairs for index in pair}
    return (tuple(entry for index, entry in enumerate(group) if index not in merged_indices)
            + tuple((group[i], group[j]) for i, j in pairs))


def window_label(group):
    r"""The stored label of a window group: a plain group unchanged, a merged entry ``(a, b)`` written ``'a*b'``.

    ``lsstypes`` joins tuple labels with ``'_'`` and refuses length-1 tuples, so nested tuples would collide
    (``((a, b), c)`` and ``(a, b, c)``); a group that is one merged point is labelled by that point's string alone.

    Parameters
    ----------
    group : tuple
        Plain entries (field labels) and merged entries (2-tuples of field labels).

    Returns
    -------
    tuple or str
        The canonical group (:func:`_canonical_group`) with merged entries as ``'a*b'`` strings, or that single string.
    """
    group = _canonical_group(group)
    if not any(isinstance(entry, tuple) for entry in group):
        return group
    labels = tuple(f'{entry[0]}*{entry[1]}' if isinstance(entry, tuple) else entry for entry in group)
    # lsstypes refuses length-1 tuple labels: a single merged point is labelled by its string alone
    return labels[0] if len(labels) == 1 else labels


def merged_group_variants(group):
    r"""``group`` and every grouping of it with disjoint pairs of its plain entries merged, canonical and unique.

    A merged entry is one point carrying two weights, a coincidence: the shot-noise window
    :math:`\mathcal S^{ab} \propto \bar n_{ab} w_a w_b` of notes Eq. (88) in place of :math:`W_a W_b`. ``(a, b)`` gives
    ``(a, b)`` and ``((a, b),)``; ``(a, b, c, d)`` also gives the two-merge groupings ``((a, b), (c, d))`` and so on.
    Entries already merged are kept. Notes appendix "Shot-noise windows in cov3".

    Returns
    -------
    list of tuple
        The unmerged canonical group first, then the merged variants.
    """
    group = tuple(group)
    variants = [_canonical_group(group)]

    def recurse(plain, merged):
        # Merge each pair (i, j) of the remaining plain entries, record the new grouping, and recurse on the rest
        for i in range(len(plain)):
            for j in range(i + 1, len(plain)):
                rest = plain[:i] + plain[i + 1:j] + plain[j + 1:]
                new_merged = merged + ((plain[i], plain[j]),)
                variant = _canonical_group(rest + new_merged)
                if variant not in variants:
                    variants.append(variant)
                recurse(rest, new_merged)

    recurse(tuple(entry for entry in group if not isinstance(entry, tuple)),
            tuple(entry for entry in group if isinstance(entry, tuple)))
    return variants


def _shot_entry(fkp_a, fkp_b, mask_a, mask_b, Wa, Wb, paint_kwargs, get_randoms, factor_b=None):
    r"""The window field of one merged point: :math:`\propto n_r w_a w_b`, normalised to :math:`\int W_a W_b`.

    A merged entry ``(a, b)`` is a coincidence, one point of the randoms carrying both weights, so its field has the
    shape of the shot-noise window :math:`\mathcal S^{ab} \propto \bar n_{ab} w_a w_b` (notes Eq. (88), with the randoms
    standing for the common objects) and the amplitude of the clustering one,

    .. math::
        M_{ab}(\mathbf x) = \frac{\sum_{\rm cells} W_a W_b}{\sum_{\rm cells} \tilde M_{ab}}\, \tilde M_{ab}(\mathbf x) ,

    so that for a constant :math:`\bar n` it *is* :math:`W_a W_b` and the coincidence amplitude ``shotnoise`` keeps its
    meaning. ``Wa``, ``Wb`` are the two components' own window fields painted from disjoint random subsets (``mask_a``,
    ``mask_b``); their product fixes the normalisation without self-pair noise. The unnormalised shape
    :math:`\tilde M_{ab}` is

    * with ``factor_b`` (per-random :math:`f \propto 1/\bar n`): :math:`W_a W'_b`, :math:`W'_b` painted from the randoms
      of ``b`` with weights :math:`w_b f`. Two paints, the mesh structure of :math:`W_a W_b`, to which it reduces for a
      constant :math:`\bar n`.
    * without: one paint of :math:`w_a w_b` from the union of the two subsets, whose single mesh kernel differs from the
      product's at the survey edges (measured 4-8% at 31 Mpc/h cells on a 1 Gpc/h box).

    Either way the merged point is disjoint from every other entry of the product. The two fields must be one set of
    randoms (two weightings of it). Notes appendix "Shot-noise windows in cov3".

    Parameters
    ----------
    fkp_a, fkp_b : FKPField or ParticleField
        The two fields.
    mask_a, mask_b : array or None
        Their random-subset masks (:func:`split_particles`), ``None`` without ``split``.
    Wa, Wb : RealMeshField
        Their window fields :math:`W = \alpha\, n_r w / dV`, painted on those subsets.
    paint_kwargs : dict
        Painting options, see :meth:`ParticleField.paint`.
    get_randoms : callable
        Returns the randoms of a field.
    factor_b : array, optional
        Per-random factor of ``b``, from ``shot_factors``.

    Returns
    -------
    RealMeshField

    Raises
    ------
    ValueError
        Without ``factor_b``, if the two fields' randoms differ in size.
    """
    # Target amplitude: the product W_a W_b of the two disjoint-subset windows
    window_product = Wa * Wb
    if factor_b is not None:
        # Shape W_a W'_b, W'_b painted from the randoms of b with weights w_b f, f ~ 1 / nbar
        randoms_b = get_randoms(fkp_b)
        weights = randoms_b.weights * factor_b
        if mask_b is not None:
            weights = weights * mask_b
        mesh = Wa * randoms_b.clone(weights=weights).paint(**paint_kwargs, out="real")
        return mesh * (window_product.sum() / mesh.sum())
    # Shape: one paint of w_a w_b, from the union of the two random subsets
    randoms_a, randoms_b = get_randoms(fkp_a), get_randoms(fkp_b)
    weights_a, weights_b = randoms_a.weights, randoms_b.weights
    if weights_a.shape != weights_b.shape:
        raise ValueError('a merged window entry needs both fields on the same randoms '
                         '(two weightings of one catalogue)')
    weights = weights_a * weights_b
    if mask_a is not None:
        weights = weights * (mask_a + mask_b)
    mesh = randoms_a.clone(weights=weights).paint(**paint_kwargs, out="real")
    # Normalised to sum_cells W_a W_b
    return mesh * (window_product.sum() / mesh.sum())


def compute_fkp2_covariance_window(fkps, bin=None, los="local", fields=None, split=None,
                                   group_sizes=(2, 3, 4), max_total_size=6,
                                   group_pairs=None, shot=False, split_fields=None, shot_factors=None, **kwargs):
    r"""Two-anchor covariance-window multipoles :math:`Q^{A,B}_{\mathcal W,\ell}(s)` of groups of fields.

    Unlike a plain power-spectrum window, each of the two window factors is a *group* of fields, as the mixed covariance
    terms need, e.g. :math:`Q_{\mathcal W}^{(ac)(bde)}` for PB, :math:`Q_{\mathcal W}^{(bca')(b'c'a)}` for BB,
    :math:`Q_{\mathcal W}^{(aa')(bcb'c')}` for PT. One window field is painted per tracer from its randoms,

    .. math::
        W_a(\mathbf x) = \alpha_a\, n_{r,a}(\mathbf x)\, w_a(\mathbf x) / dV,
        \qquad \alpha_a = \sum_{D_a} w_a / \sum_{R_a} w_a ,

    a group is the product :math:`W_A = \prod_{i \in A} W_{a_i}`, and the window is the pair count

    .. math::
        Q^{A,B}_{\mathcal W}(\mathbf s) = \frac{1}{\mathcal N} \int d^3x\, W_A(\mathbf x)\, W_B(\mathbf x + \mathbf s)
        = \sum_\ell Q^{A,B}_{\mathcal W,\ell}(s)\, \mathcal L_\ell(\hat{\mathbf s} \cdot \hat{\mathbf n}) ,

    measured by :func:`compute_mesh2`, the coefficients carrying the :math:`(2\ell+1)` (notes Eqs. (6), (95)). Its
    monopole at :math:`s \to 0` is :math:`1/V^{(n)}`, notes Eqs. (89)-(93). The normalisation :math:`\mathcal N` is the
    *cross* pairing of the two groups, not the product of each group's own integral (:math:`\sum W_A \sum W_B`): the
    first field of ``A`` and its remaining :math:`n_A - 1` fields are paired with the fields of ``B`` so that, e.g.,
    ``((a, c), (b, d))`` is normalised by :math:`I_{ab} I_{cd}` and ``((a, c), (b, d, e))`` by :math:`I_{ab} I_{cde}`,
    :math:`I` of notes Eq. (30), stored as the leaves' ``norm``.

    **Build with** ``split``. Painting one set of randoms into several factors of a product adds each random's
    self-pair, which sits at :math:`s = 0`, the separation the connected blocks are most sensitive to (notes Eq. (31)
    and the paragraph after it). With ``split``, the factors of every product are painted from disjoint random subsets,
    each rescaled to the full data weight through its own :math:`\alpha`.

    **One window for clustering and shot noise.** There is no separate shot-noise window
    :math:`\mathcal S \propto \bar n_{ab} w_a w_b` by default: the covariance blocks multiply the whole of
    :math:`P^{(N)}`, :math:`B^{(N)}`, :math:`T^{(N)}` by kernels built from :math:`W` alone, which is exact only where
    :math:`\bar n_{ab}/(\bar n_a \bar n_b)` is constant over the survey (notes Eq. (88); approximation 2 in the module
    docstring). ``shot=True`` lifts it: it adds the windows of merged points, which
    ``compute_spectrum3_covariance(..., shot_windows=True)`` uses. :mod:`jaxpower.cov2` keeps the ``WW``/``WS``/``SS``
    split for the two-point case. This function shares its name with
    :func:`jaxpower.cov2.compute_fkp2_covariance_window`, which is a different object (that one is the exported one).

    Parameters
    ----------
    fkps : FKPField, ParticleField or list of them
        One per field. For a :class:`ParticleField` (randoms only) :math:`\alpha = 1`.
    bin : BinMesh2CorrelationPoles, optional
        Separation binning and window multipoles. By default built on the first field's mesh from the ``kwargs``
        ``edges``, ``ells``, ``basis``, ``klimit``, ``batch_size``, the multipoles defaulting to those of
        ``get_smooth2_window_bin_attrs([0, 2, 4], ellsin=2)``.
    los : str, default='local'
        Line of sight, see :func:`compute_mesh2`.
    fields : list, optional
        Labels of the fields, default ``[0, 1, ...]``.
    split : int or list of int, optional
        Seed(s) of :func:`split_particles`, one per field (a single one is used for every field): paint the factors of
        each product from disjoint random subsets. Recommended; see above.
    group_sizes : tuple, default=(2, 3, 4)
        Field multiplicities allowed for each of the two window factors.
    max_total_size : int, default=6
        Maximum total number of fields in the two factors.
    group_pairs : list, optional
        Explicit list of ``(fields1, fields2)`` pairs of groups. When omitted, all combinations with replacement of the
        requested ``group_sizes``, restricted by ``max_total_size``, with ``size1 <= size2``.
    shot : bool, default=False
        Also compute the shot-noise variants of every group pair: each way of merging disjoint pairs of entries of the
        same group into one point, :func:`merged_group_variants`. A merged entry ``(a, b)`` is a single point carrying
        both weights, painted by :func:`_shot_entry` and normalised so that it integrates to :math:`\int W_a W_b` -- so
        that for a constant :math:`\bar n` it *is* :math:`W_a W_b`, and the coincidence amplitude ``shotnoise`` keeps
        its meaning. The normalisation ``norm`` of a merged window is that of the unmerged one (merged entries flattened
        into their components). Notes appendix "Shot-noise windows in cov3" and recipe step 2.
    split_fields : dict, optional
        Maps a field to the label used to split its randoms into disjoint subsets (:func:`split_particles`). Two fields
        that are one catalogue with two weightings -- the power spectrum's and the bispectrum's weights on the same
        galaxies -- must be split as one field, ``{'LRG_B': 'LRG'}``, or their products carry the randoms' self-pairs.
    shot_factors : dict, optional
        Per-random factors :math:`f_i \propto 1/\bar n(\mathbf x_i)` by field (e.g. ``{'LRG': 1 / NX}``). With them a
        merged entry is the product :math:`W_a W'_b`, :math:`W'_b` painted with weights :math:`w_b f`, which has exactly
        the mesh structure of :math:`W_a W_b` (two paints) and so reduces to it for a constant :math:`\bar n`. Without
        them it is one paint of :math:`w_a w_b`, whose single mesh kernel differs from the product's at the survey edges
        (a few per cent on a coarse mesh: measured 4-8% at 31 Mpc/h cells on a 1 Gpc/h box).
    **kwargs
        The binning options above when ``bin`` is not given; the rest are painting options, see
        :meth:`ParticleField.paint` (``resampler``, ``interlacing``, ``compensate``, ...).

    Returns
    -------
    ObservableTree
        One correlation-multipole leaf per group pair (``s``, ``ells``, ``norm``), labelled ``fields1``, ``fields2``:
        the two groups as :func:`window_label` writes them, canonically sorted tuples, merged entries as ``'a*b'``.
        Grouped labels ``((...), (...))`` avoid ambiguities such as ``(ab, cde)`` against ``(abc, de)``;
        :func:`compute_QW_AB` also understands older flat labels. Look groups up with :func:`_lookup_label`.
    """
    if not isinstance(fkps, (tuple, list)):
        fkps = [fkps]

    if fields is None:
        fields = list(range(len(fkps)))

    fkps = {field: fkp for field, fkp in zip(fields, fkps, strict=True)}

    try:
        from .mesh2 import BinMesh2CorrelationPoles, compute_mesh2
    except ImportError:
        from .mesh import BinMesh2CorrelationPoles, compute_mesh2

    if bin is None:
        # Separation binning on the first field's mesh, options taken from kwargs, the rest left for painting
        mattrs = next(iter(fkps.values())).attrs
        bin_kwargs = {"edges": None, "ells": None, "basis": None, "klimit": None, "batch_size": None}
        bin_kwargs = bin_kwargs | get_smooth2_window_bin_attrs([0, 2, 4], ellsin=2)

        for name in bin_kwargs:
            bin_kwargs[name] = kwargs.pop(name, bin_kwargs[name])

        edges = bin_kwargs.pop("edges")
        if edges is None:
            edges = {}

        bin = BinMesh2CorrelationPoles(mattrs, edges=edges, **bin_kwargs)

    def get_randoms(fkp):
        return fkp.randoms if isinstance(fkp, FKPField) else fkp

    def paint_window(fkp, mask=None):
        # W_a = alpha_a n_{r,a} w_a / dV, painted from the (masked) randoms, alpha_a = sum_D w / sum_R w
        randoms = get_randoms(fkp)

        if mask is not None:
            randoms = randoms.clone(weights=randoms.weights * mask)

        alpha = fkp.data.weights.sum() / randoms.weights.sum() if isinstance(fkp, FKPField) else 1.0
        mesh = randoms.paint(**kwargs, out="real")

        return alpha * mesh / mesh.cellsize.prod()

    # The group pairs: all combinations with replacement of the requested sizes, size1 <= size2, or those given
    if group_pairs is None:
        groups_by_size = {
            size: tuple(itertools.combinations_with_replacement(tuple(fields), size))
            for size in group_sizes
        }
        group_pairs = []
        for size1 in group_sizes:
            for size2 in group_sizes:
                if size1 > size2 or size1 + size2 > max_total_size:
                    continue
                for group1 in groups_by_size[size1]:
                    for group2 in groups_by_size[size2]:
                        group_pairs.append((group1, group2))
    else:
        group_pairs = [(tuple(group1), tuple(group2)) for group1, group2 in group_pairs]
    if shot:
        # Shot-noise variants: every merging of disjoint pairs of entries within each group
        group_pairs = [(variant1, variant2) for group1, group2 in group_pairs
                       for variant1 in merged_group_variants(group1) for variant2 in merged_group_variants(group2)]

    seed_by_field = None
    if split is not None:
        if not isinstance(split, list):
            split = [split]
        seed_by_field = {field: seed for field, seed in zip(fields, split, strict=True)}

    windows = {}
    compute_mesh2_window = jax.jit(compute_mesh2, static_argnames=["los"])

    for group1, group2 in group_pairs:
        group1, group2 = _canonical_group(group1), _canonical_group(group2)
        group_pair = (group1, group2)

        if group_pair in windows:
            continue

        # A merged entry (a, b) is one point carrying both weights; its components are split from the
        # randoms like any other entry, so that it is disjoint from the rest of the product, and the
        # normalisation is that of the unmerged window, on the flattened components.
        components1 = [tuple(entry) if isinstance(entry, tuple) else (entry,) for entry in group1]
        components2 = [tuple(entry) if isinstance(entry, tuple) else (entry,) for entry in group2]
        flat_fields = sum(components1 + components2, start=tuple())
        flat_fkps = [fkps[field] for field in flat_fields]
        masks = [None] * len(flat_fkps)

        if split is not None:
            # Disjoint random subsets, one per factor; fields sharing a split label are split as one catalogue
            split_labels = [field if split_fields is None else split_fields.get(field, field) for field in flat_fields]
            seeds = list({label: seed_by_field[field] for label, field in zip(split_labels, flat_fields)}.values())
            masks = split_particles(*[get_randoms(fkp) for fkp in flat_fkps], seed=seeds, fields=split_labels,
                                    return_masks=True)

        # One window field W per flattened point
        point_windows = [paint_window(fkp, mask=mask) for fkp, mask in zip(flat_fkps, masks, strict=True)]
        # W_A, W_B: the products over each group's entries, a merged entry painted by _shot_entry
        flat_index = iter(range(len(flat_fields)))
        factors = []
        for components_of_group in (components1, components2):
            factor = None
            for components in components_of_group:
                indices = [next(flat_index) for _ in components]
                if len(components) == 1:
                    entry_window = point_windows[indices[0]]
                else:
                    factor_b = None if shot_factors is None else shot_factors.get(flat_fields[indices[1]], None)
                    entry_window = _shot_entry(flat_fkps[indices[0]], flat_fkps[indices[1]], masks[indices[0]],
                                               masks[indices[1]], point_windows[indices[0]], point_windows[indices[1]],
                                               kwargs, get_randoms, factor_b=factor_b)
                factor = entry_window if factor is None else factor * entry_window
            factors.append(factor)
        WA, WB = factors

        # Normalisation N, the cross pairing of the two groups (notes Eq. (30)): the first point of group1 times the
        # first npoints1 - 1 points of group2, and the remaining points of group1 times the remaining points of group2
        # -- not the naive product of each group's own fields (WA.sum() * WB.sum()).
        npoints1 = sum(len(components) for components in components1)
        first_product = point_windows[0]
        for point_window in point_windows[npoints1:2 * npoints1 - 1]:
            first_product = first_product * point_window
        second_product = None
        for point_window in point_windows[1:npoints1] + point_windows[2 * npoints1 - 1:]:
            second_product = point_window if second_product is None else second_product * point_window
        if second_product is None:
            second_product = jnp.ones_like(first_product)
        norm = first_product.sum() * second_product.sum()
        # Q_W^{A,B}(s) multipoles, notes Eq. (95), with N stored as the leaves' norm
        windows[group_pair] = compute_mesh2_window(WA, WB, bin=bin, los=los).clone(
            norm=[norm * jnp.ones_like(bin.xavg)] * len(bin.ells))
        del WA, WB, point_windows

    return ObservableTree(
        list(windows.values()),
        fields1=[window_label(group_pair[0]) for group_pair in windows],
        fields2=[window_label(group_pair[1]) for group_pair in windows],
    )


def compute_fkp3_covariance_window(fkps, bin=None, los="local", fields=None, split=None, shot=False,
                                   shot_factors=None, split_fields=None, **kwargs):
    r"""Three-anchor covariance-window multipoles :math:`Q^{ABC}_{\mathcal W,\lambda_1\lambda_2\Lambda}(s_1, s_2)`.

    Each anchor is a pair of fields, one from each bispectrum estimator, e.g. :math:`A = (a, a')`, :math:`B = (b, b')`,
    :math:`C = (c, c')`, with window field :math:`W_A = W_a W_{a'}` (:math:`W` as in
    :func:`compute_fkp2_covariance_window`). The window is the triplet count, expanded in the Sugiyama (TripoSH) basis,

    .. math::
        \mathcal Q^{ABC}_{\mathcal W}(\mathbf s_1, \mathbf s_2)
        = \frac{1}{\mathcal N} \int d^3x\, W_A(\mathbf x)\, W_B(\mathbf x + \mathbf s_1)\, W_C(\mathbf x + \mathbf s_2)
        = \sum_{\lambda_1 + \lambda_2 + \Lambda\ {\rm even}} Q^{ABC}_{\mathcal W,\lambda_1\lambda_2\Lambda}(s_1, s_2)\,
          S_{\lambda_1\lambda_2\Lambda}(\hat{\mathbf s}_1, \hat{\mathbf s}_2, \hat{\mathbf n}) ,

    notes Eq. (111), measured by :func:`compute_mesh3`; it feeds the PPP kernel of notes Eqs. (107)-(110), (118)-(121).
    The normalisation is the product of the two bispectrum-estimator normalisations,
    :math:`\mathcal N = I_{abc}\, I_{a'b'c'} / dV` (and not the product of the three pair integrals :math:`I_{aa'}` as
    for the two-point window), so that the window's periodic limit is :math:`(2\pi)^6 \delta_D \delta_D / V`, matching
    the Sugiyama PPP covariance with no extra volume factor in the assembly; the :math:`1/dV` makes the total
    cell-volume power of the norm (one per anchor, three) match the numerator's conventions, two mesh sums carrying only
    two. Its monopole is :math:`1/V^{(6)}`, notes Eq. (91).

    The arm anchors A and B are interchangeable, :math:`Q^{ABC} = Q^{BAC}`, but C is not (:math:`Q^{ABC} \neq Q^{ACB}`
    in general), so A, B are drawn as an unordered pair of field pairs and C independently; each window is stored under
    both orders of A and B, so that a lookup in either order finds it.

    Without ``shot`` this is the WWW piece only. With ``shot``, also the variants with one, two or all three anchors a
    merged point -- a coincidence of the anchor's unprimed and primed points, the shot-noise part of that anchor's
    :math:`P^{(N)}` -- painted by :func:`_shot_entry` (same ``shot_factors``, ``split_fields`` as
    :func:`compute_fkp2_covariance_window`), with the unmerged window's normalisation. Notes appendix "Shot-noise
    windows in cov3" records that the three-anchor window of record was built from particle triplet counts instead (73 s
    per merge pattern on four A100s), the mesh build not finishing in an hour.

    Parameters
    ----------
    fkps : FKPField, ParticleField or list of them
        One per field.
    bin : BinMesh3CorrelationPoles, optional
        Separation binning and window multipoles. By default built on the first field's mesh from the ``kwargs``
        ``edges``, ``ells``, ``basis`` (``'sugiyama'``), ``klimit``, ``batch_size``, ``buffer_size`` (0), the multipoles
        defaulting to those of ``get_smooth3_window_bin_attrs([(0, 0, 0), (2, 0, 2)], ellsin=2)``. That is the set of
        the *mean* window; the covariance channels may need more, and :func:`compute_spectrum3_covariance_window_block`
        warns about any it does not find.
    los : str, default='local'
        Line of sight, see :func:`compute_mesh3`.
    fields : list, optional
        Labels of the fields, default ``[0, 1, ...]``.
    split : int or list of int, optional
        Seed(s) of :func:`split_particles`, one per field: paint the six factors from disjoint random subsets, so that
        the randoms' self-pairs do not enter at :math:`s_1, s_2 \to 0`. Recommended.
    shot : bool or list, default=False
        ``True`` for every merge pattern of the three anchors, or an explicit list of ``(merged_A, merged_B, merged_C)``
        flags, so that the variants can be built by separate jobs and merged afterwards.
    shot_factors : dict, optional
        Per-random factors :math:`\propto 1/\bar n` by field, see :func:`compute_fkp2_covariance_window`.
    split_fields : dict, optional
        Field to split label, see :func:`compute_fkp2_covariance_window`.
    **kwargs
        The binning options above when ``bin`` is not given; the rest are painting options, see
        :meth:`ParticleField.paint`.

    Returns
    -------
    ObservableTree
        One leaf per anchor triple and merge pattern (``s`` on two axes, ``ells`` the
        :math:`(\lambda_1, \lambda_2, \Lambda)`, ``norm``), labelled ``fields1``, ``fields2``, ``fields3``: each anchor
        a sorted pair of fields ``(a, a')``, or ``'a*a''`` when merged.
    """
    if not isinstance(fkps, (tuple, list)):
        fkps = [fkps]

    if fields is None:
        fields = list(range(len(fkps)))

    fkps = {field: fkp for field, fkp in zip(fields, fkps, strict=True)}

    if bin is None:
        # Separation binning on the first field's mesh, options taken from kwargs, the rest left for painting
        mattrs = next(iter(fkps.values())).attrs
        bin_kwargs = {"edges": None, "ells": None, "basis": 'sugiyama', "klimit": None, "batch_size": None,
                      'buffer_size': 0}
        bin_kwargs = bin_kwargs | get_smooth3_window_bin_attrs([(0, 0, 0), (2, 0, 2)], ellsin=2)

        for name in bin_kwargs:
            bin_kwargs[name] = kwargs.pop(name, bin_kwargs[name])

        edges = bin_kwargs.pop("edges")
        if edges is None:
            edges = {}

        bin = BinMesh3CorrelationPoles(mattrs, edges=edges, **bin_kwargs)

    def get_randoms(fkp):
        return fkp.randoms if isinstance(fkp, FKPField) else fkp

    def paint_window(fkp, mask=None):
        # W_a = alpha_a n_{r,a} w_a / dV, painted from the (masked) randoms, alpha_a = sum_D w / sum_R w
        randoms = get_randoms(fkp)

        if mask is not None:
            randoms = randoms.clone(weights=randoms.weights * mask)

        alpha = fkp.data.weights.sum() / randoms.weights.sum() if isinstance(fkp, FKPField) else 1.0
        mesh = randoms.paint(**kwargs, out="real")

        return alpha * mesh / mesh.cellsize.prod()

    seed_by_field = None
    if split is not None:
        if not isinstance(split, list):
            split = [split]
        seed_by_field = {field: seed for field, seed in zip(fields, split, strict=True)}

    pairs = tuple(itertools.combinations_with_replacement(tuple(fields), 2))
    # Q_W^{ABC}(s1, s2) ~ <W_A(x) W_B(x+s1) W_C(x+s2)>: positions 1 and 2 (the
    # two "arm" separations s1, s2) are interchangeable (Q_W^{ABC} = Q_W^{BAC}),
    # but position 3 is not (Q_W^{ABC} != Q_W^{ACB} in general) -- so only the
    # first two groups are drawn from an unordered (sorted) pair-of-pairs;
    # the third is chosen independently, not from a fully symmetric 3-way
    # combinations_with_replacement.
    pairs_ab = tuple(itertools.combinations_with_replacement(pairs, 2))
    triplets = tuple((pair_ab[0], pair_ab[1], pair_c) for pair_ab in pairs_ab for pair_c in pairs)
    windows = {}
    compute_mesh3_window = jax.jit(compute_mesh3, static_argnames=["los"])
    # shot: True for every merge pattern of the three anchors, or an explicit list of (merged_A, merged_B, merged_C)
    # flags, so that the variants can be built by separate jobs and merged afterwards
    if shot is True:
        flag_sets = tuple(itertools.product((False, True), repeat=3))
    elif shot:
        flag_sets = tuple(tuple(bool(flag) for flag in flags) for flags in shot)
    else:
        flag_sets = ((False, False, False),)

    for triple, flags in itertools.product(triplets, flag_sets):
        anchors = tuple(tuple(sorted(pair)) for pair in triple)
        flat_fields = sum(anchors, start=tuple())
        # Each anchor labelled by its sorted pair (a, a'), or 'a*a'' when merged
        label = tuple(f'{pair[0]}*{pair[1]}' if merged else pair for pair, merged in zip(anchors, flags))

        if label in windows:
            continue

        flat_fkps = [fkps[field] for field in flat_fields]
        masks = [None] * len(flat_fkps)

        if split is not None:
            # Disjoint random subsets, one per factor; fields sharing a split label are split as one catalogue
            split_labels = [field if split_fields is None else split_fields.get(field, field) for field in flat_fields]
            seeds = list({split_label: seed_by_field[field]
                          for split_label, field in zip(split_labels, flat_fields)}.values())
            masks = split_particles(*[get_randoms(fkp) for fkp in flat_fkps], seed=seeds, fields=split_labels,
                                    return_masks=True)

        # One window field W per point: (a, a', b, b', c, c')
        point_windows = [paint_window(flat_fkps[index], mask=masks[index]) for index in range(6)]

        def anchor_window(anchor_index, merged):
            # W_A = W_a W_a', or the merged point (a, a') painted by _shot_entry
            first, second = 2 * anchor_index, 2 * anchor_index + 1
            if not merged:
                return point_windows[first] * point_windows[second]
            factor_b = None if shot_factors is None else shot_factors.get(flat_fields[second], None)
            return _shot_entry(flat_fkps[first], flat_fkps[second], masks[first], masks[second],
                               point_windows[first], point_windows[second], kwargs, get_randoms, factor_b=factor_b)

        WA, WB, WC = (anchor_window(anchor_index, merged) for anchor_index, merged in enumerate(flags))

        # Normalization: the product of the two bispectrum-estimator
        # normalizations, int(n_a n_b n_c) x int(n_a' n_b' n_c') (and not the
        # product of the three pair integrals int(n n') as for the 2-point
        # covariance window): the window's periodic limit is then
        # (2 pi)^6 delta_D delta_D / V, matching the Sugiyama PPP covariance
        # with no extra volume factor in the assembly. The 1/cellsize makes
        # the norm's total cell-volume power (one per anchor, three) match
        # the numerator (compute_mesh3) conventions: two mesh sums only
        # carry two.
        norm = ((point_windows[0] * point_windows[2] * point_windows[4]).sum()
                * (point_windows[1] * point_windows[3] * point_windows[5]).sum() / WA.cellsize.prod())
        del point_windows
        # Q_W^{ABC}(s1, s2) multipoles in the Sugiyama basis, notes Eq. (111), with N stored as the leaves' norm
        windows[label] = compute_mesh3_window(WA, WB, WC, bin=bin, los=los).clone(
            norm=[norm * jnp.ones_like(bin.xavg[..., 0])] * len(bin.ells))
        # Q_W^{ABC} = Q_W^{BAC}: the same window under the other order of the two arm anchors
        swapped = (label[1], label[0], label[2])
        if swapped not in windows:
            windows[swapped] = windows[label]
        del WA, WB, WC

    return ObservableTree(
        list(windows.values()),
        fields1=[label[0] for label in windows],
        fields2=[label[1] for label in windows],
        fields3=[label[2] for label in windows],
    )



# ======================================================================================
# survey window kernels
#
# Catalogue windows in, Q_W multipole tables out: the algebra is notes Sec. "Window functions" (Eqs. 88-124). The
# windowed blocks above reach these through `SurveyGeometry`.
#
#   Q_W^{A,B}(k - k') = sum_{l1 l2} Q_{l1 l2}(k, k') L_{l1}(khat . n) L_{l2}(khat' . n)
#
# with Q_{l1 l2} a double spherical-Bessel transform of the stored window multipoles weighted by
# a 3j^2, and the three-point analogue carrying a Wigner 9j coupling in the TripoSH basis.
# ======================================================================================
@functools.lru_cache(maxsize=None)
def get_sugiyama_covariance_window_convolution_coeffs(ell, ellin):
    r"""Window-multipole coefficients of the three-anchor *covariance* kernel, one channel pair.

    ``ell`` = :math:`(L_1, L_2, J)` indexes the unprimed-side S-basis channel and ``ellin`` = :math:`(L_1', L_2', J')`
    the primed-side one (both with the third leg along the line of sight, :math:`M = 0`). Returns the :math:`(q, c_q)`,
    :math:`q = (\lambda_1, \lambda_2, \Lambda)`, such that the four-momentum window kernel is

    .. math::
        Q_{\mathcal W}(k_1, k_1', k_2, k_2')
        = \sum_{\ell,\ell'} \Big[\sum_q c_q\, \mathrm{Hankel}_{L_1 L_1' L_2 L_2'}[Q_{\mathcal W,q}]\Big]
          S_\ell(\hat k_1, \hat k_2)\, S_{\ell'}(\hat k_1', \hat k_2') ,

    .. math::
        c_q = (2L_1+1)(2L_1'+1)(2L_2+1)(2L_2'+1)\,(2J+1)(2J'+1)\,
        \frac{H_{\lambda_1 L_1 L_1'} H_{\lambda_2 L_2 L_2'}}{H_{\lambda_1\lambda_2\Lambda}}\, H_{L_1L_2J} H_{L_1'L_2'J'}
        \begin{Bmatrix} L_1 & L_2 & J \\ L_1' & L_2' & J' \\ \lambda_1 & \lambda_2 & \Lambda \end{Bmatrix}
        \begin{pmatrix} J & J' & \Lambda \\ 0 & 0 & 0 \end{pmatrix} (-1)^{(L_1'-L_1+L_2'-L_2)/2} ,

    with :math:`H` the all-zero 3j symbols. This is the :math:`\mathcal C^{\lambda_1\lambda_2\Lambda}_{L_1L_1'L_2L_2'}`
    kernel of notes Eq. (123) inside notes Eqs. (118)-(121), keeping only its :math:`N = 0` term (the :math:`N \neq 0`
    azimuthal channels vanish identically under the estimators' independent per-side orientation averages). It differs
    from :func:`get_sugiyama_window_convolution_coeffs` (the *mean* bispectrum window convolution, eq. 63 of
    arXiv:1803.02132): here the monopole window feeds each diagonal channel with the Parseval weight
    :math:`(2L_1+1)(2L_2+1)(2J+1) H_{L_1L_2J}^2 = 1 / \| S_\ell \|^2`.

    The relative phase :math:`(-i)^{L_1+L_2} i^{L_1'+L_2'}` is real (:math:`\pm 1`) for every allowed :math:`q`: the two
    triangle conditions with even-sum :math:`q` force :math:`(L_1'-L_1)+(L_2'-L_2)` even. It is included here because
    the covariance Hankel matrices (:func:`_hankel_matrix`) drop the transforms' :math:`i^\ell` prefactors. The
    normalisation is anchored so that the ((0, 0, 0), (0, 0, 0)) channel has :math:`c_{(0,0,0)} = 1`, matching the box
    limit. Cached.

    Parameters
    ----------
    ell, ellin : tuple of int
        :math:`(L_1, L_2, J)` and :math:`(L_1', L_2', J')`.

    Returns
    -------
    list of (tuple, float)
        ``(q, coeff)`` for every :math:`q` with a nonzero coefficient (above :math:`10^{-10}`); empty if either channel
        has :math:`H = 0`.
    """
    L1, L2, J = ell
    L1p, L2p, Jp = ellin
    # H_{L1 L2 J}, H_{L1' L2' J'}: a channel with a vanishing all-zero 3j has no S-basis function
    HJ = wigner_3j(L1, L2, J, 0, 0, 0)
    HJp = wigner_3j(L1p, L2p, Jp, 0, 0, 0)
    if abs(HJ) < 1e-12 or abs(HJp) < 1e-12:
        return []
    coeffs = []
    # Window multipoles q = (lambda_1, lambda_2, Lambda) allowed by the triangle conditions with each side, even sum
    for q in itertools.product(range(L1 + L1p + 1), range(L2 + L2p + 1), range(abs(J - Jp), J + Jp + 1)):
        if sum(q) % 2 or q[2] % 2:
            continue
        Hq = wigner_3j(*q, 0, 0, 0)
        if abs(Hq) < 1e-12:
            continue
        # c_q of notes Eq. (123), N = 0 term, in the order of the docstring formula
        coeff = (2 * L1 + 1) * (2 * L1p + 1) * (2 * L2 + 1) * (2 * L2p + 1)
        coeff *= wigner_3j(q[0], L1, L1p, 0, 0, 0) * wigner_3j(q[1], L2, L2p, 0, 0, 0) / Hq
        coeff *= (2 * J + 1) * (2 * Jp + 1) * HJ * HJp
        coeff *= wigner_9j(L1, L2, J, L1p, L2p, Jp, *q)
        coeff *= wigner_3j(J, Jp, q[2], 0, 0, 0)
        if abs(coeff) < 1e-10:
            continue
        # The real relative phase (-i)^{L1+L2} i^{L1'+L2'} that _hankel_matrix drops
        coeff *= (-1) ** (((L1p - L1 + L2p - L2) // 2) % 2)
        coeffs.append((tuple(q), coeff))
    return coeffs


def _hankel_matrix(s, ell, cache=None):
    r"""The explicit ``(n_k, n_s)`` matrix of the spherical-Bessel transform of order ``ell`` on the grid ``s``.

    Rows are :math:`H_{ij} = c(k_i)\, \partial F_\ell[f](k_i) / \partial f(s_j)`, the Jacobian (``jax.jacfwd``) of the
    *raw* FFTlog transform of :class:`CorrelationToSpectrum` taken with ``ignore_prepostfactor=True``, times the
    physical normalisation re-applied per row, :math:`c(k) = \sqrt{2\pi^2/\Delta\ln k}\; k^{-3/2}`. That normalisation
    factorises as :math:`c(k) c(k')` in a double transform and is split symmetrically between the two sides of the
    bilinear sandwich :math:`H_\ell\, Q\, H_{\ell'}^{\mathsf T}`, the radial integrals of notes Eqs. (118)-(121). The
    :math:`i^\ell` phases are dropped; :func:`get_sugiyama_covariance_window_convolution_coeffs` carries them.

    Unlike composing two independently-built FFTlog round-trip objects (one ``SpectrumToCorrelation``, one
    ``CorrelationToSpectrum``, which are only approximate *inverses* of each other, not *transposes*), sandwiching a
    window between two explicit forward-transform matrices built this way -- one per side (``ell``/``ellin``) -- gives a
    bilinear form that is symmetric under side-swap by construction.

    Parameters
    ----------
    s : array, shape (n_s,)
        Log-spaced separations.
    ell : int
        Bessel order.
    cache : dict, optional
        Keyed by ``(s, ell)``.

    Returns
    -------
    k : array, shape (n_k,)
    matrix : array, shape (n_k, n_s)
    """
    from .fftlog import CorrelationToSpectrum

    cache = {} if cache is None else cache
    key = (tuple(np.ravel(s)), ell)
    if key not in cache:
        fftlog = CorrelationToSpectrum(s=s, ell=ell, lowring=False, minfolds=0, check_level=1).fftlog

        def forward(correlation):
            # The raw transform, without the FFTlog pre- / post-factors
            return fftlog(correlation, extrap=False, ignore_prepostfactor=True)[1]

        # The transform is linear: its Jacobian is the matrix
        raw_matrix = jax.jacfwd(forward)(jnp.zeros_like(jnp.asarray(s)))
        k = fftlog.y
        # Physical normalisation c(k) = sqrt(2 pi^2 / dlnk) k^{-3/2}, re-applied per row
        dlnk = jnp.diff(jnp.log(k)).mean()
        normalization = jnp.sqrt(2 * np.pi**2 / dlnk) / k**1.5
        cache[key] = (k, normalization[:, None] * raw_matrix)
    return cache[key]


#: Channel pairs already warned about, so a block sweeping many of them says it once each.
_WARNED_WINDOW3_ELLS = set()


def compute_spectrum3_covariance_window_block(window3, kedges, kpedges,
                                              ell, ellin,
                                              fields1=None, fields2=None, fields3=None,
                                              cache=None, batch_size=None,
                                              paxes=(0, 1), kp_points=None, kp_measure=None):
    r"""One three-anchor covariance-window block :math:`W_{\ell,\ell'}(k_1, k_2; k_1', k_2')`, binned.

    The window multipoles are combined with the covariance coefficients and transformed on both sides,

    .. math::
        W_{\ell\ell'}(a, b) = \sum_{s_1, s_2} R_1[a, s_1]\, R_2[a, s_2]\,
        \Big[\sum_q c_q\, Q^{ABC}_{\mathcal W,q}(s_1, s_2)\Big]\, R_1'[b, s_1]\, R_2'[b, s_2] ,

    :math:`c_q` of :func:`get_sugiyama_covariance_window_convolution_coeffs` (``ell``, ``ellin``), and :math:`R = M H`:
    :math:`H` the Hankel matrix of :func:`_hankel_matrix` of that side's Bessel order, :math:`M` the
    :math:`k^2`-weighted rebinning (:func:`matrix_rebin`, cubic) onto the bin's leg. This is notes Eqs. (118)-(121)
    projected on the S-basis channels, with the four Bessel orders :math:`L_1, L_2, L_1', L_2'`. Rebinning is fused into
    the forward-transform matrices before the contraction, so the :math:`(n_{s_1}, n_{s_2}) \sim 1000 \times 1000` grid
    is never expanded into a dense 4D tensor. Rows and columns are paired bins: bin ``a`` applies its own :math:`k_1`
    rebin on the :math:`s_1` axis and its own :math:`k_2` rebin on the :math:`s_2` axis.

    The unprimed radial axes always carry the binned :math:`k_1, k_2` legs. The primed axes are selected by ``paxes``:
    entry 0 or 1 rebins over that column of ``kpedges`` (which primed binned leg pairs with each separation axis depends
    on the Wick permutation), while entry 2 makes that axis the primed *closure* leg, whose magnitude depends on the
    quadrature node: point-evaluated (cubic spline, clamped to the FFTlog grid since :math:`k_3' \to 0` at antiparallel
    nodes) at ``kp_points``, as in the box path's exact substitution, or, with ``kp_measure``, *cell-averaged* over each
    node's own closure sweep (:func:`_closure_measure`), so that window structure narrower than the node spacing cannot
    slip between nodes.

    A multipole :math:`q` absent from ``window3`` is taken from its swap :math:`(\lambda_2, \lambda_1, \Lambda)` with
    the two separation axes transposed when that is stored; otherwise it is dropped and a warning (once per channel
    pair) says so. Dropping is a modelling choice, and not always the wrong one -- the full
    set is 29 multipoles and an expensive build -- but it must not be silent: :math:`(0, 0, 0)` is the only channel a
    monopole-only window serves exactly, and the anisotropic channels lose 36-55% of their coefficient weight that way.

    Parameters
    ----------
    window3 : ObservableTree
        Output of :func:`compute_fkp3_covariance_window`, or one of its leaves if ``fields1`` is ``None``.
    kedges, kpedges : tuple or array
        Unprimed and primed bispectrum bins: a tuple of two 1D edge arrays (or ``(nbins, 2)`` edge pairs), giving their
        row-major product grid; an ``(N1, N2, 2, 2)`` array, flattened row-major; or an ``(nbins, 2, 2)`` array, one
        :math:`(k_1, k_2)` edge pair per bin, for genuinely paired binnings (e.g. the Sugiyama-diagonal basis, which
        must not be reinterpreted as a product grid).
    ell, ellin : tuple of int
        Unprimed and primed channels :math:`(L_1, L_2, J)`, :math:`(L_1', L_2', J')`.
    fields1, fields2, fields3 : optional
        Anchor labels to select in ``window3`` (see :func:`_lookup_label`).
    cache : dict, optional
        Shared cache; uses the keys ``'rebin_matrix'`` and ``'hankel_matrix'``.
    batch_size : optional
        Unused.
    paxes : tuple, default=(0, 1)
        For the primed :math:`s_1` and :math:`s_2` axes: 0 or 1, the ``kpedges`` column to rebin over; 2, the closure
        leg. At most one entry is 2.
    kp_points : array, shape (nnodes, nbinsp), optional
        Closure-leg magnitudes per quadrature node and primed bin, for a ``paxes`` entry 2.
    kp_measure : callable, optional
        ``measure(fk) -> (nnodes * nbinsp, n_fk)`` cell-average weights (:func:`_closure_measure`), used instead of
        point evaluation at ``kp_points`` (whose shape still gives ``nnodes``).

    Returns
    -------
    array
        Shape ``(n, npx)``, ``n`` and ``npx`` the numbers of unprimed and primed bins, or ``(n, npx, nnodes)`` with a
        closure axis; zeros if no window multipole contributes.
    """
    if cache is None:
        cache = {}
    rebin_cache = cache.setdefault("rebin_matrix", [])
    hankel_cache = cache.setdefault("hankel_matrix", {})

    def get_window_multipole(q):
        # Q_W,q(s1, s2), else its swap (lambda_2, lambda_1, Lambda) with the separation axes transposed
        transpose = False
        if q not in window3.ells:
            q_swapped = q[1::-1] + q[2:]
            if q_swapped in window3.ells:
                q = q_swapped
                transpose = True
            else:
                # Absent multipoles are dropped, which is a modelling choice and not always the
                # wrong one -- the full set is 29 and an expensive build. It must not be a silent
                # one: `(0,0,0)` is the only channel a monopole-only window serves exactly, and
                # the anisotropic channels lose 36-55% of their coefficient weight this way.
                missing.add(tuple(q))
                return jnp.zeros(())
        multipole = window3.get(q).value().real

        if transpose:
            multipole = jnp.swapaxes(multipole, 0, 1)

        return multipole

    def normalize_edges(edges):
        # 1D edges to (nbins, 2) per-bin edges
        edges = np.asarray(edges)

        if edges.ndim == 1:
            edges = np.column_stack([edges[:-1], edges[1:]])

        return edges

    def unravel_edges(edges):
        """
        Convert input edge specification into a paired-bin array of shape (nbins, 2, 2): one (k1, k2) edge pair per
        bispectrum bin. This supports both genuinely paired binnings (e.g. the sugiyama-diagonal basis, where bins are a
        *list* of (k1, k2) pairs, rather than a product grid -- reinterpreting them as a sqrt(n) x sqrt(n) product grid
        scrambles the bins) and product grids (tuple of 1D edges, or an explicit (N1, N2, 2, 2) array, flattened
        row-major).
        """
        if isinstance(edges, (tuple, list)) and len(edges) == 2:
            k1edges, k2edges = map(normalize_edges, edges)
            paired_edges = np.empty((len(k1edges), len(k2edges), 2, 2), dtype=float)
            paired_edges[:, :, 0, :] = k1edges[:, None, :]
            paired_edges[:, :, 1, :] = k2edges[None, :, :]
            return paired_edges.reshape(-1, 2, 2)

        edges = np.asarray(edges)

        if edges.ndim == 4 and edges.shape[-2:] == (2, 2):
            return edges.reshape(-1, 2, 2)

        if edges.ndim == 3 and edges.shape[-2:] == (2, 2):
            return edges

        raise ValueError("Invalid edge specification.")

    # Paired (k1, k2) edges of the unprimed and primed bins, (nbins, 2, 2)
    bin_edges = unravel_edges(kedges)
    bin_edges_primed = unravel_edges(kpedges)

    nbins, nbins_primed = bin_edges.shape[0], bin_edges_primed.shape[0]

    if fields1 is not None:
        window3 = window3.get(fields1=fields1, fields2=fields2, fields3=fields3)

    # Covariance-kernel coefficients (the C^{lambda}_{L1L1'L2L2'} pairing of
    # notes Eqs. (118)-(123), N = 0) -- NOT the mean-convolution coefficients of
    # get_sugiyama_window_convolution_coeffs: the monopole window must feed
    # each diagonal (ell, ell) channel with the Parseval weight 1/||S_ell||^2.
    coeffs = get_sugiyama_covariance_window_convolution_coeffs(ell, ellin)

    if not coeffs:
        return np.zeros((nbins, nbins_primed))

    # The combined window sum_q c_q Q_W,q(s1, s2), recording the multipoles the window does not carry
    missing = set()
    window_sum = sum(coeff * get_window_multipole(q) for q, coeff in coeffs)
    if missing:
        # Warn, once per channel pair, which window multipoles were dropped and the fraction of the channel's
        # sum_q |c_q| they set to zero. Silence here is how a bispectrum covariance ends up with a validating
        # sigma(B000) and a sigma(B202) 10-36% high: the isotropic channel is the one a monopole-only window serves
        # exactly, so the check most people run is the one that cannot see the problem.
        total = sum(abs(coeff) for _, coeff in coeffs)
        lost = sum(abs(coeff) for q, coeff in coeffs if tuple(q) in missing)
        fraction = lost / total if total else 0.
        warned_key = (tuple(ell), tuple(ellin))
        if warned_key not in _WARNED_WINDOW3_ELLS:
            _WARNED_WINDOW3_ELLS.add(warned_key)
            import warnings
            warnings.warn(
                f'the three-anchor window carries none of {sorted(missing)}, which channel '
                f'{tuple(ell)} x {tuple(ellin)} needs: {fraction:.0%} of its coefficient weight is '
                'being set to zero. Rebuild the window with those multipoles, or accept the truncation '
                'knowingly -- it biases the anisotropic channels and leaves (0, 0, 0) exact, so a '
                'B000-only validation will not show it.', stacklevel=1)

    if np.ndim(window_sum) == 0:
        return np.zeros((nbins, nbins_primed))

    # Separation grids s1, s2 of the window
    s = tuple(next(iter(window3)).coords().values())

    # Hankel matrices H of the four Bessel orders L1, L2 (unprimed), L1', L2' (primed), notes Eqs. (118)-(121)
    k1_fftlog, H1 = _hankel_matrix(s[0], ell[0], cache=hankel_cache)
    k2_fftlog, H2 = _hankel_matrix(s[1], ell[1], cache=hankel_cache)
    k1p_fftlog, H1p = _hankel_matrix(s[0], ellin[0], cache=hankel_cache)
    k2p_fftlog, H2p = _hankel_matrix(s[1], ellin[1], cache=hankel_cache)

    # k^2-weighted cubic rebinning M onto the unprimed bins' k1, k2 legs
    interp_order = 3
    rebin1 = matrix_rebin(bin_edges[:, 0, :], k1_fftlog, wt=k1_fftlog**2, interp_order=interp_order, cache=rebin_cache)
    rebin2 = matrix_rebin(bin_edges[:, 1, :], k2_fftlog, wt=k2_fftlog**2, interp_order=interp_order, cache=rebin_cache)

    # Fuse the bin-rebinning into the forward-transform matrices before
    # contracting against window_sum, so the (n_s1, n_s2) ~ 1000x1000 grid is never
    # expanded into a dense 4D tensor. Rows/columns are paired bins: bin a
    # applies its own k1-rebin on the s1 axis and its own k2-rebin on the s2
    # axis.
    R1, R2 = rebin1 @ H1, rebin2 @ H2

    def primed_projection(axis, kp_fftlog, Hp):
        # R' = M H' on the primed axis: rebinned over a kpedges column (paxes entry 0, 1) or the closure leg (2)
        axis_kind = paxes[axis]
        if axis_kind == 2:
            if kp_measure is not None:
                # Closure leg, cell-averaged with the exact phi measure over
                # each node's own closure sweep instead of sampled at the
                # node magnitude (see _closure_measure).
                cell_average = jnp.asarray(kp_measure(np.asarray(kp_fftlog))) @ Hp
                return jnp.reshape(cell_average, (np.shape(kp_points)[0], nbins_primed, -1))  # (n_nodes, npx, n_s)
            # Closure leg: point-evaluate the transform at the node- and
            # bin-dependent magnitudes (n_nodes, npx), as in the box path.
            closure_k = jnp.reshape(jnp.asarray(kp_points), (-1,))
            # Clamp to the FFTlog grid: k3' -> 0 at antiparallel quadrature
            # nodes, and polynomial spline extrapolation there is unsafe.
            closure_k = jnp.clip(closure_k, jnp.min(kp_fftlog), jnp.max(kp_fftlog))
            interp_matrix = matrix_spline_interp(kp_fftlog, closure_k, interp_order, cache=hankel_cache)
            return jnp.reshape(interp_matrix @ Hp, (np.shape(kp_points)[0], nbins_primed, -1))  # (n_nodes, npx, n_s)
        rebin_primed = matrix_rebin(bin_edges_primed[:, axis_kind, :], kp_fftlog, wt=kp_fftlog**2,
                                    interp_order=interp_order, cache=rebin_cache)
        return rebin_primed @ Hp

    R1p = primed_projection(0, k1p_fftlog, H1p)
    R2p = primed_projection(1, k2p_fftlog, H2p)

    # W_{ll'}(a, b) = sum_{s1, s2} R1[a, s1] R2[a, s2] window_sum(s1, s2) R1'[b, s1] R2'[b, s2], a trailing node axis
    # when a primed axis is the closure leg
    if np.ndim(R1p) == 3:
        return jnp.einsum('as,at,st,nbs,bt->abn', R1, R2, window_sum, R1p, R2p, optimize=True)
    if np.ndim(R2p) == 3:
        return jnp.einsum('as,at,st,bs,nbt->abn', R1, R2, window_sum, R1p, R2p, optimize=True)
    return jnp.einsum('as,at,st,bs,bt->ab', R1, R2, window_sum, R1p, R2p, optimize=True)



def matrix_spline_interp(xt, xo, interp_order, cache=None):
    r"""The ``(len(xo), len(xt))`` matrix of spline interpolation from the nodes ``xt`` to the points ``xo``.

    ``M @ f(xt)`` is the spline of ``f`` evaluated at ``xo``. Like ``cov2.matrix_spline_interp(xt, xo, ...)``, but
    ``xo`` may be a traced (e.g. vmapped) array; ``xt`` must be concrete.

    If ``interpax`` is installed, this runs natively in JAX: no host callback, transparently batched under ``vmap`` (no
    special ``vmap_method`` needed), and differentiable. ``interpax``'s ``method='cubic2'`` (C2, natural-spline-like) is
    used because it matches scipy's ``make_interp_spline(k=3)`` (used by :func:`matrix_rebin`) to ~1e-7 relative -- its
    plain ``'cubic'`` (C1, local splines) is a *different* scheme and differs by ~10%, so is not a drop-in match.

    Otherwise, falls back to scipy via ``jax.pure_callback`` with ``vmap_method='broadcast_all'``: scipy's spline
    evaluation broadcasts over an extra leading batch axis, so under ``vmap`` the host is called once for the whole
    batch rather than once per point (~50x faster than ``'sequential'``, same result). The cubic-spline basis depends
    only on ``xt``, so it is built once and cached -- otherwise every vmapped call would refit it from scratch on a
    ``len(xt)``-sized identity matrix.

    Parameters
    ----------
    xt : array, shape (nt,)
        Spline nodes.
    xo : array, shape (no,)
        Evaluation points.
    interp_order : int
        1 (linear) or 3 (cubic).
    cache : dict, optional
        Spline-basis cache of the scipy path, keyed by ``(xt, interp_order)``.

    Returns
    -------
    array, shape (no, nt)
    """
    xt = jnp.asarray(xt)
    xo = jnp.asarray(xo)

    try:
        import interpax
    except ImportError:
        interpax = None

    if interpax is not None:
        # Interpolate the identity on the nodes: the rows are the spline weights at each point
        method = 'linear' if interp_order == 1 else 'cubic2'
        return interpax.interp1d(xo, xt, jnp.eye(xt.shape[-1], dtype=xo.dtype), method=method)

    from scipy.interpolate import make_interp_spline

    # scipy fallback: the spline basis of the identity on the nodes, built once per (xt, interp_order)
    spline_cache = {} if cache is None else cache
    key = (tuple(np.ravel(xt)), interp_order)
    if key not in spline_cache:
        nodes = np.asarray(xt, dtype=float)
        spline_cache[key] = make_interp_spline(nodes, np.eye(len(nodes)), k=interp_order, axis=0)
    spline = spline_cache[key]

    def evaluate_on_host(points):
        return jnp.asarray(spline(np.asarray(points)))

    out_shape = jax.ShapeDtypeStruct((xo.shape[-1], len(xt)), xo.dtype)
    # 'broadcast_all', not 'sequential': scipy's spline evaluation already
    # broadcasts over an extra leading batch axis, so under vmap (e.g. over
    # quadrature points) this calls the host once for the whole batch
    # instead of once per point -- ~50x faster in practice, same result.
    return jax.pure_callback(evaluate_on_host, out_shape, xo, vmap_method='broadcast_all')


def _closure_x_measure_matrix(fk, lo, hi, ksq, k1k2, chunk=2048):
    r"""Cell-average weights for a closure leg swept in :math:`x = \hat k_1 \cdot \hat k_2`.

    The closure leg :math:`k_3 = \sqrt{k_1^2 + k_2^2 + 2 k_1 k_2 x}` with :math:`x` a quadrature variable in its own
    right, so the measure of a :math:`k_3` sub-segment :math:`[q_{\rm lo}, q_{\rm hi}]` is uniform in :math:`x`,

    .. math::
        \Delta x = \frac{q_{\rm hi}^2 - q_{\rm lo}^2}{2 k_1 k_2} .

    Each segment :math:`[f_j, f_{j+1}]` of the table grid, clipped to the row's sweep ``[lo, hi]``, gives half its
    :math:`\Delta x` to each of its two grid points, and each row is normalised to unit sum, so ``M @ table`` is the
    (trapezoidal) average of ``table`` over that row's sweep. A row whose sweep falls entirely outside the grid is left
    zero, which is the right answer here. (This is not the :math:`(\mu_1, \mu_2, \phi_2)` parametrisation of the retired
    implementation (``_cov3_legacy``, no longer shipped), where :math:`k_3` depends on all three axes and the measure
    carries an :math:`\arccos` Jacobian; that measure does not apply here.)

    Why it is needed: the tie is narrower in :math:`k` than a cell is wide, so point-sampling :math:`Q_{\mathcal W}` at
    the node either hits the window or misses it, and refining the quadrature makes the miss *more* likely -- the block
    then decays monotonically with order instead of converging.

    Parameters
    ----------
    fk : array, shape (n_fk,)
        Increasing grid of the table (the FFTlog :math:`k`).
    lo, hi : array, shape (n_rows,)
        Each row's sweep of :math:`k_3`.
    ksq, k1k2 : array, shape (n_rows,)
        :math:`k_1^2 + k_2^2` and :math:`k_1 k_2` of each row.
    chunk : int, default=2048
        Rows processed at a time.

    Returns
    -------
    numpy array, shape (n_rows, n_fk)
    """
    fk = np.asarray(fk)
    lo, hi, ksq, k1k2 = map(np.asarray, (lo, hi, ksq, k1k2))
    nrows = len(lo)
    measure = np.zeros((nrows, len(fk)))

    for start in range(0, nrows, chunk):
        row_slice = slice(start, min(start + chunk, nrows))
        # Segment [fk_j, fk_j+1] clipped to the row's sweep [lo, hi].
        segment_lo = np.maximum(fk[None, :-1], lo[row_slice, None])
        segment_hi = np.minimum(fk[None, 1:], hi[row_slice, None])
        valid = segment_hi > segment_lo
        segment_lo = np.where(valid, segment_lo, 0.)
        segment_hi = np.where(valid, segment_hi, 0.)
        # Delta x = (q_hi^2 - q_lo^2) / (2 k1 k2) of each clipped segment, half to each of its two grid points
        delta_x = (segment_hi**2 - segment_lo**2) / (2. * np.maximum(k1k2[row_slice, None], 1e-300)) * valid
        measure[row_slice, :-1] += 0.5 * delta_x
        measure[row_slice, 1:] += 0.5 * delta_x
        # Normalise each row to unit sum (in place: basic slicing is a view of measure)
        row_sum = measure[row_slice].sum(axis=1)
        nonempty = row_sum > 1e-12
        block = measure[row_slice]
        block[nonempty] /= row_sum[nonempty, None]
        # A row whose sweep falls entirely outside the table contributes nothing; leaving it zero
        # is the right answer here, unlike the phi version's turning-point rows.
    return measure


def _closure_measure(k1, k2, order, x_index, closure_min=None):
    r"""A ``measure(fk) -> (n_nodes * nbins, n_fk)`` callable: the cell averages of one triangle's closure leg.

    Node :math:`i` along :math:`x` owns the cell :math:`[x_i^{\rm lo}, x_i^{\rm hi}]` of the cells tiling
    :math:`[-1, 1]` with widths twice the Gauss-Legendre weights, over which the closure leg sweeps
    :math:`k_3 \in [\sqrt{k_1^2 + k_2^2 + 2k_1k_2 x_i^{\rm lo}}, \sqrt{k_1^2 + k_2^2 + 2k_1k_2 x_i^{\rm hi}}]` per bin;
    ``measure(fk)`` is :func:`_closure_x_measure_matrix` of those sweeps on the grid ``fk``, cached per grid. Used by
    the window blocks to cell-average :math:`Q_{\mathcal W}` on a tied closure leg instead of sampling it at the node
    (module docstring, "Quadrature").

    ``x_index`` gives each quadrature node's index along the :math:`x` axis, so the same helper serves every node
    layout: the caller knows which axis of its ``kinds`` string is the one :func:`_triangle` receives as ``x``. Rows are
    raveled ``(node, bin)`` in C order, matching ``norms[2].ravel()``.

    ``closure_min`` must match whatever floor the caller gave :func:`_triangle_nodes`, because the cells have to tile
    the axis the nodes actually live on. Floored, that axis is :math:`[x_{\rm lo}, 1]` per bin, with
    :math:`x_{\rm lo} = (k_{\rm min}^2 - k_1^2 - k_2^2)/(2 k_1 k_2)` clipped to :math:`[-1, 1]`, rather than
    :math:`[-1, 1]` shared, so the cell edges are mapped bin by bin. Their *weights* are unaffected: the map is affine
    and the returned matrix is row-normalised, so the Jacobian cancels row by row.

    Parameters
    ----------
    k1, k2 : array, shape (nbins,)
        The two binned legs of each bin.
    order : int
        Gauss-Legendre order of the :math:`x` axis.
    x_index : array of int, shape (n_nodes,)
        Index along :math:`x` of each quadrature node.
    closure_min : float, optional
        Floor on the closure leg.

    Returns
    -------
    callable
    """
    # Cells tiling [-1, 1] with widths 2 w_i, w_i the Gauss-Legendre weights, cell i containing node i. This makes the
    # cell average exact: sum_i (w_i / Delta_i) int_cell_i f dx with Delta_i = 2 w_i is (1/2) int_{-1}^{1} f dx for any
    # f, however narrow; node-midpoint cells would leave a w_i vs Delta_i / 2 mismatch of tens of per cent per cell.
    _, weights = np.polynomial.legendre.leggauss(order)
    cumulative = np.concatenate([[0.], np.cumsum(weights / 2.)])
    cell_edges = -1. + 2. * cumulative / cumulative[-1]
    k1, k2 = np.asarray(k1), np.asarray(k2)
    ksq = (k1**2 + k2**2)[None, :]
    k1k2 = (k1 * k2)[None, :]
    if closure_min is None:
        cell_edges_per_bin = np.broadcast_to(cell_edges[:, None], (len(cell_edges), len(k1)))
    else:
        # Floored axis [x_floor, 1] per bin, x_floor = (k_min^2 - k1^2 - k2^2) / (2 k1 k2): cells mapped affinely
        x_floor = np.clip((closure_min**2 - ksq[0]) / np.maximum(2. * k1k2[0], 1e-300), -1., 1.)
        cell_edges_per_bin = x_floor[None, :] + (1. - x_floor)[None, :] * ((cell_edges[:, None] + 1.) / 2.)
    # Each node's cell [x_lo, x_hi] and the closure-leg sweep k3 = sqrt(k1^2 + k2^2 + 2 k1 k2 x) over it, per bin
    x_lo, x_hi = cell_edges_per_bin[np.asarray(x_index)], cell_edges_per_bin[np.asarray(x_index) + 1]
    closure_lo = np.sqrt(np.maximum(ksq + 2. * k1k2 * x_lo, 0.))
    closure_hi = np.sqrt(np.maximum(ksq + 2. * k1k2 * x_hi, 0.))
    # Rows raveled (node, bin) in C order
    sweep_arrays = tuple(np.broadcast_to(array, closure_lo.shape).reshape(-1)
                         for array in (closure_lo, closure_hi, ksq, k1k2))
    cache = {}

    def measure(fk):
        # Cell-average weights on the table grid fk, cached per grid
        fk = np.asarray(fk)
        key = (fk.shape[0], float(fk[0]), float(fk[-1]))
        if key not in cache:
            cache[key] = _closure_x_measure_matrix(fk, *sweep_arrays)
        return cache[key]

    return measure


class _QWSpectrum(object):
    r"""The :math:`(k, k')` covariance-window table of one :math:`(\ell_1, \ell_2)` pair, kept lazy.

    The table is :math:`T(k, k') =` :class:`Correlation2Spectrum` of the combined window multipoles (see
    :func:`compute_spectrum2_covariance_window_block`). Every consumer either sandwiches it between two matrices
    (:math:`A T B^{\mathsf T}`: bin rebinning, closure-cell measures) or interpolates it at traced points. The first
    form never needs the dense :math:`T`: both FFTlog transforms are linear, so the left matrix can be pushed through
    them (:meth:`Correlation2Spectrum.contracted`), touching only ``(nrow, n_s)`` arrays. At the ``n_s = 8192`` the
    window must be resampled to for the FFTlog to be accurate, dense is 537 MB against 27 MB contracted -- and it is
    what made the Zel'dovich P+B covariance OOM an 80 GB device. ``.dense`` is materialised (once, cached) by the
    interpax path, which genuinely interpolates the table, and by :meth:`contract` when the left operand has many rows.
    """
    def __init__(self, fftlog, w):
        r"""Parameters
        ----------
        fftlog : Correlation2Spectrum
            The double transform, for the window's separation grid and :math:`(\ell_1, \ell_2)`.
        w : array, shape (n_s,)
            The combined window multipoles :math:`\sum_q (\ell_1\, \ell_2\, q;\, 0\, 0\, 0)^2 Q_{\mathcal W,q}(s)`.
        """
        self._fftlog, self._w, self._dense = fftlog, w, None

    @property
    def k(self):
        r"""The FFTlog wavenumbers of the table, shape ``(n_k,)``."""
        return self._fftlog.k

    @property
    def dense(self):
        r"""The dense ``(n_k, n_k)`` table, computed on first access and cached."""
        if self._dense is None:
            self._dense = self._fftlog(self._w)[1]
        return self._dense

    def contract(self, A, B):
        r"""Return :math:`A\, T\, B^{\mathsf T}`.

        The contraction is a win only when the left operand has few rows: it costs :math:`O(n_{\rm row}\, n_s \log n_s)`
        against the dense table's one-off :math:`O(n_s^2 \log n_s)` plus a matmul. Binned rows (~400) against a
        resampled ``n_s = 8192`` grid: contract. Closure measures (``nside * nbins`` rows, ~9k at ``q = 6`` and ~21k at
        ``q = 8``) against the stored ``n_s = 1024`` grid: the dense table is far cheaper and only 8 MB. So the dense
        table is used if it already exists or if ``nrow > n_k / 4``, the contraction otherwise.

        Parameters
        ----------
        A : array, shape (nrow, n_k)
        B : array, shape (ncol, n_k)

        Returns
        -------
        array, shape (nrow, ncol)
        """
        if self._dense is not None:  # already paid for; reuse
            return jnp.asarray(A) @ self._dense @ jnp.asarray(B).T
        # Many left rows: the dense table's one-off cost wins over contracting through the two FFTlogs
        nrow = np.shape(A)[0]
        if nrow > len(self.k) // 4:
            return jnp.asarray(A) @ self.dense @ jnp.asarray(B).T
        # Few left rows: push A through the two linear transforms, never forming the dense table
        return self._fftlog.contracted(self._w, A, B)


def compute_spectrum2_covariance_window_block(window2, k1edges, k2edges, ell1, ell2,
                                              fields1=None, fields2=None, cache=None,
                                              k1_is_points=False, k2_is_points=False,
                                              k1_measure=None, k2_measure=None):
    r"""One two-anchor covariance-window block in :math:`(k_1, k_2)`, Bessel orders :math:`(\ell_1, \ell_2)`.

    The window multipoles of the group pair are combined with the Gaunt weights and transformed on both sides,

    .. math::
        w(s) = \sum_q \begin{pmatrix} \ell_1 & \ell_2 & q \\ 0 & 0 & 0 \end{pmatrix}^2 Q^{A,B}_{\mathcal W,q}(s),
        \qquad
        T(k, k') \propto \int s^2 ds\, w(s)\, j_{\ell_1}(ks)\, j_{\ell_2}(k's) ,

    the :math:`q` sum and radial integral of notes Eq. (106) (and Eq. (16) for the two-point blocks), with :math:`T` the
    :class:`Correlation2Spectrum` transform held by :class:`_QWSpectrum`. The prefactor
    :math:`(2\ell_1+1)(2\ell_2+1)(-i)^{\ell_1} i^{\ell_2}` is *not* applied: callers (:func:`compute_QW_AB`) apply it.
    :math:`T` is then reduced on each leg by one of

    * rebinning into bin edges, the :math:`k^2`-weighted bin average (:func:`matrix_rebin`, cubic);
    * interpolation at literal :math:`k` values (``k1_is_points``), e.g. a derived/closure leg with no native bin edges,
      which may be traced (vmapped);
    * with ``k1_measure`` as well, the *cell average* over each node's own closure sweep (:func:`_closure_measure`), so
      that window structure narrower than the node spacing cannot slip between nodes.

    The transformed table depends only on (window, fields, :math:`\ell_1`, :math:`\ell_2`), not on the edges, so it is
    cached by that key alone, which keeps it cached when the edges are traced and the outer block cache of
    :func:`compute_QW_AB` cannot be used. It is keyed by the ``id`` of the *underlying* window object(s): callers pass a
    freshly built ``(window2, window2)`` tuple each call, and keying on the tuple's own ``id`` would re-run the FFTlog
    construction and append another dense table to the cache for every call (tens of GB leaked over a 6D-quadrature
    run). With a traced points leg and ``interpax`` installed, the cached table is interpolated directly (the binned
    side contracted into it first, once) rather than through an ``(npoints, n_fftlog)`` interpolation matrix against the
    dense table: mathematically identical, but a few MB per vmapped quadrature point instead of tens of GB over a vmap
    chunk. ``'cubic2'`` matches the scipy / :func:`matrix_rebin` spline convention (see :func:`matrix_spline_interp`).

    Parameters
    ----------
    window2 : ObservableTree or tuple
        Output of :func:`compute_fkp2_covariance_window` (or a leaf, if ``fields1`` is ``None``). A pair
        ``(window2, window2)`` symmetrises :math:`Q^{A,B}_{\mathcal W}` with :math:`Q^{B,A}_{\mathcal W}`, the second
        looked up with the groups swapped; valid only for groups of the same size.
    k1edges, k2edges : array
        1D bin edges, explicit ``(nbins, 2)`` per-bin edges, or literal :math:`k` values with ``k*_is_points``.
    ell1, ell2 : int
        Bessel orders of the two sides.
    fields1, fields2 : tuple, optional
        The two groups (see :func:`_lookup_label`).
    cache : dict, optional
        Shared cache; uses the keys ``'rebin_matrix'``, ``'QW_spectrum'``, ``'spline_basis'``, ``'QW_contracted'``.
    k1_is_points, k2_is_points : bool, default=False
        Treat ``k1edges`` (``k2edges``) as literal :math:`k` values at which :math:`T` is interpolated.
    k1_measure, k2_measure : callable, optional
        ``measure(fk) -> (n, n_fk)`` row-normalised cell-average weights (:func:`_closure_measure`), for a points leg.

    Returns
    -------
    array, shape (n1, n2)
        Zeros if no window multipole contributes.
    """
    if cache is None:
        cache = {}
    rebin_cache = cache.setdefault("rebin_matrix", [])
    spectrum_cache = cache.setdefault("QW_spectrum", {})
    spline_cache = cache.setdefault("spline_basis", {})

    def normalize_edges(edges):
        # 1D edges or explicit per-bin edges to (nbins, 2)
        edges = np.asarray(edges)
        if edges.ndim == 1:
            return np.column_stack([edges[:-1], edges[1:]])
        if edges.ndim >= 2 and edges.shape[-1] == 2:
            return edges.reshape(-1, 2)
        raise ValueError("k edges must be 1D bin edges or explicit per-bin edges with last dimension 2.")

    def get_window_field(window, fields1, fields2):
        if fields1 is None:
            return window
        if isinstance(window, tuple):
            # Symmetrize Q_W^{A,B} with the second window evaluated as Q_W^{B,A}.
            window_ab = get_window_field(window[0], fields1, fields2)
            window_ba = get_window_field(window[1], fields2, fields1)
            return window_ab.clone(value=(window_ab.value() + window_ba.value()) / 2.)
        return window.get(fields1=fields1, fields2=fields2)

    if k1_is_points:
        # jnp, not np: k1edges may be a traced (e.g. vmapped) array here.
        k1points = jnp.ravel(jnp.asarray(k1edges))
    else:
        k1edges = normalize_edges(k1edges)
    if k2_is_points:
        k2points = jnp.ravel(jnp.asarray(k2edges))
    else:
        k2edges = normalize_edges(k2edges)

    # The FFTlog-transformed window grid only depends on (window2, fields,
    # ell1, ell2) -- not on k1edges/k2edges -- so cache it by that key alone.
    # This keeps it cached even when k1edges/k2edges are traced (e.g. a
    # closure leg varying under jax.vmap), where the outer block_cache in
    # compute_QW_AB can't be used.
    # Key by the id(s) of the *underlying* window object(s): callers like
    # compute_QW_AB pass a freshly-built (window2, window2) symmetrization
    # tuple each call, whose own id changes every time -- keying on that
    # would defeat the cache entirely, re-running the FFTlog + jacfwd
    # construction and appending another dense spectrum grid to the cache
    # for every W2 call (tens of GB leaked over a 6D-quadrature run).
    window2_ids = tuple(id(window) for window in window2) if isinstance(window2, tuple) else id(window2)
    spectrum_key = (window2_ids, fields1, fields2, ell1, ell2)
    if spectrum_key not in spectrum_cache:
        window2_field = get_window_field(window2, fields1, fields2)
        # w(s) = sum_q (ell1 ell2 q; 0 0 0)^2 Q_W,q(s), notes Eq. (106); absent multipoles contribute zero
        combined_multipoles = sum(legendre_product(ell1, ell2, q) * window2_field.get(q).value().real
                                  if q in window2_field.ells else jnp.zeros(())
                                  for q in range(abs(ell1 - ell2), ell1 + ell2 + 1))
        if combined_multipoles.size <= 1:
            spectrum_cache[spectrum_key] = None
        else:
            # The double Bessel transform T(k, k') of w(s), kept lazy
            s = next(iter(window2_field)).coords('s')
            fftlog = Correlation2Spectrum(s, (ell1, ell2), check_level=1)
            spectrum_cache[spectrum_key] = (fftlog.k, _QWSpectrum(fftlog, combined_multipoles))

    cached = spectrum_cache[spectrum_key]
    if cached is None:
        size1 = len(k1points) if k1_is_points else len(k1edges)
        size2 = len(k2points) if k2_is_points else len(k2edges)
        return np.zeros((size1, size2))
    fk, spectrum = cached

    interp_order = 3

    if k1_measure is not None or k2_measure is not None:
        # Cell-averaged closure leg(s): average the (concrete, cached)
        # spectrum table with the closure x measure over each node's
        # own cell instead of sampling it at the node value -- see the
        # docstring. The other axis is either rebinned (concrete bin edges)
        # or cell-averaged too.
        if k1_measure is not None and k2_measure is not None:
            measure1 = jnp.asarray(k1_measure(fk))
            measure2 = jnp.asarray(k2_measure(fk))
            return spectrum.contract(measure1, measure2)
        if k1_measure is not None:
            rebin2 = matrix_rebin(k2edges, fk, wt=fk**2, interp_order=interp_order, cache=rebin_cache)
            return spectrum.contract(jnp.asarray(k1_measure(fk)), rebin2)
        rebin1 = matrix_rebin(k1edges, fk, wt=fk**2, interp_order=interp_order, cache=rebin_cache)
        return spectrum.contract(rebin1, jnp.asarray(k2_measure(fk)))

    try:
        import interpax
    except ImportError:
        interpax = None

    if interpax is None or not (k1_is_points or k2_is_points):
        # Both legs binned (concrete): the plain matrix sandwich is cheap and
        # cached upstream by compute_QW_AB. Without interpax, also use the
        # (memory-hungrier) matrix path for traced-points legs.
        if k1_is_points:
            matrix1 = matrix_spline_interp(fk, k1points, interp_order=interp_order, cache=spline_cache)
        else:
            matrix1 = matrix_rebin(k1edges, fk, wt=fk**2, interp_order=interp_order, cache=rebin_cache)
        if k2_is_points:
            matrix2 = matrix_spline_interp(fk, k2points, interp_order=interp_order, cache=spline_cache)
        else:
            matrix2 = matrix_rebin(k2edges, fk, wt=fk**2, interp_order=interp_order, cache=rebin_cache)
        return spectrum.contract(matrix1, matrix2)

    # At least one traced-points leg: interpolate *values* of the cached
    # spectrum directly instead of building an (npoints, n_fftlog)
    # interpolation matrix from an identity and sandwiching the dense
    # (n_fftlog, n_fftlog) spectrum. Interpolation is linear in the table, so
    # this is mathematically identical to the matrix form, but per vmapped
    # quadrature point it allocates only (npoints, nbins) outputs instead of
    # (npoints, n_fftlog) operators and batched (npoints, n_fftlog) @
    # (n_fftlog, n_fftlog) matmuls -- the difference between a few MB and
    # tens of GB over a 6D-quadrature vmap chunk. 'cubic2' matches the
    # scipy/matrix_rebin spline convention (see matrix_spline_interp).
    method = 'linear' if interp_order == 1 else 'cubic2'
    contracted_cache = cache.setdefault("QW_contracted", {})

    if k1_is_points and k2_is_points:
        # 2D interpolation at the (k1, k2) outer grid; spline coefficients
        # of the (concrete, cached) spectrum are precomputed once.
        key = spectrum_key + ('interp2d',)
        if key not in contracted_cache:
            contracted_cache[key] = interpax.Interpolator2D(fk, fk, spectrum.dense, method=method)
        interpolator = contracted_cache[key]
        size1, size2 = k1points.shape[0], k2points.shape[0]
        k1_query = jnp.repeat(k1points, size2)
        k2_query = jnp.tile(k2points, size1)
        return interpolator(k1_query, k2_query).reshape(size1, size2)

    if k1_is_points:
        # k2 binned (concrete): contract the binned side into the cached
        # spectrum once, then a single 1D interpolation along the traced leg.
        key = spectrum_key + ('right', tuple(np.ravel(k2edges)))
        if key not in contracted_cache:
            rebin2 = matrix_rebin(k2edges, fk, wt=fk**2, interp_order=interp_order, cache=rebin_cache)
            contracted_cache[key] = spectrum.dense @ rebin2.T  # (n_fftlog, n2)
        table = contracted_cache[key]
        return interpax.interp1d(k1points, fk, table, method=method)  # (n1, n2)

    # k2 traced, k1 binned: mirror case.
    key = spectrum_key + ('left', tuple(np.ravel(k1edges)))
    if key not in contracted_cache:
        rebin1 = matrix_rebin(k1edges, fk, wt=fk**2, interp_order=interp_order, cache=rebin_cache)
        contracted_cache[key] = (rebin1 @ spectrum.dense).T  # (n_fftlog, n1)
    table = contracted_cache[key]
    return interpax.interp1d(k2points, fk, table, method=method).T  # (n1, n2)


def compute_QW_AB(window2, k1edges, k2edges, khat_dot_n, khatp_dot_n, fields1=None, fields2=None, cache=None, ells=None,
                  k1_is_points=False, k2_is_points=False):
    r"""The two-anchor kernel :math:`\mathcal Q^{A,B}_{\mathcal W}(\mathbf k - \mathbf k')`, expanded about the line of
    sight.

    .. math::
        \mathcal Q^{A,B}_{\mathcal W}(\mathbf k - \mathbf k')
        = \sum_{\ell_1,\ell_2} Q^{A,B}_{\mathcal W,\ell_1\ell_2}(k, k')\,
          \mathcal L_{\ell_1}(\hat{\mathbf k} \cdot \hat{\mathbf n})\,
          \mathcal L_{\ell_2}(\hat{\mathbf k}' \cdot \hat{\mathbf n}) ,

    notes Eqs. (105), (106): each :math:`Q_{\ell_1\ell_2}` is :func:`compute_spectrum2_covariance_window_block` times
    :math:`(2\ell_1+1)(2\ell_2+1)(-i)^{\ell_1} i^{\ell_2}`, written :math:`(-1)^{\ell_1/2}(-1)^{\ell_2/2}` for even
    :math:`\ell`.

    This is the :math:`m = 0` part of the exact kernel, notes Eqs. (102)-(104), whose angular factor is the tri-polar
    :math:`S_{\ell_1\ell_2q}(\hat{\mathbf k}, \hat{\mathbf k}', \hat{\mathbf n})` with :math:`q` kept resolved rather
    than summed inside the block -- approximation 1 in the module docstring. Since the two directions enter only through
    their line-of-sight cosines, the form above cannot represent the vector tie :math:`\mathbf k' = \pm\mathbf k` (notes
    Eq. (74) and the paragraph "Q_W depends on the tied momenta as vectors"), only :math:`|\mathbf k'| =
    |\mathbf k|` together with the two cosines. It is *exact* wherever the rest of the integrand depends on each
    direction only through an :math:`\mathcal L_\ell(\mu)` -- the ``PP`` block, and the spectrum side of ``PB`` -- and
    an approximation in ``BB`` and ``PT``, which is why those two carry the caveats they do.

    The window is symmetrised, :math:`(Q^{A,B} + Q^{B,A})/2`, only when the two groups have the same size, e.g.
    :math:`(a, a')`/:math:`(b, b')` in ``PP``, where the swap is a genuinely equivalent relabelling. For ``PB``/``BP``
    the groups have mixed sizes (a 2-field spectrum group and a 3-field bispectrum-derived one) with fixed,
    non-interchangeable roles; the window stores only that canonical ordering, and the swapped lookup would raise.

    Parameters
    ----------
    window2 : ObservableTree
        Output of :func:`compute_fkp2_covariance_window`.
    k1edges, k2edges : array
        Bin edges of the two sides, or literal :math:`k` values with ``k*_is_points`` (e.g. a derived/closure leg with
        no native bin edges, possibly traced).
    khat_dot_n, khatp_dot_n : array, shape (n1,), (n2,)
        Line-of-sight cosines of :math:`\hat{\mathbf k}` and :math:`\hat{\mathbf k}'`, one per row (column).
    fields1, fields2 : tuple, optional
        The two groups.
    cache : dict, optional
        Shared cache. Blocks with concrete edges are cached under ``'QW_ell_blocks'``; traced edges are recomputed.
    ells : list of int, default=[0, 2, 4]
        The :math:`\ell_1`, :math:`\ell_2` summed; even only, by the phase above.
    k1_is_points, k2_is_points : bool, default=False
        See :func:`compute_spectrum2_covariance_window_block`.

    Returns
    -------
    array, shape (n1, n2)
    """
    if cache is None:
        cache = {}
    if ells is None:
        ells = [0, 2, 4]
    block_cache = cache.setdefault("QW_ell_blocks", {})
    # A (window2, window2) pair makes compute_spectrum2_covariance_window_block symmetrise Q_W^{A,B} with Q_W^{B,A}
    # (a single window is used as-is): only for same-size groups, e.g. (a, a') / (b, b') in PP, where the swap is an
    # equivalent relabelling. Mixed-size PB / BP groups have fixed roles and only one stored ordering (the swapped
    # lookup would raise).
    window2_pair = window2 if (fields1 is None or len(fields1) != len(fields2)) else (window2, window2)
    # k1edges/k2edges may be traced (e.g. a closure leg under jax.vmap), in
    # which case they cannot be used as a cache key: recompute, uncached.
    cacheable = jax.core.is_concrete(k1edges) and jax.core.is_concrete(k2edges)
    block_kwargs = dict(fields1=fields1, fields2=fields2, cache=cache, k1_is_points=k1_is_points,
                        k2_is_points=k2_is_points)
    out = None
    for ell1 in ells:
        legendre1 = get_legendre(ell1)(khat_dot_n)
        for ell2 in ells:
            legendre2 = get_legendre(ell2)(khatp_dot_n)
            # (2 ell1 + 1)(2 ell2 + 1)(-i)^ell1 i^ell2, notes Eq. (106), for even ells
            prefactor = (2 * ell1 + 1) * (2 * ell2 + 1) * (-1)**(ell1 // 2) * (-1)**(ell2 // 2)
            if cacheable:
                key = (id(window2), tuple(np.ravel(k1edges)), tuple(np.ravel(k2edges)), ell1, ell2, (fields1, fields2),
                       k1_is_points, k2_is_points)
                if key not in block_cache:
                    block_cache[key] = prefactor * compute_spectrum2_covariance_window_block(
                        window2_pair, k1edges, k2edges, ell1, ell2, **block_kwargs)
                block = block_cache[key]
            else:
                block = prefactor * compute_spectrum2_covariance_window_block(
                    window2_pair, k1edges, k2edges, ell1, ell2, **block_kwargs)

            # Q_{l1 l2}(k, k') L_l1(khat . n) L_l2(khat' . n), summed over (l1, l2), notes Eq. (105)
            term = block * legendre1[:, None] * legendre2[None, :]
            out = term if out is None else out + term
    return out


