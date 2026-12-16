r"""
Collapsed covariance spectra: the (P, B) covariance from the soft modes of the estimator integrands.

Every mesh estimator in this package is a sum over the box of a product of shell-filtered fields,

.. math::
    \hat S_a = \frac{1}{N_a} \sum_x F_a(x), \qquad N_a = \sum_x n_a(x),

where :math:`F_a(x)` is the estimator integrand -- the product that the bin operator's reduce step
sums -- and :math:`n_a(x)` the same product built from the unit field, so that :math:`N_a` is the
number of closed polygons. Following arXiv:2604.18581, transform the integrand instead of summing
it,

.. math::
    F_a(q) = \sum_x e^{-i q x} F_a(x), \qquad n_a(q) = \sum_x e^{-i q x} n_a(x),

and define, per soft shell :math:`|q|`, the collapsed covariance spectrum of two configurations

.. math::
    C_{ab}(q) = \frac{\langle F_a(q) F_b(q)^* \rangle_{|q| \in \mathrm{shell}}}
                     {\langle n_a(q) n_b(q)^* \rangle_{|q| \in \mathrm{shell}}}.

At :math:`q = 0` this is exactly :math:`\hat S_a \hat S_b`, the sample-covariance summand. At
:math:`q \neq 0` the :math:`\langle \hat S_a \rangle \langle \hat S_b \rangle` pairing needs
:math:`q = 0` and vanishes in a periodic box, so no mean is subtracted; the expectation of
:math:`C_{ab}(q)` is the bin-averaged collapsed :math:`2n`-point function at soft momentum
:math:`q`, whose :math:`q \to 0` limit is the covariance block: :math:`T(k, -k, k', -k') / V` for
:math:`\mathrm{Cov}[P, P]`, :math:`P_5 / V` for :math:`\mathrm{Cov}[P, B]`, :math:`P_6 / V` for
:math:`\mathrm{Cov}[B, B]`, multipole weights included. Every soft mode is an independent draw of
that object, where the sample covariance uses the single :math:`q = 0` mode per realization.

**Which families are flat in q.** A term's count of contributing configurations depends on the
soft mismatch only through legs that are both binned and tied to each other across the two
estimators. With the normalisation above, every family is flat in :math:`q` (up to the physical
:math:`P_{\rm lin}(q)` response term of the consistency relation) except two:

* the Gaussian term of :math:`\mathrm{Cov}[P, P]` on a shared shell, whose pairing count is one
  power of the pair count :math:`N_{\rm pair}(q)` against the two powers of the normalisation. It
  is removed mode by mode: exactly from the realization's own :math:`|\delta|^2` for a global
  line of sight (:func:`compute_mesh2_collapsed_disconnected`, the data-only estimator of
  arXiv:2604.18581, App. A), and with Gaussian mocks for any line of sight or geometry
  (:func:`compute_mesh2_collapsed_rdn0`, the realization-dependent term of CMB lensing);
* the :math:`BB` family of :math:`\mathrm{Cov}[B, B]` through a tie between two binned legs
  (:math:`p_i + p'_j = q`, both in binned shells), which is present only on elements sharing a
  binned shell. Its geometric factor is the pair count of the two shells at :math:`q`, the same
  object as the P x P count, and is left to the extrapolation step.

The :math:`PPP`, :math:`PT`, :math:`PB` families and every tie through a free (closure) leg are
flat, because either the tie forces equal momenta or the closure leg absorbs the mismatch.

Conventions: the fields are built on the full complex grid (one c2c transform per configuration
and multipole); ``value`` carries the :math:`(2 \ell + 1)` and tripolar coefficients that the
spectrum estimators carry, ``count`` is the unit-field product without any angular weight, and
``norm`` the estimator normalisation, so that ``value / count / norm`` at the zero mode is the raw
(shot noise not subtracted) spectrum value.

The soft modes are obtained by a separable partial Fourier sum of the real-space integrand onto
the small cube :math:`|q_i| \leq q_{\rm max}`, three contractions of one axis each, rather than by a
transform of the whole grid followed by a gather. The result does not depend on the Fourier
layout of the backend, and the contractions over sharded axes are reduced by XLA, so the module
runs with ``fft_backend='jax'`` or ``'jaxdecomp'``, on one or several devices.
"""

import operator
import functools
import itertools
from functools import partial
from dataclasses import dataclass
from collections.abc import Callable

import numpy as np
import jax
from jax import numpy as jnp

from .mesh import BaseMeshField, MeshAttrs, RealMeshField, ComplexMeshField, staticarray, __format_meshes
from .mesh2 import BinMesh2SpectrumPoles, _format_los as _format_los2
from .mesh3 import BinMesh3SpectrumPoles, _format_los as _format_los3
from .types import (Mesh2SpectrumPole, Mesh2SpectrumPoles, Mesh3SpectrumPole, Mesh3SpectrumPoles,
                    CovarianceMatrix, ObservableTree)
from .utils import get_legendre, get_Ylm, wigner_3j, register_pytree_dataclass


prod = partial(functools.reduce, operator.mul)


# ======================================================================================
# soft modes
# ======================================================================================

@partial(register_pytree_dataclass, meta_fields=['nmax', 'cube_index', 'mirror', 'ibin', 'offsets', 'nshells'])
@dataclass(init=False, frozen=True)
class BinSoftModes(object):
    r"""
    Selection of the soft modes :math:`q` of the Fourier grid, grouped in shells of :math:`|q|`.

    Shell 0 is the single zero mode, kept on purpose: there the collapsed covariance spectrum is
    the product of the two estimators. Modes are stored sorted by shell, so that a shell is a
    contiguous slice ``offsets[i]:offsets[i + 1]`` of the transformed vectors.

    Parameters
    ----------
    mattrs : MeshAttrs or BaseMeshField
        Mesh attributes.
    edges : array-like, dict, or None, optional
        Shell edges in :math:`|q|`, above the zero mode. A dict takes 'max' (default 0.03) and
        'step' (default: the smallest fundamental frequency), and puts the shell centers at the
        multiples of 'step', i.e. edges at half-integer multiples, starting at ``step / 2``.
    """
    edges: jax.Array = None
    qavg: jax.Array = None
    nmodes: jax.Array = None
    mattrs: MeshAttrs = None
    nmax: tuple = None
    cube_index: staticarray = None
    mirror: staticarray = None
    ibin: staticarray = None
    offsets: tuple = None
    nshells: int = None

    def __init__(self, mattrs: MeshAttrs | BaseMeshField, edges=None):
        if not isinstance(mattrs, MeshAttrs):
            mattrs = mattrs.attrs
        # The collapsed fields live on the full complex grid
        mattrs = mattrs.clone(dtype=mattrs.cdtype)
        meshsize = np.asarray(mattrs.meshsize)
        kfun = np.asarray(mattrs.kfun)
        if edges is None:
            edges = {}
        if isinstance(edges, dict):
            # Shell centers at the multiples of step, edges half-way between them
            step = edges.get('step', kfun.min())
            qmax = edges.get('max', 0.03)
            nshells_above_zero = int(np.floor(qmax / step + 0.5))
            edges = step * (np.arange(nshells_above_zero + 1) + 0.5)
        edges = np.asarray(edges, dtype='f8')
        if edges.ndim == 2:
            # (nshells, 2) edges, contiguous: flattened to the 1D edges
            assert np.allclose(edges[1:, 0], edges[:-1, 1])
            edges = np.append(edges[:, 0], edges[-1, 1])
        assert edges.ndim == 1 and len(edges) >= 2 and edges[0] > 0., \
            'edges must be increasing and start above the zero mode'
        qmax = edges[-1]
        # The soft cube, in units of the fundamental frequencies; small, so numpy throughout
        nmax = np.floor(qmax / kfun).astype(int)
        assert np.all(2 * nmax < meshsize), 'the soft cube must fit in the grid'
        # Integer wavevectors of the cube and their norm
        grids = np.meshgrid(*[np.arange(-nmax_axis, nmax_axis + 1) for nmax_axis in nmax], indexing='ij')
        ivec = np.stack([grid.ravel() for grid in grids], axis=-1)  # (nmodes, ndim)
        qvec = ivec * kfun
        qnorm = np.sqrt(np.sum(qvec**2, axis=-1))
        # Shell index of each mode
        ibin = np.digitize(qnorm, edges)  # 0 below edges[0], len(edges) above
        zero = np.all(ivec == 0, axis=-1)
        ibin = np.where(zero, 0, ibin)  # zero mode is shell 0; other modes below edges[0] are dropped
        keep = zero | ((ibin >= 1) & (ibin < len(edges)))
        ivec, qnorm, ibin = ivec[keep], qnorm[keep], ibin[keep]
        # Sorted by shell, then by |q|: a shell is a contiguous slice
        order = np.lexsort((qnorm, ibin))
        ivec, qnorm, ibin = ivec[order], qnorm[order], ibin[order]
        nshells = len(edges)
        # Flat cube index of q and of -q
        cube_shape = tuple(2 * nmax + 1)
        cube_index = np.ravel_multi_index(tuple(ivec[:, axis] + nmax[axis] for axis in range(len(nmax))), cube_shape)
        mcube_index = np.ravel_multi_index(tuple(-ivec[:, axis] + nmax[axis] for axis in range(len(nmax))), cube_shape)
        # Position of -q in the sorted list
        lookup = {int(index): position for position, index in enumerate(cube_index)}
        mirror = np.array([lookup[int(index)] for index in mcube_index], dtype='i8')
        # Per shell: number of modes, mean |q|, slice offsets; shell 0 (the zero mode) gets the edges (0, 0)
        nmodes = np.bincount(ibin, minlength=nshells)
        qavg = np.bincount(ibin, weights=qnorm, minlength=nshells) / np.maximum(nmodes, 1)
        offsets = tuple(int(offset) for offset in np.concatenate([[0], np.cumsum(nmodes)]))
        full_edges = np.concatenate([[[0., 0.]], np.column_stack([edges[:-1], edges[1:]])], axis=0)
        self.__dict__.update(edges=jnp.asarray(full_edges), qavg=jnp.asarray(qavg), nmodes=jnp.asarray(nmodes),
                             mattrs=mattrs, nmax=tuple(int(nmax_axis) for nmax_axis in nmax),
                             cube_index=staticarray(cube_index), mirror=staticarray(mirror), ibin=staticarray(ibin),
                             offsets=offsets, nshells=nshells)

    @property
    def size(self):
        """Number of soft modes, all shells included."""
        return len(self.cube_index)

    def _dft_matrix(self, axis, dtype):
        r""":math:`e^{-2 i \pi m n / N}` for the soft frequencies :math:`m` and the grid indices :math:`n` of one axis."""
        size = int(self.mattrs.meshsize[axis])
        soft_index = np.arange(-self.nmax[axis], self.nmax[axis] + 1)
        # Integer phases, reduced modulo N before the division, so that large grids lose no precision
        phase = (soft_index[:, None] * np.arange(size)[None, :]) % size
        return jnp.asarray(np.exp(-2j * np.pi * phase / size), dtype=dtype)

    def transform(self, value, method='auto'):
        r"""
        The soft modes :math:`\sum_x e^{-i q x} f(x)` of a real-space array (natural layout), in shell order.

        ``method='dft'`` contracts one axis at a time onto the soft cube, :math:`N^3 (2 n_{\rm max} + 1)`
        operations; ``'fft'`` transforms the whole grid with the backend's FFT (jaxdecomp when
        sharded) and extracts the cube's corner, whatever the backend's Fourier layout. ``'auto'``
        takes the partial sum while the cube is narrower than about twice the FFT's :math:`\log_2 N`,
        and the FFT beyond: at a survey's fundamental frequency, a soft cube reaching
        :math:`q = 0.03` is 55 modes wide and the FFT is ~15 times cheaper.
        """
        value = value.value if isinstance(value, BaseMeshField) else value
        if method == 'auto':
            # Partial sum for a narrow cube, else a 1D FFT on the last axis and the partial sum on the others
            cube_width = max(2 * nmax_axis + 1 for nmax_axis in self.nmax)
            method = 'dft' if cube_width <= 2. * np.log2(max(int(size) for size in self.mattrs.meshsize)) else 'pruned'
        if method == 'fft':
            return self._fft_transform(value)
        if method == 'pruned':
            return self._pruned_transform(value)
        dtype = (1j * jnp.zeros((), dtype=value.dtype)).dtype
        out = value.astype(dtype)
        ndim = out.ndim
        # Contract the last axis first: after each step the contracted axis is replaced by a soft axis
        # appended at the end, and the axes still to contract keep their positions.
        for axis in reversed(range(ndim)):
            out = jnp.tensordot(out, self._dft_matrix(axis, dtype), axes=([axis], [1]))
        # Back to (x, y, z) soft axes, then the cube's modes in shell order
        out = jnp.transpose(out, tuple(reversed(range(ndim))))
        return jnp.take(out.reshape(-1), jnp.asarray(self.cube_index), axis=0)

    def _pruned_transform(self, value):
        """1D FFT along the last (local) axis, its soft frequencies kept, then the partial sum over the two others."""
        dtype = (1j * jnp.zeros((), dtype=value.dtype)).dtype
        size, nmax_axis = int(self.mattrs.meshsize[-1]), self.nmax[-1]
        # FFT of the last axis, keeping its frequencies -nmax..nmax
        out = jnp.fft.fft(value.astype(dtype), axis=-1)
        out = jnp.take(out, jnp.asarray(np.arange(-nmax_axis, nmax_axis + 1) % size), axis=-1)
        # Contract the remaining axes, last first, as the partial sum does; the soft axes pile up at the end
        ndim = out.ndim
        for axis in reversed(range(ndim - 1)):
            out = jnp.tensordot(out, self._dft_matrix(axis, dtype), axes=([axis], [1]))
        # Axes are now (z, y, x) soft
        out = jnp.transpose(out, tuple(reversed(range(ndim))))
        return jnp.take(out.reshape(-1), jnp.asarray(self.cube_index), axis=0)

    def _fft_transform(self, value):
        """Full backend FFT, then the soft cube's corner along each array dimension of the backend's layout."""
        cattrs = self.mattrs
        out = cattrs.r2c(value.astype(cattrs.dtype))
        # Which array dimension holds which Cartesian axis: the one along which its frequencies vary
        array_dims = [int(np.argmax(np.shape(kcoord))) for kcoord in cattrs.kcoords(kind='index', sparse=True)]
        # Keep the frequencies -nmax..nmax of each axis
        for axis, array_dim in enumerate(array_dims):
            size, nmax_axis = int(self.mattrs.meshsize[axis]), self.nmax[axis]
            out = jnp.take(out, jnp.asarray(np.arange(-nmax_axis, nmax_axis + 1) % size), axis=array_dim)
        # Back to (x, y, z) order, the cube's own
        out = jnp.transpose(out, array_dims)
        return jnp.take(out.reshape(-1), jnp.asarray(self.cube_index), axis=0)

    def conj_mirror(self, soft):
        """``conj(x(-q))`` for a transformed vector ``x(q)``: the transform of the conjugate field."""
        return jnp.conj(jnp.take(soft, jnp.asarray(self.mirror), axis=-1))

    def hermitian_part(self, soft, imag=False):
        """Transform of the real (or imaginary) part of the field whose transform is ``soft``."""
        mirrored = self.conj_mirror(soft)
        # (x(q) +- conj(x(-q))) / 2, times -i for the imaginary part
        if imag:
            return -0.5j * (soft - mirrored)
        return 0.5 * (soft + mirrored)

    def shell_sum(self, value):
        """Sum over the modes of each shell; ``value`` has the modes on its last axis. Returns (..., nshells)."""
        return jnp.stack([value[..., start:stop].sum(axis=-1)
                          for start, stop in zip(self.offsets[:-1], self.offsets[1:])], axis=-1)

    def shell_matmul(self, a, b):
        r"""Per shell, :math:`\sum_{q \in {\rm shell}} a(q) b(q)^*` for ``a`` of shape (..., na, nmodes) and ``b`` of shape (..., nb, nmodes). Returns (nshells, ..., na, nb)."""
        return jnp.stack([jnp.matmul(a[..., start:stop], jnp.conj(jnp.swapaxes(b[..., start:stop], -1, -2)))
                          for start, stop in zip(self.offsets[:-1], self.offsets[1:])], axis=0)


# ======================================================================================
# collapsed fields
# ======================================================================================

@partial(register_pytree_dataclass, meta_fields=['ells', 'basis', 'kind', 'los'])
@dataclass(init=False, frozen=True)
class CollapsedField(object):
    r"""
    Soft modes of the integrand of a spectrum estimator, one vector per multipole and configuration.

    ``value`` has shape ``(nells, nbins, nmodes)`` and carries the estimator's angular
    coefficients; ``count`` has shape ``(nbins, nmodes)`` and is the unit-field product, without
    angular weight; ``norm`` is the estimator normalisation. ``value / count / norm`` at the zero
    mode is the raw spectrum, which :meth:`spectrum` returns as the matching ``lsstypes`` object.
    """
    value: jax.Array = None
    count: jax.Array = None
    norm: jax.Array = None
    edges: jax.Array = None
    xavg: jax.Array = None
    nmodes: jax.Array = None
    soft: BinSoftModes = None
    ells: tuple = None
    basis: str = None
    kind: str = None
    los: tuple = None

    def __init__(self, value, count, norm, edges, xavg, nmodes, soft, ells, basis, kind, los):
        self.__dict__.update(value=value, count=count, norm=norm, edges=edges, xavg=xavg, nmodes=nmodes, soft=soft,
                             ells=tuple(ells), basis=basis, kind=kind, los=los)

    @property
    def nbins(self):
        return self.value.shape[1]

    def clone(self, **kwargs):
        """Copy, with some attributes replaced; e.g. ``norm`` to use the survey or box normalisation of the pipeline."""
        state = {name: getattr(self, name) for name in ['value', 'count', 'norm', 'edges', 'xavg', 'nmodes', 'soft',
                                                        'ells', 'basis', 'kind', 'los']}
        state.update(kwargs)
        return self.__class__(**state)

    @property
    def size(self):
        """Number of data vector entries, multipoles times configurations."""
        return self.value.shape[0] * self.value.shape[1]

    def flat(self):
        """``value`` as a (size, nmodes) array, multipole-major then configuration, the data vector order."""
        return self.value.reshape(self.size, -1)

    def raw(self):
        """The estimator-normalised soft modes, ``value / count / norm``, of shape (nells, nbins, nmodes)."""
        return self.value / self.count[None, ...] / self.norm

    def spectrum(self):
        """The raw spectrum, read off the zero mode."""
        raw = np.asarray(self.raw()[..., 0].real)
        attrs = dict(los=self.los if self.los == 'local' else np.asarray(self.los))
        poles = []
        for ill, ell in enumerate(self.ells):
            # Unnormalised spectrum of this multipole, for the lsstypes pole
            num_raw = raw[ill] * np.asarray(self.norm)
            if self.kind == 'mesh2':
                poles.append(Mesh2SpectrumPole(k=np.asarray(self.xavg), k_edges=np.asarray(self.edges),
                                               nmodes=np.asarray(self.nmodes), num_raw=num_raw,
                                               norm=np.asarray(self.norm) * np.ones_like(num_raw), ell=ell,
                                               attrs=attrs))
            else:
                poles.append(Mesh3SpectrumPole(k=np.asarray(self.xavg), k_edges=np.asarray(self.edges),
                                               nmodes=np.asarray(self.nmodes), num_raw=num_raw,
                                               norm=np.asarray(self.norm), ell=ell, basis=self.basis, attrs=attrs))
        if self.kind == 'mesh2':
            return Mesh2SpectrumPoles(poles)
        return Mesh3SpectrumPoles(poles)


def _to_real(mesh, cattrs):
    """Real-space values of a mesh, cast to the complex grid dtype."""
    if isinstance(mesh, ComplexMeshField):
        mesh = mesh.c2r()
    return mesh.value.astype(cattrs.dtype)


def _shard(value, cattrs):
    """Pin a full-grid array to the mesh's sharding: a broadcast of the sparse wavenumbers is otherwise free to come out replicated."""
    sharding_mesh = cattrs.sharding_mesh
    if not sharding_mesh.axis_names:
        return value
    from jax.sharding import NamedSharding, PartitionSpec
    sharding = NamedSharding(sharding_mesh, PartitionSpec(*sharding_mesh.axis_names))
    return jax.lax.with_sharding_constraint(value, sharding)


def _mesh2_legs(meshes, fields, ells, los, cattrs):
    r"""
    The two Fourier-space legs of the power spectrum integrand, per multipole.

    The integrand of shell :math:`k` and multipole :math:`\ell` is
    ``factor * conj(c2r[U mask]) * c2r[V mask]``, with ``U`` built from the first mesh and ``V``
    from the second: for a global line of sight ``U = delta_0``, ``V = L_ell(mu) delta_1``,
    ``factor = 2 ell + 1``; for a local one ``U`` is the Yamamoto sum
    :math:`\sum_m y_{\ell m}(\hat k) \mathrm{FFT}[\delta_0 y_{\ell m}(\hat x)]` and
    ``V = delta_1``, ``factor = 4 pi`` (1 for the monopole), as in :func:`compute_mesh2_spectrum`.

    Returns the list of ``(U, V, factor, terms)``, whether the two meshes were swapped
    ('endpoint'), and the line-of-sight vector. ``terms`` lists ``(xfactor, kU, kV)`` with
    ``U = sum kU(k) FFT[delta_0 xfactor]`` and ``V = kV(k) delta_1``, which is what the self-pair
    line needs (``xfactor`` ``None`` for 1).
    """
    los, vlos, swap = _format_los2(los, ndim=cattrs.ndim)
    kvec = cattrs.kcoords(sparse=True)
    knorm = jnp.sqrt(sum(kcoord**2 for kcoord in kvec))
    if vlos is None:
        # Local line of sight: the harmonics go on the first leg ('endpoint' swaps the two meshes)
        if swap: meshes = meshes[::-1]
        rmesh0 = _to_real(meshes[0], cattrs)
        V = cattrs.r2c(_to_real(meshes[1], cattrs))
        xvec = cattrs.rcoords(sparse=True)
        legs = []
        for ell in ells:
            if ell == 0:
                # Monopole: no harmonic, factor 1
                legs.append((cattrs.r2c(rmesh0), V, 1., [(None, 1., 1.)]))
                continue
            Ylms = [get_Ylm(ell, m, reduced=False, real=True) for m in range(-ell, ell + 1)]

            # Yamamoto sum U = sum_m y_lm(khat) FFT[delta_0 y_lm(xhat)], one m per scan step (checkpointed)
            @partial(jax.checkpoint, static_argnums=0)
            def add_harmonic(harmonics, carry, im):
                carry += (cattrs.r2c(rmesh0 * jax.lax.switch(im, harmonics, *xvec))
                          * jax.lax.switch(im, harmonics, *kvec))
                return carry, im

            U = jax.lax.scan(partial(add_harmonic, Ylms), init=jnp.zeros_like(V), xs=np.arange(len(Ylms)))[0]
            legs.append((U, V, 4. * np.pi, [(Ylm(*xvec), Ylm(*kvec), 1.) for Ylm in Ylms]))
        return legs, swap, vlos
    # Global line of sight: U = delta_0, V = L_ell(mu) delta_1, factor 2 ell + 1
    U = cattrs.r2c(_to_real(meshes[0], cattrs))
    V = U if fields[1] == fields[0] else cattrs.r2c(_to_real(meshes[1], cattrs))
    # mu = khat . los, with the zero mode's norm set to 1
    mu = sum(kcoord * los_coord for kcoord, los_coord in zip(kvec, vlos)) / knorm.at[(0,) * cattrs.ndim].set(1.)
    legs = []
    for ell in ells:
        legendre = get_legendre(ell)(mu)
        legs.append((U, V * legendre, 2. * ell + 1., [(None, 1., legendre)]))
    return legs, swap, vlos


def paint_contacts(particles, orders=(2, 3), **kwargs):
    r"""
    The fields of the self-pair (and self-triplet) lines: the particles painted with their weights to the power ``order``.

    For an :class:`FKPField` the combined particles ``data - alpha randoms`` are used, so that the
    randoms enter with :math:`(-\alpha)^n`. Paint with the same ``resampler``, ``interlacing`` and
    ``compensate`` as the data meshes. The self lines are exact for an interlaced, compensated
    painting, the convention of :func:`compute_fkp3_shotnoise`.

    Returns
    -------
    contacts : dict
        ``{order: RealMeshField}``.
    """
    from .mesh import FKPField
    # data - alpha randoms for an FKP field
    if isinstance(particles, FKPField):
        particles = particles.particles
    # Weights to the power order, painted
    return {order: particles.clone(weights=particles.weights**order).paint(**kwargs, out='real') for order in orders}


def compute_mesh2_collapsed(*meshes: RealMeshField | ComplexMeshField, bin: BinMesh2SpectrumPoles=None, soft: BinSoftModes=None,
                            los: str | np.ndarray='z', contacts: dict=None, count: jax.Array=None) -> CollapsedField:
    r"""
    Soft modes of the power spectrum estimator's integrand, the local :math:`P_\ell(k)` field.

    For a global line of sight the integrand of shell :math:`k` is
    :math:`\overline{d_k(x)} \, d_{k, \ell}(x)` with :math:`d_k = \mathrm{c2r}[\Theta_k \delta]`
    and :math:`d_{k, \ell} = \mathrm{c2r}[\Theta_k \mathcal{L}_\ell(\mu) \delta]`; for a local
    line of sight the Legendre factor is the Yamamoto sum of :func:`compute_mesh2_spectrum`. Same
    conventions as that function, so that the zero mode reproduces it exactly. The integrand is
    bilinear in the two meshes, which :func:`compute_mesh2_collapsed_rdn0` relies on.

    Parameters
    ----------
    meshes : RealMeshField or ComplexMeshField
        One mesh, or two for a cross spectrum.
    bin : BinMesh2SpectrumPoles
        Binning operator; only its edges and multipoles are used.
    soft : BinSoftModes
        Soft modes to compute.
    los : str or array-like, optional
        Line of sight, as in :func:`compute_mesh2_spectrum`.
    contacts : dict, optional
        The fields of :func:`paint_contacts` (order 2 is used), to remove the self pairs: at
        :math:`q \neq 0` their line is not a constant but the soft modes of the painted
        :math:`w^2` field times a geometric factor, and removing it makes the zero mode the
        shot-noise subtracted spectrum. Only for an auto spectrum (same field on both legs).
    count : array, optional
        The unit-field counts of a previous call on the same binning and soft modes: they do not depend on the
        meshes, and :func:`compute_mesh2_collapsed_rdn0` computes them once for all its mocks.

    Returns
    -------
    CollapsedField
    """
    meshes, fields = __format_meshes(*meshes, nmeshes=2)
    mattrs = meshes[0].attrs
    # The collapsed fields live on the full complex grid
    cattrs = mattrs.clone(dtype=mattrs.cdtype)
    # Estimator normalisation, as compute_mesh2_spectrum
    norm = mattrs.meshsize.prod(dtype=mattrs.rdtype) / mattrs.cellsize.prod()
    ells = tuple(bin.ells)
    knorm = _shard(jnp.sqrt(sum(kcoord**2 for kcoord in cattrs.kcoords(sparse=True))), cattrs)
    ones = _shard(jnp.ones_like(knorm, dtype=cattrs.dtype), cattrs)
    edges = jnp.asarray(bin.edges)
    # The Fourier legs (U, V, factor, terms) of each multipole
    legs, swap, vlos = _mesh2_legs(meshes, fields, ells, los, cattrs)
    self_modes = None
    if contacts is not None and fields[0] == fields[1]:
        # Soft modes of the painted w^2 field, with each term's position factor; independent of the bin
        rho2 = _to_real(contacts[2], cattrs)
        self_modes = [[soft.transform(rho2 if xfactor is None else rho2 * xfactor) for xfactor, kU, kV in terms]
                      for U, V, factor, terms in legs]

    def per_bin(edge):
        # Fourier mask of the shell
        mask = ((knorm >= edge[0]) & (knorm < edge[1])).astype(knorm.dtype)
        values = []
        # A leg shared by the multipoles (V for a local line of sight, U for a global one) is transformed once
        filtered = {}

        def c2r_masked(leg):
            if id(leg) not in filtered:
                filtered[id(leg)] = cattrs.c2r(leg * mask)
            return filtered[id(leg)]

        for ill, (U, V, factor, terms) in enumerate(legs):
            # Soft modes of the integrand conj(c2r[U mask]) c2r[V mask]
            value = soft.transform(jnp.conj(c2r_masked(U)) * c2r_masked(V))
            if self_modes is not None:
                # Self pairs: sum_j w_j^2 x(x_j) e^{-i q x_j} times (1/N) sum_p kU^*(p) mask(p) kV(p + q) mask(p + q)
                for (xfactor, kU, kV), self_mode in zip(terms, self_modes[ill]):
                    geometric = soft.transform(jnp.conj(cattrs.c2r(kU * ones * mask)) * cattrs.c2r(kV * ones * mask))
                    value = value - self_mode * geometric
            values.append(factor * value)
        if count is not None:
            # Counts given: not recomputed
            return jnp.stack(values), jnp.zeros(soft.size)
        # Count: the same integrand built from the unit field
        unit_filtered = cattrs.c2r(ones * mask)
        return jnp.stack(values), soft.transform(jnp.conj(unit_filtered) * unit_filtered).real

    value, bin_count = jax.lax.map(per_bin, edges)
    if count is None: count = bin_count
    value = jnp.moveaxis(value, 0, 1)  # (nells, nbins, nmodes)
    # The two meshes were swapped ('endpoint'): conjugate field, i.e. conj(x(-q))
    if swap: value = soft.conj_mirror(value)
    # The integrand of an even multipole is a real field, of an odd one an imaginary field:
    # keep the transform of that part, as the spectrum keeps the real or imaginary sum.
    value = jnp.stack([soft.hermitian_part(value[ill], imag=(ell % 2 == 1)) for ill, ell in enumerate(ells)])
    return CollapsedField(value=value, count=count, norm=norm, edges=edges, xavg=bin.xavg, nmodes=bin.nmodes, soft=soft,
                          ells=ells, basis=None, kind='mesh2',
                          los='local' if vlos is None else tuple(float(los_coord) for los_coord in vlos))


def compute_mesh2_collapsed_disconnected(*meshes: RealMeshField | ComplexMeshField, bin: BinMesh2SpectrumPoles=None, soft: BinSoftModes=None,
                                         los: str | np.ndarray='z'):
    r"""
    Data-only estimate of the Gaussian part of :math:`\sum_q F_a(q) F_b(q)^*` for a global line of sight.

    With the integrand written as ``factor * conj(c2r[U]) * c2r[V]`` (see :func:`_mesh2_legs`), the
    two Wick pairings of the Gaussian term are, per soft mode,

    .. math::
        \frac{f_a f_b}{N^2} \sum_p \Theta(p) \Theta(p + q) \left\{ [U_a^* U_b](p) [V_a V_b^*](p + q) + [U_a^* V_b](p) [V_a U_b^*](p + q) \right\},

    where each pair product stands for its expectation. Replacing it by the realization's own
    product at the same mode (arXiv:2604.18581, Eq. 41) gives an estimate that carries the exact
    mode geometry of the shell at every :math:`q`, and each pairing is the soft transform of a
    product of two :math:`\mathrm{c2r}` fields. The replacement is exact when the pair covariance
    is diagonal in the modes, which holds for a periodic box with a global line of sight; for a
    local line of sight or a survey window use :func:`compute_mesh2_collapsed_rdn0`.

    Returns
    -------
    disconnected : jax.Array
        Shape ``(nshells, n, n)``, with ``n = nells * nbins`` in the data vector order: the shell
        sums of the Gaussian part of ``value_a value_b^*``, in the units of
        :attr:`CollapsedField.value`. Only same-shell entries are nonzero, as for the Gaussian term.
    """
    meshes, fields = __format_meshes(*meshes, nmeshes=2)
    mattrs = meshes[0].attrs
    # The collapsed fields live on the full complex grid
    cattrs = mattrs.clone(dtype=mattrs.cdtype)
    if _format_los2(los, ndim=mattrs.ndim)[1] is None:
        raise NotImplementedError('the data-only estimate is exact for a global line of sight only; '
                                  'use compute_mesh2_collapsed_rdn0')
    ells = tuple(bin.ells)
    if any(ell % 2 for ell in ells):
        raise NotImplementedError('odd multipoles have no Gaussian term on a shared shell to remove here')
    knorm = jnp.sqrt(sum(kcoord**2 for kcoord in cattrs.kcoords(sparse=True)))
    # The Fourier legs (U, V, factor, terms) of each multipole
    legs, swap, vlos = _mesh2_legs(meshes, fields, ells, los, cattrs)
    nmesh = mattrs.meshsize.prod(dtype=mattrs.rdtype)
    nells = len(ells)

    def per_bin(edge):
        # Fourier mask of the shell
        mask = ((knorm >= edge[0]) & (knorm < edge[1])).astype(knorm.dtype)
        blocks = []
        for Ua, Va, fa, _ in legs:
            row = []
            for Ub, Vb, fb, _ in legs:
                # The two Wick pairings; (1/N) sum_p A^*(p) B(p + q) is the soft transform of conj(c2r[A]) c2r[B]
                first = soft.transform(jnp.conj(cattrs.c2r(Ua * jnp.conj(Ub) * mask))
                                       * cattrs.c2r(Va * jnp.conj(Vb) * mask))
                second = soft.transform(jnp.conj(cattrs.c2r(Ua * jnp.conj(Vb) * mask))
                                        * cattrs.c2r(Va * jnp.conj(Ub) * mask))
                row.append(soft.shell_sum(fa * fb * (first + second) / nmesh))
            blocks.append(jnp.stack(row))
        return jnp.stack(blocks)  # (nells, nells, nshells)

    per_bin_blocks = jax.lax.map(per_bin, jnp.asarray(bin.edges))  # (nbins, nells, nells, nshells)
    nbins = per_bin_blocks.shape[0]
    # Scatter onto the diagonal of each (multipole, multipole) block of the data vector
    disconnected = jnp.zeros((soft.nshells, nells * nbins, nells * nbins), dtype=per_bin_blocks.dtype)
    ibins = np.arange(nbins)
    for ill1 in range(nells):
        for ill2 in range(nells):
            block = jnp.moveaxis(per_bin_blocks[:, ill1, ill2], -1, 0)  # (nshells, nbins)
            disconnected = disconnected.at[:, ill1 * nbins + ibins, ill2 * nbins + ibins].set(block)
    return disconnected


def compute_mesh2_collapsed_rdn0(mesh: RealMeshField | ComplexMeshField, gaussian: Callable, nmocks: int, bin: BinMesh2SpectrumPoles=None,
                                 soft: BinSoftModes=None, los: str | np.ndarray='z', mean_field: bool=True, mocks: dict=None, return_parts: bool=False):
    r"""
    Realization-dependent estimate of the disconnected part of :math:`\sum_q F_a(q) F_b(q)^*`, for any line of sight or geometry.

    The integrand is a bilinear form :math:`F(x, y)` of the two meshes, so the three Gaussian
    pairings of :math:`F(\delta, \delta) F(\delta, \delta)^*` can be estimated with Gaussian mocks
    :math:`g` of a fiducial power spectrum, drawn with the same geometry (as the realization-
    dependent :math:`N^0` of CMB lensing):

    .. math::
        \hat D = \langle F(\delta, g) F(\delta, g)^* + F(g, \delta) F(g, \delta)^* + F(\delta, g) F(g, \delta)^* + F(g, \delta) F(\delta, g)^* \rangle_g
               - \langle F(g, g') F(g, g')^* + F(g, g') F(g', g)^* \rangle_{g \neq g'}
               + F(\delta, \delta) \bar F^* + \bar F F(\delta, \delta)^* - \bar F_1 \bar F_2^*,

    with :math:`\bar F = \langle F(g, g) \rangle_g` the mean field and :math:`\bar F_{1, 2}` its
    estimates on the two halves of the mocks, so that their product carries no mock noise bias.
    Its expectation is the Gaussian part of the data's :math:`F F^*`, exactly, and its error is
    second order in the mismatch between the fiducial and the true power spectrum. The mean field
    vanishes at :math:`q \neq 0` in a periodic box with a global line of sight, where
    ``mean_field=False`` saves the noise it adds.

    Parameters
    ----------
    mesh : RealMeshField or ComplexMeshField
        The data.
    gaussian : callable
        ``gaussian(i)`` returns Gaussian mock ``i``, with the geometry of the data; seed it apart
        from the data.
    nmocks : int
        Number of mocks, at least 2 (even, for the mean-field halves).
    bin, soft, los
        As in :func:`compute_mesh2_collapsed`.
    mean_field : bool, optional
        Whether to include the mean-field pairing.
    mocks : dict, optional
        The data-independent part, from a previous call's ``mocks`` output, to be reused across
        data realizations with the same mocks.
    return_parts : bool, optional
        Also return ``{'gaussian': ..., 'mean_field': ...}``, the two pieces of the estimate: the
        Gaussian pairings alone are the Gaussian covariance at the zero mode, where the mean field
        is :math:`\langle \hat P_a \rangle \langle \hat P_b \rangle`.

    Returns
    -------
    disconnected : jax.Array
        Shape ``(nshells, n, n)``, in the units and order of :func:`compute_mesh2_collapsed_disconnected`.
    mocks : dict
        The data-independent part: the mock-mock pairings and the mean-field halves.
    """
    assert nmocks >= 2, 'the realization-dependent estimate needs at least 2 mocks'
    # The counts depend on the binning only: computed once, with the first data field
    count = compute_mesh2_collapsed(mesh, bin=bin, soft=soft, los=los).count
    compute = partial(compute_mesh2_collapsed, bin=bin, soft=soft, los=los, count=count)
    if mocks is None:
        # Data-independent part: mock-mock pairings <F(g, g') F(g, g')^* + F(g, g') F(g', g)^*>, g' the next mock,
        # and the mean field <F(g, g)> on each half of the mocks
        mock_mock, mean_field_halves = 0., [0., 0.]
        half = nmocks // 2
        for imock in range(nmocks):
            mock_i, mock_j = gaussian(imock), gaussian((imock + 1) % nmocks)
            field_ij, field_ji = compute(mock_i, mock_j).flat(), compute(mock_j, mock_i).flat()
            mock_mock = mock_mock + soft.shell_matmul(field_ij, field_ij) + soft.shell_matmul(field_ij, field_ji)
            if mean_field:
                ihalf = int(imock >= half)
                half_size = half if imock < half else nmocks - half
                mean_field_halves[ihalf] = mean_field_halves[ihalf] + compute(mock_i).flat() / half_size
        mocks = dict(mock_mock=mock_mock / nmocks, mean_field=mean_field_halves if mean_field else None)
    # Data-mock pairings: the four terms of <F(delta, g) ...>_g
    data_mock = 0.
    for imock in range(nmocks):
        mock_i = gaussian(imock)
        field_data_mock, field_mock_data = compute(mesh, mock_i).flat(), compute(mock_i, mesh).flat()
        data_mock = (data_mock + soft.shell_matmul(field_data_mock, field_data_mock)
                     + soft.shell_matmul(field_mock_data, field_mock_data)
                     + soft.shell_matmul(field_data_mock, field_mock_data)
                     + soft.shell_matmul(field_mock_data, field_data_mock))
    gaussian_part = data_mock / nmocks - mocks['mock_mock']
    mean_field_part = 0.
    if mean_field and mocks['mean_field'] is not None:
        # F(delta, delta) Fbar^* + Fbar F(delta, delta)^* - (Fbar_1 Fbar_2^* + Fbar_2 Fbar_1^*) / 2
        mean_field1, mean_field2 = mocks['mean_field']
        mean_field_mean = (mean_field1 + mean_field2) / 2.
        field_data = compute(mesh).flat()
        mean_field_part = (soft.shell_matmul(field_data, mean_field_mean)
                           + soft.shell_matmul(mean_field_mean, field_data)
                           - (soft.shell_matmul(mean_field1, mean_field2)
                              + soft.shell_matmul(mean_field2, mean_field1)) / 2.)
    disconnected = gaussian_part + mean_field_part
    if return_parts:
        return disconnected, mocks, {'gaussian': gaussian_part, 'mean_field': mean_field_part}
    return disconnected, mocks


def _distinct_correction(legs, kernels, xfactors, contacts, fields, cattrs):
    r"""
    Coincident-particle part of the product of three legs, to subtract for distinct triplets.

    Leg :math:`i` is :math:`x_i(x) \, d_i(x)` with :math:`d_i(x) = \sum_j w_j K_i(x - x_j)` and a
    position factor :math:`x_i`; ``legs`` holds the full legs, ``kernels`` the :math:`K_i` on the
    grid (c2r of the leg's Fourier filter applied to the unit field), ``contacts`` the Fourier
    transforms of the painted :math:`w^2` and :math:`w^3` fields. With inclusion-exclusion, the
    distinct part is the product minus the three pair lines plus twice the triple line.
    """
    def pair_line(i, j):
        # Coincidence of legs i, j: c2r[FFT(rho_2) FFT(K_i K_j)], with the legs' position factors
        return cattrs.c2r(contacts[2] * cattrs.r2c(kernels[i] * kernels[j])) * xfactors[i] * xfactors[j]

    correction = 0.
    # Pair lines, between legs carrying the same field, times the third leg
    for (i, j), third in [((0, 1), 2), ((0, 2), 1), ((1, 2), 0)]:
        if fields[i] == fields[j]:
            correction = correction + pair_line(i, j) * legs[third]
    if fields[0] == fields[1] == fields[2]:
        # Triple line c2r[FFT(rho_3) FFT(K_1 K_2 K_3)], counted three times in the pair lines: two subtracted back
        triple_line = (cattrs.c2r(contacts[3] * cattrs.r2c(kernels[0] * kernels[1] * kernels[2]))
                       * xfactors[0] * xfactors[1] * xfactors[2])
        correction = correction - 2. * triple_line
    return correction


def _iter_triposh(*ells, los='local'):
    """Iterate over allowed m combinations for Gaunt coefficients."""
    ell1, ell2, ell3 = ells
    ms = [np.arange(-ell, ell + 1) for ell in ells]
    if los == 'z':
        ms[-1] = [0]
    toret, acc = [], []
    for m1, m2, m3 in itertools.product(*ms):
        # In https://arxiv.org/pdf/1803.02132, the total coefficient is
        # H(ell1 ell2, L) wigner_3j(ell1, ell2, L, m1, m2, M) (2ell1 + 1) (2ell2 + 1) (2L + 1)
        # i.e. (2ell1 + 1) (2ell2 + 1) (2L + 1) wigner_3j(ell1, ell2, L, 0, 0, 0) wigner_3j(ell1 ell2 L, m1, m2, M)
        # Gaunt below is:
        # sqrt((2ell1 + 1) (2ell2 + 1) (2L + 1) / 4pi) wigner_3j(ell1, ell2, L, 0, 0, 0) wigner_3j(ell1 ell2 L, m1, m2, M)
        # The ratio between the 2 is compensated by our definition of Spherical Harmonics, which includes coefficents sqrt((2ell + 1) / 4 pi)
        #gaunt = real_gaunt((ell1, im1), (ell2, im2), (ell3, im3))
        gaunt = (2 * ell1 + 1) * (2 * ell2 + 1) * (2 * ell3 + 1) * wigner_3j(ell1, ell2, ell3, 0, 0, 0) * wigner_3j(ell1, ell2, ell3, m1, m2, m3)
        if abs(gaunt) < 1e-7:
            continue
        sym = 0.
        neg = (-m1, -m2, -m3)
        if neg in acc:
            idx = acc.index(neg)
            toret[idx][-1] = (-1)**ell3
            continue
        toret.append([m1 + ell1, m2 + ell2, m3 + ell3, gaunt, sym])  # m indexing starting from 0
        acc.append(toret[-1][:3])
    if toret:
        return [np.array(xx) for xx in zip(*toret)]
    return [np.zeros((0,), dtype=int) for _ in range(5)]


def compute_mesh3_collapsed(*meshes: RealMeshField | ComplexMeshField, bin: BinMesh3SpectrumPoles=None, soft: BinSoftModes=None,
                            los: str | np.ndarray='z', contacts: dict=None) -> CollapsedField:
    r"""
    Soft modes of the bispectrum estimator's integrand, the local :math:`B(k_1, k_2)` field.

    Same construction and angular coefficients as :func:`compute_mesh3_spectrum`: in the Sugiyama
    basis the integrand is the tripolar sum over :math:`m` of
    :math:`\mathrm{c2r}[\Theta_{k_1} y_{\ell_1 m_1} \delta] \, \mathrm{c2r}[\Theta_{k_2} y_{\ell_2 m_2} \delta] \, y_{L M}(\hat n) \delta(x)`
    with the third leg free; in the Scoccimarro basis, the product of the three shell-filtered
    fields with a Legendre weight on the third, global line of sight only. The zero mode
    reproduces :func:`compute_mesh3_spectrum` exactly.

    Parameters
    ----------
    meshes : RealMeshField or ComplexMeshField
        One mesh, or up to three.
    bin : BinMesh3SpectrumPoles
        Binning operator; its edges, multipoles and basis are used.
    soft : BinSoftModes
        Soft modes to compute.
    los : str or array-like, optional
        Line of sight, as in :func:`compute_mesh3_spectrum`.
    contacts : dict, optional
        The fields of :func:`paint_contacts` (orders 2 and 3), to keep only distinct particle
        triplets. With the legs written as :math:`d_i(x) = \sum_j w_j K_i(x - x_j)`, the
        coincidence of legs :math:`i, j` is :math:`\mathrm{c2r}[\mathrm{FFT}(\rho_2) \, \mathrm{FFT}(K_i K_j)]`
        times the third leg, and of all three :math:`\mathrm{c2r}[\mathrm{FFT}(\rho_3) \, \mathrm{FFT}(K_1 K_2 K_3)]`;
        inclusion-exclusion gives the distinct part. A pair is removed only between legs carrying
        the same field. The zero mode is then the shot-noise subtracted spectrum of
        :func:`compute_fkp3_shotnoise`.

    Returns
    -------
    CollapsedField
    """
    meshes, fields = __format_meshes(*meshes, nmeshes=3)
    mattrs = meshes[0].attrs
    # The collapsed fields live on the full complex grid
    cattrs = mattrs.clone(dtype=mattrs.cdtype)
    # Estimator normalisation, as compute_mesh3_spectrum
    norm = mattrs.meshsize.prod(dtype=mattrs.rdtype) / jnp.prod(mattrs.cellsize, dtype=mattrs.rdtype)**2
    los, vlos = _format_los3(los, ndim=mattrs.ndim)
    ells = [tuple(ell) if np.ndim(ell) else int(ell) for ell in bin.ells]
    kvec = cattrs.kcoords(sparse=True)
    knorm = _shard(jnp.sqrt(sum(kcoord**2 for kcoord in kvec)), cattrs)
    ones = _shard(jnp.ones_like(knorm, dtype=cattrs.dtype), cattrs)
    # c2r of the unit field: the count's free third leg
    delta0 = cattrs.c2r(ones)
    edges = jnp.asarray(bin.edges)
    # Fourier transforms of the painted w^2, w^3 fields, for the distinct-triplet correction
    contact_transforms = None
    if contacts is not None:
        contact_transforms = {order: cattrs.r2c(_to_real(contacts[order], cattrs)) for order in (2, 3)}

    def shell_mask(edge):
        # Fourier mask of the shell [edge[0], edge[1])
        return ((knorm >= edge[0]) & (knorm < edge[1])).astype(knorm.dtype)

    if 'scoccimarro' in bin.basis:
        if vlos is None:
            raise NotImplementedError('the collapsed Scoccimarro estimator is written for a global line of sight')
        cmeshes = [cattrs.r2c(_to_real(mesh, cattrs)) for mesh in meshes]
        # Legendre weight of the third leg, mu = khat . los with the zero mode's norm set to 1
        mu = sum(kcoord * los_coord for kcoord, los_coord in zip(kvec, vlos)) / knorm.at[(0,) * mattrs.ndim].set(1.)
        legendres = [get_legendre(ell)(mu) for ell in ells]

        def per_conf(edge):
            masks = [shell_mask(edge[ileg]) for ileg in range(3)]
            # The three shell-filtered legs, the third with the Legendre weight
            leg1 = cattrs.c2r(cmeshes[0] * masks[0])
            leg2 = cattrs.c2r(cmeshes[1] * masks[1])
            values = []
            for ell, legendre in zip(ells, legendres):
                leg3 = cattrs.c2r(cmeshes[2] * legendre * masks[2])
                integrand = leg1 * leg2 * leg3
                if contact_transforms is not None:
                    # Distinct triplets only: kernels are the legs' filters applied to the unit field
                    kernels = [cattrs.c2r(ones * masks[0]), cattrs.c2r(ones * masks[1]),
                               cattrs.c2r(legendre * masks[2])]
                    integrand = integrand - _distinct_correction([leg1, leg2, leg3], kernels, [1., 1., 1.],
                                                                 contact_transforms, fields, cattrs)
                values.append((2 * ell + 1) * soft.transform(integrand))
            # Count: the product of the three filtered unit fields
            unit_product = prod(cattrs.c2r(ones * mask) for mask in masks)
            return jnp.stack(values), soft.transform(unit_product).real

        value, count = jax.lax.map(per_conf, edges)
        value = jnp.moveaxis(value, 0, 1)  # (nells, nbins, nmodes)
        # Real (even ell) or imaginary (odd ell) part of the integrand, as the spectrum keeps
        value = jnp.stack([soft.hermitian_part(value[ill], imag=(ell % 2 == 1)) for ill, ell in enumerate(ells)])
    else:
        # Sugiyama basis: the first two legs filtered in Fourier space, the third free, in real space
        cmeshes = [cattrs.r2c(_to_real(mesh, cattrs)) for mesh in meshes[:2]]
        rmesh3 = _to_real(meshes[2], cattrs)
        xvec = cattrs.rcoords(sparse=True)
        # The third leg's harmonic is of the line of sight: the position for a local one
        losvec = xvec if vlos is None else vlos
        values = []
        for ell1, ell2, ell3 in ells:
            Ylms = [[get_Ylm(ell, m, reduced=True, real=False, conj=True) for m in range(-ell, ell + 1)]
                    for ell in (ell1, ell2, ell3)]
            # Tripolar rows (im1, im2, im3, coefficient, symmetry factor), as compute_mesh3_spectrum
            triposh = _iter_triposh(ell1, ell2, ell3, los=los)
            triposh_rows = [tuple(np.asarray(column)[irow] for column in triposh) for irow in range(len(triposh[0]))]

            # One branch per tripolar row, scanned with lax.switch as compute_mesh3_spectrum does: only one row's
            # filtered fields and self-pair kernels are alive at a time, where an unrolled loop keeps them all
            def make_branch(im1, im2, im3, Ylms=Ylms):
                def branch(masks):
                    mask1, mask2 = masks
                    Y1, Y2 = Ylms[0][im1](*kvec), Ylms[1][im2](*kvec)
                    # The third leg's line-of-sight harmonic, a position factor, built here rather than kept
                    # for every row
                    losfactor = Ylms[2][im3](*losvec)
                    third = losfactor * rmesh3
                    leg1 = cattrs.c2r(cmeshes[0] * Y1 * mask1)
                    leg2 = cattrs.c2r(cmeshes[1] * Y2 * mask2)
                    integrand = leg1 * leg2 * third
                    if contact_transforms is not None:
                        # The third leg is the raw field: its kernel is the unit impulse
                        kernels = [cattrs.c2r(Y1 * ones * mask1), cattrs.c2r(Y2 * ones * mask2), delta0]
                        integrand = integrand - _distinct_correction([leg1, leg2, third], kernels, [1., 1., losfactor],
                                                                     contact_transforms, fields, cattrs)
                    return soft.transform(integrand)
                return branch

            branches = [make_branch(int(row[0]), int(row[1]), int(row[2])) for row in triposh_rows]
            coeffs = jnp.asarray([row[3] for row in triposh_rows], dtype=cattrs.dtype)
            syms = jnp.asarray([row[4] for row in triposh_rows], dtype=cattrs.dtype)

            def per_conf(edge, branches=branches, coeffs=coeffs, syms=syms):
                masks = (shell_mask(edge[0]), shell_mask(edge[1]))

                # Tripolar sum: coeff * (F(q) + sym * conj(F(-q))) accumulated over the rows
                def step(total, inputs):
                    irow, coeff, sym = inputs
                    branch_modes = jax.lax.switch(irow, branches, masks)
                    return total + coeff * (branch_modes + sym * soft.conj_mirror(branch_modes)), None

                init = jnp.zeros(soft.size, dtype=cattrs.dtype)
                return jax.lax.scan(step, init, (jnp.arange(len(branches)), coeffs, syms))[0]

            if triposh_rows:
                value = jax.lax.map(per_conf, edges)
            else:
                value = jnp.zeros((len(edges), soft.size), dtype=cattrs.dtype)
            # Real or imaginary part of the integrand, by the parity of ell1 + ell2
            values.append(soft.hermitian_part(value, imag=((ell1 + ell2) % 2 == 1)))
        value = jnp.stack(values)

        def per_count(edge):
            # Count: the two filtered unit fields times the free unit third leg
            unit_product = cattrs.c2r(ones * shell_mask(edge[0])) * cattrs.c2r(ones * shell_mask(edge[1])) * delta0
            return soft.transform(unit_product).real

        count = jax.lax.map(per_count, edges)
    return CollapsedField(value=value, count=count, norm=norm, edges=edges, xavg=bin.xavg, nmodes=bin.nmodes[0],
                          soft=soft, ells=ells, basis=bin.basis, kind='mesh3',
                          los='local' if vlos is None else tuple(float(los_coord) for los_coord in vlos))


# ======================================================================================
# collapsed covariance
# ======================================================================================

class CollapsedCovariance(object):
    r"""
    The collapsed covariance spectrum :math:`C_{ab}(q)` of a set of observables, one matrix per soft shell.

    ``value`` has shape ``(nshells, n, n)`` in the flattened order of ``observable`` (an
    :class:`ObservableTree` of the raw spectra); shell 0 is the outer product of the
    estimators. ``disconnected`` is the estimate of the disconnected part on the same shells,
    where one was supplied (zero elsewhere), so that ``value - disconnected`` is the connected
    spectrum.
    """
    _name = 'collapsed_covariance'

    def __init__(self, value, observable, q, q_edges, nmodes, disconnected=None, attrs=None):
        self._value = np.asarray(value)
        self._observable = observable
        self._q, self._q_edges, self._nmodes = np.asarray(q), np.asarray(q_edges), np.asarray(nmodes)
        self._disconnected = np.zeros_like(self._value) if disconnected is None else np.asarray(disconnected)
        self._attrs = dict(attrs or {})

    @property
    def attrs(self):
        return self._attrs

    @property
    def observable(self):
        return self._observable

    @property
    def q(self):
        return self._q

    @property
    def q_edges(self):
        return self._q_edges

    @property
    def nmodes(self):
        return self._nmodes

    @property
    def nshells(self):
        return len(self._q)

    @property
    def shape(self):
        return self._value.shape

    def value(self, connected=False):
        """The spectra, of shape (nshells, n, n); with ``connected``, the disconnected part is subtracted."""
        if connected:
            return self._value - self._disconnected
        return self._value

    def disconnected(self):
        return self._disconnected

    def get(self, ishell, connected=False):
        """The matrix of one shell as a :class:`CovarianceMatrix`."""
        # The shell's q, edges and number of modes go to the attributes
        attrs = dict(self._attrs, q=float(self._q[ishell]),
                     q_edges=tuple(float(edge) for edge in self._q_edges[ishell]), nmodes=int(self._nmodes[ishell]))
        return CovarianceMatrix(value=self.value(connected=connected)[ishell], observable=self._observable, attrs=attrs)

    def clone(self, **kwargs):
        state = dict(value=self._value, observable=self._observable, q=self._q, q_edges=self._q_edges,
                     nmodes=self._nmodes, disconnected=self._disconnected, attrs=self._attrs)
        state.update(kwargs)
        return self.__class__(**state)

    def __getstate__(self, to_file=False):
        state = {'name': self._name, 'value': self._value, 'disconnected': self._disconnected, 'q': self._q,
                 'q_edges': self._q_edges, 'nmodes': self._nmodes, 'attrs': dict(self._attrs),
                 'observable': self._observable.__getstate__(to_file=to_file)}
        return state

    def __setstate__(self, state):
        from lsstypes.base import from_state
        self._value = np.asarray(state['value'])
        self._disconnected = np.asarray(state['disconnected'])
        self._q, self._q_edges = np.asarray(state['q']), np.asarray(state['q_edges'])
        self._nmodes = np.asarray(state['nmodes'])
        # The HDF5 writer drops an empty dict, as for lsstypes' CovarianceMatrix
        self._attrs = dict(state.get('attrs', {}))
        self._observable = from_state(state['observable'])

    def write(self, filename, **kwargs):
        """Write to disk; the observable is written with its own lsstypes state."""
        from lsstypes.base import _write
        _write(filename, self.__getstate__(to_file=True), **kwargs)

    @classmethod
    def read(cls, filename):
        from lsstypes.base import _read
        state = _read(filename)
        assert str(state.pop('name')) == cls._name, 'not a collapsed covariance file'
        new = cls.__new__(cls)
        new.__setstate__(state)
        return new


def compute_collapsed_covariance(fields: list, disconnected: dict=None, observable_fields: list=None) -> CollapsedCovariance:
    r"""
    Assemble the collapsed covariance spectrum of a list of collapsed fields.

    Parameters
    ----------
    fields : list of CollapsedField
        The collapsed fields, in the order the observable is stacked; all on the same
        :class:`BinSoftModes`.
    disconnected : dict, optional
        ``{(ifield, jfield): array}``, the shell sums of the disconnected part of
        ``value_i value_j^*``, of shape ``(nshells, n_i, n_j)``, as returned by
        :func:`compute_mesh2_collapsed_disconnected` or :func:`compute_mesh2_collapsed_rdn0`.
    observable_fields : list, optional
        Field labels for the observable tree, one tuple per collapsed field (e.g. ``(0, 0)`` for
        a power spectrum); default ``(0,) * n``.

    Returns
    -------
    CollapsedCovariance
    """
    soft = fields[0].soft
    disconnected = dict(disconnected or {})
    # Offsets of each field's entries in the data vector
    sizes = [field.size for field in fields]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    size = int(offsets[-1])
    nshells = soft.nshells
    value = np.zeros((nshells, size, size), dtype='f8')
    disconnected_value = np.zeros_like(value)
    # Upper triangle of field pairs, each block mirrored to the lower one
    for ifield, field_i in enumerate(fields):
        for jfield, field_j in enumerate(fields):
            if jfield < ifield:
                continue
            # Ratio of shell sums: sum_q F_a F_b^* / sum_q n_a n_b^*, per pair of entries
            numerator = soft.shell_matmul(field_i.flat(), field_j.flat())  # (nshells, na, nb)
            # (nshells, nbins_a, nbins_b)
            denominator = soft.shell_matmul(field_i.count.astype(numerator.dtype),
                                            field_j.count.astype(numerator.dtype)).real
            # Entries are ordered multipole-major, then configuration, so the count tiles along both
            denominator = jnp.tile(denominator, (1, len(field_i.ells), len(field_j.ells)))
            scale = float(field_i.norm * field_j.norm)
            slice_i, slice_j = slice(offsets[ifield], offsets[ifield + 1]), slice(offsets[jfield], offsets[jfield + 1])
            block = np.asarray((numerator / denominator).real) / scale
            value[:, slice_i, slice_j] = block
            value[:, slice_j, slice_i] = np.swapaxes(block, 1, 2)
            # Disconnected part, given as (i, j), or as (j, i) to be conjugate-transposed; same normalisation
            for key, transpose in [((ifield, jfield), False), ((jfield, ifield), True)]:
                if key in disconnected and (not transpose or ifield != jfield):
                    disconnected_block = jnp.asarray(disconnected[key])
                    if transpose: disconnected_block = jnp.conj(jnp.swapaxes(disconnected_block, 1, 2))
                    disconnected_block = np.asarray((disconnected_block / denominator).real) / scale
                    disconnected_value[:, slice_i, slice_j] = disconnected_block
                    disconnected_value[:, slice_j, slice_i] = np.swapaxes(disconnected_block, 1, 2)
                    break
    # The observable: the raw spectra, read off the zero mode
    if observable_fields is None:
        observable_fields = [(0,) * (2 if field.kind == 'mesh2' else 3) for field in fields]
    observable = ObservableTree([field.spectrum() for field in fields], fields=list(observable_fields))
    return CollapsedCovariance(value=value, observable=observable, q=soft.qavg, q_edges=soft.edges, nmodes=soft.nmodes,
                               disconnected=disconnected_value)


# ======================================================================================
# per-mode storage
# ======================================================================================

class CollapsedModes(object):
    r"""
    The soft modes of every entry's estimator integrand and of the density field, for one realization.

    Storing the modes rather than their shell sums keeps everything the extrapolation to
    :math:`q \to 0` needs, at the size of the data vector times the number of soft modes:

    * the collapsed covariance spectrum :math:`C_{ab}(q)` (:meth:`covariance`);
    * the squeezed cross spectrum :math:`X_a(q) = \sum_q F_a(q) \delta^*(q) / \sum_q n_a(q)`
      (:meth:`squeezed`), the analog of the squeezed bispectrum of arXiv:2604.18581, whose
      :math:`q`-dependence is the response of entry :math:`a` to a long mode;
    * the power spectrum :math:`P(q)` of the soft modes themselves (:meth:`power`).

    With the normalisations used, a response :math:`F_a \propto r_a n_a \delta` gives
    :math:`X_a = r_a P` and :math:`C_{ab} \supset r_a r_b P = X_a X_b / P`, whatever the
    normalisation of :math:`F_a`, which is what makes the joint model of the extrapolation consistent.

    Parameters
    ----------
    value : array
        ``(n, nmodes)`` complex: the soft modes of each entry's integrand, data vector order.
    count : array
        ``(n, nmodes)``: the unit-field counts of each entry.
    norm : array
        ``(n,)``: the estimator normalisation of each entry.
    delta : array
        ``(nmodes,)`` complex: the soft modes of the (mean-subtracted, painted) density mesh.
    delta_norm : float
        Normalisation of the power spectrum, :math:`\hat P = |\delta|^2 / \mathrm{delta\_norm}` per mode.
    delta_shotnoise : float
        Shot noise of that power spectrum, in the same units, subtracted by :meth:`power`.
    ibin, mirror : array
        Shell index of each mode, and position of :math:`-q`.
    q, q_edges, nmodes : array
        Per shell: mean :math:`|q|`, edges, number of modes. Shell 0 is the zero mode.
    observable : ObservableTree
        The measured spectra (the zero mode), labelling the data vector.
    disconnected : array, optional
        ``(nshells, n, n)``: shell sums of the disconnected part of ``value_a value_b^*``.
    gaussian_zero : array, optional
        ``(n, n)``: the Gaussian part alone at the zero mode, in the units of ``disconnected``, where the latter
        also holds the mean field :math:`\\langle \\hat P_a \\rangle \\langle \\hat P_b \\rangle` (survey geometry).
        An array, not an attribute: HDF5 attributes are limited to 64 kB.
    """
    _name = 'collapsed_modes'
    _array_names = ['value', 'count', 'norm', 'delta', 'ibin', 'mirror', 'q', 'q_edges', 'nmodes', 'disconnected',
                    'gaussian_zero']

    def __init__(self, value, count, norm, delta, delta_norm, delta_shotnoise, ibin, mirror, q, q_edges, nmodes, observable,
                 disconnected=None, gaussian_zero=None, attrs=None):
        self.value = np.asarray(value)
        self.count = np.asarray(count, dtype='f8')
        self.norm = np.asarray(norm, dtype='f8')
        self.delta = np.asarray(delta)
        self.delta_norm = float(delta_norm)
        self.delta_shotnoise = float(delta_shotnoise)
        self.ibin = np.asarray(ibin, dtype='i8')
        self.mirror = np.asarray(mirror, dtype='i8')
        self.q, self.q_edges, self.nmodes = np.asarray(q), np.asarray(q_edges), np.asarray(nmodes)
        self.observable = observable
        size = self.value.shape[0]
        # Zero disconnected part and Gaussian zero mode by default
        self.disconnected = np.zeros((len(self.q), size, size)) if disconnected is None else np.asarray(disconnected)
        self.gaussian_zero = np.zeros((size, size)) if gaussian_zero is None else np.asarray(gaussian_zero)
        self.attrs = dict(attrs or {})

    @property
    def nshells(self):
        return len(self.q)

    @property
    def size(self):
        return self.value.shape[0]

    def _shell_sum(self, value):
        # Sum over the modes of each shell, on the last axis; returns (nshells, ...)
        return np.stack([value[..., self.ibin == ishell].sum(axis=-1) for ishell in range(self.nshells)], axis=0)

    def covariance(self) -> CollapsedCovariance:
        """The collapsed covariance spectra, with their disconnected part, as :func:`compute_collapsed_covariance` returns them."""
        # Per shell: sum_q F_a F_b^* / sum_q n_a n_b^*, normalised by norm_a norm_b
        numerator = np.stack([self.value[:, self.ibin == ishell] @ self.value[:, self.ibin == ishell].conj().T
                              for ishell in range(self.nshells)])
        denominator = np.stack([self.count[:, self.ibin == ishell] @ self.count[:, self.ibin == ishell].T
                                for ishell in range(self.nshells)])
        scale = self.norm[:, None] * self.norm[None, :]
        value = (numerator / denominator).real / scale
        disconnected = (self.disconnected / denominator).real / scale
        return CollapsedCovariance(value=value, observable=self.observable, q=self.q, q_edges=self.q_edges,
                                   nmodes=self.nmodes, disconnected=disconnected, attrs=self.attrs)

    def power(self):
        """``(nshells,)``: the shot-noise subtracted power spectrum of the soft modes, per shell."""
        power_modes = np.abs(self.delta)**2 / self.delta_norm - self.delta_shotnoise
        return self._shell_sum(power_modes) / np.maximum(self.nmodes, 1)

    def squeezed(self):
        r"""``(nshells, n)``: :math:`X_a(q) = \sum_q F_a(q) \delta^*(q) / \sum_q n_a(q)`, normalised like the covariance spectra."""
        delta_normalized = self.delta / np.sqrt(self.delta_norm)
        numerator = self._shell_sum(self.value * delta_normalized.conj()[None, :]).real
        denominator = self._shell_sum(self.count)
        return numerator / denominator / self.norm[None, :]

    def response_ratio(self, numerator, denominator, k, qmin=0., kratio=5.):
        r"""
        The stacked response ratio :math:`\sum_a \sum_q X_{n(a)}(q) / \sum_a \sum_q X_{d(a)}(q)` of the rows ``numerator``
        to the rows ``denominator`` (paired element by element), each pair summed over its shells :math:`q_{\rm min} < q \leq
        k_a / k_{\rm ratio}`, ``k`` the rows' wavenumbers.

        On one realisation a per-row fit of :math:`X_a = r_a P + c_a` and a ratio of the fitted :math:`r` is noise-dominated
        (on GLAM cutsky mocks, post / pre-reconstruction :math:`r` ratios spread over 0.25-1.2 from one mock); summing the
        responses first, over every row and usable shell, is not (0.34-0.51 per mock, 0.46 for their ensemble). No mean
        field is subtracted: with one realisation there is none to subtract; cut the lowest shells with ``qmin`` instead,
        where the window's mean field dominates.
        """
        numerator, denominator, k = (np.atleast_1d(np.asarray(x)) for x in (numerator, denominator, k))
        if not (len(numerator) == len(denominator) == len(k)):
            raise ValueError('numerator, denominator and k must pair up row by row')
        squeezed, q = self.squeezed(), np.asarray(self.q)  # X_a(q), (nshells, nrows)
        total_numerator = total_denominator = 0.
        for row_numerator, row_denominator, k_row in zip(numerator, denominator, k):
            # the shells soft enough for this row (q << k), above the mean-field-dominated ones
            shells = (q > max(qmin, 0.)) & (q <= k_row / kratio)
            total_numerator += squeezed[shells, row_numerator].sum()
            total_denominator += squeezed[shells, row_denominator].sum()
        return float(total_numerator / total_denominator)

    def __getstate__(self, to_file=False):
        state = {name: getattr(self, name) for name in self._array_names}
        state.update(name=self._name, delta_norm=self.delta_norm, delta_shotnoise=self.delta_shotnoise,
                     attrs=dict(self.attrs), observable=self.observable.__getstate__(to_file=to_file))
        return state

    def __setstate__(self, state):
        from lsstypes.base import from_state
        for name in self._array_names:
            # Files written before gaussian_zero existed do not carry it
            if name == 'gaussian_zero' and name not in state:
                self.gaussian_zero = np.zeros((len(state['norm']),) * 2)
                continue
            setattr(self, name, np.asarray(state[name]))
        self.delta_norm, self.delta_shotnoise = float(state['delta_norm']), float(state['delta_shotnoise'])
        # The HDF5 writer drops an empty dict, as for lsstypes' CovarianceMatrix
        self.attrs = dict(state.get('attrs', {}))
        self.observable = from_state(state['observable'])

    def write(self, filename, **kwargs):
        from lsstypes.base import _write
        _write(filename, self.__getstate__(to_file=True), **kwargs)

    @classmethod
    def read(cls, filename):
        from lsstypes.base import _read
        state = _read(filename)
        assert str(state.pop('name')) == cls._name, 'not a collapsed modes file'
        new = cls.__new__(cls)
        new.__setstate__(state)
        return new


def compute_collapsed_modes(fields: list, mesh, delta_norm: float, delta_shotnoise: float=0., disconnected: dict=None,
                            observable_fields: list=None) -> CollapsedModes:
    r"""
    Gather the collapsed fields of one realization, and the soft modes of its density mesh, into a :class:`CollapsedModes`.

    Parameters
    ----------
    fields : list of CollapsedField
        In the order the data vector is stacked; all on the same :class:`BinSoftModes`.
    mesh : RealMeshField
        The (mean-subtracted) density mesh the fields were built from.
    delta_norm : float
        Power spectrum normalisation, e.g. :func:`compute_box2_normalization`.
    delta_shotnoise : float, optional
        Power spectrum shot noise, in the units of ``|delta|^2 / delta_norm``.
    disconnected : dict, optional
        ``{(ifield, jfield): (nshells, n_i, n_j)}``, as for :func:`compute_collapsed_covariance`.
    observable_fields : list, optional
        As for :func:`compute_collapsed_covariance`.
    """
    soft = fields[0].soft
    # Stack the fields in the data vector order; the counts tile over the multipoles
    value = np.concatenate([np.asarray(field.flat()) for field in fields], axis=0)
    count = np.concatenate([np.tile(np.asarray(field.count), (len(field.ells), 1)) for field in fields], axis=0)
    norm = np.concatenate([np.full(field.size, float(field.norm)) for field in fields])
    sizes = [field.size for field in fields]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    # Disconnected blocks, (i, j) given, (j, i) its conjugate transpose
    disconnected_value = np.zeros((soft.nshells, offsets[-1], offsets[-1]), dtype=value.dtype)
    for (ifield, jfield), block in dict(disconnected or {}).items():
        slice_i, slice_j = slice(offsets[ifield], offsets[ifield + 1]), slice(offsets[jfield], offsets[jfield + 1])
        disconnected_value[:, slice_i, slice_j] = np.asarray(block)
        if ifield != jfield:
            disconnected_value[:, slice_j, slice_i] = np.conj(np.swapaxes(np.asarray(block), 1, 2))
    # Soft modes of the density mesh
    delta = np.asarray(soft.transform(mesh))
    if observable_fields is None:
        observable_fields = [(0,) * (2 if field.kind == 'mesh2' else 3) for field in fields]
    observable = ObservableTree([field.spectrum() for field in fields], fields=list(observable_fields))
    return CollapsedModes(value=value, count=count, norm=norm, delta=delta, delta_norm=delta_norm,
                          delta_shotnoise=delta_shotnoise, ibin=np.asarray(soft.ibin), mirror=np.asarray(soft.mirror),
                          q=np.asarray(soft.qavg), q_edges=np.asarray(soft.edges), nmodes=np.asarray(soft.nmodes),
                          observable=observable, disconnected=disconnected_value)
