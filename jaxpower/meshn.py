r"""
Mesh estimator of the :math:`n`-point spectrum, :math:`n \geq 2`, with every leg binned in :math:`|k|`.

This is the Scoccimarro bispectrum estimator with more legs. Filtering a field to a shell,
:math:`d_i(x) = \mathrm{c2r}[\delta(k) W_i(k)]`, the sum over :math:`x` of the product
:math:`d_1(x) \cdots d_n(x)` collects every closed :math:`n`-gon with one leg in each shell,

.. math::
    \hat P_n(k_1, \ldots, k_n) = \frac{1}{N_n} \sum_{k_1 + \cdots + k_n = 0} \delta(k_1) \cdots \delta(k_n),

with :math:`N_n` the number of such :math:`n`-gons. The costs are :math:`n` inverse transforms per
configuration, and the shell-filtered meshes are shared across configurations.

The intended use is the term-by-term validation of an analytic covariance: the trispectrum enters
:math:`\mathrm{Cov}[P, P]` and :math:`\mathrm{Cov}[B, B]`, the 5-point :math:`\mathrm{Cov}[P, B]`
and the 6-point :math:`\mathrm{Cov}[B, B]`. Two properties of the estimator matter for that.

* **On disjoint shells the Gaussian disconnected part vanishes identically.** Every pairing
  carries :math:`\delta_D(k_i + k_j)`, hence :math:`|k_i| = |k_j|`, which distinct shells forbid.
  So the default binning keeps strictly increasing shells only: at :math:`n = 4` and :math:`5`
  nothing has to be subtracted, and at :math:`n = 6` only the :math:`B B` pairing (two closed
  triangles) survives, to be removed at the ensemble level from the measured triple products.
  Repeated shells are allowed through ``mask_edges``; the disconnected terms are then present.

* **The collapsed configurations** :math:`T(k, -k, k', -k')` **cannot be isolated**: on a single
  realization that estimator reduces, by Parseval, to a product of binned power spectra, i.e. to
  the sample covariance itself.

Multipoles are Legendre weights on the last leg with a global line of sight, as in the
Scoccimarro basis of :mod:`mesh3`; the default is the monopole. As there, all multipoles are binned
in one pass: the shell-filtered meshes of the first :math:`n - 1` legs are shared, the last leg of
each multipole is transformed in turn.

The estimator normalization is the box one, :math:`N_\mathrm{mesh}^n / V^{n-1}`, the direct
generalization of :func:`mesh3.compute_mesh3_spectrum` (:math:`N_\mathrm{mesh}^3 / V^2`).
"""

import itertools
import operator
import functools
from functools import partial

import numpy as np
import jax
from jax import numpy as jnp
from dataclasses import dataclass

from .mesh import (BaseMeshField, MeshAttrs, RealMeshField, ComplexMeshField, ParticleField, FKPField, staticarray, BinMeshNorm,
compute_box_normalization, compute_normalization, split_particles, __format_meshes)
from .mesh3 import _format_los
from .types import MeshNSpectrumPole, MeshNSpectrumPoles
from .utils import get_legendre, register_pytree_dataclass


prod = partial(functools.reduce, operator.mul)


def _default_mask_edges(ndim, basis):
    """Default configuration mask: strictly increasing shells, polygon closure, no aliasing."""
    if 'diagonal' in basis:
        return []
    legs = [f'mid{i + 1:d}' for i in range(ndim)]
    mask_edges = [f'{legs[i]} < {legs[i + 1]}' for i in range(ndim - 1)]
    # A closed polygon: the longest leg is at most the sum of the others
    mask_edges += [f'2 * {legs[-1]} <= ' + ' + '.join(legs)]
    # No aliasing: if k1 + ... + kn = G != 0 on the periodic grid then sum |k_i| >= |G| >= 2 nyq
    mask_edges += ['(' + ' + '.join(f'edge{i + 1:d}' for i in range(ndim)) + ')[:, 1] <= 2 * nyq']
    return mask_edges


def _make_edgesn(mattrs, edges, ells, ndim, basis='scoccimarro', batch_size=None, buffer_size=None, mask_edges=None):
    assert basis in ['scoccimarro', 'scoccimarro-diagonal'], basis
    assert ndim >= 2, 'ndim must be >= 2'
    ells = _format_ells(ells)

    default_mask = mask_edges is None
    if default_mask:
        mask_edges = _default_mask_edges(ndim, basis)
    if isinstance(mask_edges, str):
        mask_edges = tuple(c for c in mask_edges.strip().split(';'))

    vecmax = mattrs.kfun.min() * np.min(mattrs.meshsize) / 2.

    if isinstance(mask_edges, (list, tuple)):
        mask_edges_list = mask_edges

        def mask_edges(*edges):
            mask = np.ones(edges[0].shape[0], dtype=bool)
            d = {'nyq': vecmax}
            for i, edge in enumerate(edges):
                d[f'mid{i + 1:d}'] = np.mean(edge, axis=-1)
                d[f'edge{i + 1:d}'] = edge
            for c in mask_edges_list:
                c = c.strip()
                if not c: continue
                mask &= np.asarray(eval(c, {'np': np, 'jnp': jnp}, d))
            return mask

    if edges is None:
        edges = {}
    if not isinstance(edges, (tuple, list)):
        edges = [edges] * ndim
    # the binning of the norm of the modes of each leg
    bins1d = [BinMeshNorm(mattrs, edges=edge) for edge in list(edges)]
    bins1d = tuple(bins1d + [bins1d[-1]] * (ndim - len(bins1d)))
    edges = [np.asarray(bin.edges) for bin in bins1d]  # static, for the masks and the configurations
    same_edges = all(len(edge) == len(edges[0]) and np.allclose(edge, edges[0]) for edge in edges[1:])
    nmodes1d = [bin.nmodes for bin in bins1d]
    xavg1d = [bin.xavg for bin in bins1d]
    edges1d = [np.column_stack([edge[:-1], edge[1:]]) for edge in edges]

    # Configurations: (nconf, ndim) array of 1d bin indices. With the default mask and equal
    # edges on every axis the strictly-increasing condition is a combination, which is far
    # smaller than the full product (15 shells at n = 6: 5005 rows against 11 million).
    nbins1d = [len(edge) - 1 for edge in edges]
    if default_mask and same_edges and 'diagonal' not in basis:
        iedges = np.array(list(itertools.combinations(range(nbins1d[0]), ndim)), dtype='i8').reshape(-1, ndim)
    elif 'diagonal' in basis:
        iedges = np.repeat(np.arange(nbins1d[0])[:, None], ndim, axis=1)
    else:
        grid = np.meshgrid(*[np.arange(nb) for nb in nbins1d], sparse=False, indexing='ij')
        iedges = np.column_stack([tmp.ravel() for tmp in grid])
    list_edges = [edges1d[axis][iedges[:, axis]] for axis in range(ndim)]
    mask = mask_edges(*list_edges)
    iedges = iedges[mask]
    assert len(iedges), 'no configuration survives mask_edges'
    edges = jnp.asarray(np.stack([edges1d[axis][iedges[:, axis]] for axis in range(ndim)], axis=1))  # (nconf, ndim, 2)
    xavg = jnp.stack([jnp.asarray(xavg1d[axis])[iedges[:, axis]] for axis in range(ndim)], axis=1)  # (nconf, ndim)
    nmodes = jnp.prod(jnp.stack([jnp.asarray(nmodes1d[axis])[iedges[:, axis]] for axis in range(ndim)], axis=1), axis=-1)
    nmodes = [nmodes] * len(ells)

    if batch_size is None:
        batch_size = 1

    # Which unique 1d bins are needed on each axis. These, and the configurations, are static
    # (numpy) so that the python-level grouping of legs in bin_reduce_meshs works under jit.
    uiedges = [np.unique(iedges[:, axis]) for axis in range(ndim)]

    return dict(edges=edges, bins1d=bins1d, edges1d=tuple(jnp.asarray(edge) for edge in edges1d), nmodes1d=tuple(nmodes1d), xavg1d=tuple(xavg1d),
                nmodes=nmodes, xavg=xavg, mattrs=mattrs, basis=basis, batch_size=batch_size, buffer_size=buffer_size,
                _iedges=staticarray(iedges), _uiedges=tuple(staticarray(u) for u in uiedges),
                _same_edges=same_edges, ells=ells, ndim=ndim)


def _format_ells(ells):
    """Format multipole orders: (a list of) integers, Legendre weights on the last leg."""
    if np.ndim(ells) == 0:
        ells = [ells]
    ells = [int(ell) for ell in ells]
    return ells


@partial(register_pytree_dataclass, meta_fields=['basis', 'batch_size', 'buffer_size', 'ells', 'ndim', '_same_edges', '_iedges', '_uiedges'])
@dataclass(init=False, frozen=True)
class BinMeshNSpectrumPoles(object):
    r"""
    Binning operator for 3D mesh to :math:`n`-point spectrum, all :math:`n` legs binned in :math:`|k|`.

    Parameters
    ----------
    mattrs : MeshAttrs or BaseMeshField
        Mesh attributes or mesh field.
    edges : array-like, dict, list, or None, optional
        Bin edges or binning configuration, shared by all legs; or a list of one per leg.
    ells : int or tuple, optional
        Multipole orders: Legendre weights on the last leg, global line of sight.
    ndim : int, optional
        Number of legs :math:`n`.
    basis : str, optional
        'scoccimarro' (all bin combinations, subject to ``mask_edges``) or 'scoccimarro-diagonal'
        (all legs in the same bin).
    batch_size : int, optional
        Batch size for JAX mapping.
    buffer_size : int, optional
        Number of shell-filtered meshes that can be kept in memory.
        ``None`` (default) keeps every shell that is needed, so each is transformed once; ``0``
        recomputes the :math:`n` transforms for every configuration.
    mask_edges : str, list of str, or callable, optional
        Selection of the bin configurations, as conditions on ``mid{i}`` (bin centers),
        ``edge{i}`` (bin edges, of shape (nbins, 2)) and ``nyq``. The default keeps strictly
        increasing shells, ``mid1 < mid2 < ... < midn``, on which the Gaussian disconnected
        part of the estimator vanishes identically, closed polygons, and configurations that
        the periodic grid does not alias (the sum of the upper edges below twice the Nyquist
        frequency). Pass e.g. ``['mid1 <= mid2', 'mid2 <= mid3', 'mid3 <= mid4']`` to include
        repeated shells; the disconnected terms are then part of the measurement.
    """

    edges: jax.Array = None
    nmodes1d: jax.Array = None
    edges1d: tuple = None
    xavg1d: tuple = None
    bins1d: tuple = None
    nmodes: jax.Array = None
    xavg: jax.Array = None
    _iedges: staticarray = None
    _uiedges: tuple = None
    _same_edges: bool = True
    mattrs: MeshAttrs = None
    basis: str = 'scoccimarro'
    batch_size: int = 1
    buffer_size: int = None
    ells: tuple = None
    ndim: int = 4

    def __init__(self, mattrs: MeshAttrs | BaseMeshField, edges: staticarray | dict | None=None, ells=0, ndim=4, basis='scoccimarro', batch_size=None, buffer_size=None, mask_edges=None):
        if not isinstance(mattrs, MeshAttrs):
            mattrs = mattrs.attrs
        kw = _make_edgesn(mattrs, edges, ells, ndim, basis=basis, batch_size=batch_size, buffer_size=buffer_size, mask_edges=mask_edges)
        self.__dict__.update(kw)

        # Number of closed n-gons with one leg in each shell
        def bin(axis, ibin):
            return mattrs.c2r(self.shell(axis, ibin).astype(mattrs.cdtype))

        def reduce(meshes):
            return prod(meshes).sum()

        nmodes = self.bin_reduce_meshs(bin, reduce, shared=self._same_edges) * self.mattrs.meshsize.prod(dtype=self.mattrs.rdtype)**(self.ndim - 1)
        nmodes = [nmodes] * len(self.ells)
        self.__dict__.update(nmodes=nmodes)

    def shell(self, axis, ibin):
        """Mask of the modes of 1d bin ``ibin`` on leg ``axis``."""
        return self.bins1d[axis].shell(ibin)

    def bin_reduce_meshs(self, bin, reduce, shared=None, nlast=None):
        """
        Reduce over mesh bins using provided binning and reduction functions.

        Parameters
        ----------
        bin : callable
            Function ``bin(leg, ibin)`` returning the shell-filtered mesh of 1d bin ``ibin`` on leg ``leg``. With ``nlast``,
            legs ``ndim - 1`` to ``ndim - 2 + nlast`` are the last legs, all binned on the last axis.
        reduce : callable
            Function to reduce the :math:`n` binned meshes: the first :math:`n - 1` and one last.
        shared : bool or list, optional
            Which legs share the same shell-filtered meshes (same input mesh and same edges):
            ``True`` for all of them, or a list of group labels, one per leg (the last legs included). Defaults to
            ``self._same_edges``, i.e. equal edges are taken to mean equal inputs.
        nlast : int, optional
            Number of last legs (e.g. one per multipole), each reduced with the same first :math:`n - 1` legs, whose
            shell-filtered meshes are computed once; ``None`` for one last leg.

        Returns
        -------
        result : array-like
            Reduced mesh values, one per configuration, of shape ``(nconf,)``, or ``(nconf, nlast)`` with ``nlast``.
        """
        ndim = self.ndim
        # the axis of the configurations on which each leg is binned: the last legs all on the last one
        axes = list(range(ndim - 1)) + [ndim - 1] * (1 if nlast is None else nlast)
        nlegs = len(axes)
        if shared is None:
            shared = self._same_edges
        if isinstance(shared, bool):
            shared = [0] * nlegs if shared else list(range(nlegs))
        shared = list(shared)
        assert len(shared) == nlegs, f'expected {nlegs} labels in shared, got {len(shared)}'

        if self.buffer_size is not None and self.buffer_size == 0:

            def f(ibin):
                first = [bin(leg, ibin[leg]) for leg in range(ndim - 1)]
                toret, previous = [], None
                for leg in range(ndim - 1, nlegs):
                    # one last leg at a time: through the barrier, it waits for the previous one (else XLA may run them all at once).
                    # Its outputs serve this leg only, so that the barriers do not chain (see mesh3._compute_sugiyama_correlation_S113)
                    (first_, ibin_), previous = jax.lax.optimization_barrier(((first, ibin), previous))
                    toret.append(reduce(first_ + [bin(leg, ibin_[ndim - 1])]))
                    previous = toret[-1]
                return toret[0] if nlast is None else jnp.stack(toret)

            return jax.lax.map(f, jnp.asarray(self._iedges), batch_size=self.batch_size)

        # Shell-filtered meshes, computed once per group of legs; those of the last legs not shared with the first ones, in turn
        groups = {}
        for leg, label in enumerate(shared):
            groups.setdefault(label, []).append(leg)
        iedges = np.asarray(self._iedges)
        uiedges = {label: np.unique(np.concatenate([np.asarray(self._uiedges[axes[leg]]) for leg in legs])) for label, legs in groups.items()}
        index = jnp.asarray(np.stack([np.searchsorted(uiedges[shared[leg]], iedges[:, axes[leg]]) for leg in range(nlegs)], axis=1))
        stacks = {label: jax.lax.map(partial(bin, groups[label][0]), jnp.asarray(uiedges[label]), batch_size=self.batch_size)
                  for label in dict.fromkeys(shared[:ndim - 1])}

        toret, previous = [], None
        for leg in range(ndim - 1, nlegs):
            label = shared[leg]
            if label in stacks:
                stack = stacks[label]
            else:
                # one last leg at a time, so that one buffer of them only is kept in memory; the barrier's outputs serve this leg only
                label_uiedges, previous = jax.lax.optimization_barrier((jnp.asarray(uiedges[label]), previous))
                stack = jax.lax.map(partial(bin, groups[label][0]), label_uiedges, batch_size=self.batch_size)

            def f_reduce(idx, stack=stack, leg=leg):
                meshes = [stacks[shared[axis]][idx[axis]] for axis in range(ndim - 1)] + [stack[idx[leg]]]
                return reduce(meshes)

            toret.append(jax.lax.map(f_reduce, index, batch_size=self.batch_size))
            previous = toret[-1]
        return toret[0] if nlast is None else jnp.stack(toret, axis=-1)

    def __call__(self, *meshes, remove_zero=False, shared=None):
        """
        Bin and reduce input meshes to compute the :math:`n`-point spectrum.

        Parameters
        ----------
        meshes : array-like or BaseMeshField
            Input (Fourier-space) meshes, one per leg. The last one may be a list of meshes (e.g. one per multipole),
            each binned with the same first :math:`n - 1`.
        remove_zero : bool, optional
            Whether to remove the zero mode.
        shared : bool or list, optional
            See :meth:`bin_reduce_meshs`: one label per leg, the last legs included. Defaults to grouping legs whose input
            arrays are the same object and whose edges are the same.

        Returns
        -------
        binned : array-like
            Binned values, of shape ``(nconf,)``, or ``(nconf, len(meshes[-1]))`` for a list of last meshes.
        """
        ndim = self.ndim
        assert len(meshes) == ndim, f'expected {ndim} meshes, got {len(meshes)}'
        nlast = len(meshes[-1]) if isinstance(meshes[-1], (tuple, list)) else None
        norm = self.mattrs.meshsize.prod(dtype=self.mattrs.rdtype)**(ndim - 1)

        def get_value(mesh):
            value = mesh.value if isinstance(mesh, BaseMeshField) else mesh
            if remove_zero:
                value = value.at[(0,) * value.ndim].set(0.)
            return value

        values = [get_value(mesh) for mesh in meshes[:-1]] + [get_value(mesh) for mesh in (meshes[-1] if nlast is not None else meshes[-1:])]

        if shared is None:
            shared, seen = [], []
            for leg, value in enumerate(values):
                key = (id(value), min(leg, ndim - 1) if not self._same_edges else 0)
                if key not in seen: seen.append(key)
                shared.append(seen.index(key))

        def bin(leg, ibin):
            return self.mattrs.c2r(values[leg] * self.shell(min(leg, ndim - 1), ibin))

        def reduce(meshes):
            return prod(meshes).sum()

        return self.bin_reduce_meshs(bin, reduce, shared=shared, nlast=nlast) * norm


def compute_meshn_spectrum(*meshes: RealMeshField | ComplexMeshField, bin: BinMeshNSpectrumPoles=None, los: str | np.ndarray='z'):
    r"""
    Compute the :math:`n`-point spectrum multipoles from mesh, :math:`n` set by ``bin.ndim``.

    Parameters
    ----------
    meshes : RealMeshField or ComplexMeshField
        Input meshes: one, or one per leg.
    bin : BinMeshNSpectrumPoles
        Binning operator.
    los : str or array-like, optional
        Global line of sight: 'x', 'y' or 'z', or a 3-vector. Only enters the multipoles
        :math:`\ell > 0`, as a Legendre weight on the last leg.

    Note
    ----
    jit is recommended when running for many realizations.
    Otherwise OOM may occur.

    Returns
    -------
    result : MeshNSpectrumPoles
    """
    ndim = bin.ndim
    meshes, fields = __format_meshes(*meshes, nmeshes=ndim)
    rdtype = meshes[0].real.dtype
    mattrs = meshes[0].attrs
    meshes = [mesh.clone(attrs=mattrs) for mesh in meshes]
    norm = mattrs.meshsize.prod(dtype=rdtype) / jnp.prod(mattrs.cellsize, dtype=rdtype)**(ndim - 1)

    los, vlos = _format_los(los, ndim=mattrs.ndim)
    if vlos is None:
        raise NotImplementedError('local line of sight is not supported by the n-point estimator')
    attrs = dict(los=vlos)
    ells = bin.ells

    def _2c(mesh):
        if not isinstance(mesh, ComplexMeshField):
            mesh = mesh.r2c()
        return mesh

    meshes = [_2c(mesh) for mesh in meshes]
    # Legs sharing the same field and the same edges share their shell-filtered meshes
    shared = [fields[axis] if bin._same_edges else axis for axis in range(ndim)]

    kvec = mattrs.kcoords(sparse=True)
    mu = None
    if any(ell != 0 for ell in ells):
        mu = sum(kk * ll for kk, ll in zip(kvec, vlos)) / jnp.sqrt(sum(kk**2 for kk in kvec)).at[(0,) * mattrs.ndim].set(1.)

    # one last leg per multipole: the field itself for ell = 0 (shared as the field is), weighted by the Legendre polynomial otherwise
    lasts, shared_lasts = [], []
    for ill, ell in enumerate(ells):
        if ell == 0:
            lasts.append(meshes[-1])
            shared_lasts.append(shared[-1])
        else:
            lasts.append(meshes[-1] * get_legendre(ell)(mu))
            shared_lasts.append(max(shared) + 1 + ill)
    # all multipoles in one binning pass, sharing the shell-filtered meshes of the first n - 1 legs
    binned = bin(*meshes[:-1], lasts, shared=shared[:-1] + shared_lasts)
    num = []
    for ill, ell in enumerate(ells):
        value = (2 * ell + 1) * binned[:, ill] / bin.nmodes[ill]
        num.append(value.real if ell % 2 == 0 else value.imag)

    spectrum = []
    for ill, ell in enumerate(ells):
        spectrum.append(MeshNSpectrumPole(k=bin.xavg, k_edges=bin.edges, nmodes=bin.nmodes[ill], num_raw=num[ill], norm=norm, attrs=attrs, basis=bin.basis, ell=ell))
    return MeshNSpectrumPoles(spectrum)


def _compute_meshn_spectrum_fixed(ndim):

    def compute(*meshes: RealMeshField | ComplexMeshField, bin: BinMeshNSpectrumPoles=None, los: str | np.ndarray='z'):
        assert bin.ndim == ndim, f'bin.ndim must be {ndim:d}, got {bin.ndim}'
        return compute_meshn_spectrum(*meshes, bin=bin, los=los)

    compute.__name__ = f'compute_mesh{ndim:d}_spectrum'
    compute.__doc__ = rf"""
    Compute the {ndim:d}-point spectrum multipoles from mesh. See :func:`compute_meshn_spectrum`.

    Parameters
    ----------
    meshes : RealMeshField or ComplexMeshField
        Input meshes: one, or one per leg.
    bin : BinMeshNSpectrumPoles
        Binning operator, with ``ndim={ndim:d}``.
    los : str or array-like, optional
        Global line of sight: 'x', 'y' or 'z', or a 3-vector.

    Returns
    -------
    result : MeshNSpectrumPoles
    """
    return compute


compute_mesh4_spectrum = _compute_meshn_spectrum_fixed(4)
compute_mesh5_spectrum = _compute_meshn_spectrum_fixed(5)
compute_mesh6_spectrum = _compute_meshn_spectrum_fixed(6)


def compute_boxn_normalization(*inputs: RealMeshField | ParticleField, bin: BinMeshNSpectrumPoles=None) -> jax.Array:
    """Compute normalization, assuming constant density, for the :math:`n`-point spectrum."""
    nmeshes = bin.ndim if bin is not None else None
    norm = compute_box_normalization(*__format_meshes(*inputs, nmeshes=nmeshes)[0])
    if bin is not None:
        return [norm] * len(bin.ells)
    return norm


def _fkp_parts(fkp):
    """``(data, randoms)`` of an :class:`FKPField`; a plain :class:`ParticleField` is its own randoms, with no data."""
    if isinstance(fkp, FKPField):
        return fkp.data, fkp.randoms
    return None, fkp


def _weighted_density_integral(fkp, powers, seed=0, cellsize=10., **kwargs):
    r"""Unbiased estimate of :math:`\int d^3x \, \bar{n}(x)^m w(x)^{\sum_i p_i}` with :math:`m` = ``len(powers)``.

    The randoms are split into :math:`m` disjoint subsets. Subset :math:`i` is painted with weights :math:`w^{p_i}` and scaled
    by its own :math:`\alpha_i = \sum_{\rm data} w / \sum_{R_i} w`, an estimate of :math:`\bar{n} w^{p_i}`. The product of
    the :math:`m` meshes then carries no self-coincidence (a random appears in one subset only), hence no shot-noise bias.
    """
    data, randoms = _fkp_parts(fkp)
    m = len(powers)
    subsets = list(split_particles(*([randoms] + [None] * (m - 1)), seed=seed, fields=[0] * m)) if m > 1 else [randoms]
    wdata = data.sum() if data is not None else randoms.sum()
    meshes, alpha = [], 1.
    for subset, power in zip(subsets, powers, strict=True):
        alpha *= wdata / subset.sum()
        meshes.append(subset.clone(weights=subset.weights**power) if power != 1 else subset)
    return alpha * compute_normalization(*meshes, cellsize=cellsize, **kwargs)


def compute_fkpn_normalization(fkp: FKPField | ParticleField, bin: BinMeshNSpectrumPoles=None, ndim: int=None, cellsize: float=10., split: int=0, **kwargs):
    r"""
    Survey normalization of the :math:`n`-point spectrum, :math:`I_n = \int d^3x \, \bar{n}(x)^n w(x)^n`.

    In the local (diagonal-window) approximation the FKP estimate of the :math:`n`-point spectrum, built from
    :math:`F = w (n_g - \alpha n_r)`, measures :math:`I_n P_n`; this is the :math:`n`-point generalisation of
    :func:`mesh3.compute_fkp3_normalization`, and like it is estimated from ``ndim`` disjoint random subsamples (seed
    ``split``), so that no random coincides with itself in the product of meshes.

    Parameters
    ----------
    fkp : FKPField or ParticleField
        FKP field (its randoms are split), or randoms alone (then normalized to their own weights).
    bin : BinMeshNSpectrumPoles, optional
        Binning operator: sets ``ndim`` and returns one factor per multipole.
    ndim : int, optional
        Number of legs, if ``bin`` is not given.
    cellsize : float, default=10.
        Cell size of the meshes the normalization is computed on.
    split : int, default=0
        Seed of the random splitting.

    Returns
    -------
    norm : float, list
    """
    ndim = bin.ndim if bin is not None else ndim
    norm = _weighted_density_integral(fkp, [1] * ndim, seed=split, cellsize=cellsize, **kwargs)
    if bin is not None:
        return [norm] * len(bin.ells)
    return norm


def compute_fkpn_coincidence(fkp: FKPField | ParticleField, ndim: int, cellsize: float=10., split: int=0, norm=None, **kwargs):
    r"""
    Amplitudes of the coincident-particle (discreteness) terms of the FKP :math:`n`-point spectrum.

    For any point process the connected :math:`n`-point of the weighted field is a sum over set partitions of the legs; a
    partition into :math:`m` blocks puts each block on one particle, contributing :math:`\bar{n} w^{b}` for a block of
    :math:`b` legs, so :math:`\bar{n}^m w^n` in total whatever the block sizes. In the local approximation the term is
    therefore

    .. math::
        A_m \, C_m(K_{B_1}, \ldots, K_{B_m}), \qquad A_m = \frac{\int d^3x \, \bar{n}^m w^n}{I_n},

    a function of the number of blocks :math:`m` alone (in a box, :math:`\bar{n}^{-(n - m)}`). It is not a product over
    blocks of a per-block weight, which only coincides with it in a box. The randoms of :math:`F = w (n_g - \alpha n_r)`
    add :math:`(-\alpha)^n \times` their own coincidences, all :math:`n` legs on one random: a factor
    :math:`1 + (-1)^n \alpha^{n - 1}` on :math:`A_1` (the usual :math:`1 + \alpha` at :math:`n = 2`), applied here.

    Each :math:`\int \bar{n}^m w^n` uses :math:`m` disjoint random subsets, one painted with :math:`w^{n - m + 1}` and the
    others with :math:`w`.

    Returns
    -------
    amplitudes : jax.Array
        Shape ``(ndim + 1,)``: ``amplitudes[m]`` for ``m = 1 .. ndim`` (``amplitudes[0] = 0``); ``amplitudes[ndim] = 1``.
    """
    if norm is None:
        norm = compute_fkpn_normalization(fkp, ndim=ndim, cellsize=cellsize, split=split, **kwargs)
    data, randoms = _fkp_parts(fkp)
    alpha = data.sum() / randoms.sum() if data is not None else 1.
    out = [0.]
    for m in range(1, ndim + 1):
        if m == ndim:
            out.append(1.)
            continue
        value = _weighted_density_integral(fkp, [ndim - m + 1] + [1] * (m - 1), seed=split, cellsize=cellsize, **kwargs) / norm
        if m == 1:
            value = value * (1. + (-1)**ndim * alpha**(ndim - 1))
        out.append(value)
    return jnp.array(out)

