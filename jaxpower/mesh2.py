import os
import numbers
import warnings
import operator
import functools
from functools import partial
from dataclasses import dataclass, field, asdict
from collections.abc import Callable
import itertools
from pathlib import Path

import numpy as np
import jax
from jax import random
from jax import numpy as jnp
from jax import shard_map
from jax.sharding import PartitionSpec as P

from . import resamplers
from .types import WindowMatrix, Mesh2SpectrumPole, Mesh2SpectrumPoles, Mesh2CorrelationPole, Mesh2CorrelationPoles, ObservableLeaf, ObservableTree
from .utils import get_legendre, get_spherical_jn, get_spherical_jn_tophat_integral, get_Ylm, real_gaunt, legendre_product, register_pytree_dataclass
from .mesh import (BaseMeshField, RealMeshField, ComplexMeshField, ParticleField, FKPField, staticarray, MeshAttrs, _get_hermitian_weights, _get_nyquist_mask,
                    BinMeshNorm, _is_same_spacing, default_sharding_mesh, __format_meshes, get_mesh_attrs, create_sharded_random, split_particles, compute_normalization, compute_box_normalization)


prod = functools.partial(functools.reduce, operator.mul)


def _make_edges2(kind, mattrs, edges, ells, mode_oversampling=0):
    # the binning of the norm of the modes (BinMeshNorm), one per shift of the mode oversampling
    shifts = list(itertools.product(*[jnp.arange(-mode_oversampling, mode_oversampling + 1)] * len(mattrs.meshsize))) if mode_oversampling else [None]
    bins = tuple(BinMeshNorm(mattrs, edges=edges, kind=kind, shift=shift) for shift in shifts)
    edges = bins[0].edges
    nmodes = sum(bin.nmodes for bin in bins)
    xavg = sum(bin.xavg * bin.nmodes for bin in bins) / nmodes
    if len(bins) > 1:  # else keep as an integer
        nmodes = nmodes / len(bins)
    edges = jnp.column_stack([edges[:-1], edges[1:]])
    ells = _format_ells(ells)
    return dict(edges=edges, nmodes=nmodes, xavg=xavg, bins=bins, ells=ells, mattrs=mattrs)


@partial(register_pytree_dataclass, meta_fields=['ells'])
@dataclass(init=False, frozen=True)
class BinMesh2SpectrumPoles(object):
    """
    Binning operator for mesh to power spectrum.

    Parameters
    ----------
    mattrs : MeshAttrs or BaseMeshField
        Mesh attributes.
    edges : array-like, dict, or None, optional
        ``edges`` may be:
        - a numpy array containing the :math:`k`-edges.
        - a dictionary, with keys 'min' (minimum :math:`k`, defaults to 0), 'max' (maximum :math:`k`, defaults to ``np.pi / (boxsize / meshsize)``),
            'step' (if not provided :func:`find_unique_edges` is used to find unique :math:`k` (norm) values between 'min' and 'max').
        - ``None``, defaults to empty dictionary.
    ells : int or tuple, optional
        Multipole orders.
    mode_oversampling : int, optional
        Oversampling factor for binning.
    """
    edges: jax.Array = None
    nmodes: jax.Array = None
    xavg: jax.Array = None
    bins: tuple = None
    ells: tuple = None
    mattrs: MeshAttrs = None

    def __init__(self, mattrs: MeshAttrs | BaseMeshField, edges: staticarray | dict | None=None, ells: int | tuple=0, mode_oversampling: int=0):
        if not isinstance(mattrs, MeshAttrs):
            mattrs = mattrs.attrs
        kw = _make_edges2('complex', mattrs, edges=edges, ells=ells, mode_oversampling=mode_oversampling)
        self.__dict__.update(kw)

    def sum(self, mesh, remove_zero=False):
        """
        Sum the mesh over the modes of each bin, counting the conjugate modes the rfft does not store; not divided
        by the number of modes.

        Parameters
        ----------
        mesh : array-like or BaseMeshField
            Input mesh.
        remove_zero : bool, optional
            Whether to remove the zero mode.

        Returns
        -------
        summed : array-like
        """
        value = mesh.value if isinstance(mesh, BaseMeshField) else mesh
        if remove_zero:
            value = value.at[(0,) * value.ndim].set(0.)
        return sum(bin.sum(value) for bin in self.bins) / len(self.bins)  # averaged over the shifts of the mode oversampling

    def __call__(self, mesh, remove_zero=False):
        """
        Bin the mesh to compute the power spectrum: the average over the modes of each bin.

        Parameters
        ----------
        mesh : array-like or BaseMeshField
            Input mesh.
        remove_zero : bool, optional
            Whether to remove the zero mode.

        Returns
        -------
        binned : array-like
        """
        return self.sum(mesh, remove_zero=remove_zero) / self.nmodes


@partial(register_pytree_dataclass, meta_fields=['ells', 'basis', 'batch_size', 'bin_average'])
@dataclass(init=False, frozen=True)
class BinMesh2CorrelationPoles(object):
    """
    Binning operator for mesh to correlation function.

    Parameters
    ----------
    mattrs : MeshAttrs or BaseMeshField
        Mesh attributes.
    edges : array-like, dict, or None, optional
        ``edges`` may be:
        - a numpy array containing the :math:`s`-edges.
        - a dictionary, with keys 'min' (minimum :math:`s`, defaults to 0), 'max' (maximum :math:`s`, defaults to ``(boxsize / 2)``),
            'step' (if not provided :func:`find_unique_edges` is used to find unique :math:`s` (norm) values between 'min' and 'max').
        - ``None``, defaults to empty dictionary.
    ells : int or tuple, optional
        Multipole orders.
    mode_oversampling : int, optional
        Oversampling factor for binning.
    basis : str, optional
        With ``'bessel'``, the Fourier-space mesh is projected onto j_ell(k s) at each s.
        Else, the correlation function is averaged over the separations of the mesh in each bin.
    bin_average : bool, default=False
        In the Bessel basis, whether to average j_ell(k s) over each bin, as the other basis does, rather than take it at the mean
        separation ``xavg``. Available up to ``ell = 8``.
    """
    edges: jax.Array = None
    nmodes: jax.Array = None
    xavg: jax.Array = None
    bins: tuple = None
    ells: tuple = None
    basis: str = None
    batch_size: int = None
    klimit: tuple = None
    mattrs: MeshAttrs = None
    kbin: BinMeshNorm = None
    bin_average: bool = False

    def __init__(self, mattrs: MeshAttrs | BaseMeshField, edges: staticarray | dict | None=None, ells: int | tuple=0, mode_oversampling: int=0, basis=None, klimit=None, batch_size: int=None,
                 bin_average: bool=False):
        if not isinstance(mattrs, MeshAttrs):
            mattrs = mattrs.attrs
        kw = _make_edges2('real', mattrs, edges=edges, ells=ells, mode_oversampling=mode_oversampling)
        if isinstance(klimit, bool) and klimit: klimit = (0, mattrs.knyq.min())
        kbin = None
        if basis == 'bessel' and _is_same_spacing(mattrs, 'complex'):
            # one bin per distinct |k|, all of them (to the corner of the Fourier box), from the table of i^2 + j^2 + k^2: j_ell(k s) is the
            # same over each bin, so the projection is the sum of the mesh per bin, then over the bins. Not with different spacings: the
            # distinct norms are then grouped within half the smallest spacing (_find_unique_edges), and j_ell(k s) varies within a group
            kbin = BinMeshNorm(mattrs, edges={'max': np.inf}, kind='complex')
        kw.update(basis=basis, batch_size=batch_size, klimit=klimit, kbin=kbin, bin_average=bin_average)
        self.__dict__.update(kw)

    def __call__(self, mesh, ell=0, remove_zero=False):
        r"""
        Bin the mesh to compute the correlation function.

        Parameters
        ----------
        mesh : array-like or BaseMeshField
            Input mesh.
        ell : int, default=0
            Multipole order; in the Bessel basis, the mesh is summed with :math:`i^\ell j_\ell(k s)`, so that the real part of the result
            is the multipole of the correlation function, odd ones included (the power spectrum multipole :math:`P_\ell` being
            :math:`(-i)^\ell 4 \pi \int ds\, s^2 j_\ell(k s) \xi_\ell(s)`).
        remove_zero : bool, optional
            Whether to remove the zero mode.

        Returns
        -------
        binned : array-like
        """
        value = mesh.value if isinstance(mesh, BaseMeshField) else mesh
        if self.basis == 'bessel':
            if remove_zero:
                value = value.at[(0,) * value.ndim].set(0.)
            # i^ell = (-1)^(ell // 2) times i for odd ell
            norm = (-1)**(ell // 2) * (1j if ell % 2 else 1.) / self.mattrs.meshsize.prod(dtype=self.mattrs.rdtype)
            if self.kbin is not None:
                value = self.kbin.sum(value)
                knorm = self.kbin.xavg
                wmodes = None
            else:
                knorm = jnp.sqrt(sum(kk**2 for kk in self.mattrs.kcoords(sparse=True)))
                wmodes = _get_hermitian_weights(self.mattrs) if self.mattrs.is_hermitian else None  # the missing conjugate modes
            if self.klimit is not None: value = value * ((knorm >= self.klimit[0]) & (knorm < self.klimit[1]))
            if wmodes is not None: value = value * wmodes

            def bin(ibin):
                if self.bin_average: jn = get_spherical_jn_tophat_integral(ell, norm=True)(knorm, self.edges[ibin])[..., 0]
                else: jn = get_spherical_jn(ell)(knorm * self.xavg[ibin])
                return norm * jnp.sum(value * jn)

            return jax.lax.map(bin, jnp.arange(len(self.xavg)), batch_size=self.batch_size)
        else:
            if remove_zero:
                value = value.at[(0,) * value.ndim].set(0.)
            return sum(bin.sum(value) for bin in self.bins) / len(self.bins) / self.nmodes


def _get_los_vector(los: str | np.ndarray, ndim=3):
    """Return the line-of-sight vector."""
    vlos = None
    if isinstance(los, str):
        vlos = [0.] * ndim
        vlos['xyz'.index(los)] = 1.
    else:
        vlos = los
    return staticarray(vlos)


_format_meshes = partial(__format_meshes, nmeshes=2)


def _format_ells(ells):
    if np.ndim(ells) == 0: ells = (ells,)
    ells = tuple(sorted(ells))
    return ells


def _format_los(los, ndim=3):
    vlos, swap = None, False
    if isinstance(los, str) and los in ['firstpoint', 'local', 'endpoint']:
        if los == 'local': los = 'firstpoint'
        swap = los == 'endpoint'
    else:
        vlos = _get_los_vector(los, ndim=ndim)
    return los, vlos, swap


def compute_mesh2(*meshes: RealMeshField | ComplexMeshField, bin: BinMesh2SpectrumPoles | BinMesh2CorrelationPoles=None, los: str | np.ndarray='z'):
    """
    Dispatch to :func:`compute_mesh2_spectrum` or :func:`compute_mesh2_correlation`
    depending on type of input ``bin``.

    Parameters
    ----------
    meshes : RealMeshField or ComplexMeshField
        Input meshes.
    bin : BinMesh2SpectrumPoles or BinMesh2CorrelationPoles
        Binning operator.
    los : str or array-like, optional
        Line-of-sight specification.
        If ``los`` is 'firstpoint' or 'local' (resp. 'endpoint'), use local (varying) first point (resp. end point) line-of-sight.
        Else, may be 'x', 'y' or 'z', for one of the Cartesian axes.
        Else, a 3-vector.

    Returns
    -------
    result : Mesh2SpectrumPoles or Mesh2CorrelationPoles
    """
    if isinstance(bin, BinMesh2SpectrumPoles):
        return compute_mesh2_spectrum(*meshes, bin=bin, los=los)
    elif isinstance(bin, BinMesh2CorrelationPoles):
        return compute_mesh2_correlation(*meshes, bin=bin, los=los)
    raise ValueError(f'bin must be either BinMesh2SpectrumPoles or BinMesh2CorrelationPoles, not {type(bin)}')


def _compute_mesh2_poles(meshes, fields, bin, vlos=None, swap=False):
    r"""
    Compute the multipoles of two meshes, binned with ``bin``, before normalization.

    The power spectrum and the correlation function in the Bessel basis are binned in Fourier space,
    the correlation function in the real basis on the separation grid.

    Parameters
    ----------
    meshes : list
        The two meshes (real or complex fields).
    fields : tuple
        Field identifiers of the meshes.
    bin : BinMesh2SpectrumPoles, BinMesh2CorrelationPoles
        Binning operator.
    vlos : array-like, default=None
        Global line of sight, or ``None`` for the local one.
    swap : bool, default=False
        Whether the local line of sight is that of the second mesh (end point).

    Returns
    -------
    num : list
        For each multipole, :math:`(2\ell + 1) L_\ell(\hat{k} \cdot \hat{\eta}) \delta_1^\ast(k) \delta_2(k)` binned, with :math:`\hat{\eta}`
        the global line of sight, or for the local one :math:`4\pi \sum_m Y_{\ell m}(\hat{k}) \mathrm{FFT}[\delta_1 Y_{\ell m}]^\ast(k) \delta_2(k)`;
        in the real basis, :math:`(2\ell + 1) L_\ell(\hat{s} \cdot \hat{\eta}) \mathrm{IFFT}[\delta_1^\ast \delta_2](s)`, or for the local line of sight
        :math:`4\pi \sum_m Y_{\ell m}(\hat{s}) \mathrm{IFFT}[\mathrm{FFT}[\delta_1 Y_{\ell m}]^\ast \delta_2](s)`.
    """
    mattrs = meshes[0].attrs
    ells = bin.ells
    nonzeroells = [ell for ell in ells if ell != 0]
    is_correlation = isinstance(bin, BinMesh2CorrelationPoles)
    configuration = is_correlation and bin.basis != 'bessel'

    def _2r(mesh):
        if not isinstance(mesh, RealMeshField):
            mesh = mesh.c2r()
        return mesh

    def _2c(mesh):
        if not isinstance(mesh, ComplexMeshField):
            mesh = mesh.r2c()
        return mesh

    def binned(mesh, ell, remove_zero=False):
        # the correlation function bins each multipole with its own kernel
        if is_correlation:
            return bin(mesh, ell=ell, remove_zero=remove_zero)
        return bin(mesh, remove_zero=remove_zero)

    num = []
    if vlos is None:  # local, varying line-of-sight
        if swap: meshes = meshes[::-1]
        rmesh1 = meshes[0]
        A0 = _2c(rmesh1 if fields[1] == fields[0] else meshes[1])
        del meshes

        if 0 in ells:
            if fields[1] == fields[0]:
                Aell = A0.clone(value=A0.real**2 + A0.imag**2)  # saves a bit of memory
            else:
                Aell = _2c(rmesh1).conj() * A0
            if configuration: Aell = Aell.c2r()
            num.append(binned(Aell, 0))
            del Aell

        if nonzeroells:
            rmesh1 = _2r(rmesh1)
            # The real-space grid
            xvec = mattrs.rcoords(sparse=True)
            # The separation grid (real basis) or the Fourier-space grid
            vec = mattrs.rcoords(kind='separation', sparse=True) if configuration else mattrs.kcoords(sparse=True)

            @partial(jax.checkpoint, static_argnums=0)
            def f(Ylm, carry, im):
                transform = _2c(rmesh1 * jax.lax.switch(im, Ylm, *xvec))
                # in the real basis, the product with the second mesh is transformed back before Y_lm(s) multiplies it
                if configuration: transform = _2r(transform.conj() * A0)
                carry += transform * jax.lax.switch(im, Ylm, *vec)
                return carry, im

            init = rmesh1 if configuration else A0
            init = init.clone(value=jnp.zeros_like(init.value))
            for ell in nonzeroells:
                Ylms = [get_Ylm(ell, m, reduced=False, real=True) for m in range(-ell, ell + 1)]
                Aell = jax.lax.scan(partial(f, Ylms), init=init, xs=np.arange(len(Ylms)))[0]
                if not configuration: Aell = Aell.conj() * A0
                num.append(4. * jnp.pi * binned(Aell, ell, remove_zero=True))
                # The next multipole's accumulator is this one times zero (not folded by XLA, NaN semantics): a data dependency, so that
                # it is allocated, in place, after this one is binned. Independent zero initialisations are fused by XLA into one
                # multi-output broadcast at the start of the program, keeping every multipole's mesh-sized accumulator alive at once
                # (2 real meshes per multipole with complex FFTs: 22 real meshes for ells 0-16, 14 for 0-8)
                init = Aell * 0.
                del Aell

        # End point: the meshes were swapped, which reverses the separation (s -> -s), hence the sign of the odd multipoles
        if swap: num = [(-1)**ell * value for ell, value in zip(ells, num)]

    else:  # fixed line-of-sight
        cmeshes = [_2c(mesh) for mesh in meshes[:1 if fields[1] == fields[0] else 2]]
        del meshes
        if fields[1] == fields[0]:
            Aell = cmeshes[0].clone(value=cmeshes[0].real**2 + cmeshes[0].imag**2)  # saves a bit of memory
        else:
            Aell = cmeshes[0].conj() * cmeshes[1]
        del cmeshes
        if configuration: Aell = Aell.c2r()

        if 0 in ells:
            num.append(binned(Aell, 0))

        if nonzeroells:
            # The separation grid (real basis) or the Fourier-space grid
            vec = mattrs.rcoords(kind='separation', sparse=True) if configuration else mattrs.kcoords(sparse=True)
            mu = sum(vv * ll for vv, ll in zip(vec, vlos)) / jnp.sqrt(sum(vv**2 for vv in vec)).at[(0,) * mattrs.ndim].set(1.)
            for ell in nonzeroells:  # TODO: jax.lax.scan
                num.append((2 * ell + 1) * binned(Aell * get_legendre(ell)(mu), ell, remove_zero=True))

    return num


def compute_mesh2_spectrum(*meshes: RealMeshField | ComplexMeshField, bin: BinMesh2SpectrumPoles=None, los: str | np.ndarray='z') -> Mesh2SpectrumPoles:
    r"""
    Compute the power spectrum multipoles from mesh.

    Parameters
    ----------
    meshs : RealMeshField or ComplexMeshField
        Input mesh(es).
    bin : BinMesh2SpectrumPoles
        Binning operator.
        If ``None``, monopole in linear bins of width the fundamental wavenumber, up to the Nyquist wavenumber;
        this needs concrete mesh attributes, so build ``bin`` outside of :func:`jax.jit`.
    los : str or array-like, optional
        Line-of-sight specification.
        If ``los`` is 'firstpoint' or 'local' (resp. 'endpoint'), use local (varying) first point (resp. end point) line-of-sight.
        Else, may be 'x', 'y' or 'z', for one of the Cartesian axes.
        Else, a 3-vector.

    Returns
    -------
    result : Mesh2SpectrumPoles
    """
    meshes, fields = _format_meshes(*meshes)
    rdtype = meshes[0].real.dtype
    mattrs = meshes[0].attrs
    if bin is None:
        bin = BinMesh2SpectrumPoles(mattrs, edges={'step': mattrs.kfun.min()}, ells=0)
    norm = mattrs.meshsize.prod(dtype=rdtype) / mattrs.cellsize.prod() * jnp.ones_like(bin.xavg)

    los, vlos, swap = _format_los(los, ndim=mattrs.ndim)
    attrs = dict(los=vlos if vlos is not None else los)
    num = _compute_mesh2_poles(meshes, fields, bin, vlos=vlos, swap=swap)
    del meshes
    # The odd multipoles are the imaginary part
    num = [num.real if ell % 2 == 0 else num.imag for ell, num in zip(bin.ells, num)]
    spectrum = []
    for ill, ell in enumerate(bin.ells):
        spectrum.append(Mesh2SpectrumPole(k=bin.xavg, k_edges=bin.edges, nmodes=bin.nmodes, num_raw=num[ill], num_shotnoise=jnp.zeros_like(num[ill]), norm=norm,
                                          volume=mattrs.kfun.prod() * bin.nmodes, ell=ell, attrs=attrs))
    return Mesh2SpectrumPoles(spectrum)


def compute_mesh2_correlation(*meshes: RealMeshField | ComplexMeshField, bin: BinMesh2CorrelationPoles=None, los: str | np.ndarray='z') -> Mesh2CorrelationPoles:
    """
    Compute the correlation function multipoles from mesh.

    Parameters
    ----------
    meshs : RealMeshField or ComplexMeshField
        Input meshes.
    bin : BinMesh2CorrelationPoles
        Binning operator.
        If ``None``, monopole in linear bins of width the cell size, up to half the box size;
        this needs concrete mesh attributes, so build ``bin`` outside of :func:`jax.jit`.
    los : str or array-like, optional
        Line-of-sight specification.
        If ``los`` is 'firstpoint' or 'local' (resp. 'endpoint'), use local (varying) first point (resp. end point) line-of-sight.
        Else, may be 'x', 'y' or 'z', for one of the Cartesian axes.
        Else, a 3-vector.

    Returns
    -------
    result : Mesh2CorrelationPoles
    """
    meshes, fields = _format_meshes(*meshes)
    rdtype = meshes[0].real.dtype
    mattrs = meshes[0].attrs
    if bin is None:
        bin = BinMesh2CorrelationPoles(mattrs, edges={'step': mattrs.cellsize.min()}, ells=0)
    norm = mattrs.meshsize.prod(dtype=rdtype) / mattrs.cellsize.prod() * jnp.ones_like(bin.xavg)

    los, vlos, swap = _format_los(los, ndim=mattrs.ndim)
    attrs = dict(los=vlos if vlos is not None else los)
    num = _compute_mesh2_poles(meshes, fields, bin, vlos=vlos, swap=swap)
    del meshes
    correlation = []
    for ill, ell in enumerate(bin.ells):
        correlation.append(Mesh2CorrelationPole(s=bin.xavg, s_edges=bin.edges, nmodes=bin.nmodes, num_raw=num[ill].real / mattrs.cellsize.prod(), norm=norm,
                                                volume=mattrs.cellsize.prod() * bin.nmodes, ell=ell, attrs=attrs))
    return Mesh2CorrelationPoles(correlation)


def compute_box2_normalization(*inputs: RealMeshField | ParticleField, bin: BinMesh2SpectrumPoles | BinMesh2CorrelationPoles=None) -> jax.Array:
    """Compute normalization, assuming constant density, for the power spectrum."""
    norm = compute_box_normalization(*_format_meshes(*inputs)[0])
    if bin is not None:
        return [norm] * len(bin.ells)
    return norm


def compute_fkp2_normalization(*fkps: FKPField, bin: BinMesh2SpectrumPoles | BinMesh2CorrelationPoles=None, cellsize: float=10., split=None, fields: tuple=None, **kwargs):
    """
    Compute the FKP normalization for the power spectrum.

    Parameters
    ----------
    fkps : FKPField or ParticleField
        FKP fields.
    bin : BinMesh2SpectrumPoles or BinMesh2CorrelationPoles, optional
        Binning operator. Only used to return a list of normalization factors for each multipole.
    cellsize : float, optional
        Cell size.
    fields : tuple, list, optional
        Field identifiers; pass e.g. [0, 0] if two fields sharing the same positions are given as input.
        Disjoint random subsamples will be selected, if ``split`` is provided.
    fields : tuple, default=None
        Field identifiers; pass e.g. [0, 0, 1] if the first two fields share the same positions;
        disjoint random subsamples will be selected with ``split``.
    kwargs : dict
        Optional arguments for :func:`compute_normalization`.

    Returns
    -------
    norm : float, list
    """
    kwargs.update(cellsize=cellsize)

    if split is not None:

        def get_randoms(fkp):
            return fkp.randoms if isinstance(fkp, FKPField) else fkp

        fkps, fields = _format_meshes(*fkps, fields=fields)
        alpha = prod(map(lambda fkp: fkp.data.sum() / fkp.randoms.sum() if isinstance(fkp, FKPField) else 1., fkps))
        randoms = list(split_particles(*[get_randoms(fkp) for fkp in fkps], seed=split, fields=fields))
        alpha *= prod(get_randoms(fkp).sum() / randoms.sum() for fkp, randoms in zip(fkps, randoms, strict=True))
        norm = alpha * compute_normalization(*randoms, **kwargs)
    else:
        # This is the pypower normalization
        fkps, fields = _format_meshes(*fkps)  # fields not provided on purpose
        if fields[1] == fields[0]:
            fkp = fkps[0]
            randoms = [fkp.data, fkp.randoms]  # cross to remove common noise
            #mask = random.uniform(random.key(42), shape=fkp.randoms.size) < 0.5
            #randoms = [fkp.randoms[mask], fkp.randoms[~mask]]
            #randoms = [fkp.randoms[:fkp.randoms.size // 2], fkp.randoms[fkp.randoms.size // 2:]]
            alpha = fkp.data.sum() / fkp.randoms.sum()
            norm = alpha * compute_normalization(*randoms, **kwargs)
        else:
            randoms = [fkps[0].data, fkps[1].randoms]  # cross to remove common noise
            alpha2 = fkps[1].data.sum() / fkps[1].randoms.sum()
            norm = alpha2 * compute_normalization(*randoms, **kwargs)
            randoms = [fkps[1].data, fkps[0].randoms]
            alpha2 = fkps[0].data.sum() / fkps[0].randoms.sum()
            norm += alpha2 * compute_normalization(*randoms, **kwargs)
            norm = norm / 2
    if bin is not None:
        return [norm] * len(bin.ells)
    return norm


def compute_fkp2_shotnoise(*fkps: FKPField | ParticleField, bin: BinMesh2SpectrumPoles | BinMesh2CorrelationPoles=None, fields: tuple=None,
                           los: str | np.ndarray='z', resampler: str=None, interlacing: int=0, compensate: bool=False):
    r"""
    Compute the FKP shot noise for the power spectrum and correlation function.

    Without ``bin``, the sum of the products of the weights. With ``bin``, the shot noise of the estimator, for each multipole: the sum of the
    products of the weights times the power spectrum of one particle painted as the measured meshes (``resampler``, ``interlacing``,
    ``compensate``), averaged over its position within the cell, without the zero mode, binned as
    :func:`compute_mesh2_spectrum` or :func:`compute_mesh2_correlation` bins the measured power spectrum (with ``bin.klimit`` and the
    line of sight ``los``). The line of sight is taken constant over the painting kernel. Without ``resampler``, the painting is ideal
    (the particle power is 1 at all nonzero wavevectors), and the power spectrum gets the sum of the products of the weights, in the monopole only.

    Parameters
    ----------
    fkps : FKPField or ParticleField
        FKP or particle fields.
    bin : BinMesh2SpectrumPoles or BinMesh2CorrelationPoles, optional
        Binning operator. Only used to return a list of shotnoise estimates for each multipole.
    fields : tuple, list, optional
        Field identifiers; pass e.g. [0, 0] if two fields sharing the same positions are given as input.
    los : str or array-like, default='z'
        The line of sight given to :func:`compute_mesh2_spectrum` or :func:`compute_mesh2_correlation`.
    resampler : str, default=None
        The resampler of the measured meshes, one of ['ngp', 'cic', 'tsc', 'pcs']; ``None`` for an ideal painting.
    interlacing : int, default=0
        The order of interlacing of the measured meshes (no interlacing if 0 or 1).
    compensate : bool, default=False
        Whether the measured meshes are compensated.

    Returns
    -------
    shotnoise : float, list
    """
    fkps, fields = _format_meshes(*fkps, fields=fields)

    def get_particles(fkp):
        if isinstance(fkp, FKPField):
            return fkp.particles
        return fkp

    shotnoise = 0.
    if fields[1] == fields[0]:  # same positions
        particles = [get_particles(fkp) for fkp in fkps]
        weights = particles[0].weights * particles[1].weights
        shotnoise = jnp.sum(weights)
    if bin is None:
        return shotnoise
    if fields[1] != fields[0]:
        return [jnp.zeros_like(bin.xavg) for ell in bin.ells]
    is_correlation = isinstance(bin, BinMesh2CorrelationPoles)
    if resampler is None and not is_correlation:
        return [shotnoise * (ell == 0) * jnp.ones_like(bin.xavg) for ell in bin.ells]
    mattrs = bin.mattrs
    if resampler is None:
        painted_shotnoise = mattrs.create(kind='complex', fill=1.)
        painted_shotnoise = painted_shotnoise.clone(value=painted_shotnoise.value.at[(0,) * mattrs.ndim].set(0.))
    else:
        # This is the power spectrum of one painted particle, averaged over its position within the cell. The autocorrelation of the kernel of the
        # resampler, the B-spline of order p, is the B-spline of order 2 p, so this is the transform of a particle at the origin painted with
        # the B-spline of order 2 p and the same interlacing. Without interlacing, it is the aliasing sum of Jing (2005)
        resampler = resamplers.get_resampler(resampler)
        if not resamplers._is_builtin(resampler):
            raise NotImplementedError('the painted shot noise is computed in closed form for the resamplers ngp, cic, tsc and pcs only')
        order = 2 * resampler.order

        def node_weight(separation, order):
            # The weight that painting gives to a node at this separation from the particle, in cell units, along one axis, is the centered
            # B-spline of this order (recursion of Cox and de Boor). resamplers._resampler_kernels_1d stops at order 4
            if order == 1: return ((separation >= -0.5) & (separation < 0.5)).astype(separation.dtype)
            return ((order / 2. + separation) * node_weight(separation + 0.5, order - 1)
                    + (order / 2. - separation) * node_weight(separation - 0.5, order - 1)) / (order - 1)

        # As in ParticleField.paint, the particle is painted on each interlaced mesh at this shift, shifted back by a phase in Fourier space,
        # and the meshes are averaged. The weights are the same along all axes
        interlacing = max(interlacing, 1)
        shifts = np.arange(interlacing) / interlacing
        nodes = jnp.arange(-resampler.order - 2, resampler.order + 3, dtype=mattrs.rdtype)  # these cover the support of the kernel
        node_weights = node_weight(nodes - jnp.asarray(shifts[:, None], dtype=mattrs.rdtype), order)  # (nshifts, nnodes)

        def fn(value, kcirc):
            for shift, weight in zip(shifts, node_weights):
                term = jnp.exp(1j * shift * sum(kcirc)) / interlacing
                for kaxis in kcirc: term = term * jnp.sum(weight * jnp.exp(-1j * kaxis[..., None] * nodes), axis=-1)
                value = value + term.astype(value.dtype)
            return value

        painted_shotnoise = mattrs.create(kind='complex', fill=0.).apply(fn, kind='circular', sparse=True)
        if interlacing > 1: painted_shotnoise = painted_shotnoise.clone(value=jnp.where(_get_nyquist_mask(mattrs), painted_shotnoise.value, 0.))
        if compensate: painted_shotnoise = painted_shotnoise.apply(resampler.compensate).apply(resampler.compensate)
        # It is real up to rounding, as the shifts r and interlacing - r give conjugate terms
        painted_shotnoise = painted_shotnoise.clone(value=painted_shotnoise.value.real.at[(0,) * mattrs.ndim].set(0.).astype(painted_shotnoise.value.dtype))
    if is_correlation and bin.basis != 'bessel':
        painted_shotnoise = painted_shotnoise.c2r()
        vec = mattrs.rcoords(kind='separation', sparse=True)
    else:
        vec = mattrs.kcoords(sparse=True)

    def binned(mesh, ell, remove_zero=False):
        # the correlation function bins each multipole with its own kernel
        if is_correlation:
            return bin(mesh, ell=ell, remove_zero=remove_zero)
        return bin(mesh, remove_zero=remove_zero)

    vlos = _format_los(los, ndim=mattrs.ndim)[1]
    num = []
    for ell in bin.ells:
        if ell == 0:
            num.append(shotnoise * binned(painted_shotnoise, ell))
        elif vlos is None:
            # Local line of sight: each particle contributes Y_ellm(x) Y_ellm(k or s), summed over m
            value = 0.
            for m in range(-ell, ell + 1):
                Ylm = get_Ylm(ell, m, reduced=False, real=True)
                value += jnp.sum(weights * Ylm(*particles[0].positions.T)) * Ylm(*vec)
            num.append(4. * jnp.pi * binned(painted_shotnoise * value, ell, remove_zero=True))
        else:
            mu = sum(vv * ll for vv, ll in zip(vec, vlos)) / jnp.sqrt(sum(vv**2 for vv in vec)).at[(0,) * mattrs.ndim].set(1.)
            num.append(shotnoise * (2 * ell + 1) * binned(painted_shotnoise * get_legendre(ell)(mu), ell, remove_zero=True))
    if is_correlation:  # as compute_mesh2_correlation's num_raw
        return [value.real / mattrs.cellsize.prod() for value in num]
    # as compute_mesh2_spectrum's num_raw: the odd multipoles are the imaginary part, zero here
    return [value.real if ell % 2 == 0 else value.imag for ell, value in zip(bin.ells, num)]


@functools.lru_cache(maxsize=None)
def _get_smooth2_local_window_coeffs(ells: tuple, legs: tuple=((0, 0), (0, 2), (2, 0), (2, 2))):
    r"""
    Angular coefficients of the smooth window with the local theory line of sight (:func:`compute_mesh2_correlation_window`,
    :func:`compute_smooth2_spectrum_window` with ``ellsin=(ellsin, 'local')``).

    For the output multipole :math:`\ell` (first-point line of sight), the theory legs :math:`(\ell_1, \ell_2)` and the order :math:`p`
    of their product :math:`\mathcal{L}_{\ell_1} \mathcal{L}_{\ell_2} = \sum_p`, the window kernel is

    .. math::

        q_{\ell \ell_1 \ell_2 p}(s) = 4 \pi \sum_{m m_1 m_2 m_p} G(p m_p; \ell_1 m_1; \ell_2 m_2)
        \langle Y_{\ell m}(\hat{s}) Y_{p m_p}(\hat{s}) (W Y_{\ell m} Y_{\ell_1 m_1} \star W Y_{\ell_2 m_2})(\mathbf{s}) \rangle_s,

    with :math:`G` the real Gaunt coefficients (:func:`utils.real_gaunt`) and :math:`\langle \rangle_s` the average over the shell :math:`s`. Expanding
    :math:`Y_{\ell m} Y_{\ell_1 m_1} = \sum_{j \mu}` (first leg) and :math:`Y_{\ell m} Y_{p m_p} = \sum_{J M}` (separation), the kernel is a
    sum over blocks :math:`(j, \ell_2, J)`. Each block is a rotational scalar, the Gaunt tensor :math:`G(j \mu; \ell_2 m_2; J M)` (three angular
    momenta couple to a scalar in one way only), so that

    .. math::

        q_{\ell \ell_1 \ell_2 p}(s) = 4 \pi \sum_{j J} \lambda \sum_{\mu m_2 M} S[\mu, m_2, M] \langle Y_{J M}(\hat{s}) (W Y_{j \mu} \star W Y_{\ell_2 m_2})(\mathbf{s}) \rangle_s,
        \quad S = G(j \mu; \ell_2 m_2; J M) / |g_{j \ell_2 J}|,

        \lambda = g_{p \ell_1 \ell_2}\, g_{j \ell \ell_1}\, g_{J \ell p}\, \frac{|g_{j \ell_2 J}|}{g_{j \ell_2 J}}
        \begin{Bmatrix} \ell_1 & \ell_2 & p \\ J & \ell & j \end{Bmatrix},
        \quad g_{a b c} = \sqrt{\frac{(2a + 1)(2b + 1)(2c + 1)}{4 \pi}} \begin{pmatrix} a & b & c \\ 0 & 0 & 0 \end{pmatrix},

    the sum over the projections of four Gaunt coefficients giving the 6j symbol (all orders even here, so no phase); :math:`|g_{j \ell_2 J}|`
    is the norm of the Gaunt tensor.

    Returns
    -------
    couplings : dict
        ``{(j, ell2, J): S}``, ``S`` of shape ``(2 j + 1, 2 ell2 + 1, 2 J + 1)``, unit norm.
    factors : dict
        ``{(ell, ell1, ell2, p): {(j, ell2, J): factor}}``: :math:`q_{\ell \ell_1 \ell_2 p} = 4 \pi \sum` factor x block.
    """
    from .utils import wigner_3j, _wigner_6j

    def amplitude(a, b, c):
        return np.sqrt((2 * a + 1) * (2 * b + 1) * (2 * c + 1) / (4. * np.pi)) * wigner_3j(a, b, c, 0, 0, 0)

    couplings, factors = {}, {}
    for ell, (ell1, ell2) in itertools.product(ells, legs):
        for p in range(abs(ell1 - ell2), ell1 + ell2 + 1, 2):
            blocks = {}
            for j, J in itertools.product(range(abs(ell - ell1), ell + ell1 + 1, 2), range(abs(ell - p), ell + p + 1, 2)):
                norm = amplitude(j, ell2, J)
                if abs(norm) < 1e-12: continue  # (j, ell2, J) not a triangle
                factor = amplitude(p, ell1, ell2) * amplitude(j, ell, ell1) * amplitude(J, ell, p) * np.sign(norm) * _wigner_6j(ell1, ell2, p, J, ell, j)
                if abs(factor) < 1e-12: continue
                blocks[j, ell2, J] = float(factor)
                if (j, ell2, J) not in couplings:
                    couplings[j, ell2, J] = np.array([[[real_gaunt((j, mu), (ell2, m2), (J, M)) for M in range(-J, J + 1)]
                                                       for m2 in range(-ell2, ell2 + 1)] for mu in range(-j, j + 1)]) / abs(norm)
            if blocks: factors[ell, ell1, ell2, p] = blocks
    return couplings, factors


def compute_mesh2_correlation_window(*meshes: RealMeshField | ComplexMeshField, bin: BinMesh2CorrelationPoles=None, ells: tuple=(0, 2, 4),
                                     ellsin: tuple=(0, 2, 4), los: str | np.ndarray='firstpoint') -> Mesh2CorrelationPoles:
    r"""
    Window function of the smooth power spectrum window matrix (:func:`compute_smooth2_spectrum_window`): the configuration-space
    multipoles of the correlation of the selection functions that the window of the output multipoles ``ells`` needs for the theory ``ellsin``.

    - Global line of sight (``los`` an axis or a vector), or a varying one with the theory along the first point (``ellsin`` the theory
      multipoles): the multipoles :math:`Q_q(s)` of :func:`compute_mesh2_correlation` that :func:`get_smooth2_window_bin_attrs` lists.
    - Varying line of sight with the local theory line of sight, ``ellsin=(ellsin, 'local')``: the theory
      :math:`\sum_{\ell_1, \ell_2 \in \{0, 2\}} A_{\ell_1 \ell_2}(k) \mathcal{L}_{\ell_1}(\hat{k} \cdot \hat{x}_1) \mathcal{L}_{\ell_2}(\hat{k} \cdot \hat{x}_2)`
      (each galaxy along its own line of sight, as the exact window :func:`compute_mesh2_spectrum_window` with ``ellsin=(ellsin, 'local')``),
      for the first-point estimator: the scalar blocks :math:`(j, \ell_2, J)` of :func:`_get_smooth2_local_window_coeffs`, the correlation of
      the first selection weighted by :math:`Y_{j \mu}(\hat{x})` with the second weighted by :math:`Y_{\ell_2 m_2}(\hat{x})`, projected on
      :math:`Y_{J M}(\hat{s})` and contracted to a scalar (even ``ells`` only); for :func:`compute_smooth2_spectrum_window` with the same
      ``ellsin`` and ``flags=('quadrature',)``.

    Parameters
    ----------
    meshes : RealMeshField or ComplexMeshField
        Input meshes (the selection functions), the line-of-sight one first.
    bin : BinMesh2CorrelationPoles
        Separation binning; its ``ells`` are not used. If ``None``, linear bins of width the cell size, up to half the box size.
    ells : tuple, default=(0, 2, 4)
        Output multipoles of the power spectrum.
    ellsin : tuple, default=(0, 2, 4)
        Theory multipoles; ``(ellsin, 'local')`` for the local theory line of sight.
    los : str, array, default='firstpoint'
        Line of sight of the estimator: 'firstpoint' or 'local' (resp. 'endpoint') for the first (resp. end) point, else 'x', 'y', 'z' or
        a 3-vector for a global one.

    Returns
    -------
    result : Mesh2CorrelationPoles
        The multipoles :math:`Q_q(s)`, labelled ``ells=q``, or with the local theory line of sight one pole per block, labelled
        ``ells=(j, ell2, J)``; normalized as :func:`compute_mesh2_correlation`.
    """
    meshes, fields = _format_meshes(*meshes)
    rdtype = meshes[0].real.dtype
    mattrs = meshes[0].attrs
    if bin is None:
        bin = BinMesh2CorrelationPoles(mattrs, edges={'step': mattrs.cellsize.min()}, ells=0)
    theory_los = 'firstpoint'
    if isinstance(ellsin, tuple) and len(ellsin) == 2 and isinstance(ellsin[1], str):
        ellsin, theory_los = ellsin
    if theory_los not in ['firstpoint', 'local']:
        raise NotImplementedError(f'theory line of sight {theory_los} not implemented')
    ells = tuple(ells)
    _, vlos, swap = _format_los(los, ndim=mattrs.ndim)

    if theory_los == 'firstpoint':
        # the plane-parallel window multipoles, with mu = s-hat . n for a global line of sight, s-hat . x1-hat for the first point
        qbin = object.__new__(type(bin))
        qbin.__dict__.update(bin.__dict__)
        qbin.__dict__['ells'] = tuple(get_smooth2_window_bin_attrs(ells, ellsin=list(ellsin))['ells'])
        return compute_mesh2_correlation(*meshes, bin=qbin, los=los)

    norm = mattrs.meshsize.prod(dtype=rdtype) / mattrs.cellsize.prod() * jnp.ones_like(bin.xavg)
    if vlos is not None:
        raise ValueError('the local theory line of sight needs a varying line of sight of the estimator (firstpoint, local or endpoint)')
    if any(ell % 2 for ell in ells):
        raise NotImplementedError('the local theory line of sight: only even output multipoles')
    if swap: meshes = meshes[::-1]
    couplings, _ = _get_smooth2_local_window_coeffs(ells)

    def _2r(mesh):
        return mesh if isinstance(mesh, RealMeshField) else mesh.c2r()

    rmesh1 = _2r(meshes[0])
    rmesh2 = rmesh1 if fields[1] == fields[0] else _2r(meshes[1])
    del meshes
    xvec = mattrs.rcoords(sparse=True)
    svec = mattrs.rcoords(kind='separation', sparse=True)
    kvec = mattrs.kcoords(sparse=True)

    def harmonic(ell, m, vec):
        return get_Ylm(ell, m, reduced=False, real=True)(*vec)

    # FFTs of the second selection weighted by Y_ell2m2(x-hat), kept for all blocks
    leg2 = {(ell2, m2): (rmesh2 * harmonic(ell2, m2, xvec)).r2c() for ell2 in sorted({key[1] for key in couplings}) for m2 in range(-ell2, ell2 + 1)}
    num = {}
    for j in sorted({key[0] for key in couplings}):
        # FFTs of the first selection weighted by Y_jmu(x-hat), for the blocks of this j
        leg1 = {mu: (rmesh1 * harmonic(j, mu, xvec)).r2c() for mu in range(-j, j + 1)}
        for key in sorted(key for key in couplings if key[0] == j):
            _, ell2, J = key
            coupling = couplings[key]
            accumulator = None
            for M in range(-J, J + 1):
                # sum_{mu, m2} S conj(FFT(W Y_jmu)) FFT(W Y_ell2m2): the correlation of the weighted selections, contracted
                combined = None
                for mu, m2 in itertools.product(range(-j, j + 1), range(-ell2, ell2 + 1)):
                    coeff = coupling[mu + j, m2 + ell2, M + J]
                    if abs(coeff) < 1e-12: continue
                    term = leg1[mu].conj() * leg2[ell2, m2] * coeff
                    combined = term if combined is None else combined + term
                if combined is None: continue
                if bin.basis == 'bessel':  # projected on Y_JM(k-hat), binned with j_J(k s)
                    term = combined * harmonic(J, M, kvec)
                else:  # projected on Y_JM(s-hat) in configuration space
                    term = combined.c2r() * harmonic(J, M, svec)
                accumulator = term if accumulator is None else accumulator + term
            num[key] = bin(accumulator, ell=J, remove_zero=J > 0).real
        del leg1

    attrs = dict(los=_format_los(los, ndim=mattrs.ndim)[0])
    correlation = [Mesh2CorrelationPole(s=bin.xavg, s_edges=bin.edges, nmodes=bin.nmodes, num_raw=num[key] / mattrs.cellsize.prod(), norm=norm,
                                        volume=mattrs.cellsize.prod() * bin.nmodes, ell=key, attrs=attrs) for key in sorted(num)]
    return Mesh2CorrelationPoles(correlation)


def get_wide_angle2_theory_coeffs(ellin: int, wa_order: int=1):
    r"""
    First-order wide-angle children of a theory correlation multipole, for the first-point line of sight.

    The theory multipoles :math:`\xi_{\ell'}^{(0)}` are defined about the pair midpoint; expanding
    :math:`\hat{\mathbf{s}} \cdot \hat{\mathbf{d}}` about the first-point line of sight :math:`\hat{\mathbf{x}}_1`
    (separation :math:`\mathbf{s} = \mathbf{x}_2 - \mathbf{x}_1`) gives, to first order in :math:`s / x_1`,
    :math:`\xi = \sum_\ell [\xi_\ell^{(0)} + (s / x_1) \xi_\ell^{(1)}] \mathcal{L}_\ell(\hat{\mathbf{s}} \cdot \hat{\mathbf{x}}_1)`, with
    :math:`\xi_{\ell' \mp 1}^{(1)} \ni \pm c_{\ell'} \xi_{\ell'}^{(0)}`, :math:`c_\ell = \ell (\ell + 1) / (2 (2 \ell + 1))`.
    These are ``pypower``'s first-point coefficients (``odd_wide_angle_coefficients``),
    applied in configuration space where they are algebraic. See desi-gqc-notes, sec. "First-order wide-angle corrections".

    Parameters
    ----------
    ellin : int
        Theory multipole order :math:`\ell'` (wide-angle order 0).
    wa_order : int, default=1
        Wide-angle order; only 1 is supported.

    Returns
    -------
    coeffs : list of (p, coeff), such that :math:`\xi_p^{(1)} = \sum \mathrm{coeff} \, \xi_{\ell'}^{(0)}`.
    """
    if wa_order != 1:
        raise NotImplementedError('only wide-angle order 1 is implemented')
    c = ellin * (ellin + 1) / (2. * (2 * ellin + 1))
    if c == 0.: return []
    return [(ellin - 1, c), (ellin + 1, -c)]


def interpolate_window_function(window: ObservableTree, coords: tuple | np.ndarray | int=4096, order=3, pad_coords: callable=None, pad_value: Callable | str=None):
    """
    Extrapolate / resample the configuration-space window function.

    Parameters
    ----------
    window : ObservableTree
        Window function to resample.
    coords : tuple | numpy.ndarray | int, optional
        Target coordinates for interpolation.
        - If an integer N, generate `N` log-spaced points spanning an extended
          decade range derived from the original coordinates.
        - If an array-like, it is used as the new coordinate for the first axis.
        - If a tuple of arrays, each element is used for the corresponding axis.
        When a leaf has more axes than supplied coordinates, the last supplied
        coordinate is repeated for the remaining axes.
    order : int, optional
        Spline order (degree). Default is 3 (cubic). For 2D interpolation this
        is used for both dimensions (kx = ky = order).
    pad_coords : callable, optional
        A function that takes coords and label as input arguments and returns padded coordinates
        (add 1 element at the first and last positions).
    pad_value : callable, str, optional
        A function that takes leaf value and label as input arguments and returns padded leaf value
        (add 1 element at the first and last positions). Zero beyond the largest separation in all cases; towards zero
        separation (below the first bin):

        - ``None`` (default): the first value is held on every axis, which suits correlation functions, whose
          multipoles with ell > 0 need not vanish there;
        - ``'window'``: per axis, according to the multipole of its leg in the leaf label ``ells`` -- held along a
          leg with ell = 0, zero along a leg with ell > 0, whose angular moment of a window vanishes as the
          separation goes to zero. ``ells`` is (ell1, ell2, L) for a 3-point window in the sugiyama basis, whose two
          axes are s1, s2 (so Q_022 is held along s1, where it tends to the anisotropy of the second leg, and zeroed
          along s2), or ell for a 2-point window; a leaf without ``ells`` is held on every axis.

    Returns
    -------
    window : ObservableTree
        New (extrapolated) window function.
    """
    def get_new_coords(old_coords, arg_coords):
        if isinstance(old_coords, list):
            return [get_new_coords(old_coord, arg_coord) for old_coord, arg_coord in zip(old_coords, arg_coords)]
        start, stop = old_coords.min(), old_coords.max()
        start = 0 if start <= 0 else np.floor(np.log10(start)).astype(int)
        stop = np.ceil(np.log10(stop)).astype(int)
        delta = (stop - start) / 2.
        start, stop = start - delta, stop + delta

        if isinstance(arg_coords, numbers.Number):
            num = int(arg_coords)
            return jnp.logspace(start, stop, num)
        else:
            return arg_coords

    if pad_coords is None:
        def pad_coords(coords, label=None):
            if isinstance(coords, list):
                return [pad_coords(coord, label=label) for coord in coords]
            # Add 0 in front, last value at the end
            return jnp.pad(coords, (1, 1), mode='constant', constant_values=(coords[0] - (coords[1] - coords[0]), coords[-1] + (coords[-1] - coords[-2])))

    if pad_value == 'window':
        def pad_value(value, label=None):
            ells = (0,) * value.ndim
            if label is not None and 'ells' in label:
                ells = tuple(np.atleast_1d(label['ells']).tolist())
            value = jnp.pad(value, ((0, 1),) * value.ndim, mode='constant', constant_values=0.)
            for axis in range(value.ndim):
                pad = [(0, 0)] * value.ndim
                pad[axis] = (1, 0)
                if ells[axis] == 0:
                    value = jnp.pad(value, pad, mode='edge')
                else:
                    value = jnp.pad(value, pad, mode='constant', constant_values=0.)
            return value

    elif pad_value is None:
        def pad_value(value, label=None):
            value = jnp.pad(value, ((0, 1),) * value.ndim, mode='constant', constant_values=0.)
            value = jnp.pad(value, ((1, 0),) * value.ndim, mode='edge')
            return value

    def remove_nan(coords, value):
        masks = []
        coords = list(coords)
        for axis in range(value.ndim):
            masks.append(np.isfinite(value).all(axis=tuple(i for i in range(value.ndim) if i != axis)))
            coords[axis] = coords[axis][masks[-1]]
        value = value[np.ix_(*masks)]
        return coords, value

    def extrapolate_leaf(leaf, label=None, coords=None):
        from scipy import interpolate
        old_coords = leaf.coords(center='mid_if_edges_and_nan')
        # A high-order spline needs enough input points to be meaningful. On a
        # coarse grid the padding's drop to zero just past the last data point is
        # a large feature, and a cubic spline overshoots it: measured 10% (to
        # 1.10) on a 4-point axis whose exact value is 1 everywhere. The clamp
        # below removes the unbounded extrapolation, but not this interior
        # ringing -- so warn, since a silently 10%-wrong window is worse than a
        # slightly less smooth one.
        if order >= 3:
            npts = [coord.size for coord in old_coords.values()]
            if npts and min(npts) < 8:
                import warnings
                warnings.warn(f'interpolate_window_function: spline order={order} on a window axis with only '
                              f'{min(npts)} points; cubic splines ring on coarse grids (overshoots of ~10% have '
                              f'been measured where the exact answer is flat). Either tabulate the window on a '
                              f'finer separation grid or pass order=1.', stacklevel=2)
        if not isinstance(coords, tuple):
            coords = (coords,)
        coords += (coords[-1],) * (len(old_coords) - len(coords))
        if len(old_coords) == 1:
            old_x = list(old_coords.values())[0]
            new_x = get_new_coords(old_x, coords[0])
            old_x = pad_coords(old_x, label=label)
            old_value = pad_value(leaf.value(), label=label)
            old_x, old_value = remove_nan([old_x], old_value)
            spline = interpolate.UnivariateSpline(old_x[0], old_value, k=order, s=0, ext=3, check_finite=False)
            new_value = spline(new_x)
            new_coords = [new_x]
        elif len(old_coords) == 2:
            old_x = list(old_coords.values())
            new_x = get_new_coords(old_x, coords)
            old_x = pad_coords(old_x, label=label)
            old_value = pad_value(leaf.value(), label=label)
            old_x, old_value = remove_nan(old_x, old_value)
            spline = interpolate.RectBivariateSpline(*old_x, old_value, kx=order, ky=order, s=0)
            # RectBivariateSpline has no `ext` option, so -- unlike the 1-D
            # branch above, which deliberately uses UnivariateSpline(ext=3) to
            # hold the boundary value -- it extrapolates with its own boundary
            # polynomials. get_new_coords extends the target range a full decade
            # past the data on each side, so that extrapolation covers most of
            # the output grid, and a cubic spline rings over it.
            # Clamp the evaluation points to the (already
            # padded) data range, reproducing the 1-D branch's ext=3 semantics:
            # the padding holds the edge value at small separation and drops to
            # zero beyond the window's support, which is the intended physical
            # continuation.
            new_value = spline(*[np.clip(nx, ox.min(), ox.max()) for nx, ox in zip(new_x, old_x)], grid=True)
            new_coords = new_x
        new_coords = {name: coord for name, coord in zip(old_coords, new_coords)}
        return ObservableLeaf(value=new_value, **new_coords, coords=list(new_coords), attrs=dict(leaf.attrs), meta=dict(leaf.meta))

    if isinstance(window, ObservableLeaf):
        return extrapolate_leaf(window, coords=coords)
    return window.map(partial(extrapolate_leaf, coords=coords), input_label=True)


def get_window_coeffs(ell, ellin, wide_angle: bool=False):
    r"""
    Coefficients of the window kernel multiplying the theory correlation multipole ``ellin`` in observed multipole ``ell``.

    Returns triplets :math:`(q, n, \mathrm{coeff})`, such that the kernel is :math:`\sum \mathrm{coeff} \, Q_q^{(n)}(s) s^n`,
    with :math:`\mathrm{coeff} = (2 \ell + 1) (\ell \, \ell' \, q; 0 0 0)^2` at the order ``n`` of ``ellin`` (``ellin`` may be ``(ell, n)``).
    With ``wide_angle``, ``ellin`` must be at order 0, and the first-order terms of its children
    (:func:`get_wide_angle2_theory_coeffs`) are folded in.
    """
    def _coeffs(ellin):
        coeffs = []
        for q in range(abs(ell - ellin), ell + ellin + 1):
            coeff = (2 * ell + 1) * legendre_product(ell, ellin, q)
            if abs(coeff) < 1e-7: continue
            coeffs.append((q, coeff))
        return coeffs

    ellin, wain = ellin if isinstance(ellin, tuple) else (ellin, 0)
    toret = [(q, wain, coeff) for q, coeff in _coeffs(ellin)]
    if wide_angle:
        if wain != 0:
            raise ValueError('with wide_angle = True, theory multipoles must be given at wide-angle order 0')
        for p, cp in get_wide_angle2_theory_coeffs(ellin, wa_order=1):
            toret += [(q, 1, cp * coeff) for q, coeff in _coeffs(p)]
    return toret


def get_smooth2_window_bin_attrs(ells, ellsin=3, return_ellsin: bool=False, wide_angle: bool=False):
    """
    Get the window bin attributes for sugiyama basis.

    Parameters
    ----------
    ells : list
        Observed multipole orders.
    ellsin : tuple, int
        Theory multipole orders, or number of even multipoles up to which to compute the window.
    wide_angle : bool, default=False
        If ``True``, return the window multipoles needed by :func:`compute_smooth2_spectrum_window` with ``wide_angle=True``,
        as a dictionary ``{n: dict(ells=...)}`` for wide-angle orders ``n = 0, 1``:
        the order-1 window has the line-of-sight leg weighted by :math:`1 / x`, see :func:`compute_smooth2_spectrum_window`.

    Returns
    -------
    dict
    """
    if isinstance(ellsin, numbers.Number):
        ellsin = list(range(0, 2 * ellsin - 1, 2))
    ellsin = list(ellsin)
    non_zero_ellsin = []
    ellw = {}
    for ellin in ellsin:  # ell 1-integer
        for ill, ell in enumerate(ells):
            coeffs = get_window_coeffs(ell, ellin, wide_angle=wide_angle)
            if coeffs and ellin not in non_zero_ellsin:
                non_zero_ellsin.append(ellin)
            for q, n, _ in coeffs:
                ellw.setdefault(n, [])
                if q not in ellw[n]: ellw[n].append(q)

    if wide_angle:
        ellw = {n: dict(ells=sorted(ellw.get(n, []))) for n in (0, 1)}
    else:
        ellw = dict(ells=ellw.get(0, []))
    if return_ellsin:
        return ellw, non_zero_ellsin
    return ellw


def _get_window_quadrature_nodes(s, profile, kmax, nquad=6, dlnsmin=0.05):
    r"""
    Gauss-Legendre nodes and weights (with :math:`s^2`) along one separation axis of the ``'quadrature'`` smooth windows
    (:func:`compute_smooth2_spectrum_window`, :func:`compute_smooth3_spectrum_window`), from ``s[0]`` to the largest :math:`s` where
    ``profile`` (the window's envelope on the grid ``s``, relative to its maximum) exceeds :math:`10^{-10}`: ``nquad`` nodes per piece,
    the pieces geometric (:math:`\Delta \ln s =` ``dlnsmin``) while narrower than half the period of the fastest oscillation of the
    integrand, :math:`\pi / k_{\rm max}` (``kmax``: the largest output plus theory :math:`k`), then linear, no wider than that.
    """
    s = np.asarray(s)
    smax = s[min(np.flatnonzero(profile > 1e-10)[-1] + 1, s.size - 1)]
    step = np.pi / kmax
    sswitch = min(step / (np.exp(dlnsmin) - 1.), smax)
    bounds = np.exp(np.arange(np.log(s[0]), np.log(sswitch), dlnsmin))
    bounds = np.concatenate([bounds, np.linspace(sswitch, smax, max(int(np.ceil((smax - sswitch) / step)), 1) + 1)])
    from .pt import integration
    integ = integration(bounds[:-1, None], bounds[1:, None], size=nquad)  # (npiece, nquad)
    return integ.x().ravel(), (integ.w * integ.x()**2).ravel()  # s^2 ds of the Hankel transforms


def _get_smooth_window_flags(flags):
    """
    Check the ``flags`` of the smooth windows (:func:`compute_smooth2_spectrum_window`, :func:`compute_smooth3_spectrum_window`) and return them as a tuple,
    with the method explicit: ``'quadrature'`` (if no flag is given), or ``'fftlog'`` (implied by its options ``'tophat'`` and ``'cubic'``).
    """
    flags = (flags,) if isinstance(flags, str) else tuple(flags or ())
    unknown = [flag for flag in flags if flag not in ['quadrature', 'fftlog', 'tophat', 'cubic']]
    if unknown:
        raise ValueError(f"unknown flags {unknown}: choose 'quadrature', or 'fftlog' with options 'tophat' and 'cubic'")
    if not flags:
        return ('quadrature',)
    if 'quadrature' in flags:
        if len(set(flags)) > 1:
            raise ValueError(f"'quadrature' comes alone, found {flags}: 'tophat' and 'cubic' are options of 'fftlog'")
        return flags
    return flags if 'fftlog' in flags else ('fftlog',) + flags


def compute_smooth2_spectrum_window(window, edgesin: np.ndarray, ellsin: tuple=None, bin: BinMesh2SpectrumPoles=None, flags: tuple=('quadrature',),
                                    batch_size=None, wide_angle: bool=False, **kwargs) -> WindowMatrix:
    """
    Compute the "smooth" (no binning effect) power spectrum window matrix.

    Parameters
    ----------
    window : ObservableTree, MeshAttrs
        Configuration-space window function.
        A :class:`MeshAttrs` instance can be directly provided, in case the selection function is trivial (constant), i.e. a periodic box.
        The window matrix then only accounts for the binning, for a theory constant in each theory bin. It averages the theory over each output
        bin with the measure :math:`k^2`, and does not mix multipoles. Modes are continuous. The average over the discrete modes of the mesh
        is given by :func:`compute_mesh2_spectrum_window`.
    edgesin : np.ndarray
        Input bin edges.
    ellsin : tuple, optional
        Input multipole orders. Optional when ``edgesin`` is provided.
        ``(ellsin, 'local')``: the local theory line of sight, as :func:`compute_mesh2_spectrum_window`: the theory
        :math:`\\sum_{\\ell_1, \\ell_2 \\in \\{0, 2\\}} A_{\\ell_1 \\ell_2}(k) \\mathcal{L}_{\\ell_1}(\\hat{k} \\cdot \\hat{x}_1) \\mathcal{L}_{\\ell_2}(\\hat{k} \\cdot \\hat{x}_2)`,
        each galaxy along its own line of sight, ``ellsin`` the plane-parallel multipoles (0, 2, 4; :math:`A_{\\ell_1 \\ell_2}` as
        :func:`_get_local_theory_coefficients`) or leg pairs :math:`(\\ell_1, \\ell_2)`. ``window`` is then the output of
        :func:`compute_mesh2_correlation_window`, and ``flags`` must be ``('quadrature',)``; the theory multipole :math:`\\ell'`
        reaches the observed multipoles through the orders :math:`p` of :math:`\\mathcal{L}_{\\ell_1} \\mathcal{L}_{\\ell_2}`, each with its top hat
        of order :math:`p`. The first-point theory gives the plane-parallel multipoles all to the first galaxy, which lowers the
        :math:`\\ell > 0` peaks of the window less than the two lines of sight do at the separations of the survey (LRG 0.4 < z < 0.6 NGC:
        2 -> 2 by 7%, 4 -> 4 by 17%, Kaiser P4 by 1.6% at k = 0.1).
    bin : BinMesh2SpectrumPoles, Mesh2SpectrumPoles
        Output binning, or the observable of a window (lsstypes multipoles; e.g. ``window.observable``), which is then that of the output: the
        window is averaged over its bins (weights :math:`k^2`) if it has edges, else taken at its wavenumbers (``flags=('quadrature',)`` only).
    flags : tuple, default=('quadrature',)
        Same flags as :func:`compute_smooth3_spectrum_window`: ``'quadrature'``, or ``'fftlog'`` with options ``'tophat'`` and ``'cubic'``.
        ``'fftlog'``: FFTlog transforms, ``window`` must be sampled on a log-spaced :math:`s` grid
        (see :func:`interpolate_window_function`).
        ``'tophat'`` (with ``'fftlog'``): each theory bin is the top hat over its edges, transformed to configuration space
        analytically (:class:`BesselIntegral`, exact integral of :math:`k^2 j_\\ell(ks)` over the bin), instead of a linear
        spline basis function sampled on the FFTlog :math:`k` grid and transformed by FFTlog. The spline basis needs several
        FFTlog nodes per theory bin: with fewer, consecutive bins catch different numbers of nodes and the window rows alternate
        (e.g. 2.5 nodes per bin of :math:`\\Delta k = 0.001` at :math:`k = 0.35` with 16384 points, 0.6 with 4096); the top hat is
        exact at any node density, and is the basis of the exact window (``flags=('infinite',)`` of
        :func:`compute_mesh2_spectrum_window`). ``ninsub`` is then ignored.
        ``'cubic'`` (with ``'fftlog'``): average the FFTlog output onto the output bins through a cubic spline instead of a linear one,
        which smooths a peak a few bins wide less when there are only 1 - 2 FFTlog nodes per output bin.
        ``'quadrature'`` (in place of ``'fftlog'``): no FFTlog. Each window element is the 1D integral
        :math:`(-1)^{\\ell // 2}\\, 4 \\pi \\int ds\\, s^2\\, \\bar{j}_{\\ell, o}(s)\\, Q(s)\\, T_{\\ell', i}(s)`, with :math:`T_{\\ell', i}` the top hat of
        theory bin :math:`i` (as with ``'tophat'``) and :math:`\\bar{j}_{\\ell, o}` the :math:`k^2`-weighted average of :math:`j_\\ell(ks)` over
        output bin :math:`o`, both analytic; only :math:`Q(s)` (smooth) is interpolated, by a cubic spline in :math:`\\ln s` through
        ``window``'s own :math:`s` grid (any grid, not necessarily log-spaced), onto Gauss-Legendre nodes (geometric pieces at small :math:`s`,
        then linear ones no longer than half the period of the fastest oscillation of the integrand, :math:`\\pi / (k_{\\rm max} + k'_{\\rm max})`,
        up to the largest :math:`s` where the window is non-zero). Both sides are then exact top hats: no FFTlog node density to choose, and no
        aliasing of the top hats at large :math:`s`. The FFTlog options of ``kwargs`` are then ignored.
    batch_size : int, optional
        Size of the batch for each step to execute in parallel.
    wide_angle : bool, default=False
        If ``True``, include the first-order wide-angle correction for the first-point line of sight,
        for theory multipoles defined about the pair midpoint (plane-parallel models).
        The theory multipoles stay at wide-angle order 0; the order-1 terms are folded into the window kernel
        in configuration space (:func:`get_wide_angle2_theory_coeffs`), where they are algebraic, so no :math:`k`-derivative is involved.
        ``window`` must then carry ``wa_orders`` 0 and 1, the latter (odd multipoles) computed with the line-of-sight leg
        weighted by :math:`1 / x` (see :func:`get_smooth2_window_bin_attrs` with ``wide_angle=True``).
        Only the geometric line-of-sight change is included, as in ``pypower``.
        For a ``window`` measured with the end-point line of sight (``los='endpoint'`` in its ``attrs``, the line-of-sight leg being
        the second mesh), the order-:math:`n` terms change sign as :math:`(-1)^n`: the expansion is about :math:`\\mathbf{x}_2 = \\mathbf{d} + \\mathbf{s} / 2`
        instead of :math:`\\mathbf{x}_1 = \\mathbf{d} - \\mathbf{s} / 2`.
    kwargs : dict
        Options of the FFTlog path:

        - ``ninsub`` (int, default 1): theory-side sub-binning (ignored with ``'tophat'``).
          With ``ninsub = 1`` the theory bin is represented by one spline basis function centred on
          the bin; with ``ninsub > 1`` the spline nodes are refined to ``ninsub`` Gauss-Legendre
          points per bin and combined with :math:`k^2` weights, i.e. the basis is averaged over the
          bin rather than sampled at its centre. This matters when the theory binning is comparable to the output binning:
          the cubic basis functions have negative side lobes, and with few nodes (and a bin close to the range
          boundary) a sharply peaked theory can drive the prediction negative.
          Prefer a theory binning finer than the output one, e.g. :math:`\\Delta k_{\\rm th} = 0.001` against :math:`\\Delta k_{\\rm obs} = 0.005` -- and use
          ``ninsub`` when that is not possible.
        - ``noutsub`` (int, default 1): output-side sub-binning: average the prediction over each output bin using
          ``noutsub`` Gauss-Legendre points weighted by :math:`k^2`, instead of evaluating at the
          bin's representative :math:`k`. A :math:`k^2`-weighted bin average is already applied
          through ``matrix_rebin``, so this mainly refines it.

    Returns
    -------
    wmat : WindowMatrix
    """
    from .utils import BesselIntegral
    ninsub, noutsub = kwargs.pop('ninsub', 1), kwargs.pop('noutsub', 1)
    if kwargs: raise TypeError(f'unexpected arguments {list(kwargs)}')
    flags = _get_smooth_window_flags(flags)
    if isinstance(bin, ObservableTree):  # the observable of a window: its multipoles, wavenumbers and edges (None at points)
        pole = next(iter(bin))
        ells, kout, out_edges = [int(ell) for ell in bin.ells], jnp.asarray(pole.coords('k')), pole.edges('k', default=None)
        if not all(np.shape(other.coords('k')) == kout.shape and np.allclose(other.coords('k'), kout) for other in bin):
            raise ValueError('the multipoles of the observable must share their wavenumbers')
        if out_edges is None and 'quadrature' not in flags: raise NotImplementedError("an observable at points needs flags=('quadrature',)")
    else:
        ells, kout, out_edges = bin.ells, bin.xavg, bin.edges

    # theory line of sight: the first point, or 'local' with ellsin=(ellsin, 'local'), as compute_mesh2_spectrum_window
    theory_los = 'firstpoint'
    if isinstance(ellsin, tuple) and len(ellsin) == 2 and isinstance(ellsin[1], str):
        ellsin, theory_los = ellsin
        if theory_los not in ['firstpoint', 'local']:
            raise NotImplementedError(f'theory line of sight {theory_los} not implemented')

    if isinstance(edgesin, ObservableTree):
        if ellsin is None or theory_los == 'firstpoint':
            ellsin = edgesin.ells
            if 'wa_orders' in edgesin.labels(return_type='keys'):
                ellsin = [(ell, wa) for ell, wa in zip(edgesin.ells, edgesin.wa_orders)]
        edgesin = jnp.asarray(next(iter(edgesin)).edges('k'))  # jnp: indexed by a traced bin index in the 'tophat' FFTlog path

    elif edgesin.ndim != 2:
        edgesin = jnp.column_stack([edgesin[:-1], edgesin[1:]])

    if theory_los == 'local':
        if 'quadrature' not in flags:
            raise NotImplementedError("the local theory line of sight needs flags=('quadrature',)")
        if wide_angle:
            raise ValueError('wide_angle is for the first-point theory line of sight; the local one has the two lines of sight')
        ellsin = list(ellsin)
    else:
        ellsin = [ellin if isinstance(ellin, tuple) else (ellin, 0) for ellin in ellsin]
    # window measured with the end-point line of sight: the order-n wide-angle terms change sign as (-1)^n
    window_los = next(iter(window)).attrs.get('los', None)
    wa_sign = -1 if isinstance(window_los, str) and window_los == 'endpoint' else 1

    wmat_tmp = {}
    interp_order = 1
    periodic = isinstance(window, MeshAttrs)
    if out_edges is not None:
        out_edges = np.asarray(out_edges)
        if out_edges.ndim == 1: out_edges = np.column_stack([out_edges[:-1], out_edges[1:]])
    if periodic and out_edges is None: raise NotImplementedError('a periodic box needs output bins with edges')

    def get_jout(ell):
        # output side, (nquad, nout): the k^2-weighted average of j_ell(k s) over each output bin, or j_ell(k s) at the output points
        if out_edges is None: return get_spherical_jn(ell)(squad[:, None] * kout[None, :])
        return get_spherical_jn_tophat_integral(ell, norm=True)(squad, jnp.asarray(out_edges))

    if periodic:
        # Fraction of the k-space volume of each output bin that lies in each theory bin, (nbins, nbinsin)
        in_edges = np.asarray(edgesin)
        overlap = np.minimum(out_edges[:, None, 1], in_edges[None, :, 1])**3 - np.maximum(out_edges[:, None, 0], in_edges[None, :, 0])**3
        binning = np.clip(overlap, 0., None) / (out_edges[:, 1:]**3 - out_edges[:, :1]**3)
        # Coupling of the multipoles for Q_0 = 1, the other window multipoles being zero
        coeffs = np.zeros((len(ells), len(ellsin)))
        if theory_los == 'local':  # The two lines of sight are the same, so the theory is a product of two Legendre polynomials of the same angle
            for (ell1, ell2), columns in _get_local_theory_coefficients(ellsin).items():
                for (ill, ell), (icol, coeff) in itertools.product(enumerate(ells), columns):
                    coeffs[ill, icol] += coeff * (2 * ell + 1) * legendre_product(ell1, ell2, ell)
        else:
            for (ill, ell), (icol, ellin) in itertools.product(enumerate(ells), enumerate(ellsin)):
                coeffs[ill, icol] = sum(coeff for q, n, coeff in get_window_coeffs(ell, ellin) if (q, n) == (0, 0))
                if ell % 2: coeffs[ill, icol] *= -1  # This is the odd-multipole phase of the survey window, see below
        wmat = jnp.asarray(np.kron(coeffs, binning))

    elif 'quadrature' in flags:
        from .utils import get_spherical_jn_tophat_integral
        swindow = np.asarray(next(iter(window)).coords('s'))
        # envelope of the window multipoles, each relative to its maximum
        profile = np.max([np.abs(np.asarray(pole.value())) / np.abs(np.asarray(pole.value())).max() for pole in window if np.any(pole.value())], axis=0)
        squad, wquad = _get_window_quadrature_nodes(swindow, profile, float(np.max(kout if out_edges is None else out_edges)) + float(jnp.max(edgesin)))
        squad, wquad = jnp.asarray(squad), jnp.asarray(wquad)

    if theory_los == 'local' and not periodic:
        from scipy.interpolate import make_interp_spline
        if any(ell % 2 for ell in ells):
            raise NotImplementedError('the local theory line of sight: only even output multipoles')
        _, factors = _get_smooth2_local_window_coeffs(tuple(ells))
        legs = _get_local_theory_coefficients(ellsin)  # {(ell1, ell2): [(theory column, coefficient)]}
        blocks = {tuple(label['ells']): np.asarray(window.get(**label).value().real) for label in window.labels()}
        lnswindow, lnsquad = np.log(swindow), np.log(np.asarray(squad))
        tophats = {}
        rows = []
        for ell in ells:
            jout = get_jout(ell)
            row = []
            for icol in range(len(ellsin)):
                # the kernel of this theory column, per order p of the product of the two legs' Legendre polynomials
                kernels = {}
                for (ell1, ell2), columns in legs.items():
                    for jcol, coeff in columns:
                        if jcol != icol: continue
                        for p in range(abs(ell1 - ell2), ell1 + ell2 + 1, 2):
                            if (ell, ell1, ell2, p) not in factors: continue
                            missing = [key for key in factors[ell, ell1, ell2, p] if key not in blocks]
                            if missing:
                                raise ValueError(f'window has no blocks {missing}: compute it with compute_mesh2_correlation_window(ells={tuple(ells)}, ellsin=(ellsin, \'local\'))')
                            q = 4. * np.pi * sum(factor * blocks[key] for key, factor in factors[ell, ell1, ell2, p].items())
                            kernels[p] = kernels.get(p, 0.) + coeff * (4. * np.pi)**2 / ((2 * ell1 + 1) * (2 * ell2 + 1)) * q
                tmp = jnp.zeros((kout.shape[0], edgesin.shape[0]))
                for p, kernel in kernels.items():
                    if p not in tophats:
                        tophats[p] = BesselIntegral(edgesin, squad, ell=p, edges=True, method='exact', mode='backward').w
                    kquad = jnp.asarray(make_interp_spline(lnswindow, kernel, k=3)(lnsquad))
                    # as the first-point quadrature below, with the theory top hat of order p
                    tmp = tmp + (-1)**(ell // 2) * 4. * np.pi * (jout * (wquad * kquad)[:, None]).T @ tophats[p]
                row.append(tmp)
            rows.append(jnp.concatenate(row, axis=1))
        wmat = jnp.concatenate(rows, axis=0)

    for ellin, wain in (ellsin if theory_los == 'firstpoint' and not periodic else []):
        wmat_tmp[ellin, wain] = []
        for ill, ell in enumerate(ells):

            def get_w(q, n):
                kw = dict(ells=q)
                if 'wa_orders' in window.labels(return_type='keys'):
                    kw.update(wa_orders=n)
                elif n != 0:
                    raise ValueError('wa_orders must be provided in input window')
                if kw in window.labels(return_type='flatten'):
                    return window.get(**kw).value().real
                return jnp.zeros(())

            # Window kernel sum_q coeff Q_q^(n)(s) s^n, including the folded wide-angle terms if requested
            swindow = next(iter(window)).coords('s')
            Qs = sum(wa_sign**n * coeff * get_w(q, n) * swindow**n for q, n, coeff in get_window_coeffs(ell, (ellin, wain), wide_angle=wide_angle))

            if 'quadrature' in flags:
                from scipy.interpolate import make_interp_spline
                # Q(s), smooth, onto the quadrature nodes: cubic spline in ln s through the window's own nodes
                Qs = np.broadcast_to(np.asarray(Qs), swindow.shape)
                Qquad = jnp.asarray(make_interp_spline(np.log(np.asarray(swindow)), Qs, k=3)(np.log(np.asarray(squad))))
                jout = get_jout(ell)
                # theory side: the theory bin's top hat in configuration space, (nquad, nin), as with 'tophat'
                tophat = BesselIntegral(edgesin, squad, ell=ellin, edges=True, method='exact', mode='backward').w
                # forward transform convention of CorrelationToSpectrum, 4 pi (-1)^(ell // 2) int ds s^2 j_ell(k s) xi(s)
                tmp = (-1)**(ell // 2) * 4. * np.pi * (jout * (wquad * Qquad)[:, None]).T @ tophat
            else:
                from .fftlog import SpectrumToCorrelation, CorrelationToSpectrum
                from .cov2 import matrix_spline_interp, matrix_rebin
                from .pt import integration
                to_spectrum = CorrelationToSpectrum(s=next(iter(window)).coords('s'), ell=ell, check_level=1, lowring=False)
                to_correlation = SpectrumToCorrelation(k=to_spectrum.k, ell=ellin, lowring=False)

                # Smooth replacements for the sharp input/output binning:
                # theory: instead of a raw 0/1 mask sampled at to_spectrum.k
                # (crude/aliased when to_spectrum.k is coarse relative to an
                # input bin -- a bin can even catch zero fftlog nodes), use
                # the same spline-basis-function construction matrix_rebin
                # uses internally (interpolate a unit spike at each input
                # bin's center, extended to to_spectrum.k by a linear spline
                # -- Min[:, idx] is that bin's basis function).
                # out: instead of jnp.interp at kout's bin centers, properly
                # bin-average (weighted by k^2) onto kout's actual edges via
                # matrix_rebin, as done throughout cov2.py/cov3.py.
                #
                # interp_order=1, not 3. A cubic spline basis rings.
                if ninsub > 1:
                    # Refine the spline nodes to ninsub Gauss-Legendre points per input bin: the
                    # basis is then the bin average rather than a single function centred on the
                    # bin. This was introduced to suppress the cubic basis's negative side lobes
                    # for a sharply peaked theory; with the linear basis there are no side lobes
                    # to suppress, so it now only supplies the bin average itself.
                    # No k^2 measure on the theory side: the sub-nodes refine a basis that has to stay a
                    # partition of unity, so that a theory constant across the bin is represented exactly
                    # (k^2 would tilt the basis within each bin), unlike the output side where the k^2 mode
                    # density is physical.
                    _kin = integration(edgesin[:, :1], edgesin[:, 1:], size=ninsub).x()  # (nin, ninsub)
                    _M = matrix_spline_interp(jnp.asarray(_kin.ravel()), to_spectrum.k, interp_order=interp_order)
                    # Sum the refined basis functions of each bin, rather than averaging them: the
                    # spline basis on the refined node set is a partition of unity over every node
                    # (sum_nodes M = 1) . Summing keeps sum_j Min[:, j] = 1,
                    # and a theory constant across the bin is then represented exactly.
                    Min = jnp.sum(_M.reshape(_M.shape[0], *_kin.shape), axis=-1)
                    kin_centers = jnp.mean(edgesin, axis=-1)
                else:
                    kin_centers = jnp.mean(edgesin, axis=-1)
                    Min = matrix_spline_interp(kin_centers, to_spectrum.k, interp_order=interp_order)
                # matrix_spline_interp extrapolates via the spline's own
                # boundary polynomial pieces outside [kin_centers.min(),
                # kin_centers.max()] -- to_spectrum.k typically spans a much
                # wider (log-spaced) range than the input bins, and cubic
                # extrapolation over that gap explodes.
                in_range = (to_spectrum.k >= edgesin.min()) & (to_spectrum.k <= edgesin.max())
                Min = Min * in_range[:, None]
                if noutsub > 1:
                    # explicit k^2-weighted Gauss-Legendre average over each output bin
                    integ = integration(out_edges[:, :1], out_edges[:, 1:], size=noutsub)  # (nout, noutsub)
                    _kout, _wout = integ.x(), integ.w * integ.x()**2
                    _I = matrix_spline_interp(to_spectrum.k, jnp.asarray(_kout.ravel()), interp_order=3 if 'cubic' in flags else interp_order)
                    _w = jnp.asarray(_wout / _wout.sum(axis=-1, keepdims=True))
                    Mout = jnp.einsum('bs,bsk->bk', _w, _I.reshape(*_kout.shape, _I.shape[-1]))
                else:
                    Mout = matrix_rebin(out_edges, to_spectrum.k, wt=to_spectrum.k**2, interp_order=3 if 'cubic' in flags else interp_order)

                def convolve(idx):
                    if 'tophat' in flags:
                        # the theory bin's top hat in configuration space, analytically, on the window's s grid
                        correlation = BesselIntegral(edgesin[idx][None, :], swindow, ell=ellin, edges=True, method='exact', mode='backward').w[..., 0]
                    else:
                        theory = Min[:, idx]
                        correlation = to_correlation(theory)[1]
                    #correlation = (ell == ellin) * correlation
                    correlation = correlation * Qs
                    return Mout @ to_spectrum(correlation)[1]

                tmp = jax.lax.map(convolve, jnp.arange(edgesin.shape[0]), batch_size=batch_size).T

            # Odd-multipole phase. The estimator (compute_mesh2_spectrum) stores the imaginary part of
            # sum delta(x1) delta(x2) L_ell(k.x1) e^{-ik.(x2 - x1)}, i.e. of (-i)^ell 4 pi int s^2 j_ell xi_ell,
            # which for odd ell is (-1)^((ell + 1) / 2) 4 pi int s^2 j_ell xi_ell. The Hankel transforms above carry
            # (-1)^(ell // 2), the even-ell phase, hence the sign for odd ell (checked against compute_mesh2_spectrum_mean).
            if ell % 2: tmp = -tmp
            wmat_tmp[ellin, wain].append(tmp)
        wmat_tmp[ellin, wain] = jnp.concatenate(wmat_tmp[ellin, wain], axis=0)

    if theory_los == 'firstpoint' and not periodic:
        wmat = jnp.concatenate(list(wmat_tmp.values()), axis=1)

    if isinstance(bin, ObservableTree):
        observable = bin
    else:
        observable = Mesh2SpectrumPoles([Mesh2SpectrumPole(k=bin.xavg, k_edges=bin.edges, nmodes=bin.nmodes, num_raw=jnp.zeros_like(bin.xavg), num_shotnoise=jnp.zeros_like(bin.xavg),
                                                           norm=jnp.ones_like(bin.xavg), ell=ell) for ell in ells])

    theory = []
    kin, edgesin = jnp.mean(edgesin, axis=-1), edgesin
    for ill, ell in enumerate(ellsin):
        #theory.append(ObservableLeaf(k=kin, k_edges=edgesin, value=jnp.zeros_like(kin), coords=['k']))
        theory.append(Mesh2SpectrumPole(k=kin, k_edges=edgesin, num_raw=jnp.zeros_like(kin)))
    #theory = Mesh2SpectrumPoles(theory, ells=ellsin)
    kw = dict(ells=list(ellsin))
    if theory_los == 'firstpoint' and isinstance(ellsin[0], tuple):  # ell, wide-angle order
        kw = dict(ells=[ell[0] for ell in ellsin], wa_orders=[ell[1] for ell in ellsin])
    theory = ObservableTree(theory, **kw)

    return WindowMatrix(observable=observable, theory=theory, value=wmat)


def _get_local_theory_coefficients(ellsin, swap=False):
    r"""
    Coefficients of the local theory line of sight. The theory is :math:`\sum_{\ell_1, \ell_2} A_{\ell_1 \ell_2}(k) \mathcal{L}_{\ell_1}(\hat{k} \cdot \hat{x}_1) \mathcal{L}_{\ell_2}(\hat{k} \cdot \hat{x}_2)`,
    :math:`\ell_1, \ell_2 \in \{0, 2\}`, with :math:`x_1` (resp. :math:`x_2`) the position of the first (resp. second) mesh.
    ``ellsin`` lists either:

    - multipoles :math:`\ell \in \{0, 2, 4\}` of the plane-parallel power spectrum, :math:`A_{\ell_1 \ell_2}` following from the Cholesky decomposition
      of the Gaussian mock (see the notes), with :math:`A_{02} = A_{20}` (exact for an auto-correlation)
    - pairs :math:`(\ell_1, \ell_2)`, i.e. :math:`A_{\ell_1 \ell_2}` themselves, as needed for a cross-correlation, where :math:`A_{02} \neq A_{20}`.

    Returns a dictionary mapping the legs :math:`(\ell_1, \ell_2)` of the computation (swapped if ``swap``, i.e. the meshes are swapped)
    to the list of (index in ``ellsin``, coefficient).
    """
    cholesky = {0: {(0, 0): 1.}, 2: {(0, 2): 1. / 2., (2, 0): 1. / 2.}, 4: {(0, 0): -7. / 18., (0, 2): -5. / 18., (2, 0): -5. / 18., (2, 2): 35. / 18.}}
    toret = {(ell1, ell2): [] for ell1, ell2 in itertools.product((0, 2), (0, 2))}
    for illin, ellin in enumerate(ellsin):
        if isinstance(ellin, tuple):
            if ellin not in toret:
                raise ValueError(f'local theory line of sight: (ell1, ell2) must be in {list(toret)}, found {ellin}')
            coefficients = {ellin: 1.}
        else:
            coefficients = cholesky.get(ellin, {})
        for (ell1, ell2), coeff in coefficients.items():
            toret[(ell2, ell1) if swap else (ell1, ell2)].append((illin, coeff))
    return toret


def _compute_mesh2_spectrum_window_mesh(theory_los, mattrs, selections, bin, theory_ells, theory_edges, rnorm, los_vector=None, infinite=False, pbar=False,
                                       theory_values=None, memory_margin=1., max_groups_per_pass=None, swap=False):
    r"""
    Window matrix of :func:`compute_mesh2_spectrum_window`, of shape (output multipoles x output bins, theory columns x input bins).

    For each theory column (an input multipole) and input bin, each output harmonic :math:`K(\hat{k})` reads
    :math:`\mathrm{bin}_k\left[K(\hat{k})\, \mathrm{FFT}\left(\sum_b B_b(\mathbf{s}) Q_b(\mathbf{s})\right)\right]`.

    - The accumulators :math:`Q_b(\mathbf{s})` are built once per output harmonic from the two selections (the "Q stage"),
      with the angular dependences of the theory and of the line of sight folded in.
    - The bases :math:`B_b(\mathbf{s})` represent the input bin. With ``infinite``, the top hat :math:`T_p(s)` (exact
      Bessel integral over the bin); otherwise the inverse FFT of the mesh modes in the bin times a harmonic of
      :math:`\hat{k}`, computed once per input bin and shared by all output harmonics.

    Harmonics are polynomials of the unit vector, passed to the kernels as coefficients so that each kernel compiles once.
    Meshes keep their layout and sharding. With the same spacing along all axes, everything radial is tabulated on the integer
    :math:`i^2 + j^2 + k^2`, so that no mesh-sized index is stored.

    Parameters
    ----------
    theory_los : str
        'global', 'firstpoint' or 'local'.
    mattrs : MeshAttrs
        Mesh attributes.
    selections : list
        ``[W1, W2]``, the real mesh values of the two selections (possibly the same array), the line-of-sight one first;
        ``None`` for a periodic box with a global line of sight.
    theory_ells : list
        Theory multipoles: integers, or ``(ell, wide-angle order)`` for 'firstpoint'; for 'local', integers (plane-parallel multipoles)
        or leg pairs ``(ell1, ell2)``, see :func:`_get_local_theory_coefficients`.
    theory_edges : array
        Input bin edges [k0, k1), shape (nbins, 2): the columns of the window matrix; with ``theory_values``, the bins of the theory.
    bin : BinMesh2SpectrumPoles
        Output binning.
    rnorm : array
        Normalization of each output multipole.
    los_vector : array, optional
        Line of sight, for 'global'.
    infinite : bool, default=False
        Each input bin is the exact top hat of the theory in configuration space (Bessel integral over the bin), instead of the
        shell of mesh modes in the bin.
    pbar : bool, default=False
        Whether to show a progress bar over the passes.
    theory_values : list, optional
        Return the window applied to this theory, i.e. the mean power spectrum (:func:`compute_mesh2_spectrum_mean`), instead of the
        window matrix. One entry per theory column: an array of one value per bin of ``theory_edges`` (the theory constant in each bin).
        Each theory column is then a single "input bin", whose basis is the sum of the bases of the bins of ``theory_edges`` weighted
        by the values (the window matrix contracted with the theory, in one pass): with the mesh theory, each mode carries the value of
        its bin, times the :math:`\\hat{k}` harmonic; with ``infinite``, the sum of the top hats of the bins.
    memory_margin : float, default=1.
        Fraction of the free device memory the memory plan may use: below 1 when the caller keeps other arrays on the device, or when
        its allocations fragment the memory pool.
    max_groups_per_pass : int, optional
        Maximum number of output groups processed in one pass (and sharing its bases). The plan only counts the engine's own meshes,
        so it overestimates what fits when the device holds other arrays: cap it then (e.g. 1).
    swap : bool, default=False
        Whether the selections were swapped (end-point line of sight): the legs of the 'local' theory are swapped accordingly.
    """
    import logging
    from math import factorial
    from .utils import BesselIntegral

    output_ells, rdtype = bin.ells, mattrs.rdtype
    shard_axes = tuple(mattrs.sharding_mesh.axis_names)
    periodic = selections is None
    ncells = float(np.prod(mattrs.meshsize))
    real_shape = tuple(int(n) for n in mattrs.meshsize)
    complex_shape = tuple(int(n) for n in np.broadcast_shapes(*[kk.shape for kk in mattrs.kcoords(sparse=True)]))
    nbins_out = len(bin.xavg)
    cellsize, kfun = np.asarray(mattrs.cellsize), np.asarray(mattrs.kfun)
    same_spacing = _is_same_spacing(mattrs, 'real') and _is_same_spacing(mattrs, 'complex')
    four_pi, cell_volume = 4. * np.pi, float(np.prod(cellsize))

    # --- Normalizations: the only factors of N, V or dV in the engine (the output normalization rnorm is the caller's) ---
    # - The correlation of the selections, IFFT[conj(FFT(W1 w1)) FFT(W2 w2)](s) = sum_x W1 w1(x) W2 w2(x + s), is a sum over cells:
    #   N for a periodic box (no selection, i.e. W1 = W2 = 1), where it is not computed.
    periodic_correlation = ncells
    # - The basis of an input bin is, for the mesh theory, the inverse FFT of its shell, (1 / N) sum_k; with 'infinite', the top hat
    #   T_p(s), an integral over the bin: sum_k ~ V int d^3k / (2 pi)^3 makes the discrete counterpart of T_p(s) dV T_p(s).
    tophat_scale = cell_volume

    # --- Execution helpers ---

    def sync(value):
        # wait for each kernel: queued launches would each hold their buffers, and the device fills up
        return jax.block_until_ready(value)

    def constrain(value):
        # lay out a mesh like the input meshes
        if shard_axes:
            value = jax.lax.with_sharding_constraint(value, jax.sharding.NamedSharding(mattrs.sharding_mesh, P(*shard_axes)))
        return value

    def per_shard(f, in_specs, out_specs):
        # run f on each device's block (table lookups and scatters need the local indices)
        if shard_axes:
            return shard_map(f, mesh=mattrs.sharding_mesh, in_specs=in_specs, out_specs=out_specs)
        return f

    # a cached kernel: mattrs.create builds a new shard_map at each call, which misses the compilation cache
    zero_mesh = jax.jit(lambda: constrain(jnp.zeros(real_shape, dtype=rdtype)))

    # --- Polynomials of the unit vector: {(a, b, c): coefficient} for x^a y^b z^c ---

    def poly_mul(*polys):
        # multiply polynomials
        result = {(0, 0, 0): 1.}
        for poly in polys:
            product = {}
            for powers1, value1 in result.items():
                for powers2, value2 in poly.items():
                    powers = tuple(a + b for a, b in zip(powers1, powers2))
                    product[powers] = product.get(powers, 0.) + value1 * value2
            result = product
        return result

    def poly_add(*polys):
        # add polynomials
        result = {}
        for poly in polys:
            for powers, value in poly.items():
                result[powers] = result.get(powers, 0.) + value
        return result

    def poly_scale(poly, factor):
        # scale polynomials
        return {powers: factor * value for powers, value in poly.items()}

    def poly_const(value):
        return {(0, 0, 0): value}

    def poly_legendre(ell, n):
        # L_ell(unit . n): expand each power (n . unit)^j with the multinomial theorem
        result = {}
        # L_ell(mu) = sum_j cj mu^j (power-series coefficients of the Legendre polynomial)
        for j, cj in enumerate(np.polynomial.legendre.leg2poly(np.eye(ell + 1)[ell])):
            # (n . unit)^j = sum_{a + b + c = j} j! / (a! b! c!) (n_x x)^a (n_y y)^b (n_z z)^c
            for a in range(j + 1):
                for b in range(j + 1 - a):
                    c = j - a - b
                    multinomial = factorial(j) / (factorial(a) * factorial(b) * factorial(c))
                    result = poly_add(result, {(a, b, c): cj * multinomial * n[0]**a * n[1]**b * n[2]**c})
        return result

    def poly_key(poly):
        # hashable form, to group identical selection weightings
        return tuple(sorted((powers, value) for powers, value in poly.items() if value))

    # Each kernel takes its polynomials as coefficients over a fixed list of monomials, one list per variable:
    # 'x' the position (selection weightings), 's' the separation (accumulators), 'k' the wavevector (shells, outputs)
    ellmax_out = max(output_ells)
    ellmax_theory = max(ell if np.ndim(ell) == 0 else ell[0] for ell in theory_ells)  # 'firstpoint' columns are (ell, wide-angle order)
    # maximum degree per variable ('x', 's', 'k'):
    # - global: unweighted selections; s-hat carries L_ell'(s-hat . n) ('infinite'); k-hat the output L_ell and the theory L_ell'
    # - firstpoint: x-hat carries the output Y_lm times the theory Y_ell'm1; s-hat Y_ell'm1 ('infinite'); k-hat either harmonic
    # - local: x-hat carries the output Y_lm times a leg harmonic (ell1 <= 2); s-hat and k-hat the product harmonics Y_pmp (p <= 4)
    degrees = {'global': (0, ellmax_theory, max(ellmax_out, ellmax_theory)),
               'firstpoint': (ellmax_out + ellmax_theory, ellmax_theory, max(ellmax_out, ellmax_theory)),
               'local': (ellmax_out + 2, 4, max(ellmax_out, 4))}[theory_los]
    # all x^a y^b z^c with a + b + c <= degree (a harmonic of degree ell has terms of degree ell, ell - 2, ...)
    monomials = {variable: [(a, b, c) for a in range(degree + 1) for b in range(degree + 1 - a) for c in range(degree + 1 - a - b)]
                 for variable, degree in zip('xsk', degrees)}

    def poly_coefficients(poly, variable):
        # dense coefficient vector over monomials[variable], 0 for absent monomials; poly may be a dict or its poly_key
        return jnp.asarray([dict(poly).get(powers, 0.) for powers in monomials[variable]], dtype=rdtype)

    def poly_evaluate(coefficients, variable, vec):
        # value at each point of the polynomial of the unit vector along vec (0 at the origin)
        norm = jnp.sqrt(sum(xx**2 for xx in vec))
        unit = [jnp.where(norm == 0., 0., xx / jnp.where(norm == 0., 1., norm)) for xx in vec]
        maxdegree = max(map(sum, monomials[variable]))
        # powers[axis][a] = unit[axis]^a, a = 0..maxdegree (sparse arrays: broadcast only in the final sum)
        powers = []
        for xx in unit:
            powers.append([jnp.ones_like(xx)])
            for _ in range(maxdegree):
                powers[-1].append(powers[-1][-1] * xx)
        # sum_i coefficients[i] x^a y^b z^c
        return sum(coefficients[i] * powers[0][a] * powers[1][b] * powers[2][c] for i, (a, b, c) in enumerate(monomials[variable]))

    # --- Radial tables: with the same spacing along all axes, |s| and |k| depend only on the integer i^2 + j^2 + k^2 ---
    # (the output binning goes through such a table too, inside ``bin``)

    if same_spacing:
        # number of possible i^2 + j^2 + k^2: indices run over -n/2 .. n/2 along each axis
        nsquared = int(sum((np.asarray(mattrs.meshsize) // 2)**2)) + 1
        s_table = np.sqrt(np.arange(nsquared, dtype='f8')).astype(rdtype) * cellsize[0]  # |s| of each i^2 + j^2 + k^2
        k_table = np.sqrt(np.arange(nsquared, dtype='f8')).astype(rdtype) * kfun[0]  # |k| of each i^2 + j^2 + k^2

        def squared_index(variable, shape):
            # i^2 + j^2 + k^2 on the separation ('s') or wavevector ('k') mesh
            vec = mattrs.kcoords(kind='index', sparse=True) if variable == 'k' else mattrs.xcoords(kind='sepindex', sparse=True)
            index = sum(jnp.rint(xx).astype('i4')**2 for xx in vec)  # rint: the signed indices are computed in floating point
            return constrain(jnp.broadcast_to(index, shape))  # broadcast in the jitted kernel, laid out like the meshes

        # table[index] on each block (the table is replicated, the index sharded)
        table_lookup = per_shard(lambda index, table: table[index], (P(*shard_axes), P()), P(*shard_axes))

        def tables_dot_meshes(index, tables, *meshes):
            # sum_i tables[i][index] * meshes[i], in one pass over each block (no table mesh is materialized)
            f = lambda index, tables, *meshes: sum(table[index] * mesh for table, mesh in zip(tables, meshes))
            return per_shard(f, (P(*shard_axes), P()) + (P(*shard_axes),) * len(meshes), P(*shard_axes))(index, tables, *meshes)

    # --- Outputs: groups of output multipoles read from one FFT ---
    # each entry: index of the output multipole, its k-hat polynomial, parity (imaginary part for odd ell),
    # and whether to drop k = 0

    if theory_los == 'global':
        n = np.asarray(los_vector, dtype='f8')  # line-of-sight unit vector

        # global line of sight: the selections carry no output weighting, so all output multipoles read the same field (one group);
        # (2 ell + 1) L_ell(mu), as the estimator bins it (odd ell: the imaginary part)
        output_groups = [[dict(ill=ill, kpoly=poly_scale(poly_legendre(ell, n), 2 * ell + 1), odd=ell % 2, remove_zero=True) for ill, ell in enumerate(output_ells)]]
    else:
        # local line of sight: one group per output harmonic Y_lm, 4 pi Y_lm(k-hat) Y_lm(x-hat) summing to (2 ell + 1) L_ell;
        # Y_lm(x-hat) weights the first selection, so each harmonic has its own accumulators
        output_groups = [[dict(ill=ill, kpoly=poly_scale(get_Ylm(ell, m, real=True, as_poly=True), four_pi), odd=ell % 2, remove_zero=ell == 0)]
                         for ill, ell in enumerate(output_ells) for m in range(-ell, ell + 1)]

    # --- Local theory line of sight: the theory P(k, mu1, mu2) = sum_{ell1, ell2} A_ell1ell2 L_ell1(mu1) L_ell2(mu2) ---
    # each theory column a plane-parallel multipole (A from the Cholesky decomposition of the Gaussian mock, see the notes) or a leg pair
    # (ell1, ell2), see _get_local_theory_coefficients (legs swapped with the meshes); the two legs' harmonics multiply into L_p, p = 0, 2, 4

    if theory_los == 'local':
        leg_pairs = [{} for _ in theory_ells]  # per theory column, {p: [(ell1, ell2, coeff)]}
        for (ell1, ell2), coefficients in _get_local_theory_coefficients(theory_ells, swap=swap).items():
            for icol, coeff in coefficients:  # weight of this leg pair in theory column icol
                for p in (0, 2, 4):
                    # keep p only where L_ell1 L_ell2 has a component (triangle rule and parity, through the m = 0 Gaunt coefficient)
                    if coeff and real_gaunt((p, 0), (ell1, 0), (ell2, 0)):
                        leg_pairs[icol].setdefault(p, []).append((ell1, ell2, coeff))

    # --- Bases, per theory column ---
    # order: top-hat order p ('infinite'); s_power: power of s in the accumulator (wide angle);
    # mesh theory only: the shell's k-hat polynomial (harmonic (p, mp) for the local line of sight), and modes
    # among 'all', 'nonzero' (without k = 0), 'zero' (k = 0 only). Shells are half-open, [k0, k1): each mode is in one input bin

    bases = []
    for icol, theory_ell in enumerate(theory_ells):
        if theory_los == 'global':
            # one basis: L_ell'(k-hat . n) on the shell (with 'infinite', L_ell'(s-hat . n) is in the accumulator instead)
            bases.append([dict(order=theory_ell, s_power=0, kpoly=poly_legendre(theory_ell, n), modes='all')])
        elif theory_los == 'firstpoint':
            theory_ell, wide_angle = theory_ell
            if infinite:  # one top hat of order ell'; the harmonics Y_ell'm1(s-hat) all go into a single accumulator
                bases.append([dict(order=theory_ell, s_power=wide_angle)])
            else:  # one per harmonic of the theory multipole
                bases.append([dict(order=theory_ell, s_power=wide_angle, kpoly=get_Ylm(theory_ell, m, real=True, as_poly=True), modes='all')
                              for m in range(-theory_ell, theory_ell + 1)])
        elif infinite:  # one top hat per p (its harmonics Y_pmp(s-hat) summed in the accumulator)
            bases.append([dict(order=p, s_power=0) for p in sorted(leg_pairs[icol])])
        else:
            # one per harmonic Y_pmp; plus the k = 0 mode, where k-hat is undefined: the harmonics reduce to constants,
            # whose product is not the Gaunt sum
            bases.append([dict(order=p, s_power=0, harmonic=(p, mp), kpoly=get_Ylm(p, mp, real=True, as_poly=True), modes='nonzero')
                          for p in sorted(leg_pairs[icol]) for mp in range(-p, p + 1)]
                         + [dict(order=0, s_power=0, kpoly=poly_const(1.), modes='zero')])

    # --- Q stage: the accumulators of one output group, theory column and subset of bases ---

    def get_q_terms(group, icol, basis_indices):
        # The accumulator of basis b is a sum of terms, one per pair of selection weightings (w1, w2):
        #   Q_b(s) = sum_{w1, w2} S_b^{w1 w2}(s-hat) |s|^s_power IFFT[conj(FFT(W1 w1)) FFT(W2 w2)](s)
        # - W1, W2: the two selections; w1, w2: their weightings, each a polynomial of x-hat (harmonics of the output multipole,
        #   and of the theory line of sight for 'firstpoint' and 'local') times |x|^(-power) (wide angle).
        # - S_b^{w1 w2}(s-hat): the angular factor of the term in separation, a polynomial of s-hat ('spoly' below), which
        #   multiplies the correlation of the two weighted selections:
        #     mesh theory: a constant (the angular dependence on k-hat sits in the basis): 1 (global), 4 pi / (2 ell' + 1)
        #       (firstpoint), the normalized Gaunt coefficient of the basis harmonic Y_pmp (local);
        #     'infinite': the harmonic of s-hat the radial top hat T_p(s) cannot carry: L_ell'(s-hat . n) (global),
        #       4 pi / (2 ell' + 1) Y_ell'm1(s-hat) (firstpoint), the normalized Gaunt sum over Y_pmp(s-hat) (local).
        #   No factor of N, V or dV: those are in the normalizations above.
        # Returned as {w1: {w2: {position of b in basis_indices: S_b^{w1 w2}}}}, each weighting as (x-hat polynomial key, power of 1/|x|);
        # w2 = None for the bare second selection, whose FFT is cached.
        terms = {}

        def add_term(weight1, weight2, position, spoly):
            # terms with the same pair of weightings share one correlation: their s-hat polynomials add up
            spolys = terms.setdefault(weight1, {}).setdefault(weight2, {})
            spolys[position] = poly_add(spolys.get(position, {}), spoly)

        unit_weight = (poly_key(poly_const(1.)), 0)  # the selection itself, no weighting
        if theory_los == 'global':
            # one term: the cross-correlation of the selections, times L_ell'(s-hat . n) with 'infinite'
            spoly = poly_legendre(theory_ells[icol], n) if infinite else poly_const(1.)
            add_term(unit_weight, unit_weight, 0, spoly)
            return terms

        output_ylm = poly_scale(group[0]['kpoly'], 1. / four_pi)  # Y_lm of the output harmonic, weighting the first selection
        if theory_los == 'firstpoint':
            # the theory's L_ell'(k-hat . x1-hat) = 4 pi / (2 ell' + 1) sum_m1 Y_ell'm1(k-hat) Y_ell'm1(x1-hat)
            theory_ell, wide_angle = theory_ells[icol]
            norm = four_pi / (2 * theory_ell + 1)
            for m1 in range(-theory_ell, theory_ell + 1):
                # first selection weighted by Y_lm(x1-hat) Y_ell'm1(x1-hat) / |x1|^wide_angle; the second one bare
                weight1 = (poly_key(poly_mul(output_ylm, get_Ylm(theory_ell, m1, real=True, as_poly=True))), wide_angle)
                if infinite:  # one accumulator, with Y_ell'm1(s-hat) folded in
                    add_term(weight1, None, 0, poly_scale(get_Ylm(theory_ell, m1, real=True, as_poly=True), norm))
                elif m1 + theory_ell in basis_indices:  # one accumulator per harmonic, Y_ell'm1(k-hat) in its basis
                    add_term(weight1, None, basis_indices.index(m1 + theory_ell), poly_const(norm))
            return terms

        # local: L_ell1(k-hat . x1-hat) L_ell2(k-hat . x2-hat) with both expanded in harmonics, each with its selection
        for position, basis_index in enumerate(basis_indices):
            basis = bases[icol][basis_index]
            if infinite or basis['modes'] != 'zero':
                pairs = leg_pairs[icol][basis['order']]  # the leg pairs whose product has a component of order p
            else:  # the k = 0 mode takes every pair of the theory column
                pairs = sorted({pair for p in leg_pairs[icol] for pair in leg_pairs[icol][p]})
            for ell1, ell2, coeff in pairs:
                # addition theorem on each leg: L_ell(k-hat . x-hat) = 4 pi / (2 ell + 1) sum_m Y_ellm(k-hat) Y_ellm(x-hat)
                norm = coeff * four_pi**2 / ((2 * ell1 + 1) * (2 * ell2 + 1))
                for m1, m2 in itertools.product(range(-ell1, ell1 + 1), range(-ell2, ell2 + 1)):
                    if infinite:
                        # Y_ell1m1(k-hat) Y_ell2m2(k-hat) = sum_mp gaunt Y_pmp(k-hat), carried by Y_pmp(s-hat) in the accumulator
                        p = basis['order']
                        spoly = poly_add(*[poly_scale(get_Ylm(p, mp, real=True, as_poly=True), norm * real_gaunt((p, mp), (ell1, m1), (ell2, m2))) for mp in range(-p, p + 1)])
                    elif basis['modes'] == 'zero':
                        # at k = 0: the product of the two harmonics' constant terms
                        spoly = poly_const(norm * get_Ylm(ell1, m1, real=True, as_poly=True).get((0, 0, 0), 0.) * get_Ylm(ell2, m2, real=True, as_poly=True).get((0, 0, 0), 0.))
                    else:
                        # the Gaunt coefficient of this basis harmonic Y_pmp(k-hat)
                        spoly = poly_const(norm * real_gaunt(basis['harmonic'], (ell1, m1), (ell2, m2)))
                    if any(spoly.values()):  # skip vanishing Gaunt coefficients
                        # first selection weighted by Y_lm(x1-hat) Y_ell1m1(x1-hat), second by Y_ell2m2(x2-hat)
                        weight1 = (poly_key(poly_mul(output_ylm, get_Ylm(ell1, m1, real=True, as_poly=True))), 0)
                        weight2 = (poly_key(get_Ylm(ell2, m2, real=True, as_poly=True)), 0)
                        add_term(weight1, weight2, position, spoly)
        return terms

    @partial(jax.jit, static_argnames=('xpower',))
    def fft_weighted_selection(selection, xcoefficients, xpower=0):
        # FFT[W(x) w(x-hat) / |x|^xpower]
        xvec = mattrs.xcoords(sparse=True)
        weighted = selection * poly_evaluate(xcoefficients, 'x', xvec)
        if xpower:
            weighted = weighted * jnp.sqrt(sum(xx**2 for xx in xvec))**(-xpower)
        return mattrs.r2c(weighted)

    @partial(jax.jit, static_argnames=('s_powers',), donate_argnums=(0,))
    def accumulate(accumulators, fft1, fft2, scoefficients, s_powers=()):
        # Q_b += S_b(s-hat) |s|^s_power IFFT[conj(fft1) fft2], for one term (w1, w2) (see get_q_terms); the estimator's conj(delta1) delta2:
        # the mirrored correlation, IFFT[fft1 conj(fft2)], would flip the sign of odd multipoles in a cross-correlation
        correlation = mattrs.c2r(fft1.conj() * fft2)
        svec = mattrs.xcoords(kind='separation', sparse=True)  # separation coordinates, wrapped around 0
        snorm = jnp.sqrt(sum(xx**2 for xx in svec))
        # the input accumulators are donated: updated in place
        return tuple(accumulator + poly_evaluate(scoefficients[i], 's', svec) * snorm**s_power * correlation
                     for i, (accumulator, s_power) in enumerate(zip(accumulators, s_powers)))

    @partial(jax.jit, static_argnames=('s_powers',))
    def periodic_accumulators(scoefficients, s_powers=()):
        # periodic box: no selection, the accumulators are the s-hat polynomials times the correlation of unit selections
        svec = mattrs.xcoords(kind='separation', sparse=True)
        snorm = jnp.sqrt(sum(xx**2 for xx in svec))
        return tuple(constrain(jnp.broadcast_to(periodic_correlation * poly_evaluate(scoefficients[i], 's', svec) * snorm**s_power, real_shape).astype(rdtype))
                     for i, s_power in enumerate(s_powers))

    def selection_fft(iselection, weight):
        # FFT of selection iselection (0: first, 1: second) with the weighting (x-hat polynomial key, power of 1/|x|)
        if weight is None: return selection2_fft  # cached
        xpoly_key, xpower = weight
        return sync(fft_weighted_selection(selections[iselection], poly_coefficients(xpoly_key, 'x'), xpower=xpower))

    def get_accumulators(group, icol, basis_indices):
        # the accumulators Q_b(s), one real mesh per basis in basis_indices
        s_powers = tuple(bases[icol][basis_index]['s_power'] for basis_index in basis_indices)
        terms = get_q_terms(group, icol, basis_indices)
        if periodic:  # a single term, with no selection
            spolys = next(iter(next(iter(terms.values())).values()))  # {position: s-hat polynomial} of that term
            scoefficients = jnp.stack([poly_coefficients(spolys.get(position, {}), 's') for position in range(len(basis_indices))])
            return periodic_accumulators(scoefficients, s_powers=s_powers)
        accumulators = tuple(zero_mesh() for _ in basis_indices)
        # loop over first-selection weightings outside: one FFT of each, reused by all its second-selection weightings
        for weight1, terms1 in terms.items():
            fft1 = selection_fft(0, weight1)
            for weight2, spolys in terms1.items():
                # update only the accumulators this term feeds: the Gaunt coefficients leave most of them untouched
                fed = sorted(spolys)
                updated = sync(accumulate(tuple(accumulators[position] for position in fed), fft1, selection_fft(1, weight2),
                                          jnp.stack([poly_coefficients(spolys[position], 's') for position in fed]),
                                          s_powers=tuple(s_powers[position] for position in fed)))
                # put the updated accumulators back in place, the others unchanged
                accumulators = tuple(updated[fed.index(position)] if position in fed else accumulator for position, accumulator in enumerate(accumulators))
        return accumulators

    # --- Per input bin: one jitted call each (inside a scan, XLA hoists the loop-invariant gathers and materializes them) ---

    def tophat(order, edge, s):
        # top hat of the input bin in configuration space, the exact Bessel integral over the bin, times tophat_scale; for a theory
        # constant in bins, edge = (bin edges (n, 2), values (n,)): the sum of the top hats of its bins weighted by its values (one bin at a time)
        if isinstance(edge, tuple):
            # scan over (edges, value) of each theory bin: one bin's Bessel temporaries at a time
            def add(total, bin_value):
                return total + bin_value[1] * BesselIntegral(bin_value[0], s, ell=order, edges=True, method='exact', mode='backward').w[..., 0], None
            return tophat_scale * jax.lax.scan(add, jnp.zeros_like(s), edge)[0]
        return tophat_scale * BesselIntegral(edge, s, ell=order, edges=True, method='exact', mode='backward').w[..., 0]

    @partial(jax.jit, static_argnames=('orders',))
    def apply_tophats(accumulators, edge, orders=()):
        # 'infinite': sum_b T_p(s) Q_b(s)
        if same_spacing:
            # top hats evaluated on the |s| table only, shape (len(orders), nsquared), then gathered per cell
            tables = jnp.stack([tophat(order, edge, s_table).astype(rdtype) for order in orders])
            return tables_dot_meshes(squared_index('s', real_shape), tables, *accumulators)
        # not the same spacing along all axes: slab by slab, as the exact top hat is not fused and takes ~50 meshes of temporaries at once
        snorm = jnp.broadcast_to(jnp.sqrt(sum(xx**2 for xx in mattrs.xcoords(kind='separation', sparse=True))), real_shape)
        # lax.map over the first axis: args = (|s| slab, accumulator slabs...)
        return jax.lax.map(lambda args: sum(tophat(order, edge, args[0]) * accumulator for order, accumulator in zip(orders, args[1:])),
                           (snorm,) + tuple(accumulators))

    def select_modes(knorm, modes):
        # the modes a basis covers: k = 0 only ('zero'), all but k = 0 ('nonzero'), else all
        if modes == 'zero': return knorm == 0.
        if modes == 'nonzero': return knorm > 0.
        return jnp.ones_like(knorm, dtype=bool)

    @partial(jax.jit, static_argnames=('modes',))
    def basis_mesh(kcoefficients, kedges, values, modes='all'):
        # mesh theory: the Fourier modes of a basis, each carrying the value of the bin [k0, k1) of kedges (nbins, 2) containing |k|
        # (0 outside all bins), i.e. sum_bins value x shell, times a k-hat polynomial: an input bin is one bin of value 1, the theory
        # (theory_values) its bins and values. kedges, values are arguments, so that one compilation serves every input bin
        def radial(knorm):
            index = jnp.clip(jnp.searchsorted(kedges[:, 0], knorm, side='right') - 1, 0, len(kedges) - 1)  # last bin starting at or below |k|
            inside = (knorm >= kedges[index, 0]) & (knorm < kedges[index, 1]) & select_modes(knorm, modes)
            return jnp.where(inside, values[index], 0.).astype(rdtype)
        if same_spacing:  # on the table of i^2 + j^2 + k^2, gathered per mode
            radial_values = table_lookup(squared_index('k', complex_shape), radial(k_table))
        else:
            radial_values = radial(jnp.sqrt(sum(kk**2 for kk in mattrs.kcoords(sparse=True))))
        return (radial_values * poly_evaluate(kcoefficients, 'k', mattrs.kcoords(sparse=True))).astype(mattrs.cdtype)


    apply_bases = jax.jit(lambda basis_meshes, accumulators: sum(basis * accumulator for basis, accumulator in zip(basis_meshes, accumulators)))  # sum_b B_b(s) Q_b(s)

    @partial(jax.jit, static_argnames=('odds', 'remove_zeros', 'transform'))
    def bin_outputs(field, kcoefficients, scales, bin, odds=(), remove_zeros=(), transform=True):
        # for each output multipole of the group: bin_k[K(k-hat) FFT(field)] (field already in Fourier space if not transform);
        # bin is an argument, not a closure, so that its arrays are not baked into the compiled kernel
        fourier = mattrs.r2c(field) if transform else field
        results = []
        for kc, scale, odd, remove_zero in zip(kcoefficients, scales, odds, remove_zeros):
            # scale: the output normalization rnorm of this multipole; odd multipoles are imaginary
            value = poly_evaluate(kc, 'k', mattrs.kcoords(sparse=True)) * fourier
            results.append(scale * bin(value.imag if odd else value.real, remove_zero=remove_zero))
        return jnp.stack(results)

    # --- Memory plan: how many output groups share a pass (and its bases), and how many bases per pass ---
    # In real meshes per device: the accumulators of the groups in a pass, the bases kept for one input bin (mesh theory),
    # and the peak of one FFT stage (input, output, workspace; c2r also copies its input), with one mesh of margin.
    # Sharing bases between groups only pays for the mesh theory ('infinite' bases cost nothing).

    complex_cost = 1 if mattrs.is_hermitian else 2  # a complex mesh on jaxdecomp's full layout is two real ones
    fixed_cost = (complex_cost if theory_los == 'firstpoint' else 0)  # the cached FFT of the second selection
    # peak of one stage: the Q stage (two selection FFTs + correlation) or the per-bin stage (top hats; or a basis IFFT and the output FFT)
    fixed_cost += max(3 * complex_cost + 1, 1 + 2 * complex_cost if infinite else 2 + 3 * complex_cost)
    # start from the most that could share a pass, then shrink to what fits
    groups_per_pass = 1 if infinite else len(output_groups)
    if max_groups_per_pass is not None: groups_per_pass = min(groups_per_pass, max_groups_per_pass)
    bases_per_pass = max(len(column_bases) for column_bases in bases)
    device = jax.local_devices()[0]
    stats = device.memory_stats() if device.platform != 'cpu' else None  # no plan on CPU: everything in one pass
    if stats and stats.get('bytes_limit', 0):
        mesh_bytes = ncells * jnp.dtype(rdtype).itemsize / max(mattrs.sharding_mesh.devices.size, 1)  # one real mesh, per device
        free_meshes = memory_margin * (stats['bytes_limit'] - stats['bytes_in_use']) / mesh_bytes - 1.  # minus one mesh of margin

        def fits(groups_per_pass, bases_per_pass):
            # accumulators (groups x bases) + bases of one input bin (mesh theory) + fixed cost
            return groups_per_pass * bases_per_pass + (0 if infinite else bases_per_pass) + fixed_cost <= free_meshes

        # shrink groups first (fewer groups per pass only repeats the bases), then bases (more passes, more Q stages)
        while groups_per_pass > 1 and not fits(groups_per_pass, bases_per_pass): groups_per_pass -= 1
        while bases_per_pass > 1 and not fits(groups_per_pass, bases_per_pass): bases_per_pass -= 1
        if jax.process_count() > 1:  # all processes must take the same plan, or the collectives deadlock
            from jax.experimental import multihost_utils
            plan = multihost_utils.broadcast_one_to_all(np.array([groups_per_pass, bases_per_pass], dtype='i4'))
            groups_per_pass, bases_per_pass = (int(x) for x in plan)
    logging.getLogger('compute_mesh2_spectrum_window').info(
        f'{theory_los} theory line of sight, {"infinite" if infinite else "mesh"} theory: '
        f'{groups_per_pass} output group(s) x {bases_per_pass} basis(es) per pass, same spacing: {same_spacing}.')

    # --- Run: theory column by theory column, pass by pass, input bin by input bin ---

    # 'firstpoint': the second selection is never weighted, its FFT is computed once
    selection2_fft = sync(fft_weighted_selection(selections[1], poly_coefficients(poly_const(1.), 'x'))) if theory_los == 'firstpoint' else None
    if theory_values is not None:
        # the theory itself: one "input bin" per theory column, whose basis carries the column's values in the bins of theory_edges
        input_edges = [None]  # a single pseudo input bin; the result is one column per theory column
        theory_bins = np.asarray(theory_edges)
        ptheory = [np.asarray(values) for values in theory_values]
        if theory_bins.ndim != 2 or theory_bins.shape[1] != 2 or any(values.shape != theory_bins.shape[:1] for values in ptheory):
            raise ValueError('theory_values: one value per bin of theory_edges, of shape (nbins, 2)')
        order = np.argsort(theory_bins[:, 0], kind='stable')  # sorted by left edge, for the bin search in basis_mesh
        theory_bins = jnp.asarray(theory_bins[order], dtype=rdtype)
        ptheory = [jnp.asarray(values[order], dtype=rdtype) for values in ptheory]
    else:
        input_edges = [jnp.asarray(edge, dtype=rdtype) for edge in np.asarray(theory_edges)]  # (k0, k1) of each input bin
    ninputs = len(input_edges)

    unit_value = jnp.ones(1, dtype=rdtype)  # the value of an input bin

    # periodic box with the mesh theory: FFT[Q B] = FFT[periodic_correlation IFFT(shell)] = periodic_correlation shell, binned with no FFT
    direct = periodic and not infinite
    # direct, with input bins on the output bins: each input bin feeds only its own output bin (the window is diagonal),
    # so all input bins go in one basis mesh, each with value 1, and output bin j fills the row of its input bin
    diagonal = None
    if direct and theory_values is None:
        edgesin, edgesout = np.asarray(theory_edges), np.asarray(bin.edges)
        mask_in = np.all(edgesin >= edgesout[0], axis=-1) & np.all(edgesin <= edgesout[-1], axis=-1)
        mask_out = np.all(edgesout >= edgesin[0], axis=-1) & np.all(edgesout <= edgesin[-1], axis=-1)
        if mask_out.sum() == mask_in.sum() and np.allclose(edgesin[mask_in], edgesout[mask_out]):
            diagonal = (np.flatnonzero(mask_in), np.flatnonzero(mask_out))  # matching input and output bin indices
            input_edges = [None]  # one pass over all input bins
            diagonal_bins = jnp.asarray(edgesout[mask_out], dtype=rdtype)  # the output edges: modes fall where the output binning puts them
            diagonal_values = jnp.ones(len(diagonal_bins), dtype=rdtype)

    # (theory columns, input bins, output multipoles x output bins), on the host; complex to hold odd multipoles as imaginary parts
    wmat = np.zeros((len(theory_ells), ninputs, len(output_ells) * nbins_out), dtype=np.complex128)

    def split(n, size):  # 0, ..., n - 1 in ceil(n / size) chunks
        return [list(chunk) for chunk in np.array_split(np.arange(n), -(-n // size))]

    # a pass: one theory column, a chunk of its bases, a chunk of output groups (their accumulators fit in memory together)
    passes = [(icol, basis_indices, group_indices) for icol in range(len(theory_ells))
              for basis_indices in split(len(bases[icol]), bases_per_pass) for group_indices in split(len(output_groups), groups_per_pass)]
    if pbar:
        from tqdm import tqdm
        passes = tqdm(passes)

    for icol, basis_indices, group_indices in passes:
        pass_bases = [bases[icol][basis_index] for basis_index in basis_indices]
        # Q stage, once per pass: the accumulators do not depend on the input bin
        accumulators = {} if direct else {igroup: get_accumulators(output_groups[igroup], icol, basis_indices) for igroup in group_indices}
        # arguments of bin_outputs per group, prepared once per pass
        output_args = {}
        for igroup in group_indices:
            group = output_groups[igroup]
            kcoefficients = jnp.stack([poly_coefficients(entry['kpoly'], 'k') for entry in group])
            scales = jnp.asarray([rnorm[entry['ill']] for entry in group], dtype=rdtype)
            options = dict(odds=tuple(int(entry['odd']) for entry in group), remove_zeros=tuple(bool(entry['remove_zero']) for entry in group))
            output_args[igroup] = (kcoefficients, scales, options)

        for iedge, edge in enumerate(input_edges):
            # the bins the bases carry, and their values: the theory of column icol, all input bins (diagonal), or the input bin, with value 1
            if theory_values is not None: kedges, values = theory_bins, ptheory[icol]
            elif diagonal is not None: kedges, values = diagonal_bins, diagonal_values
            else: kedges, values = edge[None], unit_value
            if direct:  # one basis (global line of sight), the shell itself
                fourier = sync(basis_mesh(poly_coefficients(pass_bases[0]['kpoly'], 'k'), kedges, values, modes=pass_bases[0]['modes']))
            elif not infinite:  # the bases of this input bin, shared by the output groups of the pass
                basis_meshes = [sync(mattrs.c2r(basis_mesh(poly_coefficients(basis['kpoly'], 'k'), kedges, values, modes=basis['modes'])))
                                for basis in pass_bases]
            for igroup in group_indices:
                kcoefficients, scales, options = output_args[igroup]
                if direct:
                    result = bin_outputs(fourier, kcoefficients, periodic_correlation * scales, bin, transform=False, **options)
                elif infinite:  # sum_b T_p(s) Q_b(s), then its FFT binned
                    # mean: the theory's bins weighted by its values; window: the input bin
                    tophat_edge = (kedges, values) if theory_values is not None else edge
                    field = sync(apply_tophats(accumulators[igroup], tophat_edge, orders=tuple(basis['order'] for basis in pass_bases)))
                    result = bin_outputs(field, kcoefficients, scales, bin, **options)
                else:  # sum_b B_b(s) Q_b(s), then its FFT binned
                    field = sync(apply_bases(basis_meshes, accumulators[igroup]))
                    result = bin_outputs(field, kcoefficients, scales, bin, **options)
                result = np.asarray(sync(result))  # (multipoles in the group, output bins), to the host
                # bases and passes add up: odd multipoles are kept as imaginary parts (selected by the caller)
                for entry, value in zip(output_groups[igroup], result):
                    value = 1j * value if entry['odd'] else value
                    if diagonal is not None:  # output bin j to the row of its input bin
                        rows_in, bins_out = diagonal
                        wmat[icol, rows_in, entry['ill'] * nbins_out + bins_out] += value[bins_out]
                    else:
                        wmat[icol, iedge, entry['ill'] * nbins_out:(entry['ill'] + 1) * nbins_out] += value
    # (output multipoles x output bins, theory columns x input bins)
    return wmat.reshape(-1, wmat.shape[-1]).T


def compute_mesh2_spectrum_window(*meshes: RealMeshField | ComplexMeshField | MeshAttrs, edgesin: np.ndarray, ellsin: tuple=None,
                                  bin: BinMesh2SpectrumPoles=None, los: str | np.ndarray='z', pbar=False, norm=None, flags=tuple()) -> WindowMatrix:
    r"""
    Compute the power spectrum window matrix from mesh.

    Parameters
    ----------
    meshes : RealMeshField, ComplexMeshField, MeshAttrs
        Input mesh(es).
        A :class:`MeshAttrs` instance can be directly provided, in case the selection function is trivial (constant).
    edgesin : np.ndarray, ObservableTree
        Input bin edges, of shape (nbins + 1,) or (nbins, 2); or a theory :class:`ObservableTree`, whose edges and multipoles are used.
    ellsin : tuple, list
        Input multipole orders. For a local line of sight (``los`` 'firstpoint', 'local' or 'endpoint'), the theory
        line of sight defaults to the first point, with optional wide-angle orders ``(ell, n)``;
        pass ``(ellsin, 'local')`` for the local (end point) theory line of sight.
    bin : BinMesh2SpectrumPoles
        Output binning.
    los : str, array, default='z'
        If ``los`` is 'firstpoint' or 'local' (resp. 'endpoint'), use local (varying) first point (resp. end point) line-of-sight.
        Else, may be 'x', 'y' or 'z', for one of the Cartesian axes.
        Else, a 3-vector.
    pbar : bool, optional
        Whether to show a progress bar.
    norm : float, array, optional
        Normalization of the spectrum (one value, or one per output multipole); default: that of the mesh,
        ``meshsize.prod() / cellsize.prod()``.
    flags : tuple, optional
        - "infinite": each input bin is the exact top hat of the theory, transformed analytically to configuration
          space ("infinite" resolution); the output binning stays exact over the mesh modes.
        - else (default): each input bin is the shell of mesh modes in the bin, i.e. the theory is defined on the mesh.
          Useful for control variate estimates.

    Returns
    -------
    wmat : WindowMatrix
    """
    unknown = set(flags) - {'infinite'}
    if unknown:
        raise ValueError(f'unknown flags {unknown}; the only one is "infinite"')
    infinite = 'infinite' in flags

    meshes, fields = _format_meshes(*meshes)
    periodic = isinstance(meshes[0], MeshAttrs)
    if periodic: assert fields[1] == fields[0]
    mattrs = meshes[0] if periodic else meshes[0].attrs
    rdtype = mattrs.rdtype

    mesh_norm = mattrs.meshsize.prod(dtype=rdtype) / mattrs.cellsize.prod()
    if norm is None: norm = mesh_norm
    norm = jnp.array(norm)
    if norm.ndim <= 1:
        norm = norm * jnp.ones(len(bin.ells), dtype=rdtype)
    rnorm = mesh_norm / norm / mattrs.meshsize.prod(dtype=rdtype)

    los, vlos, swap = _format_los(los, ndim=mattrs.ndim)
    ells = bin.ells

    if isinstance(edgesin, ObservableTree):
        ellsin = edgesin.ells
        edgesin = next(iter(edgesin)).edges('k')
    else:
        edgesin = np.asarray(edgesin)
        if edgesin.ndim != 2:
            edgesin = np.column_stack([edgesin[:-1], edgesin[1:]])

    # Theory line of sight: global, or for a local measured line of sight the first point (with wide-angle orders) or local
    theory_los = 'global'
    if vlos is None:
        theory_los = 'firstpoint'
        if len(ellsin) == 2 and isinstance(ellsin[1], str):
            ellsin, theory_los = ellsin
        if theory_los not in ['firstpoint', 'local']:
            raise NotImplementedError(f'theory los {theory_los} not implemented')
    if np.ndim(ellsin) == 0: ellsin = (ellsin,)
    ellsin = list(ellsin)
    if theory_los == 'firstpoint':
        ellsin = [ellin if isinstance(ellin, tuple) else (ellin, 0) for ellin in ellsin]

    # Selections as real meshes, line-of-sight leg first; a periodic box has none (constant for a local line of sight)
    if periodic:
        selections = None if theory_los == 'global' else [mattrs.create(kind='real', fill=1.).value] * 2
    else:
        if swap: meshes = meshes[::-1]
        selections = [mesh.value if isinstance(mesh, RealMeshField) else mesh.c2r().value for mesh in meshes[:1 if fields[1] == fields[0] else 2]]
        selections = selections * (2 // len(selections))  # the same array twice for an auto-correlation
    del meshes

    wmat = _compute_mesh2_spectrum_window_mesh(theory_los, mattrs, selections, bin, ellsin, edgesin, rnorm, los_vector=vlos, infinite=infinite, pbar=pbar, swap=swap)
    wmat = np.array(wmat)
    observable, start = [], 0
    for ill, ell in enumerate(ells):
        observable.append(Mesh2SpectrumPole(k=bin.xavg, k_edges=bin.edges, nmodes=bin.nmodes, num_raw=jnp.zeros_like(bin.xavg), num_shotnoise=jnp.zeros_like(bin.xavg), norm=jnp.ones_like(bin.xavg) * norm[ill], ell=ell))
        stop = start + observable[-1].size
        # meshes swapped (endpoint line of sight): as compute_mesh2_spectrum, the separation is reversed, which flips the sign of the odd multipoles
        wmat[start:stop] = wmat[start:stop].real if ell % 2 == 0 else (-1 if swap else 1) * wmat[start:stop].imag
        start = stop
    wmat = wmat.real
    observable = Mesh2SpectrumPoles(observable)

    kin = jnp.mean(edgesin, axis=-1)
    theory = [Mesh2SpectrumPole(k=kin, k_edges=edgesin, num_raw=jnp.zeros_like(kin)) for _ in ellsin]
    kw = dict(ells=list(ellsin))
    if vlos is None and theory_los == 'local':  # ell or (ell1, ell2), see _get_local_theory_coefficients
        pass
    elif isinstance(ellsin[0], tuple):  # ell, wide-angle order
        kw = dict(ells=[ell[0] for ell in ellsin], wa_orders=[ell[1] for ell in ellsin])
    theory = ObservableTree(theory, **kw)
    return WindowMatrix(observable=observable, theory=theory, value=wmat)


def compute_mesh2_spectrum_mean(*meshes: RealMeshField | ComplexMeshField | MeshAttrs, theory: tuple | ObservableTree,
                                bin: BinMesh2SpectrumPoles=None, los: str | np.ndarray='z', flags: tuple=tuple()) -> Mesh2SpectrumPoles:
    r"""
    Compute the mean power spectrum from mesh and theory, with the window engine of :func:`compute_mesh2_spectrum_window` (mesh
    theory) contracted with the theory: each theory multipole is one "input bin" whose basis carries the theory itself.
    Memory stays bounded at any mesh size; the computation runs eagerly, kernel by kernel, so it can be neither jitted nor
    differentiated.

    Parameters
    ----------
    meshes : RealMeshField, ComplexMeshField, MeshAttrs
        Input mesh(es).
        A :class:`MeshAttrs` instance can be directly provided, in case the selection function is trivial (constant).
    theory : tuple, ObservableTree, Mesh2SpectrumPoles
        Mean theory power spectrum, in bins: each multipole is constant in each bin [k0, k1), zero outside the bins (the convention
        of the window matrix: the mean is the window contracted with the theory); for a smooth theory, use fine bins.

        - ``(edges, poles)``: ``edges`` the bin edges, of shape (nbins, 2) or (nbins + 1,); ``poles`` a dictionary of arrays of
          values in the bins, keyed by :math:`\ell` (or :math:`(\ell, n)` with wide-angle order :math:`n`, for the first-point
          theory line of sight), or a list of them, for :math:`\ell = 0, 2, 4`;
        - an :class:`ObservableTree` or :class:`Mesh2SpectrumPoles`.

        For a local line of sight, append the theory line of sight, ``(theory, 'firstpoint')`` (default) or
        ``(theory, 'local')``; then keys are either the plane-parallel multipoles :math:`\ell \in \{0, 2, 4\}`, or pairs
        :math:`(\ell_1, \ell_2)`, see :func:`compute_mesh2_spectrum_window`.
    bin : BinMesh2SpectrumPoles
        Output binning.
    los : str, array, default='z'
        If ``los`` is 'firstpoint' or 'local' (resp. 'endpoint'), use local (varying) first point (resp. end point) line-of-sight.
        Else, may be 'x', 'y' or 'z', for one of the Cartesian axes.
        Else, a 3-vector.
    flags : tuple, optional
        - "infinite": each bin of the theory is transformed analytically to configuration space
          ("infinite" resolution), as :func:`compute_mesh2_spectrum_window` with this flag.
        - else (default): the theory is evaluated on the mesh modes.

    Returns
    -------
    spectrum : Mesh2SpectrumPoles
    """
    unknown = set(flags) - {'infinite'}
    if unknown:
        raise ValueError(f'unknown flags {unknown}; the only one is "infinite"')
    infinite = 'infinite' in flags
    meshes, fields = _format_meshes(*meshes)
    periodic = isinstance(meshes[0], MeshAttrs)
    if periodic: assert fields[1] == fields[0]
    mattrs = meshes[0] if periodic else meshes[0].attrs
    rdtype = mattrs.rdtype
    norm = mattrs.meshsize.prod(dtype=rdtype) / mattrs.cellsize.prod()
    los, vlos, swap = _format_los(los, ndim=mattrs.ndim)
    attrs = dict(los=vlos if vlos is not None else los)
    ells = bin.ells

    poles, theory_edges, theory_los = theory, None, 'firstpoint'
    if isinstance(poles, tuple) and isinstance(poles[-1], str):
        theory_los = poles[-1]
        poles = poles[0] if len(poles) == 2 else poles[:-1]
    if isinstance(poles, tuple):
        theory_edges, poles = poles
    if isinstance(poles, ObservableTree):
        theory_edges = next(iter(poles)).edges('k')
        poles = {ell: poles.get(ell).value() for ell in poles.ells}
    if isinstance(poles, list):
        poles = {ell: pole for ell, pole in zip((0, 2, 4), poles)}
    if vlos is not None:
        theory_los = 'global'
    elif theory_los not in ['firstpoint', 'local']:
        raise NotImplementedError(f'theory los {theory_los} not implemented')

    # the theory columns of the engine: one per multipole, its values in the bins
    if not isinstance(poles, dict) or theory_edges is None or any(callable(pole) for pole in poles.values()):
        raise ValueError('the theory is given in bins: (edges, poles), or an ObservableTree / Mesh2SpectrumPoles')
    theory_ells, columns = [], []
    for ell, pole in poles.items():
        if theory_los == 'firstpoint':
            theory_ells.append(ell if isinstance(ell, tuple) else (ell, 0))
        elif theory_los == 'local':  # ell or (ell1, ell2), see _get_local_theory_coefficients
            theory_ells.append(ell)
        else:
            if isinstance(ell, tuple):
                if ell[1]: raise ValueError(f'wide-angle order {ell[1]} requires the first-point theory line of sight')
                ell = ell[0]
            theory_ells.append(ell)
        columns.append(np.asarray(pole))
    # bin edges (nbins, 2), or (nbins + 1,) for contiguous bins; nodes (as many as the values) are not supported
    theory_edges = np.asarray(theory_edges)
    if theory_edges.ndim == 1 and theory_edges.size == columns[0].size + 1:
        theory_edges = np.column_stack([theory_edges[:-1], theory_edges[1:]])
    if theory_edges.shape != (columns[0].size, 2):
        raise ValueError(f'theory bin edges of shape {theory_edges.shape}, for {columns[0].size} values: expected (nbins, 2) or (nbins + 1,)')

    # selections as real meshes, line-of-sight leg first; a periodic box has none (constant for a local line of sight)
    if periodic:
        selections = None if theory_los == 'global' else [mattrs.create(kind='real', fill=1.).value] * 2
    else:
        if swap: meshes = meshes[::-1]
        selections = [mesh.value if isinstance(mesh, RealMeshField) else mesh.c2r().value for mesh in meshes[:1 if fields[1] == fields[0] else 2]]
        selections = selections * (2 // len(selections))  # the same array twice for an auto-correlation
    del meshes

    # normalization of the window with norm = the mesh norm: the window applied to the theory is the spectrum value
    unit_rnorm = jnp.ones(len(ells), dtype=rdtype) / mattrs.meshsize.prod(dtype=rdtype)
    wmat = _compute_mesh2_spectrum_window_mesh(theory_los, mattrs, selections, bin, theory_ells, theory_edges, unit_rnorm,
                                               los_vector=vlos, infinite=infinite, theory_values=columns, memory_margin=0.7, max_groups_per_pass=1, swap=swap)
    value = np.asarray(wmat).sum(axis=-1)  # the contributions of the theory multipoles add up
    spectrum, start = [], 0
    for ell in ells:
        stop = start + len(bin.xavg)
        # meshes swapped (endpoint line of sight): as compute_mesh2_spectrum, the separation is reversed, which flips the sign of the odd multipoles
        num = (value[start:stop].real if ell % 2 == 0 else (-1 if swap else 1) * value[start:stop].imag) * norm
        spectrum.append(Mesh2SpectrumPole(k=bin.xavg, k_edges=bin.edges, nmodes=bin.nmodes, num_raw=num, num_shotnoise=jnp.zeros_like(num),
                                          norm=jnp.ones_like(bin.xavg) * norm, volume=mattrs.kfun.prod() * bin.nmodes, ell=ell, attrs=attrs))
        start = stop
    return Mesh2SpectrumPoles(spectrum)
