import numbers
import itertools
from math import factorial
import operator
import functools
from functools import partial

import numpy as np
import jax
from jax import numpy as jnp
from dataclasses import dataclass

from .mesh import (BaseMeshField, MeshAttrs, RealMeshField, ComplexMeshField, ParticleField, FKPField, staticarray, get_sharding_mesh, BinMeshNorm, _is_same_spacing, _get_nyquist_mask,
compute_normalization, compute_box_normalization, split_particles, __format_meshes, _gather_mpi, get_mpicomm)
from .mesh2 import _get_los_vector, _get_smooth_window_flags, _get_window_quadrature_nodes
from .types import Mesh3SpectrumPole, Mesh3SpectrumPoles, Mesh3CorrelationPole, Mesh3CorrelationPoles, ObservableLeaf, ObservableTree, WindowMatrix
from .utils import real_gaunt, get_legendre, get_spherical_jn, get_spherical_jn_tophat_integral, get_Ylm, get_Ylm_all, wigner_3j, wigner_9j, register_pytree_dataclass, matrix_linear_interp


prod = partial(functools.reduce, operator.mul)


def _make_edges3(kind, mattrs, edges, ells, basis='scoccimarro', batch_size=None, buffer_size=0, mask_edges=None):
    assert basis in ['sugiyama', 'sugiyama-diagonal', 'scoccimarro', 'scoccimarro-diagonal']
    if 'scoccimarro' in basis:
        ndim = 3
    else:
        ndim = 2
        mattrs = mattrs.clone(dtype=mattrs.cdtype)

    # Argument after e.q. 53 of https://arxiv.org/pdf/1512.07295
    if mask_edges is None:
        if 'scoccimarro' in basis:
            mask_edges = ['mid1 <= mid2', 'mid2 <= mid3']
            mask_edges += ['(mid3 >= jnp.abs(mid1 - mid2)) & (mid3 <= jnp.abs(mid1 + mid2))']
            mask_edges += ['(edge1 + edge2 + edge3)[:, 1] <= 2 * nyq']
        else:  # sugiyama
            mask_edges = ['mid1 <= mid2']
            mask_edges += ['(edge1 + edge2)[:, 1] <= nyq']
    if isinstance(mask_edges, str):
        mask_edges = mask_edges.strip()
        mask_edges = tuple(mask_edges.split(';'))

    if isinstance(mask_edges, (list, tuple)):
        mask_edges_list = mask_edges

        def mask_edges(*edges):
            mask = np.ones_like(edges[0], shape=edges[0].shape[0], dtype=bool)
            d = {'nyq': vecmax}
            for i, edge in enumerate(edges):
                d[f'mid{i + 1:d}'] = np.mean(edge, axis=-1)
                d[f'edge{i + 1:d}'] = edge
            for c in mask_edges_list:
                c = c.strip()
                if not c: continue
                mask &= eval(c, {'np': np, 'jnp': jnp}, d)
            return mask

    vec0 = (mattrs.kfun if kind == 'complex' else mattrs.cellsize).min()
    vecmax = vec0 * np.min(mattrs.meshsize) / 2.

    if edges is None:
        edges = {}
    if not isinstance(edges, (tuple, list)):
        edges = [edges] * ndim
    ells = _format_ells(ells, basis=basis)

    # the binning of the norm of the modes of each leg
    bins1d = [BinMeshNorm(mattrs, edges=edge, kind=kind) for edge in list(edges)[:ndim]]
    bins1d = tuple(bins1d + [bins1d[-1]] * (ndim - len(bins1d)))
    edges1d = [jnp.column_stack([bin.edges[:-1], bin.edges[1:]]) for bin in bins1d]
    nmodes1d = [bin.nmodes for bin in bins1d]
    xavg1d = [bin.xavg for bin in bins1d]
    iedges1d = [jnp.arange(len(xx)) for xx in nmodes1d]

    def _cproduct(array):
        grid = jnp.meshgrid(*array, sparse=False, indexing='ij')
        return jnp.column_stack([tmp.ravel() for tmp in grid])

    def _product(array):
        if not isinstance(array, (tuple, list)):
            array = [array] * ndim
        if 'diagonal' in basis:
            grid = [jnp.array(array[0])] * ndim
            return jnp.column_stack([tmp.ravel() for tmp in grid])
        else:
            return _cproduct(array)

    # of shape (nbins, ndim, 2)
    edges = jnp.concatenate([_product([edge[..., 0] for edge in edges1d])[..., None], _product([edge[..., 1] for edge in edges1d])[..., None]], axis=-1)
    list_edges = [edges[:, i, :] for i in range(ndim)]
    mask = mask_edges(*list_edges)
    edges = edges[mask]
    xavg = _product(xavg1d)[mask]
    nmodes = jnp.prod(_product(nmodes1d)[mask], axis=-1)
    iedges = _product(iedges1d)[mask]
    nmodes = [nmodes] * len(ells)

    if 'diagonal' in basis:
        # No gain in buffer
        # But since we can have multiple meshes in memory:
        if batch_size is None:
            batch_size = max(buffer_size, 1)
        buffer_size = 0
    if batch_size is None:
        batch_size = 1

    if buffer_size > 1:
        split_iedges = []

        for axis in range(ndim):
            # Number of batches
            iedges1d_axis = iedges1d[axis][np.isin(iedges1d[axis], iedges[..., axis])]
            nsplits = (len(iedges1d_axis) + buffer_size - 1) // buffer_size
            split_iedges.append(jnp.array_split(iedges1d_axis, nsplits, axis=0))
        _buffer_global_iedges, _buffer_iedges, _buffer_iedges1d = [], [], []
        size_max, usize_max = 0, 0

        for biedges1d in itertools.product(*split_iedges):
            biedges = _cproduct(biedges1d)
            mask = jax.vmap(lambda biedge: jnp.all(iedges == biedge, axis=-1).any())(biedges)
            if mask.sum():
                _buffer_global_iedges.append(biedges[mask])
                _buffer_iedges.append(_cproduct([jnp.arange(len(iedge)) for iedge in biedges1d])[mask])
                _buffer_iedges1d.append(biedges1d)
                size_max = max(size_max, len(_buffer_iedges[-1]))
                usize_max = max(usize_max, *[len(b) for b in _buffer_iedges1d[-1]])

        #print('Number of FFTs', sum(sum(len(bb) for bb in b) for b in _buffer_iedges1d))
        # Pad to be able to use jax.lax.map, otherwise compilation time is prohibitive
        for i in range(len(_buffer_global_iedges)):
            _buffer_global_iedges[i] = jnp.pad(_buffer_global_iedges[i], [(0, size_max - len(_buffer_global_iedges[i])), (0, 0)], mode='edge')
            _buffer_iedges[i] = jnp.pad(_buffer_iedges[i], [(0, size_max - len(_buffer_iedges[i])), (0, 0)], mode='edge')
            _buffer_iedges1d[i] = jnp.stack([jnp.pad(b, (0, usize_max - len(b)), mode='edge') for b in _buffer_iedges1d[i]])

        #print('Number of FFTs padded', sum(sum(len(bb) for bb in b) for b in _buffer_iedges1d))
        _buffer_global_iedges = jnp.stack(_buffer_global_iedges).reshape(-1, ndim)
        _buffer_sort = jnp.array([jnp.flatnonzero(jnp.all(iedge == _buffer_global_iedges, axis=1))[0] for iedge in iedges])
        # _buffer_iedges = (N-dim bins, corresponding unique bins along each dim, how to sort the N-dim bins to obtain the requested bins)
        _buffer_iedges = (jnp.stack(_buffer_iedges), jnp.stack(_buffer_iedges1d), _buffer_sort)
    else:
        _buffer_iedges = None

    return dict(edges=edges, bins1d=bins1d, edges1d=tuple(edges1d), nmodes1d=tuple(nmodes1d), xavg1d=tuple(xavg1d), nmodes=nmodes, xavg=xavg, mattrs=mattrs, basis=basis, batch_size=batch_size, buffer_size=buffer_size, _iedges=iedges, _buffer_iedges=_buffer_iedges, ells=ells)


@partial(register_pytree_dataclass, meta_fields=['basis', 'batch_size', 'buffer_size', 'ells'])
@dataclass(init=False, frozen=True)
class BinMesh3SpectrumPoles(object):
    """
    Binning operator for 3D mesh to bispectrum.

    Parameters
    ----------
    mattrs : MeshAttrs or BaseMeshField
        Mesh attributes or mesh field.
    edges : array-like, dict, or None, optional
        Bin edges or binning configuration.
    ells : int or tuple, optional
        Multipole orders.
    basis : str, optional
        Binning basis ('sugiyama', 'sugiyama-diagonal', 'scoccimarro', 'scoccimarro-diagonal').
    batch_size : int, optional
        Batch size for JAX mapping.
    buffer_size : int, optional
        Buffer size for chunked binning: number of meshes that van be kept into memory.
    """

    edges: jax.Array = None
    nmodes1d: jax.Array = None
    edges1d: tuple = None
    xavg1d: tuple = None
    bins1d: tuple = None
    nmodes: jax.Array = None
    xavg: jax.Array = None
    _iedges: jax.Array = None
    _buffer_iedges: tuple = None
    mattrs: MeshAttrs = None
    basis: str = 'sugiyama'
    batch_size: int = 1
    buffer_size: int = 0
    ells: tuple = None
    _kind = 'complex'  # binned coordinates: wavevectors

    def __init__(self, mattrs: MeshAttrs | BaseMeshField, edges: staticarray | dict | None=None, ells=0, basis='sugiyama', batch_size=None, buffer_size=0, mask_edges=None):
        if not isinstance(mattrs, MeshAttrs):
            mattrs = mattrs.attrs
        kw = _make_edges3('complex', mattrs, edges, ells, basis=basis, batch_size=batch_size, buffer_size=buffer_size, mask_edges=mask_edges)
        self.__dict__.update(kw)
        xmid = jnp.mean(self.edges, axis=-1).T

        if 'scoccimarro' in basis:
            #symfactor = jnp.ones_like(xmid[0])
            #symfactor = jnp.where((xmid[1] == xmid[0]) | (xmid[2] == xmid[0]) | (xmid[2] == xmid[1]), 2, symfactor)
            #symfactor = jnp.where((xmid[1] == xmid[0]) & (xmid[2] == xmid[0]), 6, symfactor)

            def bin(axis, ibin):
                return mattrs.c2r(self.shell(axis, ibin))

            def reduce(meshes):
                return prod(meshes).sum()

            nmodes = self.bin_reduce_meshs(bin, reduce) * self.mattrs.meshsize.prod(dtype=self.mattrs.rdtype)**2
            nmodes = [nmodes] * len(ells)
            self.__dict__.update(nmodes=nmodes)

    def shell(self, axis, ibin):
        """Mask of the modes of 1d bin ``ibin`` on leg ``axis``."""
        return self.bins1d[axis].shell(ibin)

    def sum1d(self, mesh, axis):
        """Sum of the mesh over the modes of each 1d bin of leg ``axis``, counting the conjugate modes the rfft does not store."""
        return self.bins1d[axis].sum(mesh)

    def bin_reduce_meshs(self, bin, reduce):
        """
        Reduce over mesh bins using provided binning and reduction functions.

        Parameters
        ----------
        bin : callable
            Function to bin mesh along each axis.
        reduce : callable
            Function to reduce binned meshes.

        Returns
        -------
        result : array-like
            Reduced mesh values.
        """
        if self._buffer_iedges is None:

            def f(ibin):
                meshes = (bin(axis, ibin_) for axis, ibin_ in enumerate(ibin))
                return reduce(meshes)

            return jax.lax.map(f, self._iedges, batch_size=self.batch_size)

        else:

            def f(args):
                iedges, uiedges = args

                iter_binned_meshs = [jax.lax.map(partial(bin, axis), edge, batch_size=self.batch_size) for axis, edge in enumerate(uiedges)]

                def f_reduce(index):
                    meshes = (value[index[axis]] for axis, value in enumerate(iter_binned_meshs))
                    return reduce(meshes)

                return jax.lax.map(f_reduce, iedges)

            return jax.lax.map(f, self._buffer_iedges[:2]).ravel()[self._buffer_iedges[2]]

    def __call__(self, *meshes, remove_zero=False):
        """
        Bin and reduce input meshes to compute the bispectrum.

        Parameters
        ----------
        meshes : array-like or BaseMeshField
            Input meshes. In the Scoccimarro basis, the last one may be a list of meshes (e.g. one per multipole),
            each binned with the same first two.
        remove_zero : bool, optional
            Whether to remove the zero mode.

        Returns
        -------
        binned : array-like
            Binned values, of shape ``(nbins,)``, or ``(nbins, len(meshes[-1]))`` for a list of last meshes.
        """
        ndim = 3 if 'scoccimarro' in self.basis else 2
        norm = self.mattrs.meshsize.prod(dtype=self.mattrs.rdtype)**2

        def get_value(mesh, imesh):
            value = mesh.value if isinstance(mesh, BaseMeshField) else mesh
            if remove_zero:
                if imesh < ndim:  # 0, 1 for sugiyama, 0, 1, 2 for scoccimaro
                    value = value.at[(0,) * value.ndim].set(0.)
                else:
                    value = value - jnp.mean(value)
            return value

        values = [get_value(mesh, imesh) for imesh, mesh in enumerate(meshes[:2])]

        def bin(axis, ibin):
            return self.mattrs.c2r(values[axis] * self.shell(axis, ibin))

        if 'scoccimarro' in self.basis and isinstance(meshes[-1], (tuple, list)):
            # Several last legs (e.g. one per multipole): the first two are transformed once per bin and shared, the last ones in turn
            lasts = [get_value(mesh, 2) for mesh in meshes[-1]]

            def bin_last(value, ibin):
                return self.mattrs.c2r(value * self.shell(2, ibin))

            if self._buffer_iedges is None:

                def f(ibin):
                    product, toret, previous = bin(0, ibin[0]) * bin(1, ibin[1]), [], None
                    for ilast in range(len(lasts)):
                        # one last leg at a time: through the barrier, it waits for the previous one (else XLA may run them all at once).
                        # Its outputs serve this leg only: fed to the next barrier, they would chain the barriers, which the GPU compiler
                        # walks in exponential time.
                        (product_, lasts_), previous = jax.lax.optimization_barrier(((product, lasts), previous))
                        toret.append((product_ * bin_last(lasts_[ilast], ibin[2])).sum())
                        previous = toret[-1]
                    return jnp.stack(toret)

                return jax.lax.map(f, self._iedges, batch_size=self.batch_size) * norm

            def f(args):
                iedges, uiedges = args
                binned = [jax.lax.map(partial(bin, axis), uiedges[axis], batch_size=self.batch_size) for axis in range(2)]
                toret, previous = [], None
                for ilast in range(len(lasts)):
                    # one last leg at a time, so that one buffer of them only is kept in memory; the barrier's outputs serve this leg only
                    (binned_, lasts_), previous = jax.lax.optimization_barrier(((binned, lasts), previous))
                    binned_last = jax.lax.map(partial(bin_last, lasts_[ilast]), uiedges[2], batch_size=self.batch_size)
                    toret.append(jax.lax.map(lambda index: (binned_[0][index[0]] * binned_[1][index[1]] * binned_last[index[2]]).sum(), iedges))
                    previous = toret[-1]
                return jnp.stack(toret, axis=-1)

            return jax.lax.map(f, self._buffer_iedges[:2]).reshape(-1, len(lasts))[self._buffer_iedges[2]] * norm

        values.append(get_value(meshes[2], 2))

        def reduce(meshes):
            return prod(meshes, 1. if 'scoccimarro' in self.basis else values[2]).sum()

        return self.bin_reduce_meshs(bin, reduce) * norm



@partial(register_pytree_dataclass, meta_fields=['basis', 'batch_size', 'buffer_size', 'ells', 'klimit', 'bin_average'])
@dataclass(init=False, frozen=True)
class BinMesh3CorrelationPoles(object):
    """
    Binning operator for 3D mesh to 3pcf.

    Parameters
    ----------
    mattrs : MeshAttrs or BaseMeshField
        Mesh attributes or mesh field.
    edges : array-like, dict, or None, optional
        Bin edges or binning configuration.
    ells : int or tuple, optional
        Multipole orders.
    basis : str, optional
        Binning basis ('sugiyama', 'sugiyama-diagonal', 'scoccimarro', 'scoccimarro-equilateral').
    batch_size : int, optional
        Batch size for JAX mapping.
    buffer_size : int, optional
        Buffer size for chunked binning: number of meshes that van be kept into memory.
    klimit : tuple, bool, optional
        Range of wavevectors (kmin, kmax); ``True`` for all those below the Nyquist frequency.
    bin_average : bool, default=False
        Whether to average j_ell(k s) over each bin, rather than take it at its mean separation ``xavg1d``. Use it to measure the 3PCF of
        data in bins wider than a cell, such that :func:`compute_fkp3_shotnoise` applies. Available up to ``ell = 8``.
    """

    edges: jax.Array = None
    nmodes1d: jax.Array = None
    edges1d: tuple = None
    xavg1d: tuple = None
    bins1d: tuple = None
    nmodes: jax.Array = None
    xavg: jax.Array = None
    _iedges: jax.Array = None
    _buffer_iedges: tuple = None
    nmodes1d: jax.Array = None
    mattrs: MeshAttrs = None
    basis: str = 'sugiyama'
    batch_size: int = 1
    buffer_size: int = 0
    ells: tuple = None
    klimit: tuple = None
    bin_average: bool = False
    _kind = 'real'  # binned coordinates: separations

    def __init__(self, mattrs: MeshAttrs | BaseMeshField, edges: staticarray | dict | None=None, ells=0, basis='sugiyama', batch_size=None, buffer_size=0, mask_edges=None, klimit=None, bin_average: bool=False):
        if not isinstance(mattrs, MeshAttrs):
            mattrs = mattrs.attrs
        kw = _make_edges3('real', mattrs, edges, ells, basis=basis, batch_size=batch_size, buffer_size=buffer_size, mask_edges=mask_edges)
        self.__dict__.update(kw)
        if isinstance(klimit, bool) and klimit: klimit = (0, mattrs.knyq.min())
        self.__dict__.update(klimit=klimit, bin_average=bin_average)

    bin_reduce_meshs = BinMesh3SpectrumPoles.bin_reduce_meshs
    shell = BinMesh3SpectrumPoles.shell
    sum1d = BinMesh3SpectrumPoles.sum1d

    def radial(self, axis, ell, ibin, mattrs):
        """
        Return the radial kernel of a leg in Fourier space: the spherical Bessel function at the mean separation of the bin, or averaged
        over the bin (``bin_average``), within ``klimit``.

        Parameters
        ----------
        axis : int
            Leg, 0 or 1.
        ell : int
            Multipole of the leg.
        ibin : int
            Bin of the leg.
        mattrs : MeshAttrs
            Mesh attributes of the leg, which set the layout of the wavevectors.

        Returns
        -------
        kernel : jax.Array
        """
        knorm = jnp.sqrt(sum(kk**2 for kk in mattrs.kcoords(sparse=True)))
        if self.bin_average: kernel = get_spherical_jn_tophat_integral(ell, norm=True)(knorm, self.edges1d[axis][ibin])[..., 0]
        else: kernel = get_spherical_jn(ell)(knorm * self.xavg1d[axis][ibin])
        # no Nyquist planes, where odd harmonics are not defined (see _get_nyquist_mask)
        kernel *= _get_nyquist_mask(mattrs)
        if self.klimit is not None: kernel *= (knorm >= self.klimit[0]) * (knorm < self.klimit[1])
        return kernel

    def __call__(self, *meshes, ell=(0, 0, 0), remove_zero=False):
        """
        Bin and reduce input meshes to compute the bispectrum.

        Parameters
        ----------
        meshes : array-like or BaseMeshField
            Input meshes.
        remove_zero : bool, optional
            Whether to remove the zero mode.

        Returns
        -------
        binned : array-like
        """
        values = []
        ndim = 2
        ell = ell[:2]
        norm = (1j)**sum(ell) / self.mattrs.cellsize.prod()**2

        for imesh, mesh in enumerate(meshes):
            value = mesh.value if isinstance(mesh, BaseMeshField) else mesh
            if remove_zero:
                if imesh < ndim:  # 0, 1 for sugiyama, 0, 1, 2 for scoccimaro
                    value = value.at[(0,) * value.ndim].set(0.)
                else:
                    value = value - jnp.mean(value)
            values.append(value)

        def bin(axis, ibin):
            return self.mattrs.c2r(values[axis] * self.radial(axis, ell[axis], ibin, self.mattrs))

        def reduce(meshes):
            return prod(meshes, values[2]).sum()

        return self.bin_reduce_meshs(bin, reduce) * norm



_format_meshes = partial(__format_meshes, nmeshes=3)


def _format_ells(ells, basis: str='sugiyama'):
    """
    Format multipole orders for bispectrum binning,
    depending on 'basis'.

    - 'sugiyama': list of 3-tuples
    - 'scoccimaro': list of integers
    """
    if 'scoccimarro' in basis:
        if np.ndim(ells) == 0:
            ells = [ells]
        ells = list(ells)
    else:
        msg = 'ells must be (a list of) (ell1, ell2, L)'
        assert np.ndim(ells) != 0, msg
        if np.ndim(ells[0]) == 0:
            assert len(ells) == 3, msg
            ells = [ells]
        ells = list(ells)
    return ells


def _format_los(los, ndim=3):
    """Format the line-of-sight specification."""
    vlos, swap = None, False
    if isinstance(los, str) and los in ['local']:
        pass
    else:
        vlos = _get_los_vector(los, ndim=ndim)
    return los, vlos


@functools.lru_cache(maxsize=None)
def _get_sugiyama_coupling(ells):
    r"""
    Return the coefficients of a Sugiyama multipole in real spherical harmonics.

    Parameters
    ----------
    ells : tuple
        Multipole (ell1, ell2, L).

    Returns
    -------
    coupling : np.ndarray
        Real coefficients :math:`R_{m_1 m_2 M}` (indices from 0), such that :math:`\sum_{m} \mathcal{G}_{m} Y^\ast_{\ell_1 m_1} Y^\ast_{\ell_2 m_2} Y^\ast_{L M}
        = \sum_{m} R_{m} Y^{r}_{\ell_1 m_1} Y^{r}_{\ell_2 m_2} Y^{r}_{L M}`, with
        :math:`\mathcal{G}_{m} = (2 \ell_1 + 1) (2 \ell_2 + 1) (2 L + 1) \begin{pmatrix} \ell_1 & \ell_2 & L \\ 0 & 0 & 0 \end{pmatrix}
        \begin{pmatrix} \ell_1 & \ell_2 & L \\ m_1 & m_2 & M \end{pmatrix}` (eq. 45 of https://arxiv.org/pdf/1803.02132), summed over all
        :math:`m`, and :math:`Y^{r}` the real spherical harmonics:
        :math:`R_{m} = \sqrt{4 \pi (2 \ell_1 + 1) (2 \ell_2 + 1) (2 L + 1)}\, G^{r}_{m}`, with :math:`G^{r}` the real Gaunt coefficients
        (:func:`utils.real_gaunt`).
    """
    # G_m is sqrt(4 pi (2 ell1 + 1) (2 ell2 + 1) (2 L + 1)) times the complex Gaunt coefficient int Y_l1m1 Y_l2m2 Y_LM. By the addition theorem,
    # sum_m Y_lm(n) conj(Y_lm(x)) = (2 ell + 1) / (4 pi) L_ell(n.x) in any orthonormal basis of the multipole, so the sum over m is the same
    # with the real harmonics and the real Gaunt coefficients
    ell1, ell2, ell3 = ells
    prefactor = np.sqrt(4. * np.pi * (2 * ell1 + 1) * (2 * ell2 + 1) * (2 * ell3 + 1))
    return prefactor * np.array([[[real_gaunt((ell1, m1), (ell2, m2), (ell3, m3)) for m3 in range(-ell3, ell3 + 1)]
                                  for m2 in range(-ell2, ell2 + 1)] for m1 in range(-ell1, ell1 + 1)])


def compute_mesh3(*meshes: RealMeshField | ComplexMeshField, bin: BinMesh3SpectrumPoles | BinMesh3CorrelationPoles=None, los: str | np.ndarray='z'):
    """
    Dispatch to :func:`compute_mesh3_spectrum` or :func:`compute_mesh3_correlation`
    depending on type of input ``bin``.

    Parameters
    ----------
    meshes : RealMeshField or ComplexMeshField
        Input meshes.
    bin : BinMesh3SpectrumPoles or BinMesh3CorrelationPoles
        Binning operator.
    los : str or array-like, optional
        Line-of-sight specification.
        If ``los`` is 'local', use local (varying) line-of-sight.
        Else, global line-of-sight: may be 'x', 'y' or 'z', for one of the Cartesian axes.
        Else, a 3-vector. In case of the sugiyama basis, 'local' and 'z' only are supported.

    Note
    ----
    jit is recommended when running for many realizations.
    Otherwise OOM may occur.

    Returns
    -------
    result : Mesh3SpectrumPoles or Mesh3CorrelationPoles
    """
    if isinstance(bin, BinMesh3SpectrumPoles):
        return compute_mesh3_spectrum(*meshes, bin=bin, los=los)
    elif isinstance(bin, BinMesh3CorrelationPoles):
        return compute_mesh3_correlation(*meshes, bin=bin, los=los)
    raise ValueError(f'bin must be either BinMesh3SpectrumPoles or BinMesh3CorrelationPoles, not {type(bin)}')



def _compute_mesh3_sugiyama_poles(meshes, fields, bin, radial, vlos=None):
    r"""
    Compute the Sugiyama multipoles of real meshes in real spherical harmonics, before normalization.

    With the real spherical harmonics, each leg field :math:`\mathrm{IFFT}[\delta(k) Y_{\ell m}(\hat{k}) K_{\ell b}(k)]` is real
    (up to :math:`i` for odd :math:`\ell`).

    Parameters
    ----------
    meshes : list
        The three meshes (real or complex fields), real fields.
    fields : tuple
        Field identifiers of the meshes.
    bin : BinMesh3SpectrumPoles, BinMesh3CorrelationPoles
        Binning operator.
    radial : Callable
        Radial kernel :math:`K_{\ell b}(k)` of a leg on these meshes, as ``radial(leg, ell, ibin)``. It is the shell mask of bin ``ibin``
        (bispectrum), or the spherical Bessel function at the separation of bin ``ibin`` (3PCF).
    vlos : array-like, default=None
        Global line of sight, or ``None`` for the local one.

    Returns
    -------
    num : list
        For each multipole, :math:`\sum_m \mathcal{G}_m \sum_x A_{\ell_1 m_1}(x) A_{\ell_2 m_2}(x) Y^\ast_{L M} \delta(x)` in each bin,
        with :math:`A_{\ell m} = \mathrm{IFFT}[\delta(k) Y^\ast_{\ell m}(\hat{k}) K_{\ell b}(k)]` and :math:`\mathcal{G}` the coefficients
        of :func:`_get_sugiyama_coupling`, computed in real spherical harmonics.
    """
    mattrs = meshes[0].attrs
    ells = bin.ells
    kvec, xvec = mattrs.kcoords(sparse=True), mattrs.rcoords(sparse=True)
    # a global line of sight in the mesh precision, which a float64 vector would promote
    los = xvec if vlos is None else tuple(jnp.asarray(component, dtype=mattrs.rdtype) for component in vlos)
    couplings = [_get_sugiyama_coupling(tuple(ell)) for ell in ells]
    phases = np.array([1j**(ell[0] % 2 + ell[1] % 2) for ell in ells])  # the odd legs are i times a real field
    # Fourier fields of the first two legs, real field of the third
    cvalues = [(mesh if isinstance(mesh, ComplexMeshField) else mesh.r2c()).value for mesh in meshes[:2]]
    if fields[1] == fields[0]: cvalues[1] = cvalues[0]
    rvalue = (meshes[2] if isinstance(meshes[2], RealMeshField) else meshes[2].c2r()).value
    # Products of leg fields needed, as ((ell1, m1), (ell2, m2)) with m from 0
    pairs = {((ell[0], m1), (ell[1], m2)) for ell, coupling in zip(ells, couplings) for m1, m2 in np.argwhere(np.any(coupling, axis=-1)).tolist()}
    keys = [sorted({pair[leg] for pair in pairs}) for leg in range(2)]
    # The field of the outer leg, the one with the fewest fields, is kept for all its products. That of the inner leg is transformed for each product
    outer, inner = (0, 1) if len(keys[0]) < len(keys[1]) else (1, 0)
    pairs = sorted(pairs, key=lambda pair: pair[outer])
    shared = 'diagonal' in bin.basis and fields[0] == fields[1]  # the two legs have the same fields
    products = dict(index=np.arange(len(pairs)),
                    outer=np.array([keys[outer].index(pair[outer]) for pair in pairs]),
                    inner=np.array([keys[inner].index(pair[inner]) for pair in pairs]),
                    new=np.array([ipair == 0 or pair[outer] != pairs[ipair - 1][outer] for ipair, pair in enumerate(pairs)]),
                    same=np.array([shared and pair[0] == pair[1] for pair in pairs]))

    def f(ibins, indices=None):
        # Without buffer, ibins is the bin of each leg, (2,). With a buffer, it holds the bins of each leg in memory, (2, buffer_size): each field
        # is transformed once for all the bins of the other leg, and indices, (npairs, 2), gives the positions in ibins of the pairs to compute

        def get_field(leg, ikey):
            # IFFT[delta(k) Y_lm(k^) K(k)], times -i for odd ell, so that it is real
            def get_value(key, ibin):
                ell, m = key
                return cvalues[leg] * get_Ylm(ell, m - ell, reduced=True, real=True)(*kvec) * radial(leg, ell, ibin) * (-1j)**(ell % 2)

            def transform(ibin):
                return mattrs.c2r(jax.lax.switch(ikey, [partial(get_value, key) for key in keys[leg]], ibin))

            return transform(ibins[leg]) if indices is None else jax.lax.map(transform, ibins[leg], batch_size=bin.batch_size)

        def add_product(pair, num, outer_field, inner_field):
            # Add sum_x A_{l1 m1}(x) A_{l2 m2}(x) sum_M R[m1, m2, M] Y_LM(x^) delta(x) to each multipole with these legs (Y_LM(los) for a global line of sight)
            (ell1, m1), (ell2, m2) = pair
            for ill, (ell, coupling) in enumerate(zip(ells, couplings)):
                if tuple(ell[:2]) != (ell1, ell2) or not np.any(coupling[m1, m2]): continue
                angular = sum(coupling[m1, m2, m3] * get_Ylm(ell[2], m3 - ell[2], reduced=True, real=True)(*los) for m3 in np.flatnonzero(coupling[m1, m2]).tolist())
                if indices is None: value = jnp.sum(outer_field * inner_field * rvalue * angular)
                else: value = jax.lax.map(lambda index: jnp.sum(outer_field[index[outer]] * inner_field[index[inner]] * rvalue * angular), indices)
                num = num.at[ill].add(value)
            return num

        # A scan, rather than a Python loop, so that one product is computed at a time: a single field of each leg is in memory
        @jax.checkpoint
        def step(carry, product):
            num, outer_field = carry
            outer_field = jax.lax.cond(product['new'], lambda: get_field(outer, product['outer']), lambda: outer_field)
            if shared:
                inner_field = jax.lax.cond(product['same'], lambda: outer_field, lambda: get_field(inner, product['inner']))
            else:
                inner_field = get_field(inner, product['inner'])
            return (jax.lax.switch(product['index'], [partial(add_product, pair) for pair in pairs], num, outer_field, inner_field), outer_field), None

        # the sums are accumulated in double precision if available
        init = jnp.zeros((len(ells),) + (() if indices is None else indices.shape[:1])), jnp.zeros(ibins.shape[1:] + rvalue.shape, dtype=rvalue.dtype)
        return (jax.lax.scan(step, init, xs=products)[0][0].T * phases).astype(mattrs.cdtype)

    if bin._buffer_iedges is None:
        num = jax.lax.map(f, bin._iedges, batch_size=bin.batch_size)  # (nbins, nells)
    else:
        indices, ibins, sort = bin._buffer_iedges
        num = jax.lax.map(lambda block: f(*block), (ibins, indices)).reshape(-1, len(ells))[sort]
    return list(num.T)


def compute_mesh3_spectrum(*meshes: RealMeshField | ComplexMeshField, bin: BinMesh3SpectrumPoles=None, los: str | np.ndarray='x'):
    """
    Compute the bispectrum multipoles from mesh.

    Parameters
    ----------
    meshes : RealMeshField or ComplexMeshField
        Input meshes.
    bin : BinMesh3SpectrumPoles
        Binning operator.
    los : str or array-like, optional
        Line-of-sight specification.
        If ``los`` is 'local', use local (varying) line-of-sight.
        Else, global line-of-sight: may be 'x', 'y' or 'z', for one of the Cartesian axes.
        Else, a 3-vector. In case of the sugiyama basis, 'local' and 'z' only are supported.

    Note
    ----
    jit is recommended when running for many realizations.
    Otherwise OOM may occur.

    Returns
    -------
    result : Mesh3SpectrumPoles
    """
    meshes, fields = _format_meshes(*meshes)
    rdtype = meshes[0].real.dtype
    mattrs = meshes[0].attrs
    if 'sugiyama' in bin.basis and not mattrs.is_real:
        raise NotImplementedError('the Sugiyama basis is computed in real spherical harmonics, for fields real in configuration space')
    norm = mattrs.meshsize.prod(dtype=rdtype) / jnp.prod(mattrs.cellsize, dtype=rdtype)**2

    los, vlos = _format_los(los, ndim=mattrs.ndim)
    attrs = dict(los=vlos if vlos is not None else los)
    ells = bin.ells

    def _2r(mesh):
        if not isinstance(mesh, RealMeshField):
            mesh = mesh.c2r()
        return mesh

    def _2c(mesh):
        if not isinstance(mesh, ComplexMeshField):
            mesh = mesh.r2c()
        return mesh

    # The real-space grid
    xvec = mattrs.rcoords(sparse=True)
    # The Fourier-space grid
    kvec = mattrs.kcoords(sparse=True)

    num = []
    if 'scoccimarro' in bin.basis:
        # For odd L the last leg is odd in k, anti-Hermitian for fields real in configuration space: the c2r of the binning, which
        # assumes a Hermitian input on real meshes, drops it. Its product with i is Hermitian; the stored value is then
        # Im(B_L) = -Re(binned), for real and complex meshes alike (before 2026-12-19, odd L was 0 on real meshes with a global
        # line of sight and wrong with the local one).
        phases = (1., 1j)

        if vlos is None:
            meshes = [_2c(mesh) for mesh in meshes[:2]] + [_2r(meshes[2])]

            @partial(jax.checkpoint, static_argnums=(0, 1))
            def f(Ylm, phase, carry, im):
                carry += _2c(meshes[2] * jax.lax.switch(im, Ylm, *xvec)) * (phase * jax.lax.switch(im, Ylm, *kvec))
                return carry, im

            init = meshes[0].clone(value=jnp.zeros_like(meshes[0].value))
            accumulators = []
            for ell3 in ells:
                Ylms = [get_Ylm(ell3, m, reduced=False, real=True) for m in range(-ell3, ell3 + 1)]
                xs = np.arange(len(Ylms))
                accumulators.append(jax.lax.scan(partial(f, Ylms, phases[ell3 % 2]), init=init, xs=xs)[0])
                # The next multipole's accumulator is this one times zero (not folded by XLA, NaN semantics): a data dependency, so that
                # the accumulators are built one after the other. Independent zero initialisations are fused by XLA into one
                # multi-output broadcast at the start of the program (see compute_mesh2_correlation)
                init = accumulators[-1] * 0.
            # all multipoles in one binning pass, sharing the transforms of the first two legs
            binned = bin(*meshes[:2], accumulators)
            num = [(4. * np.pi) * binned[:, ill3] / bin.nmodes[ill3] for ill3 in range(len(ells))]
            num = [num.real if ell % 2 == 0 else -num.real for ell, num in zip(ells, num)]

        else:

            meshes = [_2c(mesh) for mesh in meshes]
            mu = sum(kk * ll for kk, ll in zip(kvec, vlos)) / jnp.sqrt(sum(kk**2 for kk in kvec)).at[(0,) * mattrs.ndim].set(1.)
            # all multipoles in one binning pass, sharing the transforms of the first two legs
            binned = bin(*meshes[:2], [meshes[2] * (phases[ell3 % 2] * get_legendre(ell3)(mu)) for ell3 in ells])
            num = [(2 * ell3 + 1) * binned[:, ill3] / bin.nmodes[ill3] for ill3, ell3 in enumerate(ells)]
            num = [num.real if ell % 2 == 0 else -num.real for ell, num in zip(ells, num)]

    else:
        # Sugiyama basis, in real spherical harmonics: the binning of each leg on the layout of these meshes (that of the bin is on complex meshes)
        bins1d = [bin1d.clone(mattrs) for bin1d in bin.bins1d]
        num = _compute_mesh3_sugiyama_poles(meshes, fields, bin, radial=lambda leg, ell, ibin: bins1d[leg].shell(ibin), vlos=vlos)
        meshsize2 = mattrs.meshsize.prod(dtype=mattrs.rdtype)**2  # as BinMesh3SpectrumPoles.__call__
        num = [(meshsize2 * value / bin.nmodes[ill]).real if sum(ell[:2]) % 2 == 0 else (meshsize2 * value / bin.nmodes[ill]).imag
               for ill, (ell, value) in enumerate(zip(ells, num))]

    spectrum = []
    for ill, ell in enumerate(ells):
        spectrum.append(Mesh3SpectrumPole(k=bin.xavg, k_edges=bin.edges, nmodes=bin.nmodes[ill], num_raw=num[ill], norm=norm, attrs=attrs, basis=bin.basis, ell=ell))
    return Mesh3SpectrumPoles(spectrum)



def compute_mesh3_correlation(*meshes: RealMeshField | ComplexMeshField, bin: BinMesh3CorrelationPoles=None, los: str | np.ndarray='x'):
    """
    Compute the 3pcf multipoles from mesh.

    Parameters
    ----------
    meshes : RealMeshField or ComplexMeshField
        Input meshes.
    bin : BinMesh3CorrelationPoles
        Binning operator.
    los : str or array-like, optional
        Line-of-sight specification.
        If ``los`` is 'local', use local (varying) line-of-sight.
        Else, global line-of-sight: may be 'x', 'y' or 'z', for one of the Cartesian axes.
        Else, a 3-vector. In case of the sugiyama basis, 'local' and 'z' only are supported.

    Note
    ----
    jit is recommended when running for many realizations.
    Otherwise OOM may occur.

    Returns
    -------
    result : Mesh3CorrelationPoles
    """
    meshes, fields = _format_meshes(*meshes)
    rdtype = meshes[0].real.dtype
    mattrs = meshes[0].attrs
    if 'scoccimarro' in bin.basis:
        raise NotImplementedError
    if not mattrs.is_real:
        raise NotImplementedError('the Sugiyama basis is computed in real spherical harmonics, for fields real in configuration space')

    norm = mattrs.meshsize.prod(dtype=rdtype) / jnp.prod(mattrs.cellsize, dtype=rdtype)**2

    los, vlos = _format_los(los, ndim=mattrs.ndim)
    attrs = dict(los=vlos if vlos is not None else los)
    ells = bin.ells

    num = _compute_mesh3_sugiyama_poles(meshes, fields, bin, radial=partial(bin.radial, mattrs=mattrs), vlos=vlos)
    # normalization of BinMesh3CorrelationPoles.__call__
    num = [((1j)**(ell[0] + ell[1]) / mattrs.cellsize.prod()**2 * value).real for ell, value in zip(ells, num)]

    correlation = []
    for ill, ell in enumerate(ells):
        correlation.append(Mesh3CorrelationPole(s=bin.xavg, s_edges=bin.edges, nmodes=bin.nmodes[ill], num_raw=num[ill], norm=norm, attrs=attrs, basis=bin.basis, ell=ell))
    return Mesh3CorrelationPoles(correlation)


def compute_box3_normalization(*inputs: RealMeshField | ParticleField, bin: BinMesh3SpectrumPoles=None) -> jax.Array:
    """Compute normalization, assuming constant density, for the bispectrum."""
    norm = compute_box_normalization(*_format_meshes(*inputs)[0])
    if bin is not None:
        return [norm] * len(bin.ells)
    return norm


def compute_fkp3_normalization(*fkps, bin: BinMesh3SpectrumPoles=None, cellsize=10., split=None, fields: tuple=None, **kwargs):
    """
    Compute the FKP normalization for the bispectrum.

    Parameters
    ----------
    fkps : FKPField or PaticleField
        FKP or particle fields.
    bin : BinMesh3SpectrumPoles, optional
        Binning operator. Only used to return a list of normalization factors for each multipole.
    cellsize : float, optional
        Cell size.
    split : int or None, optional
        Random seed for splitting.
        This is useful to get unbiased estimate of the normalization.
        The input particle fields are split into 3 disjoint samples.
        Each sample is painted on a mesh, and the normalization is computed from the product of the 3 meshes.
        If ``None``, no splitting is performed.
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
    fkps, fields = _format_meshes(*fkps, fields=fields)
    alpha = prod(map(lambda fkp: fkp.data.sum() / fkp.randoms.sum() if isinstance(fkp, FKPField) else 1., fkps))

    def get_randoms(fkp):
        return fkp.randoms if isinstance(fkp, FKPField) else fkp

    if split is not None:
        randoms = list(split_particles(*[get_randoms(fkp) for fkp in fkps], seed=split, fields=fields))
        alpha *= prod(get_randoms(fkp).sum() / randoms.sum() for fkp, randoms in zip(fkps, randoms, strict=True))
    else:
        fkps, fields = _format_meshes(*fkps)
        randoms = [get_randoms(fkp) for fkp in fkps]
    norm = alpha * compute_normalization(*randoms, **kwargs)
    if bin is not None:
        return [norm] * len(bin.ells)
    return norm


def _scoccimarro_bin_legendre_mu(edges, ell, nsub=12):
    """< L_ell(mu_a3) > over each bin (edges: (nbin, 3, 2)), a = 1, 2, mu_a3 = k_a^ . k3^ from the side lengths; measure
    k1 k2 k3 Theta, nsub^3 Gauss-Legendre nodes. Shape (nbin, 2)."""
    x, w = np.polynomial.legendre.leggauss(nsub)
    frac, w = jnp.asarray((x + 1.) / 2.), jnp.asarray(w / 2.)
    grid = np.stack(np.meshgrid(*[np.arange(nsub)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    k = edges[:, None, :, 0] + (edges[:, None, :, 1] - edges[:, None, :, 0]) * frac[grid][None]
    mu13 = (k[..., 1]**2 - k[..., 0]**2 - k[..., 2]**2) / (2. * k[..., 0] * k[..., 2])
    mu23 = (k[..., 0]**2 - k[..., 1]**2 - k[..., 2]**2) / (2. * k[..., 1] * k[..., 2])
    weight = jnp.prod(w[grid], axis=-1)[None] * jnp.prod(k, axis=-1) * (jnp.abs(mu13) <= 1.)
    norm = jnp.sum(weight, axis=-1)
    norm = jnp.where(norm > 0., norm, 1.)
    legendre = get_legendre(ell)
    mu13, mu23 = jnp.clip(mu13, -1., 1.), jnp.clip(mu23, -1., 1.)
    return jnp.stack([jnp.sum(weight * legendre(mu13), axis=-1), jnp.sum(weight * legendre(mu23), axis=-1)], axis=-1) / norm[:, None]


@partial(jax.jit, donate_argnums=[0, 1], static_argnames=['los'])
def _compute_scoccimarro_S(cmeshw, cmeshw2, sumw3, bin=None, los='z'):

    mattrs = cmeshw.attrs
    ells = bin.ells
    shotnoise = [jnp.zeros_like(bin.xavg[..., 0]) for ill in range(len(ells))]

    los, vlos = _format_los(los, ndim=mattrs.ndim)
    # The real-space grid
    xvec = mattrs.rcoords(sparse=True)
    # The Fourier-space grid
    kvec = mattrs.kcoords(sparse=True)

    mattrs = cmeshw.attrs

    def bin_mesh2(mesh, axis):
        return bin.sum1d(mesh, axis) / bin.nmodes1d[axis]

    def apply_fourier_legendre(ell, cmesh):
        mu = sum(kk * ll for kk, ll in zip(kvec, vlos)) / jnp.sqrt(sum(kk**2 for kk in kvec)).at[(0,) * mattrs.ndim].set(1.)
        return get_legendre(ell)(mu) * cmesh

    def apply_fourier_harmonics(ell, rmesh, init):
        Ylms = [get_Ylm(ell, m, reduced=False, real=True) for m in range(-ell, ell + 1)]

        @partial(jax.checkpoint, static_argnums=(0, 1))
        def f(Ylm, carry, im):
            inc = (rmesh * jax.lax.switch(im, Ylm, *xvec)).r2c() * jax.lax.switch(im, Ylm, *kvec)
            # Cast to the carry dtype: with x64 enabled (e.g. flipped globally by a cosmoprimo import), the float64 constants promote the
            # increment and break the scan carry
            carry += inc.clone(value=inc.value.astype(carry.value.dtype))
            return carry, im

        xs = np.arange(len(Ylms))
        return (4. * jnp.pi) / (2 * ell + 1) * jax.lax.scan(partial(f, Ylms), init=init, xs=xs)[0]

    # The accumulator of the local line-of-sight harmonics is chained from one call to the next, as in the multipole loop of
    # compute_mesh3_spectrum, so that XLA does not allocate all of them at once
    init = mattrs.create(fill=0., kind='complex') if vlos is None else None
    for ill, ell in enumerate(ells):
        if ell == 0:
            cmeshw3_ell = cmeshw * cmeshw2.conj()
            shotnoise[ill] = sum(bin_mesh2(cmeshw3_ell, axis=axis)[bin._iedges[..., axis]] for axis in range(mattrs.ndim)) - 2. * sumw3
        else:
            # First line of eq. 58, q1 => q3
            if vlos is not None:
                cmeshw_ell = apply_fourier_legendre(ell, cmeshw)
            else:
                cmeshw_ell = apply_fourier_harmonics(ell, cmeshw.c2r(), init)
                init = cmeshw_ell * 0.
            sn_ell = bin_mesh2(cmeshw_ell * cmeshw2.conj(), axis=mattrs.ndim - 1)[bin._iedges[..., mattrs.ndim - 1]]
            del cmeshw_ell

            # Second line of eq. 58: legs (a, 3), a = 1, 2. The pair coincidence leaves < d w2* > on the k_a shell with the
            # Legendre still on k3^; rotating the triangle about k_a at fixed side lengths, k3^ sweeps a cone, and the
            # addition theorem gives < d w2* L_ell(k^ . n) >_{k_a shell} x L_ell(mu_a3), mu_a3 = k_a^ . k3^ fixed by the
            # side lengths, averaged over the bin with the triangle measure. (The former factorization,
            # sum_m < . Y_lm >_{k_a shell} < Y_lm >_{k3 shell}, averaged k3^ over its whole shell independently of k_a^:
            # ~0 for ell > 0, so B_2 was under-subtracted by ~2/3 of its shot noise, most for folded triangles.)
            # Verified for a global line of sight (density test on galaxy sub-cubes); the local branch follows the same
            # argument with the leg's harmonics but is not separately tested.
            if vlos is not None:
                cmeshw3_ell = cmeshw * apply_fourier_legendre(ell, cmeshw2).conj()
            else:
                harmonics = apply_fourier_harmonics(ell, cmeshw2.c2r(), init)
                cmeshw3_ell = cmeshw * harmonics.conj()
                init = harmonics * 0.
                del harmonics
            lmu = _scoccimarro_bin_legendre_mu(bin.edges, ell)
            sn_ell = sn_ell + sum(bin_mesh2(cmeshw3_ell, axis=axis)[bin._iedges[..., axis]] * lmu[:, axis] for axis in range(mattrs.ndim - 1))
            shotnoise[ill] = (2 * ell + 1) * sn_ell

    return shotnoise


@partial(jax.jit, static_argnames=['ells', 'vlos'])
def _compute_sugiyama_S122(rmesh, cmesh, s111, compensation, bins1d=tuple(), ells=tuple(), vlos=None):
    r"""
    Compute the second and third lines of eq. 45 of https://arxiv.org/pdf/1803.02132 for the bispectrum, or its equivalent for the 3PCF,
    in real spherical harmonics.

    Parameters
    ----------
    rmesh : RealMeshField
        Mesh of the products of the weights of the two legs sharing their particles.
    cmesh : ComplexMeshField
        Fourier transform of the mesh of the weights of the other leg.
    s111 : dict
        S111 term for each (ell, m), in real spherical harmonics.
    compensation : float, jax.Array
        Compensation of the S111 term.
    bins1d : tuple
        Binnings (BinMeshNorm) of the wavevectors (bispectrum) or separations (3PCF), one for each leg with these meshes, on their layout.
    ells : tuple
        Multipoles ell of the legs.
    vlos : tuple, default=None
        Global line of sight, or ``None`` for the local one.

    Returns
    -------
    s122 : list
        For each of ``bins1d``, S122 term for each multipole and bin, of shape (nells, nbins).
    """
    mattrs = rmesh.attrs
    xvec, svec, kvec = mattrs.rcoords(sparse=True), mattrs.rcoords(kind='separation', sparse=True), mattrs.kcoords(sparse=True)
    # The mean and the zero mode are removed within the expressions below, which avoids copies of the meshes
    rvalue, cvalue, mean = rmesh.value, cmesh.value, rmesh.mean()
    nonzero = sum(kaxis**2 for kaxis in kvec) > 0.
    los = xvec if vlos is None else vlos
    orders = [(ill, ell, m) for ill, ell in enumerate(ells) for m in range(-ell, ell + 1)]
    Ylms = [get_Ylm(ell, m, reduced=True, real=True) for _, ell, m in orders]

    def add_order(iorder, totals, term):
        # each order is summed over the bins at once, so that no mesh is kept over m
        ill, ell, _ = orders[iorder]
        values = (2 * ell + 1) * term * Ylms[iorder](*(kvec if jnp.iscomplexobj(term) else svec))
        return [total.at[ill].add(bin1d.sum(values)) for total, bin1d in zip(totals, bins1d)]

    # A scan, rather than a Python loop, so that the meshes of one (ell, m) are in memory at a time
    def step(totals, xs):
        iorder, self_term = xs
        weighted = jax.lax.switch(iorder, [lambda Ylm=Ylm: (rvalue - mean) * Ylm(*los) for Ylm in Ylms])
        term = jnp.where(nonzero, cvalue, 0.) * mattrs.r2c(weighted).conj() - self_term * compensation
        if bins1d[0].kind == 'real': term = mattrs.c2r(term)
        return jax.lax.switch(iorder, [partial(add_order, iorder) for iorder in range(len(orders))], totals, term), None

    init = [jnp.zeros((len(ells), len(bin1d.nmodes)), dtype=float if bin1d.kind == 'real' else complex) for bin1d in bins1d]
    totals = jax.lax.scan(step, init, xs=(jnp.arange(len(orders)), jnp.stack([s111[ell, m] for _, ell, m in orders])))[0]
    return [total / bin1d.nmodes for total, bin1d in zip(totals, bins1d)]


@partial(jax.jit, static_argnames=['ells', 'vlos'])
def _compute_sugiyama_S113(rmesh, cmesh, s111, compensation, bin=None, sbin=None, ells=tuple(), vlos=None):
    r"""
    Compute the fourth line of eq. 45 of https://arxiv.org/pdf/1803.02132 for the bispectrum, or its equivalent for the 3PCF, in real spherical
    harmonics.

    Parameters
    ----------
    rmesh : RealMeshField
        Mesh of the weights of the third leg.
    cmesh : ComplexMeshField
        Fourier transform of the mesh of the products of the weights of the first two legs.
    s111 : dict
        S111 term for each (ell, m), in real spherical harmonics.
    compensation : float, jax.Array
        Compensation of the S111 term.
    bin : BinMesh3SpectrumPoles, BinMesh3CorrelationPoles
        Binning operator.
    sbin : BinMeshNorm, default=None
        Binning of the separations. For the bispectrum, one bin per distinct norm, or ``None`` to sum mode by mode. For the 3PCF, the bins
        between all the edges of the two legs.
    ells : tuple
        Multipoles (ell1, ell2, L).
    vlos : tuple, default=None
        Global line of sight, or ``None`` for the local one.

    Returns
    -------
    s113 : list
        S113 term in each bin, for each multipole.
    """
    mattrs = rmesh.attrs
    xvec, svec, kvec = mattrs.rcoords(sparse=True), mattrs.rcoords(kind='separation', sparse=True), mattrs.kcoords(sparse=True)
    # The mean and the zero mode are removed within the expressions below, which avoids copies of the meshes
    rvalue, cvalue, mean = rmesh.value, cmesh.value, rmesh.mean()
    nonzero = sum(kaxis**2 for kaxis in kvec) > 0.
    snorm = jnp.sqrt(sum(saxis**2 for saxis in svec)) if sbin is None else sbin.xavg  # the norm of each mode, or of each distinct |s|
    los = xvec if vlos is None else vlos
    couplings = [_get_sugiyama_coupling(ell) for ell in ells]
    # The field of each (L, M) serves all the multipoles with this L
    orders = sorted({(ell[2], int(m3)) for ell, coupling in zip(ells, couplings) for m3 in np.flatnonzero(np.any(coupling, axis=(0, 1)))})
    Ylms = [get_Ylm(ell3, m3 - ell3, reduced=True, real=True) for ell3, m3 in orders]

    def add_order(iorder, total, field):
        ell3, m3 = orders[iorder]
        for ill, (ell, coupling) in enumerate(zip(ells, couplings)):
            if ell[2] != ell3 or not np.any(coupling[..., m3]): continue
            angular = sum(coupling[m1, m2, m3] * get_Ylm(ell[0], m1 - ell[0], reduced=True, real=True)(*svec) * get_Ylm(ell[1], m2 - ell[1], reduced=True, real=True)(*svec)
                          for m1, m2 in np.argwhere(coupling[..., m3]).tolist())
            # summed over each bin of separations first: j_ell1(|s| k1) j_ell2(|s| k2) depends on the separation only through |s|
            total = total.at[ill].add(field * angular if sbin is None else sbin.sum(field * angular))
        return total

    # A scan, rather than a Python loop, so that the meshes of one (L, M) are in memory at a time
    def step(total, xs):
        iorder, self_term = xs
        weighted = jax.lax.switch(iorder, [lambda Ylm=Ylm: (rvalue - mean) * Ylm(*los) for Ylm in Ylms])
        # This is the fourth line for this M, a real field
        field = mattrs.c2r(mattrs.r2c(weighted) * jnp.where(nonzero, cvalue.conj(), 0.) - self_term * compensation)
        return jax.lax.switch(iorder, [partial(add_order, iorder) for iorder in range(len(orders))], total, field), None

    total = jax.lax.scan(step, jnp.zeros((len(ells),) + snorm.shape), xs=(jnp.arange(len(orders)), jnp.stack([s111[ell3, m3 - ell3] for ell3, m3 in orders])))[0]
    if isinstance(bin, BinMesh3CorrelationPoles):
        # The two particles of a pair are at the same separation from the third, which must be in the bins of both legs
        in_bins = jnp.all((sbin.edges[:-1] >= bin.edges[..., [0]]) & (sbin.edges[1:] <= bin.edges[..., [1]]), axis=1).astype(total.dtype)  # (nbins, nsbins)
        nmodes = bin.nmodes1d[0][bin._iedges[..., 0]] * bin.nmodes1d[1][bin._iedges[..., 1]]
        return [(-1)**(ell1 + ell2) * in_bins.dot(per_bin) / nmodes for (ell1, ell2, _), per_bin in zip(ells, total)]

    toret = []
    for (ell1, ell2, _), per_bin in zip(ells, total):
        jl = [get_spherical_jn(ell1), get_spherical_jn(ell2)]

        def project(kvec):
            return jnp.sum(per_bin * jl[0](snorm * kvec[0]) * jl[1](snorm * kvec[1]))

        toret.append(1j**(ell1 + ell2) * jax.lax.map(project, bin.xavg))
    return toret


def compute_fkp3_shotnoise(*fkps, bin=None, los: str | np.ndarray='z', resampler='cic', interlacing=False, compensate=True, fields: tuple=None, **kwargs):
    r"""
    Compute the FKP shot noise for the bispectrum or the 3PCF.

    For the Sugiyama 3PCF, this is the sum over the triplets of particles with at least two the same, averaged over the separations in each bin.
    It must be subtracted from a 3PCF measured with ``bin_average=True``. By default, the 3PCF is measured at one separation per bin, and the
    shot noise of the bins shared by the first two legs is then underestimated, by about 1.2 times the width of the bins in cells.
    It is not accurate for separations below about 4 cells, nor with ``klimit``.

    Parameters
    ----------
    fkps : FKPField
        FKP fields.
    bin : BinMesh3SpectrumPoles or BinMesh3CorrelationPoles, optional
        Binning operator.
    los : str or array-like, optional
        Line-of-sight specification.
        If ``los`` is 'local', use local (varying) line-of-sight.
        Else, global line-of-sight: may be 'x', 'y' or 'z', for one of the Cartesian axes.
        Else, a 3-vector. In case of the sugiyama basis, 'local' and 'z' only are supported.
    resampler : str, Callable
        Resampler to read particule weights from mesh.
        One of ['ngp', 'cic', 'tsc', 'pcs'].
    interlacing : int, default=0
        If 0 or 1, no interlacing correction.
        If > 1, order of interlacing correction.
        Typically, 3 gives reliable power spectrum estimation up to :math:`k \sim k_\mathrm{nyq}`.
    compensate : bool, default=True
        If ``True``, applies compensation to the mesh after painting.
    fields : tuple, list, optional
        Field identifiers; pass e.g. [0, 0, 1] if the first two fields share the same positions.
    kwargs : dict
        Additional arguments for :meth:`ParticleField.paint`.

    Returns
    -------
    shotnoise : list
        Shot noise for each multipole.
    """
    fkps, fields = _format_meshes(*fkps, fields=fields)
    mattrs = fkps[0].attrs
    is_correlation = isinstance(bin, BinMesh3CorrelationPoles)
    # Sugiyama basis: in real spherical harmonics, with the particles painted on real meshes, as the estimator sees them
    if 'sugiyama' in bin.basis:
        mattrs = mattrs.clone(dtype=mattrs.rdtype)
    fkps = [fkp.clone(attrs=mattrs) for fkp in fkps]

    # ells
    ells = bin.ells
    shotnoise = [jnp.zeros_like(bin.xavg[..., 0]) for ill in range(len(ells))]
    kwargs.update(resampler=resampler, interlacing=interlacing, compensate=compensate)

    from . import resamplers
    resampler = resamplers.get_resampler(resampler)
    interlacing = max(interlacing, 1) >= 2

    if fields[2] == fields[1] + 1 == fields[0] + 2:
        return tuple(shotnoise)

    # Take the meshes as _format_meshes returned them. It has already resolved every repeated
    # field (`if mesh is None: meshes[imesh] = meshes[fields.index(field)]`).
    particles = []
    for fkp in fkps:
        if isinstance(fkp, FKPField):
            fkp = fkp.particles
        particles.append(fkp)

    mattrs = particles[0].attrs

    if 'scoccimarro' in bin.basis:

        if is_correlation: raise NotImplementedError

        # Eq. 58 of https://arxiv.org/pdf/1506.02729, 1 => 3
        if not (fields[0] == fields[1] == fields[2]):
            raise NotImplementedError
        cmeshw = particles[2].paint(**kwargs, out='complex')
        cmeshw = cmeshw.clone(value=cmeshw.value.at[(0,) * cmeshw.ndim].set(0.))  # remove zero-mode
        cmeshw2 = particles[0].clone(weights=particles[0].weights * particles[1].weights).paint(**kwargs, out='complex')
        cmeshw2 = cmeshw2.clone(value=cmeshw2.value.at[(0,) * cmeshw2.ndim].set(0.))  # remove zero-mode
        sumw3 = jnp.sum(particles[0].weights * particles[1].weights * particles[2].weights)
        del particles

        shotnoise = _compute_scoccimarro_S(cmeshw, cmeshw2, sumw3, bin=bin, los=los)
        shotnoise = [sn.real if ell % 2 == 0 else sn.imag for ell, sn in zip(ells, shotnoise)]

    else:
        # Eq. 45 - 46 of https://arxiv.org/pdf/1803.02132 in real spherical harmonics. Each product of weights is painted once, as a real
        # mesh (as the measured bispectrum or 3PCF sees the field), and the transforms are of real fields
        vlos = _format_los(los, ndim=mattrs.ndim)[1]
        vlos = None if vlos is None else tuple(float(component) for component in vlos)  # static, hashable
        # NOTE: when there is no interlacing, triumvirate compensates pk with aliasing_shotnoise in the shotnoise estimation (but in bk estimation?)
        # In jaxpower, we always compensate by the standard compensate
        kcirc = mattrs.kcoords(kind='circular', sparse=True)
        if interlacing:
            # interlaced meshes have no Nyquist planes (see ParticleField.paint), hence no self pairs there
            compensation = (1. if compensate else 1. / resampler.compensate(1., kcirc)**2) * _get_nyquist_mask(mattrs)
        else:
            compensation = resampler.aliasing_shotnoise(1., kcirc) * (resampler.compensate(1., kcirc)**2 if compensate else 1.)
        painted = {}  # real meshes kept for the next terms

        def get_key(legs):
            return tuple(sorted(fields[leg] for leg in legs))

        def paint(legs, out='real'):
            # Mesh of the product of the weights of these legs, painted once while kept in painted
            key = get_key(legs)
            if key not in painted:
                weights = prod([particles[leg].weights for leg in legs])
                painted[key] = particles[legs[0]].clone(weights=weights).paint(**kwargs, out='real')
            return painted[key].r2c() if out == 'complex' else painted[key]

        def keep(*keys):
            # Free the painted meshes no longer needed
            for key in list(painted):
                if key not in keys: painted.pop(key)

        # S111: sum of the weights cubed, times Y_lm of the line of sight of the estimator (x^ if local)
        uells = sorted(set(sum(ells, start=tuple())))
        s111 = {(ell, m): 0. for ell in uells for m in range(-ell, ell + 1)}

        if fields[0] == fields[1] == fields[2]:
            if uells == [0]:
                s111[0, 0] = jnp.sum(particles[0].weights * particles[1].weights * particles[2].weights)
            else:
                rmesh = paint((0, 1, 2))
                xvec = mattrs.rcoords(sparse=True) if vlos is None else vlos
                s111 = {(ell, m): jnp.sum(rmesh.value * get_Ylm(ell, m, reduced=True, real=True)(*xvec)) for ell, m in s111}
                del rmesh
                keep()
        origin = jnp.ones(bin.edges.shape[:-1])  # (nbins, 2)
        if is_correlation:
            # A leg sharing the particles of the third is at a separation of 0, which is one of the modes of the bin holding it
            nmodes = jnp.stack([bin.nmodes1d[axis][bin._iedges[..., axis]] for axis in range(2)], axis=-1)
            origin = jnp.where((bin.edges[..., 0] <= 0.) & (bin.edges[..., 1] > 0.), 1. / nmodes, 0.)
        if (0, 0, 0) in ells: shotnoise[ells.index((0, 0, 0))] += s111[0, 0] * jnp.prod(origin, axis=-1)

        # S122 is computed for each of the first two legs whose partner shares its particles with the third.
        # With the same three fields, the meshes of the two legs are the same, and they are computed in one pass
        for axes in [(0, 1)] if fields[0] == fields[1] == fields[2] else [(0,), (1,)]:
            axes = [axis for axis in axes if fields[1 - axis] == fields[2]]
            ells1 = sorted({ell[2] for ell in ells for axis in axes if ell[2] == ell[axis] and ell[1 - axis] == 0})
            if not ells1: continue
            bins1d = tuple(bin.bins1d[axis].clone(mattrs) for axis in axes)  # on the layout of these meshes
            s122 = _compute_sugiyama_S122(paint((1 - axes[0], 2)), paint((axes[0],), out='complex'), s111, compensation, bins1d=bins1d, ells=tuple(ells1), vlos=vlos)
            for axis, values in zip(axes, s122):
                for ill, ell in enumerate(ells):
                    if ell[2] == ell[axis] and ell[1 - axis] == 0:
                        shotnoise[ill] += values[ells1.index(ell[2])][bin._iedges[..., axis]] * origin[..., 1 - axis]

        # S113, if the first two legs share their particles
        if fields[0] == fields[1]:
            keep(get_key((2,)), get_key((0, 1)))
            if is_correlation:
                sbin = BinMeshNorm(mattrs, edges=jnp.unique(bin.edges), kind='real')
            else:
                # one bin per distinct |s|, from the table of i^2 + j^2 + k^2 (built here, out of jit), for meshes with the same cell size
                # along all axes; otherwise the distinct norms would be grouped within half the smallest cell size
                sbin = BinMeshNorm(mattrs, edges={'max': np.inf}, kind='real') if _is_same_spacing(mattrs, 'real') else None
            rmesh, cmesh = paint((2,)), paint((0, 1), out='complex')
            # Without sbin, the sum over M of each multipole is a mesh, so the multipoles are computed one at a time
            for ills in [range(len(ells))] if sbin is not None else [[ill] for ill in range(len(ells))]:
                s113 = _compute_sugiyama_S113(rmesh, cmesh, s111, compensation, bin=bin, sbin=sbin, ells=tuple(tuple(ells[ill]) for ill in ills), vlos=vlos)
                for ill, values in zip(ills, s113): shotnoise[ill] += values
            del rmesh, cmesh
        keep()
        if is_correlation:
            shotnoise = [sn.real / mattrs.cellsize.prod()**2 for sn in shotnoise]
        else:
            shotnoise = [sn.real if sum(ell[:2]) % 2 == 0 else sn.imag for ell, sn in zip(ells, shotnoise)]

    return list(shotnoise)


def get_sugiyama_window_convolution_coeffs(ell, ellin, odd_window: bool=False):  # observed ell, theory ell
    # Prefactor, eq. 63 of https://arxiv.org/pdf/1803.02132
    # ell = (ell_1, ell_2, L)
    # ellin = (ell_1', ell_2', L')
    coeffs = []
    H = wigner_3j(*ell, 0, 0, 0)
    if abs(H) < 1e-7: return coeffs
    #for ellw in itertools.product(*([range(max(ell) + max(ellin) + 1)] * 3)):
    for ellw in itertools.product(*[range(ell_ + ellin_ + 1) for ell_, ellin_ in zip(ell, ellin)]):
        if sum(ellw) % 2: continue
        # Odd window L_w are dropped, unless odd_window: the first-order wide-angle children
        # (L' odd, see get_wide_angle3_theory_coeffs) need them to reach an even observed L.
        if ellw[2] % 2 and not odd_window: continue
        # Cheap 3j triangle / parity pruning before the expensive 9j
        Hw = wigner_3j(*ellw, 0, 0, 0)
        if abs(Hw) < 1e-7: continue
        coeff = prod((2 * ell_ + 1) for ell_ in ell) * H
        for i in range(3): coeff *= wigner_3j(ell[i], ellin[i], ellw[i], 0, 0, 0)
        if abs(coeff) < 1e-7: continue
        coeff *= wigner_9j(*ellw, *ellin, *ell)
        if abs(coeff) < 1e-7: continue
        coeff /= wigner_3j(*ellin, 0, 0, 0) * Hw
        coeffs.append((ellw, coeff))
    return coeffs


@functools.lru_cache(maxsize=None)
def get_wide_angle3_theory_coeffs(ellin: tuple, wa_order: tuple=(1, 0)):
    r"""
    First-order wide-angle children of a theory TripoSH multipole, for the line of sight at :math:`\mathbf{x}_3`.

    The theory multipoles :math:`\zeta^{(0)}_{\ell_1\ell_2L}(r_1, r_2)` are defined about the triplet centroid,
    :math:`\hat{\mathbf{n}}_c = \hat{\mathbf{x}}_3 + (\mathbf{r}_1 + \mathbf{r}_2)_\perp / (3 x_3) + \mathcal{O}(r^2 / x_3^2)`,
    :math:`\mathbf{r}_i = \mathbf{x}_i - \mathbf{x}_3`. In the basis :math:`S_{\ell_1\ell_2L}(\hat{\mathbf{r}}_1, \hat{\mathbf{r}}_2, \hat{\mathbf{x}}_3)`
    of arXiv:1803.02132 this gives
    :math:`\zeta = \sum [\zeta^{(0)} + (r_1 / x_3) \zeta^{(1,0)} + (r_2 / x_3) \zeta^{(0,1)}] S`, with, for leg 1,
    :math:`\zeta^{(1,0)}_{\ell_1'\ell_2L'} \ni \frac{1}{3} \mathcal{D}^{LL'}_{\ell_1\ell_1'}(\ell_2) \zeta^{(0)}_{\ell_1\ell_2L}`,
    :math:`\ell_1' = \ell_1 \pm 1`, :math:`L' = L \pm 1`, and

    .. math::

        \mathcal{D}^{LL'}_{\ell\ell'}(\lambda) = (-1)^{\ell + 1} g_{LL'} (2\ell' + 1)
        \begin{pmatrix} 1 & \ell & \ell' \\ 0 & 0 & 0 \end{pmatrix}
        \begin{Bmatrix} \ell & \ell' & 1 \\ L' & L & \lambda \end{Bmatrix},
        \quad g_{L,L+1} = L \sqrt{\frac{(L+1)(2L+3)}{2L+1}}, \quad g_{L,L-1} = (L+1) \sqrt{\frac{L(2L-1)}{2L+1}}.

    Same for leg 2 with :math:`\ell_1 \leftrightarrow \ell_2`. Only the geometric line-of-sight change is included.
    See desi-gqc-notes, sec. "First-order wide-angle corrections".

    Parameters
    ----------
    ellin : tuple
        Theory multipole :math:`(\ell_1, \ell_2, L)`, at wide-angle order 0.
    wa_order : tuple, default=(1, 0)
        Wide-angle order, :math:`(1, 0)` (leg 1) or :math:`(0, 1)` (leg 2).

    Returns
    -------
    coeffs : list of (child, coeff), such that :math:`\zeta^{(n_1, n_2)}_\mathrm{child} \ni \mathrm{coeff} \, \zeta^{(0)}_\mathrm{ellin}`.
    """
    from .utils import _wigner_6j
    ellin, wa_order = tuple(int(ell) for ell in ellin), tuple(int(n) for n in wa_order)
    if wa_order not in [(1, 0), (0, 1)]:
        raise NotImplementedError('only first-order wide-angle terms (1, 0) and (0, 1) are implemented')
    leg = wa_order.index(1)
    ell, ell_other, L = ellin[leg], ellin[1 - leg], ellin[2]
    toret = []
    for ellp in (ell - 1, ell + 1):
        for Lp in (L - 1, L + 1):
            if ellp < 0 or Lp < 0 or not (abs(ellp - ell_other) <= Lp <= ellp + ell_other): continue
            if Lp == L + 1: g = L * np.sqrt((L + 1) * (2 * L + 3) / (2 * L + 1))
            else: g = (L + 1) * np.sqrt(L * (2 * L - 1) / (2 * L + 1))
            coeff = (-1)**(ell + 1) * g * (2 * ellp + 1) * wigner_3j(1, ell, ellp, 0, 0, 0) * _wigner_6j(ell, ellp, 1, Lp, L, ell_other) / 3.
            if abs(coeff) < 1e-10: continue
            child = (ellp, ell_other, Lp) if leg == 0 else (ell_other, ellp, Lp)
            toret.append((child, coeff))
    return toret


def get_wide_angle3_window_coeffs(ell, ellin, wain=(0, 0), wide_angle: bool=False):
    r"""
    Window coefficients :math:`(\ell^w, (n_1, n_2), \mathrm{coeff})` for observed sugiyama multipole ``ell`` and theory ``ellin``:
    the kernel multiplying :math:`\zeta_\mathrm{ellin}` is :math:`\sum \mathrm{coeff} \, Q^{(n_1, n_2)}_{\ell^w}(r_1, r_2) r_1^{n_1} r_2^{n_2}`.
    Without ``wide_angle``, these are the :func:`get_sugiyama_window_convolution_coeffs` terms at order ``wain``.
    With ``wide_angle``, ``ellin`` must be at order 0, and the first-order terms of its children
    (:func:`get_wide_angle3_theory_coeffs`) are folded in.
    """
    ellin, wain = tuple(ellin), tuple(wain)
    toret = [(q, wain, coeff) for q, coeff in get_sugiyama_window_convolution_coeffs(ell, ellin)]
    if wide_angle:
        if wain != (0, 0):
            raise ValueError('with wide_angle = True, theory multipoles must be given at wide-angle order (0, 0)')
        for wa in [(1, 0), (0, 1)]:
            for child, cchild in get_wide_angle3_theory_coeffs(ellin, wa):
                toret += [(q, wa, cchild * coeff) for q, coeff in get_sugiyama_window_convolution_coeffs(ell, child, odd_window=True)]
    return toret



def get_smooth3_window_bin_attrs(ells, ellsin=3, fields=None, return_ellsin: bool=False, basis: str='sugiyama', ellmax: int=4, wide_angle: bool=False):
    r"""
    Window multipoles to measure for an output binning (sugiyama or scoccimarro basis).

    Parameters
    ----------
    ells : list
        Observed multipole orders.
    ellsin : tuple
        Theory multipole orders.
    fields : tuple, list, optional
        3-tuple or 3-list of field identifiers, e.g. [1, 1, 1] if all 3 fields are the fields,
        [1, 2, 3] if all different. To take advantage of symmetries.
    ellmax : int, default=4
        For the scoccimarro basis: the largest window multipole leg :math:`\ell_1, \ell_2`. All the window multipoles the
        quadrature window uses are returned: :math:`\ell_1 + \ell_2` even, :math:`L` even with
        :math:`|\ell_1 - \ell_2| \leq L \leq \ell_1 + \ell_2`, and :math:`L \leq \max L_{\rm out} + \max L'` (the line-of-sight
        selection rule); theory multipoles are the even :math:`L' \leq 2\,` ``ellsin`` if an integer.
    wide_angle : bool, default=False
        Sugiyama basis only: return the window multipoles needed by :func:`compute_smooth3_spectrum_window` with
        ``wide_angle=True``, as a dictionary ``{(n1, n2): dict(ells=...)}`` per wide-angle order: the order-:math:`(n_1, n_2)`
        window has the line-of-sight leg (the third one) weighted by :math:`x^{-(n_1 + n_2)}` (:func:`get_wide_angle_selection_mesh`).
        If the first two fields are the same, :math:`Q^{(0,1)}_{\ell_1\ell_2L}(r_1, r_2) = Q^{(1,0)}_{\ell_2\ell_1L}(r_2, r_1)`,
        so only orders :math:`(0, 0)` and :math:`(1, 0)` are listed (with unsorted :math:`(\ell_1, \ell_2)` at :math:`(1, 0)`).

    Returns
    -------
    dict
    """
    if fields is None:
        fields = [1, 1, 1]
    if 'sugiyama' in basis:
        if isinstance(ellsin, numbers.Number):
            nellsin = ellsin
            ellsin = []
            for ellin in itertools.product(*[range(nellsin + 1) for _ in range(3)]):
                if sum(ellin) % 2: continue
                if ellin[2] % 2: continue
                if fields[1] == fields[0]: ellin = tuple(sorted(ellin[:2])) + ellin[2:]
                if ellin not in ellsin:
                    ellsin.append(ellin)
        ellsin = list(ellsin)
        non_zero_ellsin, ellw = [], []
        for ellin in ellsin:  # ell1 3-tuple, wain wide-angle order
            for ill, ell in enumerate(ells):
                coeffs = get_wide_angle3_window_coeffs(ell, ellin, wide_angle=wide_angle)
                if coeffs and ellin not in non_zero_ellsin:
                    non_zero_ellsin.append(ellin)
                ellw += [(ellw_, wa) for ellw_, wa, _ in coeffs]
    elif 'scoccimarro' in basis:
        if wide_angle:
            raise NotImplementedError('wide-angle orders are not supported for the scoccimarro basis')
        if isinstance(ellsin, numbers.Number):
            ellsin = list(range(0, 2 * ellsin + 1, 2))
        non_zero_ellsin = [ellin for ellin in ellsin if (ellin[0] if np.ndim(ellin) else ellin) % 2 == 0]
        Lmax = max(ells) + max(ellin[0] if np.ndim(ellin) else ellin for ellin in non_zero_ellsin)
        ellw = [(ell1, ell2, L) for ell1 in range(ellmax + 1) for ell2 in range(ell1 if fields[1] == fields[0] else 0, ellmax + 1)
                if (ell1 + ell2) % 2 == 0 for L in range(abs(ell1 - ell2), min(ell1 + ell2, Lmax) + 1, 2)]
        ellw = [(ellw_, (0, 0)) for ellw_ in ellw]
    else:
        raise NotImplementedError(f'unknown basis {basis}')
    canonical = set()
    for ellw_, wa in ellw:
        if fields[1] == fields[0]:
            # Q^{(n1, n2)}_{l1 l2 L}(r1, r2) = Q^{(n2, n1)}_{l2 l1 L}(r2, r1): keep l1 <= l2 at order (0, 0),
            # and n1 >= n2 at first order -- compute_smooth3_spectrum_window reads the transpose
            if wa[1] > wa[0] or (wa[1] == wa[0] and ellw_[0] > ellw_[1]):
                ellw_, wa = tuple(ellw_[1::-1]) + tuple(ellw_[2:]), tuple(wa[::-1])
        canonical.add((tuple(ellw_), tuple(wa)))
    if wide_angle:
        ellw = {wa: dict(ells=sorted(ellw_ for ellw_, wa_ in canonical if wa_ == wa), basis='sugiyama', mask_edges='')
                for wa in sorted(set(wa for _, wa in canonical))}
    else:
        ellw = dict(ells=sorted(ellw_ for ellw_, _ in canonical), basis='sugiyama', mask_edges='')
    if return_ellsin:
        return ellw, non_zero_ellsin
    return ellw


def get_scoccimarro_symmetrization_matrix(kin=None, kin_ordered=None, edges_ordered=None,
                                          fix_legs=None, atol=1e-9):
    r"""
    Matrix :math:`S` scattering an ordered theory vector onto the unordered
    :math:`(k_1', k_2', k_3')` grid that :func:`compute_smooth3_spectrum_window` integrates
    over: ``theory_unordered = S @ theory_ordered``.

    The estimator bins ordered triangles :math:`k_1' \leq k_2' \leq k_3'`, but the window
    convolution runs over all of :math:`k'`-space, so the matrix must be given the unordered
    grid (pass ``edgesin`` as raw per-axis edges and it builds one). Filling that grid requires
    knowing :math:`B_{L'}` at each ordering, which is a theory-side question and is only a
    relabelling when the multipole is invariant under the permutation.

    Validity, per multipole, if the three :math:`\delta`-fields are the same:

    - ``fix_legs=(2,)``: exact for every :math:`L'`.
      The scoccimarro :math:`B_{L'}` is referred to :math:`\hat{k}_3 \cdot \hat{z}` (the estimator applies the output Legendre to the
      third leg), and swapping :math:`k_1 \leftrightarrow k_2` leaves that leg alone, so
      :math:`B_{L'}(k_1,k_2,k_3) = B_{L'}(k_2,k_1,k_3)` identically.
    - ``fix_legs=None`` (all permutations): exact for :math:`L' = 0` only, since :math:`B_0` is
      an orientation average of a rigid triangle and therefore symmetric. For :math:`L' > 0`
      a reordering moves the line-of-sight reference to a different leg, mixing :math:`L` and
      involving the second angular coordinate this basis drops -- so it is something other than a relabelling,
      and the theory must supply those entries itself.

    Rows with no admissible permutation are left at zero, i.e. that part of :math:`k'`-space
    contributes nothing; the box-limit sum rule then falls short by the corresponding weight,
    which is the honest signal that the theory is incomplete there.

    Either grid may be left out and is then inferred from the other:

    - ``kin_ordered=None``: taken as the distinct sorted triples occurring in ``kin``, in order
      of first appearance.
    - ``kin=None``: built as every distinct permutation of ``kin_ordered``. Note this ignores
      ``fix_legs`` on purpose -- the grid is a property of :math:`k'`-space, not of any one
      multipole's symmetry, so a single grid (hence a single window matrix) serves every
      :math:`L'`, each with its own ``fix_legs`` and therefore its own :math:`S`.

    Parameters
    ----------
    kin : array_like, optional
        ``(n_unordered, 3)`` representative :math:`(k_1', k_2', k_3')` of the grid the window
        matrix is built on (``wmatrix.theory.get(...).coords('k')``). Inferred from
        ``kin_ordered`` when absent.
    kin_ordered : array_like, optional
        ``(n_ordered, 3)`` representative triangles of the ordered theory vector. Inferred from
        ``kin`` when absent.
    edges_ordered : array_like, optional
        ``(n_ordered, 3, 2)`` bin edges of the ordered vector. Permuted alongside a ``kin``
        built here and returned, so the caller can construct ``edgesin`` without redoing the
        permutation enumeration.
    fix_legs : tuple, optional
        Leg positions the permutation must leave in place, e.g. ``(2,)`` to keep the third leg
        third. ``None`` allows every permutation.
    atol : float, default=1e-9
        Tolerance of the fixed-leg check. Matching a sorted triple to a row of ``kin_ordered``
        is exact: both grids are expected to come from the same edges, hence bitwise equal.

    Returns
    -------
    S : np.ndarray
        ``(n_unordered, n_ordered)``, entries 0 or 1.
    kin : np.ndarray
        The unordered grid, as passed or as built.
    kin_ordered : np.ndarray
        The ordered grid, as passed or as inferred. Returned so the column order of ``S`` is
        never in doubt.
    edges : np.ndarray or None
        ``(n_unordered, 3, 2)`` permuted edges, when ``edges_ordered`` was given and ``kin`` was
        built here; ``None`` otherwise.
    """
    if kin is None and kin_ordered is None:
        raise ValueError('provide at least one of kin, kin_ordered')
    edges = None
    if kin_ordered is None:
        kin = np.asarray(kin, dtype='f8')
        sorted_kin = np.sort(kin, axis=-1)
        # unique returns first occurrences; re-sorting the indices restores input order
        index = np.unique(sorted_kin, axis=0, return_index=True)[1]
        kin_ordered = sorted_kin[np.sort(index)]
    elif kin is None:
        kin_ordered = np.asarray(kin_ordered, dtype='f8')
        eo = None if edges_ordered is None else np.asarray(edges_ordered, dtype='f8')
        # every permutation of every ordered row, ordered-row-major as the nested loop was
        perms = np.array(list(itertools.permutations(range(3))))
        rows = kin_ordered[:, perms].reshape(-1, 3)
        erows = None if eo is None else eo[:, perms].reshape(-1, 3, eo.shape[-1])
        # dedupe on the box when edges are known (degenerate legs give identical boxes),
        # else on the triple
        keys = rows if erows is None else erows
        index = np.unique(keys.reshape(len(rows), -1), axis=0, return_index=True)[1]
        index = np.sort(index)
        kin = rows[index]
        if erows is not None: edges = erows[index]
    kin, kin_ordered = np.asarray(kin, dtype='f8'), np.asarray(kin_ordered, dtype='f8')
    fix = () if fix_legs is None else tuple(int(leg) for leg in np.atleast_1d(fix_legs))
    sorted_kin = np.sort(kin, axis=-1)
    # group both grids by their sorted triple: rows sharing a group are permutations of each other
    keys = np.concatenate([np.sort(kin_ordered, axis=-1), sorted_kin])
    groups, index_1d = np.unique(keys, axis=0, return_inverse=True)
    index_1d = index_1d.ravel()
    inv_ordered, inv_kin = index_1d[:len(kin_ordered)], index_1d[len(kin_ordered):]
    # column of each group, -1 where the group has none; reversed so the first ordered row wins
    column = np.full(len(groups), -1)
    column[inv_ordered[::-1]] = np.arange(len(kin_ordered))[::-1]
    # admissible only if sorting leaves every fixed leg where it already is
    admissible = np.all(np.abs(kin[:, fix] - sorted_kin[:, fix]) <= atol, axis=-1)
    S = np.zeros((len(kin), len(kin_ordered)))
    rows = np.flatnonzero(admissible & (column[inv_kin] >= 0))
    S[rows, column[inv_kin][rows]] = 1.
    return S, kin, kin_ordered, edges


def compute_smooth3_spectrum_window(window, edgesin: np.ndarray | tuple, ellsin: tuple=None, bin: BinMesh3SpectrumPoles=None,
                                    batch_size: int=None, pbar: bool=False, rows=None, return_identity: bool=False, wide_angle: bool=False,
                                    flags: tuple=('quadrature',)) -> WindowMatrix:
    r"""
    Compute the "smooth" (no binning effect) bispectrum window matrix.

    Sugiyama basis: the harmonic (TripoSH) convolution through 2D FFTlogs. Scoccimarro basis: a deterministic quadrature
    in the kernel variables :math:`\mathbf{q}_i = \mathbf{k}_i - \mathbf{k}_i^\prime` with every measured window multipole exact
    (desi-gqc-notes, "Scoccimarro basis"); output rows are split over the jax processes (run one per GPU, e.g.
    ``srun -n 4 --gpus-per-node=4`` with ``jax.distributed.initialize()``) and gathered over MPI.

    The accuracy settings are fixed at their converged values. Sugiyama basis: the theory basis is built from 16
    Gauss-Legendre sub-nodes per theory bin per axis, and the output bins are averaged with 8. Scoccimarro basis: the window
    is integrated on tensor cubic B-splines over the ``edgesin`` cells (on 0.02 cells ~10x better than trilinear hats, at the
    same cost), the model projected onto them (:math:`L^2`, over the triangle region) and the projection folded into the
    returned window; the quadrature rules are :data:`default_scoccimarro_rules_iso` for :math:`Q_{000}` and
    :data:`default_scoccimarro_rules_aniso` for the others, and the kernel grid is set from the window size and the theory
    step (:func:`_get_scoccimarro_qgrid`; for LRG1, cells of :math:`2\times10^{-5}` to :math:`2\times10^{-3}\,h\,\mathrm{Mpc}^{-1}`,
    35 response nodes from steps of :math:`0.0025` to :math:`0.08`, to :math:`q \simeq 0.96`).

    Parameters
    ----------
    window : ObservableTree, MeshAttrs
        Configuration-space window multipoles :math:`Q_{\ell_1\ell_2L}(s_1, s_2)`, sugiyama basis. For the scoccimarro basis
        they must include :math:`Q_{000}`; a missing :math:`(\ell_2, \ell_1, L)` is the stored :math:`(\ell_1, \ell_2, L)`
        transposed; wide-angle orders are not supported.
        A :class:`MeshAttrs` instance can be directly provided, in case the selection function is trivial (constant), i.e. a periodic box.
        The window matrix then only accounts for the binning. It averages the theory over each output bin, with the measure :math:`k_1^2 k_2^2`
        (sugiyama, for a theory constant in each theory bin) or :math:`k_1 k_2 k_3` over the closed triangles (scoccimarro), and does not mix
        multipoles. Modes are continuous. The discrete modes of the mesh are not accounted for.
    edgesin : np.ndarray | tuple
        Theory bin edges. Scoccimarro basis: one 1D array (or (nbin, 2)), contiguous, the same for the three legs; the
        widths may vary (e.g. coarser at high k), the cubic basis then being only continuous where they change.
    ellsin : tuple, optional
        Theory multipole orders; optional when ``edgesin`` is an ``ObservableTree``. Scoccimarro basis (default (0, 2, 4)):
        an integer :math:`L'` is the Legendre multipole; a tuple :math:`(L', M')`, :math:`M' \geq 1`, the response to
        :math:`\mathrm{Re}\, Y_{L'M'}` of the line of sight in the theory triangle's frame (polar axis :math:`\hat{k}_3'`,
        :math:`\mathbf{k}_1'` in the :math:`x'z'` half-plane), so that a model's :math:`M' \neq 0` part enters as
        :math:`2 W_{(L', M')} B_{L'M'}`.
    bin : BinMesh3SpectrumPoles
        Output binning.
    batch_size : int, optional
        Sugiyama basis: number of theory bins whose 2D FFTlog pair is evaluated in parallel (``None``: the largest batch
        whose ``(batch_size, n1, n2)`` complex intermediate stays within 1 GB, capped at 64). Scoccimarro basis: integration
        points per output-bin point per compiled call (``None``: 1.5e5; 3e4 for :math:`M' \neq 0` columns on 40 GB cards).
        Lower it on out-of-memory; results do not depend on it.
    pbar : bool, default=False
        Show progress (sugiyama: over the terms of the multipole sums; scoccimarro: over the output rows).
    rows : array, optional
        Scoccimarro basis: output rows to compute (others are zero); default all.
    return_identity : bool, default=False
        Scoccimarro basis: also return :math:`I`, the window matrix of an infinite uniform survey (:math:`Q_{000} = 1`, the
        others zero, so :math:`k' = k`): each row is the output-bin average of the theory basis functions, with the same
        output-bin rule as the window. For predictions :math:`B_{\rm box} + (W - I)\, t` and identity-level tests.
    wide_angle : bool, default=False
        Sugiyama basis only: include the first-order wide-angle correction for the line of sight at the third point, for
        theory multipoles defined about the triplet centroid (plane-parallel models). The theory multipoles stay at
        wide-angle order :math:`(0, 0)`; the order-1 terms are folded into the window kernel in configuration space
        (:func:`get_wide_angle3_theory_coeffs`), where they are algebraic. ``window`` must then carry ``wa_orders``
        :math:`(0, 0)` and :math:`(1, 0)` (and :math:`(0, 1)`, unless the first two fields are the same), the latter computed
        with the line-of-sight leg weighted by :math:`1 / x`, see :func:`get_smooth3_window_bin_attrs` with ``wide_angle=True``.
        Only the geometric line-of-sight change is included.
    flags : tuple, default=('quadrature',)
        Same flags as :func:`compute_smooth2_spectrum_window`: ``'quadrature'``, or ``'fftlog'`` with options ``'tophat'`` and ``'cubic'``.
        Scoccimarro basis: ``'quadrature'`` only (its own deterministic quadrature); what follows is for the sugiyama basis.
        ``'fftlog'``: FFTlog transforms, ``window`` must be sampled on log-spaced separation grids, each theory bin being a spline basis
        sampled on the FFTlog :math:`k` grid.
        ``'tophat'`` (with ``'fftlog'``): each theory bin is, on each leg, the top hat over its edges transformed to configuration space analytically
        (:class:`jaxpower.utils.BesselIntegral`, exact integral of :math:`k^2 j_\\ell(ks)` over the bin), the 2D theory being the
        product of the two legs', instead of a spline basis sampled on the FFTlog :math:`k` grid and transformed by FFTlog. The
        sampled basis needs several FFTlog nodes per theory bin: with fewer, consecutive bins catch different numbers of nodes,
        and some none at all (with 1024 points per axis, 0.7 nodes per bin of :math:`\\Delta k = 0.0025` at :math:`k = 0.2`): the
        window rows then alternate, and some theory bins get no weight. The top hat is exact at any node density.
        ``'cubic'`` (with ``'fftlog'``): average the FFTlog output onto the output bins with a cubic spline instead of a linear one.
        ``'quadrature'``: no FFTlog. The window is separable per leg: each element is
        :math:`\\int ds_1 s_1^2 \\int ds_2 s_2^2\\, \\bar{j}_{\\ell_1, o_1}(s_1) T_{\\ell'_1, i_1}(s_1)\\, Q(s_1, s_2)\\, \\bar{j}_{\\ell_2, o_2}(s_2) T_{\\ell'_2, i_2}(s_2)`,
        with :math:`T` the theory bin's top hat (as with ``'tophat'``) and :math:`\\bar{j}` the :math:`k^2`-weighted average of :math:`j_\\ell(ks)` over
        the output bin, both analytic, on Gauss-Legendre nodes per leg (pieces geometric at small :math:`s`, then linear, no longer than half
        the period of the fastest oscillation, :math:`\\pi / (k_{\\rm max} + k'_{\\rm max})`, up to the largest :math:`s` where the window is
        non-zero); only :math:`Q(s_1, s_2)` (smooth) is interpolated onto them, by a cubic spline in :math:`\\ln s` along each leg. No FFTlog
        node density to choose, no aliasing of the top hats at large :math:`s`; ``batch_size`` is then unused.

    Returns
    -------
    wmat : WindowMatrix
        Not normalized by the measured ``norm``. Scoccimarro basis: the theory of each multipole is the model's values at
        the window's theory coordinates ``(npoint, 3)``, points :math:`(k_1, k_2, k_3)` that all close a triangle (2
        Gauss-Legendre points per leg in the theory cells the triangle condition does not cut, 3 in those it cuts: ~71k for
        0.02 cells to 0.48, within 0.01 sigma of one mock of 5 everywhere on the LRG1 window): evaluate the model there and
        multiply. Their ``k_edges`` ``(npoint, 3, 2)`` are the theory cells of ``edgesin`` the points lie in, so that the theory
        edges travel with the window (since 2026-12-20; :func:`ic.compute_smooth3_ic_window` reads them).
    identity : WindowMatrix, if ``return_identity`` (scoccimarro basis).
    """
    flags = _get_smooth_window_flags(flags)
    if 'scoccimarro' in bin.basis:
        if 'quadrature' not in flags:
            raise NotImplementedError("the scoccimarro basis needs flags=('quadrature',)")
        if wide_angle:
            raise NotImplementedError('wide-angle orders are not supported for the scoccimarro basis')
        value, identity, kin, kin_edges, ellsin, wa_orders = _compute_smooth3_spectrum_window_scoccimarro(
            window, edgesin, ellsin=(0, 2, 4) if ellsin is None else ellsin, bin=bin,
            rows=rows, return_identity=return_identity, batch_size=1.5e5 if batch_size is None else batch_size, pbar=pbar)
    else:
        value, identity, kin, kin_edges, ellsin, wa_orders = _compute_smooth3_spectrum_window_sugiyama(
            window, edgesin, ellsin=ellsin, bin=bin, batch_size=batch_size, pbar=pbar, wide_angle=wide_angle, flags=flags)
    observable = Mesh3SpectrumPoles([Mesh3SpectrumPole(k=bin.xavg, k_edges=bin.edges, nmodes=bin.nmodes[ill], num_raw=jnp.zeros_like(bin.xavg[..., 0]),
                                                       basis=bin.basis, ell=ell) for ill, ell in enumerate(bin.ells)])
    kin = jnp.asarray(kin)
    theory = ObservableTree([Mesh3SpectrumPole(k=kin, k_edges=kin_edges, num_raw=jnp.zeros_like(kin[..., 0]), basis='sugiyama') for _ in ellsin],
                            ells=ellsin, wa_orders=wa_orders)
    wmat = WindowMatrix(observable=observable, theory=theory, value=jnp.asarray(value))
    if identity is not None:
        return wmat, wmat.clone(value=jnp.asarray(identity))
    return wmat


def _compute_smooth3_spectrum_window_scoccimarro(window, edgesin, ellsin=(0, 2, 4), bin=None, rows=None, return_identity=False,
                                                batch_size=1.5e5, pbar=False):
    """
    Scoccimarro window by deterministic quadrature; arguments as :func:`compute_smooth3_spectrum_window`. Returns (window
    matrix (nrow, len(ellsin) x npoint), identity matrix or None, theory points (npoint, 3), the theory cell of each point on
    each leg (npoint, 3, 2), theory multipoles, wide-angle orders).
    """
    periodic = isinstance(window, MeshAttrs)  # The window matrix is then the identity matrix, which only accounts for the binning
    if not periodic and 'wa_orders' in window.labels(return_type='keys') and any(np.any(np.asarray(wa)) for wa in window.wa_orders):
        raise NotImplementedError('wide-angle window orders are not supported')
    ells, ellsin = list(bin.ells), [ell if np.ndim(ell) else int(ell) for ell in ellsin]
    columns = [(int(ell[0]), int(ell[1]), False) if np.ndim(ell) else (ell, 0, True) for ell in ellsin]   # theory columns (L', M', Legendre?)

    # 1. Theory basis over the theory cells (product bins of edgesin in (k1', k2', k3') that contain a closed triangle)
    basis = _get_scoccimarro_theory_basis(edgesin[0] if isinstance(edgesin, (tuple, list)) else edgesin, basis='cubic')
    nnode = len(basis['knodes'])

    # quadrature rules per multipole
    def get_rules(ell):
        return default_scoccimarro_rules_iso if ell == (0, 0, 0) else default_scoccimarro_rules_aniso

    rows_fn = []
    if not periodic:
        # 2. Window multipoles: the measured ones, plus the transpose (l2, l1, L) of any not measured
        s = np.asarray(next(iter(window)).coords()['s1'])
        parts = []  # (l1, l2, L, Q)
        for ell in window.ells:
            Q = np.asarray(window.get(tuple(ell)).value()).real
            parts.append(tuple(ell) + (Q,))
            if ell[0] != ell[1] and (ell[1], ell[0], ell[2]) not in [tuple(e) for e in window.ells]:
                parts.append((ell[1], ell[0], ell[2], Q.T))
        if not any(part[:3] == (0, 0, 0) for part in parts): raise ValueError('window must contain Q000')

        passes = {}  # multipoles with the same rules are integrated in one pass (one set of compiled kernels)
        for part in parts:
            passes.setdefault(tuple(sorted(get_rules(part[:3]).items())), []).append(part)

        # 3. Kernel magnitudes, from the window extent and the theory grid
        Q000 = next(part[3] for part in parts if part[:3] == (0, 0, 0))
        qgrid = _get_scoccimarro_qgrid(s, Q000, basis, kmax=np.max(bin.edges))
        rows_fn = [_get_scoccimarro_window_rows(group, s, qgrid, ells, columns, basis, dict(key), batch_size=batch_size) for key, group in passes.items()]

    # 4. Rows, split over the jax processes. The identity row is the q = 0 limit: the basis averaged over the output bin
    #    (Legendre L' = L block only)
    edges = [(ell, edge) for ell in ells for edge in np.asarray(bin.edges)]
    selected = np.arange(len(edges)) if rows is None else np.asarray(rows)
    mine = selected[jax.process_index()::jax.process_count()]
    value = np.zeros((len(mine), len(ellsin) * nnode))   # columns: theory multipole, then node
    # For a periodic box, the rows of the window matrix are those of the identity matrix
    identity = value if periodic else np.zeros_like(value) if return_identity else None
    rules_identity, inodes, shape = get_rules((0, 0, 0)), basis['inodes'], basis['shape']
    if pbar and jax.process_index() == 0:
        from tqdm import tqdm
        mine_iter = tqdm(mine, desc='window rows')
    else:
        mine_iter = mine
    for irow, row in enumerate(mine_iter):
        ell, edge = edges[row]
        if rows_fn: value[irow] = sum(fn(edge, ell) for fn in rows_fn).T.ravel()
        if identity is not None and ell in ellsin:
            points, weights = _get_scoccimarro_bin_rule(edge, rules_identity['nbin'], rules_identity['ntet'])
            box = np.einsum('p,px,py,pz->xyz', weights, *[np.asarray(_get_scoccimarro_basis_weights(jnp.asarray(points[:, axis]), basis, shape[axis])) for axis in range(3)])
            identity[irow, ellsin.index(ell) * nnode:(ellsin.index(ell) + 1) * nnode] = box.ravel()[(inodes[:, 0] * shape[1] + inodes[:, 1]) * shape[2] + inodes[:, 2]]

    # 5. Every process's rows, on every process: MPI Gatherv in host memory (variable row counts); rows nobody computed are zero
    local = [value] + ([identity] if return_identity else [])
    if jax.process_count() > 1:
        mpicomm = get_mpicomm()
        if mpicomm is None or mpicomm.size != jax.process_count():
            raise RuntimeError('gathering window rows needs one MPI rank per jax process (launch with srun / mpirun)')
        mine, *local = (_gather_mpi(array, mpiroot=None, mpicomm=mpicomm) for array in [np.asarray(mine, dtype='i8')] + local)
    matrices = [np.zeros((len(edges), array.shape[1])) for array in local]
    for full, array in zip(matrices, local): full[mine] = array

    # 6. Theory in terms of (k1, k2, k3): fold the projection of the model onto the basis into the matrices (each
    #    (nrow, len(ellsin) x nnode), columns by theory multipole, then node)
    kpoints, project = _get_scoccimarro_theory_projection(basis)
    value, *identity = [np.concatenate([project(block) for block in np.split(matrix, len(ellsin), axis=1)], axis=1) for matrix in matrices]
    # the theory cell of each point on each leg (the points are inside the cells), so that the theory edges travel with the window:
    # ic.compute_smooth3_ic_window rebuilds the basis from them
    edgesin = np.asarray(edgesin[0] if isinstance(edgesin, (tuple, list)) else edgesin, dtype='f8')
    if edgesin.ndim == 1: edgesin = np.column_stack([edgesin[:-1], edgesin[1:]])
    kedges = edgesin[np.searchsorted(edgesin[:, 1], kpoints)]
    return value, identity[0] if return_identity else None, kpoints, kedges, list(ellsin), [(0, 0)] * len(ellsin)


def _compute_smooth3_spectrum_window_sugiyama(window, edgesin, ellsin=None, bin=None, batch_size=None, pbar=False, wide_angle=False, flags=('quadrature',)):
    """Sugiyama window through the harmonic (TripoSH) convolution: (matrix, None, theory k, theory k edges, theory ells, wide-angle orders)."""
    ells = bin.ells
    if isinstance(edgesin, ObservableTree):
        ellsin = edgesin.ells
        if 'wa_orders' in edgesin.labels(return_type='keys'):
            ellsin = [(ell, wa) for ell, wa in zip(edgesin.ells, edgesin.wa_orders)]
        pole = next(iter(edgesin))
        edgesin = jnp.asarray(pole.edges('k'))

    else:
        if not isinstance(edgesin, (list, tuple)):
            edgesin = (edgesin,)
        edgesin = tuple(edgesin)
        edgesin += (edgesin[-1],) * (bin.xavg.shape[-1] - len(edgesin))
        grid_edgesin = []
        for edge in edgesin:
            if edge.ndim == 1: edge = jnp.column_stack([edge[:-1], edge[1:]])
            grid_edgesin.append(edge)
        def _cproduct(arrays):
            grid = jnp.meshgrid(*arrays, sparse=False, indexing='ij')
            return jnp.column_stack([tmp.ravel() for tmp in grid])

        # of shape (nbins, ndim, 2)
        edgesin = jnp.stack([_cproduct([edge[..., iedge] for edge in grid_edgesin]) for iedge in range(2)], axis=-1)

    ellsin = [(ellin[0], tuple(ellin[1])) if isinstance(ellin[0], tuple) else (ellin, (0, 0)) for ellin in ellsin]

    def get_passes(ellin, wain, ell):
        # Theory multipoles contributing to the observed `ell`: `ellin` itself, plus its
        # k1 <-> k2 swap wherever that swap is not already a requested theory multipole.
        # Returned as (theory ell, swap, coeffs), coeff-less pairs dropped -- so the progress
        # bar below counts exactly the passes the loop then runs.
        ellin_swap = tuple(ellin[1::-1]) + ellin[2:]
        toret = [(ellin, False)]
        if ellin[1] != ellin[0] and (ellin_swap, wain) not in ellsin:
            toret.append((ellin_swap, True))
        return [(ellt, swap, coeffs) for ellt, swap in toret
                if (coeffs := get_wide_angle3_window_coeffs(ell, ellt, wain=wain, wide_angle=wide_angle))]

    if isinstance(window, MeshAttrs):
        # Fraction of the k-space volume of each output bin that lies in each theory bin, product of the two legs, (nbins, nbinsin)
        out_edges, in_edges = np.asarray(bin.edges)[:, None], np.asarray(edgesin)[None]
        binning = {}
        for swap in [False, True]:  # with swap, the first leg of the output bin reads the second leg of the theory bin
            leg_edges = in_edges[:, :, ::-1] if swap else in_edges
            overlap = np.minimum(out_edges[..., 1], leg_edges[..., 1])**3 - np.maximum(out_edges[..., 0], leg_edges[..., 0])**3
            binning[swap] = np.prod(np.clip(overlap, 0., None) / (out_edges[..., 1]**3 - out_edges[..., 0]**3), axis=-1)
        wmat = np.zeros((len(ells), len(bin.edges), len(ellsin), len(edgesin)))
        for (ill, ell), (illin, (ellin, wain)) in itertools.product(enumerate(ells), enumerate(ellsin)):
            for _, swap, coeffs in get_passes(ellin, wain, ell):
                # Only Q_000 = 1 contributes, the other window multipoles being zero
                wmat[ill, :, illin] += sum(coeff for q, n, coeff in coeffs if tuple(q) == (0, 0, 0) and tuple(n) == (0, 0)) * binning[swap]
        wmat = wmat.reshape(len(ells) * len(bin.edges), -1)
        return wmat, None, jnp.mean(edgesin, axis=-1), edgesin, [ell[0] for ell in ellsin], [ell[1] for ell in ellsin]

    kout = bin.xavg

    from .fftlog import SpectrumToCorrelation, CorrelationToSpectrum
    from .cov2 import matrix_spline_interp, matrix_rebin
    from .utils import BesselIntegral

    # interp_order=1, not 3. A cubic spline basis rings. Defined here, before the nested helpers that close over it.
    # 'cubic' applies to the output-bin average only, which does not ring.
    interp_order = 1
    out_interp_order = 3 if 'cubic' in flags else interp_order

    # Per-bin work is only a few length-n FFTs, so with batch_size = 1 (what lax.map does when given
    # None) the run is dominated by launch latency rather than arithmetic -- most of all on a GPU.
    # Size the batch against the dominant (batch_size, n1, n2) complex intermediate instead.
    if batch_size is None:
        memory_target = 1024**3  # bytes
        batch_size_max = 64
        _wshape = [len(c) for c in next(iter(window)).coords().values()]
        _nbytes = int(np.prod(_wshape)) * 16  # complex128
        batch_size = int(np.clip(memory_target // max(_nbytes, 1), 1, batch_size_max))
    batch_size = max(int(batch_size), 1)

    window_has_wa = 'wa_orders' in window.labels(return_type='keys')
    window_labels = window.labels(return_type='flatten')

    def get_w_label(q, wain):
        r"""Label of the window multipole a term reads, and whether it comes in transposed.

        :math:`Q^{(n_1, n_2)}_{\ell_1\ell_2L}(r_1, r_2) = Q^{(n_2, n_1)}_{\ell_2\ell_1L}(r_2, r_1)`: a transposed read
        swaps the wide-angle orders too -- else :math:`Q^{(0, 1)}` would silently be read as :math:`Q^{(1, 0)}`."""
        q, wain = tuple(q), tuple(wain)
        if not window_has_wa and wain != (0, 0):
            raise ValueError('wa_orders must be provided in input window')

        def label(q, wain):
            kw = dict(ells=q)
            if window_has_wa: kw.update(wa_orders=wain)
            return kw

        kw = label(q, wain)
        if kw in window_labels: return kw, False
        kw_transpose = label(q[1::-1] + q[2:], wain[::-1])
        if kw_transpose in window_labels: return kw_transpose, True
        return kw, False

    def has_w(q, wain):
        """Whether ``window`` carries this multipole at all; absent ones contribute exactly zero."""
        kw, _ = get_w_label(q, wain)
        return kw in window_labels

    def get_w(q, wain):
        kw, transpose = get_w_label(q, wain)
        if kw in window_labels:
            value = window.get(**kw).value().real
            if transpose:
                value = jnp.swapaxes(value, 0, 1)
            return value
        return jnp.zeros(())

    s_window = tuple(next(iter(window)).coords().values())

    def get_kernel(terms):
        """Window kernel sum coeff Q^{(n1, n2)}_w(r1, r2) r1^n1 r2^n2 of a list of (w, (n1, n2), coeff) terms."""
        return sum(coeff * get_w(q, n) * s_window[0][:, None]**n[0] * s_window[1][None, :]**n[1] for q, n, coeff in terms)

    def axis_basis_matrices(edges, k_axes, kind, nsub=1):
        """Per-axis (separable) replacement for the sharp tophat/read: build,
        for each axis independently, a small matrix of shape (n_k_axis,
        n_unique_axis) (kind='spline', input/theory side: a smooth spline basis
        function per distinct bin center, matrix_spline_interp) or
        (n_unique_axis, n_k_axis) ('rebin', output side: a proper k^2-weighted
        bin average, matrix_rebin), keyed by the axis's distinct bin
        centers/edges -- never the full (nbins1 x nbins2, n_k1 x n_k2) dense
        tensor (edges may be a masked/paired list, e.g. sugiyama-diagonal's
        k1=k2, not a full product grid; this stays correct and small either
        way). Returns (index_per_bin (nbins, ndim), matrices list).

        ``nsub`` > 1 replaces each bin's single representative midpoint by
        ``nsub`` Gauss-Legendre sub-nodes spanning the bin, so the basis
        represents the bin rather than its centre (``nsub = 1`` puts the single
        node at the centre and reproduces the midpoint construction exactly).
        """
        edges = np.asarray(edges)
        centers = edges.mean(axis=-1)
        ndim = centers.shape[-1]
        index_per_bin = np.empty(centers.shape, dtype=np.int64)
        matrices = []
        for d in range(ndim):
            u, first_idx, inv = np.unique(centers[:, d], return_index=True, return_inverse=True)
            index_per_bin[:, d] = inv
            kk = np.asarray(k_axes[d])
            unique_edges = edges[first_idx, d, :]
            if nsub > 1:
                # Sub-node construction, shared by both kinds. 'spline' sums the sub-node
                # interpolation weights and never averages them: the sum over all bins of a
                # partition-of-unity interpolant must stay 1 at every k. As nsub
                # grows the summed basis tends to the sharp tophat indicator that tiles the bins
                # exactly, so nsub interpolates monotonically between the midpoint spline (nsub = 1) and that
                # tophat. 'rebin' instead averages, weighted by the k^2 measure, matching
                # matrix_rebin's definition.
                from .pt import integration
                # bounds are per unique bin, so the nodes come out (n_unique, nsub) directly,
                # with weights already carrying the bin width
                integ_sub = integration(unique_edges[:, :1], unique_edges[:, 1:], size=nsub)
                ksub, wsub_bin = np.asarray(integ_sub.x()), np.asarray(integ_sub.w)
                if kind == 'spline':
                    # theory known at the sub-nodes, evaluated on the fftlog grid
                    Msub = matrix_spline_interp(jnp.asarray(ksub.ravel()), kk, interp_order=interp_order)
                    M = jnp.sum(Msub.reshape(Msub.shape[0], *ksub.shape), axis=-1)       # (n_k, n_unique)
                    _lo, _hi = unique_edges.min(), unique_edges.max()
                    M = M * ((kk >= _lo) & (kk <= _hi))[:, None]
                else:
                    # opposite direction: the transformed spectrum is known on the fftlog grid and
                    # is read at the sub-nodes, then averaged over the bin with the k^2 measure
                    Msub = matrix_spline_interp(kk, jnp.asarray(ksub.ravel()), interp_order=out_interp_order)
                    Msub = Msub.reshape(*ksub.shape, Msub.shape[-1])                     # (n_unique, nsub, n_k)
                    wsub = jnp.asarray(wsub_bin * ksub**2)
                    M = jnp.sum(wsub[..., None] * Msub, axis=1) / jnp.sum(wsub, axis=-1)[:, None]
            elif kind == 'spline':
                M = matrix_spline_interp(u, kk, interp_order=interp_order)
                # matrix_spline_interp extrapolates via the spline's own boundary
                # polynomial outside [u.min(), u.max()], and kk (the fftlog k-grid) spans a
                # far wider range than the input bins, where cubic extrapolation explodes --
                # so it must be cut off.
                lo, hi = unique_edges.min(), unique_edges.max()
                in_range = (kk >= lo) & (kk <= hi)
                M = M * in_range[:, None]
            else:
                M = matrix_rebin(unique_edges, kk, wt=kk**2, interp_order=out_interp_order)
            matrices.append(M)
        return jnp.asarray(index_per_bin), matrices

    def axis_tophat_matrices(edges, s_axes, ells):
        """'tophat' flag: for each axis, the configuration-space top hat of each distinct theory bin, of shape (n_s_axis, n_unique_axis),
        in the order of the index of :func:`axis_basis_matrices`, for the multipole ``ells[axis]`` of that leg; the convention (prefactor
        and per-axis phase) is that of :class:`SpectrumToCorrelation`."""
        edges = np.asarray(edges)
        centers = edges.mean(axis=-1)
        matrices = []
        for d in range(centers.shape[-1]):
            _, first_idx = np.unique(centers[:, d], return_index=True)
            unique_edges = jnp.asarray(edges[first_idx, d, :])
            matrices.append(BesselIntegral(unique_edges, jnp.asarray(s_axes[d]), ell=ells[d], edges=True, method='exact', mode='backward').w)
        return matrices

    if 'quadrature' in flags:
        from .utils import get_spherical_jn_tophat_integral

        def axis_unique_edges(edges):
            """Per axis, the distinct bin edges (n_unique, 2) and the index of each bin's (nbins, ndim) among them."""
            edges = np.asarray(edges)
            centers = edges.mean(axis=-1)
            index, unique = np.empty(centers.shape, dtype=np.int64), []
            for axis in range(centers.shape[-1]):
                _, first_idx, inverse = np.unique(centers[:, axis], return_index=True, return_inverse=True)
                index[:, axis] = inverse
                unique.append(edges[first_idx, axis, :])
            return index, unique

        quad_index_in, quad_edges_in = axis_unique_edges(edgesin)
        quad_index_out, quad_edges_out = axis_unique_edges(bin.edges)
        kmax = max(edges.max() for edges in quad_edges_in) + max(edges.max() for edges in quad_edges_out)
        window_values = [np.abs(np.asarray(pole.value().real)) for pole in window]
        quad_nodes, quad_weights, quad_interp = [], [], []
        for axis in range(2):
            swindow = np.asarray(s_window[axis])
            # envelope of the window multipoles along this leg, each relative to its maximum
            profile = np.max([value.max(axis=1 - axis) / value.max() for value in window_values if value.max() > 0.], axis=0)
            nodes, weights = _get_window_quadrature_nodes(swindow, profile, kmax)
            quad_nodes.append(jnp.asarray(nodes))
            quad_weights.append(jnp.asarray(weights))
            # Q along this leg onto the nodes: cubic spline in ln s through the window's own s nodes
            quad_interp.append(matrix_spline_interp(np.log(swindow), np.log(nodes), interp_order=3))

    wmat_tmp = {}

    def make_pbar(total):
        """tqdm over the terms of the multipole sums, or a no-op stand-in."""
        if not pbar:
            class _NoPbar(object):
                def update(self, n=1): pass
                def close(self): pass
            return _NoPbar()
        from tqdm import tqdm
        return tqdm(total=total, desc='window terms',
                    bar_format='{l_bar}{bar}| {n:.0f}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]')

    passes = {(ellin, wain, ell): get_passes(ellin, wain, ell) for ellin, wain in ellsin for ell in ells}
    progress = make_pbar(sum(map(len, passes.values())))

    for ellin, wain in ellsin:  # ellin 3-tuple, wain wide-angle order
        wmat_tmp[ellin, wain] = []
        for ill, ell in enumerate(ells):

            # Odd-leg phase. The FFTlog transforms are per axis, with the 2-point convention that
            # an odd pole carries its imaginary part: phase (-1)^(ell // 2) on each leg. A sugiyama
            # multipole with two odd legs (ell1 + ell2 is even) is real, so its phase
            # (-i)^(ell1 + ell2) = (-1)^((ell1 + ell2) / 2) is the per-leg product times -1, on the
            # way in (theory) and on the way out (observable). Without it every odd-odd theory
            # multipole, (1,1,L), (1,3,L), ..., entered with the wrong sign, and every odd-odd
            # observable came out with it: B202 was 3-7% high on a 1000 Mpc/h cube for the terms
            # carrying the free-leg power P(k3), and B110 had the wrong sign. Checked against a
            # brute-force, multipole-free convolution (claude_window_b202_ellwmax/brute_window.py).
            sign_out = -1. if ell[0] % 2 else 1.

            if 'quadrature' in flags:
                # Per leg d: output side, the k^2-weighted average of j_ell_d(k s) over each distinct output bin, with the forward
                # convention 4 pi (-1)^(ell // 2) of CorrelationToSpectrum, times the quadrature weights (incl. s^2), (nquad_d, n_out_d)
                jout = [quad_weights[d][:, None] * (-1)**(ell[d] // 2) * get_spherical_jn_tophat_integral(ell[d])(quad_nodes[d], jnp.asarray(quad_edges_out[d]))
                        / (1. / 3. * (quad_edges_out[d][:, 1]**3 - quad_edges_out[d][:, 0]**3)) for d in range(2)]
                tmp = jnp.zeros(shape=(len(kout), len(edgesin)))
                for ellt, swap, wcoeffs in passes[ellin, wain, ell]:
                    Qs = jnp.broadcast_to(get_kernel(wcoeffs), tuple(len(s) for s in s_window))
                    Qquad = quad_interp[0] @ Qs @ quad_interp[1].T  # (nquad_0, nquad_1)
                    # theory side: top hat of each distinct theory bin of leg d, for theory leg multipole ellt[d], (nquad_d, n_in_d);
                    # with swap, leg d reads the theory bin's other leg (the theory grid is symmetric), as in convolve below
                    tophat = [BesselIntegral(jnp.asarray(quad_edges_in[d]), quad_nodes[d], ell=ellt[d], edges=True, method='exact', mode='backward').w for d in range(2)]
                    index_in = quad_index_in[:, ::-1] if swap else quad_index_in
                    # leg 0 contracted with Q for each distinct output bin of leg 0: (n_out_0, n_in_0, nquad_1)
                    leg0 = jnp.einsum('no,ni,nm->oim', jout[0], tophat[0], Qquad)
                    # then leg 1, for each output bin: (nbins_out, n_in_0, n_in_1)
                    full = jnp.einsum('bim,mb,mj->bij', leg0[quad_index_out[:, 0]], jout[1][:, quad_index_out[:, 1]], tophat[1])
                    sign_in = -1. if ellt[0] % 2 else 1.
                    tmp += sign_out * sign_in * full[:, index_in[:, 0], index_in[:, 1]]
                    progress.update(1)
            else:
                def convolve(idx, swap=False, sign_in=1., tophat_axes=None):
                    idx_axes = (index_in_swap if swap else index_in)[idx]
                    if tophat_axes is not None:
                        # the theory bin's top hat on each leg, analytically, on the window's s grid
                        correlation = sign_in * tophat_axes[0][:, idx_axes[0]][:, None] * tophat_axes[1][:, idx_axes[1]][None, :]
                    else:
                        theory = Min_axes[0][:, idx_axes[0]][:, None] * Min_axes[1][:, idx_axes[1]][None, :]
                        correlation = sign_in * to_correlation(theory)[1]
                    correlation = correlation * Qs
                    # Separable output rebin: Mout_axes[d] is small
                    # (n_unique_axis, n_k_axis), so this never materializes
                    # a (nbins1 x nbins2, n_k1 x n_k2) dense tensor -- only
                    # the same (n_k1, n_k2) grid tophat/read already used.
                    rebinned = Mout_axes[0] @ (sign_out * to_spectrum(correlation)[1]) @ Mout_axes[1].T
                    return rebinned[index_out[:, 0], index_out[:, 1]]

                tmp = jnp.zeros(shape=(len(kout), len(edgesin)))
                # fftlog
                # lowring=False, xy=1: align the transforms' grids exactly. Every ellwmax > 0 coupling
                # here transforms forward (ellin) and back (ell) at different orders, and with per-kernel low-ringing offsets the
                # window would be multiplied on a grid shifted by up to one spacing from where
                # the correlation actually lives.
                to_spectrum = CorrelationToSpectrum(s=tuple(next(iter(window)).coords().values()), ell=ell, check_level=1, minfolds=0, lowring=False, xy=1.)
                # Sub-nodes, fixed at their converged values: 16 Gauss-Legendre per theory bin per axis build the theory basis,
                # 8 refine the output-bin average. The multipoles B_{l1 l2 L}(k1, k2) bin only two legs, and the output measure
                # k1^2 k2^2 factorizes, so the separable `rebin` already gives the exact 2-D output-bin average.
                index_in, Min_axes = axis_basis_matrices(edgesin, to_spectrum.k, kind='spline', nsub=16)
                index_in_swap = index_in[:, ::-1]
                index_out, Mout_axes = axis_basis_matrices(bin.edges, to_spectrum.k, kind='rebin', nsub=8)

                for ellt, swap, wcoeffs in passes[ellin, wain, ell]:
                    Qs = get_kernel(wcoeffs)
                    to_correlation = SpectrumToCorrelation(k=to_spectrum.k, ell=ellt, minfolds=0, lowring=False, xy=1.)
                    tophat_axes = axis_tophat_matrices(edgesin, s_window, ellt[:2]) if 'tophat' in flags else None
                    term = jax.lax.map(partial(convolve, swap=swap, sign_in=-1. if ellt[0] % 2 else 1., tophat_axes=tophat_axes), jnp.arange(edgesin.shape[0]), batch_size=batch_size).T
                    if pbar: jax.block_until_ready(term)
                    tmp += term
                    progress.update(1)

            wmat_tmp[ellin, wain].append(tmp)

        wmat_tmp[ellin, wain] = jnp.concatenate(wmat_tmp[ellin, wain], axis=0)
    progress.close()

    wmat = jnp.concatenate(list(wmat_tmp.values()), axis=1)
    return wmat, None, jnp.mean(edgesin, axis=-1), edgesin, [ell[0] for ell in ellsin], [ell[1] for ell in ellsin]


# Scoccimarro window by deterministic quadrature (desi-gqc-notes, "Scoccimarro basis").
#
# Each window row (an output bin and multipole L) is, with the output triangle fixed (k3 along z, k1 in the xz half-plane),
# an integral of the window kernel Qhat(q1, q2) times the theory at k_i' = k_i - q_i (i = 1, 2), the line of sight averaged
# in closed form. It is taken over the kernel variables: for each leg, the magnitude q_i, the theory leg k_i' = |k_i - q_i|
# and its azimuth psi_i about k_i. The theory is expanded on a basis over the theory cells, the window computed per basis
# function, and the projection of the model onto the basis folded in at the end: the returned window acts on the model's
# values at points (k1, k2, k3).

# Quadrature rules: Gauss-Legendre points per leg piece (nleg), azimuths (npsi), points over the unsplit tail leg range
# (ntail), output-bin Gauss-Legendre points per leg (nbin), collapsed Gauss-Jacobi points per tetrahedron axis (ntet),
# single-precision angular weights (float32). Q000 reaches its floor at nleg = 2; the anisotropic parts carry polynomials
# in q^.k^ (in p^2), so nleg = 3 (2 is 0.05 sigma of one mock off); they tolerate npsi = 6 and float32. The same rules
# hold for the cubic basis (one more point per leg piece moves W . t by <= 0.002 sigma of one mock). Defaults per window
# multipole: default_scoccimarro_rules_iso for (0, 0, 0), default_scoccimarro_rules_aniso otherwise.
default_scoccimarro_rules_iso = dict(nleg=2, npsi=8, ntail=8, nbin=3, ntet=2, float32=False)
default_scoccimarro_rules_aniso = dict(nleg=3, npsi=6, ntail=8, nbin=3, ntet=2, float32=True)


def _scoccimarro_closes_triangle(k1, k2, k3):
    """Whether legs ``k1, k2, k3`` (arrays, broadcast) close a triangle, boundary included."""
    return (k3 <= k1 + k2) & (k1 <= k2 + k3) & (k2 <= k1 + k3)


def _get_scoccimarro_theory_basis(edgesin, basis='cubic'):
    r"""
    Theory basis. The theory grid is the product over :math:`(k_1', k_2', k_3')` of the 1D bins of ``edgesin`` (1D or
    (nbin, 2), contiguous, any widths); a cell is one product bin, kept if it contains a closed triangle. The basis is
    trilinear hats on the cell corners (``basis='linear'``) or tensor cubic B-splines centred on the grid knots (``'cubic'``:
    one more knot beyond each end), both uniform in the grid index: with variable widths, the cubic pieces are still
    polynomial in each cell, but only continuous where the width changes. The cubic basis has the natural boundary
    condition (zero second derivative at both ends of the range): the B-splines of the two padding knots lie almost
    entirely outside the range, where the theory is not fitted -- left free, their coefficients run to ~1e5 x the model,
    cancelling at the fit points but not where the window reads them -- so they are not nodes but fold into their two
    inward neighbours, :math:`c_0 = 2 c_1 - c_2`.

    Returns
    -------
    dict: ``cells`` (ncell, 3, 2) cell edges; ``knodes`` (nnode, 3) node coordinates; ``inodes`` (nnode, 3) their grid
    indices; ``shape`` grid size per leg; ``step`` smallest knot spacing; ``order`` 1 or 3; ``fold`` (nknot, shape[0])
    per-leg values of the node functions on the knot B-splines (the identity off the padding knots); ``index(k)`` the
    fractional knot index of ``k`` and ``knot(j)`` the coordinate of knot index ``j`` (jax arrays; piecewise linear,
    extrapolated with the end widths).
    """
    edgesin = np.asarray(edgesin, dtype='f8')
    if edgesin.ndim == 1: edgesin = np.column_stack([edgesin[:-1], edgesin[1:]])
    width = edgesin[:, 1] - edgesin[:, 0]
    if not (np.all(width > 0.) and np.allclose(edgesin[1:, 0], edgesin[:-1, 1], rtol=0., atol=1e-6 * width.min())):
        raise ValueError('the quadrature window needs increasing, contiguous theory edges')
    if basis not in ['linear', 'cubic']:
        raise ValueError(f'unknown theory basis {basis}; choose linear or cubic')
    order = 3 if basis == 'cubic' else 1
    knots = np.append(edgesin[:, 0], edgesin[-1, 1])
    if order == 3: knots = np.concatenate([[knots[0] - width[0]], knots, [knots[-1] + width[-1]]])
    steps = np.diff(knots)
    step = steps.min()

    grid = np.arange(len(knots), dtype='f8')

    def interp(x, xs, ys):  # piecewise linear, extrapolated with the end slopes
        y = jnp.interp(x, xs, ys)
        y = jnp.where(x < xs[0], ys[0] + (x - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0]), y)
        return jnp.where(x > xs[-1], ys[-1] + (x - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]), y)

    index = lambda k: interp(k, knots, grid)   # fractional grid index of k
    knot = lambda j: interp(j, grid, knots)    # coordinate of grid index j

    ndim = 3  # legs k1, k2, k3
    ibin = np.stack(np.meshgrid(*[np.arange(len(edgesin))] * ndim, indexing='ij'), axis=-1).reshape(-1, ndim)
    cells = np.stack([edgesin[ibin[:, axis]] for axis in range(ndim)], axis=1)
    # a cell contains a closed triangle if k3 can reach |k1 - k2| and k1 + k2; tested in units of the smallest step, rounded,
    # so that round-off in the edges cannot flip a boundary cell
    unit = np.round(cells / step, 6)
    gap12 = np.maximum(np.maximum(unit[:, 0, 0] - unit[:, 1, 1], unit[:, 1, 0] - unit[:, 0, 1]), 0.)  # min |k1 - k2| over the cell
    # keep the cell if [k3 min, k3 max] meets [min |k1 - k2|, max k1 + k2] (the range of |k1 - k2| <= k3 <= k1 + k2 over the cell)
    cells = cells[(unit[:, 2, 1] >= gap12) & (unit[:, 2, 0] <= unit[:, 0, 1] + unit[:, 1, 1])]
    # the basis functions not vanishing on a cell (lower knot j per leg) are those of knots j to j + 1 (linear), j - 1 to j + 2 (cubic)
    offsets = np.array(list(itertools.product(range(-1, 3) if order == 3 else range(2), repeat=ndim)))
    inodes = np.unique((np.rint(np.asarray(index(cells[:, :, 0]))).astype(int)[:, None, :] + offsets[None]).reshape(-1, ndim), axis=0)
    nknot = len(knots)
    fold = np.eye(nknot)
    if order == 3:  # natural boundary condition: the padding knots 0 and nknot - 1 are not nodes
        inodes = inodes[np.all((inodes >= 1) & (inodes <= nknot - 2), axis=-1)]
        fold = fold[:, 1:-1]
        fold[0, :2], fold[-1, -2:] = [2., -1.], [-1., 2.]
    knodes = np.asarray(knot(inodes.astype('f8')))
    inodes = inodes - (order == 3)   # node index = knot index - 1 for the cubic basis
    return dict(cells=cells, knodes=knodes, inodes=inodes, shape=(fold.shape[1],) * ndim, step=step, order=order, fold=fold, index=index, knot=knot)


def _get_scoccimarro_basis_weights(k, basis, n=None):
    """
    Per-leg values at ``k`` (array) of the node functions of the theory ``basis`` (:func:`_get_scoccimarro_theory_basis`).
    With ``n`` (the number of nodes per leg): dense, ``k.shape + (n,)`` (jax, for the dense contractions); else sparse:
    (node indices, values) of a window of ``order + 1`` consecutive nodes holding every function not vanishing at ``k``
    inside the range, each ``k.shape + (order + 1,)`` (numpy).
    """
    xp = np if n is None else jnp
    x = np.asarray(basis['index'](k)) if n is None else basis['index'](k)
    cell = xp.floor(x)
    u = x - cell
    if basis['order'] == 1:   # linear hats
        offsets, values = [0, 1], [1. - u, u]
    else:                     # uniform cubic B-splines (in the knot index)
        offsets, values = [-1, 0, 1, 2], [(1. - u)**3 / 6., (3. * u**3 - 6. * u**2 + 4.) / 6., (-3. * u**3 + 3. * u**2 + 3. * u + 1.) / 6., u**3 / 6.]
    # the knot B-splines not vanishing at k, onto the node functions (rows of the fold matrix; zero beyond the knots)
    fold = xp.asarray(basis['fold'])
    nknot, nnode = fold.shape
    dense = sum(value[..., None] * xp.where(((cell + offset >= 0) & (cell + offset < nknot))[..., None], fold[xp.clip(cell + offset, 0, nknot - 1).astype(int)], 0.)
                for offset, value in zip(offsets, values))
    if n is not None: return dense
    start = np.clip(cell.astype(int) + offsets[0] - (nknot - nnode) // 2, 0, nnode - len(offsets))
    index = start[..., None] + np.arange(len(offsets))
    return index, np.take_along_axis(dense, index, axis=-1)


def _get_scoccimarro_theory_projection(basis):
    r"""
    Projection of a model onto the theory ``basis``, the least-squares fit over the theory cells with the measure :math:`k_1 k_2 k_3 \Theta`.

    Parameters
    ----------
    basis : dict
        Theory basis, from :func:`_get_scoccimarro_theory_basis`.

    Returns
    -------
    kpoints : array (npoint, 3)
        Evaluation points :math:`(k_1, k_2, k_3)`, all closing a triangle.
    project : callable
        Turns a matrix acting on the node coefficients, ``(nrow, nnode)``, into the matrix acting on the model's values at
        ``kpoints``, ``(nrow, npoint)``.
    """
    import scipy.linalg
    import scipy.sparse
    cells, knodes, inodes, shape = (basis[name] for name in ['cells', 'knodes', 'inodes', 'shape'])
    # G t = Phi^T w B, with Phi the basis at the evaluation points, w their quadrature weights and G = Phi^T w Phi. Evaluation points and weights,
    # cell by cell: 2 Gauss-Legendre points per leg in the cells the triangle condition does not cut, 3 in those it cuts (fewer points there misses by
    # up to 1 sigma of one mock on the LRG window)
    corners = np.stack([cells[:, axis, code] for axis, code in enumerate(np.array(list(itertools.product((0, 1), repeat=3))).T)], axis=-1)   # (ncell, 8, 3)
    cut = ~np.all(_scoccimarro_closes_triangle(*np.moveaxis(corners, -1, 0)), axis=-1)
    kpoints, weights = [], []
    for npoint_leg, mask in zip((2, 3), [~cut, cut]):
        nodes, wnodes = np.polynomial.legendre.leggauss(npoint_leg)
        inodes_cell = np.stack(np.meshgrid(*[np.arange(npoint_leg)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)  # node of each leg, for each point of a cell
        klow, kwidth = cells[mask][..., 0], cells[mask][..., 1] - cells[mask][..., 0]
        kcell = klow[:, None, :] + kwidth[:, None, :] * ((nodes + 1.) / 2.)[inodes_cell][None]
        weight = np.prod(kwidth[:, None, :] / 2. * wnodes[inodes_cell][None], axis=-1) * np.prod(kcell, axis=-1)
        weight *= np.abs((kcell[..., 2]**2 - kcell[..., 0]**2 - kcell[..., 1]**2) / (2. * kcell[..., 0] * kcell[..., 1])) < 1.
        kpoints.append(kcell[weight > 0.]); weights.append(weight[weight > 0.])
    kpoints, weights = np.concatenate(kpoints), np.concatenate(weights)
    # sparse basis matrix Phi (npoint, nnode): the tensor products of the per-leg functions not vanishing at each point
    index, values = _get_scoccimarro_basis_weights(kpoints, basis)              # (npoint, 3, order + 1)
    leg1, leg2, leg3 = (ifunction.ravel() for ifunction in np.meshgrid(*[np.arange(index.shape[-1])] * 3, indexing='ij'))  # per-leg functions of each product
    lookup = np.full(np.prod(shape), -1)
    lookup[(inodes[:, 0] * shape[1] + inodes[:, 1]) * shape[2] + inodes[:, 2]] = np.arange(len(knodes))
    col = lookup[(index[:, 0, leg1] * shape[1] + index[:, 1, leg2]) * shape[2] + index[:, 2, leg3]]
    phivalue = values[:, 0, leg1] * values[:, 1, leg2] * values[:, 2, leg3]
    if np.any((col < 0) & (phivalue != 0.)): raise ValueError('a projection point reads a node outside the basis')
    col = np.maximum(col, 0)   # zero entries of the node windows
    phi = scipy.sparse.csr_matrix((phivalue.ravel(), (np.repeat(np.arange(len(kpoints)), col.shape[1]), col.ravel())), shape=(len(kpoints), len(knodes)))
    wphi = (scipy.sparse.diags(weights) @ phi).tocsr()
    # Gram matrix on the nodes with support; the B-splines that only graze the region carry almost no measure: small ridge
    gram = (phi.T @ wphi).toarray()
    supported = np.diag(gram) > 1e-14 * np.diag(gram).max()
    gram = gram[np.ix_(supported, supported)]
    cho = scipy.linalg.cholesky(gram + 1e-12 * np.diag(np.diag(gram)), lower=True)
    wphi = wphi[:, np.flatnonzero(supported)].tocsr()

    def project(matrix):
        # W P = (W G^-1) Phi^T w: one Cholesky solve and a sparse product, P never formed
        return np.asarray(wphi @ scipy.linalg.cho_solve((cho, True), matrix[:, supported].T)).T

    return kpoints, project


def _get_scoccimarro_bin_rule(edges, nbin, ntet):
    r"""
    Quadrature of output bin ``edges`` (3, 2) with the measure :math:`k_1 k_2 k_3 \Theta`: (points (npoint, 3), weights (npoint,)
    summing to 1), padded with zero-weight points to a few fixed sizes (fewer recompilations). Gauss-Legendre product
    (``nbin`` per leg) if the triangle condition does not cut the bin; otherwise its polytope, split into tetrahedra with a
    collapsed (Duffy) Gauss-Jacobi rule (``ntet`` per axis).
    """
    sizes = (32, 48, 64, 96, 128, 192, 256, 384, 512)
    corners = np.array(np.meshgrid(*edges, indexing='ij')).reshape(3, -1).T
    if np.all(_scoccimarro_closes_triangle(*corners.T)):  # every corner closes a triangle: the bin is not cut
        x, w = np.polynomial.legendre.leggauss(nbin)
        k = [lo + (hi - lo) * (x + 1.) / 2. for lo, hi in edges]
        points = np.stack(np.meshgrid(*k, indexing='ij'), axis=-1).reshape(-1, 3)
        weights = np.prod(np.stack(np.meshgrid(*[w * (hi - lo) / 2. for lo, hi in edges], indexing='ij'), axis=-1), axis=-1).ravel()
    else:
        from scipy.spatial import Delaunay
        # polytope vertices: intersections of 3 of the 9 bounding planes (6 bin faces, 3 triangle inequalities) inside all
        planes = np.array([np.eye(3)[i] * s for i in range(3) for s in (-1., 1.)] + [[-1., -1., 1.], [-1., 1., -1.], [1., -1., -1.]])
        bounds = np.array([-edges[i, 0] if s < 0 else edges[i, 1] for i in range(3) for s in (-1., 1.)] + [0.] * 3)
        vertices = []
        for triplet in itertools.combinations(range(len(planes)), 3):
            if abs(np.linalg.det(planes[list(triplet)])) < 1e-12: continue
            x = np.linalg.solve(planes[list(triplet)], bounds[list(triplet)])
            if np.all(planes @ x <= bounds + 1e-12): vertices.append(x)
        vertices = np.unique(np.round(np.array(vertices), 14), axis=0) if vertices else np.zeros((0, 3))
        if len(vertices) < 4: return np.full((sizes[0], 3), 0.1), np.zeros(sizes[0])
        # collapsed Gauss-Jacobi rule on the unit tetrahedron, exact to degree 2 ntet - 1 (Jacobian in the Jacobi weights)
        from scipy.special import roots_jacobi
        (xu, wu), (xv, wv), (xw, ww) = roots_jacobi(ntet, 2., 0.), roots_jacobi(ntet, 1., 0.), np.polynomial.legendre.leggauss(ntet)
        u, v, w = np.meshgrid((xu + 1.) / 2., (xv + 1.) / 2., (xw + 1.) / 2., indexing='ij')
        reference = np.stack([u, (1. - u) * v, (1. - u) * (1. - v) * w], axis=-1).reshape(-1, 3)
        reference_weights = ((wu[:, None, None] / 8.) * (wv[None, :, None] / 4.) * (ww[None, None, :] / 2.)).ravel()
        points, weights = [], []
        for simplex in Delaunay(vertices).simplices:  # convex polytope: the Delaunay tetrahedra tile it
            v = vertices[simplex]
            volume = abs(np.linalg.det((v[1:] - v[0]).T))
            if volume < 1e-18: continue
            points.append(v[0] + reference @ (v[1:] - v[0]))
            weights.append(reference_weights * volume)
        points, weights = np.concatenate(points), np.concatenate(weights)
    weights = weights * np.prod(points, axis=-1)
    weights = weights / weights.sum() if weights.sum() > 0. else weights
    points = np.where((weights > 0.)[:, None], points, 0.1)
    npad = next(size for size in sizes if size >= len(points)) - len(points)
    return np.concatenate([points, np.full((npad, 3), 0.1)]), np.concatenate([weights, np.zeros(npad)])


def _get_scoccimarro_qgrid(s, Q000, basis, kmax):
    r"""
    Kernel grid, (qedges, qnodes), in :math:`|q|`: the fine cells over which the kernel :math:`\hat{Q}` is integrated
    exactly (its moments), and the coarse nodes at which the response of a row is computed, then interpolated.

    - Cells: the kernel oscillates with period :math:`\sim q_D = 2\pi / D`, :math:`D` the survey size (where the ``Q000``
      diagonal, on ``s``, falls to :math:`10^{-3}` of :math:`Q_{000}(0, 0)`): the cells are fractions of :math:`q_D`
      (finest near :math:`q = 0`, where the kernel is concentrated), and never coarser than for the LRG1 window.
    - Nodes: the response varies on the theory cell scale, whatever the window: nodes 1/8, 1/4, 1, 2, 4 median steps of
      the theory ``basis`` apart, finest near :math:`q = 0` (the median: cells refined at low k only do not need it).
    - The grid stops at :math:`q_\mathrm{max}` = ``kmax`` (largest output :math:`k`) + the largest :math:`k'` the basis
      reaches: a larger :math:`q` sends every leg to :math:`k' = |k - q| \geq q - k`, outside the basis (exact truncation).

    Tuned on the LRG1 window (:math:`D` = 1590 Mpc/h), theory step 0.02.
    """
    diag = np.abs(np.diag(Q000)) / np.abs(Q000[0, 0])
    qD = min(2. * np.pi / s[np.argmax(diag < 1e-3)], 0.004)   # 0.004: LRG1 (D = 1590 Mpc/h)
    step = np.median(np.diff(np.asarray(basis['knot'](np.arange(len(basis['fold']), dtype='f8')))))
    qmax = kmax + float(basis['knot'](basis['inodes'].max() + (basis['order'] + 1) / 2))   # end of the last node's support
    qedges = np.unique(np.concatenate([np.arange(0., qD, qD / 200.), np.arange(qD, 12.5 * qD, qD / 20.),
                                       np.arange(12.5 * qD, 75. * qD, qD / 4.), np.arange(75. * qD, qmax + qD / 2., qD / 2.)]))

    def spacing(q):  # node spacing, in theory steps
        return step * next(h for qstop, h in [(1.5, 1. / 8.), (3., 1. / 4.), (6., 1.), (16., 2.), (np.inf, 4.)] if q < qstop * step)

    qnodes = [0.]
    while qnodes[-1] < qmax: qnodes.append(qnodes[-1] + spacing(qnodes[-1]))
    return qedges[qedges <= qnodes[-1] + 1e-12], np.array(qnodes)


def _get_scoccimarro_window_rows(parts, s, qgrid, ells, columns, basis, rules, qsplit=None, batch_size=1.5e5, prune=1e-7, ds=2.):
    r"""
    Return ``row(edges, ell)``: the contribution of the window multipoles ``parts`` to the row of output bin ``edges``
    (3, 2), output multipole ``ell``, as (nnode, len(columns)).

    parts: window multipoles ``(ell1, ell2, L, Q)``, ``Q`` (ns, ns) on ``s``.
    s: log-spaced separations of the window multipoles.
    qgrid: (edges of the fine :math:`|q|` cells, coarse :math:`|q|` response nodes), :func:`_get_scoccimarro_qgrid`.
    ells: output multipoles.
    columns: theory columns ``(L', M', Legendre?)``.
    basis: theory basis, :func:`_get_scoccimarro_theory_basis`.
    rules: quadrature rules, as :data:`default_scoccimarro_rules_iso`.
    qsplit: beyond it, the theory leg range is not split at the cell faces; default twice the theory step.
    batch_size: number of integration points per kernel call.
    prune: kernel-magnitude pairs whose moments are below ``prune`` times the total in every multipole are skipped.
    ds: step of the linear separation grid of the Hankel transforms.
    """
    # 1. Kernel moments. Qhat rings (the survey edges) and cannot be sampled. The response A of a row to a kernel at fixed
    #    magnitudes is smooth: it is evaluated on the coarse q nodes and interpolated (A / q^l linear in q^2, as a leg of
    #    multipole l responds as q^l), and each multipole's kernel enters only through its exact moments against that
    #    interpolation over the fine q cells. Qhat = double Hankel transform on a linear s grid, Q interpolated in log s.
    from scipy.special import spherical_jn
    qedges, qnodes = qgrid
    qsplit = 2. * basis['step'] if qsplit is None else qsplit
    qmid = (qedges[1:] + qedges[:-1]) / 2.
    sgrid = np.arange(0., s.max() + ds / 2., ds)
    wgrid = np.full(len(sgrid), ds); wgrid[[0, -1]] = ds / 2.

    # bilinear interpolation of Q as R Q R^T: a 2D interpolator on the (nsgrid, nsgrid) grid needs ~20 GB
    R = np.asarray(matrix_linear_interp(np.log(np.maximum(sgrid, s[0])), np.log(s)))  # first value below s[0], zero above s[-1]
    ellmax = max(max(part[:2]) for part in parts)
    hankel = {ell: jnp.asarray(spherical_jn(ell, qmid[:, None] * sgrid) * sgrid**2 * wgrid) @ jnp.asarray(R) for ell in range(ellmax + 1)}
    interp = {}
    for ell in range(ellmax + 1):
        P = np.array(matrix_linear_interp(qmid**2, qnodes**2))  # a writable copy; zero above the last node
        if ell:
            P[:, 1] += P[:, 0]  # A / q^ell constant below the first non-zero node
            P[:, 0] = 0.
            P[:, 1:] *= (qmid[:, None] / qnodes[1:])**ell
        interp[ell] = P
    volume = 4. * np.pi * qmid**2 * np.diff(qedges)
    toret = []
    for l1, l2, L, Q in parts:
        H = np.asarray(hankel[l1] @ jnp.asarray(Q) @ hankel[l2].T)
        mass = (4. * np.pi)**2 * (-1)**((l1 + l2) // 2) * H * volume[:, None] * volume / (2. * np.pi)**6
        toret.append(interp[l1].T @ mass @ interp[l2])
    moments = np.array(toret)

    # 2. Line-of-sight average, in closed form: per point, a short sum over harmonic products y_l1^m1(q1^) y_l2^m2(q2^)
    #    times conj(y_L'^mu(k3'^)) (Legendre column) or a Wigner-D factor ((L', M') column), with 3j coefficients
    def get_angular_coefficients(ell, part, combos, columns):
        r"""
        Coefficients of the :math:`\hat{n}`-averaged angular weight of window part ``part = (l1, l2, Lt)``, output multipole
        ``ell``: shape (len(columns), len(combos)), ``combos`` the :math:`(\ell_1, m_1, \ell_2, m_2)` products of harmonics,

        .. math::

            (2L + 1) \frac{(\ell_1 \ell_2 L_t; m_1 m_2 M)}{(\ell_1 \ell_2 L_t; 0 0 0)} (L L_t L'; 0 0 0) (L L_t L'; 0 M -M),
            \quad M = -m_1 - m_2,

        the first factor from the tripolar harmonic, the last two from :math:`\mathrm{E}_{\hat{n}}[y_L^0 y_{L_t}^M y_{L'}^{-M}]`;
        times :math:`\sqrt{(2L'+1)/4\pi}` for a :math:`(L', M')` column (:math:`Y_{L'M'}` rather than :math:`\mathcal{L}_{L'}`).
        """
        l1, l2, Lt = part
        toret = np.zeros((len(columns), len(combos)))
        for icombo, (a1, m1, a2, m2) in enumerate(combos):
            M = -m1 - m2
            if (a1, a2) != (l1, l2) or abs(M) > Lt: continue
            tripolar = wigner_3j(l1, l2, Lt, m1, m2, M) / wigner_3j(l1, l2, Lt, 0, 0, 0)
            for icol, (ellin, _, legendre) in enumerate(columns):
                if tripolar and abs(M) <= ellin:
                    norm = 1. if legendre else np.sqrt((2 * ellin + 1) / (4. * np.pi))
                    toret[icol, icombo] = norm * (2 * ell + 1) * tripolar * wigner_3j(ell, Lt, ellin, 0, 0, 0) * wigner_3j(ell, Lt, ellin, 0, M, -M)
        return toret

    def get_wigner_d(ell, m1, m2, cos):
        r"""Small Wigner :math:`d^\ell_{m_1 m_2}(\beta)` at :math:`\cos\beta` = ``cos`` (closed form, static orders)."""
        c, s = jnp.sqrt(jnp.clip((1. + cos) / 2., 0., 1.)), jnp.sqrt(jnp.clip((1. - cos) / 2., 0., 1.))
        toret = 0.
        for k in range(max(0, m2 - m1), min(ell + m2, ell - m1) + 1):
            coeff = (-1)**(m1 - m2 + k) * np.sqrt(factorial(ell + m1) * factorial(ell - m1) * factorial(ell + m2) * factorial(ell - m2)) \
                / (factorial(ell + m2 - k) * factorial(k) * factorial(m1 - m2 + k) * factorial(ell - m1 - k))
            toret = toret + coeff * c**(2 * ell + m2 - m1 - 2 * k) * s**(m1 - m2 + 2 * k)
        return toret

    knodes, inodes, shape, step, index, knot = (basis[name] for name in ['knodes', 'inodes', 'shape', 'step', 'index', 'knot'])
    nleg, npsi, ntail, float32 = rules['nleg'], rules['npsi'], rules['ntail'], rules['float32']
    legpairs = sorted({part[:2] for part in parts})
    isotropic = legpairs == [(0, 0)]
    combos = [(l1, m1, l2, m2) for l1, l2 in legpairs for m1 in range(-l1, l1 + 1) for m2 in range(-l2, l2 + 1)]
    # the harmonics y_l1^m1(q1^), y_l2^m2(q2^), y_L'^(m1 + m2)(k3'^) the angular weights need, and where each combo reads them
    ellms1, ellms2 = sorted({combo[:2] for combo in combos}), sorted({combo[2:] for combo in combos})
    # Legendre column L': conj(y_L'^mu(k3'^)), mu = m1 + m2; (L', M') column, Re Y_L'M' of the line of sight in the theory
    # triangle's frame: (D^L'_{mu M'} + (-1)^M' D^L'_{mu, -M'}) / 2 of the rotation to that frame (Wigner D)
    mus = lambda ellin: [int(np.clip(m1 + m2, -ellin, ellin)) for _, m1, _, m2 in combos]
    ellms3 = sorted({(ellin, mu) for ellin, _, legendre in columns if legendre for mu in mus(ellin)}) or [(0, 0)]
    dtriples = sorted({(ellin, mu, sign * m) for ellin, m, legendre in columns if not legendre for mu in mus(ellin) for sign in (1, -1)})
    index1 = jnp.array([ellms1.index(combo[:2]) for combo in combos])
    index2 = jnp.array([ellms2.index(combo[2:]) for combo in combos])
    index3 = [jnp.array([ellms3.index((ellin, mu)) for mu in mus(ellin)]) if legendre else
              (jnp.array([dtriples.index((ellin, mu, m)) for mu in mus(ellin)]), jnp.array([dtriples.index((ellin, mu, -m)) for mu in mus(ellin)]), (-1)**m)
              for ellin, m, legendre in columns]
    node_index = jnp.asarray((inodes[:, 0] * shape[1] + inodes[:, 1]) * shape[2] + inodes[:, 2])

    # 3. Work plan: kernel-magnitude pairs (q_a, q_b) with significant moments, grouped by the number of cell-face pieces
    #    each theory leg range spans (fixed array shapes: one compilation per group), batched to ``batch_size`` points
    def get_npieces(q):
        if q > qsplit + 1e-9: return 0
        n = int(np.ceil(2. * q / step - 1e-9)) + 1   # faces in a range of width 2q: at most this many with the smallest step
        return next(size for size in (1, 2, 3, 5, 8, 13) if n <= size)

    def get_npsi(group):  # more azimuths where the k3' range spans more node cells (its hats kink there)
        return 2 * npsi if 0 in group else npsi * int(np.ceil(np.sqrt(max(group))))

    def get_npoints(group):
        nlegs = [ntail if n == 0 else n * nleg for n in group]
        return nlegs[0] * nlegs[1] * (get_npsi(group) // 2) * get_npsi(group)

    significant = np.any(np.abs(moments) > prune * np.abs(moments).sum(axis=(1, 2))[:, None, None], axis=0)
    groups = {}
    for a, b in zip(*np.nonzero(significant)):
        groups.setdefault((get_npieces(qnodes[a]), get_npieces(qnodes[b])), []).append((a, b))
    # per output multipole: the parts' moments contracted with their angular coefficients, (npair, len(ellsin), ncombo)
    coefficients = {ell: np.array([get_angular_coefficients(ell, part[:3], combos, columns) for part in parts]) for ell in ells}
    qeval = np.maximum(qnodes, 1e-6)  # q = 0 is evaluated at a tiny q: the leg rule degenerates to p = k
    plan = {}
    for group, pairs in groups.items():
        pairs, size = np.array(pairs), max(1, int(batch_size // get_npoints(group)))
        plan[group] = []
        for start_pair in range(0, len(pairs), size):
            sub = pairs[start_pair:start_pair + size]
            npad = size - len(sub) if len(pairs) > size else 0  # pad the last batch: one shape per group
            q1, q2 = (jnp.asarray(np.concatenate([qeval[sub[:, i]], np.full(npad, 1e-6)])) for i in range(2))
            mom = np.concatenate([moments[:, sub[:, 0], sub[:, 1]], np.zeros((len(parts), npad))], axis=1)
            plan[group].append((q1, q2, {ell: jnp.asarray(np.einsum('tn,tlk->nlk', mom, coefficients[ell])) for ell in ells}))

    # 4. Integrand at one output-bin point, summed over a batch of pairs: output triangle fixed; theory leg magnitudes by
    #    Gauss-Legendre between cell faces (the basis is polynomial there) with the density k' / (2 k q); azimuths by the
    #    trapezoid rule (periodic), psi1 over [0, pi] by reflection; the basis accumulated by dense separable contractions
    #    onto the node grid (an atomic scatter of all the points onto a few nodes serialises on a GPU)
    def get_ylm(x, ellms):
        r"""
        :math:`y_\ell^m = \sqrt{4\pi/(2\ell+1)} Y_{\ell m}` of vectors ``x`` (..., 3), stacked for ``ellms``: the reduced
        harmonics of :func:`get_Ylm_all` (stable recurrence, azimuth 0) times :math:`e^{im\phi}`.
        """
        r = jnp.linalg.norm(x, axis=-1)
        cos = jnp.where(r > 0., x[..., 2] / jnp.where(r > 0., r, 1.), 1.)
        phi = jnp.arctan2(x[..., 1], x[..., 0])
        ells, ms = np.array(ellms).T
        table = get_Ylm_all(int(ells.max()), reduced=True)(cos)[ells**2 + ells + ms]
        return jnp.moveaxis(table, 0, -1) * jnp.exp(1j * ms * phi[..., None])

    def leg_rule(k, q, npieces):
        # p = |k - q| has density p / (2kq) on [|k - q|, k + q], here split at the cell faces (the basis is polynomial between them)
        lo, hi = jnp.abs(k - q), k + q
        if npieces:
            x, w = np.polynomial.legendre.leggauss(nleg)
            faces = knot(jnp.floor(index(lo))[..., None] + 1. + jnp.arange(npieces - 1))
            bounds = jnp.concatenate([lo[..., None], jnp.clip(faces, lo[..., None], hi[..., None]), hi[..., None]], axis=-1)
        else:
            x, w = np.polynomial.legendre.leggauss(ntail)
            bounds = jnp.stack([lo, hi], axis=-1)
        a, b = bounds[..., :-1, None], bounds[..., 1:, None]
        p = (a + b) / 2. + (b - a) / 2. * x
        weight = (b - a) / 2. * w * p / (2. * k[..., None, None] * q[..., None, None])
        return p.reshape(p.shape[:-2] + (-1,)), weight.reshape(weight.shape[:-2] + (-1,))

    def leg_vectors(kvec, p, q, psi):
        # k' at angle beta from k (cos beta = (k^2 + p^2 - q^2) / (2kp)) and azimuth psi measured from the triangle (xz) plane
        knorm = jnp.linalg.norm(kvec)
        khat = kvec / knorm
        e1, e2 = jnp.stack([khat[2], 0. * khat[0], -khat[0]]), jnp.array([0., 1., 0.])
        cosb = jnp.clip((knorm**2 + p**2 - q[:, None]**2) / (2. * knorm * p), -1., 1.)
        sinb = jnp.sqrt(1. - cosb**2)
        return p[..., None, None] * (cosb[..., None, None] * khat + sinb[..., None, None] * (jnp.cos(psi)[:, None] * e1 + jnp.sin(psi)[:, None] * e2))

    def get_kernel(group):
        n = get_npsi(group)
        psi1 = (jnp.arange(n // 2) + 0.5) * np.pi / (n // 2)  # [0, pi]: reflection symmetry
        psi2 = (jnp.arange(n) + 0.5) * 2. * np.pi / n
        cdtype = jnp.complex64 if float32 else jnp.complex128

        def bin_point(point, q1, q2, table):
            k, wk = point
            # the output triangle: k3 along z, k1 in the xz plane
            cos13 = (k[1]**2 - k[0]**2 - k[2]**2) / (2. * k[0] * k[2])
            k1 = k[0] * jnp.stack([jnp.sqrt(jnp.clip(1. - cos13**2, 0., 1.)), 0. * cos13, cos13])
            k2 = -k1 - jnp.stack([0. * cos13, 0. * cos13, k[2]])
            p1, w1 = leg_rule(jnp.broadcast_to(k[0], q1.shape), q1, group[0])
            p2, w2 = leg_rule(jnp.broadcast_to(k[1], q2.shape), q2, group[1])
            k1p, k2p = leg_vectors(k1, p1, q1, psi1), leg_vectors(k2, p2, q2, psi2)   # (npair, n1, m1, 3), (npair, n2, m2, 3)
            k3p = -(k1p[:, :, None, :, None] + k2p[:, None, :, None, :])            # (npair, n1, n2, m1, m2, 3)
            k3pnorm = jnp.linalg.norm(k3p, axis=-1)
            y3 = jnp.conj(get_ylm(k3p, ellms3)).astype(cdtype)
            if dtriples:  # Euler angles of the theory triangle's frame (z' along k3', k1' in the x'z' half-plane)
                cosb = k3p[..., 2] / k3pnorm
                alpha = jnp.arctan2(k3p[..., 1], k3p[..., 0])
                sinb = jnp.sqrt(jnp.clip(1. - cosb**2, 0., 1.))
                etheta = jnp.stack([cosb * jnp.cos(alpha), cosb * jnp.sin(alpha), -sinb], axis=-1)
                ephi = jnp.stack([-jnp.sin(alpha), jnp.cos(alpha), 0. * alpha], axis=-1)
                k1pf = jnp.broadcast_to(k1p[:, :, None, :, None], k3p.shape)
                gamma = jnp.arctan2(jnp.sum(k1pf * ephi, axis=-1), jnp.sum(k1pf * etheta, axis=-1))
                d3 = jnp.stack([jnp.exp(-1j * (mu * alpha + m * gamma)) * get_wigner_d(ellin, mu, m, cosb) for ellin, mu, m in dtriples], axis=-1).astype(cdtype)
            if not isotropic:  # q = k - k' (direction only)
                y12 = (get_ylm(k1 - k1p, ellms1)[..., index1][:, :, None, :, None].astype(cdtype)
                       * get_ylm(k2 - k2p, ellms2)[..., index2][:, None, :, None].astype(cdtype))
            weights = []
            for icol in range(len(columns)):
                if columns[icol][2]:
                    factor = y3[..., index3[icol]]
                else:
                    plus, minus, sign = index3[icol]
                    factor = (d3[..., plus] + sign * d3[..., minus]) / 2.
                z = jnp.real(factor if isotropic else y12 * factor)
                weights.append(jnp.einsum('pabcdk,pk->pabcd', z, table[:, icol].astype(z.dtype)).astype(jnp.float64))
            weights = jnp.stack(weights, axis=-1) * (wk / (n // 2) / n * w1[:, :, None, None, None] * w2[:, None, :, None, None])[..., None]
            # dense separable contraction of the basis (no atomic scatter): k3', then p1, then p2, into the node box
            toret = jnp.einsum('pabcdg,pabcdz->pabzg', weights, _get_scoccimarro_basis_weights(k3pnorm, basis, shape[2]))
            toret = jnp.einsum('pabzg,pax->pbxzg', toret, _get_scoccimarro_basis_weights(p1, basis, shape[0]))
            toret = jnp.einsum('pbxzg,pby->xyzg', toret, _get_scoccimarro_basis_weights(p2, basis, shape[1]))
            return toret.reshape(-1, len(columns))[node_index]

        @jax.jit
        def kernel(points, weights, q1, q2, table):  # sum over the output-bin points, one at a time to bound memory
            return jnp.sum(jax.lax.map(lambda point: bin_point(point, q1, q2, table), (points, weights)), axis=0)

        return kernel

    kernels = {group: get_kernel(group) for group in groups}

    # 5. The row: sum over the groups, with a coarser output-bin rule for the tail kernels (they spread over the bin)
    def row(edges, ell):
        rule = tuple(map(jnp.asarray, _get_scoccimarro_bin_rule(edges, rules['nbin'], rules['ntet'])))
        if not rule[1].sum(): return np.zeros((len(knodes), len(columns)))
        rule_tail = tuple(map(jnp.asarray, _get_scoccimarro_bin_rule(edges, 2, max(1, rules['ntet'] - 1))))  # tail kernels spread the bin: coarser rule
        toret = 0.
        for group, chunks in plan.items():
            for q1, q2, tables in chunks:
                toret = toret + kernels[group](*(rule_tail if 0 in group else rule), q1, q2, tables[ell])
        return np.asarray(toret)

    return row
