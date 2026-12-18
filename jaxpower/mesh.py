import os
import operator
import functools
import math
from functools import partial, lru_cache
from collections.abc import Callable
import numbers
from typing import Any

import numpy as np
import jax
from jax import numpy as jnp
from jax import shard_map
#from jax.experimental.shard_map import shard_map
from jax.sharding import PartitionSpec as P

from dataclasses import dataclass, field, fields, asdict
from . import kernels, resamplers, utils

try:
    import jaxdecomp
except ImportError:
    jaxdecomp = None


def get_sharding_mesh():
    """Return current sharding mesh :class:`jax.sharding.Mesh`."""
    from jax._src import mesh as mesh_lib
    return mesh_lib.thread_resources.env.physical_mesh


def _np_array_fill(fill: float | np.ndarray, shape: int | tuple, **kwargs):
    fill = np.array(fill)
    toret = np.empty_like(fill, shape=shape, **kwargs)
    toret[...] = fill
    return toret


def _jnp_array_fill(fill: float | np.ndarray, shape: int | tuple, **kwargs):
    fill = jnp.array(fill)
    toret = jnp.empty_like(fill, shape=shape, **kwargs).at[...].set(fill)
    return toret


class staticarray(np.ndarray):
    """
    Class overriding a numpy array, so that it can be passed in ``meta_fields``.
    Otherwise an error is raised whenever a ``jax.tree.map`` is fed with two different dataclass instances.
    """
    def __new__(cls, input_array):
        # Input array is an already formed ndarray instance
        # We first cast to be our class type
        obj = np.asarray(input_array).view(cls)
        # add the new attribute to the created instance
        # Finally, we must return the newly created object:
        return obj

    def __setitem__(self, key, value):
        raise ValueError('staticarray is static')

    def __hash__(self):
        return hash(tuple(self))

    def __eq__(self, other):
        if isinstance(other, numbers.Number) and not self.shape:
            return self.view(np.ndarray) == other
        try:
            return np.all(self.view(np.ndarray) == np.asarray(other))
        except ValueError:
            return False

    @classmethod
    def fill(cls, fill: float | np.ndarray, shape: int | tuple, **kwargs):
        """
        Create a :class:`staticarray` of shape ``shape``, filled with ``fill``,
        which can be a numpy array, as long as its shape is brodcastable with ``shape``.
        """
        return cls(_np_array_fill(fill, shape, **kwargs))


def _get_ndim(*args, default=3):
    ndim = default
    for value in args:
        try: ndim = len(value)
        except: pass
    return ndim


def get_device_mesh_shape(device_mesh_shape=None, meshsize=None):
    """
    Return device mesh shape for sharding mesh creation.

    Parameters
    ----------
    device_mesh_shape : tuple[int, ...], optional
        Explicit device mesh shape (number of devices per axis). If omitted the function
        will inspect available JAX devices and pick a 2-D tiling that best matches the
        device count and (optionally) `meshsize`.
    meshsize : int or sequence[int], optional
        Global array mesh size used to guide the heuristic that chooses a device tiling
        when `device_mesh_shape` is not given. If provided as a scalar it will be treated
        as a repeated value. Only divisibility with the chosen
        device tiling is considered.

    Returns
    -------
    tuple[int, int]
    """
    if device_mesh_shape is None:
        count = jax.device_count()
        if meshsize is None:
            meshsize = 0
        ndim = _get_ndim(meshsize, default=2)
        meshsize = _np_array_fill(meshsize, ndim, dtype='i4')

        def closest_divisors_to_sqrt(n):
            sqrt_n = int(np.sqrt(n))

            for i in range(sqrt_n, 0, -1):
                if n % i == 0:
                    a = i
                    b = n // i
                    if meshsize[0] % a == meshsize[1] % b == 0:
                        return (a, b)
                    if meshsize[0] % b == meshsize[1] % a == 0:
                        return (b, a)
            # Fallback, n is prime
            if meshsize[0] % n == 0:
                return (n, 1)
            if meshsize[1] % n == 0:
                return (1, n)
            raise ValueError('did not find any 2-dim mesh shape that divides meshsize = {}'.format(meshsize))

        device_mesh_shape = closest_divisors_to_sqrt(count)
    device_mesh_shape = tuple(s for s in device_mesh_shape if s > 1)
    if len(device_mesh_shape) > 2:
        raise NotImplementedError('device mesh with ndim {:d} > 2 not implemented'.format(len(device_mesh_shape)))
    return (1,) * (2 - len(device_mesh_shape)) + device_mesh_shape


def create_sharding_mesh(device_mesh_shape=None, meshsize=None):
    """
    Create a JAX sharding Mesh for device-parallel execution.

    This helper builds a 2-D device mesh (axis names 'x' and 'y') suitable for use with
    JAX sharding primitives (NamedSharding, shard_map, etc.). The returned mesh can be
    used as a context manager (with mesh:) or passed directly to functions that accept
    a jax.sharding.Mesh.

    Parameters
    ----------
    device_mesh_shape : tuple[int, ...], optional
        Explicit device mesh shape (number of devices per axis). If omitted the function
        will inspect available JAX devices and pick a 2-D tiling that best matches the
        device count and (optionally) `meshsize`.
    meshsize : int or sequence[int], optional
        Global array mesh size used to guide the heuristic that chooses a device tiling
        when `device_mesh_shape` is not given. If provided as a scalar it will be treated
        as a repeated value. Only divisibility with the chosen
        device tiling is considered.

    Returns
    -------
    jax.sharding.Mesh
        A 2-D Mesh instance (axis names ('x', 'y')) ready for use with JAX sharding.

    Notes
    -----
    - If `device_mesh_shape` results in more than two axes a NotImplementedError is raised.
    - The function prefers device tilings whose axes divide `meshsize` when that argument
      is supplied; otherwise it chooses divisors close to sqrt(n_devices).

    Examples
    --------
    >>> mesh = create_sharding_mesh(meshsize=(512, 512))
    >>> with mesh:
    ...     # use jax sharding APIs inside the context
    ...     ...
    """
    device_mesh_shape = get_device_mesh_shape(device_mesh_shape=device_mesh_shape, meshsize=meshsize)
    return jax.make_mesh(device_mesh_shape, axis_names=('x', 'y'), axis_types=(jax.sharding.AxisType.Auto,) * 2)


def default_sharding_mesh(func: Callable):
    """Wrapper to provide a default sharding mesh to jax-power functions."""
    @functools.wraps(func)
    def wrapper(*args, sharding_mesh=None, **kwargs):
        if sharding_mesh is None:
            sharding_mesh = get_sharding_mesh()
        return func(*args, sharding_mesh=sharding_mesh, **kwargs)

    return wrapper


#@partial(jax.jit, static_argnames=('func', 'shape', 'in_specs', 'out_specs', 'sharding_mesh'))
@default_sharding_mesh
def create_sharded_array(func, *args, shape=(), in_specs=(), out_specs=None, sharding_mesh=None):
    """
    Helper function to create a sharded array using ``shard_map``, with given global shape.
    ``func`` is called with ``shape`` argument giving the local shard shape.
    """
    if np.ndim(shape) == 0:
        shape = (shape,)
    shape = tuple(shape)
    if sharding_mesh.axis_names:
        if out_specs is None:
            out_specs = P(*sharding_mesh.axis_names)
        shard_shape = jax.sharding.NamedSharding(sharding_mesh, spec=out_specs).shard_shape(shape)
        f = shard_map(partial(func, shape=shard_shape), mesh=sharding_mesh, in_specs=in_specs, out_specs=out_specs)
    else:
        f = partial(func, shape=shape)
    return f(*args)


def _fold_in(key, data):
    # Fold-in that supports int64
    data = jnp.asarray(data)

    if not jnp.issubdtype(data.dtype, jnp.integer):
        raise TypeError(f"data must be an integer dtype, got {data.dtype}")

    # 64-bit integers => split into two uint32 words
    if data.dtype.itemsize == 8:
        data = data.astype(jnp.uint64)
        lo = jnp.uint32(data & jnp.uint64(0xffffffff))
        hi = jnp.uint32(data >> jnp.uint64(32))
        key = jax.random.fold_in(key, lo)
        key = jax.random.fold_in(key, hi)
    else:
        key = jax.random.fold_in(key, data.astype(jnp.uint32))

    return key


#@partial(jax.jit, static_argnames=('func', 'shape', 'out_specs', 'sharding_mesh'))
@default_sharding_mesh
def _create_sharded_random(func, key=None, ids=None, shape=(), out_specs=None, sharding_mesh=None):
    """
    Helper function to create a (random) sharded array using ``shard_map``, with given global shape.
    ``func`` is called with ``key`` argument corresponding to the random seed and ``shape`` argument giving the local shard shape.

    WARNING: The result is *not* invariant under the number of devices, unless ``ids`` is provided.
    """
    if np.ndim(shape) == 0:
        shape = (shape,)
    shape = tuple(shape)
    if out_specs is None:
        out_specs = P(*sharding_mesh.axis_names)
    if ids is None:
        if sharding_mesh.axis_names:
            key = jnp.array(jax.random.split(key, sharding_mesh.devices.size)).reshape(sharding_mesh.devices.shape)
            _func = lambda key, shape: func(key.ravel()[0], shape=shape)
            in_specs = (P(*sharding_mesh.axis_names),)
        else:
            _func = func
            in_specs = ()
    else:
        in_specs = out_specs
        if key is None:
            def _func(id, shape):
                idshape = id.shape
                toret = jax.vmap(lambda id: func(id, shape=()))(id.reshape(-1))
                return toret.reshape(idshape + toret.shape[1:])
        else:
            base = key
            def _func(id, shape):
                idshape = id.shape
                toret = jax.vmap(lambda id: func(_fold_in(base, id), shape=()))(id.reshape(-1))
                return toret.reshape(idshape + toret.shape[1:])
        key = ids
    return create_sharded_array(_func, key, shape=shape, in_specs=in_specs, out_specs=out_specs, sharding_mesh=sharding_mesh)


def _process_seed(seed):
    if isinstance(seed, tuple):
        key, ids = seed
    else:
        key, ids = seed, None
    if isinstance(key, int):
        key = jax.random.key(key)
    return key, ids


@default_sharding_mesh
def create_sharded_random(func, seed, shape=(), out_specs=None, sharding_mesh=None):
    """
    Helper function to create a (random) sharded array using ``shard_map``, with given global shape.
    ``func`` is called with ``key`` argument corresponding to the random seed and ``shape`` argument giving the local shard shape.

    Parameters
    ----------
    func : callable
        Function with signature ``func(key, shape)`` returning an array of given ``shape``.
    seed : int or tuple
        Random seed integer, or tuple ``(key, ids)`` where ``key`` is a JAX random key or integer seed or ``None``,
        and ``ids`` a (sharded) array of integer ids, or the string 'index', in which case
        the ids will be generated as the global index of each element in the array.
        ``ids`` can be used to ensure reproducibility when changing the number of devices.
        If ``key`` is ``None``, the random key passed to ``func`` is directly derived from the ``ids``.
        Else, the random key is derived from folding in the ``ids`` into the base ``key``.
    """
    if np.ndim(shape) == 0:
        shape = (shape,)
    shape = tuple(shape)
    if out_specs is None:
        out_specs = P(*sharding_mesh.axis_names)
    key, ids = _process_seed(seed)
    if isinstance(ids, str) and ids == 'index':
        #starts = jnp.arange(sharding_mesh.devices.size).reshape(out_specs.shape)
        #ids = create_sharded_array(lambda start, shape: start * np.prod(shape) + jnp.arange(np.prod(shape)).reshape(shape), starts, shape=shape,
        #                            in_specs=out_specs, out_specs=out_specs)
        def callback(index):
            indices = []
            for axis, idx in enumerate(index):
                start, stop = idx.start, idx.stop
                if start is None:
                    start, stop = 0, shape[axis]
                indices.append(np.arange(start, stop))
            # ids take jax's integer type: int32 unless jax_enable_x64 (not numpy's int64 of ``indices``).
            # Beyond its range, ids would wrap and repeat (cells n and n + 2**32 share the same random numbers).
            idtype = jax.dtypes.canonicalize_dtype(np.int64)
            intmax = np.iinfo(idtype).max
            if np.prod(shape, dtype='i8') - 1 > intmax:
                raise ValueError(f'array size {np.prod(shape, dtype="i8"):d} is larger than {idtype} maximum = {intmax:d}; '
                                 "enable jax_enable_x64 to use seed=(key, 'index')")
            return jnp.ravel_multi_index(np.meshgrid(*indices, indexing='ij'), dims=shape)

        if sharding_mesh.axis_names:
            ids = jax.make_array_from_callback(shape, jax.sharding.NamedSharding(sharding_mesh, out_specs), callback)
        else:
            ids = callback([slice(None)] * len(shape))
    if ids is None:
        assert key is not None, 'provide random key for random generation'
    return _create_sharded_random(func, key=key, ids=ids, shape=shape, out_specs=out_specs, sharding_mesh=sharding_mesh)


@partial(jax.jit, static_argnames=('sparse', 'sharding_mesh'))
def _get_freq_mesh(*freqs, sparse=None, sharding_mesh: jax.sharding.Mesh=None):
    def get_mesh(*freqs):
        if sparse is None:
            return tuple(freqs)
        return tuple(jnp.meshgrid(*freqs, sparse=sparse, indexing='ij'))

    if sharding_mesh is not None and sharding_mesh.axis_names:
        ndim = len(freqs)
        in_specs = tuple(P(name) for name in sharding_mesh.axis_names)
        remaining = ndim - len(sharding_mesh.axis_names)
        if remaining:
            in_specs += tuple(P(None) for i in range(remaining))
        if sparse is None:
            out_specs = in_specs
        elif sparse:
            out_specs = []
            for i in range(ndim):
                tmp = [None] * ndim
                if i < len(sharding_mesh.axis_names): tmp[i] = sharding_mesh.axis_names[i]
                out_specs.append(P(*tmp))
            out_specs = tuple(out_specs)
        else:
            out_specs = tuple(P(*sharding_mesh.axis_names) for i in range(ndim))
        get_mesh = shard_map(get_mesh, mesh=sharding_mesh, in_specs=in_specs, out_specs=out_specs)
    return get_mesh(*freqs)


@default_sharding_mesh
def fftfreq(shape: tuple, kind: str='separation', sparse: bool | None=None,
            hermitian: bool | int=False, spacing: np.ndarray | float=1., dtype=None,
            axis_order: tuple=None, sharding_mesh: jax.sharding.Mesh=None):
    r"""
    Return mesh frequencies.

    Parameters
    ----------
    kind : str, default='separation'
        Either 'separation' (i.e. wavenumbers) or 'position'.
    sparse : bool, default=None
        If ``None``, return a tuple of 1D-arrays.
        If ``True``, return a tuple of broadcastable arrays.
        If ``False``, return a tuple of broadcastable arrays of same shape.
    hermitian : bool, int, default=False
        If ``True``, last axis is of size ``shape[-1] // 2 + 1``.
        If an integer, last axis is of that size, at least ``shape[-1] // 2 + 1``: the frequencies go on beyond the Nyquist frequency,
        as in the padded Hermitian axis of a sharded transform (see :meth:`MeshAttrs.r2c`).
    spacing : float, default=1.
        Sampling spacing, typically ``cellsize`` (real space) or ``kfun`` (Fourier space).

    Returns
    -------
    freqs : tuple
    """
    ndim = len(shape)
    spacing = _jnp_array_fill(spacing, ndim)

    toret = []
    if kind == 'position':
        for axis, s in enumerate(shape):
            k = jnp.arange(s) * spacing[axis]
            toret.append(k)
    elif kind == 'separation':
        for axis, s in enumerate(shape):
            if axis == ndim - 1 and hermitian:
                size = s // 2 + 1 if hermitian is True else hermitian
                k = jnp.arange(size) * spacing[axis]
            else:
                k = jnp.fft.fftfreq(s) * spacing[axis] * s
            toret.append(k)

    ndim = len(toret)
    if axis_order is None:
        axis_order = list(range(ndim))
    toret = [toret[axis] for axis in axis_order]
    if dtype is not None: toret = [tt.astype(dtype) for tt in toret]
    toret = _get_freq_mesh(*toret, sparse=sparse, sharding_mesh=sharding_mesh)
    return tuple(toret[axis_order.index(axis)] for axis in range(len(toret)))


@default_sharding_mesh
def mesh_shard_shape(shape: tuple, sharding_mesh: jax.sharding.Mesh=None):
    """Shape of local mesh shard for given global shape."""
    if not len(sharding_mesh.axis_names):
        return tuple(shape)
    return tuple(s // pdim for s, pdim in zip(shape, sharding_mesh.devices.shape)) + shape[sharding_mesh.devices.ndim:]


@default_sharding_mesh
def pad_halo(value, halo_size=0, factor=1, sharding_mesh: jax.sharding.Mesh=None):
    """
    Pad each block of a sharded mesh ``value`` with ``factor * halo_size`` zero cells on each side, along the sharded axes
    (those over more than one device). Return the padded mesh and the offset of the block in the padded block.
    """
    pad_width = [(factor * halo_size if sharding_mesh.devices.shape[axis] > 1 else 0,) * 2 for axis in range(len(sharding_mesh.axis_names))]
    pad_width += [(0,) * 2] * len(value.shape[len(sharding_mesh.axis_names):])

    def pad(value):
        return jnp.pad(value, tuple(pad_width), mode='constant', constant_values=0.)

    offset = np.array([int(width[0]) for width in pad_width])
    return shard_map(pad, mesh=sharding_mesh, in_specs=(P(*sharding_mesh.axis_names),), out_specs=P(*sharding_mesh.axis_names))(value), offset


@default_sharding_mesh
@partial(jax.jit, static_argnames=['halo_size', 'sharding_mesh'])
def unpad_halo(value, halo_size=0, sharding_mesh=None):
    """
    Add the halos of a sharded mesh padded by :func:`pad_halo` (``factor=1``) into the blocks of the neighbouring devices (periodically),
    and crop them. Typically after a distributed paint.
    """
    def unpad(value):
        for axis, (name, size) in enumerate(zip(sharding_mesh.axis_names, sharding_mesh.devices.shape)):
            if size == 1: continue
            block = value.shape[axis] - 2 * halo_size
            lower = jax.lax.slice_in_dim(value, 0, halo_size, axis=axis)
            upper = jax.lax.slice_in_dim(value, block + halo_size, block + 2 * halo_size, axis=axis)
            # the axes not yet cropped keep their halos, which carry the corners on to the next axis
            value = jax.lax.slice_in_dim(value, halo_size, block + halo_size, axis=axis)
            index_lower, index_upper = [slice(None)] * value.ndim, [slice(None)] * value.ndim
            index_lower[axis], index_upper[axis] = slice(0, halo_size), slice(block - halo_size, block)
            # the upper halo goes to the next device, the lower halo to the previous one (periodically)
            value = value.at[tuple(index_lower)].add(jax.lax.ppermute(upper, name, perm=[(index, (index + 1) % size) for index in range(size)]))
            value = value.at[tuple(index_upper)].add(jax.lax.ppermute(lower, name, perm=[(index, (index - 1) % size) for index in range(size)]))
        return value

    return shard_map(unpad, mesh=sharding_mesh, in_specs=(P(*sharding_mesh.axis_names),), out_specs=P(*sharding_mesh.axis_names))(value)


@default_sharding_mesh
@partial(jax.jit, static_argnames=['halo_size', 'sharding_mesh'])
def exchange_halo(value, halo_size=0, sharding_mesh: jax.sharding.Mesh=None):
    """
    Fill the halos of a sharded mesh padded by :func:`pad_halo` (``factor=1``) with the edges of the blocks of the neighbouring devices
    (periodically), as ``jaxdecomp.halo_exchange``. Typically before a distributed read.
    """
    def exchange(value):
        for axis, (name, size) in enumerate(zip(sharding_mesh.axis_names, sharding_mesh.devices.shape)):
            if size == 1: continue
            block = value.shape[axis] - 2 * halo_size
            # the lower halo receives the upper edge of the previous device, the upper halo the lower edge of the next one (periodically)
            lower = jax.lax.ppermute(jax.lax.slice_in_dim(value, block, block + halo_size, axis=axis), name, perm=[(index, (index + 1) % size) for index in range(size)])
            upper = jax.lax.ppermute(jax.lax.slice_in_dim(value, halo_size, 2 * halo_size, axis=axis), name, perm=[(index, (index - 1) % size) for index in range(size)])
            interior = jax.lax.slice_in_dim(value, halo_size, block + halo_size, axis=axis)
            value = jnp.concatenate([lower, interior, upper], axis=axis)
        return value

    return shard_map(exchange, mesh=sharding_mesh, in_specs=(P(*sharding_mesh.axis_names),), out_specs=P(*sharding_mesh.axis_names))(value)


def _get_pad_constant_numpy(constant_values):

    def pad(array, pad_width):
        pad = np.zeros((1,) + array.shape[1:], dtype=array.dtype) + constant_values
        pad = pad.astype(array.dtype)
        return np.append(array, np.repeat(pad, pad_width[0][1], axis=0), axis=0)

    return pad


def _get_pad_constant_jax(constant_values):

    def pad(array, pad_width):
        pad = jnp.zeros((1,) + array.shape[1:], dtype=array.dtype) + constant_values
        pad = pad.astype(array.dtype)
        return jnp.append(array, jnp.repeat(jax.device_get(pad), pad_width[0][1], axis=0), axis=0)

    return pad


def _get_pad_uniform_numpy(mattrs, seed=42):

    rng = np.random.RandomState(seed=seed)
    if isinstance(mattrs, MeshAttrs):
        limits = [mattrs.boxcenter - mattrs.boxsize / 2., mattrs.boxcenter + mattrs.boxsize / 2.]
    else:
        limits = mattrs

    def pad(array, pad_width):
        ran = rng.uniform(*limits, size=(pad_width[0][1],) + array.shape[1:])
        return np.append(array, ran, axis=0)

    return pad


def _get_pad_uniform_jax(mattrs, seed=42):

    key = jax.random.key(seed)
    if isinstance(mattrs, MeshAttrs):
        limits = [mattrs.boxcenter - mattrs.boxsize / 2., mattrs.boxcenter + mattrs.boxsize / 2.]
    else:
        limits = mattrs

    def pad(array, pad_width):
        ran = jax.random.uniform(key, shape=(pad_width[0][1],) + array.shape[1:], minval=limits[0], maxval=limits[1])
        return jnp.append(array, jax.device_get(ran), axis=0)

    return pad


def _safe_min(array, default=np.inf):
    if array.size:
        return array.min(axis=0)
    return np.full(array.shape[1:], default, dtype=array.dtype)


def _safe_max(array, default=-np.inf):
    if array.size:
        return array.max(axis=0)
    return np.full(array.shape[1:], default, dtype=array.dtype)


@default_sharding_mesh
def make_array_from_process_local_data(per_host_array, per_host_size=None, pad=0, return_slice=False, sharding_mesh: jax.sharding.Mesh=None):
    """
    Create a sharded array from per-process local (host) data, padding to equal size if needed.
    Wrapper around :func:`make_array_from_single_device_arrays`.

    Warning
    -------
    Sharding along the first dimension only is supported.

    Parameters
    ----------
    per_host_array : array_like
        Local data array on each process.
    per_host_size : int, optional
        If given, pad each process local array to this size along the first axis.
        Else, pad to the maximum size across all processes.
    pad : callable or str or float, default=0
        Padding function or specification.
        If callable, should have signature ``pad(array, pad_width)``.
        If str, can be 'mean', 'global_mean' or 'uniform' (uniform random distribution).
        If float, constant value to use for padding.
    return_slice : bool, optional
        If ``True``, return slice to recover input ``per_host_array``.

    Returns
    -------
    sharded_array : jax.Array
        Sharded array with data from all processes.
    """
    if not len(sharding_mesh.axis_names):
        return per_host_array

    sharding = jax.sharding.NamedSharding(sharding_mesh, P(sharding_mesh.axis_names,))
    local_devices = sharding.mesh.local_devices
    nlocal = len(local_devices)
    all_size = jax.make_array_from_process_local_data(sharding, np.repeat(per_host_array.shape[0], nlocal))
    sl = slice(0, per_host_array.shape[0])

    if not callable(pad):

        if isinstance(pad, str):
            if pad == 'global_mean':
                per_host_sum = np.repeat(np.sum(per_host_array, axis=0)[None, ...], nlocal, axis=0)
                constant_values = jax.make_array_from_process_local_data(sharding, per_host_sum).sum(axis=0) / all_size.sum()
                pad = _get_pad_constant_numpy(constant_values)
            elif pad == 'mean':
                constant_values = np.mean(per_host_array, axis=0)
                pad = _get_pad_constant_numpy(constant_values)
            elif pad == 'uniform':
                limits = [jax.make_array_from_process_local_data(sharding, np.repeat(_safe_min(per_host_array)[None, ...], nlocal, axis=0)).min(axis=0),
                          jax.make_array_from_process_local_data(sharding, np.repeat(_safe_max(per_host_array)[None, ...], nlocal, axis=0)).max(axis=0)]
                pad = _get_pad_uniform_numpy(limits)
            else:
                raise ValueError('mean or global_mean supported only')

        else:  # constant value
            pad = _get_pad_constant_numpy(pad)

    if per_host_size is None:
        # can be process-specific
        per_host_size = (all_size.max().item() + nlocal - 1) // nlocal * nlocal
    pad_width = [(0, per_host_size - per_host_array.shape[0])] + [(0, 0)] * (per_host_array.ndim - 1)
    per_host_array = pad(per_host_array, pad_width=pad_width)
    total_size = jax.make_array_from_process_local_data(sharding, np.repeat(per_host_array.shape[0] // nlocal, nlocal)).sum()
    per_device_arrays = np.array_split(per_host_array, nlocal)
    per_device_arrays = [jax.device_put(per_device_array, local_device, donate=True) for local_device, per_device_array in zip(local_devices, per_device_arrays)]
    global_shape = (total_size,) + per_device_arrays[0].shape[1:]
    array = jax.make_array_from_single_device_arrays(global_shape, sharding, per_device_arrays)
    if return_slice:
        return array, sl
    return array

def _identity_fn(x):
  # To jit once
  return x


def make_array_from_single_device_arrays(sharding, per_device_arrays, return_slices=False, pad=None, size=None):
    """
    Create a global array from single-device arrays, padding to equal size if needed.
    Calls :func:`jax.make_array_from_single_device_arrays`.

    Warning
    -------
    Sharding along the first dimension only is supported.

    Parameters
    ----------
    sharding : jax.sharding.Sharding
        Sharding specification for the global array.
    per_device_arrays : list of jax.Array
        List of single-device arrays, one per local device.
        They must exist globally.
    return_slices : bool, default=False
        If True, also return the list of slices corresponding to each device data in the global array.
    pad : callable or str or float, default=None
        Padding function or specification, see :func:`make_array_from_process_local_data`. If ``None``, pad with NaN.
    size : int, default=None
        If given, pad the array of each device to this size. Else, pad to the maximum size across all devices.

    Returns
    -------
    global_array : jax.Array
        Global sharded array.
    slices : list of slice, optional
        List of slices corresponding to each device data in the global array, if ``return_slices`` is ``True``.
    """
    local_devices = sharding.mesh.local_devices
    nlocal = len(local_devices)
    ndevices = sharding.mesh.devices.size
    assert len(per_device_arrays) == nlocal

    ndim = per_device_arrays[0].ndim

    def _make_array(per_device_arrays):
        global_shape = (ndevices * per_device_arrays[0].shape[0],) + per_device_arrays[0].shape[1:]
        per_device_arrays = [jax.device_put(per_device_array, local_device, donate=True) for local_device, per_device_array in zip(local_devices, per_device_arrays)]
        return jax.make_array_from_single_device_arrays(global_shape, sharding, per_device_arrays)

    per_device_sizes = [jnp.asarray(per_device_chunk.shape[:1]) for per_device_chunk in per_device_arrays]
    all_size =  _make_array(per_device_sizes)

    def _allgather(array):
        return jax.jit(_identity_fn, out_shardings=jax.sharding.NamedSharding(sharding.mesh, P()))(array).addressable_data(0)

    #all_size = _allgather(all_size)
    all_size = all_size.ravel()

    if pad is None:
        pad = np.nan
    if not callable(pad):
        if isinstance(pad, str):
            if pad == 'global_mean':
                per_device_sums = [per_device_array.sum(axis=0)[None, ...] for per_device_array in per_device_arrays]
                constant_values = _make_array(per_device_sums)
                constant_values = constant_values.sum(axis=0) / all_size.sum()
                pad = _get_pad_constant_jax(constant_values)
            elif pad == 'mean':
                constant_values = np.array([per_device_array.sum(axis=0) for per_device_array in per_device_arrays]).sum(axis=0) / np.sum([per_device_array.shape[0] for per_device_array in per_device_arrays])
                pad = _get_pad_constant_jax(constant_values)
            elif pad == 'uniform':
                limits = [_make_array([_safe_min(per_device_array)[None, ...] for per_device_array in per_device_arrays]).min(axis=0),
                          _make_array([_safe_max(per_device_array)[None, ...] for per_device_array in per_device_arrays]).max(axis=0)]
                pad = _get_pad_uniform_jax(limits)
            else:
                raise ValueError('mean or global_mean supported only')

        else:  # constant value
            pad = _get_pad_constant_jax(pad)

    max_size = all_size.max().item() if size is None else size
    if not np.all(all_size == max_size):
        per_device_arrays = [pad(per_device_chunk, [(0, max_size - per_device_chunk.shape[0])] + [(0, 0)] * (ndim - 1)) for per_device_chunk in per_device_arrays]
    array = _make_array(per_device_arrays)
    del per_device_arrays
    slices = [slice(j * max_size, j * max_size + all_size[j].item()) for j in range(ndevices)]
    if return_slices:
        return array, slices
    return array


def _round_size(size, nbits=4):
    """
    Round an array size up, such that arrays of similar sizes share the compiled functions.

    Parameters
    ----------
    size : int
        Size.
    nbits : int, default=4
        The size increases by at most a fraction ``1 / 2**nbits``.

    Returns
    -------
    size : int
        Rounded size, at least 1.
    """
    step = max(2**(int(size).bit_length() - 1 - nbits), 1)
    return max(math.ceil(size / step) * step, 1)


# The functions below are called from a single place, but stay at the module level: defined in _exchange_particles_jax, they would be compiled at each call
@partial(jax.jit, static_argnames=['shape_devices', 'sharding_mesh'])
def _get_routing_jax(positions, sizes, boxsize, boxcenter, shape_devices, sharding_mesh):
    """
    Return the routing of particles to devices according to their positions. All arrays exchanged with these particles share it.

    Parameters
    ----------
    positions : jax.Array
        Sharded positions, of shape (N_particles, ndim).
    sizes : jax.Array
        Number of particles on each device. The rows that follow them are ignored.
    boxsize, boxcenter : array_like
        Box size and center.
    shape_devices : tuple
        Number of devices along each axis of the box.
    sharding_mesh : jax.sharding.Mesh
        Sharding mesh.

    Returns
    -------
    device : jax.Array
        Destination device of each particle. It is the number of devices for the rows to ignore.
    rank : jax.Array
        Rank of each particle among those that have the same origin and the same destination.
    counts : jax.Array
        Number of particles for each (origin, destination).
    noutside : jax.Array
        Number of particles out of the box.
    """
    axis_names = sharding_mesh.axis_names
    ndevices = sharding_mesh.devices.size

    def route(positions, size):
        # Device index along each axis of the box
        idx_axes = jnp.floor((positions + boxsize / 2. - boxcenter) / (boxsize / jnp.array(shape_devices)))
        is_particle = jnp.arange(positions.shape[0]) < size[0]
        # The comparison is made on floats, such that NaN positions are out of the box
        noutside = jnp.sum(is_particle & ~jnp.all((idx_axes >= 0) & (idx_axes < jnp.array(shape_devices)), axis=-1))
        device = jnp.ravel_multi_index(jnp.unstack(idx_axes.astype('i4'), axis=-1), shape_devices, mode='clip')
        device = jnp.where(is_particle, device, ndevices)
        # A cumulative sum for each destination gives the ranks without sorting the particles
        rank, counts = jnp.zeros(positions.shape[0], dtype='i4'), []
        for idevice in range(ndevices):
            is_destination = device == idevice
            cumulative_count = jnp.cumsum(is_destination, dtype='i4')
            rank = jnp.where(is_destination, cumulative_count - 1, rank)
            counts.append(cumulative_count[-1])
        # Gather the counts of all origins. JAX does not know that the output of all_gather is the same on all devices, but knows it for psum
        counts = jnp.zeros((ndevices, ndevices), dtype='i4').at[jax.lax.axis_index(axis_names)].set(jnp.stack(counts))
        return device.astype('i2'), rank, jax.lax.psum(counts, axis_names), jax.lax.psum(noutside, axis_names)

    return shard_map(route, mesh=sharding_mesh, in_specs=(P(axis_names), P(axis_names)), out_specs=(P(axis_names), P(axis_names), P(), P()))(positions, sizes)


def _get_block_slots(device, rank, idevice, ndevices, block_size):
    """
    Return the position of particles in the blocks that a device sends, one block for each destination.

    Parameters
    ----------
    device, rank : jax.Array
        Destination and rank of the particles of this device, see :func:`_get_routing_jax`.
    idevice : int
        Index of this device.
    ndevices : int
        Number of devices.
    block_size : int
        Number of rows of each block.

    Returns
    -------
    slots : jax.Array
        Index of each particle in the concatenated blocks. It is past their end for the particles that are not sent.
    """
    is_sent = (device < ndevices) & (device != idevice)
    # The product is computed with 32-bit integers, as device is stored with 16 bits
    return jnp.where(is_sent, device.astype('i4') * block_size + rank, ndevices * block_size + jnp.arange(rank.size, dtype='i4'))


@partial(jax.jit, static_argnames=['block_size', 'size', 'sharding_mesh'])
def _exchange_array_jax(array, device, rank, counts, pad, block_size, size, sharding_mesh):
    """
    Send the rows of an array to their destination devices. On each device, rows are ordered by device of origin, then as in the input.

    Parameters
    ----------
    array : jax.Array
        Sharded array.
    device, rank, counts : jax.Array
        Routing, see :func:`_get_routing_jax`.
    pad : jax.Array
        Value of the rows that complete the output. It is either constant, or a sharded array of the same shape as the output.
    block_size : int
        Number of rows of the blocks exchanged between devices. It is at least the largest number of particles sent from one device to another.
    size : int
        Number of rows of the output on each device.
    sharding_mesh : jax.sharding.Mesh
        Sharding mesh.

    Returns
    -------
    array : jax.Array
        Sharded array.
    """
    axis_names = sharding_mesh.axis_names
    ndevices = sharding_mesh.devices.size

    def exchange(array, device, rank, pad):
        idevice, shape_row = jax.lax.axis_index(axis_names), array.shape[1:]
        # Pack the rows to send in one block for each destination, then exchange the blocks
        blocks = jnp.zeros((ndevices * block_size,) + shape_row, dtype=array.dtype)
        blocks = blocks.at[_get_block_slots(device, rank, idevice, ndevices, block_size)].set(array, mode='drop', unique_indices=True)
        blocks = jax.lax.all_to_all(blocks.reshape((ndevices, block_size) + shape_row), axis_names, split_axis=0, concat_axis=0)
        blocks = blocks.reshape((ndevices * block_size,) + shape_row)
        # Rows received from each origin follow one another in the output: find the origin of each output row, then its place in the block of this origin
        stops = jnp.cumsum(counts[:, idevice])
        starts = stops - counts[:, idevice]
        idx_output = jnp.arange(size, dtype='i4')
        origin = jnp.minimum(jnp.searchsorted(stops, idx_output, side='right'), ndevices - 1)
        output = blocks[jnp.minimum(origin * block_size + idx_output - starts[origin], ndevices * block_size - 1)]
        is_particle = idx_output < stops[-1]
        output = jnp.where(is_particle.reshape((size,) + (1,) * len(shape_row)), output, pad)
        # Rows that stay on this device are not in the blocks: the memory of the blocks is then small when most particles are on their device already
        idx_stay = jnp.where(device == idevice, starts[idevice] + rank, size + jnp.arange(rank.size, dtype='i4'))
        return output.at[idx_stay].set(array, mode='drop', unique_indices=True)

    spec_pad = P(axis_names) if pad.ndim == array.ndim else P()
    return shard_map(exchange, mesh=sharding_mesh, in_specs=(P(axis_names),) * 3 + (spec_pad,), out_specs=P(axis_names))(array, device, rank, pad)


@partial(jax.jit, static_argnames=['block_size', 'sharding_mesh'])
def _exchange_inverse_jax(array, device, rank, counts, block_size, sharding_mesh):
    """
    Send the rows of an array back to their devices of origin, in their original order. This is the inverse of :func:`_exchange_array_jax`.

    Parameters
    ----------
    array : jax.Array
        Sharded array, in the order of the output of :func:`_exchange_array_jax`.
    device, rank, counts : jax.Array
        Routing, see :func:`_get_routing_jax`.
    block_size : int
        Number of rows of the blocks exchanged between devices, as in :func:`_exchange_array_jax`.
    sharding_mesh : jax.sharding.Mesh
        Sharding mesh.

    Returns
    -------
    array : jax.Array
        Sharded array. The rows that the routing ignores are zero.
    """
    axis_names = sharding_mesh.axis_names
    ndevices = sharding_mesh.devices.size

    def exchange(array, device, rank):
        idevice, shape_row = jax.lax.axis_index(axis_names), array.shape[1:]
        # Rows received from each origin follow one another: pack them in one block for each origin, then exchange the blocks
        starts = jnp.cumsum(counts[:, idevice]) - counts[:, idevice]
        idx_blocks = starts[:, None] + jnp.arange(block_size, dtype='i4')
        blocks = jax.lax.all_to_all(array[jnp.minimum(idx_blocks, array.shape[0] - 1)], axis_names, split_axis=0, concat_axis=0)
        blocks = blocks.reshape((ndevices * block_size,) + shape_row)
        # Each particle reads its row where it was packed, or directly in the input if it stayed on this device
        output = blocks.at[_get_block_slots(device, rank, idevice, ndevices, block_size)].get(mode='fill', fill_value=0)
        output_stay = array[jnp.minimum(starts[idevice] + rank, array.shape[0] - 1)]
        return jnp.where((device == idevice).reshape((device.size,) + (1,) * len(shape_row)), output_stay, output)

    return shard_map(exchange, mesh=sharding_mesh, in_specs=(P(axis_names),) * 3, out_specs=P(axis_names))(array, device, rank)


@partial(jax.jit, static_argnames=['size', 'shape_devices', 'dtype', 'sharding_mesh'])
def _get_uniform_positions(boxsize, boxcenter, size, shape_devices, dtype, sharding_mesh, seed=42):
    """
    Return positions that are uniform in the domain of each device.

    Parameters
    ----------
    boxsize, boxcenter : array_like
        Box size and center.
    size : int
        Number of positions on each device.
    shape_devices : tuple
        Number of devices along each axis of the box.
    dtype : dtype
        Type of the positions.
    sharding_mesh : jax.sharding.Mesh
        Sharding mesh.
    seed : int, default=42
        Random seed.

    Returns
    -------
    positions : jax.Array
        Sharded positions.
    """
    axis_names = sharding_mesh.axis_names

    def get_positions(idevice):
        idx_axes = jnp.stack(jnp.unravel_index(idevice[0], shape_devices))
        key = jax.random.fold_in(jax.random.key(seed), idevice[0])
        # Positions are kept away from the edges of the domain, such that rounding errors do not move them to another device
        uniform = jax.random.uniform(key, (size, len(shape_devices)), dtype=dtype, minval=0.01, maxval=0.99)
        return ((idx_axes + uniform) / jnp.array(shape_devices) * boxsize + boxcenter - boxsize / 2.).astype(dtype)

    return shard_map(get_positions, mesh=sharding_mesh, in_specs=P(axis_names), out_specs=P(axis_names))(jnp.arange(sharding_mesh.devices.size))


@default_sharding_mesh
def _get_device_origin(shape, sharding_mesh=None):
    # Plain tuple of Python ints, never a staticarray (callers pass attrs.meshsize).
    # jax's Sharding.shard_shape is LRU-cached
    shape = tuple(int(s) for s in shape)
    sharding = jax.sharding.NamedSharding(sharding_mesh, P(*sharding_mesh.axis_names))
    mapping = sharding.devices_indices_map(shape)
    ordered_devices = sharding_mesh.devices.ravel().tolist()
    # Extract device origins from mapping
    return np.array([tuple(s.start if s.start is not None else 0 for s in mapping[d]) for d in ordered_devices])


@default_sharding_mesh
def _check_device_layout(shape, sharding_mesh=None):
    device_origins = _get_device_origin(shape, sharding_mesh=sharding_mesh)
    shape_devices = np.array(sharding_mesh.devices.shape + (1,) * (len(shape) - sharding_mesh.devices.ndim))
    expected_tile_indices = device_origins // (np.array(shape) // shape_devices)
    unraveled = np.stack(np.unravel_index(np.arange(len(device_origins)), shape_devices), axis=-1)
    assert np.all(expected_tile_indices == unraveled), 'device layout is not as expected: file a github issue!'


@default_sharding_mesh
def _exchange_particles_jax(attrs, positions: jax.Array | np.ndarray=None, return_inverse=False, sharding_mesh=None):
    """Exchange particles between devices. Parameters and outputs are those of :func:`exchange_particles`."""
    _check_device_layout(attrs.meshsize, sharding_mesh=sharding_mesh)
    shape_devices = sharding_mesh.devices.shape + (1,) * (attrs.ndim - sharding_mesh.devices.ndim)
    sharding = jax.sharding.NamedSharding(sharding_mesh, P(sharding_mesh.axis_names,))
    devices = sharding_mesh.devices.ravel().tolist()
    local_devices = sharding_mesh.local_devices
    ndevices = len(devices)

    def get_shards(array):
        shards = {shard.device: shard.data for shard in array.addressable_shards}
        return [shards[local_device] for local_device in local_devices]

    def split(array):
        # One array for each local device. An array that is not sharded is that of this process
        if is_array_sharded(array): return get_shards(array)
        if isinstance(array, np.ndarray): return np.array_split(array, len(local_devices))
        return jnp.array_split(jnp.asarray(array), len(local_devices))

    input_is_sharded = is_array_sharded(positions)
    input_sizes = np.array([len(array) for array in split(positions)], dtype='i4')
    sizes = jax.make_array_from_process_local_data(sharding, input_sizes)
    input_size = sizes.max().item()
    if not input_is_sharded: input_size = _round_size(input_size)

    def get(array):
        # Sharded array with input_size rows on each device. The routing ignores those added here
        per_device_arrays = []
        for per_device_array, local_device in zip(split(array), local_devices, strict=True):
            per_device_array = jax.device_put(per_device_array[:input_size], local_device)
            pad_size = input_size - per_device_array.shape[0]
            if pad_size: per_device_array = jnp.pad(per_device_array, [(0, pad_size)] + [(0, 0)] * (per_device_array.ndim - 1))
            per_device_arrays.append(per_device_array)
        global_shape = (ndevices * input_size,) + per_device_arrays[0].shape[1:]
        return jax.make_array_from_single_device_arrays(global_shape, sharding, per_device_arrays)

    positions = get(positions)
    device, rank, counts, noutside = _get_routing_jax(positions, sizes, attrs.boxsize, attrs.boxcenter, shape_devices=shape_devices, sharding_mesh=sharding_mesh)
    assert noutside == 0, 'some particles are out of the box; wrap particle positions: (positions - (mattrs.boxcenter - mattrs.boxsize / 2.)) % mattrs.boxsize + (mattrs.boxcenter - mattrs.boxsize / 2.)'

    # Sizes of the output and of the blocks. They set the shapes of the arrays, so they must be known outside of the compiled functions
    host_counts = np.asarray(counts.addressable_data(0))
    output_sizes = host_counts.sum(axis=0)
    size = _round_size(output_sizes.max())
    # Particles that stay on their device are not in the blocks
    block_size = _round_size(np.where(np.eye(ndevices, dtype='?'), 0, host_counts).max())
    assert max(ndevices * block_size, size) + input_size < 2**31, 'too many particles per device for 32-bit indices'

    def exchange(values, pad=0):
        values = get(values)
        if pad is None: pad = jnp.nan
        if not isinstance(pad, str) and not callable(pad):
            return _exchange_array_jax(values, device, rank, counts, jnp.asarray(pad).astype(values.dtype), block_size=block_size, size=size, sharding_mesh=sharding_mesh)
        # The padding depends on the exchanged values
        values = _exchange_array_jax(values, device, rank, counts, jnp.zeros((), dtype=values.dtype), block_size=block_size, size=size, sharding_mesh=sharding_mesh)
        per_device_arrays = [value[:output_sizes[devices.index(local_device)]] for value, local_device in zip(get_shards(values), local_devices, strict=True)]
        return make_array_from_single_device_arrays(sharding, per_device_arrays, pad=pad, size=size)

    exchange.backend = 'jax'

    # The positions that complete the output are uniform: if they were all the same, they would fall in a single cell of the pair counts
    pad_positions = _get_uniform_positions(attrs.boxsize, attrs.boxcenter, size=size, shape_devices=shape_devices, dtype=positions.dtype, sharding_mesh=sharding_mesh)
    positions = _exchange_array_jax(positions, device, rank, counts, pad_positions, block_size=block_size, size=size, sharding_mesh=sharding_mesh)

    if return_inverse:

        def inverse(values):
            values = _exchange_inverse_jax(values, device, rank, counts, block_size=block_size, sharding_mesh=sharding_mesh)
            if input_is_sharded: return values
            return np.concatenate([value[:local_size] for value, local_size in zip(get_shards(values), input_sizes, strict=True)])

        inverse.backend = 'jax'

        return positions, exchange, inverse
    return positions, exchange


def _all_to_all_mpi(data, counts=None, mpicomm=None, return_recvcounts=False):
    """
    All-to-all communication.
    This uses ``Alltoallv``, which avoids mpi4py pickling, and also
    avoids the 2 GB mpi4py limit for bytes using a custom datatype

    Parameters
    ----------
    data : array_like
        Local data, with the chunks to send to each rank one after the other.
    counts : array, default=None
        Size of data chunks to send to each rank.
        An array or list of size ``mpicomm.size``.
    mpicomm : MPI communicator, default=None
        The MPI communicator.

    Returns
    -------
    recvbuffer : array_like
        The chunk of ``data`` that each rank gets.
    """
    from mpi4py import MPI
    if counts is None:
        # balance
        current_sizes = mpicomm.allgather(len(data))
        total_size = sum(current_sizes)
        current_stops = np.cumsum(current_sizes)
        current_starts = current_stops - current_sizes
        new_sizes = [(rank + 1) * total_size // mpicomm.size - rank * total_size // mpicomm.size for rank in range(mpicomm.size)]
        new_stops = np.cumsum(new_sizes)
        new_starts = new_stops - new_sizes
        current_start, current_stop = current_starts[mpicomm.rank], current_stops[mpicomm.rank]
        # Intersection of intervals current inter new
        counts = [max(0, min(current_stop, new_stop) - max(current_start, new_start)) for new_start, new_stop in zip(new_starts, new_stops)]
    sendcounts = np.asarray(counts, dtype=np.int32)

    # Exchange counts to know what we will receive
    recvcounts = np.empty(mpicomm.size, dtype=np.int32)
    mpicomm.Alltoall(sendcounts, recvcounts)

    # Compute displacements
    sendoffsets = np.insert(np.cumsum(sendcounts[:-1]), 0, 0)
    recvoffsets = np.insert(np.cumsum(recvcounts[:-1]), 0, 0)

    mpiroot = 0
    data = np.ascontiguousarray(data)
    if mpicomm.rank == mpiroot:
        # Need C-contiguous order
        shape_and_dtype = (data.shape, data.dtype)
    else:
        shape_and_dtype = None
    # each rank needs shape/dtype of input data
    shape, dtype = mpicomm.bcast(shape_and_dtype, root=mpiroot)

    # object dtype is not supported
    fail = False
    if dtype.char == 'V':
        fail = any(dtype[name] == 'O' for name in dtype.names)
    else:
        fail = dtype == 'O'
    if fail:
        raise ValueError('"object" data type not supported in all_to_all; please specify specific data type')

    # setup the custom dtype
    duplicity = np.prod(shape[1:], dtype='intp')
    itemsize = duplicity * dtype.itemsize
    dt = MPI.BYTE.Create_contiguous(itemsize)
    dt.Commit()

    # compute the new shape for each rank
    newshape = list(shape)
    newshape[0] = sum(recvcounts)

    # the return array
    recvbuffer = np.empty(newshape, dtype=dtype, order='C')
    # do the all-to-all
    mpicomm.Barrier()
    mpicomm.Alltoallv([data, (sendcounts, sendoffsets), dt], [recvbuffer, (recvcounts, recvoffsets), dt])
    dt.Free()

    if return_recvcounts:
        return recvbuffer, recvcounts
    return recvbuffer


def _gather_mpi(data, mpiroot=0, mpicomm=None):
    """
    Taken from https://github.com/bccp/nbodykit/blob/master/nbodykit/utils.py.
    Gather the input data array from all ranks to the specified ``mpiroot``.
    This uses ``Gatherv``, which avoids mpi4py pickling, and also
    avoids the 2 GB mpi4py limit for bytes using a custom datatype.

    Parameters
    ----------
    data : array_like
        The data on each rank to gather.
    mpiroot : int, Ellipsis, default=0
        The rank number to gather the data to. If mpiroot is Ellipsis or None,
        broadcast the result to all ranks.
    mpicomm : MPI communicator, default=None
        The MPI communicator.

    Returns
    -------
    recvbuffer : array_like, None
        The gathered data on mpiroot, and `None` otherwise.
    """
    from mpi4py import MPI
    if mpiroot is None: mpiroot = Ellipsis

    if all(mpicomm.allgather(np.isscalar(data))):
        if mpiroot is Ellipsis:
            return np.array(mpicomm.allgather(data))
        gathered = mpicomm.gather(data, root=mpiroot)
        if mpicomm.rank == mpiroot:
            return np.array(gathered)
        return None

    # Need C-contiguous order
    data = np.asarray(data)
    shape, dtype = data.shape, data.dtype
    data = np.ascontiguousarray(data)

    local_length = data.shape[0]

    # check dtypes and shapes
    shapes = mpicomm.allgather(data.shape)
    dtypes = mpicomm.allgather(data.dtype)

    # object dtype is not supported
    fail = False
    if dtypes[0].char == 'V':
        fail = any(dtype[name] == 'O' for name in dtype.names)
    else:
        fail = dtypes[0] == 'O'
    if fail:
        raise ValueError('"object" data type not supported in all_to_all; please specify specific data type')

    # check for bad dtypes and bad shapes
    if mpiroot is Ellipsis or mpicomm.rank == mpiroot:
        bad_shape = any(s[1:] != shapes[0][1:] for s in shapes[1:])
        bad_dtype = any(dt != dtypes[0] for dt in dtypes[1:])
    else:
        bad_shape, bad_dtype = None, None

    if mpiroot is not Ellipsis:
        bad_shape, bad_dtype = mpicomm.bcast((bad_shape, bad_dtype), root=mpiroot)

    if bad_shape:
        raise ValueError('mismatch between shape[1:] across ranks in gather')
    if bad_dtype:
        raise ValueError('mismatch between dtypes across ranks in gather')

    shape = data.shape
    dtype = data.dtype

    # setup the custom dtype
    duplicity = np.prod(shape[1:], dtype='intp')
    itemsize = duplicity * dtype.itemsize
    dt = MPI.BYTE.Create_contiguous(itemsize)
    dt.Commit()

    # compute the new shape for each rank
    newlength = mpicomm.allreduce(local_length)
    newshape = list(shape)
    newshape[0] = newlength

    # the return array
    if mpiroot is Ellipsis or mpicomm.rank == mpiroot:
        recvbuffer = np.empty(newshape, dtype=dtype, order='C')
    else:
        recvbuffer = None

    # the recv counts
    counts = mpicomm.allgather(local_length)
    counts = np.array(counts, order='C')

    # the recv offsets
    offsets = np.zeros_like(counts, order='C')
    offsets[1:] = counts.cumsum()[:-1]

    # gather to mpiroot
    if mpiroot is Ellipsis:
        mpicomm.Allgatherv([data, dt], [recvbuffer, (counts, offsets), dt])
    else:
        mpicomm.Gatherv([data, dt], [recvbuffer, (counts, offsets), dt], root=mpiroot)

    dt.Free()

    return recvbuffer


def _scatter_mpi(data, local_slice, mpiroot=0, mpicomm=None):
    # Use MPI to gather all shards
    # Broadcast slice definitions
    from mpi4py import MPI
    slices = mpicomm.gather(local_slice, root=mpiroot)
    dtype, shape = mpicomm.bcast((data.dtype, data.shape) if mpicomm.rank == mpiroot else None, root=mpiroot)

    # Setup the custom dtype
    duplicity = np.prod(shape[len(local_slice):], dtype='intp')
    itemsize = duplicity * dtype.itemsize
    dt = MPI.BYTE.Create_contiguous(itemsize)
    dt.Commit()

    # Allocate receive buffer
    recv_shape = []
    for axis, sl in enumerate(local_slice):
        size = sl.stop - sl.start if sl.start is not None else shape[axis]
        recv_shape.append(size)
    recv_shape = tuple(recv_shape) + tuple(shape[len(recv_shape):])
    recv = np.empty(recv_shape, dtype=dtype, order='C')
    # Rank mpiroot sends, others receive
    if mpicomm.rank == mpiroot:
        for rank in range(mpicomm.size):
            buf = np.ascontiguousarray(data[slices[rank]])
            if rank == mpiroot:
                recv[...] = buf
            else:
                mpicomm.Send([buf, dt], dest=rank, tag=rank)
    else:
        mpicomm.Recv([recv, dt], source=mpiroot, tag=mpicomm.rank)
    return recv


def _get_routing_mpi(device, local_devices=None, mpicomm=None):
    """
    Routing of rows to MPI ranks according to their destination `device`, to be shared by all arrays exchanged
    with the same `device` (see :func:`_exchange_array_mpi`).

    Parameters
    ----------
    device : np.ndarray[int]
        Per-row destination *device identifier*. Must be comparable to entries in local_devices.
    local_devices : array-like[int] or None
        The device ids owned by this rank. If None, assumes a single "device id" == mpicomm.rank.

    Returns
    -------
    routing : dict
        'order': local row indices in rank-major order (rows keep their local order within a rank; rows whose
        device no rank owns are dropped), 'counts': number of rows sent to each rank, 'local_devices': device ids of this rank,
        'single_device': whether every rank owns at most one device, 'exchanged_device': if not, the device of each received row.
    """
    if local_devices is None:
        local_devices = np.asarray([mpicomm.rank], dtype=np.int32)
    else:
        local_devices = np.asarray(np.ravel(local_devices), dtype=np.int32)

    # Gather device ownership lists for routing (rank -> list(device_ids))
    all_local_devices = mpicomm.allgather(local_devices)
    # Fast path: if every rank has <=1 device id, you don't need per-device splitting.
    single_device = max(devices.size for devices in all_local_devices) <= 1

    # Rank owning the device of each row, -1 if none
    owned_devices = np.concatenate(all_local_devices)
    owner_ranks = np.concatenate([np.full(devices.size, rank, dtype=np.int16) for rank, devices in enumerate(all_local_devices)])
    sorter = np.argsort(owned_devices)
    owned_devices, owner_ranks = owned_devices[sorter], owner_ranks[sorter]
    position = np.clip(np.searchsorted(owned_devices, device), 0, owned_devices.size - 1)
    rank = np.where(owned_devices[position] == device, owner_ranks[position], -1)
    # A stable (radix) sort of the 16-bit ranks keeps rows in their local order within each rank,
    # the same rows and order as one np.isin(device, rank devices) mask per rank
    order = np.argsort(rank, kind='stable')
    order = order[np.searchsorted(rank[order], 0):]
    counts = np.bincount(rank[order], minlength=mpicomm.size)
    routing = dict(order=order, counts=counts, local_devices=local_devices, single_device=single_device, exchanged_device=None)
    if not single_device:
        routing['exchanged_device'] = _all_to_all_mpi(device[order], counts=counts, mpicomm=mpicomm, return_recvcounts=False)
    return routing


def _exchange_array_mpi(array, device, local_devices=None, return_indices=False, mpicomm=None, routing=None):
    """
    Exchange rows of `array` (axis=0) according to `device` assignment.

    Parameters
    ----------
    array : np.ndarray
        Local rows on this MPI rank.
    device : np.ndarray[int]
        Per-row destination *device identifier*. Must be comparable to entries in local_devices.
        (E.g., global device indices, or any unique ids you manage.)
    local_devices : array-like[int] or None
        The device ids owned by THIS rank. If None, assumes a single "device id" == mpicomm.rank.
    return_indices : bool
        If True, also return metadata for inverse.
    routing : dict, optional
        Output of :func:`_get_routing_mpi` for `device` and `local_devices`, to exchange several arrays with one routing.
    """
    if routing is None:
        routing = _get_routing_mpi(device, local_devices=local_devices, mpicomm=mpicomm)
    order, counts, local_devices, single_device = routing['order'], routing['counts'], routing['local_devices'], routing['single_device']

    # Pack sendbuf in rank-major order
    exchanged_array, recvcounts = _all_to_all_mpi(array[order], counts=counts, mpicomm=mpicomm, return_recvcounts=True)
    per_host_indices = order

    # Now split locally by *this rank's* devices
    per_device_arrays = []
    if single_device:
        per_device_arrays = [exchanged_array]
        if return_indices:
            host_offsets = np.insert(np.cumsum(recvcounts), 0, 0)
            per_host_slices = [slice(start, stop) for start, stop in zip(host_offsets[:-1], host_offsets[1:])]
            # device-level metadata is empty in single_device mode
            return per_device_arrays, (None, None, per_host_indices, per_host_slices)
        return per_device_arrays

    # multi-device per rank
    exchanged_device = routing['exchanged_device']
    per_device_indices = []
    for device in local_devices:
        mask = exchanged_device == device
        per_device_arrays.append(exchanged_array[mask])
        if return_indices:
            per_device_indices.append(np.flatnonzero(mask))

    if return_indices:
        # device reorder metadata (undo device-major packing back to exchanged_array order)
        per_device_indices = np.concatenate(per_device_indices, axis=0)
        # device slices into the device-major packed buffer
        per_device_slices = [slice(0, array.shape[0]) for array in per_device_arrays]

        # rank reorder metadata (undo rank-major packing back to original local order): per_host_indices
        host_offsets = np.insert(np.cumsum(recvcounts), 0, 0)
        per_host_slices = [slice(start, stop) for start, stop in zip(host_offsets[:-1], host_offsets[1:])]
        return per_device_arrays, (per_device_indices, per_device_slices, per_host_indices, per_host_slices)

    return per_device_arrays


def _exchange_inverse_mpi(arrays, indices, mpicomm=None):
    """
    Inverse of _exchange_array_mpi.

    arrays: list of per-device arrays on THIS rank (host arrays)
    indices: tuple returned by _exchange_array_mpi(..., return_indices=True)
    """
    per_device_indices, per_device_slices, per_host_indices, per_host_slices = indices

    def reorder(x, idx):
        out = np.empty_like(x)
        out[idx] = x
        return out

    # Recreate exchanged_array order (post-MPI) from per-device arrays
    if per_device_indices is None:
        # single-device case
        assert len(arrays) == 1
        exchanged_array = arrays[0]
    else:
        exchanged_array = np.concatenate([array[sl] for array, sl in zip(arrays, per_device_slices, strict=True)], axis=0)
        exchanged_array = reorder(exchanged_array, per_device_indices)

    # Invert MPI all-to-all (use the slices describing how much we received from each rank)
    counts = [sl.stop - sl.start for sl in per_host_slices]
    per_host_array = _all_to_all_mpi(exchanged_array, counts=counts, mpicomm=mpicomm, return_recvcounts=False)

    # Undo rank-major packing to restore original local order
    return reorder(per_host_array, per_host_indices)



def get_mpicomm():
    mpicomm = None
    try: from mpi4py import MPI
    except: MPI = None
    if MPI is not None:
        mpicomm = MPI.COMM_WORLD
    return mpicomm


def default_mpicomm(func: Callable):
    """Wrapper to provide a default MPI communicator to jax-power functions."""
    @functools.wraps(func)
    def wrapper(*args, mpicomm=None, **kwargs):
        if mpicomm is None:
            mpicomm = get_mpicomm()
        return func(*args, mpicomm=mpicomm, **kwargs)

    return wrapper


def is_array_sharded(array):
    return (getattr(array, 'sharding', None) is not None) and (getattr(array.sharding, 'mesh', None) is not None)


@default_mpicomm
@default_sharding_mesh
def _exchange_particles_mpi(attrs, positions: jax.Array | np.ndarray=None, return_inverse=False, sharding_mesh=None, return_type='jax', mpicomm=None):

    def get(array):
        if is_array_sharded(array):
            return np.concatenate([_.data for _ in array.addressable_shards], axis=0)
        return np.asarray(array)

    _check_device_layout(attrs.meshsize, sharding_mesh=sharding_mesh)
    shape_devices = np.array(sharding_mesh.devices.shape + (1,) * (attrs.ndim - sharding_mesh.devices.ndim))

    positions = get(positions)
    # Device index along each axis, one column at a time on the host (numpy reduces an (N, 3) array along axis 0 ~8x
    # slower than its columns), with the same operations as (positions + boxsize / 2 - boxcenter) / (boxsize / shape_devices)
    half_boxsize, boxcenter = np.asarray(attrs.boxsize / 2.), np.asarray(attrs.boxcenter)
    device_cellsize = np.asarray(attrs.boxsize / shape_devices)
    idx_out_devices = [np.floor((positions[:, axis] + half_boxsize[axis] - boxcenter[axis]) / device_cellsize[axis]).astype('i4') for axis in range(attrs.ndim)]
    inside = all(np.all((idx >= 0) & (idx < size)) for idx, size in zip(idx_out_devices, shape_devices))
    assert all(mpicomm.allgather(inside)), 'some particles are out of the box; wrap particle positions: (positions - (mattrs.boxcenter - mattrs.boxsize / 2.)) % mattrs.boxsize + (mattrs.boxcenter - mattrs.boxsize / 2.)'
    idx_out_devices = np.ravel_multi_index(tuple(idx_out_devices), tuple(shape_devices))
    sharding = jax.sharding.NamedSharding(sharding_mesh, P(sharding_mesh.axis_names,))
    devices = sharding.mesh.devices.ravel().tolist()
    idx_local_devices = [devices.index(local_device) for local_device in sharding.mesh.local_devices]
    # One routing for the positions and every other column exchanged with them
    routing = _get_routing_mpi(idx_out_devices, local_devices=idx_local_devices, mpicomm=mpicomm)
    positions = _exchange_array_mpi(positions, idx_out_devices, return_indices=return_inverse, mpicomm=mpicomm, routing=routing)

    if return_inverse:
        positions, indices = positions

    if return_type == 'jax':
        positions = make_array_from_single_device_arrays(sharding, positions, pad=_get_pad_uniform_numpy(attrs))

    def exchange(values, pad=0):
        values = get(values)
        per_device_arrays = _exchange_array_mpi(values, idx_out_devices, return_indices=False, mpicomm=mpicomm, routing=routing)
        if return_type == 'jax':
            return make_array_from_single_device_arrays(sharding, per_device_arrays, pad=pad)
        return per_device_arrays

    exchange.backend = 'mpi'

    if return_inverse:

        def inverse(values):
            # Input is expected to be sharded, returns numpy array
            values = [_.data for _ in values.addressable_shards]
            return _exchange_inverse_mpi(values, indices, mpicomm=mpicomm)

        inverse.backend = 'mpi'

        return positions, exchange, inverse

    return positions, exchange


@default_mpicomm
def _get_distributed_backend(backend='auto', mpicomm=None, **kwargs):
    if backend == 'auto':
        backend = 'jax'
    if backend == 'mpi':
        kwargs.setdefault('mpicomm', mpicomm)
    return backend, kwargs


@default_sharding_mesh
def exchange_particles(attrs, positions: jax.Array | np.ndarray=None, return_inverse=False, sharding_mesh=None, backend='auto', **kwargs):
    """
    Exchange particles across processes/devices according to their positions.

    Parameters
    ----------
    attrs : MeshAttrs
        Mesh attributes.
    positions : array_like
        Particle positions array of shape (N_particles, ndim).
    return_inverse : bool, default=False
        If ``True``, also return the inverse exchange function.
    backend : str, default='auto'
        Distributed backend to use. Either 'jax', to exchange particles between devices, 'mpi', to exchange them between processes
        through the memory of the host, or 'auto', which is 'jax'. Both backends return particles in the same order.
    **kwargs : keyword arguments
        If the MPI backend is used, the MPI communicator ``mpicomm``.

    Returns
    -------
    positions : jax.Array or np.ndarray
        Exchanged particle positions. Random positions complete them, such that all devices have the same number of rows. With the 'jax'
        backend, this number is rounded up by at most 1 / 16, and the random positions are in the domain of their device.
    exchange : callable
        Function to exchange other particle attributes according to the same scheme. Its argument ``pad`` (default is 0) sets the values of
        the rows that complete the array, see :func:`make_array_from_process_local_data`.
    inverse : callable, optional
        Inverse exchange function, if ``return_inverse`` is ``True``. It returns the numpy array of this process, except with the 'jax' backend
        for sharded input positions, for which it returns a sharded array.
    """
    if not len(sharding_mesh.axis_names):

        def exchange(values, pad=0):
            return values

        def inverse(values):
            return values

        if return_inverse:
            return positions, exchange, inverse
        return positions, exchange

    backend, kwargs = _get_distributed_backend(backend=backend, **kwargs)
    if backend == 'jax':
        kwargs.pop('return_type', None)
        return _exchange_particles_jax(attrs, positions, return_inverse=return_inverse, sharding_mesh=sharding_mesh, **kwargs)
    return _exchange_particles_mpi(attrs, positions, return_inverse=return_inverse, sharding_mesh=sharding_mesh, **kwargs)


@default_mpicomm
@default_sharding_mesh
def gather_array(array, sharding_mesh=None, mpiroot=0, mpicomm=None):
    """
    Gather (possibly distributed) array.
    Return the tuple (exists_on_process, gathered_array).
    """
    if sharding_mesh.axis_names:
        #print(mpicomm, mpicomm.size, len(jax.devices()))
        if mpicomm is not None:
            # Use MPI to gather all shards
            tmp = _gather_mpi(np.array([shard.data for shard in array.addressable_shards]), mpiroot=0, mpicomm=mpicomm)
            # Now reshaping
            indices = mpicomm.allreduce([shard.index for shard in array.addressable_shards])
            gathered = None
            if mpicomm.rank == 0:
                gathered = np.empty(array.shape, dtype=array.dtype)
                for i, index in enumerate(indices):
                    gathered[index] = tmp[i]
            return mpicomm.rank == 0, gathered
        else:
            gathered = jax.jit(_identity_fn, out_shardings=jax.sharding.NamedSharding(sharding_mesh, spec=P(None)))(array).addressable_data(0)
            return jax.process_index() == 0, gathered
    return jax.process_index() == 0, array.addressable_data(0)


@default_mpicomm
@default_sharding_mesh
def scatter_array(array, sharding_mesh=None, spec=None, mpiroot=0, mpicomm=None):
    """
    Scatter an array over the devices of the sharding mesh.

    Parameters
    ----------
    array : np.ndarray
        Array to scatter. With MPI and ``mpiroot``, it is read on the process ``mpiroot`` only. Else every process holds it (possibly
        memory-mapped), and each one reads the blocks of its own devices.
    sharding_mesh : jax.sharding.Mesh, default=None
        Device mesh. Defaults to the current one.
    spec : jax.sharding.PartitionSpec, default=None
        Sharding of the array. Defaults to its first axes over the axes of the sharding mesh.
    mpiroot : int, default=0
        Process that holds the array, with MPI. ``None`` if every process holds it.
    mpicomm : MPI communicator, default=None
        MPI communicator. Defaults to the world communicator if mpi4py is available.

    Returns
    -------
    array : jax.Array
    """
    if sharding_mesh.axis_names:
        sharding = jax.sharding.NamedSharding(sharding_mesh, spec=P(*sharding_mesh.axis_names) if spec is None else spec)
        if mpicomm is not None and mpiroot is not None:
            local_devices = sharding.mesh.local_devices
            # Use MPI to gather all shards
            # Broadcast slice definitions
            shape = mpicomm.bcast(array.shape if mpicomm.rank == mpiroot else None, root=mpiroot)
            slices = sharding.devices_indices_map(shape)
            slices = [slices[local_device] for local_device in local_devices]
            nlocal = len(slices)
            nlocalmax = max(mpicomm.allgather(nlocal))
            # Pad slices to call scatter_mpi from all ranks
            slices = slices + [tuple(slice(0, 0) for sl in slices[-1])] * (nlocalmax - len(slices))
            per_device_arrays = [_scatter_mpi(array, sl, mpiroot=mpiroot, mpicomm=mpicomm) for sl in slices][:nlocal]
            per_device_arrays = [jax.device_put(per_device_array, local_device, donate=True) for local_device, per_device_array in zip(local_devices, per_device_arrays)]
            return jax.make_array_from_single_device_arrays(shape, sharding, per_device_arrays)
        # each process reads the blocks of its own devices from its copy of the array
        return jax.make_array_from_callback(array.shape, sharding, lambda index: np.asarray(array[index]))
    return jnp.asarray(array)


@default_mpicomm
@default_sharding_mesh
def save(fn, state, attrs=None, atomic=True, sharding_mesh=None, mpicomm=None, **kwargs):
    """
    Save (sharded) arrays to one file, each array in its global order, whatever the devices it is sharded over. To be called by all processes.

    Parameters
    ----------
    fn : str, Path
        Output file, '.h5' / '.hdf5' or '.npz'. With '.h5' and h5py built with MPI, each process writes the blocks of its own devices.
        Otherwise, the arrays are gathered on the first process.
    state : dict
        Arrays, by name.
    attrs : dict, default=None
        Attributes to save along with the arrays.
    atomic : bool, default=True
        Write to a temporary file next to ``fn``, renamed to ``fn`` once all processes are done: ``fn`` is either complete or absent
        (or its previous version), even if the job stops while writing.
    sharding_mesh : jax.sharding.Mesh, default=None
        Device mesh. Defaults to the current one.
    mpicomm : MPI communicator, default=None
        MPI communicator. Defaults to the world communicator if mpi4py is available.
    **kwargs : dict
        Arguments for :class:`h5py.File`.
    """
    target = str(fn)
    utils.mkdir(os.path.dirname(target))
    attrs = dict(attrs or {})
    # in the same directory, so that the renaming is atomic; the extension sets the format
    fn = '{}.tmp{}'.format(*os.path.splitext(target)) if atomic else target
    is_root = mpicomm.rank == 0 if mpicomm is not None else jax.process_index() == 0

    def barrier():
        if mpicomm is not None:
            mpicomm.Barrier()
        elif jax.process_count() > 1:
            from jax.experimental import multihost_utils
            multihost_utils.sync_global_devices('jaxpower.save')

    def gather():
        # All processes take part, the first one gets the arrays
        arrays, exists = {}, False
        for name, value in state.items():
            exists, arrays[name] = gather_array(value, sharding_mesh=sharding_mesh, mpicomm=mpicomm)
        return exists, arrays

    try:
        if fn.endswith('.npz'):
            exists, arrays = gather()
            if exists:
                np.savez(fn, attrs=attrs, **arrays)

        elif any(fn.endswith(ext) for ext in ['h5', 'hdf5']):
            import h5py
            if h5py.get_config().mpi and mpicomm is not None:
                with h5py.File(fn, 'w', driver='mpio', comm=mpicomm, **kwargs) as file:
                    for name, value in state.items():
                        dset = file.create_dataset(name, shape=value.shape, dtype=value.dtype)
                        for shard in value.addressable_shards:  # each process writes its own blocks
                            dset[shard.index] = np.asarray(shard.data)
                    file.attrs.update(attrs)
            else:
                exists, arrays = gather()
                if exists:
                    with h5py.File(fn, 'w', **kwargs) as file:
                        for name, value in arrays.items():
                            file.create_dataset(name, data=value)
                        file.attrs.update(attrs)
        else:
            raise ValueError('extension not known')
    except BaseException:
        if atomic and os.path.exists(fn):
            try: os.remove(fn)
            except OSError: pass
        raise
    if atomic:
        barrier()
        if is_root:
            os.replace(fn, target)
        barrier()


@default_mpicomm
@default_sharding_mesh
def load(fn, names=P(), sharding_mesh=None, mpicomm=None, **kwargs):
    """
    Load the arrays written by :func:`save`, on any device mesh. To be called by all processes.

    Parameters
    ----------
    fn : str, Path
        Input file, '.h5' / '.hdf5' or '.npz'. With '.h5', each device reads its own block only.
    names : jax.sharding.PartitionSpec, str, list, dict, default=P()
        Sharding of the arrays, the same for all the arrays of the file, or a dictionary of shardings by name, for these arrays only.
        With sharding ``None``, each process gets its share of the rows (first axis), as a numpy array.
        A name or a list of names for arrays that are not sharded.
    sharding_mesh : jax.sharding.Mesh, default=None
        Device mesh. Defaults to the current one.
    mpicomm : MPI communicator, default=None
        MPI communicator. Defaults to the world communicator if mpi4py is available.
    **kwargs : dict
        Arguments for :class:`h5py.File`.

    Returns
    -------
    state : dict
        Arrays, by name, and the attributes 'attrs'.
    """
    fn = str(fn)
    if isinstance(names, str):
        names = [names]
    if isinstance(names, (tuple, list)) and not isinstance(names, P):
        names = {name: P() for name in names}

    def get_specs(all_names):
        return {name: names for name in all_names} if isinstance(names, P) else names

    def get_process_rows(shape):
        # Contiguous share of the rows read by this process
        start = shape[0] * jax.process_index() // jax.process_count()
        stop = shape[0] * (jax.process_index() + 1) // jax.process_count()
        return slice(start, stop)

    state = {}
    if fn.endswith('.npz'):
        file = np.load(fn, allow_pickle=True)
        state['attrs'] = file['attrs'][()]
        for name, spec in get_specs([name for name in file.files if name != 'attrs']).items():
            if spec is None:
                state[name] = file[name][get_process_rows(file[name].shape)]
            elif mpicomm is not None:
                state[name] = scatter_array(file[name] if mpicomm.rank == 0 else None, sharding_mesh=sharding_mesh, spec=spec, mpiroot=0, mpicomm=mpicomm)
            elif sharding_mesh.axis_names:
                array = file[name]
                state[name] = jax.make_array_from_callback(array.shape, jax.sharding.NamedSharding(sharding_mesh, spec=spec), lambda index: array[index])
            else:
                state[name] = jnp.asarray(file[name])

    elif any(fn.endswith(ext) for ext in ['h5', 'hdf5']):
        import h5py
        if h5py.get_config().mpi and mpicomm is not None:
            kwargs = dict(driver='mpio', comm=mpicomm) | kwargs
        # Open with MPI-IO here too (collective, all processes call load): with the default driver, multi-node runs on Lustre
        # read a stale, short size for large files just written with MPI-IO ("truncated file: eof = ..."), even minutes after the write.
        with h5py.File(fn, 'r', **kwargs) as file:
            state['attrs'] = dict(file.attrs)
            for name, spec in get_specs(list(file)).items():
                dset = file[name]
                if spec is None:
                    state[name] = dset[get_process_rows(dset.shape)]
                elif sharding_mesh.axis_names:
                    state[name] = jax.make_array_from_callback(dset.shape, jax.sharding.NamedSharding(sharding_mesh, spec=spec), lambda index: dset[index])
                else:
                    state[name] = jnp.asarray(dset[...])
    else:
        raise ValueError('extension not known')
    return state


@partial(jax.jit, static_argnames=['meshsize', 'hermitian_size', 'inverse', 'axes', 'sharding_mesh'])
def _pencil_fft3(value, meshsize, hermitian_size=None, inverse=False, axes=(0, 1, 2), sharding_mesh=None):
    """
    Fourier transform a 3D mesh sharded over a 2D device grid, with a pencil decomposition.

    Parameters
    ----------
    value : jax.Array
        Mesh to transform. In configuration space, its shape is ``meshsize`` (n0, n1, n2).
        In Fourier space, its axes are (ky, kz, kx), and kz is of size ``hermitian_size`` for a real field.
    meshsize : tuple
        Size (n0, n1, n2) of the mesh in configuration space.
    hermitian_size : int, default=None
        Size of the kz axis of the Fourier transform of a real field, n2 // 2 + 1 padded with zero modes to a multiple of the
        number of devices along the second axis of ``sharding_mesh``. ``None`` for a complex field.
    inverse : bool, default=False
        If ``True``, transform from Fourier to configuration space.
    axes : tuple, default=(0, 1, 2)
        Axes to transform, all by default. The inverse transform can be made in two parts: (0,) returns the mesh in configuration space
        along x only, of axes (x, kz, ky), and (1, 2) starts from that mesh.
    sharding_mesh : jax.sharding.Mesh
        Sharding mesh, with two axes.

    Returns
    -------
    value : jax.Array
        Transformed mesh, with the normalization of :func:`jax.numpy.fft.fftn` and :func:`jax.numpy.fft.ifftn`.
    """
    n0, n1, n2 = meshsize
    name0, name1 = sharding_mesh.axis_names
    ndevices0, ndevices1 = sharding_mesh.devices.shape
    hermitian = hermitian_size is not None
    assert axes == (0, 1, 2) or (inverse and axes in [(0,), (1, 2)]), 'only the inverse transform can be made in two parts, (0,) then (1, 2)'
    if n0 % ndevices0 or n1 % ndevices1 or n1 % ndevices0 or (not hermitian and n2 % ndevices1):
        raise ValueError(f'the pencil transform of a mesh {tuple(meshsize)} over {tuple(sharding_mesh.devices.shape)} devices requires meshsize[0] and meshsize[1] '
                         f'to be multiples of {ndevices0}, meshsize[1]{"" if hermitian else " and meshsize[2]"} of {ndevices1}')
    # Each device holds a block (n0 / P0, n1 / P1, n2). The z axis is transformed first, then an all-to-all over the second device
    # axis makes y local, then an all-to-all over the first makes x local. Every FFT runs along the last (contiguous) axis, with
    # explicit transposes next to the all-to-alls. The Fourier block is (n1 / P0, hermitian_size / P1, n0), as jaxdecomp's layout.

    def forward(value):
        if hermitian:
            value = jnp.fft.rfft(value, axis=2)
            value = jnp.pad(value, ((0, 0), (0, 0), (0, hermitian_size - value.shape[2])))  # (n0 / P0, n1 / P1, hermitian_size)
        else:
            value = jnp.fft.fft(value, axis=2)
        if ndevices1 > 1:
            value = jax.lax.all_to_all(value, name1, split_axis=2, concat_axis=1, tiled=True)  # (n0 / P0, n1, hermitian_size / P1)
        value = jnp.fft.fft(jnp.transpose(value, (0, 2, 1)), axis=2)  # (n0 / P0, hermitian_size / P1, n1)
        if ndevices0 > 1:
            value = jax.lax.all_to_all(value, name0, split_axis=2, concat_axis=0, tiled=True)  # (n0, hermitian_size / P1, n1 / P0)
        return jnp.fft.fft(jnp.transpose(value, (2, 1, 0)), axis=2)  # (n1 / P0, hermitian_size / P1, n0)

    def backward(value):
        if 0 in axes:
            value = jnp.transpose(jnp.fft.ifft(value, axis=2), (2, 1, 0))  # (n0, hermitian_size / P1, n1 / P0)
            if ndevices0 > 1:
                value = jax.lax.all_to_all(value, name0, split_axis=0, concat_axis=2, tiled=True)  # (n0 / P0, hermitian_size / P1, n1)
        if axes == (0,):
            return value
        value = jnp.transpose(jnp.fft.ifft(value, axis=2), (0, 2, 1))  # (n0 / P0, n1, hermitian_size / P1)
        if ndevices1 > 1:
            value = jax.lax.all_to_all(value, name1, split_axis=1, concat_axis=2, tiled=True)  # (n0 / P0, n1 / P1, hermitian_size)
        if hermitian:
            return jnp.fft.irfft(value[..., :n2 // 2 + 1], n=n2, axis=2)
        return jnp.fft.ifft(value, axis=2)

    spec = P(name0, name1)
    return shard_map(backward if inverse else forward, mesh=sharding_mesh, in_specs=(spec,), out_specs=spec)(value)


def _get_fft_backend(backend):
    """
    Return the FFT backend.

    Parameters
    ----------
    backend : str
        'jax', 'jaxdecomp', or 'auto', which is 'jax'.

    Returns
    -------
    backend : str
        'jax' or 'jaxdecomp'.
    """
    if backend == 'auto':
        backend = 'jax'
    if backend not in ['jax', 'jaxdecomp']:
        raise ValueError(f'unknown fft_backend {backend}, choose from [\'auto\', \'jax\', \'jaxdecomp\']')
    if backend == 'jaxdecomp' and jaxdecomp is None:
        raise ImportError('fft_backend = \'jaxdecomp\' requires jaxdecomp')
    return backend


@jax.tree_util.register_pytree_node_class
@dataclass(init=False, frozen=True)
class MeshAttrs(object):
    """
    Object storing mesh attributes.

    Parameters
    ----------
    meshsize : array_like
        Number of mesh cells along each dimension.
    boxsize : array_like, default=None
        Physical size of the box along each dimension.
        If ``None``, set to ``meshsize``.
    boxcenter : array_like, default=0.
        Physical coordinates of the box center along each dimension.
    dtype : data-type, default=float
        Data type of the mesh.
    fft_backend : str, default='auto'
        FFT engine to use. Either 'auto' (same as 'jax'), 'jax' or 'jaxdecomp'.
        With 'jax', a 3D mesh sharded over several devices is transformed with a pencil decomposition, which keeps half of the
        modes of a real field. With 'jaxdecomp', jaxdecomp transforms it and keeps all modes.
    nyquist : str, default='zero'
        Modes on the Nyquist planes (|k_i| = k_nyq, for even mesh sizes) of interlaced meshes and of the 3PCF leg kernels:
        'zero' sets them to zero, so that results do not depend on the layout of the modes (``fft_backend``, sharding);
        'keep' keeps them, as jaxpower did before 2026-12-13, and their content then depends on the layout (see :func:`_get_nyquist_mask`).
    """
    meshsize: staticarray = None
    boxsize: jax.Array = None
    boxcenter: jax.Array = 0.
    dtype: Any = None
    fft_backend: str = None
    nyquist: str = None

    def __init__(self, meshsize=None, boxsize=None, boxcenter=0., dtype=float, fft_backend='auto', nyquist='zero'):
        ndim = _get_ndim(*[meshsize, boxsize, boxcenter])
        if meshsize is not None:  # meshsize may not be provided (e.g. for particles) and it is fine
            meshsize = staticarray.fill(meshsize, ndim, dtype='i4')
            if boxsize is None: boxsize = 1. * meshsize
        dtype = jnp.zeros((), dtype=dtype).dtype  # default dtype is float32, except if config.update('jax_enable_x64', True)
        self.__dict__.update(dtype=dtype)
        if boxsize is not None: boxsize = _jnp_array_fill(boxsize, ndim, dtype=self.rdtype)
        if boxcenter is not None: boxcenter = _jnp_array_fill(boxcenter, ndim, dtype=self.rdtype)
        if nyquist not in ['zero', 'keep']:
            raise ValueError(f'unknown nyquist {nyquist}, choose from [\'zero\', \'keep\']')
        self.__dict__.update(meshsize=meshsize, boxsize=boxsize, boxcenter=boxcenter, fft_backend=_get_fft_backend(fft_backend), nyquist=nyquist)

    @property
    def rdtype(self):
        """Real data type corresponding to :attr:`dtype`."""
        return jnp.zeros((), dtype=self.dtype).real.dtype

    @property
    def cdtype(self):
        """Complex data type corresponding to :attr:`dtype`."""
        return (1j * jnp.zeros((), dtype=self.dtype)).dtype

    @property
    def sharding_mesh(self):
        """Current sharding mesh."""
        return get_sharding_mesh()

    @property
    def is_real(self):
        """Whether mesh is real."""
        return jnp.issubdtype(self.dtype, jnp.floating)

    @property
    def is_hermitian(self):
        """Whether mesh Fourier modes have Hermitian symmetry. Not available (yet) for jaxdecomp FFTs."""
        return self.fft_backend != 'jaxdecomp' and self.is_real

    @property
    def is_pencil(self):
        """
        Whether the Fourier transform is the pencil transform of a 3D mesh sharded over several devices (``fft_backend='jax'``).
        The complex mesh then has axes (ky, kz, kx), as with jaxdecomp. For a real field, its kz axis is of size :attr:`hermitian_size`.
        """
        return self.fft_backend == 'jax' and self.ndim == 3 and self.sharding_mesh.devices.size > 1

    @property
    def hermitian_size(self):
        """
        Size of the kz axis of the complex mesh of a real field. It is ``meshsize[-1] // 2 + 1``, padded with zero modes to a multiple
        of the number of devices along the second axis of the sharding mesh for the pencil transform (:attr:`is_pencil`).
        """
        size = self.meshsize[-1] // 2 + 1
        if self.is_pencil:
            ndevices = self.sharding_mesh.devices.shape[1]
            size = -(-size // ndevices) * ndevices
        return size

    @property
    def complex_axis_order(self):
        """Order of the axes of the complex mesh, which is (1, 2, 0) for jaxdecomp and the pencil transform, ``None`` (natural order) otherwise."""
        if self.fft_backend == 'jaxdecomp' or self.is_pencil:
            return tuple(np.roll(np.arange(self.ndim), shift=2).tolist())
        return None

    def __getstate__(self):
        state = asdict(self)
        for name in ['meshsize', 'boxsize', 'boxcenter']:
            state[name] = tuple(np.array(state[name]).tolist())
        state['dtype'] = state['dtype'].str
        return state

    @classmethod
    def from_state(cls, state):
        return cls(**state)

    def tree_flatten(self):
        state = asdict(self)
        return tuple(state.pop(name) for name in ['boxsize', 'boxcenter']), state

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        new = cls.__new__(cls)
        new.__dict__.update({name: value for name, value in zip(['boxsize', 'boxcenter'], children)})
        new.__dict__.update(aux_data)
        return new

    # For mapping
    def __getitem__(self, key):
        return getattr(self, key)

    def keys(self):
        return self.__annotations__.keys()

    def clone(self, **kwargs):
        """Create a new instance, updating some attributes."""
        state = asdict(self)
        state.update(kwargs)
        return self.__class__(**state)

    @property
    def ndim(self):
        """Number of mesh dimensions."""
        return len(self.meshsize)

    @property
    def cellsize(self):
        """Physical size of each mesh cell."""
        return self.boxsize / self.meshsize

    @property
    def boxstart(self):
        """Lower corner of the box, the position of the first mesh node."""
        return self.boxcenter - self.boxsize / 2.

    @property
    def kfun(self):
        """Fundamental wavenumber."""
        return 2. * np.pi / self.boxsize

    @property
    def knyq(self):
        """Nyquist wavenumber."""
        return np.pi * self.meshsize / self.boxsize

    def rcoords(self, kind: str='position', sparse: bool | None=None):
        """
        Return mesh spatial coordinates.

        Parameters
        ----------
        kind : str, default='position'.
            Either 'index' (index on mesh), 'position' (spatial coordinates), 'separation' (separations, the coordinates of the
            correlation function on the mesh) or 'sepindex' (separations in units of the cell size, i.e. the signed indices
            0, 1, ..., -1; as floats).

        sparse : bool, default=None
            If ``None``, return a tuple of 1D-arrays.
            If ``True``, return a tuple of broadcastable arrays.
            If ``False``, return a tuple of broadcastable arrays of same shape, :attr:`shape`.

        Returns
        -------
        coords : tuple
        """
        offset = None
        spacing = self.cellsize
        dtype = self.rdtype
        if kind == 'position':
            offset = self.boxstart
        if kind == 'index':
            spacing = 1
            kind = 'position'
            dtype = jnp.int32
        if kind == 'sepindex':
            spacing = 1
            kind = 'separation'
        toret = fftfreq(self.meshsize, kind=kind, sparse=sparse, hermitian=False, spacing=spacing, sharding_mesh=self.sharding_mesh, dtype=dtype)
        if offset is not None:
            toret = tuple(tmp + off for off, tmp in zip(offset, toret))
        return toret

    def ccoords(self, kind: str='wavenumber', sparse: bool | None=None):
        r"""
        Return mesh Fourier coordinates.

        Parameters
        ----------
        kind : str, default='wavenumber'
            Either 'circular' (in :math:`(-\pi, \pi)`) or 'wavenumber' (in ``spacing`` units),
            or 'index' (index of Fourier mode).

        sparse : bool, default=None
            If ``None``, return a tuple of 1D-arrays.
            If ``True``, return a tuple of broadcastable arrays.
            If ``False``, return a tuple of broadcastable arrays of same shape.

        Returns
        -------
        coords : tuple
        """
        spacing = self.kfun
        if kind == 'wavenumber':
            kind = 'separation'
        if kind == 'circular':
            spacing = 2. * np.pi / self.meshsize
            kind = 'separation'
        if kind == 'index':
            spacing = 1
            kind = 'separation'
        hermitian = self.hermitian_size if self.is_hermitian else False
        return fftfreq(self.meshsize, kind=kind, sparse=sparse, hermitian=hermitian, spacing=spacing, axis_order=self.complex_axis_order, sharding_mesh=self.sharding_mesh, dtype=self.rdtype)

    xcoords = rcoords
    kcoords = ccoords

    def create(self, kind: str='real', fill: float | jax.Array | Callable=None):
        """
        Create mesh with these given attributes.

        Parameters
        ----------
        kind : str, default='real'
            Type of mesh to return, 'real' or 'complex'.

        fill : float, complex, default=None
            Optionally, value to fill mesh with.
            Empty as a default.

        Returns
        -------
        mesh : New mesh.
        """
        kind = {'real': RealMeshField, 'complex': ComplexMeshField}.get(kind, kind)
        name = kind.__name__.lower()
        shape = tuple(self.meshsize)
        if 'complex' in name:
            if self.is_hermitian:
                shape = shape[:-1] + (self.hermitian_size,)
            axis_order = self.complex_axis_order
            if axis_order is not None:
                shape = tuple(shape[axis] for axis in axis_order)
        itemsize = jnp.zeros((), dtype=self.dtype).real.dtype.itemsize
        dtype = jnp.dtype('c{:d}'.format(2 * itemsize) if 'complex' in name else 'f{:d}'.format(itemsize))
        if callable(fill):
            fun = fill
        elif fill is None:
            fun = partial(jnp.empty, dtype=dtype)
        elif getattr(fill, 'shape', None) == shape:
            return kind(fill, attrs=self)
        else:
            fun = lambda shape: jnp.full(shape, fill, dtype=dtype)
        value = create_sharded_array(fun, shape=shape, out_specs=P(*self.sharding_mesh.axis_names), sharding_mesh=self.sharding_mesh)
        return kind(value, attrs=self)

    def r2c(self, value):
        """FFT, from real to complex."""
        if self.fft_backend == 'jaxdecomp':
            fft = jaxdecomp.fft.pfft3d
            if self.sharding_mesh.axis_names:
                value = jax.lax.with_sharding_constraint(value, jax.sharding.NamedSharding(self.sharding_mesh, spec=P(*self.sharding_mesh.axis_names)))
            value = fft(value)
        elif self.is_pencil:
            value = _pencil_fft3(value, meshsize=self.meshsize, hermitian_size=self.hermitian_size if self.is_hermitian else None, sharding_mesh=self.sharding_mesh)
        else:
            if self.is_hermitian:
                value = jnp.fft.rfftn(value)
            else:
                value = jnp.fft.fftn(value)
        if jnp.issubdtype(self.dtype, jnp.floating):
            if value.dtype.itemsize != 2 * self.dtype.itemsize:
                value = value.astype('c{:d}'.format(2 * self.dtype.itemsize))
        else:
            if value.dtype.itemsize != self.dtype.itemsize:
                value = value.astype('c{:d}'.format(self.dtype.itemsize))
        return value

    def c2r(self, value):
        """FFT, from complex to real."""
        if self.fft_backend == 'jaxdecomp':
            fft = jaxdecomp.fft.pifft3d
            if self.sharding_mesh.axis_names:
                value = jax.lax.with_sharding_constraint(value, jax.sharding.NamedSharding(self.sharding_mesh, spec=P(*self.sharding_mesh.axis_names)))
            value = fft(value)
            if self.is_real:
                value = value.real.astype(self.dtype)
        elif self.is_pencil:
            value = _pencil_fft3(value, meshsize=self.meshsize, hermitian_size=self.hermitian_size if self.is_hermitian else None, inverse=True, sharding_mesh=self.sharding_mesh)
        else:
            if self.is_hermitian:
                value = jnp.fft.irfftn(value, s=tuple(self.meshsize))
            else:
                value = jnp.fft.ifftn(value)
        if jnp.issubdtype(self.dtype, jnp.floating):
            if value.dtype.itemsize != self.dtype.itemsize:
                value = value.astype('f{:d}'.format(self.dtype.itemsize))
        else:
            if value.dtype.itemsize != self.dtype.itemsize:
                value = value.astype('c{:d}'.format(self.dtype.itemsize))
        return value



# Note: I couldn't make it work properly with jax dataclass registration as tree_unflatten would pass all fields to __init__, which I don't want
@jax.tree_util.register_pytree_node_class
@dataclass(init=False, frozen=True)
class BaseMeshField(object):

    """Representation of a N-dim field as a N-dim array."""

    value: jax.Array = field(repr=False)
    attrs: MeshAttrs = None

    def __init__(self, value, *args, **kwargs):
        value = jnp.asarray(value)
        shape = value.shape
        if 'attrs' in kwargs:
            args = args + (kwargs.pop('attrs'),)
        if len(args):  # attrs is provided directly
            assert len(args) == 1, f"Do not understand args {args}"
            mattrs = args[0].clone(**kwargs)
        else:
            meshsize = kwargs.pop('meshsize', None)
            if meshsize is None: meshsize = shape
            meshsize = staticarray.fill(meshsize, len(shape), dtype='i4')
            mattrs = MeshAttrs(meshsize=meshsize, **kwargs)
            mattrs = mattrs.clone(dtype=value.real.dtype if 'complex' in self.__class__.__name__.lower() and mattrs.is_hermitian else value.dtype)
        self.__dict__.update(value=value, attrs=mattrs)

    def tree_flatten(self):
        return tuple(getattr(self, name) for name in ['value', 'attrs']), {}

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        new = cls.__new__(cls)
        new.__dict__.update(value=children[0], attrs=children[1])
        return new

    def __getitem__(self, item):
        return self.value.__getitem__(item)

    def clone(self, **kwargs):
        """Create a new instance, updating some attributes."""
        state = {name: getattr(self, name) for name in ['value', 'attrs']}
        name = 'value'
        # value is provided, set meshsize to value.shape as a default
        if kwargs.get(name, state[name]).shape != state[name].shape and 'attrs' not in kwargs:
            kwargs.setdefault('meshsize', kwargs[name].shape)
        for name in list(kwargs):
            if name in state:
                state[name] = kwargs.pop(name)
        state['attrs'] = state['attrs'].clone(**kwargs)
        new = self.__class__.__new__(self.__class__)
        new.__dict__.update(state)
        return new

    @property
    def at(self):
        return _UpdateHelper(self)

    def __array__(self):
        # for numpy
        return np.array(self.value)

    def save(self, fn, **kwargs):
        """Save mesh to file, see :func:`save`. The file does not depend on the devices the mesh is sharded over."""
        save(fn, {'value': self.value}, attrs=self.attrs.__getstate__(), sharding_mesh=self.attrs.sharding_mesh, **kwargs)

    @classmethod
    @default_sharding_mesh
    def load(cls, fn, sharding_mesh=None, **kwargs):
        """Load mesh from file, see :func:`load`, sharded over the current device mesh."""
        state = load(fn, names={'value': P(*sharding_mesh.axis_names)}, sharding_mesh=sharding_mesh, **kwargs)
        return cls(state['value'], attrs=MeshAttrs.from_state(state['attrs']))


def _set_property(base, name: str):
    setattr(base, name, property(lambda self: getattr(self.value, name)))


for name in ['ndim',
             'shape',
             'size',
             'dtype',
             'real',
             'imag']:
    _set_property(BaseMeshField, name)


def _set_property(base, name: str):
    setattr(base, name, property(lambda self: getattr(self.attrs, name)))


for name in ['meshsize', 'boxsize', 'boxcenter'] + ['cellsize']:
    _set_property(BaseMeshField, name)


def _set_binary(base, name: str, op: Callable[[Any, Any], Any]) -> None:
    def fn(self, other):
        if type(other) == type(self):
            value = op(self.value, other.value)
        else:
            value = op(self.value, other)
        return self.clone(value=value)

    fn.__name__ = name
    fn.__qualname__ = base.__qualname__ + "." + name
    setattr(base, name, fn)


def _set_unary(base, name: str, op: Callable[[Any], Any]) -> None:
    def fn(self):
        return self.clone(value=op(self.value))

    fn.__name__ = name
    fn.__qualname__ = base.__qualname__ + "." + name
    setattr(base, name, fn)


def _rev(op):
    def __rev(x, y):
        return op(y, x)

    return __rev


for name, op in [
    ("__add__", operator.add),
    ("__sub__", operator.sub),
    ("__mul__", operator.mul),
    ("__matmul__", operator.matmul),
    ("__truediv__", operator.truediv),
    ("__floordiv__", operator.floordiv),
    ("__mod__", operator.mod),
    ("__pow__", operator.pow),
    ("__lshift__", operator.lshift),
    ("__rshift__", operator.rshift),
    ("__and__", operator.and_),
    ("__xor__", operator.xor),
    ("__or__", operator.or_),
    ("__radd__", _rev(operator.add)),
    ("__rsub__", _rev(operator.sub)),
    ("__rmul__", _rev(operator.mul)),
    ("__rmatmul__", _rev(operator.matmul)),
    ("__rtruediv__", _rev(operator.truediv)),
    ("__rfloordiv__", _rev(operator.floordiv)),
    ("__rmod__", _rev(operator.mod)),
    ("__rpow__", _rev(operator.pow)),
    ("__rlshift__", _rev(operator.lshift)),
    ("__rrshift__", _rev(operator.rshift)),
    ("__rand__", _rev(operator.and_)),
    ("__rxor__", _rev(operator.xor)),
    ("__ror__", _rev(operator.or_)),
    ("__lt__", operator.lt),
    ("__le__", operator.le),
    ("__eq__", operator.eq),
    ("__ne__", operator.ne),
    ("__gt__", operator.gt),
    ("__ge__", operator.ge),
]:
    _set_binary(BaseMeshField, name, op)


for name, op in [
    ("__neg__", operator.neg),
    ("__pos__", operator.pos),
    ("__abs__", operator.abs),
    ("__invert__", operator.invert),
    ("conj", jnp.conj)
]:
    _set_unary(BaseMeshField, name, op)


def _set_method(base, name: str) -> None:

    def fn(self, *args, **kwargs):
        return getattr(self.value, name)(*args, **kwargs)

    fn.__name__ = name
    fn.__qualname__ = base.__qualname__ + "." + name
    setattr(base, name, fn)


for name in [
    'sum',
    'mean',
    'var',
    'std',
    'min',
    'max',
    'argmin',
    'argmax',
    'ravel'
]:
    _set_method(BaseMeshField, name)



@dataclass
class _UpdateHelper(object):

    value: BaseMeshField

    def __getitem__(self, item):
        return _UpdateRef(self.value, item)


@dataclass
class _UpdateRef(object):

    value: BaseMeshField
    item: Any


def _set_binary_at(base, name: str) -> None:
    def fn(self, other, **kwargs):
        if type(other) == type(self.value):
            other = other.value
        value = getattr(self.value.value.at[self.item], name)(other, **kwargs)
        return self.value.clone(value=value)

    fn.__name__ = name
    fn.__qualname__ = base.__qualname__ + "." + name
    setattr(base, name, fn)


for name in ['set',
             'add',
             'multiply',
             'divide',
             'power',
             'min',
             'max']:
    _set_binary_at(_UpdateRef, name)


def _mirror_frequencies(value, axes):
    """
    Return the mesh ``value`` at the opposite wavevector along ``axes``.

    Parameters
    ----------
    value : jax.Array
        Mesh, with frequencies in fftfreq order along ``axes``.
    axes : iterable
        Axes to mirror.

    Returns
    -------
    value : jax.Array
        Mesh, whose index i along each of ``axes`` holds the input index (n - i) % n.
    """
    for axis in axes:
        value = jnp.roll(jnp.flip(value, axis=axis), 1, axis=axis)
    return value


def _complex_to_natural(value, mattrs):
    """
    Return a complex mesh of ``mattrs`` in the natural layout, the inverse of :func:`_complex_from_natural`.

    Parameters
    ----------
    value : jax.Array
        Complex mesh, in the layout of the complex meshes of ``mattrs``.
    mattrs : MeshAttrs
        Mesh attributes.

    Returns
    -------
    value : jax.Array
        Complex mesh with axes (kx, ky, kz), sharded over the first ones. For a real field, it holds the modes 0 <= kz <= meshsize[-1] // 2 only.
    """
    if mattrs.complex_axis_order is not None:
        value = jnp.transpose(value, np.argsort(mattrs.complex_axis_order))
    if mattrs.is_real:  # the modes beyond are the padding of the pencil transform, or the conjugates stored by jaxdecomp
        value = value[..., :mattrs.meshsize[-1] // 2 + 1]
    sharding_mesh = mattrs.sharding_mesh
    if sharding_mesh.axis_names:
        value = jax.lax.with_sharding_constraint(value, jax.sharding.NamedSharding(sharding_mesh, P(*sharding_mesh.axis_names)))
    return value


def _complex_from_natural(value, mattrs):
    """
    Return a complex mesh in the layout of the complex meshes of ``mattrs``.

    Parameters
    ----------
    value : jax.Array
        Complex mesh with axes (kx, ky, kz). For a real field, it holds the modes 0 <= kz <= meshsize[-1] // 2 only.
    mattrs : MeshAttrs
        Mesh attributes.

    Returns
    -------
    value : jax.Array
        Complex mesh, with the axis order (:attr:`MeshAttrs.complex_axis_order`), size and sharding of the complex meshes of ``mattrs``.
    """
    if mattrs.is_hermitian:
        value = jnp.pad(value, [(0, 0)] * (value.ndim - 1) + [(0, mattrs.hermitian_size - value.shape[-1])])
    elif mattrs.is_real:
        # jaxdecomp stores all modes. The negative kz are the conjugates of the positive ones, at the opposite (kx, ky)
        size = mattrs.meshsize[-1]
        nnegative = (size - 1) // 2
        negative = _mirror_frequencies(value[..., 1:nnegative + 1][..., ::-1], axes=range(value.ndim - 1)).conj()
        value = jnp.concatenate([value, negative], axis=-1)
    axis_order = mattrs.complex_axis_order
    if axis_order is not None:
        value = jnp.transpose(value, axis_order)
    sharding_mesh = mattrs.sharding_mesh
    if sharding_mesh.axis_names:
        value = jax.lax.with_sharding_constraint(value, jax.sharding.NamedSharding(sharding_mesh, P(*sharding_mesh.axis_names)))
    return value


@jax.tree_util.register_pytree_node_class
@dataclass(init=False, frozen=True)
class RealMeshField(BaseMeshField):

    """A :class:`BaseMeshField` containing the values of a real (or complex) field."""

    @property
    def spacing(self):
        """Spacing between two mesh nodes."""
        return self.cellsize

    def coords(self, kind: str='position', sparse: bool | None=None):
        """
        Return mesh spatial coordinates.

        Parameters
        ----------
        kind : str, default='position'.
            Either 'index' (index on mesh) or 'position' (spatial coordinates).

        sparse : bool, default=None
            If ``None``, return a tuple of 1D-arrays.
            If ``True``, return a tuple of broadcastable arrays.
            If ``False``, return a tuple of broadcastable arrays of same shape, :attr:`shape`.

        Returns
        -------
        coords : tuple
        """
        return self.attrs.xcoords(kind=kind, sparse=sparse)

    def r2c(self):
        """FFT, from real to complex."""
        return ComplexMeshField(self.attrs.r2c(self.value), self.attrs)

    def resize(self, meshsize):
        """
        Resample this mesh on a mesh of size ``meshsize`` in the same box, by truncating or zero-padding its Fourier modes.

        Parameters
        ----------
        meshsize : int, array_like
            New mesh size.

        Returns
        -------
        mesh : RealMeshField
        """
        return self.r2c().resize(meshsize).c2r()

    def apply(self, fn: Callable, kind: str=Ellipsis, sparse: bool | None=False):
        """
        Apply input kernel ``fn`` to mesh.

        Parameters
        ----------
        fn : Callable
            Callable that takes the mesh value as input, and return a new mesh value.

        kind : str, default=Ellipsis
            To pass- mesh coordinates as an additional argument to ``fn``:
            - ``None``: no extra argument passed
            - 'index' or 'position': see :meth:`coords`
            - ``Ellipsis``: tries to find ``kind`` attribute attached ``fn``. If not present, falls back to ``None``.

        sparse : bool, default=False
            Used only if ``kind`` is not ``None``, see :meth:`coords`.

        Returns
        -------
        mesh : RealMeshField
        """
        args = [self.value]
        if kind is Ellipsis:
            kind = getattr(fn, 'kind', None)  # in case it is fn's attribute
        if kind is None:
            pass
        elif kind in ['index', 'position']:
            args.append(self.coords(kind=kind, sparse=sparse))
        else:
            raise ValueError('do not recognize kind = {}'.format(kind))
        value = fn(*args)
        assert value.shape == self.shape, f'kernel does not return correct shape: {value.shape} vs expected {self.shape}'
        return self.clone(value=value)

    def read(self, positions: jax.Array, resampler: str | Callable='cic', compensate: bool=False, interlacing: int=0, exchange: bool=False, **kwargs):
        """
        Read mesh, at input ``positions``.

        Parameters
        ----------
        positions : jax.Array
            Array of positions.

        resampler : str, Callable
            Resampler to read particule weights from mesh.
            One of ['ngp', 'cic', 'tsc', 'pcs'].

        compensate : bool, default=False
            If ``True``, applies compensation to the mesh before reading.

        interlacing : int, default=0
            If 0 or 1, no interlacing.
            If > 1, the mesh is shifted by ``i / interlacing`` cell along all axes (in Fourier space), for ``i`` from 0 to ``interlacing - 1``,
            read at the positions shifted by the same amount, and the values are averaged. This is what
            :meth:`ParticleField.paint` does with ``interlacing``, in reverse.

        backend : str, default='auto'
            Reading kernel, either 'jax', 'cuda' (for 3D meshes on the GPU) or 'auto' ('cuda' when available).
            Use 'jax' for forward-mode derivatives, or for derivatives of order > 1 with respect to the positions.

        Returns
        -------
        values : jax.Array
        """
        sharding_mesh = self.attrs.sharding_mesh
        with_sharding = bool(sharding_mesh.axis_names)
        inverse = None
        if isinstance(positions, ParticleField):
            positions = positions.positions
        if with_sharding and exchange:
            positions, exchange, inverse = exchange_particles(self.attrs, positions, return_inverse=True, return_type='jax')
        toret = _read(self, positions, resampler=resampler, compensate=compensate, interlacing=interlacing, **kwargs)
        #jread = jax.jit(_read, static_argnames=['resampler', 'compensate', 'halo_add'])
        #toret = jread(self, positions, resampler=resampler, compensate=compensate, **kwargs)
        if inverse is not None:
            toret = inverse(toret)
        return toret


# Avoid this as this accumulates in the GPU memory (jax.clear_caches() to clear the cache)
@partial(jax.jit, static_argnames=['resampler', 'compensate', 'interlacing', 'halo_add', 'backend'])
def _read(mesh, positions: jax.Array, resampler: str | Callable='cic', compensate: bool=False, interlacing: int=0, halo_add: int=0, backend: str='auto'):
    """WARNING: in case of multiprocessing, positions and weights are assumed to be exchanged!"""

    resampler = resamplers.get_resampler(resampler)
    interlacing = max(interlacing, 1)
    if isinstance(compensate, bool):
        if compensate:
            kernel_compensate = resampler.compensate
        else:
            kernel_compensate = None
    else:
        kernel_compensate = compensate

    # A mesh in Fourier space (ComplexMeshField.read) is transformed back only once compensated and, with interlacing, shifted
    if isinstance(mesh, RealMeshField) and (kernel_compensate is not None or interlacing > 1):
        mesh = mesh.r2c()
    if isinstance(mesh, ComplexMeshField):
        if kernel_compensate is not None:
            mesh = mesh.apply(kernel_compensate)
        if interlacing > 1:
            # As in _paint: the phase of the shifts is not defined on the Nyquist planes
            mesh = mesh.clone(value=jnp.where(_get_nyquist_mask(mesh.attrs), mesh.value, 0.))
        else:
            mesh = mesh.c2r()

    attrs = mesh.attrs
    sharding_mesh = attrs.sharding_mesh
    with_sharding = bool(sharding_mesh.axis_names)

    positions = (positions + attrs.boxsize / 2. - attrs.boxcenter) / attrs.cellsize
    out = jnp.zeros_like(positions, shape=positions.shape[:1], dtype=jnp.finfo(mesh.value.dtype).dtype)
    read_kwargs = dict(backend=backend) if resamplers._is_builtin(resampler) else {}  # a user resampler may not know the backend
    read_values = lambda value, positions, out: resampler.read(value, positions, out=out, **read_kwargs)

    #order = resampler.order
    #ishifts = np.arange(order) - (order - 1) // 2
    #from itertools import product
    #ishifts = np.array(list(product(ishifts, ishifts, ishifts)), dtype=int)

    if with_sharding:
        shard_shifts = jnp.array(_get_device_origin(attrs.meshsize, sharding_mesh=sharding_mesh))

        def s(positions, idevice):
            return positions - shard_shifts[idevice[0]]

        positions = shard_map(s, mesh=sharding_mesh, in_specs=(P(sharding_mesh.axis_names),) * 2, out_specs=P(sharding_mesh.axis_names))(positions, jnp.arange(sharding_mesh.devices.size))
        # The interlaced positions are shifted by less than one cell
        kw_sharding = dict(halo_size=halo_add + resampler.order + (interlacing > 1), sharding_mesh=sharding_mesh)
        read_block = shard_map(read_values, mesh=sharding_mesh, in_specs=(P(*sharding_mesh.axis_names), P(sharding_mesh.axis_names), P(sharding_mesh.axis_names)), out_specs=P(sharding_mesh.axis_names))  # check_rep=False otherwise error un jvp

        def read_values(value, positions, out):
            value, offset = pad_halo(value, **kw_sharding)
            #idx = jnp.round(positions[12]).astype(int)
            #idx = idx + jnp.array([44, 0, 0], dtype=int)
            #print('3', positions[12], jnp.round(positions[12]).astype(int), idx, [(tuple(ishift), float(value[tuple(idx + ishift)])) for ishift in ishifts])
            value = exchange_halo(value, **kw_sharding)
            return read_block(value, positions + offset, out)
    #else:
    #    idx = jnp.round(positions[8]).astype(int)
    #    print('0', positions[8], idx, [(tuple(ishift), float(value[tuple(idx + ishift)])) for ishift in ishifts])

    if interlacing <= 1:
        return read_values(mesh.value, positions, out)

    # The interlaced painting of _paint in reverse: the mesh is translated by each shift in Fourier space, read at the shifted positions,
    # and the values are averaged
    interlacing_shifts = jnp.astype(jnp.arange(interlacing) * 1. / interlacing, attrs.rdtype)

    @jax.checkpoint
    def read_with_interlacing(carry, shift):
        def kernel_shift(value, kvec):
            kvec = sum(kvec)
            return value * jnp.exp(-shift * 1j * kvec) / interlacing

        value = mesh.apply(kernel_shift, kind='circular', sparse=True).c2r().value
        return carry + read_values(value, positions + shift, out), shift

    return jax.lax.scan(read_with_interlacing, init=out, xs=interlacing_shifts)[0]


@jax.tree_util.register_pytree_node_class
@dataclass(init=False, frozen=True)
class ComplexMeshField(BaseMeshField):

    """A :class:`BaseMeshField` containing the values of a field in Fourier space."""

    @property
    def spacing(self):
        """Spacing between two mesh nodes."""
        return self.kfun

    @property
    def kfun(self):
        """Fundamental wavenumber."""
        return self.attrs.kfun

    @property
    def knyq(self):
        """Nyquist wavenumber."""
        return self.attrs.knyq

    def coords(self, kind: str='wavenumber', sparse: bool | None=None):
        r"""
        Return mesh Fourier coordinates.

        Parameters
        ----------
        kind : str, default='wavenumber'
            Either 'circular' (in :math:`(-\pi, \pi)`) or 'wavenumber' (in ``spacing`` units).

        sparse : bool, default=None
            If ``None``, return a tuple of 1D-arrays.
            If ``True``, return a tuple of broadcastable arrays.
            If ``False``, return a tuple of broadcastable arrays of same shape.

        Returns
        -------
        coords : tuple
        """
        return self.attrs.kcoords(kind=kind, sparse=sparse)

    def c2r(self):
        """FFT, from complex to real. Return :class:`RealMeshField`."""
        return RealMeshField(self.attrs.c2r(self.value), attrs=self.attrs)

    def save(self, fn, **kwargs):
        """
        Save mesh to file, see :func:`save`. The file holds the modes in the natural layout (kx, ky, kz), with 0 <= kz <= meshsize[-1] // 2
        for a real field, as :func:`numpy.fft.rfftn`. It does not depend on the FFT backend, nor on the devices the mesh is sharded over.
        """
        value = _complex_to_natural(self.value, self.attrs)
        save(fn, {'value': value}, attrs=self.attrs.__getstate__(), sharding_mesh=self.attrs.sharding_mesh, **kwargs)

    @classmethod
    @default_sharding_mesh
    def load(cls, fn, sharding_mesh=None, **kwargs):
        """Load mesh from file, see :func:`load`, in the layout of the complex meshes of the current device mesh."""
        state = load(fn, names={'value': P(*sharding_mesh.axis_names)}, sharding_mesh=sharding_mesh, **kwargs)
        attrs = MeshAttrs.from_state(state['attrs'])
        shape = tuple(attrs.meshsize)
        if attrs.is_real:
            shape = shape[:-1] + (shape[-1] // 2 + 1,)
        if state['value'].shape != shape:
            raise ValueError(f'{fn} holds a complex mesh of shape {state["value"].shape}, not {shape}: it was saved before 2026-12-15, in the layout of its devices')
        with sharding_mesh:
            return cls(_complex_from_natural(state['value'], attrs), attrs=attrs)

    def resize(self, meshsize):
        """
        Resample this mesh on a mesh of size ``meshsize`` in the same box, by truncating or zero-padding its Fourier modes.
        The modes common to both meshes keep their values, up to the normalization of ``r2c``. The Nyquist modes are treated as in
        :func:`scipy.signal.resample`, so that shrinking, growing back and shrinking again gives the first shrunk mesh.

        Parameters
        ----------
        meshsize : int, array_like
            New mesh size.

        Returns
        -------
        mesh : ComplexMeshField
        """
        attrs = self.attrs
        meshsize = staticarray.fill(meshsize, attrs.ndim, dtype='i4')
        if np.all(meshsize == attrs.meshsize):
            return self
        ndim = attrs.ndim
        value = _complex_to_natural(self.value, attrs)
        for axis, (new, old) in enumerate(zip(meshsize, attrs.meshsize)):
            if new == old: continue
            if attrs.is_real and axis == ndim - 1:
                # The kz axis holds 0 ... n // 2. The opposite kz are the conjugates of these modes at the opposite (kx, ky)
                keep = min(new, old) // 2 + 1
                value = jax.lax.slice_in_dim(value, 0, keep, axis=axis)
                nyquist = value[..., keep - 1:]
                if new < old and new % 2 == 0:  # the new Nyquist plane also receives the mode -n / 2, which is its alias
                    value = value.at[..., keep - 1:].set(nyquist + _mirror_frequencies(nyquist, axes=range(ndim - 1)).conj())
                if new > old:
                    if old % 2 == 0:  # the old Nyquist plane is split equally between +n / 2 and -n / 2
                        value = value.at[..., keep - 1:].set(nyquist / 2)
                    value = jnp.pad(value, [(0, 0)] * (ndim - 1) + [(0, new // 2 + 1 - keep)])
            else:
                # In fftfreq order, the (n + 1) // 2 frequencies >= 0 come first, and the n // 2 negative ones last
                nlow, nhigh = min((new + 1) // 2, (old + 1) // 2), min(new // 2, old // 2)
                low, high = jax.lax.slice_in_dim(value, 0, nlow, axis=axis), jax.lax.slice_in_dim(value, old - nhigh, old, axis=axis)
                shape = list(value.shape)
                shape[axis] = new - nlow - nhigh
                middle = jnp.zeros(shape, dtype=value.dtype)
                first = [slice(None)] * ndim
                first[axis] = slice(0, 1)
                first = tuple(first)
                if new < old and new % 2 == 0:  # the new Nyquist mode -new / 2, first of high, also receives +new / 2
                    high = high.at[first].add(jax.lax.slice_in_dim(value, new // 2, new // 2 + 1, axis=axis))
                if new > old and old % 2 == 0:  # the old Nyquist mode -old / 2, first of high, is split with +old / 2, first of middle
                    high = high.at[first].multiply(0.5)
                    middle = middle.at[first].set(high[first])
                value = jnp.concatenate([low, middle, high], axis=axis)
        new_attrs = attrs.clone(meshsize=meshsize)
        # r2c is unnormalized: the amplitudes scale with the number of cells. Cast, or the float64 ratio would promote a float32 mesh
        value = value * np.asarray(np.prod(meshsize) / np.prod(attrs.meshsize), dtype=attrs.rdtype)
        return ComplexMeshField(_complex_from_natural(value, new_attrs), attrs=new_attrs)

    def apply(self, fn, sparse=False, kind=Ellipsis):
        """
        Apply input kernel ``fn`` to mesh.

        Parameters
        ----------
        fn : Callable
            Callable that takes the mesh value as input, and return a new mesh value.

        kind : str, default=Ellipsis
            To pass- mesh coordinates as an additional argument to ``fn``:
            - ``None``: no extra argument passed
            - 'wavenumber' or 'circular': see :meth:`coords`
            - ``Ellipsis``: tries to find ``kind`` attribute attached ``fn``. If not present, falls back to ``None``.

        sparse : bool, default=False
            Used only if ``kind`` is not ``None``, see :meth:`coords`.

        Returns
        -------
        mesh : ComplexMeshField
        """
        args = [self.value]
        if kind is Ellipsis:
            kind = getattr(fn, 'kind', None)  # in case it is fn's attribute
        if kind is None:
            pass
        elif kind in ['circular', 'wavenumber']:
            args.append(self.coords(kind=kind, sparse=sparse))
        else:
            raise ValueError('do not recognize kind = {}'.format(kind))
        value = fn(*args)
        assert value.shape == self.shape, f'kernel does not return correct shape: {value.shape} vs expected {self.shape}'
        return self.clone(value=value)

    def read(self, positions: jax.Array, resampler: str | Callable='cic', compensate: bool=False, interlacing: int=0, exchange: bool=False, **kwargs):
        """
        Read the field, in configuration space, at input ``positions``, see :meth:`RealMeshField.read` for the parameters.
        The compensation and the shifts of the interlaced grids are applied before the field is transformed back,
        which saves the transform to Fourier space that :meth:`RealMeshField.read` needs for them.
        """
        return RealMeshField.read(self, positions, resampler=resampler, compensate=compensate, interlacing=interlacing, exchange=exchange, **kwargs)


def _get_extent(*positions, mpicomm=None):
    """Return minimum physical extent (min, max) corresponding to input positions."""
    if not positions:
        raise ValueError('positions must be provided if boxsize and boxcenter are not specified, or check is True')
    # numpy arrays are process-local, so jnp reductions would give each process its own extent (and its own mesh): reduce over MPI
    with_mpi = isinstance(positions[0], np.ndarray) and jax.process_count() > 1
    # Find bounding coordinates
    nonempty_positions = [pos for pos in positions if pos.size]
    if not with_mpi:
        if nonempty_positions:
            pos_min = jnp.array([jnp.min(p, axis=0) for p in nonempty_positions]).min(axis=0)
            pos_max = jnp.array([jnp.max(p, axis=0) for p in nonempty_positions]).max(axis=0)
        else:
            raise ValueError('<= 1 particles found; cannot infer boxsize')
    else:
        pos_min, pos_max = None, None
        if nonempty_positions:
            # One column at a time: numpy reduces an (N, 3) array along axis 0 ~8x slower than its columns
            pos_min = np.array([[p[..., axis].min() for axis in range(p.shape[-1])] for p in nonempty_positions]).min(axis=0)
            pos_max = np.array([[p[..., axis].max() for axis in range(p.shape[-1])] for p in nonempty_positions]).max(axis=0)
        if mpicomm is None: mpicomm = get_mpicomm()
        pos_min, pos_max = mpicomm.allgather(pos_min), mpicomm.allgather(pos_max)
        pos_min, pos_max = [p for p in pos_min if p is not None], [p for p in pos_max if p is not None]
        if not pos_min or not pos_max:
            raise ValueError('<= 1 particles found; cannot infer boxsize')
        pos_min, pos_max = np.min(pos_min, axis=0), np.max(pos_max, axis=0)
    return pos_min, pos_max


@lru_cache(maxsize=32, typed=False)
def next_fft_size(n, primes=(2, 3, 5, 7), divisors=()):
    """
    Return the smallest integer m >= n such that:
      - m has only prime factors in `primes`
      - m is divisible by all `divisors`
    """
    n = int(n)
    primes = tuple(p for p in primes if p > 1)
    divisors = tuple(int(d) for d in divisors if d > 1)

    def lcm(a, b):
        return abs(a * b) // math.gcd(a, b)

    def lcm_many(nums):
        out = 1
        for n in nums:
            out = lcm(out, int(n))
        return out

    D = lcm_many(divisors) if divisors else 1

    # Start from the smallest multiple of D >= n
    k = (n + D - 1) // D
    m = k * D

    if not primes:
        return m

    while True:
        x = m
        for p in primes:
            while x % p == 0:
                x //= p
        if x == 1:
            return m
        m += D


def next_fft_shape(shape, primes=(2, 3, 5, 7)):
    """Return the smallest FFT-friendly shape >= input shape (component-wise)."""
    return tuple(next_fft_size(n, primes) for n in shape)


@default_sharding_mesh
def get_mesh_attrs(*positions: np.ndarray, meshsize: np.ndarray | int=None,
                   boxsize: np.ndarray | float=None, boxcenter: np.ndarray | float=None,
                   cellsize: np.ndarray | float=None, boxpad: np.ndarray | float=2.,
                   check: bool=False, approximate: bool=False, dtype=None, primes=None, divisors=None,
                   sharding_mesh=None, mpicomm=None, **kwargs):
    """
    Compute enclosing box.
    Differentiable if ``meshsize`` is provided.

    Parameters
    ----------
    positions : (list of) (N, 3) arrays, default=None
        If ``boxsize`` and / or ``boxcenter`` is ``None``, use this (list of) position arrays
        to determine ``boxsize`` and / or ``boxcenter``.
    meshsize : array, int, default=None
        Mesh size, i.e. number of mesh nodes along each axis.
        If not provided, see ``value``.
    boxsize : float, default=None
        Physical size of the box.
        If not provided, see ``positions``.
    boxcenter : array, float, default=None
        Box center.
        If not provided, see ``positions``.
    cellsize : array, float, default=None
        Physical size of mesh cells.
        If not ``None``, ``boxsize`` is ``None`` and mesh size ``meshsize`` is not ``None``, used to set ``boxsize`` to ``meshsize * cellsize``.
        If ``meshsize`` is ``None``, it is set to (the nearest integer(s) to) ``boxsize / cellsize`` if ``boxsize`` is provided,
        else to the nearest even integer to ``boxsize / cellsize``, and ``boxsize`` is then reset to ``meshsize * cellsize``.
    boxpad : float, default=2.
        When ``boxsize`` is determined from ``positions``, take ``boxpad`` times the smallest box enclosing ``positions`` as ``boxsize``.
    check : bool, default=False
        If ``True``, and input ``positions`` (if provided) are not contained in the box, raise a :class:`ValueError`.
    mpicomm : MPI communicator, default=None
        MPI communicator, used to reduce the extent of input ``positions`` over all processes,
        if the MPI backend is used. Defaults to ``MPI.COMM_WORLD``.
    primes : tuple, default=None
        For more efficient FFTs, tuple of prime numbers to construct ``meshsize``.
        Typically: (2, 3, 5, 7).
    divisors : tuple, default=None
        Tuple of divisors of ``meshsize``. One can provide a list of such divisors, for each dimension.

    Returns
    -------
    attrs : dictionary, with:
        - boxsize : array, physical size of the box
        - boxcenter : array, box center
        - meshsize : array, shape of mesh.
    """
    # First determine ndim and dtype
    ndim = 3
    if positions:
        if dtype is None:
            dtype = positions[0].dtype
        if ndim is None:
            ndim = positions[0].shape[-1]

    rdtype = jnp.zeros((), dtype=dtype).real.dtype

    if cellsize is not None and meshsize is not None:
        if boxsize is not None:
            raise ValueError('cannot specify boxsize, cellsize and meshsize simultaneously')
        meshsize = _np_array_fill(meshsize, ndim, dtype='i4')
        cellsize = _np_array_fill(cellsize, ndim, dtype=rdtype)
        boxsize = meshsize * cellsize

    if boxsize is None or boxcenter is None or (positions and check):
        if not positions:
            raise ValueError('positions must be provided if boxsize and boxcenter are not specified, or check is True')
        # Find bounding coordinates
        pos_min, pos_max = _get_extent(*positions, mpicomm=mpicomm)
        delta = jnp.abs(pos_max - pos_min)
        if boxcenter is None: boxcenter = 0.5 * (pos_min + pos_max)
        if boxsize is None:
            if cellsize is not None and meshsize is not None:
                boxsize = meshsize * cellsize
            else:
                boxsize = delta.max() * boxpad
        if check and (boxsize < delta).any():
            raise ValueError('boxsize {} too small to contain all data (max {})'.format(boxsize, delta))

    boxsize = _jnp_array_fill(boxsize, ndim, dtype=rdtype)
    toret = dict()
    if meshsize is None:
        if cellsize is not None:
            cellsize = _np_array_fill(cellsize, ndim, dtype=rdtype)
            meshsize = np.ceil(boxsize / cellsize).astype('i4')
            if primes is None: primes = tuple()
            if divisors is None: divisors = tuple()
            if not divisors or np.ndim(divisors[0]) == 0: divisors = [divisors] * ndim
            assert len(divisors) == ndim, 'provide a list of divisors tuples, one for each dimension'
            divisors = [tuple(divs) for divs in divisors]
            sdivisors = [tuple()] * ndim
            if sharding_mesh.axis_names:
                same = np.all(meshsize == meshsize[0])
                if same:
                    sdivisors = [tuple(sharding_mesh.devices.shape)] * ndim  # add all divisors
                else:
                    shape_devices = sharding_mesh.devices.shape + (1,) * (ndim - sharding_mesh.devices.ndim)
                    sdivisors = [(s,) for s in shape_devices]
            divisors = [divs + sdivs for divs, sdivs in zip(divisors, sdivisors)]
            meshsize = np.array([next_fft_size(msize, primes=primes, divisors=divs) for msize, divs in zip(meshsize, divisors)])
            toret['meshsize'] = meshsize
            toret['boxsize'] = meshsize * cellsize  # enforce exact cellsize
            if not positions and not bool(approximate):
                if not np.allclose(toret['boxsize'], boxsize):
                    raise ValueError(f"cannot enforce cellsize = {cellsize} with meshsize = {meshsize}, as it would lead to boxsize = {toret['boxsize']} != input boxsize = {boxsize}")
        else:
            raise ValueError('meshsize (or cellsize) must be specified')
    else:
        meshsize = _np_array_fill(meshsize, ndim, dtype='i4')
        toret['meshsize'] = meshsize
    boxcenter = _jnp_array_fill(boxcenter, ndim, dtype=rdtype)
    toret = dict(boxsize=boxsize, boxcenter=boxcenter) | toret
    return MeshAttrs(**toret, dtype=dtype, **kwargs)


@default_sharding_mesh
@partial(jax.jit, static_argnames=['axis', 'sharding_mesh'])
def _local_concatenate(arrays, axis=0, sharding_mesh: jax.sharding.Mesh=None):

    def f(arrays):
        return jnp.concatenate(arrays, axis=axis)

    if sharding_mesh.axis_names:
        f = shard_map(f, mesh=sharding_mesh, in_specs=P(sharding_mesh.axis_names), out_specs=P(sharding_mesh.axis_names))

    return f(arrays)


# Note: I couldn't make it work properly with jax dataclass registration as tree_unflatten would pass all fields to __init__, which I don't want
@jax.tree_util.register_pytree_node_class
@dataclass(init=False, frozen=True)
class ParticleField(object):
    """
    Representation of a field as a collection of particles and associated weights.

    This class is used to represent a set of particles (e.g., galaxies, simulation particles, or random points)
    with positions and weights, and provides utilities for distributed computation and painting to mesh grids.

    Warning
    -------
    When particles are exchanged (`exchange=True`), positions (and weights) array may be reordered and resized such that their shards are of the same size (per JAX design). To resize positions and weights, positions are filled with random positions, and weights by 0. The attribute :attr:`size` includes these particles.
    Therefore, whenever particles are exchanged, please use the column :attr:`weights` (even if no input weights were given / all input weights were 1). To exchange particles they must sit within the box extent.
    Also *never ever* apply periodic wrapping to sharded positions, as they will not match their spatial shard anymore. Periodic wrapping is already enforced in the :meth:`paint` operation anyway.
    If you really have to do periodic wrapping, then you have to re-exchange particles, ``particles.exchange``.

    Parameters
    ----------
    positions : jax.Array
        Array of particle positions, shape (N, ndim).
        Important: in case of parallel computation, assumed scattered (sharded) over the different processes.
    weights : jax.Array, optional
        Array of particle weights, shape (N,). If None, defaults to 1 for all particles.
        Important: in case of parallel computation, assumed scattered (sharded) over the different processes.
    attrs : MeshAttrs or dict, optional
        Mesh attributes.
    extra : dict, optional
        Dictionary of extra name: value. Each value should be a jax.Array of shape (N, ...).
    exchange : bool, default=False
        If ``True``, perform particle exchange for distributed computation.
    backend : {'auto', 'jax', 'mpi'}, default='auto'
        Backend of the particle exchange, see :func:`exchange_particles`.
    **kwargs : keyword arguments
        If the MPI backend is used in the particle exchange, the MPI communicator ``mpicomm``.

    Attributes
    ----------
    positions : jax.Array
        Particle positions.
    weights : jax.Array
        Particle weights.
    attrs : MeshAttrs
        Mesh attributes.
    extra : dict
        Dictionary of extra fields attached to the instance.

    Examples
    --------
    >>> p1 = ParticleField(positions, weights, attrs, exchange=True)
    >>> p2 = ParticleField(other_positions, other_weights, attrs, exchange=True)
    >>> p_sum = p1 + p2
    >>> mesh = p_sum.paint(resampler='cic')
    """
    positions: jax.Array = field(repr=False)
    weights: jax.Array = field(repr=False)
    extra: dict = field(repr=False)
    attrs: MeshAttrs | None = field(init=False, repr=False)
    # Not fields: particles that were not exchanged here (loaded, or rebuilt by a jax transformation) have none
    exchange_direct = None
    exchange_inverse = None

    def __init__(
        self,
        positions: jax.Array,
        weights: jax.Array | None = None,
        attrs=None,
        extra: dict | None = None,
        exchange=False,
        backend="auto",
        **kwargs,
    ):
        if attrs is None: attrs = kwargs.pop('mattrs', None)
        if attrs is None: raise ValueError('attrs must be provided')
        if not isinstance(attrs, MeshAttrs):
            attrs = MeshAttrs(**attrs)
        sharding_mesh = attrs.sharding_mesh
        with_sharding = bool(sharding_mesh.axis_names)
        if with_sharding:
            backend, kwargs = _get_distributed_backend(backend=backend, **kwargs)
        positions = jnp.asarray(positions)
        if weights is None:
            # do not pass shape, as sharding is lost
            # do not take positions[..., 0], as int64 => int32 cast if not jax_enable_x64 (jax 0.9.0)
            weights = jnp.ones_like(jnp.unstack(positions, axis=-1)[0])
        else:
            weights = jnp.asarray(weights)
        extra = extra or {}
        extra = {k: jnp.asarray(v) for k, v in extra.items()}

        exchange_direct, exchange_inverse = None, None
        if with_sharding and exchange:
            positions, exchange_direct, *_exchange_inverse = exchange_particles(attrs, positions, return_type='jax', backend=backend, **kwargs)
            weights = exchange_direct(weights)
            extra = {k: exchange_direct(v) for k, v in extra.items()}
            if _exchange_inverse:
                exchange_inverse = _exchange_inverse[0]

        self.__dict__.update(
            positions=positions,
            weights=weights,
            exchange_inverse=exchange_inverse,
            exchange_direct=exchange_direct,
            attrs=attrs,
            extra=extra,
        )

    def __repr__(self):
        return f"{self.__class__.__name__}(size={self.size}, extra={list(self.extra)})"

    def clone(self, **kwargs):
        """Create a new instance, updating some attributes."""
        keep = {}
        if not kwargs.get('exchange', True) and 'positions' not in kwargs:
            keep.update(exchange_inverse=self.exchange_inverse, exchange_direct=self.exchange_direct)
        state = asdict(self) | kwargs
        new = self.__class__(**state)
        new.__dict__.update(keep)  # add back exchange functions if not changed
        return new

    def exchange(self, **kwargs):
        return self.clone(exchange=True, **kwargs)

    def tree_flatten(self):
        base_values = tuple(getattr(self, name) for name in ['positions', 'weights', 'attrs'])
        extra_values = tuple(self.extra.values())
        return base_values + extra_values, {'extra_names': list(self.extra.keys())}

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        new = cls.__new__(cls)
        extra_names = aux_data['extra_names']
        new.__dict__.update({name: value for name, value in zip(['positions', 'weights', 'attrs'], children)})
        new.__dict__.update(extra={name: value for name, value in zip(extra_names, children[3:])})
        return new

    def __getitem__(self, name):
        """Array-like slicing."""
        return self.clone(positions=self.positions[name], weights=self.weights[name],
                          extra={key: value[name] for key, value in self.extra.items()})

    @property
    def size(self):
        # the number of particles, whatever leading axes the positions carry
        return int(np.prod(self.positions.shape[:-1]))

    def sum(self, *args, **kwargs):
        """Sum of :attr:`weights`."""
        return self.weights.sum(*args, **kwargs)

    @classmethod
    def concatenate(cls, others, weights=None, local=True, extra_weights=None, **kwargs):
        """Sum multiple :class:`ParticleField`, with input weights."""
        if weights is None:
            weights = [1] * len(others)
        else:
            assert len(weights) == len(others)
        extra_names = [name for name in others[0].extra if all(name in other.extra for other in others[1:])]
        names = ['positions', 'weights']
        gather = {name: [] for name in names}
        extra_gather = {name: [] for name in extra_names}
        extra_weights = extra_weights or {}
        if not isinstance(extra_weights, dict):
            # Assume same weights for all extra fields
            extra_weights = {name: extra_weights for name in extra_names}
        for other, factor in zip(others, weights):
            if not isinstance(other, ParticleField):
                raise RuntimeError("Type of `other` not understood.")
            gather['positions'].append(other.positions)
            gather['weights'].append(factor * other.weights)
            for name in extra_names:
                if name in extra_weights:
                    extra_gather[name].append(extra_weights[name] * other.extra[name])
                else:
                    extra_gather[name].append(other.extra[name])

        def _concatenate(gather):
            for name, value in gather.items():
                if local: value = _local_concatenate(value, axis=0)
                else: value = jnp.concatenate(value, axis=0)
                gather[name] = value
            return gather

        gather = _concatenate(gather)
        extra_gather = _concatenate(extra_gather)
        return cls(positions=gather['positions'], weights=gather['weights'], attrs=others[0].attrs, extra=extra_gather, **kwargs)

    def __add__(self, other):
        if isinstance(other, ParticleField):
            return self.concatenate([self, other], [1, 1])
        else:
            raise RuntimeError(f"Type of `other` {type(other)} not understood.")

    def __sub__(self, other):
        if isinstance(other, ParticleField):
            return self.concatenate([self, other], [1, -1])
        else:
            raise RuntimeError(f"Type of `other` {type(other)} not understood.")

    def __mul__(self, other):
        return self.concatenate([self], [other])

    def __rmul__(self, other):
        return self.concatenate([self], [other])

    def __truediv__(self, other):
        return self.concatenate([self], [1. / other])

    def __rtruediv__(self, other):
        return self.concatenate([self], [1. / other])

    def paint(self, resampler: str | Callable='cic', interlacing: int=0,
              compensate: bool=False, out: str='real', dtype=None, **kwargs):
        r"""
        Paint particles to mesh.

        Parameters
        ----------
        resampler : str, Callable
            Resampler to paint particule weights from mesh.
            One of ['ngp', 'cic', 'tsc', 'pcs'].
        interlacing : int, default=0
            If 0 or 1, no interlacing correction.
            If > 1, order of interlacing correction.
            Typically, 3 gives reliable power spectrum estimation up to :math:`k \sim k_\mathrm{nyq}`.
        compensate : bool, default=False
            If ``True``, applies compensation to the mesh after painting.
        dtype : default=None
            Mesh array type.
        out : str, default='real'
            If 'real', return a :class:`RealMeshField`, else :class:`ComplexMeshField`
            or :class:`ComplexMeshField` if ``dtype`` is complex.
        backend : str, default='auto'
            Painting kernel, either 'jax', 'cuda' (for 3D meshes on the GPU) or 'auto' ('cuda' when available).
            Use 'jax' for forward-mode derivatives, or for derivatives of order > 1 with respect to the positions.

        Returns
        -------
        mesh : Output mesh.
        """
        attrs = self.attrs
        if dtype is not None: attrs = attrs.clone(dtype=dtype)
        positions, weights = self.positions, self.weights
        #import time
        #t0 = time.time()
        #t1 = time.time()
        # jit is fast enough that it is not worth padding to fixed size
        #size = 2**22
        #positions = jnp.pad(positions, pad_width=((0, size - positions.shape[0]), (0, 0)))
        #weights = jnp.pad(weights,  pad_width=((0, size - weights.shape[0]),))
        return _paint(attrs, positions, weights, resampler=resampler, interlacing=interlacing, compensate=compensate, out=out, **kwargs)
        #jpaint = jax.jit(_paint, static_argnames=['resampler',  'interlacing', 'compensate', 'out', 'halo_add'])
        #return jpaint(attrs, positions, weights, resampler=resampler, interlacing=interlacing, compensate=compensate, out=out, **kwargs)
        #jax.block_until_ready(toret)
        #print(f'exchange {t1 - t0:.2f} painting {time.time() - t1:.2f}', positions.shape[0] / size, _paint._cache_size())

    def save(self, fn, **kwargs):
        """Save particles to file, see :func:`save`, the particles of each device one after the other."""
        state = {name: getattr(self, name) for name in ['positions', 'weights']}
        for name in self.extra:
            if name in state:
                raise ValueError(f'extra field name {name} conflicts with reserved field names')
            state[name] = self.extra[name]
        attrs = self.attrs.__getstate__()
        if self.extra:
            attrs['extra'] = list(self.extra)
        sharding_mesh = self.attrs.sharding_mesh
        attrs['devices'] = sharding_mesh.devices.shape if sharding_mesh.axis_names else (1, 1)
        save(fn, state, attrs=attrs, sharding_mesh=sharding_mesh, **kwargs)

    @classmethod
    @default_sharding_mesh
    def load(cls, fn, exchange=True, sharding_mesh=None, **kwargs):
        """
        Load particles from file, see :func:`load`, sharded over the current device mesh.

        Parameters
        ----------
        fn : str, Path
            Input file.
        exchange : bool, default=True
            If ``True``, and the particles were saved from another device grid, send them to the devices that own their region, as required by
            :meth:`paint`. Their order then changes, and their number too, with particles of zero weight.
            From the same device grid, the particles are on the devices they were saved from, in the same order.
        **kwargs : dict
            Arguments for :func:`load`.

        Returns
        -------
        particles : ParticleField
        """
        kwargs.update(sharding_mesh=sharding_mesh)
        attrs = load(fn, names=[], **kwargs)['attrs']
        extra_names = list(attrs.pop('extra', []))
        devices = tuple(attrs.pop('devices', ()))
        exchange = exchange and bool(sharding_mesh.axis_names) and devices != sharding_mesh.devices.shape
        # Before an exchange, each process reads its share of the particles, whose number may not be a multiple of that of the devices
        spec = None if exchange else P(sharding_mesh.axis_names)
        state = load(fn, names={name: spec for name in ['positions', 'weights'] + extra_names}, **kwargs)
        with sharding_mesh:
            return cls(state['positions'], weights=state['weights'], extra={name: state[name] for name in extra_names},
                       attrs=MeshAttrs.from_state(attrs), exchange=exchange)


@partial(jax.jit, static_argnames=['resampler',  'interlacing', 'compensate', 'out', 'halo_add', 'backend'])
def _paint(attrs, positions, weights=None, resampler: str | Callable='cic', interlacing: int=0, compensate: bool=False, out: str='real', halo_add: int=0, backend: str='auto'):
    """WARNING: in case of multiprocessing, positions and weights are assumed to be exchanged!"""

    resampler = resamplers.get_resampler(resampler)
    interlacing = max(interlacing, 1)
    interlacing_shifts = jnp.astype(jnp.arange(interlacing) * 1. / interlacing, attrs.rdtype)

    sharding_mesh = attrs.sharding_mesh
    with_sharding = bool(sharding_mesh.axis_names)

    positions = (positions + attrs.boxsize / 2. - attrs.boxcenter) / attrs.cellsize
    #mask = jnp.where(weights == 0., jnp.nan, 1.)[..., None]
    #print(jnp.nanmin(positions * mask, axis=0), jnp.nanmax(positions * mask, axis=0), attrs.boxsize, attrs.boxcenter, attrs.meshsize)

    if isinstance(compensate, bool):
        if compensate:
            kernel_compensate = resampler.compensate
        else:
            kernel_compensate = None
    else:
        kernel_compensate = compensate

    _paint = partial(resampler.paint, backend=backend) if resamplers._is_builtin(resampler) else resampler.paint  # a user resampler may not know the backend
    if with_sharding:
        shard_shifts = jnp.array(_get_device_origin(attrs.meshsize, sharding_mesh=sharding_mesh))

        def s(positions, idevice):
            return positions - shard_shifts[idevice[0]]

        positions = shard_map(s, mesh=sharding_mesh, in_specs=(P(sharding_mesh.axis_names),) * 2, out_specs=P(sharding_mesh.axis_names))(positions, jnp.arange(sharding_mesh.devices.size))

        _paint = shard_map(_paint, mesh=sharding_mesh, in_specs=(P(*sharding_mesh.axis_names), P(sharding_mesh.axis_names), P(sharding_mesh.axis_names)), out_specs=P(*sharding_mesh.axis_names))  # check_rep=False otherwise error in jvp

    def paint(positions, weights=None):
        mesh = attrs.create(kind='real', fill=0.)
        value = mesh.value
        w = None
        if weights is not None:
            w = weights.astype(value.dtype)
        if with_sharding:
            kw_sharding = dict(halo_size=halo_add + resampler.order + interlacing, sharding_mesh=sharding_mesh)
            #print(value.shape)
            value, offset = pad_halo(value, **kw_sharding)
            positions = positions + offset
            #print(positions.min(axis=0), positions.max(axis=0), value.shape)
            value = _paint(value, positions, w)
            value = unpad_halo(value, **kw_sharding)
            #print('unpadded', value.shape)
        else:
            value = _paint(value, positions, w)
        return mesh.clone(value=value)

    if interlacing <= 1:
        toret = paint(positions, weights)
        if kernel_compensate is not None:
            toret = toret.r2c().apply(kernel_compensate)
            if out == 'real': toret = toret.c2r()
        elif out != 'real': toret = toret.r2c()
    else:
        @jax.checkpoint
        def paint_with_interlacing(carry, shift):
            def kernel_shift(value, kvec):
                kvec = sum(kvec)
                return value * jnp.exp(shift * 1j * kvec) / interlacing

            carry += paint(positions + shift, weights).r2c().apply(kernel_shift, kind='circular', sparse=True)
            return carry, shift

        toret = jax.lax.scan(paint_with_interlacing, init=attrs.create(kind='complex', fill=0.), xs=interlacing_shifts)[0]
        # The phase of the shifts is not defined on the Nyquist planes (+-k_nyq), and interlacing cannot cancel aliasing there: with
        # attrs.nyquist == 'zero', they are zeroed, so that the painted mesh is the same whatever the layout of the modes
        toret = toret.clone(value=jnp.where(_get_nyquist_mask(attrs), toret.value, 0.))
        #toret = attrs.create(kind='complex', fill=0.)
        #for shift in interlacing_shifts: toret, _ = paint_with_interlacing(toret, shift)
        if kernel_compensate is not None:
            toret = toret.apply(kernel_compensate)
        if out == 'real': toret = toret.c2r()

    return toret


def _set_property(base, name: str):
    setattr(base, name, property(lambda self: getattr(self.attrs, name)))


for name in [field.name for field in fields(MeshAttrs)] + ['cellsize']:
    _set_property(ParticleField, name)


# For functional programming interface

def c2r(mesh: ComplexMeshField) -> RealMeshField:
    return mesh.c2r()


def r2c(mesh: RealMeshField) -> ComplexMeshField:
    return mesh.r2c()


def apply(mesh: RealMeshField | ComplexMeshField,
          fn: Callable, sparse=False, **kwargs) -> RealMeshField | ComplexMeshField:
    return mesh.apply(fn, sparse=sparse, **kwargs)


def iter_gradient(mesh: ComplexMeshField, kernel: Callable=kernels.gradient):
    r"""
    Yield the components of the gradient in configuration space, one after the other, as ``mesh.apply(kernel(axis), sparse=True).c2r()``.

    With the pencil transform (:attr:`MeshAttrs.is_pencil`), the y and z components share the transform along x, with its all-to-all:
    their kernels do not depend on :math:`k_{x}`, and are applied after it.

    Parameters
    ----------
    mesh : ComplexMeshField
        Field in Fourier space.
    kernel : callable, default=kernels.gradient
        ``kernel(axis)`` returns the kernel to pass to :meth:`ComplexMeshField.apply` for the component along ``axis``,
        which depends on the wavenumber along this axis only.

    Yields
    ------
    mesh : RealMeshField
    """
    attrs = mesh.attrs
    if not attrs.is_pencil:
        for axis in range(attrs.ndim):
            yield mesh.apply(kernel(axis), sparse=True).c2r()
        return
    # Under jit, without the barrier, XLA computes the y and z spectra before transforming x, which holds one more mesh
    component, value = jax.lax.optimization_barrier((mesh.apply(kernel(0), sparse=True).c2r().value, mesh.value))
    yield RealMeshField(component, attrs=attrs)
    del component
    hermitian_size = attrs.hermitian_size if attrs.is_hermitian else None
    inverse = partial(_pencil_fft3, meshsize=attrs.meshsize, hermitian_size=hermitian_size, inverse=True, sharding_mesh=attrs.sharding_mesh)
    value = inverse(value, axes=(0,))  # (x, kz, ky)
    for axis in [1, 2]:
        fn = kernel(axis)
        spacing = {'circular': 2. * np.pi / attrs.meshsize, 'wavenumber': attrs.kfun}[fn.kind]
        kvec = fftfreq(attrs.meshsize, sparse=True, hermitian=hermitian_size or False, spacing=spacing, axis_order=(0, 2, 1),
                       sharding_mesh=attrs.sharding_mesh, dtype=attrs.rdtype)
        yield RealMeshField(inverse(fn(value, (None,) + kvec[1:]), axes=(1, 2)), attrs=attrs)


def read(mesh: RealMeshField, positions: jax.Array, *args, **kwargs) -> jax.Array:
    return mesh.read(positions, *args, **kwargs)


def paint(mesh: ParticleField, *args, **kwargs) -> RealMeshField | ComplexMeshField:
    return mesh.paint(*args, **kwargs)



def _is_same_spacing(mattrs, kind='complex'):
    """
    Whether the spacing of the wavevectors ('complex': the box size) or separations ('real': the cell size) is the same along all axes,
    so that their norm depends only on the integer i^2 + j^2 + k^2.
    """
    spacing = np.asarray(mattrs.kfun if kind == 'complex' else mattrs.cellsize)
    return np.allclose(spacing, spacing[0], rtol=1e-12, atol=0.)


@default_sharding_mesh
def _find_unique_edges(xvec, x0, xmin=0., xmax=np.inf, sharding_mesh=None):
    """Edges around each distinct norm of the vectors ``xvec`` (spacing ``x0``) between ``xmin`` and ``xmax``."""
    x2 = sum(xx**2 for xx in xvec).ravel()

    def get_x(x2):
        x2 = x2[(x2 >= xmin**2) & (x2 <= xmax**2)]
        _, index = jnp.unique(np.int64(x2 / (0.5 * x0)**2 + 0.5), return_index=True)
        return x2[index]

    if sharding_mesh.axis_names:
        x2 = np.concatenate([_.data for _ in x2.addressable_shards], axis=0)
        x2 = get_x(x2)
        x2 = make_array_from_process_local_data(x2, pad=-1, sharding_mesh=sharding_mesh)
        x2 = jax.jit(_identity_fn, out_shardings=jax.sharding.NamedSharding(sharding_mesh, spec=P(None)))(x2)
        x2 = x2[x2 > -1]
        x2 = get_x(x2)
    else:
        x2 = get_x(x2)
    x = jnp.sqrt(x2)
    tmp = (x[:-1] + x[1:]) / 2.
    edges = jnp.insert(tmp, jnp.array([0, len(tmp)]), jnp.array([tmp[0] - (x[1] - x[0]), tmp[-1] + (x[-1] - x[-2])]))
    return edges


def _get_hermitian_weights(mattrs):
    r"""
    Weight of each mode of the Hermitian (rfft) layout in a sum over the full Fourier grid, as an integer array varying along the
    last axis only (broadcastable against the complex mesh, whatever its sharding).

    The rfft stores the last axis for :math:`0 \leq k_z \leq N/2` only. A plane :math:`0 < k_z < N/2` stands for itself and its
    conjugate, so has weight 2. The plane :math:`k_z = 0`, and for even :math:`N` the Nyquist plane :math:`k_z = N/2`, are their own
    conjugates up to a permutation of :math:`(k_x, k_y)`, so every one of their modes is already stored once and has weight 1.
    The padding of the pencil transform beyond :math:`N/2` (:attr:`MeshAttrs.hermitian_size`) has weight 0.
    """
    kz = jnp.rint(mattrs.kcoords(kind='index', sparse=True)[-1]).astype('i4')
    n = int(mattrs.meshsize[-1])
    return jnp.where(kz > n // 2, 0, jnp.where((kz > 0) & ((kz < n // 2) if n % 2 == 0 else True), 2, 1))


def _get_nyquist_mask(mattrs):
    r"""
    Mask of the Fourier modes off the Nyquist planes, :math:`|k_i| \neq N_i / 2` (for even :math:`N_i`), broadcastable against the complex mesh.
    A mode on a Nyquist plane stands for both :math:`\pm k_{\mathrm{nyq}}`: a factor odd in :math:`k_i` (odd spherical harmonics, the phase
    of interlacing) has no definite value there, and each layout of the modes (rfft, pencil, jaxdecomp) completes it differently.
    Zeroing these modes, as for odd-order spectral derivatives, makes the result independent of the layout.
    With ``mattrs.nyquist == 'keep'``, the mask keeps all modes.
    """
    mask = True
    if mattrs.nyquist == 'keep': return mask
    for index, size in zip(mattrs.kcoords(kind='index', sparse=True), mattrs.meshsize):
        if size % 2 == 0: mask = mask & (jnp.abs(jnp.rint(index)) != size // 2)
    return mask


def _slab_bincount(ibin, weights, length, nslabs=1):
    """
    ``jnp.bincount`` accumulated slab by slab, the slab sums combined in the widest float available.
    A single float32 bincount over ~1e6 entries per bin is off by up to ~1e-3 (enough to shift
    k-bin centres by a tenth of a bin); slab sums bring this to ~1e-7. Output dtype is that of float ``weights``.
    Counts (``weights`` None or integer) are exact int64 with x64; without it, int32 would overflow beyond
    2**31 entries per bin, so the int32 slab counts are summed (and returned) in float32.
    """
    if weights is None or not jnp.issubdtype(weights.dtype, jnp.floating):
        if jax.config.jax_enable_x64:
            return jnp.bincount(ibin, weights=None if weights is None else weights.astype('i8'), length=length)
        sum_dtype = output_dtype = jnp.float32
    else:
        sum_dtype, output_dtype = jnp.promote_types(weights.dtype, jax.dtypes.canonicalize_dtype(np.float64)), weights.dtype
    if nslabs <= 1:
        return jnp.bincount(ibin, weights=weights, length=length).astype(output_dtype)
    count = partial(jnp.bincount, length=length)
    if weights is None:
        toret = jax.vmap(count)(ibin.reshape(nslabs, -1))
    else:
        toret = jax.vmap(count)(ibin.reshape(nslabs, -1), weights.reshape(nslabs, -1))
    return toret.sum(axis=0, dtype=sum_dtype).astype(output_dtype)


@default_sharding_mesh
@partial(jax.jit, static_argnames=('length', 'sharding_mesh'))
def _bincount(ibin, value, weights=None, length=None, sharding_mesh=None):
    """
    Sum of ``value`` (times the broadcastable ``weights``) over the modes of each of the ``length`` bins, ``ibin`` the bin index of each
    mode (from 1; a list averages over several).
    """
    if not isinstance(ibin, (tuple, list)):
        ibin = [ibin]

    def _count(value, weights, *ibin):
        nslabs = value.shape[0] if value.ndim > 1 else 1
        if weights is not None:  # broadcastable weights (e.g. _get_hermitian_weights), on this block
            value = value * weights
        value = value.ravel()

        def count(ib):
            return _slab_bincount(ib, value, length=length + 2, nslabs=nslabs)

        if jnp.iscomplexobj(value):  # bincount much slower with complex numbers

            def count(ib):
                return _slab_bincount(ib, value.real, length=length + 2, nslabs=nslabs) + 1j * _slab_bincount(ib, value.imag, length=length + 2, nslabs=nslabs)

        value = sum(count(ib.ravel() if ib.ndim > 1 else ib) for ib in ibin)
        return value[1:-1] / len(ibin)

    count = _count

    if sharding_mesh.axis_names:

        def count(value, weights, *ibin):
            value = _count(value, weights, *ibin)
            return jax.lax.psum(value, sharding_mesh.axis_names)

        # weights broadcast against the meshes: sharded along the axes where they are not broadcast
        in_specs = (P(*sharding_mesh.axis_names), P(*[axis if weights.shape[iaxis] > 1 else None for iaxis, axis in enumerate(sharding_mesh.axis_names)]) if weights is not None else P())
        for ib in ibin:
            in_specs += (P(sharding_mesh.axis_names) if ib.ndim <= 1 else P(*sharding_mesh.axis_names),)
        count = shard_map(count, mesh=sharding_mesh, in_specs=in_specs, out_specs=P(None))

    return count(value, weights, *ibin)


@partial(jax.jit, static_argnames=('length', 'kind'))
def _bincount_same_spacing(ibin, value, weights=None, length=None, mattrs=None, kind='complex'):
    """
    Sum of ``value`` (times the broadcastable ``weights``) over the modes of each of the ``length`` bins, ``ibin`` the bin of each integer
    i^2 + j^2 + k^2 of the wavevectors ('complex') or separations ('real') of the mesh (see :class:`BinMeshNorm`): sum per i^2 + j^2 + k^2
    (each device its own block, floats in the widest float available), then per bin.
    """
    sharding_mesh = mattrs.sharding_mesh
    if weights is not None: value = value * weights
    # i^2 + j^2 + k^2 from the integer frequencies (rint: they come out of fftfreq as floats)
    vec = mattrs.kcoords(kind='index', sparse=True) if kind == 'complex' else mattrs.xcoords(kind='sepindex', sparse=True)
    index = sum(jnp.rint(xx).astype('i4')**2 for xx in vec)
    # value may be broadcastable (e.g. a scalar): broadcast inside the jit, under the sharding constraint, so that each device
    # only forms its own block
    shape = jnp.broadcast_shapes(index.shape, value.shape)
    index, value = jnp.broadcast_to(index, shape), jnp.broadcast_to(value, shape)
    axes = tuple(sharding_mesh.axis_names)
    if axes:
        sharding = jax.sharding.NamedSharding(sharding_mesh, P(*axes))
        index, value = jax.lax.with_sharding_constraint(index, sharding), jax.lax.with_sharding_constraint(value, sharding)

    def add(index, values, size):
        # Sum of values per index, in the widest float available. A complex scatter-add has no atomic add: its real and imaginary parts
        # are summed apart (a complex sum of the 786433 i^2 + j^2 + k^2 of a 1024^3 mesh into 321 bins took 4.8 s on an A100, against 3 ms)
        if jnp.iscomplexobj(values): return add(index, values.real, size) + 1j * add(index, values.imag, size)
        dtype = values.dtype
        if jnp.issubdtype(dtype, jnp.floating): dtype = jnp.promote_types(dtype, jax.dtypes.canonicalize_dtype(np.float64))
        return jnp.zeros(size, dtype=dtype).at[index].add(values)

    def per_block(index, value):
        toret = add(index.ravel(), value.ravel(), ibin.size)
        return jax.lax.psum(toret, axes) if axes else toret

    if axes: per_block = shard_map(per_block, mesh=sharding_mesh, in_specs=(P(*axes), P(*axes)), out_specs=P())
    per_index = per_block(index, value)
    return add(ibin, per_index, length + 2)[1:-1].astype(value.dtype)


@partial(utils.register_pytree_dataclass, meta_fields=['kind', 'shifted'])
@dataclass(init=False, frozen=True)
class BinMeshNorm(object):
    """
    Binning of the modes of a mesh by the norm of their wavevector (``kind='complex'``) or separation (``kind='real'``), counting the
    conjugate modes the rfft does not store.

    If the spacing is the same along all axes (and no ``shift`` is given), the norm only depends on the integer i^2 + j^2 + k^2, and the
    binning is a table of the bin of each i^2 + j^2 + k^2 (~ 3/4 meshsize^2 entries): nothing mesh-sized is stored, and sums are faster
    (x ~25 for the power spectrum binning at 512^3 - 750^3, compilation x ~10 - 35). Else, the bin index of each mode is stored.

    Parameters
    ----------
    mattrs : MeshAttrs or BaseMeshField
        Mesh attributes.
    edges : array-like, dict, or None, optional
        ``edges`` may be:
        - an array of edges, of shape (nbins + 1,), or (nbins, 2) for contiguous bins;
        - a dictionary, with keys 'min' (minimum norm, defaults to 0), 'max' (maximum norm, defaults to the Nyquist frequency, resp. half
          the box size), 'step' (if not provided, edges around each distinct norm between 'min' and 'max');
        - ``None``, defaults to empty dictionary.
    kind : str, default='complex'
        'complex' for the wavevectors, 'real' for the separations.
    shift : tuple, optional
        Offset of the coordinates of each mode (in their units) before taking the norm, for mode oversampling (per-mode binning).
    """
    edges: jax.Array = None  # (nbins + 1,)
    nmodes: jax.Array = None  # (nbins,)
    xavg: jax.Array = None  # (nbins,)
    ibin: jax.Array = None  # bin (from 1, as np.digitize) of each i^2 + j^2 + k^2, (nsquared,); or of each mode, of the mesh shape
    weights: jax.Array = None  # hermitian weights (broadcastable), or None
    mattrs: MeshAttrs = None
    kind: str = 'complex'
    shifted: bool = False  # whether built with a shift of the coordinates

    def __init__(self, mattrs: MeshAttrs | BaseMeshField, edges: staticarray | dict | None=None, kind: str='complex', shift: tuple=None):
        if not isinstance(mattrs, MeshAttrs):
            mattrs = mattrs.attrs
        vec = mattrs.kcoords(kind='separation', sparse=True) if kind == 'complex' else mattrs.xcoords(kind='separation', sparse=True)
        vec0 = (mattrs.kfun if kind == 'complex' else mattrs.cellsize).min()
        weights = _get_hermitian_weights(mattrs) if kind == 'complex' and mattrs.is_hermitian else None
        table = shift is None and _is_same_spacing(mattrs, kind)
        if table:
            # norm and number of modes of each i^2 + j^2 + k^2: the sum of ones per i^2 + j^2 + k^2, through the identity table
            nsquared = int(np.sum((np.asarray(mattrs.meshsize) // 2)**2)) + 1  # number of possible i^2 + j^2 + k^2 (static)
            norms = jnp.sqrt(jnp.arange(nsquared)) * (mattrs.kfun if kind == 'complex' else mattrs.cellsize)[0]  # (nsquared,)
            ones = jnp.ones((), dtype='i8')  # (), broadcast to the mesh block by block
            counts = _bincount_same_spacing(jnp.arange(1, nsquared + 1), ones, weights=weights, length=nsquared, mattrs=mattrs, kind=kind)  # (nsquared,)

        if edges is None:
            edges = {}
        if isinstance(edges, dict):
            step = edges.get('step', None)
            if step is None:
                xmin, xmax = edges.get('min', 0.), edges.get('max', np.inf)
                if table:  # around the norms of the i^2 + j^2 + k^2 that have modes
                    x = norms[(counts > 0) & (norms**2 >= xmin**2) & (norms**2 <= xmax**2)]  # (n,)
                    mid = (x[:-1] + x[1:]) / 2.  # (n - 1,)
                    edges = jnp.concatenate([mid[:1] - (x[1] - x[0]), mid, mid[-1:] + (x[-1] - x[-2])])  # (n + 1,)
                else:
                    edges = _find_unique_edges(vec, vec0, xmin=xmin, xmax=xmax)
            else:
                edges = jnp.arange(edges.get('min', 0.), edges.get('max', vec0 * np.min(mattrs.meshsize) / 2.), step)
        edges = jnp.asarray(edges)
        if edges.ndim == 2:  # contiguous bins, e.g. coming from ObservableTree
            assert np.allclose(edges[1:, 0], edges[:-1, 1])
            edges = jnp.append(edges[:, 0], edges[-1, 1])

        if table:
            ibin = jnp.digitize(norms, edges, right=False).astype('i4')  # (nsquared,), 0 below the first edge
            nmodes = jnp.bincount(ibin, weights=counts, length=len(edges) + 1)[1:len(edges)].astype('i8')  # (nbins,)
            xsum = jnp.bincount(ibin, weights=counts * norms, length=len(edges) + 1)[1:len(edges)]  # (nbins,)
        else:
            if shift is None: coords = jnp.sqrt(sum(xx**2 for xx in vec))
            else: coords = jnp.sqrt(sum((xx + ss)**2 for xx, ss in zip(vec, shift)))
            sharding_mesh = mattrs.sharding_mesh
            axes = tuple(sharding_mesh.axis_names) if sharding_mesh.devices.size > 1 else ()  # with a single device, shard_map gives obscure errors

            def get_attrs(coords, edges, weights):
                # on each block: the bin index of each mode, and the number of modes and sum of the norms per bin (over all blocks)
                shape = coords.shape
                coords = coords.ravel()
                if weights is not None: weights = jnp.broadcast_to(weights, shape).ravel()  # broadcastable weights, on this block
                ibin = jnp.digitize(coords, edges, right=False)
                xsum = _slab_bincount(ibin, coords if weights is None else coords * weights, length=len(edges) + 1, nslabs=shape[0])[1:-1]
                nmodes = _slab_bincount(ibin, weights, length=len(edges) + 1, nslabs=shape[0])[1:-1]
                if axes: nmodes, xsum = jax.lax.psum(nmodes, axes), jax.lax.psum(xsum, axes)
                return ibin.reshape(shape), nmodes, xsum

            if axes:
                # weights broadcast against the meshes: sharded along the axes where they are not broadcast
                weights_spec = P(*[axis if weights.shape[iaxis] > 1 else None for iaxis, axis in enumerate(axes)]) if weights is not None else P()
                get_attrs = shard_map(get_attrs, mesh=sharding_mesh, in_specs=(P(*axes), P(None), weights_spec), out_specs=(P(*axes), P(None), P(None)))
            ibin, nmodes, xsum = jax.jit(get_attrs)(coords, edges, weights)
        self.__dict__.update(edges=edges, nmodes=nmodes, xavg=xsum / nmodes, ibin=ibin, weights=weights, mattrs=mattrs, kind=kind, shifted=shift is not None)

    def sum(self, mesh):
        """
        Sum the mesh over the modes of each bin, counting the conjugate modes the rfft does not store; not divided by the number of modes.

        Parameters
        ----------
        mesh : array-like or BaseMeshField
            Input mesh.

        Returns
        -------
        summed : array-like, (nbins,)
        """
        value = mesh.value if isinstance(mesh, BaseMeshField) else mesh
        if self.ibin.ndim == 1:
            return _bincount_same_spacing(self.ibin, value, weights=self.weights, length=len(self.nmodes), mattrs=self.mattrs, kind=self.kind)
        return _bincount(self.ibin, value, weights=self.weights, length=len(self.nmodes))

    def clone(self, mattrs: MeshAttrs | BaseMeshField):
        """
        Return this binning on the modes of another layout of the same mesh, e.g. with a real instead of a complex dtype.
        Unlike :meth:`__init__`, it works under jit. Binnings built with ``shift`` are not supported.
        The mesh size and box size must be the same (the box size is checked outside jit only).

        Parameters
        ----------
        mattrs : MeshAttrs or BaseMeshField
            Mesh attributes, with the same mesh size and box size.

        Returns
        -------
        new : BinMeshNorm
        """
        if not isinstance(mattrs, MeshAttrs):
            mattrs = mattrs.attrs
        if self.shifted:
            raise NotImplementedError('clone does not support binnings built with shift')
        # the number of modes and mean norms are kept: the mesh must be the same
        if not np.array_equal(mattrs.meshsize, self.mattrs.meshsize):
            raise ValueError(f'clone requires the same mesh size, got {mattrs.meshsize} instead of {self.mattrs.meshsize}')
        boxsizes = [mattrs.boxsize, self.mattrs.boxsize]
        # the box sizes can only be compared outside jit
        if not any(isinstance(boxsize, jax.core.Tracer) for boxsize in boxsizes) and not np.allclose(*boxsizes, rtol=1e-12, atol=0.):
            raise ValueError(f'clone requires the same box size, got {mattrs.boxsize} instead of {self.mattrs.boxsize}')
        new = self.__class__.__new__(self.__class__)
        new.__dict__.update(self.__dict__)
        weights = _get_hermitian_weights(mattrs) if self.kind == 'complex' and mattrs.is_hermitian else None
        ibin = self.ibin
        if ibin.ndim > 1:  # bin of each mode, on the new layout
            vec = mattrs.kcoords(kind='separation', sparse=True) if self.kind == 'complex' else mattrs.xcoords(kind='separation', sparse=True)
            ibin = jnp.digitize(jnp.sqrt(sum(xx**2 for xx in vec)), self.edges, right=False)
        new.__dict__.update(mattrs=mattrs, weights=weights, ibin=ibin)
        return new

    def shell(self, ibin):
        """Mask of the modes of bin ``ibin`` (from 0)."""
        if self.ibin.ndim > 1: return self.ibin == ibin + 1
        # the table is sorted (the norm increases with i^2 + j^2 + k^2), so the bin is a range [start, stop) of i^2 + j^2 + k^2
        start, stop = jnp.searchsorted(self.ibin, jnp.stack([ibin + 1, ibin + 2]), side='left')
        mattrs = self.mattrs
        vec = mattrs.kcoords(kind='index', sparse=True) if self.kind == 'complex' else mattrs.xcoords(kind='sepindex', sparse=True)
        index = sum(jnp.rint(xx).astype('i4')**2 for xx in vec)  # i^2 + j^2 + k^2
        return (index >= start) & (index < stop)



@partial(jax.tree_util.register_dataclass, data_fields=['data', 'randoms'], meta_fields=[])
@dataclass(frozen=True, init=False)
class FKPField(object):
    """
    FKP field: data minus randoms.

    Parameters
    ----------
    data : ParticleField
        Data particles.
    randoms : ParticleField
        Random particles.

    References
    ----------
    https://arxiv.org/abs/astro-ph/9304022
    """
    data: ParticleField
    randoms: ParticleField

    def __init__(self, data, randoms, attrs=None):
        """
        Initialize FKPField.

        Parameters
        ----------
        data : ParticleField
            Data particles.
        randoms : ParticleField
            Random particles.
        attrs : MeshAttrs, optional
            Mesh attributes.
        """
        if attrs is not None:
            data = data.clone(attrs=attrs)
            randoms = randoms.clone(attrs=attrs)
        self.__dict__.update(data=data, randoms=randoms)

    def clone(self, **kwargs):
        """Create a new instance, updating some attributes."""
        state = {name: getattr(self, name) for name in ['data', 'randoms']} | kwargs
        return self.__class__(**state)

    def exchange(self, **kwargs):
        """In distributed computation, exchange particles such that their distribution matches the mesh shards."""
        return self.clone(data=self.data.clone(exchange=True, **kwargs), randoms=self.randoms.clone(exchange=True, **kwargs), attrs=self.attrs)

    @property
    def attrs(self):
        """Mesh attributes."""
        return self.data.attrs

    @property
    def particles(self):
        """Return the FKP field as a :class:`ParticleField`."""
        particles = getattr(self, '_particles', None)
        if particles is None:
            self.__dict__['_particles'] = particles = (self.data - self.data.sum() / self.randoms.sum() * self.randoms).clone(attrs=self.data.attrs)
        return particles

    def paint(self, resampler: str | Callable='cic', interlacing: int=1,
              compensate: bool=False, dtype=None, out: str='real', **kwargs):
        r"""
        Paint the FKP field onto a mesh.

        Parameters
        ----------
        resampler : str, Callable, default='cic'
            Resampler to read particule weights from mesh.
            One of ['ngp', 'cic', 'tsc', 'pcs'].
        interlacing : int, default=0
            If 0 or 1, no interlacing correction.
            If > 1, order of interlacing correction.
            Typically, 3 gives reliable power spectrum estimation up to :math:`k \sim k_\mathrm{nyq}`.
        compensate : bool, default=False
            If ``True``, applies compensation to the mesh after painting.
        dtype : default=None
            Mesh array type.
        out : str, default='real'
            If 'real', return a :class:`RealMeshField`, else :class:`ComplexMeshField`
            or :class:`ComplexMeshField` if ``dtype`` is complex.

        Returns
        -------
        mesh : MeshField
        """
        return self.particles.paint(resampler=resampler, interlacing=interlacing, compensate=compensate, dtype=dtype, out=out, **kwargs)


def get_halo_for_new_mattrs(mattrs, **kwargs):
    """
    Return halo size for new :class:`MeshAttrs`.

    Parameters
    ----------
    mattrs : MeshAttrs
        Current mesh attributes.
    kwargs : dict
        New mesh attributes.

    Returns
    -------
    halo_add : int
        Additional halo size required.
    mattrs : MeshAttrs
        New mesh attributes.
    """
    halo_add, new_mattrs = 0, mattrs
    if kwargs:
        old_mattrs = dict(mattrs)
        update_mattrs = dict(kwargs)
        update_cellsize = 'cellsize' in update_mattrs
        if update_cellsize:
            old_mattrs.pop('meshsize')
            old_mattrs.setdefault('approximate', True)
        kw = old_mattrs | update_mattrs
        new_mattrs = mattrs.clone(**get_mesh_attrs(**kw))
        if np.any((new_mattrs.meshsize - mattrs.meshsize) % 2):  # we want a divisor of 2, otherwise they will be half-a-cell-shift
            # device shape must be odd in this case (as they devide the old and new meshsize)
            add = np.array(mattrs.sharding_mesh.devices.shape + (1,) * (mattrs.ndim - mattrs.sharding_mesh.devices.ndim))
            new_mattrs = new_mattrs.clone(meshsize=new_mattrs.meshsize + add, boxsize=new_mattrs.cellsize * (new_mattrs.meshsize + add))
        mattrs = new_mattrs
        old_extent = (old_mattrs['boxcenter'] - old_mattrs['boxsize'] / 2., old_mattrs['boxcenter'] + old_mattrs['boxsize'] / 2.)
        new_extent = (mattrs.boxcenter - mattrs.boxsize / 2., mattrs.boxcenter + mattrs.boxsize / 2.)
        delta = np.maximum(np.abs(new_extent[0] - old_extent[0]), np.abs(new_extent[1] - old_extent[1]))
        halo_add = int(np.ceil(np.max(delta / mattrs.cellsize)))
    return halo_add, mattrs


def _iter_meshes(*inputs, resampler='cic', interlacing=0, compensate=False, **kwargs) -> BaseMeshField:
    """
    Iterate over input fields and yield mesh representations.

    Parameters
    ----------
    *inputs : RealMeshField or ParticleField
        Input fields. All inputs are assumed to be compatible and to share
        consistent spatial attributes.
    resampler : str or Callable, default='cic'
        Resampling scheme used when painting particle fields onto a mesh
        (e.g. ``'cic'``, ``'tsc'``, or a custom kernel).
    interlacing : int, default=0
        Interlacing order used to reduce aliasing when painting particles.
        A value of 0 disables interlacing.
    compensate : bool, default=False
        Whether to apply deconvolution (window-function compensation) to the
        painted mesh.
    **kwargs
        Optional mesh attributes (e.g. ``boxsize``, ``boxcenter``, ``meshsize``)
        used when constructing meshes from particle fields, if not inferred
        from existing mesh inputs.

    Yields
    ------
    mesh : BaseMeshField
        Mesh fields corresponding to the inputs. Existing mesh inputs are
        yielded directly, while particle inputs are painted and yielded as
        meshes.
    """
    meshes, particles = [], []
    attrs = dict(kwargs)
    for name in list(attrs):
        if attrs[name] is None: attrs.pop(name)
    for inp in inputs:
        if isinstance(inp, RealMeshField):
            meshes.append(inp)
            attrs = {name: getattr(inp, name) for name in ['boxsize', 'boxcenter', 'meshsize']}
        else:
            particles.append(inp)
    halo_add = 0
    if particles and attrs:
        halo_add, attrs = get_halo_for_new_mattrs(particles[0].attrs, **attrs)
        particles = [particle.clone(attrs=attrs) for particle in particles]
    for mesh in meshes:
        yield mesh
    for particle in particles:
        yield particle.paint(resampler=resampler, interlacing=interlacing, compensate=compensate, halo_add=halo_add)


def compute_normalization(*inputs: RealMeshField | ParticleField,
                          resampler='cic', start=1., **kwargs) -> jax.Array:
    """
    Compute normalization for input fields, in volume**(1 - len(inputs)) unit.

    Parameters
    ----------
    inputs : RealMeshField or ParticleField
        Input fields, assumed to have same :attr:`attrs`.
    resampler : str, Callable, default='cic'
        Resampling method.
    kwargs : dict
        Additional arguments for :meth:`ParticleField.paint`.

    Returns
    -------
    normalization : jax.Array

    Warning
    -------
    Input particles are considered uncorrelated and share the same :attr:`attrs`.
    """
    normalization = start
    for mesh in _iter_meshes(*inputs, resampler=resampler, **kwargs):
        normalization *= mesh
    norm = normalization.sum() * normalization.cellsize.prod()**(1 - len(inputs))
    return norm


def compute_box_normalization(*inputs: RealMeshField | ParticleField) -> jax.Array:
    """Compute normalization, assuming constant density."""
    normalization = 1.
    mattrs = inputs[0].attrs
    size = mattrs.meshsize.prod(dtype=mattrs.rdtype)
    for mesh in inputs:
        normalization *= mesh.sum() / size
    norm = normalization * size * mattrs.cellsize.prod()**(1 - len(inputs))
    return norm


def get_wide_angle_selection_mesh(mesh: RealMeshField, wa_order: int=1) -> RealMeshField:
    r"""
    Weight a selection mesh by :math:`x^{-n}`, :math:`n` the wide-angle order, :math:`x` the distance to the observer.

    Used as the line-of-sight leg of the window correlation to obtain the order-:math:`n` window multipoles:
    the first mesh of :func:`compute_mesh2_correlation`, e.g.
    ``compute_mesh2_correlation(get_wide_angle_selection_mesh(randoms), randoms, los='firstpoint')``
    (the second with ``los='endpoint'``), or the third mesh of :func:`compute_mesh3_correlation`.
    """
    xnorm = jnp.sqrt(sum(xx**2 for xx in mesh.attrs.rcoords(sparse=True)))
    # The observer may sit on a mesh node (e.g. at a box corner): 0 * inf would turn the whole window into NaN
    mask = xnorm == 0.
    return mesh * jnp.where(mask, 0., jnp.where(mask, 1., xnorm)**(-wa_order))


def _make_input_tuple(*inputs):
    if len(inputs) == 1 and isinstance(inputs[0], (tuple, list)):  # tuple of meshes
        inputs = inputs[0]
    return tuple(inputs)


def __format_meshes(*meshes, fields=None, nmeshes=None):
    """Format input meshes for autocorrelation/cross-correlation: return list of two meshes, and boolean if they are equal."""
    meshes = _make_input_tuple(*meshes)
    meshes = list(meshes)
    assert len(meshes) >= 1
    if nmeshes is not None:
        assert len(meshes) <= nmeshes
        meshes = meshes + [None] * (nmeshes - len(meshes))
    if fields is None:
        fields = [0]
    else:
        fields = list(fields)
    for mesh in meshes[len(fields):]:
        fields.append(fields[-1] if mesh is None else fields[-1] + 1)
    for imesh, (mesh, field) in enumerate(zip(meshes, fields)):
        if mesh is None:
            meshes[imesh] = meshes[fields.index(field)]
        assert meshes[imesh] is not None, f'first mesh of field {field} must not be None'
    return meshes, tuple(fields)


@default_sharding_mesh
def split_particles(*particles, seed=0, fields: tuple=None, return_masks=False, sharding_mesh=None):
    """
    Split input particles for estimation of the normalization.

    Parameters
    ----------
    particles : ParticleField or None
        Input particles. One can pass ``None`` if the particles are the same as the previous one,
        e.g. ``[particle1, None, None]`` would be considered as ``particle1`` to be split into 3 disjoint sets.
    seed : int, optional
        Random seed.
    fields : tuple, default=None
        Field identifiers; pass e.g. [0, 0] if two fields sharing the same positions are given as input;
        disjoint random subsamples will be selected.
    return_masks : bool, default=False
        If ``True``, return list of masks to apply to the different particles instead.

    Returns
    -------
    particles : list of particles
        Disjoint samples of particles (or list of masks if ``return_masks``).
    """
    particles, fields = __format_meshes(*particles, fields=fields, nmeshes=None)
    unique_fields = []
    for field in fields:
        if field not in unique_fields:
            unique_fields.append(field)
    if not isinstance(seed, list):
        seed = [seed]
    seeds = seed
    assert len(seeds) == len(unique_fields), 'provide as many seeds as unique fields'
    if return_masks:
        toret = [None] * len(particles)
    else:
        toret = list(particles)
    for unique_field, seed in zip(unique_fields, seeds):
        field_indices = [ifield for ifield, field in enumerate(fields) if field == unique_field]
        x = create_sharded_random(jax.random.uniform, _process_seed(seed), particles[field_indices[0]].size, out_specs=P(sharding_mesh.axis_names,))
        nsplits = len(field_indices)
        for isplit, field_index in enumerate(field_indices):
            mask = (x >= isplit * 1. / nsplits) & (x < (isplit + 1) * 1. / nsplits)
            if return_masks:
                toret[field_index] = mask
            else:
                toret[field_index] = particles[field_index].clone(weights=particles[field_index].weights * mask)
    return toret