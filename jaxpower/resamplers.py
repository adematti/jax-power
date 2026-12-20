"""
Implementation of various resamplers, with attributes ``read``, ``paint``, ``compensate`` and ``order``.
``paint`` and ``read`` take the positions with the position ``offset`` of the node 0 of the mesh and the ``cellsize``.

Painting and reading run either in JAX (``backend='jax'``) or, for 3D meshes on the GPU, in CUDA kernels (``backend='cuda'``).
The CUDA kernels can be differentiated once, in reverse mode, with respect to the mesh, the weights and the positions.

Reference
---------
https://arxiv.org/pdf/1512.07295
"""

import numbers
from functools import partial

import numpy as np
import jax
from jax import numpy as jnp


# Register the CUDA kernels with XLA. A build without a CUDA compiler has no extension, and backend='cuda' is then unavailable.
try:
    from . import _cuda
except ImportError:
    _cuda = None
else:
    for _name, _capsule in _cuda.registrations().items():
        jax.ffi.register_ffi_target(_name, _capsule, platform='CUDA')
    del _name, _capsule


def _compensate_tophat_convolution_kernel(order: int):

    def fn(value, kvec):
        kernel = 1.
        for kk in kvec:
            kernel *= jnp.sinc(kk / (2 * jnp.pi))
        return value * kernel**(-order)

    fn.kind = 'circular'

    return fn


def _aliasing_shotnoise_kernel(order: int):

    def kernel1(angle):  # NGP
        return 1.

    def kernel2(angle):  # CIC
        return 1. - 2. / 3. * jnp.sin(angle / 2.)**2

    def kernel3(angle):  # TSC
        s2 = jnp.sin(angle / 2.)**2
        return 1. - s2 + 2. / 15. * s2**2

    def kernel4(angle):  # PCS
        s2 = jnp.sin(angle / 2.)**2
        return 1. - 4. / 3. * s2 + 2. / 5. * s2 * s2 - 4. / 315. * s2**3

    _shotnoise_kernels = [None, kernel1, kernel2, kernel3, kernel4]

    def fn(value, kvec):
        kernel = 1.
        for kk in kvec:
            kernel *= _shotnoise_kernels[order](kk)
        return value * kernel

    fn.kind = 'circular'

    return fn


# Stolen from Hugo's montecosmo: https://github.com/hsimonfroy/montecosmo/blob/f4d318329a332d1a984e6a1fde6f5d59c4dd4336/montecosmo/nbody.py#L175


from itertools import product


# Elementwise: applied one axis at a time, so that the (N, ndim) arrays of separations and
# weights --- three quarters of the memory of painting and reading --- never exist.
_resampler_kernels_1d = [
    None,
    lambda s: jnp.ones_like(s), # NGP
    lambda s: 1 - s, # CIC
    lambda s: (s <= 1/2) * (3/4 - s**2) + (1/2 < s) / 2 * (3/2 - s)**2, # TSC
    lambda s: (s <= 1) / 6 * (4 - 6 * s**2 + 3 * s**3) + (1 < s) / 6 * (2 - s)**3, # PCS
]


def _index_weight(positions, id0, ishift, shape, order, idtype):
    """
    Return the flat (wrapped) mesh index and the resampling weight of each particle.

    Both are built axis by axis: the weight accumulates in a single (N,) array, and the index in a
    single (N,) integer, instead of the (N, ndim) separations, weights and indices that a
    vectorized form would materialize.
    """
    index, weight = None, None
    for axis in range(len(shape)):
        idx = id0[..., axis] + ishift[axis]
        s = jnp.abs(idx - positions[..., axis])
        w = _resampler_kernels_1d[order](s)
        weight = w if weight is None else weight * w
        idx = jnp.astype(idx % shape[axis], idtype)
        index = idx if index is None else index * jnp.astype(shape[axis], idtype) + idx
    return index, weight


def _get_index_dtype(size):
    """Integer type able to address a mesh of that many cells.

    Signed, and as narrow as the mesh allows: these index the gathers and scatters, so int32
    where it fits halves that memory. `np.min_scalar_type` is the obvious built-in but returns
    unsigned types, and `np.intp` is always 64-bit on a 64-bit host -- neither is usable here.
    """
    return np.int32 if size <= np.iinfo(np.int32).max else np.int64


def _get_resampler_backend(backend, ndim):
    """
    Return the painting and reading backend.

    Parameters
    ----------
    backend : str
        'jax', 'cuda', or 'auto', which is 'cuda' for a 3D mesh on the GPU when the CUDA extension is built, else 'jax'.
    ndim : int
        Number of dimensions of the mesh.

    Returns
    -------
    backend : str
        'jax' or 'cuda'.
    """
    if backend == 'auto':
        backend = 'cuda' if _cuda is not None and ndim == 3 and jax.default_backend() == 'gpu' else 'jax'
    if backend not in ['jax', 'cuda']:
        raise ValueError(f'unknown backend {backend}, choose from [\'auto\', \'jax\', \'cuda\']')
    if backend == 'cuda' and ndim != 3:
        raise NotImplementedError(f'backend = \'cuda\' paints and reads 3D meshes only, not {ndim}D')
    return backend


def _ffi_call(name, dtype, result_shape_dtypes, **kwargs):
    """
    Return the XLA FFI call to a CUDA kernel.

    Parameters
    ----------
    name : str
        Kernel name, 'paint', 'read', 'read_gradient' or 'readkick'.
    dtype : np.dtype
        Floating-point type, 'f4' or 'f8', which selects the precision of the kernel.
    result_shape_dtypes : jax.ShapeDtypeStruct
        Shape and type of the output.
    **kwargs : dict
        Other arguments of :func:`jax.ffi.ffi_call`, e.g. ``input_output_aliases`` for an output written in place of an input.

    Returns
    -------
    call : Callable
    """
    if _cuda is None:
        raise RuntimeError('jaxpower was installed without its CUDA extension: reinstall it where nvcc is available, or use backend = \'jax\'')
    precision = {np.dtype('f4'): 'f32', np.dtype('f8'): 'f64'}[np.dtype(dtype)]
    return jax.ffi.ffi_call(f'jaxpower_{name}_{precision}', result_shape_dtypes, vmap_method='sequential', **kwargs)


def _vary_like(value, *likes):
    """
    Inside a ``shard_map``, mark ``value`` as varying over the manual axes that the arrays ``likes`` vary over.
    The outputs of an FFI call vary over no axis, and a cotangent must have the type of its primal.

    Parameters
    ----------
    value : jax.Array
        Array to mark.
    likes : jax.Array
        Arrays whose varying axes ``value`` takes.

    Returns
    -------
    value : jax.Array
    """
    axes = set()
    for like in likes:
        axes |= set(getattr(jax.typeof(like), 'vma', ()))
    axes -= set(getattr(jax.typeof(value), 'vma', ()))
    if not axes:
        return value
    return jax.lax.pcast(value, tuple(sorted(axes)), to='varying')


def _get_geometry_cotangent(positions, geometry, gradient):
    """Return the cotangent of the ``geometry`` of the CUDA kernels, given the cotangent ``gradient`` (N, ndim) of the positions (N, ndim)."""
    ndim = positions.shape[-1]
    offset, cellsize = geometry[:ndim], geometry[ndim:]
    # The mesh coordinates are (positions - offset) / cellsize. The derivative with respect to the offset is minus that with respect to the positions,
    # and the derivative with respect to the cell size is minus that with respect to the positions times the mesh coordinates
    return _vary_like(-jnp.concatenate([gradient.sum(axis=0), (gradient * (positions - offset)).sum(axis=0) / cellsize]), geometry)


@partial(jax.custom_vjp, nondiff_argnums=(0, 4))
def _cuda_paint(shape, positions, weights, geometry, order):
    """
    Paint positions (N, 3) with weights (N,) (or ``None`` for 1) on a zero mesh of ``shape``, with the CUDA kernel.
    ``geometry`` is (offset0, offset1, offset2, cell0, cell1, cell2), and the mesh coordinates of the positions are (positions - offset) / cell.
    """
    dtype = positions.dtype
    call = _ffi_call('paint', dtype, jax.ShapeDtypeStruct(shape, dtype))
    has_weights = weights is not None
    if not has_weights: weights = jnp.zeros((1,), dtype=dtype)
    return _vary_like(call(positions, weights, geometry, order=np.int64(order), has_weights=np.int64(has_weights), runs=np.int64(0)), positions, weights)


def _cuda_paint_fwd(shape, positions, weights, geometry, order):
    return _cuda_paint(shape, positions, weights, geometry, order), (positions, weights, geometry)


def _cuda_paint_bwd(shape, order, residuals, cotangent):
    # the transpose of painting is reading: the weights get the cotangent mesh read at the positions, the positions its gradient
    positions, weights, geometry = residuals
    gradient = _cuda_read_gradient(cotangent, positions, geometry, order)
    weights_cotangent = None
    if weights is not None:
        gradient = gradient * weights[:, None]
        weights_cotangent = _vary_like(_cuda_read(cotangent, positions, geometry, order), weights)
    return _vary_like(gradient, positions), weights_cotangent, _get_geometry_cotangent(positions, geometry, gradient)


_cuda_paint.defvjp(_cuda_paint_fwd, _cuda_paint_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(3,))
def _cuda_read(mesh, positions, geometry, order):
    """Read the 3D ``mesh`` at positions (N, 3), with the CUDA kernel. ``geometry`` is that of :func:`_cuda_paint`."""
    dtype = mesh.dtype
    call = _ffi_call('read', dtype, jax.ShapeDtypeStruct((positions.shape[0], 1), dtype))
    return _vary_like(call(mesh[..., None], positions, geometry, order=np.int64(order), planar=np.int64(0))[:, 0], mesh, positions)


def _cuda_read_fwd(mesh, positions, geometry, order):
    return _cuda_read(mesh, positions, geometry, order), (mesh, positions, geometry)


def _cuda_read_bwd(order, residuals, cotangent):
    # the transpose of reading is painting the cotangent values
    mesh, positions, geometry = residuals
    gradient = cotangent[:, None] * _cuda_read_gradient(mesh, positions, geometry, order)
    return (_vary_like(_cuda_paint(mesh.shape, positions, cotangent, geometry, order), mesh), _vary_like(gradient, positions),
            _get_geometry_cotangent(positions, geometry, gradient))


_cuda_read.defvjp(_cuda_read_fwd, _cuda_read_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(3,))
def _cuda_read_gradient(mesh, positions, geometry, order):
    """
    Gradient (N, 3) with respect to the positions (N, 3) of the 3D ``mesh`` read at them, with the CUDA kernel, in the units of the positions.
    ``geometry`` is that of :func:`_cuda_paint`.
    """
    dtype = mesh.dtype
    call = _ffi_call('read_gradient', dtype, jax.ShapeDtypeStruct((positions.shape[0], 1, 3), dtype))
    return _vary_like(call(mesh[..., None], positions, geometry, order=np.int64(order))[:, 0], mesh, positions)


def _cuda_read_gradient_fwd(mesh, positions, geometry, order):
    return _cuda_read_gradient(mesh, positions, geometry, order), None


def _cuda_read_gradient_bwd(order, residuals, cotangent):
    raise NotImplementedError('backend = \'cuda\' gives first derivatives with respect to the positions only: use backend = \'jax\' for higher orders')


_cuda_read_gradient.defvjp(_cuda_read_gradient_fwd, _cuda_read_gradient_bwd)


def paint(mesh: tuple | jax.Array, positions, weights=1., order: int=2, backend: str='auto', offset=0., cellsize=1.):
    """
    Paint the positions onto the mesh.

    Parameters
    ----------
    mesh : tuple, jax.Array
        Mesh to paint onto. If a tuple, paint onto a zero mesh of this shape.
    positions : jax.Array
        Positions (N, ndim). Their mesh coordinates are (positions - offset) / cellsize, the node i being at coordinate i.
    weights : float, jax.Array, default=1.
        Weights, a scalar or an array (N,).
    order : int, default=2
        Resampler order, 1 (NGP), 2 (CIC), 3 (TSC) or 4 (PCS).
    backend : str, default='auto'
        'jax', 'cuda' (for 3D meshes on the GPU) or 'auto' ('cuda' when available).
    offset : float, jax.Array, default=0.
        Position of the node 0, a scalar or an array (ndim,).
    cellsize : float, jax.Array, default=1.
        Cell size, a scalar or an array (ndim,).

    Returns
    -------
    mesh : jax.Array
    """
    if isinstance(mesh, tuple):
        mesh = jnp.zeros(mesh)
    else:
        mesh = jnp.asarray(mesh)
    if _get_resampler_backend(backend, mesh.ndim) == 'cuda':
        if jnp.iscomplexobj(mesh):  # the CUDA kernels are for real meshes
            if weights is None: weights = 1.
            return jax.lax.complex(*[paint(part(mesh), positions, part(weights), order=order, backend=backend, offset=offset, cellsize=cellsize) for part in [jnp.real, jnp.imag]])
        dtype = mesh.dtype
        positions = positions.astype(dtype)
        geometry = jnp.concatenate([jnp.broadcast_to(offset, (mesh.ndim,)), jnp.broadcast_to(cellsize, (mesh.ndim,))]).astype(dtype)
        if weights is None or isinstance(weights, numbers.Number):  # a scalar weight multiplies the mesh, no weight array
            painted = _cuda_paint(mesh.shape, positions, None, geometry, order)
            if weights is not None and weights != 1.: painted = painted * weights
        else:
            weights = jnp.broadcast_to(jnp.asarray(weights, dtype=dtype), positions.shape[:1])
            painted = _cuda_paint(mesh.shape, positions, weights, geometry, order)
        return mesh + painted  # the zero mesh is simplified away

    positions = (positions - offset) / cellsize
    shape = np.asarray(mesh.shape, dtype='i8')
    idtype = _get_index_dtype(np.prod(shape))
    dtype = 'int16' # int16 -> +/- 32_767, should be enough
    id0 = (jnp.round if order % 2 else jnp.floor)(positions).astype(dtype)
    ishifts = np.arange(order) - (order - 1) // 2
    ishifts = np.array(list(product(* len(shape) * (ishifts,))), dtype=dtype)

    def step(carry, ishift):
        index, weight = _index_weight(positions, id0, ishift, shape, order, idtype)
        return carry.at[index].add(weights * weight), None

    # painted flat, such that the scatter takes a single index array rather than one per dimension
    mesh = jax.lax.scan(step, mesh.reshape(-1), ishifts)[0]
    return mesh.reshape(tuple(shape))


def read(mesh: jax.Array, positions, order: int=2, out=None, backend: str='auto', offset=0., cellsize=1.):
    """
    Read the mesh at the positions.

    Parameters
    ----------
    mesh : jax.Array
        Mesh to read.
    positions : jax.Array
        Positions (N, ndim). Their mesh coordinates are (positions - offset) / cellsize, the node i being at coordinate i.
    order : int, default=2
        Resampler order, 1 (NGP), 2 (CIC), 3 (TSC) or 4 (PCS).
    out : jax.Array, default=None
        If provided, add the values read to this array (N,).
    backend : str, default='auto'
        'jax', 'cuda' (for 3D meshes on the GPU) or 'auto' ('cuda' when available).
    offset : float, jax.Array, default=0.
        Position of the node 0, a scalar or an array (ndim,).
    cellsize : float, jax.Array, default=1.
        Cell size, a scalar or an array (ndim,).

    Returns
    -------
    values : jax.Array
        Values (N,) read at the positions.
    """
    if _get_resampler_backend(backend, mesh.ndim) == 'cuda':
        if jnp.iscomplexobj(mesh):  # the CUDA kernels are for real meshes
            values = jax.lax.complex(*[read(part(mesh), positions, order=order, backend=backend, offset=offset, cellsize=cellsize) for part in [jnp.real, jnp.imag]])
        else:
            geometry = jnp.concatenate([jnp.broadcast_to(offset, (mesh.ndim,)), jnp.broadcast_to(cellsize, (mesh.ndim,))]).astype(mesh.dtype)
            values = _cuda_read(mesh, positions.astype(mesh.dtype), geometry, order)
        return values if out is None else out + values
    positions = (positions - offset) / cellsize
    shape = np.asarray(mesh.shape, dtype='i8')
    idtype = _get_index_dtype(np.prod(shape))
    dtype = 'int16' # int16 -> +/- 32_767, should be enough
    id0 = (jnp.round if order % 2 else jnp.floor)(positions).astype(dtype)
    ishifts = np.arange(order) - (order - 1) // 2
    ishifts = np.array(list(product(* len(shape) * (ishifts,))), dtype=dtype)
    flat = mesh.reshape(-1)

    def step(carry, ishift):
        index, weight = _index_weight(positions, id0, ishift, shape, order, idtype)
        return carry + flat[index] * weight, None

    if out is None:
        out = jnp.zeros_like(positions, shape=positions.shape[:1])
    out = jax.lax.scan(step, out, ishifts)[0]
    return out


# Define resampler namespaces, resampler.paint, resampler.read, resampler.compensate, resampler.aliasing_shotnoise, resampler.order
for i, name in enumerate(['ngp', 'cic', 'tsc', 'pcs']):
    order = i + 1
    globals()[name] = type(name, (), dict(paint=partial(paint, order=order), read=partial(read, order=order),
                                          compensate=_compensate_tophat_convolution_kernel(order),
                                          aliasing_shotnoise=_aliasing_shotnoise_kernel(order),
                                          order=order))


def get_resampler(resampler):
    return globals().get(resampler, resampler)


def _is_builtin(resampler):
    """Return whether ``resampler`` is one of the namespaces above, whose paint and read take ``backend``, rather than a user-supplied one."""
    return any(resampler is globals()[name] for name in ['ngp', 'cic', 'tsc', 'pcs'])
