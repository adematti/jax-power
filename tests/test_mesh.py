import os
import time
from pathlib import Path

import numpy as np
import jax
from jax import numpy as jnp
from jax import random
from jax.sharding import PartitionSpec as P

from jaxpower import resamplers, kernels
from jaxpower.mesh import staticarray, MeshAttrs, BaseMeshField, RealMeshField, ComplexMeshField, ParticleField, get_sharding_mesh, create_sharding_mesh, get_mesh_attrs, iter_gradient


dirname = Path('_tests')


def test_static_array():
    array = staticarray.fill(3., 4)
    assert np.allclose(array, 3.) and array.shape == (4,)
    assert jnp.zeros(shape=staticarray.fill(3, 4)).shape == (3, 3, 3, 3)


def test_mesh_attrs():
    from jaxpower import generate_uniform_particles
    from jaxpower.mesh import next_fft_size

    attrs = get_mesh_attrs(boxsize=1000., boxcenter=0., cellsize=10.)
    assert np.allclose(attrs.meshsize, 100)
    assert np.allclose(attrs.cellsize, 10.)
    attrs = get_mesh_attrs(boxsize=1000., boxcenter=0., meshsize=128)
    assert np.allclose(attrs.meshsize, 128)
    assert np.allclose(attrs.cellsize, 1000. / 128)

    attrs = MeshAttrs(meshsize=100, boxsize=100.)
    randoms = generate_uniform_particles(attrs, size=100, seed=84)
    attrs = get_mesh_attrs(randoms.positions, meshsize=128)
    assert np.allclose(attrs.meshsize, 128)
    attrs = get_mesh_attrs(randoms.positions, cellsize=12.)
    assert np.allclose(attrs.cellsize, 12.)
    primes = (2, 3, 5)
    divisors = (2, 3)
    attrs = get_mesh_attrs(randoms.positions, cellsize=12., primes=primes, divisors=divisors)
    assert all(np.all(attrs.meshsize % divisor == 0) for divisor in divisors)
    assert np.allclose(attrs.meshsize, 18)
    assert np.allclose(attrs.cellsize, 12.)
    dict(**attrs)
    attrs.create()


def test_base_mesh():
    mesh = BaseMeshField(jnp.ones((4, 3)))
    mesh2 = BaseMeshField(jnp.full((4, 3), 3.), boxsize=(4., 3.))

    if False:
        @jax.jit
        def test(mesh, mesh2):
            return jax.tree.map(jnp.power, mesh, mesh2)

        mesh3 = test(mesh, mesh2)
        assert np.allclose(mesh3.value, mesh.value**mesh2.value)
        assert np.allclose(mesh3.boxsize, mesh.boxsize)

    bak = mesh
    mesh += 2
    assert isinstance(mesh, BaseMeshField) and np.allclose(mesh, bak.value + 2)
    bak = mesh
    mesh /= 3
    assert isinstance(mesh, BaseMeshField) and np.allclose(mesh, bak.value / 3.)
    bak = mesh
    mesh = mesh.conj()
    assert isinstance(mesh, BaseMeshField) and np.allclose(mesh, bak.value.conj())
    bak = mesh
    mesh = mesh + mesh
    assert np.allclose(mesh, bak.value * 2)
    bak = mesh
    mesh = mesh.at[1, 2].set(100.)
    assert isinstance(mesh, BaseMeshField) and np.allclose(mesh[1, 2], 100)

    for fn in [dirname / 'mesh.npz', dirname / 'mesh.h5']:
        mesh.save(fn)
        mesh2 = RealMeshField.load(fn)
        mesh2.attrs.boxsize
        assert np.allclose(mesh2.value, mesh.value)

    mesh2.r2c().apply(kernels.gaussian(radius=10.))


@jax.enable_x64(True)
def test_real_mesh():
    for backend in ['jax', 'jaxdecomp']:
        mesh = RealMeshField(random.uniform(random.key(42), shape=(10, 21, 13)), boxsize=(1000., 102., 2320.), fft_backend=backend)
        mesh2 = mesh.r2c()
        assert mesh2.shape != mesh.shape
        assert np.allclose(mesh2.c2r(), mesh)
        positions = random.uniform(random.key(42), shape=(10, 3))
        for compensate in [True, False]:
            for resampler in ['ngp', 'cic', 'tsc', 'pcs']:
                assert mesh.read(positions, resampler=resampler, compensate=compensate).shape == positions.shape[:1]

        mesh = RealMeshField(random.uniform(random.key(42), shape=(10, 21, 13)) + 0. * 1j, boxsize=(1000., 102., 2320.), fft_backend=backend)
        mesh2 = mesh.r2c()
        if backend == 'jax': assert mesh2.shape == mesh.shape, (mesh2.shape, mesh.shape)
        assert np.allclose(mesh2.c2r(), mesh)
        positions = random.uniform(random.key(42), shape=(10, 3))
        for compensate in [True, False]:
            for resampler in ['ngp', 'cic', 'tsc', 'pcs']:
                assert mesh.read(positions, resampler=resampler, compensate=compensate).shape == positions.shape[:1]


def test_resamplers():
    for shape in [(3,), (4, 3, 5)]:
        meshshape = np.array(shape)
        size = 10000
        positions = meshshape * random.uniform(random.key(42), shape=(size, len(meshshape)))
        weights = 1. + random.uniform(random.key(42), shape=(size,))
        for resampler in ['ngp', 'cic', 'tsc', 'pcs']:
            mesh = jnp.zeros(meshshape)
            mesh = getattr(resamplers, resampler).paint(mesh, positions, weights)
            assert np.allclose(mesh.sum(), weights.sum())
            mesh = random.uniform(random.key(64), shape=meshshape)
            weights = getattr(resamplers, resampler).read(mesh, positions)


def get_random_catalog(mattrs, size=10000, seed=42):
    from jaxpower import create_sharded_random, generate_uniform_particles
    seed = jax.random.key(seed)
    particles = generate_uniform_particles(mattrs, size, seed=seed, exchange=False)
    def sample(key, shape):
        return jax.random.uniform(key, shape, dtype=mattrs.dtype)
    weights = create_sharded_random(sample, seed, shape=particles.size, out_specs=P(mattrs.sharding_mesh.axis_names,))
    return particles.clone(weights=weights)


def _identity_fn(x):
    return x


def allgather(array):
    sharding_mesh = get_sharding_mesh()
    if sharding_mesh.axis_names:
        array = jax.jit(_identity_fn, out_shardings=jax.sharding.NamedSharding(sharding_mesh, P()))(array)
        return array.addressable_data(0)
    return array


def allgather_particles(particles):
    from typing import NamedTuple

    class Particles(NamedTuple):
        positions: jax.Array
        weights: jax.Array

    return Particles(allgather(particles.positions), allgather(particles.weights))


def test_sharded_paint_read():

    for meshsize in [64, (128, 64, 32)]:
        mattrs = MeshAttrs(boxsize=1000., boxcenter=0., meshsize=meshsize)
        pattrs = mattrs.clone(boxsize=800.)

        def f(data, positions, exchange=False):
            mesh = data.paint(resampler=resampler, compensate=False, interlacing=0)
            return mesh.read(positions, resampler=resampler, compensate=False, exchange=exchange)

        for resampler in ['ngp', 'cic', 'tsc', 'pcs']:
            with create_sharding_mesh() as sharding_mesh:
                print(sharding_mesh)
                data = get_random_catalog(pattrs, seed=42).clone(attrs=mattrs).exchange(backend='jax')
                randoms = get_random_catalog(pattrs, size=12000, seed=43).clone(attrs=mattrs)
                ref_data = allgather_particles(data)
                ref_randoms = allgather_particles(randoms)
                rweights = randoms.weights
                randoms = randoms.exchange(backend='jax', return_inverse=True)
                #print(jnp.argmin(diff), diff.min())
                weights = allgather(randoms.exchange_inverse(f(data, randoms.positions)))
                #diff = jnp.abs(randoms.exchange_inverse(randoms.weights) - rweights)
                rweights = allgather(randoms.exchange_inverse(randoms.weights))

            ref_data = ParticleField(ref_data.positions, ref_data.weights, attrs=mattrs, exchange=False)
            ref_weights = f(ref_data, ref_randoms.positions)
            assert np.allclose(ref_randoms.weights, rweights)
            assert np.allclose(weights, ref_weights)


@jax.enable_x64(True)
def test_paint_jit():

    from jaxpower.resamplers import tsc
    mesh = jnp.zeros((256, 128, 64))
    positions = random.uniform(random.key(64), shape=(1000000, 3))
    t0 = time.time()
    paint = jax.jit(tsc.paint)
    mesh = paint(mesh, positions)
    #values = tsc.read(mesh, positions)
    print(f'time for jit {time.time() - t0:.2f}')
    t0 = time.time()
    nmock = 10
    for i in range(nmock):
        mesh = paint(mesh, positions)
        jax.block_until_ready(mesh)
    print(f'time per iteration {(time.time() - t0) / nmock:.2f}')

    positions = ParticleField(positions, attrs=dict(meshsize=mesh.shape, boxsize=1., boxcenter=0.5))
    t0 = time.time()
    positions.paint(resampler='tsc', interlacing=3, compensate=True)
    print(f'time for jit {time.time() - t0:.2f}')
    t0 = time.time()
    nmock = 10
    for i in range(nmock):
        mesh = positions.paint(resampler='tsc', interlacing=3, compensate=True)
        assert np.allclose(mesh.std(), 0.6839795538150367)  # 0.6890684579054714 with nyquist = "keep" and fft_backend = "jaxdecomp"
        jax.block_until_ready(mesh)
    print(f'time per iteration {(time.time() - t0) / nmock:.2f}')


def test_particle_field():
    boxsize = 100.
    positions = boxsize * random.uniform(random.key(42), shape=(10, 3))
    weights = 1. + random.uniform(random.key(42), shape=(10,))
    attrs = get_mesh_attrs(positions, cellsize=10)
    particle = ParticleField(positions, weights=weights, attrs=attrs)
    particle = particle + particle
    assert np.allclose(particle.cellsize, 10.)
    assert particle.positions.shape[0] == positions.shape[0] * 2
    assert np.all(particle.boxsize > 40)
    assert particle.meshsize.shape == positions.shape[1:]
    for interlacing in [1, 2, 3]:
        for compensate in [False, True]:
            for resampler in ['ngp', 'cic', 'tsc', 'pcs']:
                value = particle.paint(resampler=resampler, compensate=compensate, interlacing=interlacing)
                assert np.allclose(value.sum(), particle.weights.sum())
                assert value.shape == tuple(particle.meshsize)


def test_timing():
    from jaxpower import generate_uniform_particles
    size = int(1e8)
    attrs = MeshAttrs(boxsize=1000., meshsize=512)
    particles = generate_uniform_particles(attrs, size, seed=42)

    kw = dict(resampler='tsc', interlacing=0, compensate=False, out='real')
    value = particles.paint(**kw)
    jax.block_until_ready(value)
    t0 = time.time()
    for i in range(10):
        value = particles.clone(weights=particles.weights * 1.1).paint(**kw)
        jax.block_until_ready(value)
    print(time.time() - t0)


def test_dtype():
    for dtype in ['f4', 'f8']:
        attrs = MeshAttrs(boxsize=1000., meshsize=64, dtype=dtype, fft_backend='jax')
        mesh = attrs.create(kind='real', fill=0.)
        assert mesh.value.dtype == mesh.dtype == attrs.dtype, (mesh.value.dtype, attrs.dtype)
        mesh = mesh.r2c()
        assert mesh.value.dtype.itemsize == 2 * attrs.dtype.itemsize, (mesh.value.dtype, attrs.dtype)
        mesh = mesh.c2r()
        assert mesh.value.dtype == mesh.dtype == attrs.dtype, (mesh.value.dtype, attrs.dtype)


@jax.enable_x64(True)
def test_sharded_normalization():
    from jaxpower import compute_fkp2_normalization, compute_fkp3_normalization, generate_uniform_particles, FKPField
    from jaxpower.mesh import create_sharded_array

    size = int(1e5)

    with create_sharding_mesh() as sharding_mesh:
        print(sharding_mesh)
        pattrs = MeshAttrs(meshsize=(128,) * 3, boxsize=1121., boxcenter=1500.)
        data = generate_uniform_particles(pattrs, size, seed=(42, 'index'))
        randoms = generate_uniform_particles(pattrs, size, seed=(84, 'index'))
        index = create_sharded_array(lambda start, shape: start * np.prod(shape) + jnp.arange(np.prod(shape)).reshape(shape), jnp.arange(sharding_mesh.devices.size),
                                    shape=(randoms.size,), in_specs=P(sharding_mesh.axis_names), out_specs=P(sharding_mesh.axis_names))
        #assert np.allclose(data.positions.std(), 288.2335461652553)
        fkp = FKPField(data.exchange(backend='jax'), randoms.exchange(backend='jax'))
        index = fkp.randoms.exchange_direct(index)
        norm = compute_fkp2_normalization(fkp, cellsize=None, split=None)
        assert np.allclose(norm, 7.1359258169752), norm
        norm = compute_fkp2_normalization(fkp, cellsize=10., split=None)
        assert np.allclose(norm, 7.051660341248006), norm
        norm = compute_fkp2_normalization(fkp, cellsize=10., split=(42, index))
        assert np.allclose(norm, 6.98179264494831), norm


@jax.enable_x64(True)
def test_sharded_random():
    from jaxpower.mesh import create_sharded_array, create_sharded_random

    size = int(100)
    with create_sharding_mesh() as sharding_mesh:
        print(sharding_mesh)
        result = create_sharded_random(jax.random.normal, (jax.random.key(42), 'index'), shape=(size,), out_specs=P(sharding_mesh.axis_names))
        assert np.allclose(result.sum(), -10.979353354005932), result.sum()
        assert np.allclose(result.std(), 0.9845101636363783), result.std()
        shape = (size, 3, 4)
        result = create_sharded_random(jax.random.normal, (jax.random.key(42), 'index'), shape=shape, out_specs=P(sharding_mesh.axis_names))
        assert result.shape == shape
        result = create_sharded_random(lambda key, shape: jax.random.normal(key, shape=shape + (3,)), (jax.random.key(42), 'index'), shape=shape, out_specs=P(sharding_mesh.axis_names))
        assert result.shape == shape + (3,)


def test_sharded_io():
    from jax.experimental import multihost_utils
    from jaxpower.mesh import create_sharded_random
    from jaxpower.mock import generate_uniform_particles

    def allclose(array1, array2):
        return array1.shape == array2.shape and bool(jnp.allclose(array1, array2))

    mattrs = MeshAttrs(boxsize=1000., meshsize=128)
    ndevices = jax.device_count()
    # Files do not depend on the device grid: saved from the first one, loaded on both
    grids = [create_sharding_mesh(meshsize=mattrs.meshsize), create_sharding_mesh((1, ndevices))]
    for ext in ['npz', 'h5']:
        with grids[0] as sharding_mesh:
            mesh = create_sharded_random(jax.random.normal, (jax.random.key(42), 'index'), shape=mattrs.meshsize, out_specs=P(*sharding_mesh.axis_names))
            mesh = mattrs.create(kind='real', fill=mesh)
            mesh.save(dirname / f'mesh.{ext}')
            mesh.r2c().save(dirname / f'complex_mesh.{ext}')
            particles = generate_uniform_particles(mattrs, size=126 * 256, seed=(42, 'index')).exchange()
            particles.save(dirname / f'particles.{ext}')
            painted = particles.paint(resampler='cic')
        multihost_utils.sync_global_devices('save')
        for sharding_mesh in grids:
            with sharding_mesh:
                spec = jax.sharding.NamedSharding(sharding_mesh, P(*sharding_mesh.axis_names))
                mesh2 = RealMeshField.load(dirname / f'mesh.{ext}')
                assert allclose(mesh2.value, jax.device_put(mesh.value, spec))
                complex_mesh = ComplexMeshField.load(dirname / f'complex_mesh.{ext}')
                assert complex_mesh.shape == mesh2.r2c().shape
                assert allclose(complex_mesh.value, mesh2.r2c().value)
                particles2 = ParticleField.load(dirname / f'particles.{ext}')
                assert allclose(particles2.paint(resampler='cic').value, jax.device_put(painted.value, spec))
                if sharding_mesh is grids[0]:
                    assert allclose(particles2.positions, particles.positions)
                    assert allclose(particles2.weights, particles.weights)


@jax.enable_x64(True)
def test_iter_gradient():

    for dtype in ['f8', 'c16']:
        mattrs = MeshAttrs(meshsize=(24, 32, 20), boxsize=(300., 250., 400.), dtype=dtype)
        value = random.normal(random.key(42), shape=tuple(mattrs.meshsize), dtype=dtype)

        def get_gradient(value):
            return jnp.stack([mesh.value for mesh in iter_gradient(RealMeshField(value, attrs=mattrs).r2c())])

        reference = get_gradient(value)
        mesh = RealMeshField(value, attrs=mattrs).r2c()
        for axis in range(3):
            assert np.allclose(reference[axis], mesh.apply(kernels.gradient(axis)).c2r().value)
        # With the pencil transform, y and z share the transform along x
        with create_sharding_mesh(meshsize=mattrs.meshsize):
            assert np.allclose(jax.jit(get_gradient)(value), reference)


@jax.enable_x64(True)
def test_sharded_halo():
    from jaxpower.mesh import create_sharded_array, create_sharded_random
    from jaxpower import compute_fkp2_normalization, compute_fkp3_normalization, generate_uniform_particles, FKPField
    from jaxpower.mesh import create_sharded_array

    size = int(32000)
    with create_sharding_mesh() as sharding_mesh:
        print(sharding_mesh)
        pattrs = MeshAttrs(meshsize=(128,) * 3, boxsize=1121., boxcenter=1500.)
        randoms = generate_uniform_particles(pattrs, size, seed=(84, 'index'))
        r = create_sharded_random(jax.random.uniform, (jax.random.key(42), 'index'), shape=randoms.positions.shape, out_specs=P(sharding_mesh.axis_names))
        mattrs = pattrs#.clone(boxsize=2000.)
        randoms = randoms.clone(attrs=mattrs, exchange=True)
        r = randoms.exchange_direct(r)
        positions = randoms.positions + 6 * mattrs.cellsize * (r - 0.5)
        offset = mattrs.boxcenter - mattrs.boxsize / 2.
        #positions = (positions - offset) % mattrs.boxsize + offset
        test = randoms.clone(positions=positions).paint(resampler='cic', halo_add=12)
        positions = (positions - offset) % mattrs.boxsize + offset
        ref = randoms.clone(positions=positions, exchange=True).paint(resampler='cic')
        assert jnp.allclose(test.value, ref.value)


def test_particle_field_extra():
    with create_sharding_mesh() as sharding_mesh:
        boxsize = 100.
        size = 20
        positions = boxsize * random.uniform(random.key(42), shape=(size, 3))
        weights = 1. + random.uniform(random.key(42), shape=(size,))
        extra = {'velocity': random.uniform(random.key(84), shape=(size, 3)), 'z': random.uniform(random.key(128), shape=(size,))}
        attrs = get_mesh_attrs(positions, cellsize=10)
        particle = ParticleField(positions, weights=weights, extra=extra, attrs=attrs, exchange=True, backend='mpi')
        particle2 = particle + particle
        assert np.allclose(particle2.cellsize, 10.)
        assert particle2.positions.shape[0] == particle.positions.shape[0] * 2
        assert particle2.extra['velocity'].shape == particle2.positions.shape
        velocity = particle2.extra['velocity']
        particle2 = particle2.clone(extra={'velocity': particle2.extra['velocity'] * 2})
        assert np.allclose(particle2.extra['velocity'], velocity * 2)
        for basename in ['particles.npz', 'particles.h5']:
            fn = dirname / basename
            particle.save(fn)
            particle2 = ParticleField.load(fn)
            assert np.allclose(particle2.positions, particle.positions)
            assert np.allclose(particle2.weights, particle.weights)
            assert np.allclose(particle2.extra['velocity'], particle.extra['velocity'])
            assert np.allclose(particle2.extra['z'], particle.extra['z'])


if __name__ == '__main__':

    from jax import config
    config.update('jax_enable_x64', True)

    config.update('jax_num_cpu_devices', 4)
    config.update('jax_platform_name', 'cpu')

    #jax.distributed.initialize()
    #test_sharded_io()
    #jax.distributed.shutdown()
    test_real_mesh()
    test_base_mesh()
    test_mesh_attrs()
    test_resamplers()
    test_paint_jit()
    test_static_array()
    test_particle_field()
    test_dtype()
    os.environ["XLA_FLAGS"] = " --xla_force_host_platform_device_count=4"
    test_sharded_paint_read()
    test_sharded_random()
    test_sharded_normalization()
    test_iter_gradient()
    test_particle_field_extra()