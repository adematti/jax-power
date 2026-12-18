// Particle-mesh painting and reading (NGP, CIC, TSC, PCS), as XLA FFI custom calls: jaxpower/resamplers.py.
//
// Same conventions as the JAX implementation of jaxpower.resamplers, to round-off: mesh coordinates
// u = (x - offset) / cellsize, node i at u = i; order p (NGP 1, CIC 2, TSC 3, PCS 4) starts from round(u) if p is odd,
// floor(u) if even, with offsets 0 ... p - 1 shifted by (p - 1) / 2; 1D B-spline weights of |i - u|; indices wrapped
// periodically.
//
// Paint: one thread per particle, p^3 atomic adds into the mesh (zeroed first). Read: one thread per particle,
// p^3 nodes gathered for K components at once from an interleaved (n0, n1, n2, K) mesh --- the three force
// components in one pass instead of three. Read gradient: the same gather with the derivative of the weights along
// each axis, the derivative of read with respect to the positions (and, times the particle weights, of paint).
// Particles sorted by cell make all of them faster (neighbouring threads then touch neighbouring nodes), but none needs it.

#include <climits>
#include <cmath>
#include <cstdint>
#include <string>

#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

#define RESAMPLE_MAXCOMP 8


template <typename T, int ORDER>
__device__ __forceinline__ void weights_1d(T u, int &i0, T w[ORDER]) {
    // first node and the ORDER weights along one axis
    if (ORDER % 2) i0 = (int)rint(u) - (ORDER - 1) / 2;
    else i0 = (int)floor(u) - (ORDER - 1) / 2;
#pragma unroll
    for (int j = 0; j < ORDER; j++) {
        const T s = fabs((T)(i0 + j) - u);
        if (ORDER == 1) w[j] = (T)1;
        else if (ORDER == 2) w[j] = (T)1 - s;
        else if (ORDER == 3) w[j] = (s <= (T)0.5) ? ((T)0.75 - s * s) : (T)0.5 * ((T)1.5 - s) * ((T)1.5 - s);
        else w[j] = (s <= (T)1) ? ((T)4 - (T)6 * s * s + (T)3 * s * s * s) / (T)6 : ((T)2 - s) * ((T)2 - s) * ((T)2 - s) / (T)6;
    }
}


template <typename T, int ORDER>
__device__ __forceinline__ void derivatives_1d(T u, int i0, T dw[ORDER]) {
    // derivative of the ORDER weights with respect to u: with d = i0 + j - u and s = |d|, dw/du = -W'(s) sign(d), the sign
    // of 0 being +1, as the derivative of jnp.abs at 0 in the JAX implementation
#pragma unroll
    for (int j = 0; j < ORDER; j++) {
        const T d = (T)(i0 + j) - u;
        const T s = fabs(d);
        T derivative;  // W'(s)
        if (ORDER == 1) derivative = (T)0;
        else if (ORDER == 2) derivative = (T)-1;
        else if (ORDER == 3) derivative = (s <= (T)0.5) ? (T)-2 * s : -((T)1.5 - s);
        else derivative = (s <= (T)1) ? ((T)-12 * s + (T)9 * s * s) / (T)6 : -((T)2 - s) * ((T)2 - s) / (T)2;
        dw[j] = (d >= (T)0) ? -derivative : derivative;
    }
}


__device__ __forceinline__ int wrap(int i, int n) {
    i %= n;
    return i < 0 ? i + n : i;
}


// The ORDER node indices along one axis, wrapped: one modulo for the first, then a compare (integer modulo is slow
// on the GPU, and the kernels used to take one per node: 39 per particle for a TSC paint).
template <int ORDER>
__device__ __forceinline__ void node_indices(int first, int n, int idx[ORDER]) {
    first %= n;
    if (first < 0) first += n;
#pragma unroll
    for (int j = 0; j < ORDER; j++) {
        const int i = first + j;
        idx[j] = (i >= n) ? i - n : i;
    }
}


__device__ __forceinline__ void atomic_add(float *address, float value) { atomicAdd(address, value); }
__device__ __forceinline__ void atomic_add(double *address, double value) { atomicAdd(address, value); }


// Grid geometry: the mesh shape, and (offset0, offset1, offset2, cell0, cell1, cell2) read on the device --- an operand
// rather than attributes, so that it may be traced (meshes passed through a jit carry traced box attributes).
struct Shape {
    int n[3];
};


// With 12 entries, also (period0, period1, period2, ref0, ref1, ref2), in cells: along an axis of positive period the
// mesh coordinate is wrapped into [ref, ref + period), the nearest periodic image of a block of a distributed mesh
// (the local mesh is then the block and its halo, and nothing wraps within it along that axis as long as the
// particles stay within the halo).
template <typename T>
struct Geometry {
    T offset[3], invcell[3], period[3], ref[3];
    __device__ __forceinline__ void load(const T *__restrict__ geometry, const int ngeom) {
#pragma unroll
        for (int axis = 0; axis < 3; axis++) {
            offset[axis] = geometry[axis];
            invcell[axis] = (T)1 / geometry[3 + axis];
            period[axis] = ngeom > 6 ? geometry[6 + axis] : (T)0;
            ref[axis] = ngeom > 6 ? geometry[9 + axis] : (T)0;
        }
    }
    __device__ __forceinline__ T u(const T x, const int axis) const {
        T value = (x - offset[axis]) * invcell[axis];
        if (period[axis] > (T)0) value -= period[axis] * floor((value - ref[axis]) / period[axis]);
        return value;
    }
};


template <typename T, int ORDER>
__global__ void paint_kernel(const T *__restrict__ positions, const T *__restrict__ weights, const int64_t size,
                             const Shape g, const T *__restrict__ geometry, const int ngeom, T *__restrict__ mesh) {
    Geometry<T> geo;
    geo.load(geometry, ngeom);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < size; i += (int64_t)gridDim.x * blockDim.x) {
        int i0[3];
        T w[3][ORDER];
#pragma unroll
        for (int axis = 0; axis < 3; axis++) weights_1d<T, ORDER>(geo.u(positions[3 * i + axis], axis), i0[axis], w[axis]);
        const T weight = weights ? weights[i] : (T)1;
        int idx[3][ORDER];
#pragma unroll
        for (int axis = 0; axis < 3; axis++) node_indices<ORDER>(i0[axis], g.n[axis], idx[axis]);
#pragma unroll
        for (int a = 0; a < ORDER; a++) {
            const int64_t ia = (int64_t)idx[0][a] * g.n[1];
            const T wa = weight * w[0][a];
#pragma unroll
            for (int b = 0; b < ORDER; b++) {
                const int64_t iab = (ia + idx[1][b]) * g.n[2];
                const T wab = wa * w[1][b];
#pragma unroll
                for (int c = 0; c < ORDER; c++) atomic_add(&mesh[iab + idx[2][c]], wab * w[2][c]);
            }
        }
    }
}


// Paint accumulating in registers over runs: thread t takes particles [t RUN, (t + 1) RUN) and sums the ORDER^3
// contributions of consecutive particles with the same first node, flushing them with atomics when it changes.
// Correct in any order; with particles sorted by cell, a halo cell of many particles costs ORDER^3 atomics per run of
// RUN particles instead of per particle --- clustered particles hammer the same addresses, and atomics on one
// address serialize.
template <typename T, int ORDER, int RUN>
__global__ void paint_runs_kernel(const T *__restrict__ positions, const T *__restrict__ weights, const int64_t size,
                                  const Shape g, const T *__restrict__ geometry, const int ngeom, T *__restrict__ mesh) {
    Geometry<T> geo;
    geo.load(geometry, ngeom);
    const int64_t nthreads = (size + RUN - 1) / RUN;
    for (int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; t < nthreads; t += (int64_t)gridDim.x * blockDim.x) {
        T acc[ORDER][ORDER][ORDER];
        int current[3] = {INT_MIN, INT_MIN, INT_MIN};
        const int64_t stop = min((t + 1) * RUN, size);
        for (int64_t i = t * RUN; i <= stop; i++) {
            int i0[3];
            T w[3][ORDER];
            const bool last = (i == stop);
            if (!last) {
#pragma unroll
                for (int axis = 0; axis < 3; axis++) weights_1d<T, ORDER>(geo.u(positions[3 * i + axis], axis), i0[axis], w[axis]);
            }
            const bool same = !last && (i0[0] == current[0]) && (i0[1] == current[1]) && (i0[2] == current[2]);
            if (!same && current[0] != INT_MIN) {  // flush the run
                int idx[3][ORDER];
#pragma unroll
                for (int axis = 0; axis < 3; axis++) node_indices<ORDER>(current[axis], g.n[axis], idx[axis]);
#pragma unroll
                for (int a = 0; a < ORDER; a++)
#pragma unroll
                    for (int b = 0; b < ORDER; b++) {
                        const int64_t iab = ((int64_t)idx[0][a] * g.n[1] + idx[1][b]) * g.n[2];
#pragma unroll
                        for (int c = 0; c < ORDER; c++) atomic_add(&mesh[iab + idx[2][c]], acc[a][b][c]);
                    }
            }
            if (last) break;
            if (!same) {
#pragma unroll
                for (int a = 0; a < ORDER; a++)
#pragma unroll
                    for (int b = 0; b < ORDER; b++)
#pragma unroll
                        for (int c = 0; c < ORDER; c++) acc[a][b][c] = (T)0;
                current[0] = i0[0]; current[1] = i0[1]; current[2] = i0[2];
            }
            const T weight = weights ? weights[i] : (T)1;
#pragma unroll
            for (int a = 0; a < ORDER; a++)
#pragma unroll
                for (int b = 0; b < ORDER; b++) {
                    const T wab = weight * w[0][a] * w[1][b];
#pragma unroll
                    for (int c = 0; c < ORDER; c++) acc[a][b][c] += wab * w[2][c];
                }
        }
    }
}


// PLANAR: the mesh is (K, n0, n1, n2), component k of a node at k * n0 n1 n2 + node (what a batched inverse FFT
// writes, no stacking copy); else interleaved (n0, n1, n2, K).
// NCOMP: the number of components K when it is known at compilation, else 0 and K is `ncomp_runtime`. With K known, the accumulators
// stay in registers; indexed by a number known at run time only, they go to local memory, which makes the read of one component twice slower.
template <typename T, int ORDER, bool PLANAR, int NCOMP>
__global__ void read_kernel(const T *__restrict__ mesh, const T *__restrict__ positions, const int64_t size, const int ncomp_runtime,
                            const Shape g, const T *__restrict__ geometry, const int ngeom, T *__restrict__ out) {
    const int ncomp = NCOMP > 0 ? NCOMP : ncomp_runtime;
    const int64_t nnodes = (int64_t)g.n[0] * g.n[1] * g.n[2];
    Geometry<T> geo;
    geo.load(geometry, ngeom);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < size; i += (int64_t)gridDim.x * blockDim.x) {
        int i0[3];
        T w[3][ORDER];
#pragma unroll
        for (int axis = 0; axis < 3; axis++) weights_1d<T, ORDER>(geo.u(positions[3 * i + axis], axis), i0[axis], w[axis]);
        T acc[NCOMP > 0 ? NCOMP : RESAMPLE_MAXCOMP];
#pragma unroll
        for (int k = 0; k < ncomp; k++) acc[k] = (T)0;
        int idx[3][ORDER];
#pragma unroll
        for (int axis = 0; axis < 3; axis++) node_indices<ORDER>(i0[axis], g.n[axis], idx[axis]);
#pragma unroll
        for (int a = 0; a < ORDER; a++) {
            const int64_t ia = (int64_t)idx[0][a] * g.n[1];
#pragma unroll
            for (int b = 0; b < ORDER; b++) {
                const int64_t iab = (ia + idx[1][b]) * g.n[2];
                const T wab = w[0][a] * w[1][b];
#pragma unroll
                for (int c = 0; c < ORDER; c++) {
                    const T wabc = wab * w[2][c];
                    if (PLANAR) {
                        const T *node = &mesh[iab + idx[2][c]];
#pragma unroll
                        for (int k = 0; k < ncomp; k++) acc[k] += wabc * __ldg(&node[k * nnodes]);
                    }
                    else {
                        const T *node = &mesh[(iab + idx[2][c]) * ncomp];
#pragma unroll
                        for (int k = 0; k < ncomp; k++) acc[k] += wabc * __ldg(&node[k]);
                    }
                }
            }
        }
#pragma unroll
        for (int k = 0; k < ncomp; k++) out[i * ncomp + k] = acc[k];
    }
}


// Gradient of read with respect to the positions: out (N, K, 3), component k along axis x of particle i the sum over the
// nodes of mesh[node, k] dW(node)/dx_i, with x in physical units. The mesh is interleaved (n0, n1, n2, K).
// NCOMP: the number of components K when it is known at compilation, else 0 and K is `ncomp_runtime`, as in read_kernel.
template <typename T, int ORDER, int NCOMP>
__global__ void read_gradient_kernel(const T *__restrict__ mesh, const T *__restrict__ positions, const int64_t size, const int ncomp_runtime,
                                     const Shape g, const T *__restrict__ geometry, const int ngeom, T *__restrict__ out) {
    const int ncomp = NCOMP > 0 ? NCOMP : ncomp_runtime;
    Geometry<T> geo;
    geo.load(geometry, ngeom);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < size; i += (int64_t)gridDim.x * blockDim.x) {
        int i0[3];
        T w[3][ORDER], dw[3][ORDER];
#pragma unroll
        for (int axis = 0; axis < 3; axis++) {
            const T u = geo.u(positions[3 * i + axis], axis);
            weights_1d<T, ORDER>(u, i0[axis], w[axis]);
            derivatives_1d<T, ORDER>(u, i0[axis], dw[axis]);
        }
        T acc[NCOMP > 0 ? NCOMP : RESAMPLE_MAXCOMP][3];
#pragma unroll
        for (int k = 0; k < ncomp; k++) acc[k][0] = acc[k][1] = acc[k][2] = (T)0;
        int idx[3][ORDER];
#pragma unroll
        for (int axis = 0; axis < 3; axis++) node_indices<ORDER>(i0[axis], g.n[axis], idx[axis]);
#pragma unroll
        for (int a = 0; a < ORDER; a++) {
            const int64_t ia = (int64_t)idx[0][a] * g.n[1];
#pragma unroll
            for (int b = 0; b < ORDER; b++) {
                const int64_t iab = (ia + idx[1][b]) * g.n[2];
#pragma unroll
                for (int c = 0; c < ORDER; c++) {
                    const T w0 = dw[0][a] * w[1][b] * w[2][c], w1 = w[0][a] * dw[1][b] * w[2][c], w2 = w[0][a] * w[1][b] * dw[2][c];
                    const T *node = &mesh[(iab + idx[2][c]) * ncomp];
#pragma unroll
                    for (int k = 0; k < ncomp; k++) {
                        const T value = __ldg(&node[k]);
                        acc[k][0] += w0 * value;
                        acc[k][1] += w1 * value;
                        acc[k][2] += w2 * value;
                    }
                }
            }
        }
#pragma unroll
        for (int k = 0; k < ncomp; k++)
            for (int axis = 0; axis < 3; axis++) out[(i * ncomp + k) * 3 + axis] = acc[k][axis] * geo.invcell[axis];
    }
}


static unsigned int nblocks_for(int64_t size, int nthreads);


// Kick: the force read from a planar (3, n0, n1, n2) mesh and applied to the velocities in place,
// v <- alpha v + factor F: no force array (12 bytes a particle) is ever written.
template <typename T, int ORDER>
__global__ void read_kick_kernel(const T *__restrict__ mesh, const T *__restrict__ positions, T *velocities, const int64_t size,
                                 const Shape g, const T *__restrict__ geometry, const int ngeom, const T *__restrict__ coefficients, const int component) {
    // component < 0: the three components of a (3, n0, n1, n2) mesh; else the one of a (1, n0, n1, n2) mesh, applied
    // to velocity component `component` (low memory: one gradient mesh at a time)
    const int ncomp = component < 0 ? 3 : 1, first = component < 0 ? 0 : component;
    const int64_t nnodes = (int64_t)g.n[0] * g.n[1] * g.n[2];
    Geometry<T> geo;
    geo.load(geometry, ngeom);
    const T alpha = coefficients[0], factor = coefficients[1];
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < size; i += (int64_t)gridDim.x * blockDim.x) {
        int i0[3];
        T w[3][ORDER];
#pragma unroll
        for (int axis = 0; axis < 3; axis++) weights_1d<T, ORDER>(geo.u(positions[3 * i + axis], axis), i0[axis], w[axis]);
        int idx[3][ORDER];
#pragma unroll
        for (int axis = 0; axis < 3; axis++) node_indices<ORDER>(i0[axis], g.n[axis], idx[axis]);
        T acc[3] = {(T)0, (T)0, (T)0};
#pragma unroll
        for (int a = 0; a < ORDER; a++)
#pragma unroll
            for (int b = 0; b < ORDER; b++) {
                const int64_t iab = ((int64_t)idx[0][a] * g.n[1] + idx[1][b]) * g.n[2];
                const T wab = w[0][a] * w[1][b];
#pragma unroll
                for (int c = 0; c < ORDER; c++) {
                    const T wabc = wab * w[2][c];
                    const T *node = &mesh[iab + idx[2][c]];
                    for (int k = 0; k < ncomp; k++) acc[k] += wabc * __ldg(&node[k * nnodes]);
                }
            }
        for (int k = 0; k < ncomp; k++) velocities[3 * i + first + k] = alpha * velocities[3 * i + first + k] + factor * acc[k];
    }
}


template <ffi::DataType dtype>
ffi::Error read_kick_impl(cudaStream_t stream, ffi::Buffer<dtype> mesh, ffi::Buffer<dtype> positions, ffi::Buffer<dtype> velocities_in,
                          ffi::Buffer<dtype> geometry, ffi::Buffer<dtype> coefficients, int64_t order, int64_t component, ffi::ResultBuffer<dtype> velocities) {
    using T = ffi::NativeType<dtype>;
    const int ngeom = (int)geometry.element_count();
    const auto pdims = positions.dimensions();
    if (pdims.size() != 2 || pdims[1] != 3) return ffi::Error::InvalidArgument("read_kick: positions must be of shape (N, 3)");
    const auto mdims = mesh.dimensions();
    if (mdims.size() != 4 || mdims[0] != (component < 0 ? 3 : 1)) return ffi::Error::InvalidArgument("read_kick: the mesh must be of shape (3, n0, n1, n2), or (1, n0, n1, n2) for one component");
    if (component > 2) return ffi::Error::InvalidArgument("read_kick: component must be -1 (all), 0, 1 or 2");
    const int64_t size = pdims[0];
    if ((int64_t)velocities_in.element_count() != 3 * size || (int64_t)velocities->element_count() != 3 * size) return ffi::Error::InvalidArgument("read_kick: velocities of the wrong size");
    if ((geometry.element_count() != 6 && geometry.element_count() != 12) || coefficients.element_count() != 2) return ffi::Error::InvalidArgument("read_kick: geometry (6) and coefficients (alpha, factor)");
    if (velocities->typed_data() != velocities_in.typed_data())  // not aliased: start from a copy
        cudaMemcpyAsync(velocities->typed_data(), velocities_in.typed_data(), 3 * size * sizeof(T), cudaMemcpyDeviceToDevice, stream);
    if (size == 0) return ffi::Error::Success();
    const Shape g = {{(int)mdims[1], (int)mdims[2], (int)mdims[3]}};
    const int nthreads = 256;
    const unsigned int nblocks = nblocks_for(size, nthreads);
#define KICK_LAUNCH(O) read_kick_kernel<T, O><<<nblocks, nthreads, 0, stream>>>(mesh.typed_data(), positions.typed_data(), velocities->typed_data(), size, g, geometry.typed_data(), ngeom, coefficients.typed_data(), (int)component)
    if (order == 2) KICK_LAUNCH(2);
    else if (order == 3) KICK_LAUNCH(3);
    else if (order == 4) KICK_LAUNCH(4);
    else return ffi::Error::InvalidArgument("read_kick: order must be 2 (cic), 3 (tsc) or 4 (pcs)");
#undef KICK_LAUNCH
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return ffi::Error::Internal(std::string("read_kick: ") + cudaGetErrorString(error));
    return ffi::Error::Success();
}


static unsigned int nblocks_for(int64_t size, int nthreads) {
    const int64_t nblocks = (size + nthreads - 1) / nthreads;
    return (unsigned int)(nblocks < 65535 * 32 ? (nblocks > 0 ? nblocks : 1) : 65535 * 32);
}


template <ffi::DataType dtype>
ffi::Error paint_impl(cudaStream_t stream, ffi::Buffer<dtype> positions, ffi::Buffer<dtype> weights, ffi::Buffer<dtype> geometry,
                      int64_t order, int64_t has_weights, int64_t runs, ffi::ResultBuffer<dtype> mesh) {
    using T = ffi::NativeType<dtype>;
    const int ngeom = (int)geometry.element_count();
    const auto pdims = positions.dimensions();
    if (pdims.size() != 2 || pdims[1] != 3) return ffi::Error::InvalidArgument("paint: positions must be of shape (N, 3)");
    const auto mdims = mesh->dimensions();
    if (mdims.size() != 3) return ffi::Error::InvalidArgument("paint: the mesh must be 3D");
    const int64_t size = pdims[0];
    if (has_weights && (int64_t)weights.element_count() != size) return ffi::Error::InvalidArgument("paint: one weight per particle expected");
    const int n[3] = {(int)mdims[0], (int)mdims[1], (int)mdims[2]};
    cudaMemsetAsync(mesh->typed_data(), 0, mesh->element_count() * sizeof(T), stream);
    if (size == 0) return ffi::Error::Success();
    if (geometry.element_count() != 6 && geometry.element_count() != 12) return ffi::Error::InvalidArgument("paint: geometry must be (offset0, offset1, offset2, cell0, cell1, cell2)");
    const Shape g = {{n[0], n[1], n[2]}};
    const T *w = has_weights ? weights.typed_data() : nullptr;
    const int nthreads = 256;
    if (order < 1 || order > 4) return ffi::Error::InvalidArgument("paint: order must be 1 (ngp), 2 (cic), 3 (tsc) or 4 (pcs)");
    if (runs) {
        constexpr int RUN = 16;
        const unsigned int nblocks = nblocks_for((size + RUN - 1) / RUN, nthreads);
        if (order == 1) paint_runs_kernel<T, 1, RUN><<<nblocks, nthreads, 0, stream>>>(positions.typed_data(), w, size, g, geometry.typed_data(), ngeom, mesh->typed_data());
        else if (order == 2) paint_runs_kernel<T, 2, RUN><<<nblocks, nthreads, 0, stream>>>(positions.typed_data(), w, size, g, geometry.typed_data(), ngeom, mesh->typed_data());
        else if (order == 3) paint_runs_kernel<T, 3, RUN><<<nblocks, nthreads, 0, stream>>>(positions.typed_data(), w, size, g, geometry.typed_data(), ngeom, mesh->typed_data());
        else paint_runs_kernel<T, 4, RUN><<<nblocks, nthreads, 0, stream>>>(positions.typed_data(), w, size, g, geometry.typed_data(), ngeom, mesh->typed_data());
    }
    else {
        const unsigned int nblocks = nblocks_for(size, nthreads);
        if (order == 1) paint_kernel<T, 1><<<nblocks, nthreads, 0, stream>>>(positions.typed_data(), w, size, g, geometry.typed_data(), ngeom, mesh->typed_data());
        else if (order == 2) paint_kernel<T, 2><<<nblocks, nthreads, 0, stream>>>(positions.typed_data(), w, size, g, geometry.typed_data(), ngeom, mesh->typed_data());
        else if (order == 3) paint_kernel<T, 3><<<nblocks, nthreads, 0, stream>>>(positions.typed_data(), w, size, g, geometry.typed_data(), ngeom, mesh->typed_data());
        else paint_kernel<T, 4><<<nblocks, nthreads, 0, stream>>>(positions.typed_data(), w, size, g, geometry.typed_data(), ngeom, mesh->typed_data());
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return ffi::Error::Internal(std::string("paint: ") + cudaGetErrorString(error));
    return ffi::Error::Success();
}


template <ffi::DataType dtype>
ffi::Error read_impl(cudaStream_t stream, ffi::Buffer<dtype> mesh, ffi::Buffer<dtype> positions, ffi::Buffer<dtype> geometry,
                     int64_t order, int64_t planar, ffi::ResultBuffer<dtype> out) {
    using T = ffi::NativeType<dtype>;
    const int ngeom = (int)geometry.element_count();
    const auto pdims = positions.dimensions();
    if (pdims.size() != 2 || pdims[1] != 3) return ffi::Error::InvalidArgument("read: positions must be of shape (N, 3)");
    const auto mdims = mesh.dimensions();
    if (mdims.size() != 4) return ffi::Error::InvalidArgument("read: the mesh must be of shape (n0, n1, n2, K), or (K, n0, n1, n2) if planar");
    const int ncomp = (int)(planar ? mdims[0] : mdims[3]);
    if (ncomp > RESAMPLE_MAXCOMP) return ffi::Error::InvalidArgument("read: at most 8 components");
    const int64_t size = pdims[0];
    if ((int64_t)out->element_count() != size * ncomp) return ffi::Error::InvalidArgument("read: output of the wrong size");
    if (size == 0) return ffi::Error::Success();
    const int n[3] = {(int)mdims[planar ? 1 : 0], (int)mdims[planar ? 2 : 1], (int)mdims[planar ? 3 : 2]};
    if (geometry.element_count() != 6 && geometry.element_count() != 12) return ffi::Error::InvalidArgument("read: geometry must be (offset0, offset1, offset2, cell0, cell1, cell2)");
    const Shape g = {{n[0], n[1], n[2]}};
    const int nthreads = 256;
    const unsigned int nblocks = nblocks_for(size, nthreads);
#define READ_LAUNCH_NCOMP(O, P, K) read_kernel<T, O, P, K><<<nblocks, nthreads, 0, stream>>>(mesh.typed_data(), positions.typed_data(), size, ncomp, g, geometry.typed_data(), ngeom, out->typed_data())
#define READ_LAUNCH(O, P) do { if (ncomp == 1) READ_LAUNCH_NCOMP(O, P, 1); else if (ncomp == 3) READ_LAUNCH_NCOMP(O, P, 3); else READ_LAUNCH_NCOMP(O, P, 0); } while (0)
    if (order == 1) { if (planar) READ_LAUNCH(1, true); else READ_LAUNCH(1, false); }
    else if (order == 2) { if (planar) READ_LAUNCH(2, true); else READ_LAUNCH(2, false); }
    else if (order == 3) { if (planar) READ_LAUNCH(3, true); else READ_LAUNCH(3, false); }
    else if (order == 4) { if (planar) READ_LAUNCH(4, true); else READ_LAUNCH(4, false); }
#undef READ_LAUNCH
#undef READ_LAUNCH_NCOMP
    else return ffi::Error::InvalidArgument("read: order must be 1 (ngp), 2 (cic), 3 (tsc) or 4 (pcs)");
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return ffi::Error::Internal(std::string("read: ") + cudaGetErrorString(error));
    return ffi::Error::Success();
}


template <ffi::DataType dtype>
ffi::Error read_gradient_impl(cudaStream_t stream, ffi::Buffer<dtype> mesh, ffi::Buffer<dtype> positions, ffi::Buffer<dtype> geometry,
                              int64_t order, ffi::ResultBuffer<dtype> out) {
    using T = ffi::NativeType<dtype>;
    const int ngeom = (int)geometry.element_count();
    const auto pdims = positions.dimensions();
    if (pdims.size() != 2 || pdims[1] != 3) return ffi::Error::InvalidArgument("read_gradient: positions must be of shape (N, 3)");
    const auto mdims = mesh.dimensions();
    if (mdims.size() != 4) return ffi::Error::InvalidArgument("read_gradient: the mesh must be of shape (n0, n1, n2, K)");
    const int ncomp = (int)mdims[3];
    if (ncomp > RESAMPLE_MAXCOMP) return ffi::Error::InvalidArgument("read_gradient: at most 8 components");
    const int64_t size = pdims[0];
    if ((int64_t)out->element_count() != size * ncomp * 3) return ffi::Error::InvalidArgument("read_gradient: output of the wrong size");
    if (size == 0) return ffi::Error::Success();
    if (geometry.element_count() != 6 && geometry.element_count() != 12) return ffi::Error::InvalidArgument("read_gradient: geometry must be (offset0, offset1, offset2, cell0, cell1, cell2)");
    const Shape g = {{(int)mdims[0], (int)mdims[1], (int)mdims[2]}};
    const int nthreads = 256;
    const unsigned int nblocks = nblocks_for(size, nthreads);
#define GRADIENT_LAUNCH_NCOMP(O, K) read_gradient_kernel<T, O, K><<<nblocks, nthreads, 0, stream>>>(mesh.typed_data(), positions.typed_data(), size, ncomp, g, geometry.typed_data(), ngeom, out->typed_data())
#define GRADIENT_LAUNCH(O) do { if (ncomp == 1) GRADIENT_LAUNCH_NCOMP(O, 1); else GRADIENT_LAUNCH_NCOMP(O, 0); } while (0)
    if (order == 1) GRADIENT_LAUNCH(1);
    else if (order == 2) GRADIENT_LAUNCH(2);
    else if (order == 3) GRADIENT_LAUNCH(3);
    else if (order == 4) GRADIENT_LAUNCH(4);
#undef GRADIENT_LAUNCH
#undef GRADIENT_LAUNCH_NCOMP
    else return ffi::Error::InvalidArgument("read_gradient: order must be 1 (ngp), 2 (cic), 3 (tsc) or 4 (pcs)");
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return ffi::Error::Internal(std::string("read_gradient: ") + cudaGetErrorString(error));
    return ffi::Error::Success();
}


#define PAINT_BINDING(DTYPE) \
    ffi::Ffi::Bind() \
        .Ctx<ffi::PlatformStream<cudaStream_t>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Attr<int64_t>("order") \
        .Attr<int64_t>("has_weights") \
        .Attr<int64_t>("runs") \
        .Ret<ffi::Buffer<DTYPE>>()

#define READ_BINDING(DTYPE) \
    ffi::Ffi::Bind() \
        .Ctx<ffi::PlatformStream<cudaStream_t>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Attr<int64_t>("order") \
        .Attr<int64_t>("planar") \
        .Ret<ffi::Buffer<DTYPE>>()

XLA_FFI_DEFINE_HANDLER_SYMBOL(PaintF32, paint_impl<ffi::F32>, PAINT_BINDING(ffi::F32));
XLA_FFI_DEFINE_HANDLER_SYMBOL(PaintF64, paint_impl<ffi::F64>, PAINT_BINDING(ffi::F64));
XLA_FFI_DEFINE_HANDLER_SYMBOL(ReadF32, read_impl<ffi::F32>, READ_BINDING(ffi::F32));

#define READ_KICK_BINDING(DTYPE) \
    ffi::Ffi::Bind() \
        .Ctx<ffi::PlatformStream<cudaStream_t>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Attr<int64_t>("order") \
        .Attr<int64_t>("component") \
        .Ret<ffi::Buffer<DTYPE>>()

XLA_FFI_DEFINE_HANDLER_SYMBOL(ReadKickF32, read_kick_impl<ffi::F32>, READ_KICK_BINDING(ffi::F32));
XLA_FFI_DEFINE_HANDLER_SYMBOL(ReadKickF64, read_kick_impl<ffi::F64>, READ_KICK_BINDING(ffi::F64));
XLA_FFI_DEFINE_HANDLER_SYMBOL(ReadF64, read_impl<ffi::F64>, READ_BINDING(ffi::F64));

#define READ_GRADIENT_BINDING(DTYPE) \
    ffi::Ffi::Bind() \
        .Ctx<ffi::PlatformStream<cudaStream_t>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Attr<int64_t>("order") \
        .Ret<ffi::Buffer<DTYPE>>()

XLA_FFI_DEFINE_HANDLER_SYMBOL(ReadGradientF32, read_gradient_impl<ffi::F32>, READ_GRADIENT_BINDING(ffi::F32));
XLA_FFI_DEFINE_HANDLER_SYMBOL(ReadGradientF64, read_gradient_impl<ffi::F64>, READ_GRADIENT_BINDING(ffi::F64));
