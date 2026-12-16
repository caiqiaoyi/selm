#!/usr/bin/env python3
"""Check the production scalar kernels without requiring CUDA or LAMMPS.

The CUDA source is compiled as host C++; launches are emulated sequentially.
This validates arithmetic, spectral covariance and coupling, not GPU execution.
The normal-generator stub supplies individual basis vectors, so covariance is
checked exactly, without Monte Carlo tolerances or a particular RNG sequence.
"""

import argparse
import ctypes
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def extract_function(source, signature):
    start = source.index(signature)
    brace = source.index("{", start)
    level, end = 1, brace + 1
    while level:
        level += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


PRELUDE = r'''
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include <limits>
#define __global__
#define __device__
#define __shared__
#define __syncthreads() ((void)0)
#define PI 3.14159265358979323846
struct Dim { int x=0, y=0, z=0; } blockIdx, blockDim, threadIdx, gridDim;
struct double2 { double x, y; };
struct double3 { double x, y, z; };
double2 make_double2(double x,double y) { return {x,y}; }
struct curandState { unsigned long long seed, sequence; int draw; };
static int basis_mode=-1, basis_draw=-1;
void curand_init(unsigned long long seed, unsigned long long sequence,
                 unsigned long long offset, curandState *state) {
    state->seed=seed; state->sequence=sequence; state->draw=(int)offset;
}
double curand_normal_double(curandState *state) {
    int draw=state->draw++;
    if (basis_mode>=0)
        return state->sequence==(unsigned long long)basis_mode && draw==basis_draw ? 1.0 : 0.0;
    return sin(0.73*(state->sequence+1)+1.17*(draw+1));
}
void atomicAdd(double *p, double x) { *p += x; }
double gamma(double,double,double,int,int,int,double*);
void lambda(double,double,double,int,int,int,double,double*);
'''

WRAPPERS = r'''
extern "C" {
void test_noise(int nx,int ny,int nz,double dx,int mode,int draw,int reverse,double *out) {
    int n=(nx/2+1)*ny*nz;
    std::vector<curandState> states(n);
    basis_mode=mode; basis_draw=draw;
    std::fill(out,out+6*n,std::numeric_limits<double>::quiet_NaN());
    blockIdx.x=0; blockDim.x=n; gridDim.x=1;
    for (int i=0;i<n;++i) {
        threadIdx.x=i;
        initCurandStates(states.data(),123456,n,0);
    }
    for (int i=0;i<n;++i) {
        threadIdx.x=reverse ? n-1-i : i;
        gthm_generate((double2*)out,states.data(),nx,ny,nz,dx);
    }
}
void test_div(double *u,int nx,int ny,int nz,double dx,double *p) {
    blockIdx.x=0; blockDim.x=nx*ny*nz; gridDim.x=1;
    for(int i=0;i<blockDim.x;++i) {
        threadIdx.x=i; div(u,nx,ny,nz,dx,p);
    }
}
void test_inverse_symbol(double *p,int nx,int ny,int nz,double dx) {
    blockIdx.x=0; blockDim.x=(nx/2+1)*ny*nz; gridDim.x=1;
    for(int i=0;i<blockDim.x;++i) {
        threadIdx.x=i; d2z_data_transform((double2*)p,nx,ny,nz,dx);
    }
}
void test_gradient(double *p,int nx,int ny,int nz,double dx,double *u) {
    blockIdx.x=0; blockDim.x=nx*ny*nz; gridDim.x=1;
    for(int i=0;i<blockDim.x;++i) {
        threadIdx.x=i; uAsterisk2u(p,nx,ny,nz,dx,u);
    }
}
void test_diffusion(double *u,double *f,int nx,int ny,int nz,double dx,
                    double dt,double mu,double rho,double *result) {
    blockIdx.x=0; blockDim.x=nx*ny*nz; gridDim.x=1;
    for(int i=0;i<blockDim.x;++i) {
        threadIdx.x=i; u2uAsterisk(u,f,result,dx,dt,mu,rho,nx,ny,nz);
    }
}
double test_gamma(int backend,double rx,double ry,double rz,int nx,int ny,int nz,
                  double *u,int begin,int end) {
    if(backend==0) return gamma(rx,ry,rz,nx,ny,nz,u);
    return mpi_gamma(rx,ry,rz,nx,ny,nz,u,begin,end);
}
void test_lambda(int backend,double rx,double ry,double rz,int nx,int ny,int nz,
                 double f,double *u,int begin,int end) {
    if(backend==0) lambda(rx,ry,rz,nx,ny,nz,f,u);
    else mpi_lambda(rx,ry,rz,nx,ny,nz,f,u,begin,end);
}
}
'''


def read_source(root, path, ref):
    if ref:
        return subprocess.check_output(["git","-C",str(root),"show",f"{ref}:{path}"],text=True)
    return (root/path).read_text()


def build_library(root, directory, compiler, ref):
    cuda = read_source(root,"src/cuda/SELM_Kernel.cu",ref)
    cuda = "\n".join(line for line in cuda.splitlines() if not line.startswith("#include"))
    mpi = read_source(root,"src/mpi/SELM_Lagrangian_LAMMPS.cpp",ref)
    parts = [PRELUDE, cuda]
    for name in ("gamma", "lambda"):
        ret = "double" if name == "gamma" else "void"
        body = extract_function(mpi, f"{ret} Lagrangian_LAMMPS::{name}(")
        parts.append(body.replace(f"Lagrangian_LAMMPS::{name}", f"mpi_{name}"))
    parts.append(WRAPPERS)
    cpp = directory / "kernels.cpp"
    binary = directory / "kernels.so"
    cpp.write_text("\n\n".join(parts))
    subprocess.run([compiler, "-std=c++17", "-O2", "-shared", "-fPIC",
                    str(cpp), "-o", str(binary)], check=True)
    lib = ctypes.CDLL(str(binary))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ci, cd = ctypes.c_int, ctypes.c_double
    lib.test_noise.argtypes = [ci,ci,ci,cd,ci,ci,ci,ptr]
    lib.test_div.argtypes = [ptr,ci,ci,ci,cd,ptr]
    lib.test_inverse_symbol.argtypes = [ptr,ci,ci,ci,cd]
    lib.test_gradient.argtypes = [ptr,ci,ci,ci,cd,ptr]
    lib.test_diffusion.argtypes = [ptr,ptr,ci,ci,ci,cd,cd,cd,cd,ptr]
    lib.test_gamma.argtypes = [ci,cd,cd,cd,ci,ci,ci,ptr,ci,ci]
    lib.test_gamma.restype = cd
    lib.test_lambda.argtypes = [ci,cd,cd,cd,ci,ci,ci,cd,ptr,ci,ci]
    return lib


def laplacian(u, dx):
    return sum((np.roll(u,-1,axis)+np.roll(u,1,axis)-2*u)/dx**2
               for axis in (-3,-2,-1))


def check_spectrum(lib, shape, dx):
    nz, ny, nx = shape
    size = nx*ny*nz
    half = (nz,ny,nx//2+1)
    count = np.prod(half)
    out = np.empty((3,*half,2),dtype=np.float64)
    lib.test_noise(nx,ny,nz,dx,-1,-1,0,out)
    assert np.isfinite(out).all(), "unwritten noise coefficients"
    h = out.view(np.complex128)[...,0].copy()
    planes = [0] + ([nx//2] if nx%2==0 else [])
    error = 0.0
    for i in planes:
        for k in range(nz):
            for j in range(ny):
                error=max(error,float(np.max(abs(h[:,k,j,i]-h[:,(-k)%nz,(-j)%ny,i].conj()))))
    assert error<1e-13, f"Hermitian boundary error {error:g}"
    assert np.array_equal(h[:,0,0,0],np.zeros(3)), "nonzero thermal zero mode"
    lib.test_noise(nx,ny,nz,dx,-1,-1,1,out)
    assert np.array_equal(h,out.view(np.complex128)[...,0]), "thread-order-dependent noise"

    # Columns are independent standard-normal inputs; B B^T is exact covariance.
    basis = np.empty((3*size,6*count))
    for mode in range(count):
        for draw in range(6):
            lib.test_noise(nx,ny,nz,dx,mode,draw,0,out)
            h = out.view(np.complex128)[...,0]
            values=np.fft.irfftn(h,s=shape,axes=(-3,-2,-1))*np.sqrt(size)
            basis[:,6*mode+draw]=values.ravel()
    cov=basis @ basis.T
    unit=np.eye(size).reshape(size,*shape)
    expected_scalar=-laplacian(unit,dx).reshape(size,size)
    expected=np.kron(np.eye(3),expected_scalar)
    error=np.max(abs(cov-expected))
    assert error<1e-11*max(1.0,np.max(abs(expected))), f"covariance error {error:g}"
    print(f"PASS noise {shape}: Hermitian, zero/self modes, order independence, covariance max error={error:.3e}")


def project(lib, u, shape, dx):
    nz,ny,nx=shape
    p=np.empty(shape)
    lib.test_div(u,nx,ny,nz,dx,p)
    h=np.ascontiguousarray(np.fft.rfftn(p))
    lib.test_inverse_symbol(h.view(np.float64),nx,ny,nz,dx)
    # cuFFT/FFTW inverse transforms are unnormalized; kernel divides by N.
    p=np.ascontiguousarray(np.fft.irfftn(h,s=shape,axes=(-3,-2,-1))*np.prod(shape))
    result=u.copy()
    lib.test_gradient(p,nx,ny,nz,dx,result)
    return result


def check_projection(lib, shape, dx):
    nz,ny,nx=shape
    rng=np.random.default_rng(614)
    u=rng.normal(size=(3,*shape))
    result=project(lib,u,shape,dx)
    divergence=np.empty(shape)
    lib.test_div(result,nx,ny,nz,dx,divergence)
    err=np.max(abs(divergence))
    assert err<2e-12, f"projection divergence {err:g}"
    assert np.max(abs(project(lib,result,shape,dx)-result))<2e-12, "projection is not idempotent"
    assert abs(np.vdot(result,u-result))<2e-11, "projection is not orthogonal"
    assert np.max(abs(result.mean(axis=(1,2,3))-u.mean(axis=(1,2,3))))<1e-13, "projection changes the zero mode"
    f=rng.normal(size=u.shape)
    dt,mu,rho=0.01,0.7,1.3
    updated=np.empty_like(u)
    lib.test_diffusion(u,f,nx,ny,nz,dx,dt,mu,rho,updated)
    expected=u+(mu*dt*laplacian(u,dx)+f)/rho
    assert np.max(abs(updated-expected))<2e-13, "diffusion stencil mismatch"
    print(f"PASS projection/diffusion {shape}: divergence max={err:.3e}")


def check_coupling(lib):
    rng=np.random.default_rng(531)
    for nz,ny,nx in [(6,7,8),(1,2,3),(3,1,2)]:
        shape=(nz,ny,nx)
        u=rng.normal(size=shape)
        ones=np.ones(shape)
        points=[(0.0,-0.5,-0.5),(2.0,3.0,4.0),(2.0,3.5,4.5),
                (2.5,3.0,4.5),(2.5,3.5,4.0),(2.5,3.5,4.5),
                (1.237,2.426,3.912)]
        for point in points:
            p=point
            for backend in (0,1):
                args=(backend,*p,nx,ny,nz)
                value=lib.test_gamma(*args,ones,0,nz)
                assert abs(value-1)<1e-13, f"partition error backend={backend} shape={shape} point={p} got={value:g}"
                force=np.zeros(shape)
                lib.test_lambda(*args,1.7,force,0,nz)
                assert abs(force.sum()+1.7)<1e-13, "spreading violates total force"
                gamma=lib.test_gamma(*args,u,0,nz)
                assert abs(np.vdot(u,force)+1.7*gamma)<1e-13, "coupling adjoint mismatch"
                if backend==1:
                    parts=sum(lib.test_gamma(*args,u[z:z+1],z,z+1) for z in range(nz))
                    assert abs(parts-gamma)<1e-13, "slab interpolation mismatch"
                    split=np.zeros(shape)
                    for z in range(nz):
                        lib.test_lambda(*args,1.7,split[z:z+1],z,z+1)
                    assert np.max(abs(split-force))<1e-13, "slab spreading mismatch"
        print(f"PASS coupling {shape}: partition, force, adjoint, periodic/slab boundaries")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument("--cxx",default="g++")
    parser.add_argument("--ref",help="read production source from this Git revision instead of the working tree")
    args=parser.parse_args()
    failures=[]
    with tempfile.TemporaryDirectory(prefix="selm-numerics-") as directory:
        lib=build_library(args.repo,Path(directory),args.cxx,args.ref)
        cases=[((4,5,6),0.7),((3,5,5),1.1),((1,3,4),1.0),
               ((1,2,3),1.0),((2,1,2),0.8),((2,3,1),0.9)]
        checks=[("coupling",lambda:check_coupling(lib))]
        for shape,dx in cases:
            checks.append((f"noise {shape}",lambda s=shape,h=dx:check_spectrum(lib,s,h)))
            checks.append((f"projection {shape}",lambda s=shape,h=dx:check_projection(lib,s,h)))
        for name,check in checks:
            try:
                check()
            except AssertionError as exc:
                failures.append(name)
                print(f"FAIL {name}: {exc}")
    if failures:
        raise SystemExit(f"{len(failures)} failed checks: {', '.join(failures)}")
    print("All numerical kernel checks passed. CUDA launch/runtime behavior requires GPU validation.")


if __name__=="__main__":
    main()
