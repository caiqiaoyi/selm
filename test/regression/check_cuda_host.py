#!/usr/bin/env python3
"""Compile the production CUDA host adapter against strict in-memory API doubles.

This checks host control flow, zero-particle handling, LAMMPS atom-array growth,
periodic images, and destruction order. It does not emulate GPU execution.
"""
from pathlib import Path
import os
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src/cuda"

CUDA = r'''
#pragma once
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#define __global__
#define __device__
struct double2 { double x,y; };
struct double3 { double x,y,z; };
inline double2 make_double2(double x,double y) { return {x,y}; }
inline double3 make_double3(double x,double y,double z) { return {x,y,z}; }
struct curandState { unsigned long long seed,sequence; };
using cudaStream_t=int;
using cudaEvent_t=int;
constexpr int cudaSuccess=0,cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2;
constexpr int cudaLimitPrintfFifoSize=0;
inline int malloc_calls=0,memcpy_calls=0,live_streams=0;
inline const char *cudaGetErrorString(int) { return "fake CUDA error"; }
inline int cudaGetLastError() { return 0; }
inline int cudaMalloc(void **p,size_t n) { assert(n>0); ++malloc_calls; *p=malloc(n); assert(*p); return 0; }
inline int cudaFree(void *p) { free(p); return 0; }
inline int cudaMemcpy(void *out,const void *in,size_t n,int) { assert(n>0); ++memcpy_calls; memcpy(out,in,n); return 0; }
inline int cudaMemcpyAsync(void *out,const void *in,size_t n,int kind,cudaStream_t) { return cudaMemcpy(out,in,n,kind); }
inline int cudaMemset(void *out,int value,size_t n) { memset(out,value,n); return 0; }
inline int cudaMemsetAsync(void *out,int value,size_t n,cudaStream_t) { return cudaMemset(out,value,n); }
inline int cudaDeviceSetLimit(int,size_t) { return 0; }
inline int cudaStreamCreate(cudaStream_t *s) { *s=++live_streams; return 0; }
inline int cudaStreamDestroy(cudaStream_t) { --live_streams; return 0; }
inline int cudaStreamSynchronize(cudaStream_t) { return 0; }
inline int cudaEventCreate(cudaEvent_t *e) { *e=1; return 0; }
inline int cudaEventDestroy(cudaEvent_t) { return 0; }
inline int cudaEventRecord(cudaEvent_t,void*) { return 0; }
inline int cudaEventSynchronize(cudaEvent_t) { return 0; }
inline int cudaEventElapsedTime(float *v,cudaEvent_t,cudaEvent_t) { *v=0; return 0; }
'''

CUFFT = r'''
#pragma once
#include "fake_cuda.h"
using cufftHandle=int;
using cufftDoubleComplex=double2;
constexpr int CUFFT_SUCCESS=0,CUFFT_D2Z=1,CUFFT_Z2D=2;
inline int cufftPlan3d(cufftHandle *p,int,int,int,int) { *p=1; return 0; }
inline int cufftPlanMany(cufftHandle *p,int,int*,int*,int,int,int*,int,int,int,int) { *p=2; return 0; }
inline int cufftSetStream(cufftHandle,cudaStream_t) { return 0; }
inline int cufftExecD2Z(cufftHandle,double*,cufftDoubleComplex*) { return 0; }
inline int cufftExecZ2D(cufftHandle,cufftDoubleComplex*,double*) { return 0; }
inline int cufftDestroy(cufftHandle) { return 0; }
'''

CUB = r'''
#pragma once
namespace cub {
struct DeviceReduce {
    static int Sum(void*,size_t &size,double*,double*,int,cudaStream_t) { size=8; return 0; }
};
}
'''

MPI = r'''
#pragma once
#include <cassert>
#include <cstdlib>
#include <stdexcept>
using MPI_Comm=int;
constexpr MPI_Comm MPI_COMM_WORLD=0;
inline bool mpi_finalized=false;
inline int live_selm=0;
inline int MPI_Init(int*,char***) { mpi_finalized=false; return 0; }
inline int MPI_Finalize() { assert(live_selm==0); mpi_finalized=true; return 0; }
inline int MPI_Comm_size(MPI_Comm,int *n) { const char *v=getenv("FAKE_NPROCS"); *n=v?atoi(v):1; return 0; }
inline int MPI_Comm_rank(MPI_Comm,int *n) { *n=0; return 0; }
inline int MPI_Abort(MPI_Comm,int) { throw std::runtime_error("MPI_Abort"); }
'''

LAMMPS = r'''
#pragma once
#include "mpi.h"
#include <array>
#include <vector>
#include <algorithm>
#include <cstring>
namespace LAMMPS_NS {
inline int configured_count=1,configured_triclinic=0;
inline bool configured_rmass=false;
inline double configured_mass=2.0;
struct Atom {
    int nlocal;
    double **x=nullptr,**v=nullptr,**f=nullptr;
    double *mass=nullptr,*rmass=nullptr;
    int *type=nullptr;
    std::vector<std::array<int,3>> image;
    static double **allocate(int n) {
        if(!n) return nullptr;
        auto p=new double*[n]; p[0]=new double[3*n]();
        for(int i=1;i<n;i++) p[i]=p[0]+3*i;
        return p;
    }
    static void release(double **p) { if(p) { delete[] p[0]; delete[] p; } }
    Atom():nlocal(configured_count),image(nlocal,{0,0,0}) {
        x=allocate(nlocal); v=allocate(nlocal); f=allocate(nlocal);
        type=new int[nlocal];
        if(configured_rmass) rmass=new double[nlocal];
        else mass=new double[2]{0,configured_mass};
        for(int i=0;i<nlocal;i++) {
            type[i]=1; if(rmass) rmass[i]=configured_mass;
            x[i][0]=11; x[i][1]=21; x[i][2]=31;
        }
    }
    ~Atom() { release(x); release(v); release(f); delete[] mass; delete[] rmass; delete[] type; }
    void grow() {
        if(!nlocal) return;
        double **nx=allocate(nlocal),**nv=allocate(nlocal),**nf=allocate(nlocal);
        memcpy(nx[0],x[0],sizeof(double)*3*nlocal);
        memcpy(nv[0],v[0],sizeof(double)*3*nlocal);
        release(x); release(v); release(f);
        x=nx; v=nv; f=nf;
    }
};
struct Domain {
    Atom *atom;
    int triclinic=configured_triclinic;
    double boxlo[3]{10,20,30},boxhi[3]{14,26,38};
    explicit Domain(Atom *a):atom(a) {}
    void x2lamda(int n) { for(int i=0;i<n;i++) for(int d=0;d<3;d++) atom->x[i][d]=(atom->x[i][d]-boxlo[d])/(boxhi[d]-boxlo[d]); }
    void lamda2x(int n) { for(int i=0;i<n;i++) for(int d=0;d<3;d++) atom->x[i][d]=boxlo[d]+atom->x[i][d]*(boxhi[d]-boxlo[d]); }
    void pbc() {
        for(int i=0;i<atom->nlocal;i++) for(int d=0;d<3;d++) {
            const double lo=triclinic?0:boxlo[d],hi=triclinic?1:boxhi[d];
            while(atom->x[i][d]<lo) { atom->x[i][d]+=hi-lo; --atom->image[i][d]; }
            while(atom->x[i][d]>=hi) { atom->x[i][d]-=hi-lo; ++atom->image[i][d]; }
        }
    }
};
struct Integrate {
    Atom *atom; Domain *domain;
    Integrate(Atom *a,Domain *d):atom(a),domain(d) {}
    void setup(int) {}
    void setup_minimal(int) {
        if(domain->triclinic) domain->x2lamda(atom->nlocal);
        domain->pbc();
        if(domain->triclinic) domain->lamda2x(atom->nlocal);
        atom->grow();
        for(int i=0;i<atom->nlocal;i++) for(int d=0;d<3;d++) atom->f[i][d]=100+atom->x[i][d];
    }
};
struct Update {
    long long nsteps=0,firststep=0,laststep=0,beginstep=0,endstep=0,ntimestep=(1LL<<33);
    int whichflag=0;
    double dt=.01;
    Integrate *integrate;
    explicit Update(Integrate *p):integrate(p) {}
};
struct Input { void file(const char*) {} };
struct Output {
    long long next=(1LL<<33)+1;
    int writes=0;
    void write(long long step) { assert(step==next); ++writes; ++next; }
};
struct LAMMPS {
    Atom *atom; Domain *domain; Update *update; Input *input; Output *output;
    LAMMPS(int,char**,MPI_Comm) {
        atom=new Atom; domain=new Domain(atom); update=new Update(new Integrate(atom,domain));
        input=new Input; output=new Output;
    }
    void init() {}
    ~LAMMPS() {
        assert(!mpi_finalized);
        delete update->integrate; delete update; delete domain; delete atom; delete input; delete output;
    }
};
}
'''

TEST = r'''
#include "fake_lammps.h"
#include "SELM.cuh"
#include "SELM_Lagrangian_LAMMPS.cuh"
#include "SELM_Eulerian_Period.cuh"
#include "SELM_Kernel.cuh"
#include <iostream>
using namespace SELM;
using namespace LAMMPS_NS;
Selm::Selm() { ++live_selm; nsteps=2; flagStochasticDriving=true; }
Selm::~Selm() { assert(!mpi_finalized); --live_selm; }
struct Sequence { unsigned long long seed,start; int count; };
std::vector<Sequence> sequences;
void initCurandStates(curandState*,unsigned long long seed,int count,unsigned long long start) { sequences.push_back({seed,start,count}); }
void lagrangian_update(double*,double*,double*,const double*,double*,double*,curandState*,double,double,int,int,int,int,double3,double,double,bool) { assert(false); }
void d2z_data_transform(double2*,int,int,int,double) {}
void gthm_generate(double2*,curandState*,int,int,int,double) {}
void gthm_scale(double*,double,int) {}
void u2uAsterisk(double*,double*,double*,double,double,double,double,int,int,int) {}
void uAsterisk2u(double*,int,int,int,double,double*) {}
void div(double*,int,int,int,double,double*) {}
void subtract_mean(double*,double*,int) {}
void close_enough(double a,double b) { assert(std::abs(a-b)<1e-12); }
void exercise(int triclinic,int count,int write_skip,bool rmass) {
    configured_triclinic=triclinic; configured_count=count; configured_rmass=rmass;
    Selm params;
    Lagrangian_LAMMPS lag;
    lag.selm=&params; lag.saveSkipSimulationData=write_skip; lag.writeParticalX=(write_skip>0);
    params.lagrangian=&lag;
    const int before_alloc=malloc_calls,before_copy=memcpy_calls;
    lag.initial();
    assert(live_streams==1);
    if(!count) {
        assert(!lag.x&&!lag.v&&!lag.f&&!lag.d_x&&!lag.d_v&&!lag.d_f&&!lag.d_m);
        params.eulerian=nullptr;
        lag.run();
        lag.compute_f();
        assert(malloc_calls==before_alloc&&memcpy_calls==before_copy);
    } else {
        close_enough(lag.m[0],configured_mass);
        close_enough(lag.d_m[0],configured_mass);
        lag.d_x[0]=14.25; lag.d_x[1]=19.5; lag.d_x[2]=38.0;
        lag.d_v[0]=.25; lag.d_v[1]=.5; lag.d_v[2]=.75;
        lag.d_f[0]=7; lag.d_f[1]=8; lag.d_f[2]=9;
        for(int step=1;step<=2;step++) {
            params.timestep=step;
            lag.compute_f();
            assert(lag.x==lag.lmp->atom->x[0]);
            assert(lag.v==lag.lmp->atom->v[0]);
            assert(lag.f==lag.lmp->atom->f[0]);
            const double expected[3]{10.25,25.5,30.0};
            const int images[3]{1,-1,1};
            for(int d=0;d<3;d++) {
                close_enough(lag.d_x[d],expected[d]);
                close_enough(lag.d_f[d],100+expected[d]);
                close_enough(lag.v[d],.25*(d+1));
                assert(lag.lmp->atom->image[0][d]==images[d]);
            }
            assert(lag.lmp->output->writes==step);
        }
    }
    lag.final();
    assert(live_streams==0);
}
void exercise_sequences(int count) {
    configured_count=count; configured_mass=2; configured_triclinic=0;
    Selm params; Lagrangian_LAMMPS lag; Eulerian_Period fluid;
    lag.selm=&params; fluid.selm=&params;
    params.lagrangian=&lag; params.eulerian=&fluid;
    params.KB=1; params.T=1; params.deltaT=.01; params.mu=1;
    fluid.dim[0]=6; fluid.dim[1]=5; fluid.dim[2]=4;
    sequences.clear();
    lag.initial(); fluid.initial();
    assert(sequences.size()==(count?2:1));
    if(count) {
        assert(sequences[0].start==0);
        assert(sequences[0].count==3*count);
    }
    const auto &grid=sequences.back();
    assert(grid.start==3ULL*count);
    assert(grid.count==80);
    assert(grid.seed==static_cast<unsigned long long>(params.SELM_Seed));
    fluid.final(); lag.final();
    assert(live_streams==0);
}
int main() {
    MPI_Init(nullptr,nullptr);
    for(int triclinic:{0,1}) for(int skip:{0,1}) for(bool rmass:{false,true}) {
        exercise(triclinic,1,skip,rmass);
        exercise(triclinic,0,skip,rmass);
    }
    for(double mass:{0.,-1.,double(INFINITY),double(NAN)}) {
        configured_count=1; configured_mass=mass;
        Selm params; Lagrangian_LAMMPS lag; lag.selm=&params;
        bool rejected=false;
        try { lag.initial(); } catch(const std::runtime_error&) { rejected=true; delete[] lag.m; }
        assert(rejected);
    }
    for(int count:{0,1,129}) exercise_sequences(count);
    MPI_Finalize();
    std::cout<<"CUDA host adapter: 16 cases passed (array growth, images, rectangular origins, rmass, empty particles, bigint output), 4 invalid masses rejected.\n";
    std::cout<<"CUDA RNG sequences: particle/fluid intervals are disjoint for 0, 1, and 129 particles.\n";
}
'''

LIFECYCLE = r'''
#include "mpi.h"
#include "SELM.cuh"
#include <cassert>
namespace SELM {
Selm::Selm() { ++live_selm; }
Selm::~Selm() { assert(!mpi_finalized); --live_selm; }
void Selm::initial() {}
void Selm::run() {}
void Selm::final() {}
}
'''

def run(command, **kwargs):
    kwargs.setdefault("env", {**os.environ, "ASAN_OPTIONS":"detect_leaks=0"})
    subprocess.run(command, check=True, **kwargs)

with tempfile.TemporaryDirectory(prefix="cuda_host_", dir=Path(__file__).resolve().parent) as temp:
    tmp = Path(temp)
    (tmp / "fake_cuda.h").write_text(CUDA)
    (tmp / "curand_kernel.h").write_text('#include "fake_cuda.h"\n')
    (tmp / "cufft.h").write_text(CUFFT)
    (tmp / "cub").mkdir()
    (tmp / "cub/cub.cuh").write_text(CUB)
    (tmp / "mpi.h").write_text(MPI)
    (tmp / "fake_lammps.h").write_text(LAMMPS)
    for name in ("lammps", "update", "atom", "domain", "integrate", "input", "output"):
        (tmp / (name + ".h")).write_text('#include "fake_lammps.h"\n')
    source = (SRC / "SELM_Lagrangian_LAMMPS.cu").read_text()
    source = re.sub(r"<<<.*?>>>", "", source)
    (tmp / "adapter.cpp").write_text(source)
    fluid = re.sub(r"<<<.*?>>>", "", (SRC / "SELM_Eulerian_Period.cu").read_text())
    (tmp / "fluid.cpp").write_text(fluid)
    (tmp / "test.cpp").write_text(TEST)
    flags = ["g++", "-std=c++17", "-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-I" + str(tmp), "-I" + str(SRC), "-include", str(tmp / "fake_cuda.h")]
    run(flags + [str(tmp / "adapter.cpp"), str(tmp / "fluid.cpp"), str(tmp / "test.cpp"), "-o", str(tmp / "check")])
    run([str(tmp / "check")], cwd=tmp)
    (tmp / "lifecycle.cpp").write_text(LIFECYCLE)
    run(flags + ["-x", "c++", str(SRC / "main.cu"), str(tmp / "lifecycle.cpp"), "-o", str(tmp / "lifecycle")])
    run([str(tmp / "lifecycle")])
    rejected = subprocess.run([str(tmp / "lifecycle")], env={**os.environ, "FAKE_NPROCS":"2", "ASAN_OPTIONS":"detect_leaks=0"}, capture_output=True, text=True)
    assert rejected.returncode == 1, rejected
    assert "exactly one MPI process" in rejected.stderr, rejected.stderr
    print("CUDA main: destruction before MPI_Finalize and multi-rank rejection passed.")
