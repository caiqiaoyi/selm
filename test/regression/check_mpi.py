#!/usr/bin/env python3
"""Check production MPI helpers with real MPI and an independent NumPy oracle.

Requires Python 3, NumPy, mpicxx and mpirun. FFTW and LAMMPS are not required:
the tested production methods are extracted unchanged, and only Gaussian
draws are replaced by basis vectors to measure their covariance exactly.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


def extract(source, name):
    start = source.index("void Eulerian_Period::" + name + "(")
    opening = source.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


PREAMBLE = r'''
#define OMPI_SKIP_MPICXX 1
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
typedef double fftw_complex[2];
struct Selm { int size, rank; };
struct Gaussian {
    int first=0, column=0, count=0;
    double gaussian() { return first+count++ == column ? 1.0 : 0.0; }
};
class Eulerian_Period {
public:
    Selm *selm;
    Gaussian *rand;
    int dim[3], rank, prev, succ, local_z, local_z_start, local_y, local_y_start;
    double dx, *head, *tail;
    std::vector<int> gthm_send_counts, gthm_send_displs, gthm_recv_counts, gthm_recv_displs;
    std::vector<int> gthm_send_indices, gthm_recv_indices, gthm_local_indices, gthm_local_conjugates;
    std::vector<double> gthm_send_buffer, gthm_recv_buffer;
'''

MAIN = r'''
static int wrap(int i, int n) { i%=n; return i<0 ? i+n : i; }
static double field(int d, int z, int y, int x) {
    return 10000.0*d+1000.0*z+10.0*y+x;
}
static void require(bool condition, const char *message, int rank) {
    if(!condition) {
        std::fprintf(stderr,"rank %d: %s\n",rank,message);
        MPI_Abort(MPI_COMM_WORLD,1);
    }
}
int main(int argc, char **argv) {
    MPI_Init(&argc,&argv);
    Selm s;
    MPI_Comm_rank(MPI_COMM_WORLD,&s.rank);
    MPI_Comm_size(MPI_COMM_WORLD,&s.size);
    int Nx=std::atoi(argv[1]), Ny=std::atoi(argv[2]), Nz=std::atoi(argv[3]);
    int bx=Nx/2+1, pad=2*bx;
    int by=(Ny+s.size-1)/s.size, bz=(Nz+s.size-1)/s.size;
    Eulerian_Period e;
    e.selm=&s; e.rank=s.rank; e.dx=0.7;
    e.dim[0]=Nx; e.dim[1]=Ny; e.dim[2]=Nz;
    e.local_y_start=std::min(s.rank*by,Ny);
    e.local_y=std::min(by,Ny-e.local_y_start);
    e.local_z_start=std::min(s.rank*bz,Nz);
    e.local_z=std::min(bz,Nz-e.local_z_start);
    int N=Nx*Ny*e.local_z, P=pad*Ny*e.local_z;
    std::vector<double> h(std::max(3*Nx,pad)*Ny), t(3*Nx*Ny);
    e.head=h.data(); e.tail=t.data();
    e.prepare_halo();
    std::vector<double> u(3*N), star(3*N), force(3*N,0.0), pressure(P);
    for(int d=0;d<3;d++)
        for(int k=0;k<e.local_z;k++)
            for(int j=0;j<Ny;j++)
                for(int i=0;i<Nx;i++)
                    u[d*N+(k*Ny+j)*Nx+i]=field(d,k+e.local_z_start,j,i);
    e.distribute_head(u.data(),3);
    e.distribute_tail(u.data(),3);
    if(e.local_z)
        for(int d=0;d<3;d++)
            for(int j=0;j<Ny;j++)
                for(int i=0;i<Nx;i++) {
                    int n=(d*Ny+j)*Nx+i;
                    require(h[n]==field(d,wrap(e.local_z_start-1,Nz),j,i),"head halo",s.rank);
                    require(t[n]==field(d,wrap(e.local_z_start+e.local_z,Nz),j,i),"tail halo",s.rank);
                }
    e.u2uAsterisk(0.01,0.3,1.2,Nx,Ny,e.local_z,u.data(),star.data(),force.data(),h.data(),t.data());
    for(int d=0;d<3;d++)
        for(int k=0;k<e.local_z;k++)
            for(int j=0;j<Ny;j++)
                for(int i=0;i<Nx;i++) {
                    int z=k+e.local_z_start, n=d*N+(k*Ny+j)*Nx+i;
                    double lap=field(d,z,j,wrap(i-1,Nx))+field(d,z,j,wrap(i+1,Nx))
                        +field(d,z,wrap(j-1,Ny),i)+field(d,z,wrap(j+1,Ny),i)
                        +field(d,wrap(z-1,Nz),j,i)+field(d,wrap(z+1,Nz),j,i)-6*u[n];
                    double expected=u[n]+0.01*0.3/1.2*lap/(e.dx*e.dx);
                    require(std::abs(star[n]-expected)<1e-10,"distributed Laplacian",s.rank);
                }
    e.distribute_tail(u.data()+2*N);
    std::vector<double> divergence(P);
    e.div(u.data(),Nx,Ny,e.local_z,e.dx,divergence.data(),t.data());
    for(int k=0;k<e.local_z;k++)
        for(int j=0;j<Ny;j++)
            for(int i=0;i<Nx;i++) {
                int z=k+e.local_z_start;
                double expected=(field(0,z,j,wrap(i+1,Nx))-field(0,z,j,i)
                    +field(1,z,wrap(j+1,Ny),i)-field(1,z,j,i)
                    +field(2,wrap(z+1,Nz),j,i)-field(2,z,j,i))/e.dx;
                require(std::abs(divergence[(k*Ny+j)*pad+i]-expected)<1e-10,"distributed divergence",s.rank);
            }
    for(int k=0;k<e.local_z;k++)
        for(int j=0;j<Ny;j++)
            for(int i=0;i<pad;i++) pressure[(k*Ny+j)*pad+i]=field(0,k+e.local_z_start,j,i);
    e.distribute_head_p(pressure.data());
    if(e.local_z)
        for(int j=0;j<Ny;j++)
            for(int i=0;i<pad;i++)
                require(h[j*pad+i]==field(0,wrap(e.local_z_start-1,Nz),j,i),"padded pressure halo",s.rank);
    star=u;
    e.uAsterisk2u(pressure.data(),Nx,Ny,e.local_z,e.dx,star.data(),1,h.data());
    for(int d=0;d<3;d++)
        for(int k=0;k<e.local_z;k++)
            for(int j=0;j<Ny;j++)
                for(int i=0;i<Nx;i++) {
                    int z=k+e.local_z_start, n=d*N+(k*Ny+j)*Nx+i;
                    int x0=d==0?wrap(i-1,Nx):i, y0=d==1?wrap(j-1,Ny):j, z0=d==2?wrap(z-1,Nz):z;
                    double expected=u[n]-(field(0,z,j,i)-field(0,z0,y0,x0))/e.dx;
                    require(std::abs(star[n]-expected)<1e-10,"distributed pressure gradient",s.rank);
                }
    std::vector<double> interleaved(3*P), scaled(3*N);
    for(int n=0;n<3*P;n++) interleaved[n]=n+0.25;
    e.gthm_scale(interleaved.data(),scaled.data(),0.7,Nx,Ny,e.local_z);
    for(int d=0;d<3;d++)
        for(int k=0;k<e.local_z;k++)
            for(int j=0;j<Ny;j++)
                for(int i=0;i<Nx;i++) {
                    int n=(k*Ny+j)*Nx+i, a=((k*Ny+j)*pad+i)*3+d;
                    require(scaled[d*N+n]==0.7*interleaved[a],"batched noise layout",s.rank);
                }
    e.prepare_gthm();
    Gaussian rng;
    e.rand=&rng;
    int count=6*e.local_y*Nz*bx;
    std::vector<int> counts(s.size), displs(s.size);
    MPI_Allgather(&count,1,MPI_INT,counts.data(),1,MPI_INT,MPI_COMM_WORLD);
    int total=0;
    for(int r=0;r<s.size;r++) { displs[r]=total; total+=counts[r]; }
    rng.first=displs[s.rank];
    std::vector<double> spectrum(count), gathered(s.rank?0:total);
    std::ofstream out;
    if(!s.rank) { out.open(argv[4],std::ios::binary); require(out.good(),"open covariance output",s.rank); }
    for(int column=0;column<total;column++) {
        rng.column=column; rng.count=0;
        e.gthm_generate(reinterpret_cast<fftw_complex*>(spectrum.data()),Nx,Ny,Nz,e.dx,e.local_y_start,e.local_y);
        require(rng.count==count,"Gaussian basis dimension",s.rank);
        MPI_Gatherv(spectrum.data(),count,MPI_DOUBLE,gathered.data(),counts.data(),displs.data(),MPI_DOUBLE,0,MPI_COMM_WORLD);
        if(!s.rank) out.write(reinterpret_cast<const char*>(gathered.data()),total*sizeof(double));
    }
    int sent=e.gthm_send_buffer.size(), allsent=0;
    MPI_Reduce(&sent,&allsent,1,MPI_INT,MPI_SUM,0,MPI_COMM_WORLD);
    if(!s.rank) {
        out.close();
        std::printf("MPI ranks=%d grid=%dx%dx%d: halos/operators/layout PASS, noise payload=%d doubles\n",s.size,Nx,Ny,Nz,allsent);
    }
    MPI_Finalize();
}
'''


def covariance(path, shape):
    nx, ny, nz = shape
    nh = nx // 2 + 1
    size = 6 * ny * nz * nh
    raw = np.fromfile(path, dtype=np.float64).reshape(size, ny, nz, nh, 3, 2)
    half = raw[..., 0] + 1j * raw[..., 1]
    boundary = [0] + ([nx // 2] if nx % 2 == 0 else [])
    for j in range(ny):
        for k in range(nz):
            for i in boundary:
                np.testing.assert_array_equal(half[:, j, k, i], half[:, -j % ny, -k % nz, i].conj())
    np.testing.assert_array_equal(half[:, 0, 0, 0], 0.0)
    fields = np.fft.irfftn(half.transpose(0, 4, 2, 1, 3), s=(nz, ny, nx), axes=(2, 3, 4))
    fields *= np.sqrt(nx * ny * nz)
    b = fields.reshape(size, -1).T
    n = nx * ny * nz
    lap = np.zeros((n, n))
    indices = np.arange(n).reshape(nz, ny, nx)
    for axis in range(3):
        for shift in (-1, 1):
            lap[np.arange(n), np.roll(indices, shift, axis=axis).ravel()] += 1.0
        lap[np.arange(n), np.arange(n)] -= 2.0
    expected = np.kron(np.eye(3), -lap / 0.7**2)
    error = np.max(np.abs(b @ b.T - expected))
    np.testing.assert_allclose(b @ b.T, expected, rtol=2e-13, atol=2e-13)
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", default="1,2,3,5", help="comma-separated MPI process counts")
    args = parser.parse_args()
    ranks = [int(n) for n in args.ranks.split(",")]
    if any(n <= 0 for n in ranks):
        parser.error("MPI process counts must be positive")
    compiler, launcher = shutil.which("mpicxx"), shutil.which("mpirun")
    if not compiler or not launcher:
        parser.error("mpicxx and mpirun are required")
    repo = Path(__file__).resolve().parents[2]
    source = (repo / "src/mpi/SELM_Eulerian_Period.cpp").read_text()
    names = ["prepare_halo", "distribute_head", "distribute_tail", "distribute_head_p",
             "u2uAsterisk", "uAsterisk2u", "div", "gthm_scale", "prepare_gthm",
             "gthm_symmetrize", "gthm_generate"]
    methods = [extract(source, name) for name in names]
    prototypes = "\n".join(m.split("{", 1)[0].replace("Eulerian_Period::", "") + ";" for m in methods)
    prototypes = prototypes.replace("void distribute_tail(double *in,int many)", "void distribute_tail(double *in,int many=1)")
    code = PREAMBLE + prototypes + "\n};\n" + "\n\n".join(methods) + MAIN
    version = subprocess.run([launcher, "--version"], check=True, text=True, capture_output=True).stdout
    launch_args = []
    if "Open MPI" in version or "OpenRTE" in version:
        launch_args.append("--oversubscribe")
        if os.geteuid() == 0:
            launch_args.append("--allow-run-as-root")
    with tempfile.TemporaryDirectory(prefix="selm_mpi_") as tmp:
        tmp = Path(tmp)
        cpp, exe = tmp / "mpi_helpers.cpp", tmp / "mpi_helpers"
        cpp.write_text(code)
        subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", str(cpp), "-o", str(exe)], check=True)
        for count in ranks:
            for shape in [(4, 2, 3), (5, 4, 2), (1, 3, 2), (2, 1, 1)]:
                output = tmp / "spectrum.bin"
                command = [launcher, *launch_args, "-np", str(count), str(exe), *map(str, shape), str(output)]
                subprocess.run(command, check=True, timeout=60)
                error = covariance(output, shape)
                print(f"  Hermitian pairs and exact three-component covariance PASS (max error {error:.3e})", flush=True)


if __name__ == "__main__":
    main()
