#include "SELM.cuh"
#include "SELM_ParmParse.cuh"
#include "SELM_Eulerian_Period.cuh"
#include "SELM_Lagrangian_LAMMPS.cuh"
#include "check.cuh"

#include "lammps.h"
#include "update.h"
#include "domain.h"

#include <climits>
#include <cmath>
#include <ctime>
#include <stdexcept>
#include <string>
#include <mpi.h>

using namespace SELM;
using namespace std;
using namespace LAMMPS_NS;

Selm::Selm(){
    ParmParse pp;
    string LagrangianType,EulerianType;
    pp.load("Model.SELM");
    pp.get("rho",rho);
    pp.get("T",T);
    pp.get("mu",mu);
    pp.get("nsteps",nsteps);
    pp.get("KB",KB);
    pp.get("LagrangianType",LagrangianType);
    pp.get("EulerianType",EulerianType);
    pp.query("flagStochasticDriving",flagStochasticDriving);
	if(pp.query("SELM_Seed",SELM_Seed) && flagStochasticDriving)
        SELM_Seed = 1 + time(nullptr) % 900000000;
    if(SELM_Seed <= 0)
        throw runtime_error("SELM_Seed must be positive");
    if(nsteps < 0 || !isfinite(rho) || rho <= 0 || !isfinite(mu) || mu < 0 ||
       !isfinite(KB) || KB < 0 || !isfinite(T) || T < 0)
        throw runtime_error("Invalid SELM time steps or physical parameters");
    if(LagrangianType=="Lagrangian_LAMMPS"){
        lagrangian = new Lagrangian_LAMMPS();
        lagrangian->selm = this;
		pp.query("saveSkipSimulationData",lagrangian->saveSkipSimulationData);
		pp.query("writeParticalV",lagrangian->writeParticalV);
		pp.query("writeParticalF",lagrangian->writeParticalF);
		pp.query("writeParticalX",lagrangian->writeParticalX);
        deltaT = lagrangian->lmp->update->dt; 
    }else{
        throw runtime_error("Unsupported LagrangianType: " + LagrangianType);
    }
    if(EulerianType=="Eulerian_Period"){
        eulerian = new Eulerian_Period();
        eulerian->selm = this;
        pp.get("numMeshPtsPerDir", eulerian->dim);
    }else{
        throw runtime_error("Unsupported EulerianType: " + EulerianType);
    }
    if(!isfinite(deltaT) || deltaT <= 0)
        throw runtime_error("The LAMMPS time step must be positive");
    long long N = 1;
    for(int d=0; d<3; d++){
        if(eulerian->dim[d] <= 0) throw runtime_error("Mesh dimensions must be positive");
        N *= eulerian->dim[d];
        if(N > INT_MAX/6) throw runtime_error("Mesh exceeds the supported integer index range");
    }
    Domain *domain = lagrangian->lmp->domain;
    if(domain->dimension != 3 || !domain->xperiodic || !domain->yperiodic ||
       !domain->zperiodic || domain->xy != 0 || domain->xz != 0 || domain->yz != 0)
        throw runtime_error("Eulerian_Period requires a three-dimensional orthogonal periodic box");
    double dx = (domain->boxhi[0]-domain->boxlo[0])/eulerian->dim[0];
    for(int d=1; d<3; d++){
        double h = (domain->boxhi[d]-domain->boxlo[d])/eulerian->dim[d];
        if(fabs(h-dx) > 1e-12*dx)
            throw runtime_error("Eulerian_Period requires equal grid spacing in all directions");
    }
}

Selm::~Selm(){
    delete eulerian;
    delete lagrangian;
}

void Selm::initial(){
    lagrangian->initial();
    eulerian->initial();
}

void Selm::final(){
    lagrangian->final();
    eulerian->final();
}

void Selm::compute_f(){
    eulerian->compute_f();
    lagrangian->compute_f();
}

void Selm::run(){
	MPI_Barrier(MPI_COMM_WORLD);
	total_time=-MPI_Wtime();
    for(int i=0; i<nsteps; i++){
        timestep++;
		// printf("\nstep: %d of %d\n", timestep, nsteps);
        // if(timestep == nsteps / 2) total_time=-MPI_Wtime();
		// printf("\rstep: %d of %d", timestep, nsteps);
		// 必须的，一般默认输出\n才会刷新缓冲区
		// fflush(stdout); 
		// 拉格朗日点的更新
        lagrangian->run();
		// 必须确保拉格朗日的更新完成才能进行下一步
		CHECK_RUNTIME(cudaStreamSynchronize(lagrangian->stream));
		// 欧拉的更新和欧拉和拉格朗日的力的计算
        eulerian->run();
        compute_f();
		// 确保当前迭代已完成
		CHECK_RUNTIME(cudaStreamSynchronize(eulerian->stream));
		CHECK_RUNTIME(cudaStreamSynchronize(lagrangian->stream));
    }
	MPI_Barrier(MPI_COMM_WORLD);
	total_time+=MPI_Wtime();
	printf("\n");
	printf("dt: %f\n", deltaT);
	printf("nGpu: 1\n");
	printf("Total time: %fs\n", total_time);
	printf("Total time average: %fs\n", nsteps ? total_time/nsteps : 0.0);
}
