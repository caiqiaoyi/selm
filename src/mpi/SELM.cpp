#include "SELM.h"
#include "SELM_ParmParse.h"
#include "SELM_Eulerian_Period.h"
#include "SELM_Lagrangian_LAMMPS.h"

#include "lammps.h"
#include "update.h"
#include "domain.h"

#include <climits>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fftw3-mpi.h>
#include <stdexcept>
#include <string>

using namespace SELM;
using namespace std;
using namespace LAMMPS_NS;

Selm::Selm(){
	MPI_Comm_rank(MPI_COMM_WORLD,&rank);
	MPI_Comm_size(MPI_COMM_WORLD,&size);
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
    if(pp.query("SELM_Seed",SELM_Seed) && flagStochasticDriving){
        if(!rank) SELM_Seed = 1 + time(nullptr) % (900000000-size);
        MPI_Bcast(&SELM_Seed,1,MPI_INT,0,MPI_COMM_WORLD);
    }
    if(SELM_Seed <= 0 || SELM_Seed > 900000000-size)
        throw runtime_error("SELM_Seed must leave a valid RanMars seed for every rank");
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
    fftw_mpi_init();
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
		// if(!rank) printf("\nstep: %d of %d\n", timestep, nsteps);
		// fflush(stdout);
        lagrangian->run();
        eulerian->run();
        compute_f();
    }
	// if(!rank) printf("\n");
	MPI_Barrier(MPI_COMM_WORLD);
	total_time+=MPI_Wtime();
	if(!rank) {
		printf("process             %d\n",size);
		printf("steps               %d\n",nsteps);
		printf("Elapedtime/s        %.2f\n", total_time);
		printf("TimePerStep/s       %.2f\n\n", nsteps ? total_time/nsteps : 0.0);
	}
}
