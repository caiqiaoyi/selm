#include "SELM.cuh"
#include <mpi.h>
#include <stdio.h>
#include <exception>
using namespace SELM;
int main(int argc, char **argv){
    MPI_Init(&argc, &argv);
    int nprocs, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if(nprocs != 1){
        if(!rank) fprintf(stderr,"The CUDA version requires exactly one MPI process.\n");
        MPI_Finalize();
        return 1;
    }
    try{
        Selm selm;
        selm.initial();
        selm.run();
        selm.final();
    }catch(const std::exception &e){
        fprintf(stderr,"SELM: %s\n",e.what());
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    MPI_Finalize();
}
