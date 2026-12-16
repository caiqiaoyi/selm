#include "SELM.h"
#include <mpi.h>
#include <stdio.h>
#include <exception>
using namespace SELM;
int main(int argc, char **argv){
    MPI_Init(&argc, &argv);
    try{
        Selm selm;
        selm.initial();
        selm.run();
        selm.final();
    }catch(const std::exception &e){
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD,&rank);
        fprintf(stderr,"SELM: rank %d: %s\n",rank,e.what());
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    MPI_Finalize();
}
