/*
 * nbody_cuda_win_sort.cpp
 *
 * Windows/MinGW driver-API build only. Host-side orchestration of the
 * stable 128-bit LSD radix sort that replaces cub::DeviceRadixSort on
 * this build. Up to 16 passes x 8 bits over (Morton128, int) pairs,
 * ascending + stable => output permutation identical to CUB's, so the
 * tree and every downstream bit match the Linux build exactly. Like the
 * CUB call it replaces, it only sorts the key bits from `beginBit` up
 * (whole 8-bit passes, so possibly a few bits more, which cannot change
 * the order the caller relies on: see nbCUDAMortonRecord).
 * Kernels live in the embedded fatbin (nbCUDAWinSort* in nbody_cuda.cu).
 */

#ifdef NBODY_CUDA_DRIVER_API

#include "nbody_cuda_driver_compat.h"
#include <stdio.h>

#define NB_WSORT_CHUNK 1024

size_t nbWinRadixSortQueryTemp(int nbody) {
    size_t nBlocks = ((size_t)nbody + NB_WSORT_CHUNK - 1) / NB_WSORT_CHUNK;
    return 256u * nBlocks * sizeof(unsigned int);
}

CUresult nbWinRadixSortPairs(void* d_keys_in, void* d_keys_out,
                             void* d_vals_in, void* d_vals_out,
                             void* d_temp, size_t tempBytes,
                             int nbody, int beginBit, CUstream stream) {
    if (nbCudaLoadModule()) return CUDA_ERROR_NOT_INITIALIZED;
    const unsigned nBlocks = (unsigned)((nbody + NB_WSORT_CHUNK - 1) / NB_WSORT_CHUNK);
    const int total = (int)(256u * nBlocks);
    if (tempBytes < (size_t)total * sizeof(unsigned int)) return CUDA_ERROR_INVALID_VALUE;

    /* Passes firstPass..15 cover key bits 8 * firstPass and up. */
    int firstPass = (beginBit > 0) ? beginBit / 8 : 0;
    if (firstPass > 15) firstPass = 15;
    const int nPass = 16 - firstPass;

    /* CUB semantics: input in (keys_in, vals_in), result in (keys_out,
     * vals_out). The passes ping-pong between the two buffer pairs: an
     * odd number of them starting from IN ends in OUT; for an even
     * number, seed OUT with a DtoD copy and start from there. */
    void* kA = d_keys_in;  void* vA = d_vals_in;    /* current in */
    void* kB = d_keys_out; void* vB = d_vals_out;   /* current out */
    if ((nPass & 1) == 0) {
        CUresult e;
        e = cuMemcpyDtoDAsync((CUdeviceptr)(uintptr_t)d_keys_out,
                              (CUdeviceptr)(uintptr_t)d_keys_in,
                              (size_t)nbody * 16u, stream);
        if (e != CUDA_SUCCESS) return e;
        e = cuMemcpyDtoDAsync((CUdeviceptr)(uintptr_t)d_vals_out,
                              (CUdeviceptr)(uintptr_t)d_vals_in,
                              (size_t)nbody * sizeof(int), stream);
        if (e != CUDA_SUCCESS) return e;
        kA = d_keys_out; vA = d_vals_out;
        kB = d_keys_in;  vB = d_vals_in;
    }

    for (int pass = firstPass; pass < 16; ++pass) {
        nbLaunch(nbfn_nbCUDAWinSortHistKernel, nBlocks, 256, 0, stream,
                 kA, nbody, pass, d_temp);
        if (nb_last_launch_err != CUDA_SUCCESS) return nb_last_launch_err;
        nbLaunch(nbfn_nbCUDAWinSortScanKernel, 1, 256, 0, stream,
                 d_temp, total);
        if (nb_last_launch_err != CUDA_SUCCESS) return nb_last_launch_err;
        nbLaunch(nbfn_nbCUDAWinSortScatterKernel, nBlocks, 256, 0, stream,
                 kA, vA, kB, vB, nbody, pass, d_temp);
        if (nb_last_launch_err != CUDA_SUCCESS) return nb_last_launch_err;
        void* t;
        t = kA; kA = kB; kB = t;
        t = vA; vA = vB; vB = t;
    }
    /* the last pass wrote (keys_out, vals_out), now kA */
    return CUDA_SUCCESS;
}

#endif /* NBODY_CUDA_DRIVER_API */
