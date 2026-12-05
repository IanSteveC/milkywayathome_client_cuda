
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#if defined(__HIP__)
/* HIP/AMD build (hipcc): the harness only uses the handful of runtime
 * calls below, mapped 1:1 like nbody_hip_compat.h does for the app. */
#include <hip/hip_runtime.h>
#define cudaMalloc               hipMalloc
#define cudaMemcpy               hipMemcpy
#define cudaMemcpyHostToDevice   hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost   hipMemcpyDeviceToHost
#define cudaDeviceSynchronize    hipDeviceSynchronize
#define cudaGetLastError         hipGetLastError
#define cudaSuccess              hipSuccess
#else
#include <cuda_runtime.h>
#endif
extern "C" {
#include "crlibm.h"
}
#include "nbody_cuda_crlibm.cuh"
#include "nbody_cuda_crlibm_exp.cuh"
#include "nbody_cuda_crlibm_atan.cuh"
#if defined(__HIP__)
#  define NB_DEV_NAN() __builtin_nan("")
#else
#  define NB_DEV_NAN() nan("")
#endif
static __device__ double nb_p1_atan(double x){ int u=0; double v=cuda_crlibm_atan_rn(x,&u); return u ? NB_DEV_NAN() : v; }
namespace nbp1 {
#define NB_P1_QUAL __device__
#define fprintf(f, ...) printf(__VA_ARGS__)
#define stderr 0
#define set_model_params(x) ((void)0)
#define boinc_finish(x) ((void)0)
#define pow_rn  cuda_crlibm_pow_rn
#define log_rn  cuda_crlibm_log_rn
#define exp_rn  cuda_crlibm_exp_rn
#define atan_rn nb_p1_atan
#include "nbody_cuda_phase1_integrand.h"
#undef atan_rn
#undef exp_rn
#undef log_rn
#undef pow_rn
#undef boinc_finish
#undef set_model_params
#undef stderr
#undef fprintf
#undef NB_P1_QUAL
}

/* Block geometry of nbCUDAPhase1FunDedupKernel (see its comment): every
 * node needs NB_P1_SLOTS evaluations, a block holds NB_P1_NODES_PER_BLOCK
 * nodes, so a block is NB_P1_SLOTS * NB_P1_NODES_PER_BLOCK threads. The
 * launch sites (runtime API and driver API, which is compiled without the
 * device code) and the kernel must agree, so the numbers live here.
 *
 * AMD: 32 nodes, 480 threads. NVIDIA: 16 nodes, 240 threads. CUDA limits a
 * block to 65536 registers; the linked kernel needs 158 per thread on
 * sm_70 (its out-of-line callees count), so 480 threads fail to launch
 * with "too many resources requested for launch" and phase 1 would
 * silently run on the CPU. 240 threads fit for any register count nvcc
 * can emit (255 max). With 16 nodes a warp holds two slots; slots 2k and
 * 2k+1 always run the same function (potential for slots 0-9, density
 * for 10-14), so warps still do not mix the two. */
#define NB_P1_SLOTS 15
#if defined(__HIP__) || defined(NBODY_HIP_DRIVER_API)
#  define NB_P1_NODES_PER_BLOCK 32
#else
#  define NB_P1_NODES_PER_BLOCK 16
#endif

/* Phase-1 integrand fun(ri, energy) on the GPU, one value per node.
 *
 * fun() combines 29 stencil terms (v1.97 CPU code, nbody_math_funcs.c
 * first_derivative/second_derivative with h = 0.001: centered 5-point
 * stencils when ri >= 2h, forward ones over ri .. ri+4h otherwise, so no
 * probe goes negative). They are only 15 distinct evaluations: the
 * first- and second-derivative stencils probe the same five radii, and
 * the denominator's potential at ri is one of them. Each slot uses the
 * exact radius expression of the CPU stencil, so a shared value is
 * bit-identical to what the duplicate term computes:
 *   centered (ri >= 2h): j = 0..4 -> ri-2h, ri-h, ri, ri+h, ri+2h
 *   forward  (ri <  2h): j = 0..4 -> ri, ri+h, ri+2h, ri+3h, ri+4h
 *   slot s = 5*kind + j, kind 0 = potential(c1), 1 = potential(c2),
 *   2 = density(component per isDark)
 * A block is NB_P1_SLOTS x NB_P1_NODES_PER_BLOCK threads (geometry and
 * the per-vendor node count: see the defines above); thread
 * slot * NODES + ln evaluates slot `slot` for the block's node ln. With
 * 32 nodes on a 32-wide warp, warp s runs slot s: ONE function on ONE
 * component, no divergence. With 16 nodes, or 32 nodes on 64-wide waves,
 * a warp holds slots 2k and 2k+1, which are the same function. The
 * first NODES threads then combine the terms with the exact CPU stencil
 * arithmetic (same coefficients and summation order). Validated
 * bit-exact against the host fun() (the earlier one-warp-per-node kernel
 * evaluated all 29 terms, mixing the three functions in each warp: the
 * same results at less than half the throughput).
 *
 * Each lane picks its (function, component, radius) and then makes ONE
 * call per function, so NB_P1_FLATTEN can inline get_potential and
 * get_density into this kernel. Out of line, get_density is ~22k
 * instructions on gfx1100-gfx1103 and the AMDGPU compiler (ROCm 7.2,
 * clang 21/22) relaxes its far branches through s[30:31] -- the return
 * address -- without saving it: a lane that takes such a branch never
 * returns and the kernel spins forever (seen with Plummer, NFW and
 * General Hernquist dwarfs). Inlined, there is no return address to
 * corrupt.
 *
 * clang's flatten is NOT recursive: it inlines this kernel's direct
 * callees only. UpperIncompleteGammaFunc (called from the inlined
 * get_potential) stays out of line. It is below the short-branch range
 * on every target today; tools/check_hip_longjump.py (run by
 * build_hip.sh and build_hip_win.sh) fails the build if any out-of-line
 * device function ever gets a long jump through its return address.
 *
 * es[] carries a per-node energy, so one launch can hold the nodes of a
 * whole batch of dist_fun integrals (see nbody_mixeddwarf.c). */
#if defined(__HIP__)
#  define NB_P1_FLATTEN __attribute__((flatten))
#else
#  define NB_P1_FLATTEN
#endif
extern "C" __global__ NB_P1_FLATTEN void nbCUDAPhase1FunDedupKernel(
    const double* __restrict__ xs, const double* __restrict__ es, int n,
    nbp1::Dwarf c1, nbp1::Dwarf c2, int isDark,
    double* __restrict__ out)
{
    __shared__ double sv[NB_P1_SLOTS][NB_P1_NODES_PER_BLOCK];
    const int slot = (int) threadIdx.x / NB_P1_NODES_PER_BLOCK;
    const int ln   = (int) threadIdx.x % NB_P1_NODES_PER_BLOCK;
    const int node = (int) blockIdx.x * NB_P1_NODES_PER_BLOCK + ln;
    const double h  = 0.001;

    if (node < n)
    {
        const double ri = xs[node];
        const int centered = (ri >= 2.0 * h);
        const int kind = slot / 5;
        const int j    = slot % 5;
        const nbp1::Dwarf* m = (kind == 0) ? &c1 : (kind == 1) ? &c2 : (isDark ? &c2 : &c1);
        double r;
        if (centered)
        {
            switch (j) {
                case 0:  r = (ri - 2.0 * h); break;
                case 1:  r = (ri - h); break;
                case 2:  r = (ri); break;
                case 3:  r = (ri + h); break;
                default: r = (ri + 2.0 * h); break;
            }
        }
        else
        {
            switch (j) {
                case 0:  r = ri; break;
                case 1:  r = ri + h; break;
                case 2:  r = ri + 2.0 * h; break;
                case 3:  r = ri + 3.0 * h; break;
                default: r = ri + 4.0 * h; break;
            }
        }
        /* one call site per function (far-branch note above) */
        double v;
        if (kind < 2) v = nbp1::get_potential(m, r);
        else          v = nbp1::get_density(m, r);
        sv[slot][ln] = v;
    }
    __syncthreads();
    if (slot != 0 || node >= n) return;

    const double ri = xs[node];
    const double energy = es[node];
    const int centered = (ri >= 2.0 * h);
    double ev[29];
#define NB_P1_SV(kind, j) sv[5 * (kind) + (j)][ln]
    if (centered)
    {
        /* the CPU stencils' term order: first_derivative p1..p4 at
         * ri-2h, ri-h, ri+2h, ri+h; second_derivative p1..p5 at ri+2h ..
         * ri-2h. Here j = 0..4 is ri-2h .. ri+2h. */
        ev[0]  = NB_P1_SV(0, 0); ev[1]  = NB_P1_SV(0, 1); ev[2]  = NB_P1_SV(0, 4); ev[3]  = NB_P1_SV(0, 3);
        ev[4]  = NB_P1_SV(1, 0); ev[5]  = NB_P1_SV(1, 1); ev[6]  = NB_P1_SV(1, 4); ev[7]  = NB_P1_SV(1, 3);
        ev[8]  = NB_P1_SV(0, 4); ev[9]  = NB_P1_SV(0, 3); ev[10] = NB_P1_SV(0, 2); ev[11] = NB_P1_SV(0, 1); ev[12] = NB_P1_SV(0, 0);
        ev[13] = NB_P1_SV(1, 4); ev[14] = NB_P1_SV(1, 3); ev[15] = NB_P1_SV(1, 2); ev[16] = NB_P1_SV(1, 1); ev[17] = NB_P1_SV(1, 0);
        ev[18] = NB_P1_SV(2, 0); ev[19] = NB_P1_SV(2, 1); ev[20] = NB_P1_SV(2, 4); ev[21] = NB_P1_SV(2, 3);
        ev[22] = NB_P1_SV(2, 4); ev[23] = NB_P1_SV(2, 3); ev[24] = NB_P1_SV(2, 2); ev[25] = NB_P1_SV(2, 1); ev[26] = NB_P1_SV(2, 0);
    }
    else
    {
        for (int q = 0; q < 5; ++q)
        {
            ev[q]      = NB_P1_SV(0, q);
            ev[5 + q]  = NB_P1_SV(1, q);
            ev[10 + q] = NB_P1_SV(2, q);
        }
        for (int q = 15; q < 27; ++q) ev[q] = 0.0;   /* unused */
    }
    /* potential at ri for the denominator: centered j = 2, forward j = 0 */
    ev[27] = centered ? NB_P1_SV(0, 2) : NB_P1_SV(0, 0);
    ev[28] = centered ? NB_P1_SV(1, 2) : NB_P1_SV(1, 0);
#undef NB_P1_SV

    /* ---- combine: EXACT transcription of the CPU arithmetic ---- */
    double first_deriv_psi, second_deriv_psi, first_deriv_density, second_deriv_density;
    if (centered)
    {
        double p1, p2, p3, p4, p5;
        /* first_derivative(get_potential, ri, c1/c2): (p1+p2+p3+p4) * inv(12.0*h) */
        p1 = 1.0 * ev[0];  p2 = - 8.0 * ev[1];  p3 = - 1.0 * ev[2];  p4 = 8.0 * ev[3];
        double fd1 = (p1 + p2 + p3 + p4) * ((double) 1.0 / (12.0 * h));
        p1 = 1.0 * ev[4];  p2 = - 8.0 * ev[5];  p3 = - 1.0 * ev[6];  p4 = 8.0 * ev[7];
        double fd2 = (p1 + p2 + p3 + p4) * ((double) 1.0 / (12.0 * h));
        first_deriv_psi = fd1 + fd2;
        /* second_derivative(get_potential, ...): (p1+..+p5) * inv(12.0*h*h) */
        p1 = - 1.0 * ev[8];  p2 = 16.0 * ev[9];  p3 = -30.0 * ev[10]; p4 = 16.0 * ev[11]; p5 = - 1.0 * ev[12];
        double sd1 = (p1 + p2 + p3 + p4 + p5) * ((double) 1.0 / (12.0 * h * h));
        p1 = - 1.0 * ev[13]; p2 = 16.0 * ev[14]; p3 = -30.0 * ev[15]; p4 = 16.0 * ev[16]; p5 = - 1.0 * ev[17];
        double sd2 = (p1 + p2 + p3 + p4 + p5) * ((double) 1.0 / (12.0 * h * h));
        second_deriv_psi = sd1 + sd2;
        /* density derivatives (single component) */
        p1 = 1.0 * ev[18]; p2 = - 8.0 * ev[19]; p3 = - 1.0 * ev[20]; p4 = 8.0 * ev[21];
        first_deriv_density = (p1 + p2 + p3 + p4) * ((double) 1.0 / (12.0 * h));
        p1 = - 1.0 * ev[22]; p2 = 16.0 * ev[23]; p3 = -30.0 * ev[24]; p4 = 16.0 * ev[25]; p5 = - 1.0 * ev[26];
        second_deriv_density = (p1 + p2 + p3 + p4 + p5) * ((double) 1.0 / (12.0 * h * h));
    }
    else
    {
        /* forward stencils, same expressions as the CPU:
         * 1st: (-25 f0 + 48 f1 - 36 f2 + 16 f3 - 3 f4) * inv(12h)
         * 2nd: ( 35 f0 -104 f1 +114 f2 - 56 f3 +11 f4) * inv(12h^2) */
        double fd1 = (-25.0 * ev[0] + 48.0 * ev[1] - 36.0 * ev[2] + 16.0 * ev[3] - 3.0 * ev[4]) * ((double) 1.0 / (12.0 * h));
        double fd2 = (-25.0 * ev[5] + 48.0 * ev[6] - 36.0 * ev[7] + 16.0 * ev[8] - 3.0 * ev[9]) * ((double) 1.0 / (12.0 * h));
        first_deriv_psi = fd1 + fd2;
        double sd1 = (35.0 * ev[0] - 104.0 * ev[1] + 114.0 * ev[2] - 56.0 * ev[3] + 11.0 * ev[4]) * ((double) 1.0 / (12.0 * h * h));
        double sd2 = (35.0 * ev[5] - 104.0 * ev[6] + 114.0 * ev[7] - 56.0 * ev[8] + 11.0 * ev[9]) * ((double) 1.0 / (12.0 * h * h));
        second_deriv_psi = sd1 + sd2;
        first_deriv_density  = (-25.0 * ev[10] + 48.0 * ev[11] - 36.0 * ev[12] + 16.0 * ev[13] - 3.0 * ev[14]) * ((double) 1.0 / (12.0 * h));
        second_deriv_density = (35.0 * ev[10] - 104.0 * ev[11] + 114.0 * ev[12] - 56.0 * ev[13] + 11.0 * ev[14]) * ((double) 1.0 / (12.0 * h * h));
    }

    if (first_deriv_psi == 0.0) first_deriv_psi = 1.0e-6;
    double dsqden_dpsisq = second_deriv_density * ((double) 1.0 / (first_deriv_psi))
        - first_deriv_density * second_deriv_psi * ((double) 1.0 / (((first_deriv_psi) * (first_deriv_psi))));
    double diff = fabs(energy - (ev[27] + ev[28]));
    double denominator;
    if (diff != 0.0) denominator = ((double) 1.0 / (sqrt(diff)));
    else denominator = ((double) 1.0 / (sqrt(fabs(energy - nbp1::potential(ri + 0.0001, &c1, &c2)))));
    out[node] = dsqden_dpsisq * denominator;
}

/* Per-thread variant: harness-only reference kernel, with a per-node
 * energy like the app kernel (the app compiles its own scalar-energy copy
 * only with -DNBODY_PHASE1_FUN_KERNEL, see nbody_cuda.cu). */
extern "C" __global__ void nbCUDAPhase1FunKernel(
    const double* __restrict__ xs, const double* __restrict__ es, int n,
    nbp1::Dwarf c1, nbp1::Dwarf c2, int isDark,
    double* __restrict__ out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nbp1::fun(xs[i], &c1, &c2, es[i], isDark);
}


/* host reference: same header compiled as plain C++ against crlibm */
namespace href {
#define NB_P1_QUAL
#define set_model_params(x) ((void)0)
#define boinc_finish(x) ((void)0)
#include "nbody_cuda_phase1_integrand.h"
#undef boinc_finish
#undef set_model_params
#undef NB_P1_QUAL
}
static double urand(uint64_t* s){ *s ^= *s<<13; *s ^= *s>>7; *s ^= *s<<17; return (double)(*s>>11) * (1.0/9007199254740992.0); }
int main(int argc,char**argv){
    crlibm_init();
    FILE* f=fopen("dwarfs.bin","rb"); std::vector<href::Dwarf> dw; href::Dwarf d;
    while(fread(&d,sizeof(d),1,f)==1) dw.push_back(d); fclose(f);
    printf("loaded %zu dwarfs, sizeof=%zu (nbp1 %zu)\n", dw.size(), sizeof(href::Dwarf), sizeof(nbp1::Dwarf));
    const int N = argc>1 ? atoi(argv[1]) : 20000;
    double *dx,*de,*dob,*dof; cudaMalloc(&dx,N*8); cudaMalloc(&de,N*8); cudaMalloc(&dob,N*8); cudaMalloc(&dof,N*8);
    std::vector<double> xs(N), es(N), ob(N), of(N);
    uint64_t seed=88172645463325252ull;
    long total=0, mism_block=0, mism_fun=0, nan_flag=0, fwd=0; long pair_m[16][16][2]={{{0}}};
    /* component pairs: (i,j) for all i,j incl same-type pairs; isDark both */
    for(size_t i=0;i<dw.size();++i) for(size_t j=0;j<dw.size();++j) for(int isDark=0;isDark<2;++isDark){
        href::Dwarf c1=dw[i], c2=dw[j];
        double scale = c1.scaleLength + c2.scaleLength;
        for(int k=0;k<N;++k){
            double u=urand(&seed);
            /* 15% of nodes below 2h to exercise the forward stencil; rest log-uniform over 1e-3..50*scale */
            xs[k] = (u<0.15) ? urand(&seed)*0.002 : 1e-3*pow(50.0*scale/1e-3, urand(&seed));
        }
        /* energy: psi at a random radius, like dist_fun (energy = potential(r) - v^2/2).
         * The app batches the nodes of many integrals into one launch, each with its own
         * energy: nodes come in runs of 1..400 that share one energy. */
        for(int k=0;k<N;){
            double r0 = 1e-2*pow(20.0*scale/1e-2, urand(&seed));
            double energy = href::potential(r0,&c1,&c2) * (0.2 + 0.8*urand(&seed));
            int run = 1 + (int)(urand(&seed)*400.0);
            for(int q=0;q<run && k<N;++q,++k) es[k]=energy;
        }
        cudaMemcpy(dx,xs.data(),N*8,cudaMemcpyHostToDevice);
        cudaMemcpy(de,es.data(),N*8,cudaMemcpyHostToDevice);
        nbp1::Dwarf n1, n2; memcpy(&n1,&c1,sizeof n1); memcpy(&n2,&c2,sizeof n2);
        nbCUDAPhase1FunDedupKernel<<<(N + NB_P1_NODES_PER_BLOCK - 1) / NB_P1_NODES_PER_BLOCK,
                                     NB_P1_SLOTS * NB_P1_NODES_PER_BLOCK>>>(dx,de,N,n1,n2,isDark,dob);
        if(cudaGetLastError()!=cudaSuccess){ printf("dedup kernel launch failed (block of %d threads)\n", NB_P1_SLOTS * NB_P1_NODES_PER_BLOCK); return 2; }
        nbCUDAPhase1FunKernel<<<(N+127)/128,128>>>(dx,de,N,n1,n2,isDark,dof);
        if(cudaDeviceSynchronize()!=cudaSuccess){ printf("CUDA error\n"); return 2; }
        cudaMemcpy(ob.data(),dob,N*8,cudaMemcpyDeviceToHost); cudaMemcpy(of.data(),dof,N*8,cudaMemcpyDeviceToHost);
        for(int k=0;k<N;++k){
            double h = href::fun(xs[k],&c1,&c2,es[k],isDark);
            total++; if(xs[k]<0.002) fwd++;
            if(std::isnan(ob[k]) || std::isnan(of[k])){ nan_flag++; continue; }   /* atan accurate-phase: host recompute path */
            if(memcmp(&h,&ob[k],8)!=0){ pair_m[i][j][isDark]++; if(mism_block<5) printf("BLOCK mismatch t%d/t%d dark=%d r=%.17g e=%.17g host=%.17g dev=%.17g\n",(int)c1.type,(int)c2.type,isDark,xs[k],es[k],h,ob[k]); mism_block++; }
            if(memcmp(&h,&of[k],8)!=0){ if(mism_fun<5) printf("FUN mismatch t%d/t%d dark=%d r=%.17g host=%.17g dev=%.17g\n",(int)c1.type,(int)c2.type,isDark,xs[k],h,of[k]); mism_fun++; }
        }
    }
    for(size_t i=0;i<dw.size();++i) for(size_t j=0;j<dw.size();++j) for(int q=0;q<2;++q) if(pair_m[i][j][q]) printf("  pair dw[%zu](t%d) dw[%zu](t%d) dark=%d: %ld mismatches\n",i,(int)dw[i].type,j,(int)dw[j].type,q,pair_m[i][j][q]);
    printf("nodes=%ld (forward-stencil nodes=%ld)  nan-flagged=%ld (%.4f%%)  BLOCK mismatches=%ld  FUN mismatches=%ld\n", total,fwd,nan_flag,100.0*nan_flag/total,mism_block,mism_fun);
    return (mism_block||mism_fun)?1:0;
}
