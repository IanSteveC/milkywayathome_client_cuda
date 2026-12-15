/*
 * CUDA backend for the milkyway nbody application.
 *
 * Phase 0: scaffolding for the dispatch path.
 * Phase 1: real device buffer allocation + H2D / D2H marshalling.
 * Phase 2+: kernel launchers and the per-step entry points.
 *
 * Includes are deliberately minimal: only nbody_cuda.h /
 * nbody_cuda_buffers.h (which forward-declare everything they need)
 * and the CUDA runtime header. Pulling in nbody_types.h or
 * milkyway_math.h here drags in inline asm and GCC builtins from the
 * openpa/milkyway header chain that nvcc segfaults on. Field-level
 * access to NBodyCtx/NBodyState happens in the plain-C wrapper
 * (nbody_cuda_host.c), which marshals into the POD interfaces below.
 */

#include "nbody_cuda.h"
#include "nbody_cuda_buffers.h"

#if NBODY_CUDA

#if !defined(__HIP__) && !defined(NBODY_CUDA_DRIVER_API)
#include <cuda_runtime.h>
#endif

/* ----- launch indirection for the Windows driver-API host pass -----
 * On the native nvcc/hipcc builds these macros expand to the exact
 * <<< >>> launches this file always had (bit-identical codegen). The
 * MinGW driver-API host pass (NBODY_CUDA_DRIVER_API) gets
 * cuLaunchKernel-based versions from nbody_cuda_driver_compat.h. */
#ifndef NBODY_CUDA_DRIVER_API
  #define NB_LAUNCH(kern, grid, block, ...) \
      kern<<<(grid), (block)>>>(__VA_ARGS__)
  #define NB_LAUNCH_S(kern, grid, block, shmem, stream, ...) \
      kern<<<(grid), (block), (shmem), (stream)>>>(__VA_ARGS__)
#else
  #include "nbody_cuda_driver_compat.h"
#endif

#include <cstdlib>
#include <cstdio>
#include <climits>
#include <cstring>
#include <time.h>

/* The native Windows HIP SDK (hipcc --genco) parses this TU against the
 * MSVC UCRT headers, which have no clock_gettime. Only the host-side
 * Morton profiling path calls it; map it onto timespec_get. */
#if defined(_MSC_VER) && !defined(CLOCK_MONOTONIC)
#  define CLOCK_MONOTONIC 1
static inline int clock_gettime(int, struct timespec* ts)
{
    return timespec_get(ts, TIME_UTC) ? 0 : -1;
}
#endif

/* Thrust + CUB for deterministic sorting in the Morton-code buildTree
 * path. CUB's DeviceRadixSort::SortPairs (with a Morton128 decomposer)
 * gives us radix-sort speed on a 128-bit composite key, with a
 * pre-allocated workspace so we don't pay a cudaMalloc per sort.
 *
 * milkyway_config.h (pulled in transitively via nbody_cuda.h) defines
 * `PACKED` as `__attribute__((packed))`. CUB's block_radix_rank.cuh
 * uses `PACKED` as a loop variable name, so the macro mangles its
 * declaration. We don't use PACKED in this TU; undef it before
 * including thrust/CUB. */
#ifdef PACKED
#  undef PACKED
#endif
#if defined(__HIP__)
/* HIP/AMD build: nbody_hip_compat.h maps the cuda* host API to hip*
 * and provides a cub::DeviceRadixSort shim backed by rocPRIM (which
 * has decomposer support; hipCUB in ROCm 7.2 does not). thrust is
 * not needed — the CUB/rocPRIM path replaced the old thrust sort. */
#  include "nbody_hip_compat.h"
#elif !defined(NBODY_CUDA_DRIVER_API)
#  include <thrust/sort.h>
#  include <thrust/device_ptr.h>
#  include <thrust/execution_policy.h>
#  include <cub/device/device_radix_sort.cuh>
#  include <cuda/std/tuple>
#endif

/* Vendored crlibm log_rn for __device__ use. Matches CPU's mw_log()
 * bit-for-bit so per-step rounding errors don't compound chaotically.
 * Single-TU header; only included here. */
#ifndef NBODY_CUDA_DRIVER_API
#include "nbody_cuda_crlibm.cuh"   /* __device__ only */
#endif

/* nbody_types.h's NBODY_SUCCESS/NBODY_ERROR aren't visible here (we
 * can't include that header from the .cu translation unit). The values
 * are stable bit-flags in the public enum, so we mirror them locally. */
#define NBODY_CUDA_SUCCESS 0
#define NBODY_CUDA_ERROR   2     /* matches NBODY_ERROR == (1 << 1) */

/* Full-warp mask for the *_sync warp intrinsics. CUDA wants a 32-bit
 * mask (identical literal to before -- zero codegen change); HIP's
 * builtins statically require a 64-bit mask type. On wave32 RDNA only
 * the low 32 bits are meaningful, so the value is the same. */
#if defined(__HIP__)
/* Wavefront width is a per-arch compile-time property on AMD:
 * 32 on RDNA (gfx10/11/12), 64 on GCN/CDNA (gfx906/908/90a). Each
 * --offload-arch gets its own device pass, so the macro below is
 * correct per code object. The per-lane tree walk's RESULTS are
 * warp-width agnostic (each lane accumulates exactly the cells it
 * accepts, in tree-DFS order; group votes only steer traversal), so
 * wave64 targets compute the same bits as wave32/CUDA. */
/* ROCm 7 removed __AMDGCN_WAVEFRONT_SIZE__; the per-target FAMILY
 * macros are the reliable compile-time signal: __GFX9__ covers all
 * wave64 hardware (GCN Vega + CDNA: gfx906/908/90a/942), GFX10+
 * (RDNA) compiles wave32 under HIP. Host pass defines neither; the
 * placeholder is never used (all NBODY_GPU_WARPSIZE uses are in
 * device code). */
#  if defined(__GFX9__)
#    define NBODY_GPU_WARPSIZE 64
#  elif defined(__AMDGCN__)
#    define NBODY_GPU_WARPSIZE 32   /* GFX10/11/12 = RDNA wave32 */
#  else
#    define NBODY_GPU_WARPSIZE 32   /* host pass: unused placeholder */
#  endif
#  define NBODY_WARP_MASK_T   unsigned long long
#  define NBODY_WARP_FULLMASK ((NBODY_GPU_WARPSIZE == 64) ? ~0ull : 0xFFFFFFFFull)
#else
#  define NBODY_GPU_WARPSIZE  NBODY_CUDA_WARPSIZE   /* 32 */
#  define NBODY_WARP_MASK_T   unsigned int
#  define NBODY_WARP_FULLMASK 0xFFFFFFFFu
#endif

/* Cross-workgroup synchronized loads for the NaN-marker readiness
 * protocol in Summarization/QuadMoments (writer: data -> threadfence
 * -> ready-flag). On NVIDIA, -Xptxas -dlcm=cv makes EVERY load bypass
 * L1, so seeing the flag implies the data reads are also L2-fresh. On
 * AMD there is no global-bypass flag and the per-CU L0 can hold a
 * stale data line pulled in before the writer finished -- the flag
 * (L0 miss) can be ready while the data (L0 hit) is stale. Volatile
 * loads compile to GLC/DLC=1 on gfx10+ (bypass L0/L1, read L2) which
 * restores the implication. CUDA expansion is a plain read: zero
 * codegen change there. */
#if defined(__HIP__)
#  define NBODY_SYNC_LOADD(arr, idx) (*(volatile const double*) &(arr)[idx])
#  define NBODY_SYNC_LOADI(arr, idx) (*(volatile const int*)    &(arr)[idx])
#else
#  define NBODY_SYNC_LOADD(arr, idx) ((arr)[idx])
#  define NBODY_SYNC_LOADI(arr, idx) ((arr)[idx])
#endif

/* Quiet NaN for the device-side readiness/"missing" sentinels. HIP's
 * device nan() (__clang_hip_math.h in the Windows HIP SDK 7.2, clang 21)
 * builds the bits with `0xFFF << 51` on a 32-bit int -- undefined
 * behaviour, and clang drops the stores entirely. The sentinels then
 * never appear, cells are read before they are ready, and quadrupole
 * moments come out wrong and different every run. __builtin_nan("")
 * is the same 0x7FF8000000000000 a correct nan("") returns. */
#if defined(__HIP__)
#  define NB_DEV_NAN() __builtin_nan("")
#else
#  define NB_DEV_NAN() nan("")
#endif

/* Wrap a cudaError_t check: log the error site and return CUDA_ERROR
 * if the call failed. Used inside the alloc/upload paths so a single
 * failed CUDA call cleanly aborts the operation. */
#define CUDA_CHECK(call) do {                                         \
    cudaError_t _err = (call);                                        \
    if (_err != cudaSuccess) {                                        \
        fprintf(stderr, NBODY_GPU_TAG " %s:%d: %s -> %s\n",             \
                __FILE__, __LINE__, #call, cudaGetErrorString(_err)); \
        return NBODY_CUDA_ERROR;                                      \
    }                                                                 \
} while (0)

/* ----- Opaque types referenced by NBodyState (nbody_types.h) ----- */

/* Phase 0 placeholders; will grow as real CUDA state is added. */
struct NBodyCUDAContext { int deviceId; };
struct NBodyCUDAKernels { int placeholder; };

/* Octree fanout — each cell has up to 8 children. Matches NSUB in
 * the OpenCL kernel header. */
#define NBODY_CUDA_NSUB 8

/* Maximum tree depth.
 *
 * History: was 26 (matching MAXDEPTH in nbody_kernels.cl). That cap is
 * the long-WU CPU↔GPU divergence root cause: when two bodies share an
 * octant at the cap, buildTree DROPS one body (errorCode=1) and the
 * simulation silently continues with nbody-1 bodies. The CPU tree
 * (nbody_tree.c nbLoadBody) has no depth cap — it subdivides until
 * the body finds a free slot. One dropped body = real physics
 * divergence, then Lyapunov amplification takes it to O(1e-4..1)
 * by end of run. Short WUs never exceed depth 25, which is why they
 * are CPU↔GPU bit-identical while deep-tree WUs (long evolution,
 * heavy LMC → dense central cluster) diverge.
 *
 * Now 41 — the maximum the 128-bit Morton key resolves (42 bits/axis,
 * octant extraction valid for depth 0..41). Trees that deep have cell
 * sizes ~rsize/2^41 ≈ 1e-10 kpc; no realistic WU reaches it. WUs that
 * never exceeded the old cap build byte-identical trees, so their
 * results are unchanged. */
#ifndef NBODY_CUDA_MAXDEPTH
  #define NBODY_CUDA_MAXDEPTH 41
#endif

/* On-device tree status struct. Mirrors the OpenCL TreeStatus layout
 * (nbody_kernels.cl uses _treeStatus->{radius, bottom, blkCnt, doneCnt,
 * maxDepth, errorCode, assertionLine}). Kept POD so the host can
 * cudaMemcpy a fresh value in to reset between steps. */
struct NBodyCUDATreeStatus
{
    double radius;        /* root cell half-side */
    int    bottom;        /* lowest used cell index (grows downward in node array) */
    int    blkCnt;        /* atomic counter used by boundingBox to detect last block */
    int    doneCnt;       /* atomic counter used during summarization completion */
    int    maxDepth;      /* observed deepest tree depth */
    int    errorCode;     /* non-zero on assertion failure */
    int    assertionLine; /* loop-guard code (6/7/8). Only the guards write it, so a
                           * later errorCode cannot hide that a loop was cut short */
    int    _pad;          /* keep alignment stable across host & device */
};

/* One node of the depth-first ("flat") tree the force walk reads. A
 * body takes one 64-byte slot; a cell takes two, the second holding its
 * six quadrupole moments (as doubles), and is followed directly by its
 * first child. `next` is the index of the first node after the node's
 * subtree, so the walk needs no stack (descend = index + 2, skip = next). */
struct NBFlatNode
{
    double x, y, z;       /* body position / cell centre of mass */
    double mass;
    double rc2;           /* cell opening radius squared; 0 for a body */
    int    next;          /* first node after this node's subtree */
    int    body;          /* body index, or -1 for a cell */
    int    eps2idx;       /* body softening index (v1.97); -1 for a cell */
    int    pad0;          /* cell: 1 if the quadrupole term applies (all six
                           * moments non-NaN, quadrupole run); else 0 */
    double pad1;
};

/* What the walk's accept/open test reads for a node (same index as
 * NBFlatNode): the position as integers and the opening radius as two
 * single-precision bounds, so that the test needs no double-precision
 * arithmetic unless the node lies within a few integer units of its
 * opening radius (FP64 is 8 to 25 times slower than FP32 on consumer
 * GPUs). See nbFlatWalkBounds and nbCUDAForceFlatKernel. 32 bytes. */
struct NBFlatWalk
{
    int   ix, iy, iz;     /* floor(position * NB_FW_SCALE(root cell edge)) */
    float tLo;            /* integer-space r^2 <  tLo: certainly inside the opening radius */
    float tHi;            /* integer-space r^2 >= tHi: certainly outside it (0 for a body) */
    int   next;           /* as NBFlatNode */
    int   body;           /* as NBFlatNode */
    int   pad;
};

/* Integer units per length unit. Positions lie within half a root cell
 * edge of the origin, so the integers stay inside (-2^30, 2^30) and the
 * difference of two of them fits an int. */
#define NB_FW_SCALE(edge)  (2145386496.0 / (edge))      /* 2^31 (1 - 2^-10) / edge */
#define NB_FW_LIMIT        1073741824.0                 /* 2^30 */
#define NB_FW_RC_MAX       1099511627776.0              /* 2^40 units */
#define NB_FW_NEVER        3.0e38f                      /* above any integer-space r^2 (< 2^64) */

/* Launch shapes of the flat-walk kernels (host and device code). */
#ifndef NB_FF_BLOCK
#define NB_FF_BLOCK     64     /* nbCUDAForceFlatKernel: threads = bodies per block */
#endif
#ifndef NB_FF_CAP
#define NB_FF_CAP       16     /* nbCUDAForceFlatKernel: interaction-list entries per thread */
#endif
/* The list is the kernel's only shared memory and must stay at 4 KB per
 * 64-thread block. A Radeon compute unit has 64 KB of it and 32 wave
 * slots (wave32), so 2 KB per wave is the most that never makes shared
 * memory the limit on blocks in flight; past it the block dispatcher
 * stalls. Measured, same kernel, ms per step on RX 9060 XT / RX 6800 XT:
 * 4096 bytes 12.7 / 3.32; 4608 bytes 14.2; 8192 bytes 15.1 / 3.50 (8192
 * is only as fast as 4096 when the kernel also reserves 176 / 120 vector
 * registers per wave, which AMD's OpenCL compiler does and hipcc does
 * not).
 *
 * NVIDIA has no such limit, but the same shape is also the best one
 * measured there. A100, ms per step in this kernel (40k bodies), block x
 * list: 64x16 1.363; 64x8 1.382; 64x32 1.417; 64x64 1.604; 32x16 1.318;
 * 128x16 1.437; 256x16 1.524; 32x32 1.553. 32x16 does not carry over to
 * a shared card (8 tasks under MPS: 1029 tasks/h against 1044), so the
 * values stay as they are. The kernel is bound by its FP64 arithmetic
 * there (time is inversely proportional to the SMs it may use; 73% of it
 * is the evaluation loop, whose warps are 92% full, 77% in the
 * quadrupole part), not by memory: reading the tree through the L1
 * cache (__ldg) changes nothing. Nor does computing the reciprocal of
 * rSq once for its two divisions (nvcc expands each a / b into a
 * reciprocal by Newton steps and an FMA correction): 1.363 both ways.
 * -DNB_FF_BLOCK / -DNB_FF_CAP (and -DNB_FF_ALLOW_BIG_LIST for lists over
 * 4 KB) are for such measurements only. */
#if !defined(NB_FF_ALLOW_BIG_LIST) && NB_FF_BLOCK * NB_FF_CAP * 4 > 4096
#  error "nbCUDAForceFlatKernel: keep the interaction list within 4 KB per block"
#endif
#define NB_SCAN_THREADS 256    /* nbCUDAFlatScanKernel: threads = bodies per block; a multiple of 32 */

/* Loop guards. A kernel that never returns does more harm on a shared
 * card than a failed task: on AMD the other tasks' kernels wait behind
 * it, and so does the desktop if the card drives one. Every kernel loop
 * whose exit depends on device data is therefore bounded, and reports
 * through errorCode (the host fails the run on these codes):
 *   6  flat force walk: a node's `next` index does not move forward
 *   7  summarization: a child cell never became ready
 *   8  quadrupole moments: a child cell never became ready
 * NB_SPIN_LIMIT is the number of consecutive unsuccessful polls of one
 * child. A legitimate wait is short: the grid is sized so that a child
 * is always in the same block or in an earlier one (nbCUDASpinGrid),
 * never in a block that is still waiting for room on the card. The
 * guards are the backstop for whatever else may stop a block. */
#define NB_SPIN_LIMIT       (1 << 28)
#define NB_SLOW_STEP_SECONDS 5.0   /* host: a step that waits longer checks the guards */
#define NB_ERR_WALK_ORDER   6
#define NB_ERR_SUMM_STALLED 7
#define NB_ERR_QUAD_STALLED 8

/* 128-bit Morton key, used by NBODY_BUILDTREE_MORTON path. Defined
 * here (rather than next to the kernels that use it) because
 * nbCUDATreeBuffersAlloc needs the full type for the CUB
 * DeviceRadixSort temp-storage query. */
struct __align__(16) Morton128
{
    unsigned long long lo;
    unsigned long long hi;
};

/* Strict less-than for Morton128 — used as the thrust::sort_by_key
 * comparator (legacy fallback path). Host+device so thrust can
 * specialise on either side. */
struct Morton128Less
{
    __host__ __device__ __forceinline__
    bool operator()(const Morton128& a, const Morton128& b) const
    {
        return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
    }
};

/* Decomposer for cub::DeviceRadixSort::SortPairs. Tuple order is
 * (hi, lo) — most-significant first. CUB's radix-sort treats the
 * tuple as a packed key with hi as MSDs, lo as LSDs. rocPRIM (used
 * via the cub:: shim in the HIP build) follows the same convention
 * but expects its own tuple type. */
/* Morton build bookkeeping sizes (see nbCUDAMortonLevelsKernel). */
#define NB_LVL_N         (NBODY_CUDA_MAXDEPTH + 3)   /* entries per half of d_lvlState */
#define NB_MORTON_GRAPHS 48                          /* captured (levels, launches) graphs kept */

#if !defined(NBODY_CUDA_DRIVER_API)  /* CUB/rocPRIM only */
struct Morton128Decomposer
{
#if defined(__HIP__)
    __host__ __device__ __forceinline__
    ::rocprim::tuple<unsigned long long&, unsigned long long&>
    operator()(Morton128& key) const
    {
        /* rocprim::tuple's reference constructor is explicit, so no
         * braced copy-init here. */
        return ::rocprim::tuple<unsigned long long&, unsigned long long&>(key.hi, key.lo);
    }
#else
    __host__ __device__ __forceinline__
    ::cuda::std::tuple<unsigned long long&, unsigned long long&>
    operator()(Morton128& key) const
    {
        return {key.hi, key.lo};
    }
#endif
};
#endif /* !NBODY_CUDA_DRIVER_API (decomposer) */

/* Phase 1: real device-side body storage in struct-of-arrays layout.
 * Phase 4: extended with Barnes-Hut tree storage.
 * Mirrors the OpenCL NBodyBuffers (nbody_types.h:197-248). All
 * pointers are device addresses; never dereferenced from host code.
 *
 * Body buffers (always allocated by nbCUDABuffersAlloc):
 *   pos/vel/acc/masses sized to `nbody` for exact-mode use, or to
 *   `nNode + 1` for tree-mode use (so cells reuse the same storage).
 *
 * Tree buffers (allocated separately by nbCUDATreeBuffersAlloc):
 *   tree node arrays, atomic CAS scratch, bounding-box per-SM scratch. */
struct NBodyCUDABuffers
{
    int nbody;             /* number of real bodies */
    int nNode;             /* tree-node capacity (0 if tree not allocated) */
    int numSMs;            /* device SM count, used to size BB reduction */
    int useQuad;           /* whether quadrupole buffers are present */

    /* Body / cell SoA. Sized nbody (exact) or nNode+1 (tree). */
    double* d_posX;
    double* d_posY;
    double* d_posZ;

    double* d_velX;        /* nbody only — cells have no velocity */
    double* d_velY;
    double* d_velZ;

    double* d_accX;        /* nbody only — cells have no acceleration */
    double* d_accY;
    double* d_accZ;

    double* d_masses;      /* sized nbody (exact) or nNode+1 (tree) */

    /* v1.97 per-type softening (mirrors CPU nbGravity / ctx->eps2).
     * d_eps2idx: per-index softening row/column (Body.eps2Index), sized
     * like d_masses; cells (index >= nbody) are -1 and are never looked
     * up: any interaction with a cell uses eps2Min, as on the CPU.
     * d_eps2: the eps2Size x eps2Size matrix, row-major as in ctx->eps2,
     * allocated for NBODY_CUDA_EPS2_MAX_TYPES^2 entries. A pair (q, p)
     * reads d_eps2[q * eps2Size + p] (q = source node, p = target). */
    int*    d_eps2idx;
    double* d_eps2;
    int     eps2Size;
    double  eps2Min;

    /* Tree-side buffers. NULL when not allocated. */
    double* d_minX;        /* per-SM bounding-box reduction scratch */
    double* d_minY;
    double* d_minZ;
    double* d_maxX;
    double* d_maxY;
    double* d_maxZ;

    int*    d_start;       /* per-cell start index (size nNode+1) */
    int*    d_count;       /* per-cell body count (size nNode+1) */
    int*    d_sort;        /* sort permutation (size nbody) */
    int*    d_child;       /* NSUB children per node (size NSUB*(nNode+1)) */
    double* d_critRadii;   /* per-cell opening criterion radius (size nNode+1) */

    double* d_quadXX;      /* quadrupole moments (each size nNode+1) */
    double* d_quadXY;
    double* d_quadXZ;
    double* d_quadYY;
    double* d_quadYZ;
    double* d_quadZZ;

    /* Mega-pack: 16 doubles = 128 bytes per index, exactly one V100
     * L2 cache line. Layout:
     *   [0..2]  posX, posY, posZ
     *   [3]     mass
     *   [4]     critRadii  (rc^2 for cells, 0 for bodies)
     *   [5..10] quad XX, XY, XZ, YY, YZ, ZZ  (0 for bodies)
     *   [11..15] padding
     * Populated by nbCUDACellPackKernel after QuadMoments (so all
     * components are settled). ForceTree reads pos+mass, critRadii,
     * AND quad for cell n from the SAME cache line — eliminates the
     * 3 separate cache-line loads (pmPacked + critRadii + qPacked)
     * the prior two-pack scheme had. Sized (nNode+1) * 16 doubles
     * (~10 MB for 80K cells). */
    double* d_cellPacked;

    struct NBodyCUDATreeStatus* d_treeStatus;  /* size 1 */

    /* ----- Morton-based deterministic buildTree scratch -----
     * Allocated alongside other tree buffers in nbCUDATreeBuffersAlloc.
     * Always allocated (small footprint) so the path is available at
     * runtime; Morton is now the default tree builder. */
    Morton128* d_morton;              /* per-body 128-bit Morton key, size nbody */
    int*    d_sortedIdx;              /* sort permutation, size nbody */
    int     sortedIdxValid;           /* 1 when the last tree build was Morton
                                       * (d_sortedIdx holds this step's order) */

    /* forceTree interaction lists (allocated by the launcher) */
    int*    d_ilist;
    size_t  ilistInts;

    /* ----- Flat (depth-first) tree for the per-body force walk -----
     * The Morton build records, for every cell, the range of sorted
     * bodies it covers and its position in the chain of cells that
     * start at the same body; a prefix sum over the sorted bodies then
     * gives every node's depth-first index in closed form (see
     * nbCUDAFlatPackKernel). */
    int*    d_flatLo;                 /* per cell: first sorted body, size nNode+1 */
    int*    d_flatHi;                 /* per cell: one past last sorted body */
    int*    d_flatP;                  /* per cell: # ancestors starting at the same body */
    int*    d_flatS;                  /* per sorted body: # cells starting there, size nbody */
    int*    d_flatPresent;            /* per sorted body: 1 if it is in the tree */
    int*    d_flatT;                  /* exclusive prefix sum of 2*S+present, size nbody+1;
                                       * then [nbody+1] = 1 if the integer walk test is off */
    struct NBFlatNode* d_flatNodes;   /* depth-first node array: one slot per body, two per
                                       * cell (node, then its quadrupole moments) */
    struct NBFlatWalk* d_flatWalk;    /* walk test data, same indexing as d_flatNodes */
    int     flatValid;                /* 1 when d_flatNodes holds this step's tree */

    /* Per-level work queues, double-buffered. Max cells per level is
     * bounded by nbody (a level can't have more cells than bodies) and
     * by nNode - nbody (total cell budget). Size at nbody for safety. */
    int*    d_lvlInCells;
    int*    d_lvlInStart;
    int*    d_lvlInEnd;
    int*    d_lvlOutCells;
    int*    d_lvlOutStart;
    int*    d_lvlOutEnd;

    /* CUB DeviceRadixSort scratch (opt #23). ComputeMorton writes to
     * the *Scratch arrays; CUB sorts those into d_morton/d_sortedIdx
     * with d_sortTempStorage as workspace. Pre-allocated (sized at
     * tree-buffers init time), so no per-step cudaMalloc. */
    Morton128* d_mortonScratch;       /* sized as d_morton */
    int*       d_sortedIdxScratch;    /* sized as d_sortedIdx */
    void*      d_sortTempStorage;     /* size queried via CUB */
    size_t     sortTempBytes;

    /* CUDA-graph capture for the Morton tree-build pipeline (opt #24).
     * Captured ONCE on the first nbCUDABuildTreeMorton call and
     * replayed every subsequent step, eliminating the ~50 launches'
     * worth of host-side launch overhead per build. mortonStream is
     * dedicated to the captured ops; we cudaStreamSynchronize after
     * each cudaGraphLaunch so the rest of the per-step pipeline
     * (still on the default stream) sees the new tree. */
    cudaStream_t   mortonStream;
    /* One captured graph per (levels, launches) pair in use, captured
     * the first time the pair is needed. The build sorts only the key
     * bits and issues only the launches the tree needs: see
     * nbCUDABuildTreeMorton. */
    struct NBMortonGraph
    {
        int levels, launches;           /* what the graph was captured for */
        cudaGraph_t     graph;
        cudaGraphExec_t exec;
    }              mortonGraphs[NB_MORTON_GRAPHS];
    int            mortonGraphCount;
    int            mortonGraphNext;     /* slot to reuse when the table is full */
    int            mortonLevels;        /* key levels to sort / split in the next build */
    int            mortonLaunches;      /* level-kernel launches in the next build */
    int            mortonCleared;       /* this step's build reset the cell fields
                                         * (mass/start/quad "not ready" markers) */
    int*           d_lvlState;          /* 2 * NB_LVL_N ints: cells queued per level,
                                         * then the level each launch starts at */
    int*           h_lvlState;          /* pinned host copy, written by the graph */

    /* opt #8 elaborate — pinned host buffer + async D2H stream for
     * bestLikelihood eval. The bestLike window evaluates the per-step
     * likelihood, which requires the CPU to see the latest body
     * positions/velocities. Sync nbCUDAMarshalBodiesFromDevice stalls
     * the GPU pipeline; async D2H lets the next step's GPU kernels
     * overlap the previous step's D2H + EMD compute on the host.
     *
     * Layout of h_pinnedBodies (6*nbody doubles, pinned, contiguous):
     *   posX[0..nbody)  posY[0..nbody)  posZ[0..nbody)
     *   velX[0..nbody)  velY[0..nbody)  velZ[0..nbody)
     *
     * The previous-step's likelihood eval reads from this buffer;
     * the current-step's async D2H writes into it (no overlap of
     * the two — bestLikePending tracks ownership). */
    double*        h_pinnedBodies;     /* 6 * nbody doubles, pinned */
    cudaStream_t   bestLikeStream;
    cudaEvent_t    bestLikeEvent;
    int            bestLikePending;    /* 1 if an async D2H is in flight */
};

/* ----- Phase 5c: device introspection helper for the host wrapper ----- */

/* Developer profiling hook (NBODY_GPU_PROFILE): wait for the device. */
extern "C" void nbCUDAProfileSync(void)
{
    cudaDeviceSynchronize();
}

extern "C" int nbCUDABuffersGetNbody(const struct NBodyCUDABuffers* buffers)
{
    return buffers ? buffers->nbody : 0;
}

/* Read d_treeStatus->maxDepth back to host. Used for diagnostics
 * (e.g. to check whether the Morton path's rank-partition fallback
 * at depth >20 ever fires for a given WU). Returns -1 on error. */
extern "C" int nbCUDABuffersGetMaxDepth(const struct NBodyCUDABuffers* buffers)
{
    if (!buffers || !buffers->d_treeStatus) return -1;
    int maxDepth = -1;
    cudaError_t e = cudaMemcpy(&maxDepth, &buffers->d_treeStatus->maxDepth,
                               sizeof(int), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) return -1;
    return maxDepth;
}

/* Read d_treeStatus->errorCode back to host. Like maxDepth it is
 * never cleared between steps, so a single end-of-run read reports
 * any error from any step: 1 = MAXDEPTH overflow (bodies DROPPED),
 * 3 = Morton octant resolution exceeded (rank-partition fallback),
 * 4 = tree incest. A loop-guard code (6/7/8, see NB_SPIN_LIMIT) takes
 * precedence over whatever was written to errorCode after it. Returns
 * -1 on cudaMemcpy error. */
extern "C" int nbCUDABuffersGetErrorCode(const struct NBodyCUDABuffers* buffers)
{
    if (!buffers || !buffers->d_treeStatus) return -1;
    int code[2] = { -1, 0 };   /* errorCode, assertionLine: adjacent fields */
    cudaError_t e = cudaMemcpy(code, &buffers->d_treeStatus->errorCode,
                               2 * sizeof(int), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) return -1;
    return code[1] != 0 ? code[1] : code[0];
}

extern "C" int nbCUDABuffersGetNNode(const struct NBodyCUDABuffers* buffers)
{
    return buffers ? buffers->nNode : 0;
}

/* Select the GPU for the entire run — called once at startup (nbMain),
 * before any GPU work. BOINC assigns one device per task via init_data
 * (gpu_device_num); the app binds it here and every later CUDA call
 * inherits it. An explicit --device overrides. */
extern "C" void nbCUDASelectDevice(int dev)
{
#if defined(__HIP__) && !defined(_WIN32)
    /* The HIP runtime spreads streams over up to 4 hardware queues per
     * process (GPU_MAX_HW_QUEUES). This app never runs two streams at
     * once, so one is enough, and the AMD scheduler shares a GPU between
     * tasks per queue: with 4 queues per task the RX 6800 XT's run list
     * is oversubscribed at 4 tasks, and 4 to 6 tasks finish about 6%
     * fewer results per hour than with one queue each. The runtime reads
     * this at its first call, which is the cudaSetDevice below; a value
     * already in the environment is left alone. (Driver-API builds:
     * nbHipLoadRuntime.) */
    setenv("GPU_MAX_HW_QUEUES", "1", 0);
#endif
    nbCUDASetTargetDevice(dev);
#ifdef NBODY_CUDA_DRIVER_API
    /* Driver-API build: create the primary context on `dev` now.
     * nbEnsureCudaCtx binds cuDeviceGet(nbCUDAGetTargetDevice()). */
    (void) nbEnsureCudaCtx();
#else
    cudaError_t e = cudaSetDevice(dev);
    if (e != cudaSuccess)
    {
        fprintf(stderr, NBODY_GPU_TAG " could not select GPU device %d: %s — check --device / BOINC GPU assignment\n",
                dev, cudaGetErrorString(e));
    }
#endif
}

extern "C" int nbCUDAGetDeviceSMCount(int* outSMs)
{
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess)
    {
        fprintf(stderr, NBODY_GPU_TAG " device count query failed: %s (%d)\n",
                cudaGetErrorString(err), (int) err);
        return -1;
    }
    if (count <= 0)
    {
        fprintf(stderr, NBODY_GPU_TAG " no " NBODY_GPU_NAME " devices reported (count=%d)\n", count);
        return -1;
    }
    int dev = 0;
    err = cudaGetDevice(&dev);
    if (err != cudaSuccess)
    {
        fprintf(stderr, NBODY_GPU_TAG " current device query failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess)
    {
        fprintf(stderr, NBODY_GPU_TAG " device properties query failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    fprintf(stderr, NBODY_GPU_TAG " device %d: %s, SMs=%d, compute=%d.%d\n",
            dev, prop.name, prop.multiProcessorCount, prop.major, prop.minor);
#if defined(__HIP__)
    /* Masks/indexing are parameterized on the per-arch wavefront
     * size (NBODY_GPU_WARPSIZE): wave32 on RDNA, wave64 on GCN/CDNA.
     * Anything else is unknown hardware — refuse rather than corrupt. */
    if (prop.warpSize != 32 && prop.warpSize != 64)
    {
        fprintf(stderr, "[nbody_hip] unsupported wavefront size %d\n",
                prop.warpSize);
        return -1;
    }
    fprintf(stderr, "[nbody_hip] wavefront size: %d\n", prop.warpSize);
#endif
    if (outSMs) *outSMs = prop.multiProcessorCount;
    return 0;
}

/* DEBUG dump: walk the CUDA tree DFS-style and write per-cell
 * (mass, cx, cy, cz, rcrit2) records to a binary file. Used by the
 * NBODY_DUMP_TREE diagnostic to compare CoMs/Rcrit2 vs CPU's tree. */
extern "C" int nbCUDABuffersDumpTree(const struct NBodyCUDABuffers* buffers,
                                     int nbody, int nNode, const char* path)
{
    if (!buffers || !path) return -1;
    int totalNodes = nNode + 1;
    int childArrSize = NBODY_CUDA_NSUB * totalNodes;
    double* h_posX = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_posY = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_posZ = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_mass = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_rc2  = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    int*    h_chld = (int*)    malloc(sizeof(int)    * (size_t) childArrSize);
    int rc = -1;
    if (h_posX && h_posY && h_posZ && h_mass && h_rc2 && h_chld)
    {
        cudaMemcpy(h_posX, buffers->d_posX, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_posY, buffers->d_posY, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_posZ, buffers->d_posZ, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_mass, buffers->d_masses, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_rc2,  buffers->d_critRadii, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_chld, buffers->d_child, sizeof(int)*childArrSize, cudaMemcpyDeviceToHost);

        FILE* f = fopen(path, "wb");
        if (f)
        {
            int* stkCell = (int*) malloc(sizeof(int) * 64);
            int* stkPos  = (int*) malloc(sizeof(int) * 64);
            int top = 0;
            int nrecs = 0;
            stkCell[0] = nNode;
            stkPos[0]  = 0;
            int dupCount = 0;
            int parentOf[200000]; /* tracks parent of each visited cell */
            for (int z = 0; z < 200000; ++z) parentOf[z] = -1;
            {
                int idx = nNode;
                double m = h_mass[idx], cx=h_posX[idx], cy=h_posY[idx], cz=h_posZ[idx], r=h_rc2[idx];
                fwrite(&m, sizeof(double),1,f); fwrite(&cx,sizeof(double),1,f);
                fwrite(&cy,sizeof(double),1,f); fwrite(&cz,sizeof(double),1,f);
                fwrite(&r, sizeof(double),1,f);
                ++nrecs;
                parentOf[idx] = idx;
            }
            while (top >= 0)
            {
                int cell = stkCell[top];
                int p    = stkPos[top];
                if (p >= NBODY_CUDA_NSUB) { --top; continue; }
                int ch = h_chld[NBODY_CUDA_NSUB * cell + p];
                stkPos[top] = p + 1;
                if (ch < 0) { --top; continue; }
                if (ch >= nbody)
                {
                    if (ch < 200000 && parentOf[ch] != -1) {
                        ++dupCount;
                        if (dupCount <= 5) {
                            fprintf(stderr, "[DUP] cell %d already visited via parent %d, now via parent %d\n",
                                    ch, parentOf[ch], cell);
                        }
                    } else if (ch < 200000) {
                        parentOf[ch] = cell;
                    }
                    double m=h_mass[ch], cx=h_posX[ch], cy=h_posY[ch], cz=h_posZ[ch], r=h_rc2[ch];
                    fwrite(&m,sizeof(double),1,f); fwrite(&cx,sizeof(double),1,f);
                    fwrite(&cy,sizeof(double),1,f); fwrite(&cz,sizeof(double),1,f);
                    fwrite(&r, sizeof(double),1,f);
                    ++nrecs;
                    ++top;
                    stkCell[top] = ch;
                    stkPos[top]  = 0;
                }
            }
            fprintf(stderr, "[DEBUG] tree dup count: %d\n", dupCount);
            fclose(f);
            fprintf(stderr, "[DEBUG] dumped %d " NBODY_GPU_NAME " tree-cell records to %s\n", nrecs, path);
            free(stkCell); free(stkPos);
            rc = nrecs;
        }
    }
    free(h_posX); free(h_posY); free(h_posZ); free(h_mass); free(h_rc2); free(h_chld);
    return rc;
}

/* DEBUG: same as DumpTree but also includes quadXX..ZZ per cell. */
extern "C" int nbCUDABuffersDumpTreeQuad(const struct NBodyCUDABuffers* buffers,
                                         int nbody, int nNode, const char* path)
{
    if (!buffers || !path) return -1;
    int totalNodes = nNode + 1;
    int childArrSize = NBODY_CUDA_NSUB * totalNodes;
    double* h_posX = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_posY = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_posZ = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_mass = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_rc2  = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_qxx  = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_qxy  = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_qxz  = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_qyy  = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_qyz  = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    double* h_qzz  = (double*) malloc(sizeof(double) * (size_t) totalNodes);
    int*    h_chld = (int*)    malloc(sizeof(int)    * (size_t) childArrSize);
    int rc = -1;
    if (h_posX && h_posY && h_posZ && h_mass && h_rc2 && h_chld &&
        h_qxx && h_qxy && h_qxz && h_qyy && h_qyz && h_qzz)
    {
        cudaMemcpy(h_posX, buffers->d_posX, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_posY, buffers->d_posY, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_posZ, buffers->d_posZ, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_mass, buffers->d_masses, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_rc2,  buffers->d_critRadii, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_chld, buffers->d_child, sizeof(int)*childArrSize, cudaMemcpyDeviceToHost);
        if (buffers->d_quadXX) {
            cudaMemcpy(h_qxx, buffers->d_quadXX, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_qxy, buffers->d_quadXY, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_qxz, buffers->d_quadXZ, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_qyy, buffers->d_quadYY, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_qyz, buffers->d_quadYZ, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_qzz, buffers->d_quadZZ, sizeof(double)*totalNodes, cudaMemcpyDeviceToHost);
        }
        FILE* f = fopen(path, "wb");
        if (f) {
            int* stkCell = (int*) malloc(sizeof(int) * 64);
            int* stkPos  = (int*) malloc(sizeof(int) * 64);
            int top = 0; int nrecs = 0;
            stkCell[0] = nNode; stkPos[0] = 0;
            #define EMIT(idx) do { \
                double m=h_mass[idx], cx=h_posX[idx], cy=h_posY[idx], cz=h_posZ[idx], r=h_rc2[idx]; \
                double qxx=h_qxx[idx],qxy=h_qxy[idx],qxz=h_qxz[idx],qyy=h_qyy[idx],qyz=h_qyz[idx],qzz=h_qzz[idx]; \
                fwrite(&m,sizeof(double),1,f); fwrite(&cx,sizeof(double),1,f); \
                fwrite(&cy,sizeof(double),1,f); fwrite(&cz,sizeof(double),1,f); \
                fwrite(&r,sizeof(double),1,f); \
                fwrite(&qxx,sizeof(double),1,f); fwrite(&qxy,sizeof(double),1,f); \
                fwrite(&qxz,sizeof(double),1,f); fwrite(&qyy,sizeof(double),1,f); \
                fwrite(&qyz,sizeof(double),1,f); fwrite(&qzz,sizeof(double),1,f); \
                ++nrecs; \
            } while(0)
            EMIT(nNode);
            while (top >= 0) {
                int cell = stkCell[top]; int p = stkPos[top];
                if (p >= NBODY_CUDA_NSUB) { --top; continue; }
                int ch = h_chld[NBODY_CUDA_NSUB * cell + p];
                stkPos[top] = p + 1;
                if (ch < 0) { --top; continue; }
                if (ch >= nbody) {
                    EMIT(ch);
                    ++top; stkCell[top] = ch; stkPos[top] = 0;
                }
            }
            #undef EMIT
            fclose(f);
            fprintf(stderr, "[DEBUG] dumped %d " NBODY_GPU_NAME " tree+quad records to %s\n", nrecs, path);
            free(stkCell); free(stkPos);
            rc = nrecs;
        }
    }
    free(h_posX); free(h_posY); free(h_posZ); free(h_mass); free(h_rc2); free(h_chld);
    free(h_qxx); free(h_qxy); free(h_qxz); free(h_qyy); free(h_qyz); free(h_qzz);
    return rc;
}

/* The lifecycle entry points (nbInitCUDA / nbReleaseCUDA /
 * nbStepSystemCUDA / nbRunSystemCUDA) live in nbody_cuda_host.c.
 * They need access to NBodyState/NBodyCtx fields, which the .cu
 * translation unit can't safely include. The host wrapper uses the
 * POD-only buffer + launcher API exported here. */

/* ----- Phase 1: device buffer alloc / free / upload / download ----- */

extern "C" int nbCUDABuffersComputeNNode(int nbody, int numSMs)
{
    /* Mirrors nbFindNNode in nbody_cl.c:2056. Round up to a multiple
     * of warpSize (32) so per-warp tree-walk loops don't underrun. */
    int nNode = 2 * nbody;
    if (nNode < 1024 * numSMs) nNode = 1024 * numSMs;
    nNode = (nNode + 31) & ~31;
    return nNode;
}


/* Developer diagnostic (NBODY_GPU_POISON=byte[:n]): fill each new device
 * allocation (or only the n-th) with a byte pattern, to expose kernels
 * that read memory nothing has written yet. Fresh device memory is not
 * guaranteed to be zero: with several tasks on one card it can hold
 * another process's old data. Not a user switch. */
static void nbCUDAPoison(void* p, size_t bytes)
{
    static int mode = -1, byte = 0, only = -1, count = 0;
    if (mode < 0)
    {
        const char* e = getenv("NBODY_GPU_POISON");
        mode = 0;
        if (e && e[0])
        {
            const char* c = strchr(e, ':');
            mode = 1;
            byte = (int) strtol(e, NULL, 0) & 0xFF;
            if (c) only = (int) strtol(c + 1, NULL, 0);
        }
    }
    if (!mode || !p) return;
    if (only < 0 || only == count)
    {
        cudaMemset(p, byte, bytes);
        if (only >= 0) fprintf(stderr, NBODY_GPU_TAG " poison: allocation %d (%zu bytes) = 0x%02X\n", count, bytes, byte);
    }
    ++count;
}

extern "C" NBodyStatus_int nbCUDABuffersAlloc(struct NBodyCUDABuffers** outBuffers,
                                              int nbody,
                                              int nNode)
{
    if (!outBuffers || nbody <= 0 || nNode < 0)
    {
        return NBODY_CUDA_ERROR;
    }
    *outBuffers = NULL;

    NBodyCUDABuffers* b = (NBodyCUDABuffers*) calloc(1, sizeof(NBodyCUDABuffers));
    if (!b)
    {
        return NBODY_CUDA_ERROR;
    }
    b->nbody  = nbody;
    b->nNode  = 0;        /* set non-zero only by nbCUDATreeBuffersAlloc */
    b->numSMs = 0;
    b->useQuad = 0;

    /* pos/mass need to hold both bodies AND tree cells when nNode>0.
     * vel/acc are body-only — tree cells have no kinematic state. */
    const size_t bodyBytes = (size_t) nbody * sizeof(double);
    const size_t posBytes  = (nNode > 0)
                           ? ((size_t) (nNode + 1) * sizeof(double))
                           : bodyBytes;

    /* Allocate the 10 body buffers. On any failure, roll back
     * everything allocated so far so the caller never sees a
     * half-initialized buffer pack. */
    cudaError_t err = cudaSuccess;
    struct AllocSpec { double** ptr; size_t bytes; } specs[10] = {
        { &b->d_posX,   posBytes  }, { &b->d_posY,   posBytes  }, { &b->d_posZ,   posBytes  },
        { &b->d_velX,   bodyBytes }, { &b->d_velY,   bodyBytes }, { &b->d_velZ,   bodyBytes },
        { &b->d_accX,   bodyBytes }, { &b->d_accY,   bodyBytes }, { &b->d_accZ,   bodyBytes },
        { &b->d_masses, posBytes  }
    };
    int allocated = 0;
    for (; allocated < 10; ++allocated)
    {
        err = cudaMalloc((void**) specs[allocated].ptr, specs[allocated].bytes);
        if (err != cudaSuccess) break;
        nbCUDAPoison(*specs[allocated].ptr, specs[allocated].bytes);
    }
    if (err != cudaSuccess)
    {
        fprintf(stderr, NBODY_GPU_TAG " device allocation failed at buffer %d/%d: %s\n",
                allocated, 10, cudaGetErrorString(err));
        for (int i = 0; i < allocated; ++i)
        {
            cudaFree(*specs[i].ptr);
            *specs[i].ptr = NULL;
        }
        free(b);
        return NBODY_CUDA_ERROR;
    }

    /* d_eps2idx: int per index, sized like pos/mass. All bytes 0xFF
     * (-1) so cells and the unused tail are -1; body indices are
     * overwritten on upload. d_eps2 is allocated by
     * nbCUDABuffersSetSoftening once the matrix is known. */
    const size_t idxBytes = (nNode > 0)
                          ? ((size_t) (nNode + 1) * sizeof(int))
                          : ((size_t) nbody * sizeof(int));
    err = cudaMalloc((void**) &b->d_eps2idx, idxBytes);
    if (err != cudaSuccess)
    {
        fprintf(stderr, NBODY_GPU_TAG " device allocation failed for d_eps2idx: %s\n",
                cudaGetErrorString(err));
        for (int i = 0; i < 10; ++i) { cudaFree(*specs[i].ptr); *specs[i].ptr = NULL; }
        free(b);
        return NBODY_CUDA_ERROR;
    }
    cudaMemset(b->d_eps2idx, 0xFF, idxBytes);

    *outBuffers = b;
    return NBODY_CUDA_SUCCESS;
}

/* Helper: cudaMalloc + register for rollback. Returns 0 on success. */
static int nbCUDAMallocRecorded(void** ptr, size_t bytes,
                                void** allocList, int* nAlloc, int maxAlloc)
{
    cudaError_t err = cudaMalloc(ptr, bytes);
    if (err != cudaSuccess)
    {
        fprintf(stderr, NBODY_GPU_TAG " device allocation (%zu bytes) failed: %s\n",
                bytes, cudaGetErrorString(err));
        return -1;
    }
    if (*nAlloc >= maxAlloc)
    {
        fprintf(stderr, NBODY_GPU_TAG " alloc-tracking overflow\n");
        cudaFree(*ptr);
        *ptr = NULL;
        return -1;
    }
    allocList[*nAlloc] = *ptr;
    (*nAlloc)++;
    nbCUDAPoison(*ptr, bytes);
    return 0;
}

extern "C" NBodyStatus_int nbCUDATreeBuffersAlloc(struct NBodyCUDABuffers* buffers,
                                                  int nNode,
                                                  int numSMs,
                                                  int useQuad)
{
    if (!buffers || nNode <= 0 || numSMs <= 0) return NBODY_CUDA_ERROR;
    if (buffers->d_treeStatus) return NBODY_CUDA_ERROR;  /* already allocated */

    buffers->nNode   = nNode;
    buffers->numSMs  = numSMs;
    buffers->useQuad = useQuad;

    const size_t nodeR  = (size_t) (nNode + 1) * sizeof(double);
    const size_t nodeI  = (size_t) (nNode + 1) * sizeof(int);
    const size_t childR = (size_t) NBODY_CUDA_NSUB * (size_t) (nNode + 1) * sizeof(int);
    const size_t bbR    = (size_t) numSMs * sizeof(double);
    const size_t bodyI  = (size_t) buffers->nbody * sizeof(int);

    /* Track allocations for rollback on failure. Max we'll allocate
     * is 6 BB + 4 tree-int + 1 critRadii + 6 quad + 1 status + 14
     * Morton-path = 32. Use 48 for headroom. */
    void* allocList[48];
    int   nAlloc = 0;

    /* Bounding-box per-SM scratch. */
    if (nbCUDAMallocRecorded((void**) &buffers->d_minX, bbR, allocList, &nAlloc, 48)) goto fail;
    if (nbCUDAMallocRecorded((void**) &buffers->d_minY, bbR, allocList, &nAlloc, 48)) goto fail;
    if (nbCUDAMallocRecorded((void**) &buffers->d_minZ, bbR, allocList, &nAlloc, 48)) goto fail;
    if (nbCUDAMallocRecorded((void**) &buffers->d_maxX, bbR, allocList, &nAlloc, 48)) goto fail;
    if (nbCUDAMallocRecorded((void**) &buffers->d_maxY, bbR, allocList, &nAlloc, 48)) goto fail;
    if (nbCUDAMallocRecorded((void**) &buffers->d_maxZ, bbR, allocList, &nAlloc, 48)) goto fail;

    /* Per-cell ints. */
    if (nbCUDAMallocRecorded((void**) &buffers->d_start, nodeI,  allocList, &nAlloc, 48)) goto fail;
    if (nbCUDAMallocRecorded((void**) &buffers->d_count, nodeI,  allocList, &nAlloc, 48)) goto fail;
    if (nbCUDAMallocRecorded((void**) &buffers->d_sort,  bodyI,  allocList, &nAlloc, 48)) goto fail;
    if (nbCUDAMallocRecorded((void**) &buffers->d_child, childR, allocList, &nAlloc, 48)) goto fail;

    /* Per-cell opening criterion radius. */
    if (nbCUDAMallocRecorded((void**) &buffers->d_critRadii, nodeR, allocList, &nAlloc, 48)) goto fail;

    /* Quadrupole moments (optional). */
    if (useQuad)
    {
        if (nbCUDAMallocRecorded((void**) &buffers->d_quadXX, nodeR, allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_quadXY, nodeR, allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_quadXZ, nodeR, allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_quadYY, nodeR, allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_quadYZ, nodeR, allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_quadZZ, nodeR, allocList, &nAlloc, 48)) goto fail;
    }

    /* Mega-pack: (nNode+1) * 16 doubles. ~10 MB for 80K cells. */
    {
        const size_t cellBytes = (size_t) (nNode + 1) * 16 * sizeof(double);
        if (nbCUDAMallocRecorded((void**) &buffers->d_cellPacked, cellBytes, allocList, &nAlloc, 48)) goto fail;
    }

    /* Tree status struct. */
    if (nbCUDAMallocRecorded((void**) &buffers->d_treeStatus,
                             sizeof(struct NBodyCUDATreeStatus),
                             allocList, &nAlloc, 48)) goto fail;

    /* Zero-init the status struct. */
    if (cudaMemset(buffers->d_treeStatus, 0,
                   sizeof(struct NBodyCUDATreeStatus)) != cudaSuccess)
    {
        goto fail;
    }

    /* ----- Morton-path scratch ----- */
    {
        /* d_morton holds Morton128 (16 bytes each); other queues are
         * int (4 bytes). The buffer struct's d_morton field is typed
         * as `Morton128*` but Morton128's definition is later in this
         * TU — cudaMalloc just needs the byte count and a void**. */
        const size_t nbodyU128 = (size_t) buffers->nbody * 16;
        const size_t lvlI     = (size_t) buffers->nbody * sizeof(int);
        if (nbCUDAMallocRecorded((void**) &buffers->d_morton,           nbodyU128, allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_sortedIdx,        lvlI,     allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_mortonScratch,    nbodyU128, allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_sortedIdxScratch, lvlI,     allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_lvlInCells,       lvlI,     allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_lvlInStart,       lvlI,     allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_lvlInEnd,         lvlI,     allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_lvlOutCells,      lvlI,     allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_lvlOutStart,      lvlI,     allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_lvlOutEnd,        lvlI,     allocList, &nAlloc, 48)) goto fail;
        if (nbCUDAMallocRecorded((void**) &buffers->d_lvlState, 2 * NB_LVL_N * sizeof(int), allocList, &nAlloc, 48)) goto fail;
        if (cudaMallocHost((void**) &buffers->h_lvlState, 2 * NB_LVL_N * sizeof(int)) != cudaSuccess)
        {
            buffers->h_lvlState = NULL;
            goto fail;
        }
        {
            const size_t cellI = (size_t) (nNode + 1) * sizeof(int);
            if (nbCUDAMallocRecorded((void**) &buffers->d_flatLo,      cellI, allocList, &nAlloc, 48)) goto fail;
            if (nbCUDAMallocRecorded((void**) &buffers->d_flatHi,      cellI, allocList, &nAlloc, 48)) goto fail;
            if (nbCUDAMallocRecorded((void**) &buffers->d_flatP,       cellI, allocList, &nAlloc, 48)) goto fail;
            if (nbCUDAMallocRecorded((void**) &buffers->d_flatS,       lvlI,  allocList, &nAlloc, 48)) goto fail;
            if (nbCUDAMallocRecorded((void**) &buffers->d_flatPresent, lvlI,  allocList, &nAlloc, 48)) goto fail;
            if (nbCUDAMallocRecorded((void**) &buffers->d_flatT,       lvlI + 2 * sizeof(int), allocList, &nAlloc, 48)) goto fail;
            if (nbCUDAMallocRecorded((void**) &buffers->d_flatWalk,    (size_t) (nNode + 1) * 2 * sizeof(struct NBFlatWalk), allocList, &nAlloc, 48)) goto fail;
            /* two slots for every node covers any mix of bodies and cells */
            if (nbCUDAMallocRecorded((void**) &buffers->d_flatNodes,   (size_t) (nNode + 1) * 2 * sizeof(struct NBFlatNode), allocList, &nAlloc, 48)) goto fail;
        }

        /* CUB DeviceRadixSort temp-storage size depends on N and the
         * key type. Query once (passing nullptr for d_temp_storage)
         * and pre-allocate. */
        buffers->sortTempBytes = 0;
#ifndef NBODY_CUDA_DRIVER_API
        cudaError_t cubQueryErr = cub::DeviceRadixSort::SortPairs(
            (void*) nullptr, buffers->sortTempBytes,
            (const Morton128*) buffers->d_mortonScratch,
            (Morton128*)       buffers->d_morton,
            (const int*)       buffers->d_sortedIdxScratch,
            (int*)             buffers->d_sortedIdx,
            buffers->nbody,
            Morton128Decomposer{},
            0, 128);
        if (cubQueryErr != cudaSuccess || buffers->sortTempBytes == 0)
        {
            fprintf(stderr, NBODY_GPU_TAG " cub::DeviceRadixSort::SortPairs query failed (%s, %zu bytes)\n",
                    cudaGetErrorString(cubQueryErr), buffers->sortTempBytes);
            goto fail;
        }
#else
        /* driver-API build: custom stable radix sort workspace */
        buffers->sortTempBytes = nbWinRadixSortQueryTemp(buffers->nbody);
#endif
        if (nbCUDAMallocRecorded((void**) &buffers->d_sortTempStorage,
                                 buffers->sortTempBytes,
                                 allocList, &nAlloc, 48)) goto fail;

        /* opt #24: dedicated stream for CUDA-graph capture of the
         * Morton tree-build pipeline. Created here, captured on the
         * first nbCUDABuildTreeMorton call, replayed each step. */
        if (cudaStreamCreate(&buffers->mortonStream) != cudaSuccess)
        {
            buffers->mortonStream = NULL;
            goto fail;
        }

        /* opt #8 elaborate: pinned host buffer (sized 6*nbody doubles)
         * + dedicated stream + completion event for async body D2H.
         * Failure here is fatal but cleanup is shared with the
         * outer fail label. */
        const size_t pinnedBytes = (size_t) 6 * buffers->nbody * sizeof(double);
        if (cudaMallocHost((void**) &buffers->h_pinnedBodies, pinnedBytes) != cudaSuccess)
        {
            buffers->h_pinnedBodies = NULL;
            goto fail;
        }
        if (cudaStreamCreate(&buffers->bestLikeStream) != cudaSuccess)
        {
            buffers->bestLikeStream = NULL;
            goto fail;
        }
        if (cudaEventCreateWithFlags(&buffers->bestLikeEvent,
                                     cudaEventDisableTiming) != cudaSuccess)
        {
            buffers->bestLikeEvent = NULL;
            goto fail;
        }
    }

    return NBODY_CUDA_SUCCESS;

fail:
    for (int i = 0; i < nAlloc; ++i) cudaFree(allocList[i]);
    /* Null out everything we touched so a later free is safe. */
    buffers->d_minX = buffers->d_minY = buffers->d_minZ = NULL;
    buffers->d_maxX = buffers->d_maxY = buffers->d_maxZ = NULL;
    buffers->d_start = buffers->d_count = buffers->d_sort = buffers->d_child = NULL;
    buffers->d_critRadii = NULL;
    buffers->d_quadXX = buffers->d_quadXY = buffers->d_quadXZ = NULL;
    buffers->d_quadYY = buffers->d_quadYZ = buffers->d_quadZZ = NULL;
    buffers->d_cellPacked = NULL;
    buffers->d_treeStatus = NULL;
    buffers->d_morton = NULL;
    buffers->d_sortedIdx = NULL;
    buffers->d_lvlInCells = buffers->d_lvlInStart = buffers->d_lvlInEnd = NULL;
    buffers->d_lvlOutCells = buffers->d_lvlOutStart = buffers->d_lvlOutEnd = NULL;
    buffers->d_flatLo = buffers->d_flatHi = buffers->d_flatP = NULL;
    buffers->d_flatS = buffers->d_flatPresent = buffers->d_flatT = NULL;
    buffers->d_flatNodes = NULL;
    buffers->d_flatWalk = NULL;
    buffers->flatValid = 0;
    buffers->d_mortonScratch = NULL;
    buffers->d_sortedIdxScratch = NULL;
    buffers->d_sortTempStorage = NULL;
    buffers->sortTempBytes = 0;
    buffers->mortonStream = NULL;
    buffers->mortonGraphCount = 0;
    buffers->mortonGraphNext = 0;
    buffers->mortonLevels = NBODY_CUDA_MAXDEPTH + 1;
    buffers->mortonLaunches = NBODY_CUDA_MAXDEPTH + 1;
    buffers->mortonCleared = 0;
    buffers->d_lvlState = NULL;
    buffers->h_lvlState = NULL;
    buffers->h_pinnedBodies = NULL;
    buffers->bestLikeStream = NULL;
    buffers->bestLikeEvent = NULL;
    buffers->bestLikePending = 0;
    buffers->nNode = 0;
    return NBODY_CUDA_ERROR;
}

extern "C" void nbCUDABuffersFree(struct NBodyCUDABuffers* buffers)
{
    if (!buffers) return;
    /* Body buffers. */
    if (buffers->d_posX)   cudaFree(buffers->d_posX);
    if (buffers->d_posY)   cudaFree(buffers->d_posY);
    if (buffers->d_posZ)   cudaFree(buffers->d_posZ);
    if (buffers->d_velX)   cudaFree(buffers->d_velX);
    if (buffers->d_velY)   cudaFree(buffers->d_velY);
    if (buffers->d_velZ)   cudaFree(buffers->d_velZ);
    if (buffers->d_accX)   cudaFree(buffers->d_accX);
    if (buffers->d_accY)   cudaFree(buffers->d_accY);
    if (buffers->d_accZ)   cudaFree(buffers->d_accZ);
    if (buffers->d_masses) cudaFree(buffers->d_masses);
    if (buffers->d_eps2idx) cudaFree(buffers->d_eps2idx);
    if (buffers->d_eps2)    cudaFree(buffers->d_eps2);
    /* Tree buffers (NULL-safe). */
    if (buffers->d_minX) cudaFree(buffers->d_minX);
    if (buffers->d_minY) cudaFree(buffers->d_minY);
    if (buffers->d_minZ) cudaFree(buffers->d_minZ);
    if (buffers->d_maxX) cudaFree(buffers->d_maxX);
    if (buffers->d_maxY) cudaFree(buffers->d_maxY);
    if (buffers->d_maxZ) cudaFree(buffers->d_maxZ);
    if (buffers->d_start) cudaFree(buffers->d_start);
    if (buffers->d_count) cudaFree(buffers->d_count);
    if (buffers->d_sort)  cudaFree(buffers->d_sort);
    if (buffers->d_child) cudaFree(buffers->d_child);
    if (buffers->d_critRadii) cudaFree(buffers->d_critRadii);
    if (buffers->d_quadXX) cudaFree(buffers->d_quadXX);
    if (buffers->d_quadXY) cudaFree(buffers->d_quadXY);
    if (buffers->d_quadXZ) cudaFree(buffers->d_quadXZ);
    if (buffers->d_quadYY) cudaFree(buffers->d_quadYY);
    if (buffers->d_quadYZ) cudaFree(buffers->d_quadYZ);
    if (buffers->d_quadZZ) cudaFree(buffers->d_quadZZ);
    if (buffers->d_cellPacked) cudaFree(buffers->d_cellPacked);
    if (buffers->d_treeStatus) cudaFree(buffers->d_treeStatus);
    /* Morton-path scratch (NULL-safe). */
    if (buffers->d_morton)             cudaFree(buffers->d_morton);
    if (buffers->d_sortedIdx)          cudaFree(buffers->d_sortedIdx);
    if (buffers->d_ilist)              cudaFree(buffers->d_ilist);
    if (buffers->d_lvlInCells)         cudaFree(buffers->d_lvlInCells);
    if (buffers->d_lvlInStart)         cudaFree(buffers->d_lvlInStart);
    if (buffers->d_lvlInEnd)           cudaFree(buffers->d_lvlInEnd);
    if (buffers->d_lvlOutCells)        cudaFree(buffers->d_lvlOutCells);
    if (buffers->d_lvlOutStart)        cudaFree(buffers->d_lvlOutStart);
    if (buffers->d_lvlOutEnd)          cudaFree(buffers->d_lvlOutEnd);
    if (buffers->d_flatLo)             cudaFree(buffers->d_flatLo);
    if (buffers->d_flatHi)             cudaFree(buffers->d_flatHi);
    if (buffers->d_flatP)              cudaFree(buffers->d_flatP);
    if (buffers->d_flatS)              cudaFree(buffers->d_flatS);
    if (buffers->d_flatPresent)        cudaFree(buffers->d_flatPresent);
    if (buffers->d_flatT)              cudaFree(buffers->d_flatT);
    if (buffers->d_flatNodes)          cudaFree(buffers->d_flatNodes);
    if (buffers->d_flatWalk)           cudaFree(buffers->d_flatWalk);
    if (buffers->d_mortonScratch)      cudaFree(buffers->d_mortonScratch);
    if (buffers->d_sortedIdxScratch)   cudaFree(buffers->d_sortedIdxScratch);
    if (buffers->d_sortTempStorage)    cudaFree(buffers->d_sortTempStorage);
    for (int g = 0; g < buffers->mortonGraphCount; ++g)
    {
        if (buffers->mortonGraphs[g].exec)  cudaGraphExecDestroy(buffers->mortonGraphs[g].exec);
        if (buffers->mortonGraphs[g].graph) cudaGraphDestroy(buffers->mortonGraphs[g].graph);
    }
    buffers->mortonGraphCount = 0;
    if (buffers->d_lvlState)           cudaFree(buffers->d_lvlState);
    if (buffers->h_lvlState)           cudaFreeHost(buffers->h_lvlState);
    if (buffers->mortonStream)         cudaStreamDestroy(buffers->mortonStream);
    if (buffers->h_pinnedBodies)       cudaFreeHost(buffers->h_pinnedBodies);
    if (buffers->bestLikeStream)       cudaStreamDestroy(buffers->bestLikeStream);
    if (buffers->bestLikeEvent)        cudaEventDestroy(buffers->bestLikeEvent);
    free(buffers);
}

extern "C" NBodyStatus_int nbCUDABuffersUploadBodies(struct NBodyCUDABuffers* buffers,
                                                     const double* hPosX,
                                                     const double* hPosY,
                                                     const double* hPosZ,
                                                     const double* hVelX,
                                                     const double* hVelY,
                                                     const double* hVelZ,
                                                     const double* hMasses,
                                                     const int* hEps2Idx,
                                                     int nbody)
{
    if (!buffers || nbody != buffers->nbody) return NBODY_CUDA_ERROR;
    const size_t bytes = (size_t) nbody * sizeof(double);

    CUDA_CHECK(cudaMemcpy(buffers->d_posX, hPosX, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers->d_posY, hPosY, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers->d_posZ, hPosZ, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers->d_velX, hVelX, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers->d_velY, hVelY, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers->d_velZ, hVelZ, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers->d_masses, hMasses, bytes, cudaMemcpyHostToDevice));
    /* Per-body softening index (Body.eps2Index). Cells (index >= nbody)
     * stay -1 from nbCUDABuffersAlloc. */
    if (hEps2Idx)
        CUDA_CHECK(cudaMemcpy(buffers->d_eps2idx, hEps2Idx, (size_t) nbody * sizeof(int), cudaMemcpyHostToDevice));
    return NBODY_CUDA_SUCCESS;
}

/* Upload the softening matrix (ctx->eps2, eps2Size^2 entries, row-major)
 * and ctx->eps2_min. Called on every nbInitCUDA, after the bodies. */
extern "C" NBodyStatus_int nbCUDABuffersSetSoftening(struct NBodyCUDABuffers* buffers,
                                                     const double* hEps2,
                                                     int eps2Size,
                                                     double eps2Min)
{
    if (!buffers || !hEps2 || eps2Size < 1 || eps2Size > NBODY_CUDA_EPS2_MAX_TYPES)
        return NBODY_CUDA_ERROR;
    if (!buffers->d_eps2)
    {
        const size_t capBytes = (size_t) NBODY_CUDA_EPS2_MAX_TYPES
                              * NBODY_CUDA_EPS2_MAX_TYPES * sizeof(double);
        cudaError_t err = cudaMalloc((void**) &buffers->d_eps2, capBytes);
        if (err != cudaSuccess)
        {
            fprintf(stderr, NBODY_GPU_TAG " device allocation failed for d_eps2: %s\n",
                    cudaGetErrorString(err));
            buffers->d_eps2 = NULL;
            return NBODY_CUDA_ERROR;
        }
    }
    CUDA_CHECK(cudaMemcpy(buffers->d_eps2, hEps2,
                          (size_t) eps2Size * eps2Size * sizeof(double),
                          cudaMemcpyHostToDevice));
    buffers->eps2Size = eps2Size;
    buffers->eps2Min  = eps2Min;
    return NBODY_CUDA_SUCCESS;
}

extern "C" NBodyStatus_int nbCUDABuffersDownloadBodies(const struct NBodyCUDABuffers* buffers,
                                                       double* hPosX,
                                                       double* hPosY,
                                                       double* hPosZ,
                                                       double* hVelX,
                                                       double* hVelY,
                                                       double* hVelZ,
                                                       int nbody)
{
    if (!buffers || nbody != buffers->nbody) return NBODY_CUDA_ERROR;
    const size_t bytes = (size_t) nbody * sizeof(double);

    CUDA_CHECK(cudaMemcpy(hPosX, buffers->d_posX, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hPosY, buffers->d_posY, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hPosZ, buffers->d_posZ, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hVelX, buffers->d_velX, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hVelY, buffers->d_velY, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hVelZ, buffers->d_velZ, bytes, cudaMemcpyDeviceToHost));
    return NBODY_CUDA_SUCCESS;
}

/* opt #8 elaborate: kick off async D2H of bodies into the buffers'
 * pinned host buffer (h_pinnedBodies) on bestLikeStream. Records
 * bestLikeEvent on completion. Caller must NOT touch h_pinnedBodies
 * until either nbCUDABuffersWaitAsyncBodies has returned or the
 * caller has cudaEventSynchronize'd bestLikeEvent itself.
 *
 * The bestLikeStream first waits on the default stream (via a
 * temporary event) so the D2H sees the just-completed step's
 * outputs, then queues 6 cudaMemcpyAsync calls — one per SoA axis. */
/* Diagnostic: name the failing call in the async marshal path and the
 * runtime's error string (these returns were silent). */
static NBodyStatus_int nbAsyncMarshalFail(const char* what, cudaError_t e)
{
    fprintf(stderr, NBODY_GPU_TAG " async best-likelihood marshal: %s failed: %s (%d)\n",
            what, cudaGetErrorString(e), (int) e);
    return NBODY_CUDA_ERROR;
}

extern "C" NBodyStatus_int nbCUDABuffersStartAsyncBodyMarshal(struct NBodyCUDABuffers* buffers)
{
    if (!buffers || !buffers->h_pinnedBodies || !buffers->bestLikeStream) {
        fprintf(stderr, NBODY_GPU_TAG " async best-likelihood marshal: start called without pinned buffer/stream\n");
        return NBODY_CUDA_ERROR;
    }
    if (buffers->bestLikePending) {
        fprintf(stderr, NBODY_GPU_TAG " async best-likelihood marshal: start called while a copy is still pending\n");
        return NBODY_CUDA_ERROR;
    }

    cudaError_t e;
    const size_t bytes = (size_t) buffers->nbody * sizeof(double);
    double* p = buffers->h_pinnedBodies;

#if defined(NBODY_HIP_DRIVER_API)
    /* Windows HIP build: the HIP 5.x runtime in AMD's legacy (Vega /
     * Radeon VII) driver rejects hipStreamWaitEvent on the null stream
     * with hipErrorInvalidValue, and that call is how the two-stream
     * form below keeps the next step's kernels from overwriting
     * d_pos/d_vel while the copy is in flight. Queue the copies on the
     * null stream instead: the stream orders them after this step's
     * kernels and before the next step's on its own, they are still
     * asynchronous to the host (pinned destination), and the event
     * lets the host wait for the copy alone - so the CPU likelihood
     * still overlaps the next GPU step exactly as before. No
     * cross-stream waits, no per-step event. Same data, same steps. */
    {
        cudaStream_t s = 0;
        if ((e = cudaMemcpyAsync(p + 0 * buffers->nbody, buffers->d_posX, bytes, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return nbAsyncMarshalFail("async D2H posX", e);
        if ((e = cudaMemcpyAsync(p + 1 * buffers->nbody, buffers->d_posY, bytes, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return nbAsyncMarshalFail("async D2H posY", e);
        if ((e = cudaMemcpyAsync(p + 2 * buffers->nbody, buffers->d_posZ, bytes, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return nbAsyncMarshalFail("async D2H posZ", e);
        if ((e = cudaMemcpyAsync(p + 3 * buffers->nbody, buffers->d_velX, bytes, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return nbAsyncMarshalFail("async D2H velX", e);
        if ((e = cudaMemcpyAsync(p + 4 * buffers->nbody, buffers->d_velY, bytes, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return nbAsyncMarshalFail("async D2H velY", e);
        if ((e = cudaMemcpyAsync(p + 5 * buffers->nbody, buffers->d_velZ, bytes, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return nbAsyncMarshalFail("async D2H velZ", e);
        if ((e = cudaEventRecord(buffers->bestLikeEvent, s)) != cudaSuccess) return nbAsyncMarshalFail("event record (default stream)", e);
        buffers->bestLikePending = 1;
        return NBODY_CUDA_SUCCESS;
    }
#endif

    /* Make bestLikeStream wait for the default stream so we capture
     * the most-recent step's body data, not last step's. */
    cudaEvent_t deps;
    if ((e = cudaEventCreateWithFlags(&deps, cudaEventDisableTiming)) != cudaSuccess)
        return nbAsyncMarshalFail("event create", e);
    if ((e = cudaEventRecord(deps, 0)) != cudaSuccess) {
        cudaEventDestroy(deps); return nbAsyncMarshalFail("event record (default stream)", e);
    }
    if ((e = cudaStreamWaitEvent(buffers->bestLikeStream, deps, 0)) != cudaSuccess) {
        cudaEventDestroy(deps); return nbAsyncMarshalFail("stream wait event (bestLike stream)", e);
    }
    if ((e = cudaEventDestroy(deps)) != cudaSuccess)
        fprintf(stderr, NBODY_GPU_TAG " async best-likelihood marshal: event destroy returned %s (%d), continuing\n",
                cudaGetErrorString(e), (int) e);

    cudaStream_t s = buffers->bestLikeStream;

    if ((e = cudaMemcpyAsync(p + 0 * buffers->nbody, buffers->d_posX, bytes, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return nbAsyncMarshalFail("async D2H posX", e);
    if ((e = cudaMemcpyAsync(p + 1 * buffers->nbody, buffers->d_posY, bytes, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return nbAsyncMarshalFail("async D2H posY", e);
    if ((e = cudaMemcpyAsync(p + 2 * buffers->nbody, buffers->d_posZ, bytes, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return nbAsyncMarshalFail("async D2H posZ", e);
    if ((e = cudaMemcpyAsync(p + 3 * buffers->nbody, buffers->d_velX, bytes, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return nbAsyncMarshalFail("async D2H velX", e);
    if ((e = cudaMemcpyAsync(p + 4 * buffers->nbody, buffers->d_velY, bytes, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return nbAsyncMarshalFail("async D2H velY", e);
    if ((e = cudaMemcpyAsync(p + 5 * buffers->nbody, buffers->d_velZ, bytes, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return nbAsyncMarshalFail("async D2H velZ", e);
    if ((e = cudaEventRecord(buffers->bestLikeEvent, s)) != cudaSuccess) return nbAsyncMarshalFail("event record (bestLike stream)", e);

    /* Make the default stream wait on bestLikeEvent so the NEXT
     * step's integration kernel (which writes d_posX/Y/Z and
     * d_velX/Y/Z) can't run until the async D2H finishes reading
     * them. Without this, step N+1's integration races with step
     * N's async D2H. The host can still proceed in parallel —
     * we're only enforcing GPU-stream ordering. */
    if ((e = cudaStreamWaitEvent(0, buffers->bestLikeEvent, 0)) != cudaSuccess)
        return nbAsyncMarshalFail("stream wait event (default stream)", e);

    buffers->bestLikePending = 1;
    return NBODY_CUDA_SUCCESS;
}

/* opt #8 elaborate: block until the in-flight async D2H has finished,
 * then copy the pinned SoA into the caller's per-axis pointers.
 * Pointers may alias the buffer's pinned region — we use plain
 * memcpy. Resets bestLikePending. */
extern "C" NBodyStatus_int nbCUDABuffersWaitAsyncBodies(struct NBodyCUDABuffers* buffers,
                                                        double* hPosX, double* hPosY, double* hPosZ,
                                                        double* hVelX, double* hVelY, double* hVelZ)
{
    if (!buffers || !buffers->bestLikeEvent) {
        fprintf(stderr, NBODY_GPU_TAG " async best-likelihood marshal: wait called without event\n");
        return NBODY_CUDA_ERROR;
    }
    if (!buffers->bestLikePending) {
        fprintf(stderr, NBODY_GPU_TAG " async best-likelihood marshal: wait called with no copy pending\n");
        return NBODY_CUDA_ERROR;
    }

    cudaError_t e = cudaEventSynchronize(buffers->bestLikeEvent);
    if (e != cudaSuccess) return nbAsyncMarshalFail("event synchronize", e);

    const size_t bytes = (size_t) buffers->nbody * sizeof(double);
    const double* p = buffers->h_pinnedBodies;
    if (hPosX) memcpy(hPosX, p + 0 * buffers->nbody, bytes);
    if (hPosY) memcpy(hPosY, p + 1 * buffers->nbody, bytes);
    if (hPosZ) memcpy(hPosZ, p + 2 * buffers->nbody, bytes);
    if (hVelX) memcpy(hVelX, p + 3 * buffers->nbody, bytes);
    if (hVelY) memcpy(hVelY, p + 4 * buffers->nbody, bytes);
    if (hVelZ) memcpy(hVelZ, p + 5 * buffers->nbody, bytes);

    buffers->bestLikePending = 0;
    return NBODY_CUDA_SUCCESS;
}

extern "C" int nbCUDABuffersIsAsyncMarshalPending(const struct NBodyCUDABuffers* buffers)
{
    return (buffers && buffers->bestLikePending) ? 1 : 0;
}

extern "C" NBodyStatus_int nbCUDABuffersUploadAccels(struct NBodyCUDABuffers* buffers,
                                                     const double* hAccX,
                                                     const double* hAccY,
                                                     const double* hAccZ,
                                                     int nbody)
{
    if (!buffers || nbody != buffers->nbody) return NBODY_CUDA_ERROR;
    const size_t bytes = (size_t) nbody * sizeof(double);

    CUDA_CHECK(cudaMemcpy(buffers->d_accX, hAccX, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers->d_accY, hAccY, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buffers->d_accZ, hAccZ, bytes, cudaMemcpyHostToDevice));
    return NBODY_CUDA_SUCCESS;
}

extern "C" NBodyStatus_int nbCUDABuffersDownloadAccels(const struct NBodyCUDABuffers* buffers,
                                                       double* hAccX,
                                                       double* hAccY,
                                                       double* hAccZ,
                                                       int nbody)
{
    if (!buffers || nbody != buffers->nbody) return NBODY_CUDA_ERROR;
    const size_t bytes = (size_t) nbody * sizeof(double);

    CUDA_CHECK(cudaMemcpy(hAccX, buffers->d_accX, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hAccY, buffers->d_accY, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hAccZ, buffers->d_accZ, bytes, cudaMemcpyDeviceToHost));
    return NBODY_CUDA_SUCCESS;
}

/* Block size for per-body kernels. 256 is a safe default across the
 * target architectures (V100 sm_70 / A100 sm_80 / Orin sm_87): high
 * occupancy, divisible by warp size (32), and well under the 1024
 * thread-per-block limit. Override at compile time via
 * -DNBODY_CUDA_BLOCK=N if profiling on a specific arch warrants it. */
#ifndef NBODY_CUDA_BLOCK
  #define NBODY_CUDA_BLOCK 256
#endif

/* ----- Phase 3: direct N-squared gravity force kernel ----- */

/* Tile-based all-pairs gravity. One thread per body i; each block
 * cooperatively pre-loads BLOCK bodies' positions+masses into shared
 * memory, then each thread accumulates contributions from those
 * BLOCK source bodies. Repeats over (nbody / BLOCK) tiles.
 *
 * Mirrors nbody_kernels.cl:2257-2362 (forceCalculation_Exact) but
 * without the external Milky Way / LMC potential, which will be
 * added in a follow-up phase. The arithmetic per pair is identical:
 *   dr     = src - dst
 *   rSq    = dr.dr + EPS2
 *   r      = sqrt(rSq)
 *   ai     = mass / (r * rSq)         <- Newton: G*m / r^3 (G folded
 *                                         into mass units upstream)
 *   acc   += ai * dr
 *
 * Note: unlike OpenCL we don't require nbody to be a multiple of
 * BLOCK. The tile loop runs ceil(nbody/BLOCK) times and per-thread
 * loads in the inner loop bounds-check via a runtime guard. The
 * branch is predicated and outside the FP-heavy inner work, so the
 * cost is negligible. Padding-style optimization can come back as
 * part of Phase 6 if profiling motivates it. */
#if !defined(NBODY_CUDA_DRIVER_API)  /* device code: excluded from MinGW host pass */
extern "C" __global__ void nbCUDAForceExactKernel(const double* __restrict__ d_posX,
                                       const double* __restrict__ d_posY,
                                       const double* __restrict__ d_posZ,
                                       const double* __restrict__ d_masses,
                                       const int* __restrict__ d_eps2idx,
                                       double* __restrict__ d_accX,
                                       double* __restrict__ d_accY,
                                       double* __restrict__ d_accZ,
                                       const int    nbody,
                                       const double* __restrict__ d_eps2,
                                       const int    eps2Size,
                                       const double eps2Min)
{
    __shared__ double sxs[NBODY_CUDA_BLOCK];
    __shared__ double sys[NBODY_CUDA_BLOCK];
    __shared__ double szs[NBODY_CUDA_BLOCK];
    __shared__ double sms[NBODY_CUDA_BLOCK];
    __shared__ int    sts[NBODY_CUDA_BLOCK];   /* source softening index (v1.97) */
    __shared__ double s_eps2[NBODY_CUDA_EPS2_MAX_TYPES * NBODY_CUDA_EPS2_MAX_TYPES];

    const int tid  = threadIdx.x;
    const int gtid = blockIdx.x * blockDim.x + tid;

    /* Softening matrix into shared memory; ordered before first use by
     * the __syncthreads after the first tile load (nTiles >= 1). */
    for (int t = tid; t < eps2Size * eps2Size; t += blockDim.x)
        s_eps2[t] = d_eps2[t];

    /* Each thread targets one body i. Threads beyond nbody just
     * participate in cooperative loads (need full block to fill
     * shared memory) but skip the final write. */
    const bool active = gtid < nbody;
    const double px = active ? d_posX[gtid] : 0.0;
    const double py = active ? d_posY[gtid] : 0.0;
    const double pz = active ? d_posZ[gtid] : 0.0;
    const int    tp = active ? d_eps2idx[gtid] : 0;   /* target softening index */

    double ax = 0.0;
    double ay = 0.0;
    double az = 0.0;

    const int nTiles = (nbody + NBODY_CUDA_BLOCK - 1) / NBODY_CUDA_BLOCK;

    for (int t = 0; t < nTiles; ++t)
    {
        const int srcIdx = t * NBODY_CUDA_BLOCK + tid;

        /* Cooperative load: each thread fetches one source body into
         * shared memory. Threads loading past nbody fill with mass=0
         * so contributions from the padding are exactly zero — the
         * reciprocal-distance scalar gets multiplied by zero and the
         * accumulator is unaffected by self-interaction at i==j (the
         * difference vector is zero, so ai*dr is zero too). */
        if (srcIdx < nbody)
        {
            sxs[tid] = d_posX[srcIdx];
            sys[tid] = d_posY[srcIdx];
            szs[tid] = d_posZ[srcIdx];
            sms[tid] = d_masses[srcIdx];
            sts[tid] = d_eps2idx[srcIdx];
        }
        else
        {
            sxs[tid] = 0.0;
            sys[tid] = 0.0;
            szs[tid] = 0.0;
            sms[tid] = 0.0;
            sts[tid] = -1;   /* padding (mass 0): any positive eps2 gives exactly 0 */
        }
        __syncthreads();

        /* Pairwise inner loop. The compiler unrolls this when the loop
         * bound is a compile-time constant (NBODY_CUDA_BLOCK). */
        #pragma unroll 8
        for (int k = 0; k < NBODY_CUDA_BLOCK; ++k)
        {
            const double dx = sxs[k] - px;
            const double dy = sys[k] - py;
            const double dz = szs[k] - pz;

            /* CPU bit-match: separate ops, NOT fma. CPU computes
             *   drSq = mw_sqrv(dr) + eps2 (separate mul+add per axis,
             *     since `-ffp-contract=off` blocks FMA fusion)
             *   drab = sqrt(drSq); phii = mass/drab; mor3 = phii/drSq
             *   acc.x += mor3 * dr.x  (separate mul+add, no FMA)
             * The OpenCL kernel used `mad()` (fused) and `1 mul + 1 div`
             * for rounding speed at the cost of CPU bit-equality. */
            /* v1.97 per-type softening, mirrors CPU nbGravity_Exact:
             * eps2_array[b_index * eps2_size + p_index]. */
            const int    sq   = sts[k];
            const double eps2 = (sq < 0) ? eps2Min : s_eps2[sq * eps2Size + tp];
            const double rSq  = (dx*dx + dy*dy + dz*dz) + eps2;
            const double r    = sqrt(rSq);
            const double phii = sms[k] / r;
            const double ai   = phii / rSq;

            ax += ai * dx;
            ay += ai * dy;
            az += ai * dz;
        }
        __syncthreads();
    }

    if (active)
    {
        d_accX[gtid] = ax;
        d_accY[gtid] = ay;
        d_accZ[gtid] = az;
    }
}
#endif /* !NBODY_CUDA_DRIVER_API (device code) */

extern "C" NBodyStatus_int nbCUDALaunchForceExact(struct NBodyCUDABuffers* buffers,
                                                  int nbody)
{
    if (!buffers || nbody != buffers->nbody || nbody <= 0 || !buffers->d_eps2)
    {
        return NBODY_CUDA_ERROR;
    }

    const int block = NBODY_CUDA_BLOCK;
    const int grid  = (nbody + block - 1) / block;

    NB_LAUNCH(nbCUDAForceExactKernel, grid, block, buffers->d_posX,
                                            buffers->d_posY,
                                            buffers->d_posZ,
                                            buffers->d_masses,
                                            buffers->d_eps2idx,
                                            buffers->d_accX,
                                            buffers->d_accY,
                                            buffers->d_accZ,
                                            nbody,
                                            buffers->d_eps2,
                                            buffers->eps2Size,
                                            buffers->eps2Min);

    cudaError_t launchErr = cudaGetLastError();
    if (launchErr != cudaSuccess)
    {
        fprintf(stderr, NBODY_GPU_TAG " forceExact kernel launch failed: %s\n",
                cudaGetErrorString(launchErr));
        return NBODY_CUDA_ERROR;
    }
    return NBODY_CUDA_SUCCESS;
}

/* ----- Phase 4: Barnes-Hut tree construction kernels -----
 *
 * The tree is stored across the body+cell SoA arrays:
 *   indices [0, nbody)         hold real bodies (positions, masses)
 *   indices [nbody, nNode]     hold tree cells (synthesized centroids)
 *   index   nNode              is the root cell
 * Cell child pointers live in d_child[NSUB*node + slot]; cells use
 * d_count/d_start for body counts and the start index in the sorted
 * permutation. _treeStatus->bottom shrinks downward as cells are
 * allocated during buildTree.
 *
 * Translation table from the OpenCL kernels in
 * nbody/kernels/nbody_kernels.cl:
 *    __kernel             -> __global__
 *    __local              -> __shared__
 *    __local volatile     -> __shared__ volatile
 *    barrier(CLK_LMF)     -> __syncthreads()
 *    mem_fence(CLK_GMF)   -> __threadfence()
 *    atom_inc / atom_cas  -> atomicAdd(.., 1) / atomicCAS
 *    mad / fmin / fmax    -> fma / fmin / fmax (FP64; CUDA has all)
 */

/* boundingBox: parallel reduction over all body positions to find the
 * AABB; the last block to finish writes the root cell into node nNode
 * and resets the tree counters in d_treeStatus. Mirrors
 * nbody_kernels.cl:736-857. */
#if !defined(NBODY_CUDA_DRIVER_API)  /* device code: excluded from MinGW host pass */
extern "C" __global__ void nbCUDABoundingBoxKernel(const double* __restrict__ d_posX,
                                        const double* __restrict__ d_posY,
                                        const double* __restrict__ d_posZ,
                                        double* __restrict__ d_minX,
                                        double* __restrict__ d_minY,
                                        double* __restrict__ d_minZ,
                                        double* __restrict__ d_maxX,
                                        double* __restrict__ d_maxY,
                                        double* __restrict__ d_maxZ,
                                        double* __restrict__ d_critRadii,
                                        double* __restrict__ d_mass,
                                        double* __restrict__ d_posXOut,
                                        double* __restrict__ d_posYOut,
                                        double* __restrict__ d_posZOut,
                                        int* __restrict__ d_start,
                                        int* __restrict__ d_child,
                                        struct NBodyCUDATreeStatus* d_treeStatus,
                                        int nbody,
                                        int nNode)
{
    /* Match CPU's expandBox semantics:
     *   - Root cell is at the origin (0,0,0), NOT the body bbox midpoint.
     *   - Compute xyzmax = max(|body_pos - origin|) across all bodies/axes.
     *   - rsize starts at ctx->treeRSize and doubles until rsize >= 2*xyzmax.
     *   - rsize PERSISTS across steps and only grows (we mirror this by
     *     reading the previous step's d_treeStatus->radius as the initial
     *     value; on the very first step, init logic seeds it to the
     *     ctx->treeRSize value via d_treeStatus->radius before launch).
     * sMaxX/Y/Z[] now hold per-thread max(|body_axis|) instead of min/max
     * range. */
    __shared__ volatile double sMaxX[NBODY_CUDA_BLOCK];
    __shared__ volatile double sMaxY[NBODY_CUDA_BLOCK];
    __shared__ volatile double sMaxZ[NBODY_CUDA_BLOCK];

    const unsigned int tid = threadIdx.x;
    sMaxX[tid] = 0.0;
    sMaxY[tid] = 0.0;
    sMaxZ[tid] = 0.0;
    __syncthreads();

    const unsigned int inc = blockDim.x * gridDim.x;
    unsigned int j = tid + blockIdx.x * blockDim.x;

    /* Per-thread scan: accumulate per-axis fabs max. */
    while ((int) j < nbody)
    {
        sMaxX[tid] = fmax(sMaxX[tid], fabs(d_posX[j]));
        sMaxY[tid] = fmax(sMaxY[tid], fabs(d_posY[j]));
        sMaxZ[tid] = fmax(sMaxZ[tid], fabs(d_posZ[j]));
        j += inc;
    }

    /* Tree reduction in shared memory. */
    j = blockDim.x >> 1;
    while (j > 0)
    {
        __syncthreads();
        if (tid < j)
        {
            sMaxX[tid] = fmax(sMaxX[tid], sMaxX[tid + j]);
            sMaxY[tid] = fmax(sMaxY[tid], sMaxY[tid + j]);
            sMaxZ[tid] = fmax(sMaxZ[tid], sMaxZ[tid + j]);
        }
        j >>= 1;
    }

    if (tid == 0)
    {
        /* Stash this block's per-axis maxes (reuse d_max* slots). */
        const unsigned int g = blockIdx.x;
        d_maxX[g] = sMaxX[0];
        d_maxY[g] = sMaxY[0];
        d_maxZ[g] = sMaxZ[0];
        /* Unused now but keep min slots zeroed so a future-min reduce
         * on stale data doesn't pollute downstream debug. */
        d_minX[g] = 0.0; d_minY[g] = 0.0; d_minZ[g] = 0.0;
        __threadfence();

        /* Last block to arrive folds the per-block maxes and snaps
         * radius to power-of-2 doubling (matches CPU expandBox). */
        const int last = gridDim.x - 1;
        if (atomicAdd(&d_treeStatus->blkCnt, 1) == last)
        {
            double mxX = sMaxX[0], mxY = sMaxY[0], mxZ = sMaxZ[0];
            for (int g2 = 0; g2 <= last; ++g2)
            {
                mxX = fmax(mxX, d_maxX[g2]);
                mxY = fmax(mxY, d_maxY[g2]);
                mxZ = fmax(mxZ, d_maxZ[g2]);
            }
            const double xyzmax = fmax(fmax(mxX, mxY), mxZ);

            /* Persist & grow: start from the previous step's radius
             * (or the initial seed) and double until radius >= 2*xyzmax.
             * CPU's t->rsize only ever grows; we mirror that.
             *
             * On the very first call, d_treeStatus->radius is 0 (cudaMalloc).
             * Seed to 4.0 to match CPU's DEFAULT_TREE_ROOT_SIZE. The lua
             * default doesn't override this; if a future workload uses a
             * non-default treeRSize, this should be plumbed through as
             * a kernel parameter. */
            double radius = d_treeStatus->radius;
            if (!(radius > 0.0)) radius = 4.0;
            while (radius < 2.0 * xyzmax)
            {
                radius *= 2.0;
            }

            d_treeStatus->radius  = radius;
            d_treeStatus->bottom  = nNode;
            d_treeStatus->blkCnt  = 0;   /* Reset for next step */
            d_treeStatus->doneCnt = 0;

            if (d_critRadii)              /* present for TREECODE/SW93 */
            {
                d_critRadii[nNode] = radius;
            }

            /* Initialize root cell at the ORIGIN (0,0,0), matching
             * CPU's mw_zerov(Pos(t->root)). */
            d_mass[nNode]    = -1.0;
            d_start[nNode]   = 0;
            d_posXOut[nNode] = 0.0;
            d_posYOut[nNode] = 0.0;
            d_posZOut[nNode] = 0.0;

            #pragma unroll
            for (int k = 0; k < NBODY_CUDA_NSUB; ++k)
            {
                d_child[NBODY_CUDA_NSUB * nNode + k] = -1;
            }
        }
    }
}
#endif /* !NBODY_CUDA_DRIVER_API (device code) */

extern "C" NBodyStatus_int nbCUDALaunchBoundingBox(struct NBodyCUDABuffers* buffers,
                                                   int nbody,
                                                   int nNode)
{
    if (!buffers || !buffers->d_treeStatus) return NBODY_CUDA_ERROR;
    /* Use one block per SM so each block's per-block reduction has a
     * meaningful chunk of work. Matches the OpenCL ws->blocks[0] sizing
     * which equals di->maxCompUnits. */
    const int block = NBODY_CUDA_BLOCK;
    const int grid  = buffers->numSMs > 0 ? buffers->numSMs : 1;

    NB_LAUNCH(nbCUDABoundingBoxKernel, grid, block, buffers->d_posX,
                                             buffers->d_posY,
                                             buffers->d_posZ,
                                             buffers->d_minX,
                                             buffers->d_minY,
                                             buffers->d_minZ,
                                             buffers->d_maxX,
                                             buffers->d_maxY,
                                             buffers->d_maxZ,
                                             buffers->d_critRadii,
                                             buffers->d_masses,
                                             buffers->d_posX,
                                             buffers->d_posY,
                                             buffers->d_posZ,
                                             buffers->d_start,
                                             buffers->d_child,
                                             buffers->d_treeStatus,
                                             nbody,
                                             nNode);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, NBODY_GPU_TAG " boundingBox launch: %s\n", cudaGetErrorString(e));
        return NBODY_CUDA_ERROR;
    }
    return NBODY_CUDA_SUCCESS;
}

/* buildTreeClear: blank the cell-side child pointers ahead of buildTree.
 * Mirrors nbody_kernels.cl:879-896. */
#define NBODY_CUDA_NULL_BODY (-1)
#define NBODY_CUDA_WARPSIZE  32

#if !defined(NBODY_CUDA_DRIVER_API)  /* device code: excluded from MinGW host pass */
extern "C" __global__ void nbCUDABuildTreeClearKernel(int* __restrict__ d_child,
                                           double* __restrict__ d_posX,
                                           double* __restrict__ d_posY,
                                           double* __restrict__ d_posZ,
                                           int nbody,
                                           int nNode)
{
    const int top = NBODY_CUDA_NSUB * nNode;
    const int bot = NBODY_CUDA_NSUB * nbody;
    const int inc = blockDim.x * gridDim.x;
    int k = (bot & (-NBODY_GPU_WARPSIZE)) + (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (k < bot) k += inc;
    while (k < top)
    {
        d_child[k] = NBODY_CUDA_NULL_BODY;
        k += inc;
    }

}
#endif /* !NBODY_CUDA_DRIVER_API (device code) */

/* Deterministic Morton tree builder (default) or the legacy atomicCAS
 * builder (NBODY_BUILDTREE_MORTON=0, debugging only). */
static int nbCUDAUseMortonBuild(void)
{
    static int cached = -1;
    if (cached < 0)
    {
        const char* env = getenv("NBODY_BUILDTREE_MORTON");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached;
}

extern "C" NBodyStatus_int nbCUDALaunchBuildTreeClear(struct NBodyCUDABuffers* buffers,
                                                      int nNode)
{
    if (!buffers || !buffers->d_child) return NBODY_CUDA_ERROR;
    /* The Morton builder writes all eight child slots of every cell it
     * creates, and nothing reads the slots of other cells; only the
     * legacy builder (CAS insertion into empty slots) needs the clear. */
    if (nbCUDAUseMortonBuild()) return NBODY_CUDA_SUCCESS;
    const int block = NBODY_CUDA_BLOCK;
    const int grid  = buffers->numSMs > 0 ? buffers->numSMs : 1;
    NB_LAUNCH(nbCUDABuildTreeClearKernel, grid, block, buffers->d_child,
                                                buffers->d_posX,
                                                buffers->d_posY,
                                                buffers->d_posZ,
                                                buffers->nbody, nNode);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, NBODY_GPU_TAG " buildTreeClear launch: %s\n", cudaGetErrorString(e));
        return NBODY_CUDA_ERROR;
    }
    return NBODY_CUDA_SUCCESS;
}

/* ===========================================================
 * Morton-code based deterministic parallel buildTree.
 * ===========================================================
 *
 * The default atomicCAS-based parallel buildTree above produces a
 * GEOMETRICALLY-CORRECT tree across runs but its cell INDEX assignment
 * is timing-dependent (atomicSub on d_treeStatus->bottom returns
 * indices in CAS-winner order). With pinned host memory in play (opt #8
 * elaborate), the CUDA runtime's scheduling perturbation can flip
 * resolution of multi-way races, producing different INTERMEDIATE
 * cell-allocation orders. While the geometric tree is unchanged, the
 * scheduling perturbation also alters warp execution timing in
 * downstream kernels (forceTree warp-vote, summarization poll order),
 * which combined with FP non-associativity yields bit-different
 * per-step results.
 *
 * The Morton-code path eliminates atomicCAS entirely: it computes a
 * 63-bit Morton (z-order) code per body, deterministically sorts
 * bodies by (Morton, body_index), and constructs the tree top-down by
 * partitioning the sorted body list at each octree level. No atomic
 * contention, fully deterministic cell index assignment regardless of
 * GPU scheduling.
 *
 * Output is in the SAME format as the atomicCAS kernel:
 *   d_child[NSUB*cell + octant] = body_idx (0..nbody-1)
 *                                OR cell_idx (nbody..nNode)
 *                                OR -1 (empty)
 *   d_posX/Y/Z[cell] = cell geometric centre
 *   d_critRadii[cell] = cell size (passes through summarization
 *                       which overwrites with the actual opening
 *                       criterion radius)
 *   d_treeStatus->bottom = lowest cell index used
 *   d_treeStatus->radius = root size (unchanged from bounding box pass)
 */

/* Morton128 + Morton128Less + Morton128Decomposer are defined near
 * the top of this TU (above NBodyCUDABuffers) because the CUB
 * temp-storage query in nbCUDATreeBuffersAlloc needs the complete
 * type. The kernels below just use those declarations. */

/* Expand 42-bit input to 126 output bits (3*i positions). Returns
 * the result as a (lo, hi) pair packed into 128 bits. Linear loop
 * is fine — called once per body per step, parallel across 40K
 * threads, so per-build cost is in the µs range. */

/* ----- Phase-1 GPU offload: integrand evaluation for gauss_quad -----
 * Machine-generated bit-exact port of the CPU integrand call graph
 * (fun -> potentials/densities -> incomplete gamma -> stencils); see
 * nbody_cuda_phase1_integrand.h. atan's rare accurate phase surfaces
 * as NaN; the caller recomputes those nodes on the CPU. Validated
 * 400k-point bit-compare vs host. */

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

#if !defined(NBODY_CUDA_DRIVER_API)
#include "nbody_cuda_crlibm_exp.cuh"
#include "nbody_cuda_crlibm_atan.cuh"
static __device__ double nb_p1_atan(double x){ int u=0; double v=cuda_crlibm_atan_rn(x,&u); return u ? NB_DEV_NAN() : v; }
namespace nbp1 {
/* push/pop rather than a bare #undef: on MSVC's UCRT stderr exists only
 * as a macro (glibc also declares a variable), so #undef would lose it. */
#pragma push_macro("stderr")
#pragma push_macro("fprintf")
#undef stderr
#undef fprintf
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
#pragma pop_macro("fprintf")
#pragma pop_macro("stderr")
#undef NB_P1_QUAL
}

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

/* Per-thread variant (one node per thread, calls nbp1::fun directly).
 * Never launched by the app: it exists for tools/phase1_harness. It is
 * compiled only on request because its many call sites keep get_density
 * alive as an out-of-line function, which on gfx1100-gfx1103 is the
 * function with the return-address-clobbering long jumps described
 * above (the build check then fails). */
#if defined(NBODY_PHASE1_FUN_KERNEL)
extern "C" __global__ void nbCUDAPhase1FunKernel(
    const double* __restrict__ xs, int n,
    nbp1::Dwarf c1, nbp1::Dwarf c2, double energy, int isDark,
    double* __restrict__ out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nbp1::fun(xs[i], &c1, &c2, energy, isDark);
}
#endif /* NBODY_PHASE1_FUN_KERNEL */

/* set from nbMain when the app runs with --use-gpu */
extern "C" { int nbCUDAPhase1Enable = 0; }
extern "C" { int nbCUDAPhase1Force = -1; }

extern "C" int nbCUDAPhase1Eval(const double* xs, const double* es, int n,
                                const void* c1, const void* c2,
                                int isDark, double* out)
{
    static double* d_x = NULL; static double* d_o = NULL; static int cap = 0; static int broken = 0;
    static int policy = -2;   /* -2 undecided, 0 declined, 1 offload */
    if (policy == -2)
    {
        if (nbCUDAPhase1Force == 1)
        {
            policy = 1;
            fprintf(stderr, "[nbody] phase-1 GPU offload forced on (--phase1-gpu=1)\n");
        }
        else if (nbCUDAPhase1Force == 0)
        {
            policy = 0;
            fprintf(stderr, "[nbody] phase-1 GPU offload forced off (--phase1-gpu=0)\n");
        }
        else
        {
            /* GPU is the default everywhere, including RDNA (slower in
             * wall-clock at 4+ CPU threads, but a GPU app should leave
             * the CPU free); --phase1-gpu=0 selects the CPU path. */
            policy = 1;
        }
    }
    if (policy != 1) return -1;
    if (broken || n < 0) return -1;
    if (n == 0) return 0;   /* probe: offload available */
    static double* h_in = NULL; static double* h_out = NULL;
#if !defined(__HIP__)
    /* Device-side addresses of h_in / h_out (zero-copy), NULL if the
     * pinned buffers are not mapped into the device address space. */
    static double* z_in = NULL; static double* z_out = NULL;
    /* Which way the calls go: -1 still measuring, 0 copies, 1 zero-copy. */
    static int zeroCopy = -1;
    static long   zcCalls = 0;
    static double zcTime[2] = { 0.0, 0.0 };
#endif
    if (n > cap) {
        if (d_x) cudaFree(d_x);
        if (d_o) cudaFree(d_o);
        if (h_in)  cudaFreeHost(h_in);
        if (h_out) cudaFreeHost(h_out);
        cap = n * 2 + 256;
        /* h_in / d_x hold xs[0..n) followed by es[0..n) */
#if defined(__HIP__)
        if (cudaMalloc((void**)&d_x, (size_t)cap*16) != cudaSuccess ||
            cudaMalloc((void**)&d_o, (size_t)cap*8) != cudaSuccess ||
            cudaMallocHost((void**)&h_in,  (size_t)cap*16) != cudaSuccess ||
            cudaMallocHost((void**)&h_out, (size_t)cap*8) != cudaSuccess) { broken = 1; return -1; }
#else
        if (cudaMalloc((void**)&d_x, (size_t)cap*16) != cudaSuccess ||
            cudaMalloc((void**)&d_o, (size_t)cap*8) != cudaSuccess ||
            cudaHostAlloc((void**)&h_in,  (size_t)cap*16, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostAlloc((void**)&h_out, (size_t)cap*8,  cudaHostAllocMapped) != cudaSuccess) { broken = 1; return -1; }
        z_in = NULL; z_out = NULL;
        if (cudaHostGetDevicePointer((void**)&z_in,  h_in,  0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**)&z_out, h_out, 0) != cudaSuccess || !z_in || !z_out)
        {
            cudaGetLastError();
            z_in = NULL; z_out = NULL;
            zeroCopy = 0;
        }
#endif
    }
    /* Pinned staging and ONE stream sync per call, the same shape as the
     * driver-API path below. A call is latency-bound (about 8k nodes;
     * ~50k calls for a 40k-body dwarf), so round trips are what it costs.
     *  HIP:  hipHostMalloc memory is mapped into the device address
     *        space, so the kernel reads its inputs and writes its results
     *        straight through the pinned buffers (zero-copy). Radeon VII,
     *        Linux: 0.23 ms per call with synchronous copies, 0.22 ms
     *        with async copies, 0.14 ms zero-copy.
     *  CUDA: the same zero-copy through mapped pinned memory, or async
     *        copies in and out; which is faster depends on the system
     *        (A100, Linux: 57 us per call zero-copy, 77 us with copies,
     *        of which 17 us is the copy in and 9 us the copy out), so
     *        the first calls time both and the rest use the faster one.
     *        The values the kernel reads and writes are the same either
     *        way. */
#if !defined(__HIP__)
    /* Calls 0-15 warm up (copies), then 64 calls each way are timed. */
    enum { NB_P1_ZC_WARM = 16, NB_P1_ZC_SAMPLE = 64 };
    int zcNow = (zeroCopy >= 0) ? zeroCopy
              : (zcCalls >= NB_P1_ZC_WARM + NB_P1_ZC_SAMPLE) ? 1 : 0;
    struct timespec zc0, zc1;
    if (zeroCopy < 0) clock_gettime(CLOCK_MONOTONIC, &zc0);
#endif
    /* Developer timing of one call's parts (NBODY_P1_PROF=1: totals every
     * 10000 calls; =2 also waits after the copy in and after the kernel,
     * which separates their run times but adds two waits). */
    static int p1Prof = -1;
    static double p1T[6]; static long p1Calls = 0; static double p1Nodes = 0.0;
    if (p1Prof < 0) { const char* e = getenv("NBODY_P1_PROF"); p1Prof = e ? atoi(e) : 0; }
    struct timespec p1ts[6];
#define NB_P1_MARK(i) do { if (p1Prof) clock_gettime(CLOCK_MONOTONIC, &p1ts[i]); } while (0)
    NB_P1_MARK(0);
    memcpy(h_in, xs, (size_t)n*8);
    memcpy(h_in + n, es, (size_t)n*8);
    nbp1::Dwarf a, b;
    memcpy(&a, c1, sizeof(a)); memcpy(&b, c2, sizeof(b));
    NB_P1_MARK(1);
    {
#if defined(__HIP__)
        double* k_x = h_in; double* k_o = h_out;
        cudaError_t le = cudaSuccess;
#else
        double* k_x = zcNow ? z_in  : d_x;
        double* k_o = zcNow ? z_out : d_o;
        cudaError_t le = zcNow ? cudaSuccess
                               : cudaMemcpyAsync(d_x, h_in, (size_t)n*16, cudaMemcpyHostToDevice, 0);
#endif
        if (p1Prof >= 2) cudaStreamSynchronize(0);
        NB_P1_MARK(2);
        if (le == cudaSuccess)
        {
            nbCUDAPhase1FunDedupKernel<<<(n + NB_P1_NODES_PER_BLOCK - 1) / NB_P1_NODES_PER_BLOCK,
                                         NB_P1_SLOTS * NB_P1_NODES_PER_BLOCK>>>(k_x, k_x + n, n, a, b, isDark, k_o);
            le = cudaGetLastError();
        }
        if (p1Prof >= 2) cudaStreamSynchronize(0);
        NB_P1_MARK(3);
#if !defined(__HIP__)
        if (le == cudaSuccess && !zcNow)
            le = cudaMemcpyAsync(h_out, d_o, (size_t)n*8, cudaMemcpyDeviceToHost, 0);
#endif
        NB_P1_MARK(4);
        if (le == cudaSuccess)
            le = cudaStreamSynchronize(0);
        NB_P1_MARK(5);
        if (p1Prof)
        {
            for (int i = 0; i < 5; ++i)
                p1T[i] += (double) (p1ts[i+1].tv_sec - p1ts[i].tv_sec) + 1.0e-9 * (double) (p1ts[i+1].tv_nsec - p1ts[i].tv_nsec);
            p1Nodes += n;
            if (++p1Calls % 10000 == 0)
                fprintf(stderr, "[p1-prof] %ld calls, %.0f nodes per call; us per call: host copy %.1f  copy in %.1f  kernel %.1f  copy out (issue) %.1f  wait %.1f  = %.1f\n",
                        p1Calls, p1Nodes / p1Calls, 1e6*p1T[0]/p1Calls, 1e6*p1T[1]/p1Calls, 1e6*p1T[2]/p1Calls,
                        1e6*p1T[3]/p1Calls, 1e6*p1T[4]/p1Calls, 1e6*(p1T[0]+p1T[1]+p1T[2]+p1T[3]+p1T[4])/p1Calls);
        }
#undef NB_P1_MARK
#if !defined(__HIP__)
        if (le != cudaSuccess && zcNow)
        {
            /* Zero-copy did not work here: this call and the rest go
             * through the copies. */
            cudaGetLastError();
            zeroCopy = 0; zcNow = 0;
            le = cudaMemcpyAsync(d_x, h_in, (size_t)n*16, cudaMemcpyHostToDevice, 0);
            if (le == cudaSuccess)
            {
                nbCUDAPhase1FunDedupKernel<<<(n + NB_P1_NODES_PER_BLOCK - 1) / NB_P1_NODES_PER_BLOCK,
                                             NB_P1_SLOTS * NB_P1_NODES_PER_BLOCK>>>(d_x, d_x + n, n, a, b, isDark, d_o);
                le = cudaGetLastError();
            }
            if (le == cudaSuccess) le = cudaMemcpyAsync(h_out, d_o, (size_t)n*8, cudaMemcpyDeviceToHost, 0);
            if (le == cudaSuccess) le = cudaStreamSynchronize(0);
        }
        else if (le == cudaSuccess && zeroCopy < 0)
        {
            clock_gettime(CLOCK_MONOTONIC, &zc1);
            if (zcCalls >= NB_P1_ZC_WARM)
                zcTime[zcNow] += (double) (zc1.tv_sec - zc0.tv_sec) + 1.0e-9 * (double) (zc1.tv_nsec - zc0.tv_nsec);
            if (++zcCalls == NB_P1_ZC_WARM + 2 * NB_P1_ZC_SAMPLE)
            {
                zeroCopy = (zcTime[1] < zcTime[0]) ? 1 : 0;
                if (p1Prof)
                    fprintf(stderr, "[p1-prof] us per call: copies %.1f, zero-copy %.1f -> %s\n",
                            1e6 * zcTime[0] / NB_P1_ZC_SAMPLE, 1e6 * zcTime[1] / NB_P1_ZC_SAMPLE,
                            zeroCopy ? "zero-copy" : "copies");
            }
        }
#endif
        if (le != cudaSuccess)
        {
            fprintf(stderr, NBODY_GPU_TAG " phase-1 GPU offload failed (%s); using the CPU path\n",
                    cudaGetErrorString(le));
            broken = 1;
            return -1;
        }
    }
    memcpy(out, h_out, (size_t)n*8);
    return 0;
}
#else
/* Windows driver-API build: same offload through cuLaunchKernel. The
 * Dwarf structs are passed as raw parameter bytes (cuLaunchKernel
 * reads sizes from kernel metadata), so no device-type mirror needed. */
extern "C" { int nbCUDAPhase1Enable = 0; }
extern "C" { int nbCUDAPhase1Force = -1; }
extern "C" int nbCUDAPhase1Eval(const double* xs, const double* es, int n,
                                const void* c1, const void* c2,
                                int isDark, double* out)
{
    static CUdeviceptr d_x = 0, d_o = 0; static int cap = 0; static int broken = 0;
    static int policy = -2;
    if (policy == -2) {
        policy = (nbCUDAPhase1Force == 0) ? 0 : 1;   /* default on */
        if (nbCUDAPhase1Force == 1)
            fprintf(stderr, "[nbody] phase-1 GPU offload forced on (--phase1-gpu=1)\n");
        else if (nbCUDAPhase1Force == 0)
            fprintf(stderr, "[nbody] phase-1 GPU offload forced off (--phase1-gpu=0)\n");
    }
    if (policy != 1 || broken || n < 0) return -1;
    if (nbCudaLoadModule()) { broken = 1; return -1; }
    if (n == 0) return 0;   /* probe: offload available */

    static double* h_in = NULL; static double* h_out = NULL;
    if (n > cap) {
        if (d_x) cuMemFree(d_x);
        if (d_o) cuMemFree(d_o);
        if (h_in)  cuMemFreeHost(h_in);
        if (h_out) cuMemFreeHost(h_out);
        cap = n * 2 + 256;
        /* h_in / d_x hold xs[0..n) followed by es[0..n) */
        if (cuMemAlloc(&d_x, (size_t)cap*16) != CUDA_SUCCESS ||
            cuMemAlloc(&d_o, (size_t)cap*8) != CUDA_SUCCESS ||
            cuMemHostAlloc((void**)&h_in,  (size_t)cap*16, 0) != CUDA_SUCCESS ||
            cuMemHostAlloc((void**)&h_out, (size_t)cap*8, 0) != CUDA_SUCCESS)
        { broken = 1; return -1; }
    }
    memcpy(h_in, xs, (size_t)n*8);
    memcpy(h_in + n, es, (size_t)n*8);
#if defined(NBODY_HIP_DRIVER_API)
    /* HIP: hipHostMalloc memory is mapped into the device address space,
     * so the kernel reads its inputs and writes its results straight
     * through the pinned buffers. A phase-1 call is latency-bound, and on
     * Windows the copy-in and copy-out each cost about one ~100 us round
     * trip: zero-copy halves the cost of a call. */
    CUdeviceptr k_x = (CUdeviceptr)(uintptr_t)h_in;
    CUdeviceptr k_o = (CUdeviceptr)(uintptr_t)h_out;
#else
    /* CUDA: cuMemHostAlloc(.., 0) memory isn't device-mapped; copy. */
    CUdeviceptr k_x = d_x, k_o = d_o;
    if (cuMemcpyHtoDAsync(d_x, h_in, (size_t)n*16, 0) != CUDA_SUCCESS) { broken = 1; return -1; }
#endif
    CUdeviceptr k_e = (CUdeviceptr)((uintptr_t)k_x + (uintptr_t)n * 8);   /* void* on HIP */
    void* params[] = { &k_x, &k_e, &n, (void*)c1, (void*)c2, &isDark, &k_o, NULL };
    {
        CUresult le = cuLaunchKernel(nbfn_nbCUDAPhase1FunDedupKernel,
                                     (unsigned)((n + NB_P1_NODES_PER_BLOCK - 1) / NB_P1_NODES_PER_BLOCK), 1, 1,
                                     NB_P1_SLOTS * NB_P1_NODES_PER_BLOCK, 1, 1, 0, 0, params, NULL);
#if !defined(NBODY_HIP_DRIVER_API)
        if (le == CUDA_SUCCESS)
            le = cuMemcpyDtoHAsync(h_out, d_o, (size_t)n*8, 0);
#endif
        if (le == CUDA_SUCCESS)
            le = cuStreamSynchronize(0);
        if (le != CUDA_SUCCESS)
        {
            fprintf(stderr, NBODY_GPU_TAG " phase-1 GPU offload failed (error %d); using the CPU path\n", (int) le);
            broken = 1;
            return -1;
        }
    }
    memcpy(out, h_out, (size_t)n*8);
    return 0;
}

#endif

#if (!defined(NBODY_CUDA_DRIVER_API) && !defined(__HIP__)) || defined(NBODY_HIP_GENCO)
/* Compiled for: every nvcc build (dead code on Linux, launched by the
 * CUDA Windows driver-API host) and the HIP genco device compile for
 * the Windows HIP app (-DNBODY_HIP_GENCO), whose MinGW host also can't
 * orchestrate rocPRIM. The normal Linux HIP build keeps rocPRIM and
 * excludes these. The warp logic is wavefront-agnostic (64-bit ballot +
 * warpSize), so the stable permutation is identical on wave32 and
 * wave64 and matches both CUB and rocPRIM bit for bit. */

/* Ballot/popcount abstraction: HIP __ballot is 64-bit and mask-free;
 * CUDA __ballot_sync is 32-bit and takes an active mask. Both widen to
 * a 64-bit lane mask; only the low warpSize bits are ever populated. */
#if defined(__HIP__)
#  define NB_BALLOT(pred) ((unsigned long long)__ballot((int)(pred)))
#else
#  define NB_BALLOT(pred) ((unsigned long long)__ballot_sync(0xFFFFFFFFu, (int)(pred)))
#endif
#define NB_POPCLL(x) ((unsigned int)__popcll((unsigned long long)(x)))

/* ----- Windows driver-API stable radix sort (CUB replacement) -----
 * LSD radix sort over the full 128-bit Morton key, 16 passes of 8 bits,
 * (key, int value) pairs, ASCENDING and STABLE - exactly the contract
 * cub::DeviceRadixSort::SortPairs provides, so the output permutation
 * (and therefore the tree and every downstream bit) is identical.
 *
 * Layout per pass: chunk = 1024 elements per block (4 rounds of 256).
 * K1 histogram -> K2 single-block exclusive scan (digit-major, so
 * offsets are ordered digit 0..255, block 0..N: global stable order) ->
 * K3 scatter with block-local stable ranks built from per-round
 * warp-ballot multisplit (round order then lane order = index order).
 * Deterministic by construction: no atomics on the scatter path.
 * Compiled into the fatbin on every build; only launched by the
 * driver-API host (nbWinRadixSortPairs). */

#define NB_WSORT_BLOCK 256
#define NB_WSORT_CHUNK 1024

extern "C" __global__ void nbCUDAWinSortHistKernel(
    const Morton128* __restrict__ keys,
    int n, int pass,
    unsigned int* __restrict__ hist /* [256 * gridDim.x], digit-major */)
{
    __shared__ unsigned int sh[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sh[i] = 0u;
    __syncthreads();

    const int base = blockIdx.x * NB_WSORT_CHUNK;
    const int shift = (pass & 7) * 8;
    for (int r = 0; r < 4; ++r)
    {
        int i = base + r * NB_WSORT_BLOCK + threadIdx.x;
        if (i < n)
        {
            unsigned long long w = (pass < 8) ? keys[i].lo : keys[i].hi;
            atomicAdd(&sh[(unsigned)(w >> shift) & 0xFFu], 1u);
        }
    }
    __syncthreads();
    for (int d = threadIdx.x; d < 256; d += blockDim.x)
        hist[(size_t)d * gridDim.x + blockIdx.x] = sh[d];
}

extern "C" __global__ void nbCUDAWinSortScanKernel(
    unsigned int* __restrict__ hist, int total)
{
    /* single-block sequential-chunk exclusive scan; total <= ~64K so a
     * simple deterministic loop by thread 0 over per-thread partials
     * would be slow - use classic two-phase: threads scan strided
     * chunks, thread 0 scans chunk sums. Deterministic (integers). */
    __shared__ unsigned int chunkSum[NB_WSORT_BLOCK];
    const int per = (total + blockDim.x - 1) / blockDim.x;
    const int lo = threadIdx.x * per;
    const int hi = min(lo + per, total);
    unsigned int sum = 0;
    for (int i = lo; i < hi; ++i) { unsigned int v = hist[i]; hist[i] = sum; sum += v; }
    chunkSum[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        unsigned int run = 0;
        for (int t = 0; t < (int)blockDim.x; ++t) { unsigned int v = chunkSum[t]; chunkSum[t] = run; run += v; }
    }
    __syncthreads();
    const unsigned int add = chunkSum[threadIdx.x];
    for (int i = lo; i < hi; ++i) hist[i] += add;
}

extern "C" __global__ void nbCUDAWinSortScatterKernel(
    const Morton128* __restrict__ keysIn,
    const int*       __restrict__ valsIn,
    Morton128*       __restrict__ keysOut,
    int*             __restrict__ valsOut,
    int n, int pass,
    const unsigned int* __restrict__ hist /* scanned, digit-major */)
{
    __shared__ unsigned int base[256];      /* global scatter base per digit for this block */
    __shared__ unsigned int done[256];      /* elements of each digit already scattered (prior rounds) */
    __shared__ unsigned int warpHist[8][256];

    for (int i = threadIdx.x; i < 256; i += blockDim.x)
    {
        base[i] = hist[(size_t)i * gridDim.x + blockIdx.x];
        done[i] = 0u;
    }
    __syncthreads();

    const int cbase = blockIdx.x * NB_WSORT_CHUNK;
    const int shift = (pass & 7) * 8;
    const int warp  = threadIdx.x / warpSize;
    const int lane  = threadIdx.x % warpSize;

    for (int r = 0; r < 4; ++r)
    {
        const int i = cbase + r * NB_WSORT_BLOCK + threadIdx.x;
        const bool alive = (i < n);
        unsigned int digit = 0;
        Morton128 k; int v = 0;
        if (alive)
        {
            k = keysIn[i]; v = valsIn[i];
            unsigned long long w = (pass < 8) ? k.lo : k.hi;
            digit = (unsigned)(w >> shift) & 0xFFu;
        }

        /* warp-local stable rank among same-digit lanes (ballot per bit).
         * 64-bit masks so wave64 works; only low warpSize bits are set. */
        unsigned long long peers = NB_BALLOT(alive);
        for (int b = 0; b < 8; ++b)
        {
            unsigned int bit = (digit >> b) & 1u;
            unsigned long long mask = NB_BALLOT(bit && alive);
            peers &= bit ? mask : ~mask;
        }
        const unsigned long long lower = peers & (((unsigned long long)1 << lane) - 1ull);
        const unsigned int wrank = NB_POPCLL(lower);
        const unsigned int wcnt  = NB_POPCLL(peers);

        /* per-warp digit counts for cross-warp (warp-order) offsets */
        for (int d = lane; d < 256; d += warpSize) warpHist[warp][d] = 0u;
        __syncthreads();
        if (alive && wrank == 0) warpHist[warp][digit] = wcnt;
        __syncthreads();

        if (alive)
        {
            unsigned int before = 0;
            for (int w2 = 0; w2 < warp; ++w2) before += warpHist[w2][digit];
            const unsigned int dst = base[digit] + done[digit] + before + wrank;
            keysOut[dst] = k;
            valsOut[dst] = v;
        }
        __syncthreads();
        /* fold this round's counts into done[] (single writer per digit) */
        if (alive && wrank == 0)
        {
            atomicAdd(&done[digit], wcnt);   /* shared, counts only: deterministic sum */
        }
        __syncthreads();
    }
}

/* Never called. The WinSort kernels are launched only from the
 * driver-API host TU (nbody_cuda_win_sort.cpp), which the device-link
 * pass cannot see; without a host-side reference nvlink would strip
 * them from the linked cubin and the Windows fatbin would lose them. */
extern "C" void nbWinSortKernelKeepAlive(void)
{
    nbCUDAWinSortHistKernel<<<1, 1>>>(NULL, 0, 0, NULL);
    nbCUDAWinSortScanKernel<<<1, 1>>>(NULL, 0);
    nbCUDAWinSortScatterKernel<<<1, 1>>>(NULL, NULL, NULL, NULL, 0, 0, NULL);
}

#endif /* !NBODY_CUDA_DRIVER_API (win sort kernels) */

#if !defined(NBODY_CUDA_DRIVER_API)  /* device code: excluded from MinGW host pass */
__device__ __forceinline__ void mortonExpandBits42(unsigned long long v,
                                                    unsigned long long* out_lo,
                                                    unsigned long long* out_hi)
{
    unsigned long long lo = 0, hi = 0;
    #pragma unroll
    for (int i = 0; i < 42; ++i)
    {
        unsigned long long bit = (v >> i) & 1ULL;
        int pos = 3 * i;
        if (pos < 64) lo |= bit << pos;
        else          hi |= bit << (pos - 64);
    }
    *out_lo = lo;
    *out_hi = hi;
}

/* Extract the 3-bit octant code at tree depth d from a 128-bit
 * Morton key. Octant bits live at positions (125 - 3d, 124 - 3d,
 * 123 - 3d) of the 126-bit Morton; we read the 3-bit slice starting
 * at p = 123 - 3d.
 *
 * For 42-bit-per-axis Morton, depth ranges over [0, 41] before the
 * Morton bits run out. The fused tree builder caps the level loop
 * at NBODY_CUDA_MAXDEPTH = 26, well within this range. */
__device__ __forceinline__ unsigned int morton128_octant(const Morton128& m, int depth)
{
    const int p = 123 - 3 * depth;
    if (p >= 64)
    {
        return (unsigned int) ((m.hi >> (p - 64)) & 7ULL);
    }
    if (p <= 61)
    {
        return (unsigned int) ((m.lo >> p) & 7ULL);
    }
    /* Straddle: bits at p=62 or p=63 straddle the 64-bit boundary. */
    if (p == 63)
    {
        /* bits 63 (lo), 64 (hi[0]), 65 (hi[1]) */
        unsigned long long low_part = (m.lo >> 63) & 1ULL;            /* bit 0 of result */
        unsigned long long hi_part  = (m.hi & 3ULL) << 1;             /* bits 1..2 of result */
        return (unsigned int) (low_part | hi_part);
    }
    /* p == 62: bits 62 (lo), 63 (lo), 64 (hi[0]) */
    unsigned long long low_part = (m.lo >> 62) & 3ULL;                /* bits 0..1 of result */
    unsigned long long hi_part  = (m.hi & 1ULL) << 2;                 /* bit 2 of result */
    return (unsigned int) (low_part | hi_part);
}

/* floor((p + half) / rsize * 2^42), computed EXACTLY, clamped to
 * [0, 2^42 - 1].
 *
 * The CPU tree (nbSubIndex) puts a body in the upper half of a cell
 * when midpoint <= p, comparing the exact double p with an exactly
 * representable midpoint. The key must make the same call at every
 * level. rsize is a power of two, so the division and the scaling are
 * exact and the only rounding is p + half: when p lies just below a
 * cell boundary (e.g. p = 21.749999999999996, boundary 21.75), the
 * rounded sum can land ON the boundary and the body would go to the
 * upper octant while the CPU puts it in the lower one -- a different
 * tree, a different force, and a CPU/GPU mismatch on long runs.
 * Fast2Sum gives the rounding error e exactly (|half| >= |p| inside the
 * root cell); since |e| <= ulp(sum)/2 is far below one key unit
 * (rsize * 2^-42), floor(exact) = floor(rounded) - 1 exactly when the
 * rounded scaled sum is an integer and e < 0. */
__device__ __forceinline__ unsigned long long nbMortonQuantize(double p, double half, double rsize)
{
    const double scale = (double) (1ULL << 42);
    const unsigned long long MAX_Q = (1ULL << 42) - 1ULL;
    const double s = p + half;
    const double e = p - (s - half);
    double t = s / rsize;
    if (t < 0.0) t = 0.0; else if (t > 1.0) t = 1.0;
    const double qd = t * scale;
    unsigned long long q = (unsigned long long) qd;
    if (e < 0.0 && (double) q == qd && q > 0ULL) --q;
    if (q > MAX_Q) q = MAX_Q;
    return q;
}

/* Compute 128-bit Morton code for each body. 42 bits per axis × 3
 * axes = 126 output bits. The code packs interleaved bits of
 * normalised (px, py, pz) ∈ [0,1] so that bodies in the same root
 * octant share a 3-bit prefix, same depth-2 octant share 6-bit prefix,
 * etc. Octant code at depth d = (X<<2)|(Y<<1)|Z, matching the
 * per-cell octant index used by the BH walk and summarization.
 *
 * Normalisation: pos ∈ [-rsize/2, +rsize/2] → t = (pos+half)/rsize
 * ∈ [0,1]. Multiply by 2^42 and truncate. 42 bits / axis is enough
 * to resolve any cell down to legacy's MAXDEPTH=26 (which only
 * resolves bodies separated by 2^-26 of bbox). Beyond depth 26
 * Morton still has 16 bits of headroom.
 *
 * Bit interpretation: at depth d (0 = root), the octant index is
 * bits (125-3d, 124-3d, 123-3d) of the 126-bit Morton. The
 * morton128_octant() helper extracts this 3-bit slice from a
 * (lo, hi) pair. */
extern "C" __global__ void nbCUDAComputeMortonKernel(
    const double* __restrict__ d_posX,
    const double* __restrict__ d_posY,
    const double* __restrict__ d_posZ,
    Morton128* __restrict__ d_morton,
    int* __restrict__ d_idx,
    const struct NBodyCUDATreeStatus* __restrict__ d_treeStatus,
    int* __restrict__ d_flatS,
    int* __restrict__ d_flatPresent,
    int nbody)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nbody) return;

    /* Flat-tree bookkeeping, filled in by the level kernels below. */
    d_flatS[i] = 0;
    d_flatPresent[i] = 0;

    /* Root cell SIZE = d_treeStatus->radius (full edge length; bodies
     * live in [-rsize/2, +rsize/2]). Read once per kernel; the value
     * was set by boundingBox earlier in this step. */
    const double rsize = d_treeStatus->radius;

    const double px = d_posX[i];
    const double py = d_posY[i];
    const double pz = d_posZ[i];

    /* Map pos in [-rsize/2, +rsize/2] -> [0, 1] -> [0, 1<<42). Use
     * scale = 2^42 so that t = 0.5 (body at centre) lands on q = 2^41,
     * with bit-41 set — matches the atomicCAS kernel's "<=" octant
     * encoding (centre body goes to high octant). For t = 1.0 (body
     * at +rsize/2), q = 2^42, clamped to 2^42 - 1, still in high
     * octant. */
    const double half = 0.5 * rsize;
    const unsigned long long qx = nbMortonQuantize(px, half, rsize);
    const unsigned long long qy = nbMortonQuantize(py, half, rsize);
    const unsigned long long qz = nbMortonQuantize(pz, half, rsize);

    /* Expand each axis to a 126-bit (lo, hi) pair, then combine via
     * (mx<<2) | (my<<1) | mz across the 128-bit pair. */
    unsigned long long mx_lo, mx_hi, my_lo, my_hi, mz_lo, mz_hi;
    mortonExpandBits42(qx, &mx_lo, &mx_hi);
    mortonExpandBits42(qy, &my_lo, &my_hi);
    mortonExpandBits42(qz, &mz_lo, &mz_hi);

    /* 128-bit left shift by 2: lo<<2, hi = (hi<<2) | (lo>>62). */
    const unsigned long long mxs_lo = mx_lo << 2;
    const unsigned long long mxs_hi = (mx_hi << 2) | (mx_lo >> 62);
    /* 128-bit left shift by 1: lo<<1, hi = (hi<<1) | (lo>>63). */
    const unsigned long long mys_lo = my_lo << 1;
    const unsigned long long mys_hi = (my_hi << 1) | (my_lo >> 63);
    /* mz already at shift 0. */

    Morton128 m;
    m.lo = mxs_lo | mys_lo | mz_lo;
    m.hi = mxs_hi | mys_hi | mz_hi;
    d_morton[i] = m;
    d_idx[i] = i;
}

/* The previous launch-wrapper entry points
 * (nbCUDALaunchComputeMorton, nbCUDALaunchSortByMorton) have been
 * removed; the Morton orchestrator below calls
 * nbCUDAComputeMortonKernel and thrust::sort_by_key directly. */

/* Morton tree levels.
 *
 * Level L splits every cell of depth L into its octants: a binary
 * search for the 7 octant boundaries in the cell's range of the sorted
 * keys, then one child slot per octant (empty, a body, or a new cell
 * that is queued for level L + 1). Cell indices come from atomicSub on
 * d_treeStatus->bottom, so they differ from run to run, but the tree
 * (which bodies are under which cell) follows from the sorted keys
 * alone, and summarization and the force walk only depend on that.
 *
 * A dwarf's tree has about 20 levels and most of them hold a handful
 * of cells (40k bodies: 1 4 7 7 19 49 118 254 547 1202 2517 4566 5972
 * 3269 603 75 6 1 1). A kernel launch costs more than such a level, so
 * one launch of nbCUDAMortonLevelsKernel does either
 *   - one level with more cells than a block has threads, a cell per
 *     thread over the whole grid, or
 *   - in block 0 alone, every following level that fits in one block
 *     (a __syncthreads() between levels).
 * d_lvlState holds the cells queued per level ([l], filled by level
 * l - 1) and, per launch, the level it starts at ([NB_LVL_N + launch]):
 * each launch reads its own entry and writes the next one, so the
 * launches can be issued (and captured in a graph) without the host
 * knowing how the levels fall. The two cell queues alternate by level
 * parity. */
__device__ __forceinline__ void nbMortonSplitCell(
    const int c, const int depth,
    const Morton128* __restrict__ d_morton,
    const int* __restrict__ d_sortedIdx,
    const int* d_inCells, const int* d_inStart, const int* d_inEnd,
    int* d_outCells, int* d_outStart, int* d_outEnd,
    int* d_outCount,
    int* __restrict__ d_child,
    double* __restrict__ d_posX,
    double* __restrict__ d_posY,
    double* __restrict__ d_posZ,
    double* __restrict__ d_critRadii,
    double* __restrict__ d_masses,
    int* __restrict__ d_start,
    double* __restrict__ d_quadXX,
    double* __restrict__ d_quadXY,
    double* __restrict__ d_quadXZ,
    double* __restrict__ d_quadYY,
    double* __restrict__ d_quadYZ,
    double* __restrict__ d_quadZZ,
    struct NBodyCUDATreeStatus* d_treeStatus,
    int* __restrict__ d_flatLo,
    int* __restrict__ d_flatHi,
    int* __restrict__ d_flatP,
    int* __restrict__ d_flatS,
    int* __restrict__ d_flatPresent)
{
    const int cellIdx = d_inCells[c];
    const int start   = d_inStart[c];
    const int end     = d_inEnd[c];
    /* Cells that start at the same sorted body form a chain (each is the
     * first child of the previous one); myP is this cell's place in it. */
    const int myP     = d_flatP[cellIdx];

    /* Deepest level any cell's children populate, for quadMoments. */
    atomicMax(&d_treeStatus->maxDepth, depth + 1);

    /* 128-bit Morton boundary search: 7 binary searches in the
     * sorted d_morton range, using morton128_octant() to extract the
     * 3-bit octant code at this depth. 42 bits/axis covers depth
     * 0..41 — well past the legacy MAXDEPTH=26 cap, so the
     * rank-partition fallback below should never fire on a realistic
     * WU. */
    int boundaries[9];
    boundaries[0] = start;
    boundaries[8] = end;
    if (depth <= 41)
    {
        /* The seven searches side by side: each round issues its (up to
         * seven) key loads together, so a cell costs about log2(range)
         * load latencies and not seven times that. Each search is the
         * same lower-bound search as before, so the boundaries are the
         * same. */
        int lo[8], hi[8];
        #pragma unroll
        for (int o = 1; o < 8; ++o) { lo[o] = start; hi[o] = end; }
        for (;;)
        {
            unsigned int oct[8];
            bool any = false;
            #pragma unroll
            for (int o = 1; o < 8; ++o)
            {
                if (lo[o] < hi[o])
                {
                    oct[o] = morton128_octant(d_morton[(lo[o] + hi[o]) >> 1], depth);
                    any = true;
                }
            }
            if (!any) break;
            #pragma unroll
            for (int o = 1; o < 8; ++o)
            {
                if (lo[o] < hi[o])
                {
                    const int mid = (lo[o] + hi[o]) >> 1;
                    if (oct[o] < (unsigned int) o) lo[o] = mid + 1;
                    else hi[o] = mid;
                }
            }
        }
        #pragma unroll
        for (int o = 1; o < 8; ++o) boundaries[o] = lo[o];
    }
    else
    {
        /* Defensive only: depth >41 should never happen for realistic
         * WUs given NBODY_CUDA_MAXDEPTH=26. If hit, partition the
         * sorted body range evenly by rank so the tree-build still
         * terminates without orphan cells (which would NaN-hang quad
         * moments). errorCode is set so the host knows precision
         * was exceeded. */
        const int rangeLen = end - start;
        #pragma unroll
        for (int o = 0; o <= 8; ++o)
        {
            boundaries[o] = start + (o * rangeLen) / 8;
        }
        d_treeStatus->errorCode = 3;
    }

    /* Cell geometry (set by boundingBox for the root, by the previous
     * level for the others). */
    const double cx    = d_posX[cellIdx];
    const double cy    = d_posY[cellIdx];
    const double cz    = d_posZ[cellIdx];
    const double csize = d_critRadii[cellIdx];

    const double cellSize = 0.5  * csize;
    const double offset   = 0.25 * csize;
    const double nanD     = NB_DEV_NAN();

    #pragma unroll
    for (int o = 0; o < 8; ++o)
    {
        int s = boundaries[o];
        int e = boundaries[o + 1];
        int cnt = e - s;
        int slot = NBODY_CUDA_NSUB * cellIdx + o;

        if (cnt == 0)
        {
            d_child[slot] = -1;
        }
        else if (cnt == 1)
        {
            d_child[slot] = d_sortedIdx[s];
            d_flatPresent[s] = 1;
        }
        else if (depth + 1 > NBODY_CUDA_MAXDEPTH)
        {
            /* Depth cap: as the legacy builder, one body stays in the
             * slot, the others are lost, and errorCode reports it. The
             * legacy choice of that body depended on thread timing;
             * this keeps the last one of the range. */
            d_child[slot] = d_sortedIdx[e - 1];
            d_flatPresent[e - 1] = 1;
            d_treeStatus->errorCode = 1;
        }
        else
        {
            int newCell = atomicSub(&d_treeStatus->bottom, 1) - 1;

            double cnx = cx + ((o & 4) ? offset : -offset);
            double cny = cy + ((o & 2) ? offset : -offset);
            double cnz = cz + ((o & 1) ? offset : -offset);

            d_posX[newCell] = cnx;
            d_posY[newCell] = cny;
            d_posZ[newCell] = cnz;
            d_critRadii[newCell] = cellSize;

            /* "Not summarized yet" markers, as nbCUDASummarizationClearKernel
             * sets them (that launch is skipped after this builder). */
            d_masses[newCell] = -1.0;
            d_start[newCell]  = NBODY_CUDA_NULL_BODY;
            if (d_quadXX)               /* useQuad */
            {
                d_quadXX[newCell] = nanD;
                d_quadXY[newCell] = nanD;
                d_quadXZ[newCell] = nanD;
                d_quadYY[newCell] = nanD;
                d_quadYZ[newCell] = nanD;
                d_quadZZ[newCell] = nanD;
            }

            d_child[slot] = newCell;

            /* Flat-tree records. Only one cell per level starts at a
             * given body and deeper levels run later, so the plain
             * store leaves d_flatS[s] = chain length. */
            {
                const int newP = (s == start) ? myP + 1 : 0;
                d_flatLo[newCell] = s;
                d_flatHi[newCell] = e;
                d_flatP[newCell]  = newP;
                d_flatS[s]        = newP + 1;
            }

            int q = atomicAdd(d_outCount, 1);
            d_outCells[q] = newCell;
            d_outStart[q] = s;
            d_outEnd[q]   = e;
        }
    }
}

#define NB_MORTON_SPLIT(c, L)                                               \
    nbMortonSplitCell((c), (L), d_morton, d_sortedIdx,                      \
        ((L) & 1) ? d_qCellsB : d_qCellsA,                                  \
        ((L) & 1) ? d_qStartB : d_qStartA,                                  \
        ((L) & 1) ? d_qEndB   : d_qEndA,                                    \
        ((L) & 1) ? d_qCellsA : d_qCellsB,                                  \
        ((L) & 1) ? d_qStartA : d_qStartB,                                  \
        ((L) & 1) ? d_qEndA   : d_qEndB,                                    \
        d_lvlState + (L) + 1,                                               \
        d_child, d_posX, d_posY, d_posZ, d_critRadii, d_masses, d_start,    \
        d_quadXX, d_quadXY, d_quadXZ, d_quadYY, d_quadYZ, d_quadZZ,         \
        d_treeStatus, d_flatLo, d_flatHi, d_flatP, d_flatS, d_flatPresent)

extern "C" __global__ void nbCUDAMortonLevelsKernel(
    const Morton128* __restrict__ d_morton,
    const int* __restrict__ d_sortedIdx,
    int* d_qCellsA, int* d_qStartA, int* d_qEndA,
    int* d_qCellsB, int* d_qStartB, int* d_qEndB,
    int* d_lvlState,
    int* __restrict__ d_child,
    double* __restrict__ d_posX,
    double* __restrict__ d_posY,
    double* __restrict__ d_posZ,
    double* __restrict__ d_critRadii,
    double* __restrict__ d_masses,
    int* __restrict__ d_start,
    double* __restrict__ d_quadXX,
    double* __restrict__ d_quadXY,
    double* __restrict__ d_quadXZ,
    double* __restrict__ d_quadYY,
    double* __restrict__ d_quadYZ,
    double* __restrict__ d_quadZZ,
    struct NBodyCUDATreeStatus* d_treeStatus,
    int* __restrict__ d_flatLo,
    int* __restrict__ d_flatHi,
    int* __restrict__ d_flatP,
    int* __restrict__ d_flatS,
    int* __restrict__ d_flatPresent,
    int launch, int maxLevel)
{
    const int tid   = (int) threadIdx.x;
    const int nthr  = (int) blockDim.x;
    int* const d_cursor = d_lvlState + NB_LVL_N;

    int L   = d_cursor[launch];
    int cnt = (L < maxLevel) ? d_lvlState[L] : 0;

    if (cnt > nthr)
    {
        /* One level, a cell per thread over the whole grid. */
        if (blockIdx.x == 0 && tid == 0) d_cursor[launch + 1] = L + 1;
        const int c = (int) (blockIdx.x * blockDim.x) + tid;
        if (c < cnt) NB_MORTON_SPLIT(c, L);
        return;
    }

    /* Levels that fit in one block: block 0 runs them one after another.
     * Every thread of the block sees the same L and cnt. */
    if (blockIdx.x != 0) return;
    while (cnt > 0 && cnt <= nthr)
    {
        if (tid < cnt) NB_MORTON_SPLIT(tid, L);
        __syncthreads();
        ++L;
        cnt = (L < maxLevel) ? NBODY_SYNC_LOADI(d_lvlState, L) : 0;
    }
    if (tid == 0) d_cursor[launch + 1] = L;
}
#undef NB_MORTON_SPLIT

/* Seed: the root cell in queue A, level counts and launch cursors
 * zeroed, cell allocation restarted. One thread does all of it. */
extern "C" __global__ void nbCUDAMortonSeedRootKernel(int* d_qCellsA,
                                           int* d_qStartA,
                                           int* d_qEndA,
                                           int* d_lvlState,
                                           struct NBodyCUDATreeStatus* d_treeStatus,
                                           int* d_flatLo,
                                           int* d_flatHi,
                                           int* d_flatP,
                                           int* d_flatS,
                                           int nNode,
                                           int nbody)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        d_flatLo[nNode] = 0;
        d_flatHi[nNode] = nbody;
        d_flatP[nNode]  = 0;
        d_flatS[0]      = 1;
        d_qCellsA[0] = nNode;
        d_qStartA[0] = 0;
        d_qEndA[0]   = nbody;
        for (int l = 0; l < 2 * NB_LVL_N; ++l) d_lvlState[l] = 0;
        d_lvlState[0] = 1;
        /* Cell allocation restarts at the top, so a build can be repeated
         * (the value the bounding-box kernel sets). */
        d_treeStatus->bottom = nNode;
    }
}
#endif /* !NBODY_CUDA_DRIVER_API (device code) */

static int nbCUDAUseFlatWalk(void);
#ifndef NBODY_CUDA_DRIVER_API
extern "C" __global__ void nbCUDAFlatScanKernel(const int* __restrict__ d_flatS,
                                                const int* __restrict__ d_flatPresent,
                                                int* __restrict__ d_flatT,
                                                int* __restrict__ d_blockSum,
                                                int nbody, int pass);
#endif

/* Developer timing of the parts of the Morton build (NBODY_MORTON_PROF=1):
 * the build then runs without its graph, with a wait after each part,
 * and prints the totals every 500 builds. Not for production runs. */
static int nbMortonProfOn(void)
{
    static int on = -1;
    if (on < 0) { const char* e = getenv("NBODY_MORTON_PROF"); on = (e && atoi(e) > 0) ? 1 : 0; }
    return on;
}
static double nbMortonProfAcc[6];
static double nbMortonProfLaunch[24];   /* per level launch */
static double nbMortonProfLast;
static long   nbMortonProfCalls;
static void nbMortonProfMark(int part, cudaStream_t stream)
{
    if (!nbMortonProfOn()) return;
    struct timespec t;
    if (part >= 0) cudaStreamSynchronize(stream);
    clock_gettime(CLOCK_MONOTONIC, &t);
    const double now = (double) t.tv_sec + 1.0e-9 * (double) t.tv_nsec;
    if (part >= 0) nbMortonProfAcc[part] += now - nbMortonProfLast;
    nbMortonProfLast = now;
}

/* Issue the whole Morton tree build onto `stream` (captured into a
 * graph by nbCUDAMortonRun): keys, sort of the top 3 * levels key
 * bits, seed, `launches` level launches, and the level state back to
 * the host. */
static cudaError_t nbCUDAMortonRecord(struct NBodyCUDABuffers* buffers,
                                      int nbody, int nNode,
                                      int levels, int launches,
                                      cudaStream_t stream)
{
    cudaError_t err;

    const int block = NBODY_CUDA_BLOCK;
    const int grid  = (nbody + block - 1) / block;

    /* Keys -> *Scratch arrays. */
    NB_LAUNCH_S(nbCUDAComputeMortonKernel, grid, block, 0, stream,
        buffers->d_posX, buffers->d_posY, buffers->d_posZ,
        buffers->d_mortonScratch, buffers->d_sortedIdxScratch,
        buffers->d_treeStatus, buffers->d_flatS, buffers->d_flatPresent, nbody);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    nbMortonProfMark(0, stream);

    /* Radix sort. `levels` levels of the tree only look at the top
     * 3 * levels bits of the 126-bit key, so only those are sorted
     * (the caller checks that the tree ended within `levels` levels,
     * which also means no two bodies share those bits: the order is
     * then the full-key order). */
    int sortBegin = 126 - 3 * levels;
    if (sortBegin < 0) sortBegin = 0;
#ifndef NBODY_CUDA_DRIVER_API
    err = cub::DeviceRadixSort::SortPairs(
        buffers->d_sortTempStorage, buffers->sortTempBytes,
        (const Morton128*) buffers->d_mortonScratch,
        (Morton128*)       buffers->d_morton,
        (const int*)       buffers->d_sortedIdxScratch,
        (int*)             buffers->d_sortedIdx,
        nbody,
        Morton128Decomposer{},
        sortBegin, 126, stream);
#else
    err = nbWinRadixSortPairs(buffers->d_mortonScratch, buffers->d_morton,
                              buffers->d_sortedIdxScratch, buffers->d_sortedIdx,
                              buffers->d_sortTempStorage, buffers->sortTempBytes,
                              nbody, sortBegin, stream);
#endif
    if (err != cudaSuccess) return err;
    nbMortonProfMark(1, stream);

    NB_LAUNCH_S(nbCUDAMortonSeedRootKernel, 1, 32, 0, stream,
        buffers->d_lvlInCells, buffers->d_lvlInStart, buffers->d_lvlInEnd,
        buffers->d_lvlState, buffers->d_treeStatus,
        buffers->d_flatLo, buffers->d_flatHi, buffers->d_flatP, buffers->d_flatS,
        nNode, nbody);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;

    for (int launch = 0; launch < launches; ++launch)
    {
        NB_LAUNCH_S(nbCUDAMortonLevelsKernel, grid, block, 0, stream,
            buffers->d_morton, buffers->d_sortedIdx,
            buffers->d_lvlInCells,  buffers->d_lvlInStart,  buffers->d_lvlInEnd,
            buffers->d_lvlOutCells, buffers->d_lvlOutStart, buffers->d_lvlOutEnd,
            buffers->d_lvlState,
            buffers->d_child,
            buffers->d_posX, buffers->d_posY, buffers->d_posZ,
            buffers->d_critRadii,
            buffers->d_masses, buffers->d_start,
            buffers->d_quadXX, buffers->d_quadXY, buffers->d_quadXZ,
            buffers->d_quadYY, buffers->d_quadYZ, buffers->d_quadZZ,
            buffers->d_treeStatus,
            buffers->d_flatLo, buffers->d_flatHi, buffers->d_flatP,
            buffers->d_flatS, buffers->d_flatPresent,
            launch, levels);
        if (nbMortonProfOn() && launch < 24)
        {
            /* per-launch time: taken out of part 2 again below */
            const double before = nbMortonProfAcc[5];
            nbMortonProfMark(5, stream);
            nbMortonProfLaunch[launch] += nbMortonProfAcc[5] - before;
        }
    }
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    nbMortonProfMark(2, stream);

    /* Depth-first node index scan for the flat force walk (after the
     * last level: it reads the per-body cell counts the levels wrote). */
    if (nbCUDAUseFlatWalk())
    {
        /* Two passes over a grid of blocks (see the kernel). The level
         * queues are free once the last level has run, so the first one
         * holds the per-block sums. */
        const int sgrid = (nbody + NB_SCAN_THREADS - 1) / NB_SCAN_THREADS;
        for (int pass = 0; pass < 2; ++pass)
        {
            NB_LAUNCH_S(nbCUDAFlatScanKernel, sgrid, NB_SCAN_THREADS, 0, stream,
                (const int*) buffers->d_flatS, (const int*) buffers->d_flatPresent,
                buffers->d_flatT, buffers->d_lvlInCells, nbody, pass);
        }
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
    }
    nbMortonProfMark(3, stream);

    return cudaMemcpyAsync(buffers->h_lvlState, buffers->d_lvlState,
                           2 * NB_LVL_N * sizeof(int),
                           cudaMemcpyDeviceToHost, stream);
}

/* Run the Morton build for (levels, launches) and wait for it. The
 * graph for a pair is captured on first use; the table holds the few
 * pairs a run moves between and reuses its slots in turn when full. */
static NBodyStatus_int nbCUDAMortonRun(struct NBodyCUDABuffers* buffers,
                                       int nbody, int nNode, int levels, int launches)
{
    cudaError_t err;
    int g;
    if (nbMortonProfOn())
    {
        cudaStreamSynchronize(buffers->mortonStream);     /* what earlier kernels still owe is not the build's */
        nbMortonProfMark(-1, buffers->mortonStream);
        if ((err = nbCUDAMortonRecord(buffers, nbody, nNode, levels, launches, buffers->mortonStream)) != cudaSuccess) {
            fprintf(stderr, NBODY_GPU_TAG " morton record (profile): %s\n", cudaGetErrorString(err));
            return NBODY_CUDA_ERROR;
        }
        nbMortonProfMark(4, buffers->mortonStream);
        if (++nbMortonProfCalls % 500 == 0)
            fprintf(stderr, "[morton-prof] %ld builds (levels %d, launches %d): keys %.3f  sort %.3f  seed+levels %.3f  scan %.3f  copy %.3f ms per build\n",
                    nbMortonProfCalls, levels, launches,
                    1000.0 * nbMortonProfAcc[0] / nbMortonProfCalls, 1000.0 * nbMortonProfAcc[1] / nbMortonProfCalls,
                    1000.0 * (nbMortonProfAcc[2] + nbMortonProfAcc[5]) / nbMortonProfCalls, 1000.0 * nbMortonProfAcc[3] / nbMortonProfCalls,
                    1000.0 * nbMortonProfAcc[4] / nbMortonProfCalls);
        if (nbMortonProfCalls % 500 == 0)
        {
            fprintf(stderr, "[morton-prof] level launches, us each:");
            for (int l = 0; l < launches && l < 24; ++l)
                fprintf(stderr, " %.0f", 1.0e6 * nbMortonProfLaunch[l] / nbMortonProfCalls);
            fprintf(stderr, "\n");
        }
        return NBODY_CUDA_SUCCESS;
    }
    for (g = 0; g < buffers->mortonGraphCount; ++g)
    {
        if (buffers->mortonGraphs[g].levels == levels && buffers->mortonGraphs[g].launches == launches)
            break;
    }
    if (g == buffers->mortonGraphCount)
    {
        if (buffers->mortonGraphCount < NB_MORTON_GRAPHS)
        {
            g = buffers->mortonGraphCount++;
        }
        else
        {
            g = buffers->mortonGraphNext;
            buffers->mortonGraphNext = (g + 1) % NB_MORTON_GRAPHS;
            if (buffers->mortonGraphs[g].exec)  cudaGraphExecDestroy(buffers->mortonGraphs[g].exec);
            if (buffers->mortonGraphs[g].graph) cudaGraphDestroy(buffers->mortonGraphs[g].graph);
        }
        buffers->mortonGraphs[g].levels   = -1;    /* not usable until instantiated */
        buffers->mortonGraphs[g].launches = -1;
        buffers->mortonGraphs[g].graph    = NULL;
        buffers->mortonGraphs[g].exec     = NULL;

        if ((err = cudaStreamBeginCapture(buffers->mortonStream,
                                          cudaStreamCaptureModeThreadLocal)) != cudaSuccess) {
            fprintf(stderr, NBODY_GPU_TAG " morton graph beginCapture: %s\n", cudaGetErrorString(err));
            return NBODY_CUDA_ERROR;
        }
        if ((err = nbCUDAMortonRecord(buffers, nbody, nNode, levels, launches, buffers->mortonStream)) != cudaSuccess) {
            cudaStreamEndCapture(buffers->mortonStream, &buffers->mortonGraphs[g].graph);
            fprintf(stderr, NBODY_GPU_TAG " morton record (capture): %s\n", cudaGetErrorString(err));
            return NBODY_CUDA_ERROR;
        }
        if ((err = cudaStreamEndCapture(buffers->mortonStream, &buffers->mortonGraphs[g].graph)) != cudaSuccess) {
            fprintf(stderr, NBODY_GPU_TAG " morton graph endCapture: %s\n", cudaGetErrorString(err));
            return NBODY_CUDA_ERROR;
        }
        if ((err = cudaGraphInstantiate(&buffers->mortonGraphs[g].exec,
                                         buffers->mortonGraphs[g].graph,
                                         nullptr, nullptr, 0)) != cudaSuccess) {
            fprintf(stderr, NBODY_GPU_TAG " morton graph instantiate: %s\n", cudaGetErrorString(err));
            return NBODY_CUDA_ERROR;
        }
        buffers->mortonGraphs[g].levels   = levels;
        buffers->mortonGraphs[g].launches = launches;
    }

    if ((err = cudaGraphLaunch(buffers->mortonGraphs[g].exec, buffers->mortonStream)) != cudaSuccess) {
        fprintf(stderr, NBODY_GPU_TAG " morton graph launch: %s\n", cudaGetErrorString(err));
        return NBODY_CUDA_ERROR;
    }
    /* This is where a step waits for the GPU (everything issued since
     * the previous step's build, then this build). A wait of many
     * seconds means a kernel loop ran into its guard or the card was
     * held up: say so, and stop at once if a guard fired, because the
     * state is no longer valid. */
    struct timespec w0, w1;
    clock_gettime(CLOCK_MONOTONIC, &w0);
    if ((err = cudaStreamSynchronize(buffers->mortonStream)) != cudaSuccess) {
        fprintf(stderr, NBODY_GPU_TAG " morton stream sync: %s\n", cudaGetErrorString(err));
        return NBODY_CUDA_ERROR;
    }
    clock_gettime(CLOCK_MONOTONIC, &w1);
    const double waited = (double) (w1.tv_sec - w0.tv_sec) + 1.0e-9 * (double) (w1.tv_nsec - w0.tv_nsec);
    if (waited > NB_SLOW_STEP_SECONDS)
    {
        const int code = nbCUDABuffersGetErrorCode(buffers);
        fprintf(stderr, NBODY_GPU_TAG " a step waited %.1f s for the GPU (errorCode %d)\n", waited, code);
        if (code < 0 || (code >= NB_ERR_WALK_ORDER && code <= NB_ERR_QUAD_STALLED))
        {
            fprintf(stderr, NBODY_GPU_TAG " a GPU kernel loop was cut short: stopping, the state is not valid\n");
            return NBODY_CUDA_ERROR;
        }
    }
    return NBODY_CUDA_SUCCESS;
}

/* Grid for the summarization and quadrupole-moment kernels. Their
 * threads wait for child cells that other threads of the same launch
 * finish, so no thread may ever wait for a block that has not been
 * dispatched yet: on a shared AMD card nothing guarantees that the rest
 * of a launch follows promptly (or at all, while its resident threads
 * spin), and the result is a kernel that never returns.
 *
 * Thread g takes the cells base + g, base + g + inc, ... (inc = threads
 * in the grid). A child always has a lower index than its parent. With
 * inc at least the number of cells a tree can have, each thread has at
 * most one cell, so every child is in the same block or in an earlier
 * one, and blocks are dispatched in order: a resident block then only
 * waits for blocks that are resident or done. (With the former grid of
 * 2 x numSMs a thread's second cell could depend on a first cell of a
 * later block.) Extra blocks find no cell and return at once. */
static int nbCUDASpinGrid(const struct NBodyCUDABuffers* buffers, int nNode)
{
    const int block = NBODY_CUDA_BLOCK;
    const int cells = nNode - buffers->nbody + 1;          /* cell indices are nbody..nNode */
    const int grid  = (cells + NBODY_GPU_WARPSIZE + block - 1) / block;
    return grid < 1 ? 1 : grid;
}

/* Developer diagnostic (called by the NBODY_GPU_PROFILE timer when the
 * summarization or quadrupole kernel took seconds): describe which
 * cells were left unfinished and which threads own them. The kernels
 * give thread g (block g / 64) the cells base + g, base + g + inc, ...
 * in rising order, so a thread whose first unfinished cell has every
 * child ready never handled a cell it could have ("origin"); a thread
 * whose first unfinished cell has an unfinished child merely gave up
 * waiting. `quad` selects the readiness test. */
extern "C" void nbCUDADumpStall(const struct NBodyCUDABuffers* buffers, int quad)
{
    if (!buffers || !buffers->d_treeStatus) return;
    const int nbody = buffers->nbody;
    const int nNode = buffers->nNode;
    struct NBodyCUDATreeStatus ts;
    double* mass = (double*) malloc((size_t) (nNode + 1) * sizeof(double));
    double* qxx  = (double*) malloc((size_t) (nNode + 1) * sizeof(double));
    int*    chl  = (int*)    malloc((size_t) (nNode + 1) * NBODY_CUDA_NSUB * sizeof(int));
    if (!mass || !qxx || !chl) { free(mass); free(qxx); free(chl); return; }
    cudaError_t e = cudaMemcpy(&ts, buffers->d_treeStatus, sizeof(ts), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(mass, buffers->d_masses, (size_t) (nNode + 1) * sizeof(double), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(chl, buffers->d_child, (size_t) (nNode + 1) * NBODY_CUDA_NSUB * sizeof(int), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess && quad && buffers->d_quadXX)
        e = cudaMemcpy(qxx, buffers->d_quadXX, (size_t) (nNode + 1) * sizeof(double), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess)
    {
        fprintf(stderr, "[stall-dump] read failed: %s\n", cudaGetErrorString(e));
        free(mass); free(qxx); free(chl);
        return;
    }
    #define NB_DUMP_READY(c) ((c) < nbody ? 1 : (quad ? !(qxx[c] != qxx[c]) : !(mass[c] < 0.0)))
    const int bottom = ts.bottom;
    const int block  = NBODY_CUDA_BLOCK;
    const int grid   = nbCUDASpinGrid(buffers, nNode);
    const int inc    = block * grid;
    const int base   = bottom & (-NBODY_GPU_WARPSIZE);
    fprintf(stderr, "[stall-dump] %s: bottom=%d nNode=%d nbody=%d grid=%d inc=%d errorCode=%d guard=%d maxDepth=%d\n",
            quad ? "quadMoments" : "summarization", bottom, nNode, nbody, grid, inc, ts.errorCode, ts.assertionLine, ts.maxDepth);
    int unfinished = 0, badChild = 0, lowest = -1;
    for (int c = bottom; c <= nNode; ++c)
    {
        if (c < nbody) continue;
        if (!NB_DUMP_READY(c)) { ++unfinished; if (lowest < 0) lowest = c; }
        for (int i = 0; i < NBODY_CUDA_NSUB; ++i)
        {
            const int ch = chl[NBODY_CUDA_NSUB * c + i];
            if (ch > nNode || (ch >= nbody && ch < bottom) || ch >= c)
            {
                if (badChild < 8) fprintf(stderr, "[stall-dump]   cell %d slot %d: child %d is outside this tree\n", c, i, ch);
                ++badChild;
            }
        }
    }
    fprintf(stderr, "[stall-dump] cells %d, unfinished %d (lowest %d), child links outside the tree %d\n",
            nNode - bottom + 1, unfinished, lowest, badChild);
    int origins = 0, gaveUp = 0, done = 0, shown = 0;
    int* originPerBlock = (int*) calloc((size_t) grid, sizeof(int));
    for (int g = 0; g < inc && originPerBlock; ++g)
    {
        int k = base + g;
        if (k < bottom) k += inc;
        int finishedBefore = 0, first = -1;
        for (; k <= nNode; k += inc)
        {
            if (!NB_DUMP_READY(k)) { first = k; break; }
            ++finishedBefore;
        }
        if (first < 0) { ++done; continue; }
        int waitingOn = -1;
        for (int i = 0; i < NBODY_CUDA_NSUB; ++i)
        {
            const int ch = chl[NBODY_CUDA_NSUB * first + i];
            if (ch >= 0 && ch <= nNode && !NB_DUMP_READY(ch)) { waitingOn = ch; break; }
        }
        if (waitingOn >= 0) { ++gaveUp; continue; }
        ++origins;
        originPerBlock[g / block]++;
        if (shown < 24)
        {
            ++shown;
            fprintf(stderr, "[stall-dump]   origin thread %d (block %d, wave %d, lane %d): finished %d cells, then left cell %d (children ready:",
                    g, g / block, (g % block) / NBODY_GPU_WARPSIZE, g % NBODY_GPU_WARPSIZE, finishedBefore, first);
            for (int i = 0; i < NBODY_CUDA_NSUB; ++i)
            {
                const int ch = chl[NBODY_CUDA_NSUB * first + i];
                if (ch >= 0) fprintf(stderr, " %d", ch);
            }
            fprintf(stderr, ") mass=%g\n", mass[first]);
        }
    }
    fprintf(stderr, "[stall-dump] threads: %d finished everything, %d gave up waiting, %d origins\n", done, gaveUp, origins);
    if (originPerBlock)
    {
        fprintf(stderr, "[stall-dump] origin threads per block:");
        for (int b = 0; b < grid; ++b) if (originPerBlock[b]) fprintf(stderr, " b%d=%d", b, originPerBlock[b]);
        fprintf(stderr, "\n");
    }
    #undef NB_DUMP_READY
    free(originPerBlock); free(mass); free(qxx); free(chl);
}

/* Deterministic Morton tree build.
 *
 * The build used to sort the whole 128-bit key and issue MAXDEPTH + 1
 * level launches every step, although a 40k-body dwarf needs about 20
 * levels and most of those fit in one launch (nbCUDAMortonLevelsKernel).
 * It now sorts the top 3 * mortonLevels key bits and issues
 * mortonLaunches launches, where
 *   mortonLevels   = levels the previous step's tree used + 2
 *   mortonLaunches = launches the previous step's tree used + 1.
 *
 * The result is the same tree. Level l only looks at key bits above
 * 126 - 3 (l + 1), and no level at or beyond mortonLevels is run. If
 * no cell is left to split where the launches stopped, every pair of
 * bodies was separated within the sorted bits, so the partial sort
 * produced the full-key order and the tree is complete. Otherwise (the
 * tree outgrew either number within one step) the build is repeated
 * from scratch with the full key and every launch. */
extern "C" NBodyStatus_int nbCUDABuildTreeMorton(struct NBodyCUDABuffers* buffers,
                                                 int nbody,
                                                 int nNode)
{
    if (!buffers || !buffers->d_treeStatus || !buffers->d_child) return NBODY_CUDA_ERROR;
    if (!buffers->d_morton || !buffers->d_sortedIdx) return NBODY_CUDA_ERROR;
    if (nbody != buffers->nbody) return NBODY_CUDA_ERROR;
    if (!buffers->mortonStream || !buffers->h_lvlState) return NBODY_CUDA_ERROR;

    const int maxLevels = NBODY_CUDA_MAXDEPTH + 1;   /* also enough launches: each does >= 1 level */
    static int fixedLevels = -1;   /* NBODY_MORTON_LEVELS=all: full key, every launch (developer switch) */
    if (fixedLevels < 0)
    {
        const char* e = getenv("NBODY_MORTON_LEVELS");
        fixedLevels = (e && strcmp(e, "all") == 0) ? 1 : 0;
    }

    int levels   = fixedLevels ? maxLevels : buffers->mortonLevels;
    int launches = fixedLevels ? maxLevels : buffers->mortonLaunches;
    if (levels < 1)   levels = 1;
    if (launches < 1) launches = 1;
    if (levels > maxLevels)   levels = maxLevels;
    if (launches > maxLevels) launches = maxLevels;

    const int* const count  = buffers->h_lvlState;
    const int* const cursor = buffers->h_lvlState + NB_LVL_N;

    buffers->flatValid = 0;
    buffers->mortonCleared = 0;
    if (nbCUDAMortonRun(buffers, nbody, nNode, levels, launches) != NBODY_CUDA_SUCCESS)
        return NBODY_CUDA_ERROR;
    if ((levels < maxLevels || launches < maxLevels) && count[cursor[launches]] != 0)
    {
        /* Cells left to split: more levels or launches than expected. */
        levels = launches = maxLevels;
        if (nbCUDAMortonRun(buffers, nbody, nNode, levels, launches) != NBODY_CUDA_SUCCESS)
            return NBODY_CUDA_ERROR;
    }

    /* What this tree used; the next step gets a little more. */
    {
        int usedLevels = 0, usedLaunches = 0;
        while (usedLevels < maxLevels && count[usedLevels] != 0) ++usedLevels;
        for (int j = 0; j < launches; ++j)
            if (cursor[j + 1] > cursor[j]) ++usedLaunches;
        buffers->mortonLevels   = (usedLevels + 2 < maxLevels)   ? usedLevels + 2   : maxLevels;
        buffers->mortonLaunches = (usedLaunches + 1 < maxLevels) ? usedLaunches + 1 : maxLevels;
    }
    buffers->sortedIdxValid = 1;
    buffers->mortonCleared  = 1;
    return NBODY_CUDA_SUCCESS;
}

/* summarizationClear: invalidate cell mass/start fields and quad
 * moments in the range below the current treeStatus->bottom watermark.
 * Mirrors nbody_kernels.cl:1258-1296. */
#if !defined(NBODY_CUDA_DRIVER_API)  /* device code: excluded from MinGW host pass */
extern "C" __global__ void nbCUDASummarizationClearKernel(double* __restrict__ d_mass,
                                               int*    __restrict__ d_start,
                                               double* __restrict__ d_quadXX,
                                               double* __restrict__ d_quadXY,
                                               double* __restrict__ d_quadXZ,
                                               double* __restrict__ d_quadYY,
                                               double* __restrict__ d_quadYZ,
                                               double* __restrict__ d_quadZZ,
                                               const struct NBodyCUDATreeStatus* d_treeStatus,
                                               int nNode)
{
    __shared__ int bottom;
    if (threadIdx.x == 0) bottom = d_treeStatus->bottom;
    __syncthreads();

    const int inc = blockDim.x * gridDim.x;
    int k = (bottom & (-NBODY_GPU_WARPSIZE)) + (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (k < bottom) k += inc;

    const double nanD = NB_DEV_NAN();
    while (k < nNode)
    {
        d_mass[k]  = -1.0;
        d_start[k] = NBODY_CUDA_NULL_BODY;
        if (d_quadXX)               /* useQuad */
        {
            d_quadXX[k] = nanD;
            d_quadXY[k] = nanD;
            d_quadXZ[k] = nanD;
            d_quadYY[k] = nanD;
            d_quadYZ[k] = nanD;
            d_quadZZ[k] = nanD;
        }
        k += inc;
    }
}
#endif /* !NBODY_CUDA_DRIVER_API (device code) */

extern "C" NBodyStatus_int nbCUDALaunchSummarizationClear(struct NBodyCUDABuffers* buffers,
                                                          int nbody,
                                                          int nNode)
{
    (void) nbody;
    if (!buffers || !buffers->d_treeStatus) return NBODY_CUDA_ERROR;
    /* The Morton builder sets these markers itself for every cell it
     * creates (nbMortonSplitCell). */
    if (buffers->mortonCleared) return NBODY_CUDA_SUCCESS;
    const int block = NBODY_CUDA_BLOCK;
    const int grid  = buffers->numSMs > 0 ? buffers->numSMs : 1;
    NB_LAUNCH(nbCUDASummarizationClearKernel, grid, block, buffers->d_masses,
                                                    buffers->d_start,
                                                    buffers->d_quadXX,
                                                    buffers->d_quadXY,
                                                    buffers->d_quadXZ,
                                                    buffers->d_quadYY,
                                                    buffers->d_quadYZ,
                                                    buffers->d_quadZZ,
                                                    buffers->d_treeStatus,
                                                    nNode);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, NBODY_GPU_TAG " summarizationClear launch: %s\n", cudaGetErrorString(e));
        return NBODY_CUDA_ERROR;
    }
    return NBODY_CUDA_SUCCESS;
}

/* sort: walks the tree top-down assigning each leaf body a position in
 * the sort permutation. Bodies in the same leaf land contiguously,
 * which improves coalescing in the subsequent force kernel.
 * Mirrors the NVIDIA branch of nbody_kernels.cl:1541-1579. */
#if !defined(NBODY_CUDA_DRIVER_API)  /* device code: excluded from MinGW host pass */
extern "C" __global__ void nbCUDASortKernel(const int* __restrict__ d_count,
                                 int* __restrict__ d_start,
                                 int* __restrict__ d_sort,
                                 const int* __restrict__ d_child,
                                 const struct NBodyCUDATreeStatus* d_treeStatus,
                                 int nbody,
                                 int nNode)
{
    __shared__ int bottoms;
    if (threadIdx.x == 0) bottoms = d_treeStatus->bottom;
    __syncthreads();

    const int bottom = bottoms;
    const int dec = blockDim.x * gridDim.x;
    int k = nNode + 1 - dec + (int) (blockIdx.x * blockDim.x + threadIdx.x);

    while (k >= bottom)
    {
        int start = d_start[k];
        if (start >= 0)
        {
            #pragma unroll
            for (int i = 0; i < NBODY_CUDA_NSUB; ++i)
            {
                int ch = d_child[NBODY_CUDA_NSUB * k + i];
                if (ch >= nbody)            /* child is a cell */
                {
                    d_start[ch] = start;
                    start += d_count[ch];
                }
                else if (ch >= 0)           /* child is a body */
                {
                    d_sort[start] = ch;
                    ++start;
                }
            }
        }
        k -= dec;
    }
}

/* Identity permutation: d_sort[i] = i. Replaces the Barnes-Hut sort
 * for now; correctness-only, no spatial locality. */
extern "C" __global__ void nbCUDASortIdentityKernel(int* __restrict__ d_sort, int nbody)
{
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < nbody;
         i += stride)
    {
        d_sort[i] = i;
    }
}

/* Morton permutation: d_sort[i] = d_sortedIdx[i] (the body order the
 * Morton tree build already produced), so each warp of the force walk
 * gets spatially adjacent bodies. */
extern "C" __global__ void nbCUDASortCopyKernel(int* __restrict__ d_sort,
                                                const int* __restrict__ d_sortedIdx,
                                                int nbody)
{
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < nbody;
         i += stride)
    {
        d_sort[i] = d_sortedIdx[i];
    }
}

/* Serial top-down DFS sort: one thread, iterative stack-based walk
 * from root down. Produces a permutation of [0,nbody) where bodies
 * appear in tree-traversal order (siblings adjacent → spatial
 * locality for the force-walk). Slow vs a real parallel sort but
 * fast enough (~1 ms/step for ~80K cells) and provably correct. */
extern "C" __global__ void nbCUDASortSerialDFSKernel(const int* __restrict__ d_child,
                                          int* __restrict__ d_sort,
                                          int nbody,
                                          int nNode)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    /* Stack of (cellIdx, nextChild). Sized generously: tree depth in
     * principle bounded by NBODY_CUDA_MAXDEPTH but in pathological
     * dwarf-cluster geometries it can briefly exceed; size to 64. */
    enum { STACK_SZ = 64 };
    int stackCell[STACK_SZ];
    int stackPos [STACK_SZ];

    int top = 0;
    stackCell[0] = nNode;     /* root */
    stackPos [0] = 0;

    int outIdx = 0;
    int overflowCount = 0;

    while (top >= 0)
    {
        int cell = stackCell[top];
        int pos  = stackPos [top];
        if (pos >= NBODY_CUDA_NSUB)
        {
            --top;
            continue;
        }
        stackPos[top] = pos + 1;
        int ch = d_child[NBODY_CUDA_NSUB * cell + pos];
        if (ch < 0) continue;          /* empty slot */
        if (ch < nbody)
        {
            if (outIdx < nbody) d_sort[outIdx++] = ch;
        }
        else if (top + 1 < STACK_SZ)
        {
            ++top;
            stackCell[top] = ch;
            stackPos [top] = 0;
        }
        else
        {
            ++overflowCount;           /* tree deeper than STACK_SZ */
        }
    }

    /* Diagnostic: print if anything's wrong. */
    if (overflowCount > 0 || outIdx != nbody)
    {
        printf("[sortDFS] outIdx=%d nbody=%d overflowCells=%d\n",
               outIdx, nbody, overflowCount);
    }

    /* Backstop: pad any remaining slots with body indices we haven't
     * placed yet. Should be a no-op if the tree truly contains every
     * body, but defends against tree-construction bugs that drop
     * leaves — without this the force kernel would walk garbage. */
    if (outIdx < nbody)
    {
        for (int b = 0; b < nbody && outIdx < nbody; ++b)
        {
            int found = 0;
            for (int j = 0; j < outIdx; ++j) {
                if (d_sort[j] == b) { found = 1; break; }
            }
            if (!found) d_sort[outIdx++] = b;
        }
    }
}
#endif /* !NBODY_CUDA_DRIVER_API (device code) */

static int nbCUDAWillUseFlatWalk(const struct NBodyCUDABuffers* buffers);

extern "C" NBodyStatus_int nbCUDALaunchSort(struct NBodyCUDABuffers* buffers,
                                            int nbody,
                                            int nNode)
{
    if (!buffers || !buffers->d_sort) return NBODY_CUDA_ERROR;
    const int block = NBODY_CUDA_BLOCK;
    const int grid  = buffers->numSMs > 0 ? buffers->numSMs : 1;

    /* Body order for the force walk. Every lane of nbCUDAForceTreeKernel
     * makes its own open/accept decisions (lane_skip_depth) and sums its
     * own interactions in tree order, so a body's force does not depend
     * on which bodies share its warp: any permutation gives bit-identical
     * results. (An early spatial-sort attempt diverged because warps then
     * shared a single accept vote; that is no longer the case.)
     *
     * The order only sets cost. With identity order a warp holds 32
     * bodies scattered over the whole dwarf and walks the union of their
     * interaction lists; with the Morton order from the tree build the
     * 32 bodies are neighbours and their walks nearly coincide. Measured
     * on gfx1100 (40k bodies): forceTree 41 -> 8.4 ms/step, likelihood
     * unchanged to the last digit.
     *
     * NBODY_FORCE_ORDER=identity restores the old order for debugging. */
    static int useIdentity = -1;
    if (useIdentity < 0) {
        const char* env = getenv("NBODY_FORCE_ORDER");
        useIdentity = (env && strcmp(env, "identity") == 0) ? 1 : 0;
    }
    /* The flat walk takes the Morton order straight from d_sortedIdx. */
    if (nbCUDAWillUseFlatWalk(buffers))
        return NBODY_CUDA_SUCCESS;
    if (!useIdentity && buffers->sortedIdxValid && buffers->d_sortedIdx)
    {
        NB_LAUNCH(nbCUDASortCopyKernel, grid, block, buffers->d_sort,
                  (const int*) buffers->d_sortedIdx, nbody);
    }
    else
    {
        NB_LAUNCH(nbCUDASortIdentityKernel, grid, block, buffers->d_sort, nbody);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, NBODY_GPU_TAG " sortIdentity launch: %s\n", cudaGetErrorString(e));
        return NBODY_CUDA_ERROR;
    }
    return NBODY_CUDA_SUCCESS;
}

/* ----- buildTree: octree insertion via atomic-CAS lock pattern -----
 *
 * One thread per body. Each thread descends the octree from the root,
 * choosing the child octant at every level by comparing the body's
 * position against the cell centre. When it finds a NULL or a
 * single-body slot, it tries to lock the slot via atomicCAS(slot, ch,
 * LOCK). The thread that wins the CAS owns that slot:
 *   - If the slot was NULL (-1), the body is inserted directly.
 *   - If the slot already held another body, new cells are
 *     allocated (atomicSub on _treeStatus->bottom) and both bodies
 *     are pushed down into separate octants until they no longer
 *     collide.
 * The final write to the slot (the new body index, or a "patch"
 * cell index) releases the lock.
 *
 * Mirrors nbody_kernels.cl:899-1159. The HAVE_CONSISTENT_MEMORY=TRUE
 * branch is taken throughout (see translation table). */
#define NBODY_CUDA_LOCK (-2)

#if !defined(NBODY_CUDA_DRIVER_API)  /* device code: excluded from MinGW host pass */
extern "C" __global__ void nbCUDABuildTreeKernel(double* __restrict__ d_posX,
                                      double* __restrict__ d_posY,
                                      double* __restrict__ d_posZ,
                                      double* __restrict__ d_critRadii,
                                      int*    __restrict__ d_child,
                                      struct NBodyCUDATreeStatus* d_treeStatus,
                                      int nbody,
                                      int nNode)
{
    /* Cached tree-root values, broadcast to every thread in the block. */
    __shared__ double radius;
    __shared__ double rootX, rootY, rootZ;
    __shared__ volatile int deadCount; /* threads in this block past end of work */

    int localMaxDepth = 1;
    bool newParticle = true;

    const unsigned int inc = blockDim.x * gridDim.x;
    int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);

    if (threadIdx.x == 0)
    {
        radius = d_treeStatus->radius;
        rootX = d_posX[nNode];
        rootY = d_posY[nNode];
        rootZ = d_posZ[nNode];
        deadCount = 0;
    }
    __threadfence();
    __syncthreads();

    /* Each thread votes "dead" if it has no body to insert. The block
     * loops as long as any thread is still alive. */
    if (i >= nbody)
    {
        atomicAdd((int*) &deadCount, 1);
    }
    __syncthreads();

    /* These persist across iterations of the outer loop when the
     * thread is mid-insertion (i.e. retrying because of a CAS loss
     * or a not-yet-visible parent position). */
    double r = 0.0;
    double px = 0.0, py = 0.0, pz = 0.0;
    int j = 0, n = 0, depth = 1;
    bool posNotReady = false;

    while (deadCount != (int) blockDim.x)
    {
        if (i < nbody)
        {
            if (newParticle)
            {
                /* New body, so start traversing at root. */
                newParticle = false;
                posNotReady = false;

                px = d_posX[i];
                py = d_posY[i];
                pz = d_posZ[i];
                n = nNode;
                depth = 1;
                r = radius;

                /* Pick child octant of the root.
                 * Encoding matches CPU's nbSubIndex: bit 0 = Z, bit 1 = Y, bit 2 = X.
                 * Mismatched encoding produces a different per-cell child
                 * iteration order during summarization/force-walk, which
                 * gives 1-ULP-different CoM and per-body force from CPU
                 * due to FP non-associativity in the 8-child sum. */
                j = 0;
                if (rootZ <= pz) j |= 1;
                if (rootY <= py) j |= 2;
                if (rootX <= px) j |= 4;
            }

            int ch = *(volatile int*) &d_child[NBODY_CUDA_NSUB * n + j];
            /* Descend until we hit a body slot, an empty slot, or
             * a not-yet-visible cell position. Reads on cell pos and
             * child slots are volatile to bypass per-SM L1 — without
             * this, a thread can see the previous step's CoM (written
             * by summarization) rather than the freshly-set geometric
             * centre, and end up descending into a malformed branch. */
            while (ch >= nbody && !posNotReady && depth <= NBODY_CUDA_MAXDEPTH)
            {
                n = ch;
                ++depth;
                r *= 0.5;

                double pnx = *(volatile double*) &d_posX[n];
                double pny = *(volatile double*) &d_posY[n];
                double pnz = *(volatile double*) &d_posZ[n];

                /* NaN means the parent cell hasn't been finalized yet
                 * by the thread that created it; back off and retry. */
                posNotReady = isnan(pnx) || isnan(pny) || isnan(pnz);

                /* Octant encoding matches CPU's nbSubIndex (Z=bit0, Y=bit1, X=bit2). */
                j = 0;
                if (pnz <= pz) j |= 1;
                if (pny <= py) j |= 2;
                if (pnx <= px) j |= 4;
                ch = *(volatile int*) &d_child[NBODY_CUDA_NSUB * n + j];
            }

            /* Skip if the child slot is already locked by another
             * thread, or somehow points back at our own body. */
            if ((ch != NBODY_CUDA_LOCK) && (ch != i) && !posNotReady)
            {
                int locked = NBODY_CUDA_NSUB * n + j;

                /* Try to acquire the lock. atomicCAS returns the
                 * previous value; equality with `ch` means we won. */
                if (ch == atomicCAS(&d_child[locked], ch, NBODY_CUDA_LOCK))
                {
                    if (ch == -1)
                    {
                        /* Empty slot — insert the body directly. */
                        d_child[locked] = i;
                    }
                    else
                    {
                        /* Slot already held another body. Allocate
                         * fresh cells and push both bodies down
                         * until they fall in different octants. */
                        int patch = -1;
                        do
                        {
                            ++depth;

                            int cell = atomicSub(&d_treeStatus->bottom, 1) - 1;
                            if (cell <= nbody)
                            {
                                /* Out of cell node slots. */
                                d_treeStatus->errorCode = 1; /* NBODY_KERNEL_CELL_OVERFLOW */
                                d_treeStatus->bottom = nNode;
                            }
                            patch = max(patch, cell);

                            /* Mark this cell "not yet written" with NaN
                             * positions before any other thread can find
                             * it via d_child. Cells get recycled across
                             * steps (atomicSub returns same indices), so
                             * d_posX[cell] still holds last step's CoM
                             * unless we explicitly clear it. Concurrent
                             * readers see NaN and back off via the
                             * posNotReady path. Guard: only valid cells
                             * (> nbody); overflow puts cell in the body
                             * region and writing NaN there would corrupt
                             * a real body's position. */
                            if (cell > nbody)
                            {
                                d_posX[cell] = NB_DEV_NAN();
                                d_posY[cell] = NB_DEV_NAN();
                                d_posZ[cell] = NB_DEV_NAN();
                                __threadfence();
                            }

                            /* New cell C is a child of n at depth D+1.
                             * C's size = r/2 (where r is n's size). C's
                             * center = n.center + sign * (n_size/4).
                             *
                             * CPU equivalent (calcOffset / nbInitMidpoint):
                             *   newPos = qPos + 0.25 * qsize * sign
                             *   newCellSize = 0.5 * qsize
                             *
                             * Earlier CUDA code stored r BEFORE halving as
                             * d_critRadii[cell] (= parent's size, WRONG —
                             * summarization reads this as the cell's psize)
                             * AND used `r` (= cell_size after halving) as
                             * the offset (giving 2x the correct offset =
                             * cell_size instead of cell_size/2). Both bugs
                             * fixed below: write child's true size into
                             * d_critRadii, offset by parent_size/4. */
                            double nx = d_posX[n];
                            double ny = d_posY[n];
                            double nz = d_posZ[n];

                            const double offset = 0.25 * r;  /* parent_size / 4 */
                            const double cellSize = 0.5 * r; /* child's actual size */

                            /* TODO: parameterize criterion */
                            d_critRadii[cell] = cellSize;

                            double x = nx + (px < nx ? -offset : offset);
                            double y = ny + (py < ny ? -offset : offset);
                            double z = nz + (pz < nz ? -offset : offset);

                            r = cellSize;  /* for next loop iteration */

                            d_posX[cell] = x;
                            d_posY[cell] = y;
                            d_posZ[cell] = z;

                            /* Splice intermediate cells into the
                             * tree as we go (only the topmost cell
                             * will become the value placed back into
                             * the locked slot at end). */
                            if (patch != cell)
                            {
                                d_child[NBODY_CUDA_NSUB * n + j] = cell;
                            }

                            double pchx = d_posX[ch];
                            double pchy = d_posY[ch];
                            double pchz = d_posZ[ch];

                            /* Octant encoding matches CPU's nbSubIndex (Z=bit0, Y=bit1, X=bit2). */
                            j = 0;
                            if (z <= pchz) j |= 1;
                            if (y <= pchy) j |= 2;
                            if (x <= pchx) j |= 4;

                            d_child[NBODY_CUDA_NSUB * cell + j] = ch;

                            __threadfence();

                            n = cell;
                            /* Octant encoding matches CPU's nbSubIndex (Z=bit0, Y=bit1, X=bit2). */
                            j = 0;
                            if (z <= pz) j |= 1;
                            if (y <= py) j |= 2;
                            if (x <= px) j |= 4;

                            ch = d_child[NBODY_CUDA_NSUB * n + j];
                            /* Loop until the two bodies separate or
                             * we run out of depth. */
                        }
                        while (ch >= 0 && depth <= NBODY_CUDA_MAXDEPTH);

                        d_child[NBODY_CUDA_NSUB * n + j] = i;
                        __threadfence();
                        /* Releasing the lock by writing the topmost
                         * patch-cell index into the original slot. */
                        d_child[locked] = patch;
                    }
                    __threadfence();

                    localMaxDepth = max(depth, localMaxDepth);
                    /* HAVE_CONSISTENT_MEMORY branch: advance to next
                     * body in this thread's slice. */
                    i += (int) inc;
                    newParticle = true;
                    if (i >= nbody)
                    {
                        atomicAdd((int*) &deadCount, 1);
                    }
                }
            }
        }

        /* Throttle so other warps can finish their loads before the
         * next round of contended atomicCAS attempts. */
        __threadfence();
        __syncthreads();
    }

    atomicMax(&d_treeStatus->maxDepth, localMaxDepth);
}
#endif /* !NBODY_CUDA_DRIVER_API (device code) */

extern "C" NBodyStatus_int nbCUDALaunchBuildTree(struct NBodyCUDABuffers* buffers,
                                                 int nbody,
                                                 int nNode)
{
    if (!buffers || !buffers->d_treeStatus || !buffers->d_child) return NBODY_CUDA_ERROR;
    if (nbody != buffers->nbody) return NBODY_CUDA_ERROR;

    /* Dispatch: deterministic Morton tree builder is the default; the
     * legacy atomicCAS path is kept as an opt-out via
     * NBODY_BUILDTREE_MORTON=0 for debugging only. Morton is required
     * for opt #8 elaborate (pinned + async D->H of bodies for
     * bestLikelihood eval) to remain deterministic. */
    if (nbCUDAUseMortonBuild())
        return nbCUDABuildTreeMorton(buffers, nbody, nNode);
    buffers->sortedIdxValid = 0;   /* legacy builder: no Morton order */
    buffers->flatValid = 0;
    buffers->mortonCleared = 0;

    const int block = NBODY_CUDA_BLOCK;
    /* OpenCL ws->blocks[2] = 2 * maxCompUnits; mirror that here. */
    int grid = 2 * (buffers->numSMs > 0 ? buffers->numSMs : 1);
    if (grid < 1) grid = 1;

    NB_LAUNCH(nbCUDABuildTreeKernel, grid, block, buffers->d_posX,
                                           buffers->d_posY,
                                           buffers->d_posZ,
                                           buffers->d_critRadii,
                                           buffers->d_child,
                                           buffers->d_treeStatus,
                                           nbody,
                                           nNode);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, NBODY_GPU_TAG " buildTree launch: %s\n", cudaGetErrorString(e));
        return NBODY_CUDA_ERROR;
    }
    return NBODY_CUDA_SUCCESS;
}

/* ----- summarization: bottom-up cell COM/mass aggregation -----
 *
 * Each thread takes a cell index k and tries to compute its centre
 * of mass and total mass from its children. A cell is "ready" when
 * all of its children have non-negative mass (bodies are always
 * ready; cells become ready as their own COMs are summarized below).
 * If any child mass is still -1.0 (the "not yet computed" sentinel
 * set by summarizationClear), the thread caches the missing-child
 * indices in shared memory and polls them until they all arrive.
 * Threads always start at the deepest cells (largest indices, near
 * NNODE) so leaves' parents can finish quickly.
 *
 * Mirrors nbody_kernels.cl:1299-1510. */
#if !defined(NBODY_CUDA_DRIVER_API)  /* device code: excluded from MinGW host pass */
extern "C" __global__ void nbCUDASummarizationKernel(double* __restrict__ d_posX,
                                          double* __restrict__ d_posY,
                                          double* __restrict__ d_posZ,
                                          double* __restrict__ d_masses,
                                          int*    __restrict__ d_count,
                                          int*    __restrict__ d_child,
                                          double* __restrict__ d_critRadii,
                                          double* __restrict__ d_quadXX,
                                          struct NBodyCUDATreeStatus* d_treeStatus,
                                          int nbody,
                                          int nNode,
                                          double theta)
{
    __shared__ int bottom;
    __shared__ volatile int child[NBODY_CUDA_NSUB * NBODY_CUDA_BLOCK];
    __shared__ double rootSize;

    if (threadIdx.x == 0)
    {
        rootSize = d_treeStatus->radius;
        bottom = d_treeStatus->bottom;
    }
    __threadfence();
    __syncthreads();

    const int inc = blockDim.x * gridDim.x;
    int k = (bottom & (-NBODY_GPU_WARPSIZE)) + (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (k < bottom) k += inc;

    int missing = 0;
    int stalled = 0;      /* consecutive polls that found a child not ready */
    /* Per-cell accumulators; persist across the missing-child poll loop. */
    double cm = 0.0, px = 0.0, py = 0.0, pz = 0.0;
    int    cnt = 0;
    /* Snapshot mass+pos of children in compacted slots [0..nchildren-1]
     * during the fresh and poll passes. The final aggregation iterates
     * 0..nchildren-1 in fixed order, so the result is independent of
     * which children were ready in the fresh vs the poll pass — that
     * order varies between runs (CUDA scheduling) and breaks
     * reproducibility. After this fix, two runs with the same input
     * give bit-identical CoMs / Rcrit2 / per-body forces / likelihoods. */
    int    cell_chld[NBODY_CUDA_NSUB];
    double cell_m[NBODY_CUDA_NSUB];
    double cell_x[NBODY_CUDA_NSUB];
    double cell_y[NBODY_CUDA_NSUB];
    double cell_z[NBODY_CUDA_NSUB];
    int    cell_n = 0;

    while (k <= nNode)
    {
        double m = 0.0;
        int    ch;

        /* HAVE_CONSISTENT_MEMORY branch: always enter; sentinel
         * already filtered by the bottom-up start k. */
        {
            if (missing == 0)
            {
                /* Fresh cell: zero accumulators and scan all 8 children. */
                cm = 0.0;
                px = 0.0;
                py = 0.0;
                pz = 0.0;
                cnt = 0;
                int j = 0;

                #pragma unroll
                for (int i = 0; i < NBODY_CUDA_NSUB; ++i)
                {
                    ch = d_child[NBODY_CUDA_NSUB * k + i];
                    if (ch >= 0)
                    {
                        if (i != j)
                        {
                            /* Compact non-empty children to the front;
                             * later passes (force walk) rely on this. */
                            d_child[NBODY_CUDA_NSUB * k + i] = -1;
                            d_child[NBODY_CUDA_NSUB * k + j] = ch;
                        }

                        cell_chld[j] = ch;
                        m = NBODY_SYNC_LOADD(d_masses, ch);
                        if (m < 0.0)
                        {
                            /* Cache child index so we can poll it later. */
                            child[NBODY_CUDA_BLOCK * missing + threadIdx.x] = ch;
                            ++missing;
                            cell_m[j] = -1.0;  /* sentinel: fill in poll */
                        }
                        else
                        {
                            if (ch >= nbody) cnt += NBODY_SYNC_LOADI(d_count, ch) - 1;
                            cell_m[j] = m;
                            cell_x[j] = NBODY_SYNC_LOADD(d_posX, ch);
                            cell_y[j] = NBODY_SYNC_LOADD(d_posY, ch);
                            cell_z[j] = NBODY_SYNC_LOADD(d_posZ, ch);
                        }
                        ++j;
                    }
                }
                cell_n = j;
                __threadfence();
                __threadfence_block();
                cnt += j;
            }

            /* Poll missing children with volatile reads. Capture into
             * the same compacted slot. */
            if (missing != 0)
            {
                do
                {
                    ch = child[NBODY_CUDA_BLOCK * (missing - 1) + threadIdx.x];
                    m = *(volatile double*) &d_masses[ch];
                    if (m >= 0.0)
                    {
                        --missing;
                        if (ch >= nbody) cnt += NBODY_SYNC_LOADI(d_count, ch) - 1;
                        for (int s = 0; s < cell_n; ++s)
                        {
                            if (cell_chld[s] == ch && cell_m[s] < 0.0)
                            {
                                cell_m[s] = m;
                                cell_x[s] = *(volatile double*) &d_posX[ch];
                                cell_y[s] = *(volatile double*) &d_posY[ch];
                                cell_z[s] = *(volatile double*) &d_posZ[ch];
                                break;
                            }
                        }
                    }
                }
                while ((m >= 0.0) && (missing != 0));
            }
            if (missing != 0 && ++stalled > NB_SPIN_LIMIT)
            {
                d_treeStatus->errorCode = NB_ERR_SUMM_STALLED;
                d_treeStatus->assertionLine = NB_ERR_SUMM_STALLED;
                break;
            }

            if (missing == 0)
            {
                /* Final aggregation in fixed compacted-octant order
                 * 0..cell_n-1. This ordering is identical across runs
                 * (because compaction preserves octant order) and
                 * matches CPU's hackCofM iteration of Subp[0..7]. */
                cm = 0.0;
                px = 0.0;
                py = 0.0;
                pz = 0.0;
                #pragma unroll
                for (int s = 0; s < NBODY_CUDA_NSUB; ++s)
                {
                    if (s >= cell_n) break;
                    cm += cell_m[s];
                    /* Separate mul + add (matches CPU mw_incaddv_s). */
                    px += cell_m[s] * cell_x[s];
                    py += cell_m[s] * cell_y[s];
                    pz += cell_m[s] * cell_z[s];
                }

                /* All children ready — finalize this cell. */
                d_count[k] = cnt;
                double cx = d_posX[k];  /* geometric centre saved by buildTree */
                double cy = d_posY[k];
                double cz = d_posZ[k];

                /* TODO: parameterize criterion (TREECODE assumed). */
                double psize = d_critRadii[k];

                /* Direct division to bit-match CPU's mw_incdivs:
                 *   cmpos.x /= Mass(p)   (single rounded fdiv per axis).
                 * Reciprocal-then-multiply (1/cm * px) drifts by 1 ULP
                 * vs CPU. Verified by CPU disassembly: three fdiv instrs. */
                px /= cm;
                py /= cm;
                pz /= cm;

                /* Opening criterion radius squared. TREECODE branch. */
                double rc2;
                if (theta == 0.0)
                {
                    double twoR = 2.0 * rootSize;
                    rc2 = twoR * twoR;
                }
                else
                {
                    /* TODO: parameterize criterion */
                    double dx = px - cx;
                    double dy = py - cy;
                    double dz = pz - cz;
                    /* Separate ops to match CPU's mw_distv(cmpos, Pos(p)). */
                    double dr = sqrt(dx*dx + dy*dy + dz*dz);
                    double rc = (psize / theta) + dr;
                    rc2 = rc * rc;
                }

                /* Tree-structure sanity check (TREECODE/SW93). */
                bool xTest = (px < cx - psize) || (px > cx + psize);
                bool yTest = (py < cy - psize) || (py > cy + psize);
                bool zTest = (pz < cz - psize) || (pz > cz + psize);
                if (xTest || yTest || zTest)
                {
                    d_treeStatus->errorCode = 2; /* NBODY_KERNEL_TREE_STRUCTURE_ERROR */
                }

                d_posX[k] = px;
                d_posY[k] = py;
                d_posZ[k] = pz;

                d_critRadii[k] = rc2;

                if (d_quadXX)
                {
                    /* Mark "not yet computed" for the quadMoments
                     * pass; that kernel keys off isnan(quadXX[k]). */
                    d_quadXX[k] = NB_DEV_NAN();
                }

                __threadfence();  /* Make data visible before publishing the mass. */
                d_masses[k] = cm;

                k += inc;  /* Move on to next cell */
                stalled = 0;
            }
        }
    }
}
#endif /* !NBODY_CUDA_DRIVER_API (device code) */

#ifndef NBODY_CUDA_DRIVER_API
extern "C" __global__ void nbCUDASummQuadKernel(double* __restrict__ d_posX,
                                     double* __restrict__ d_posY,
                                     double* __restrict__ d_posZ,
                                     double* __restrict__ d_masses,
                                     int*    __restrict__ d_count,
                                     int*    __restrict__ d_child,
                                     double* __restrict__ d_critRadii,
                                     double* __restrict__ d_quadXX,
                                     double* __restrict__ d_quadXY,
                                     double* __restrict__ d_quadXZ,
                                     double* __restrict__ d_quadYY,
                                     double* __restrict__ d_quadYZ,
                                     double* __restrict__ d_quadZZ,
                                     struct NBodyCUDATreeStatus* d_treeStatus,
                                     int nbody,
                                     int nNode,
                                     double theta);
#endif

/* Quadrupole runs do the summarization and the moments in one launch
 * (nbCUDASummQuadKernel); nbCUDALaunchQuadMoments then has nothing left
 * to do. NBODY_SUMM_QUAD=separate keeps the two launches (developer
 * switch). */
static int nbCUDAFuseSummQuad(const struct NBodyCUDABuffers* buffers)
{
    static int fuse = -1;
    if (fuse < 0)
    {
        const char* e = getenv("NBODY_SUMM_QUAD");
        fuse = (e && strcmp(e, "separate") == 0) ? 0 : 1;
    }
    return fuse && buffers->useQuad && buffers->d_quadXX;
}

extern "C" NBodyStatus_int nbCUDALaunchSummarization(struct NBodyCUDABuffers* buffers,
                                                     int nbody,
                                                     int nNode)
{
    if (!buffers || !buffers->d_treeStatus) return NBODY_CUDA_ERROR;
    if (nbody != buffers->nbody) return NBODY_CUDA_ERROR;

    const int block = NBODY_CUDA_BLOCK;
    const int grid = nbCUDASpinGrid(buffers, nNode);

    /* TODO: thread theta through from NBodyCtx */
    const double theta = 1.0;

    if (nbCUDAFuseSummQuad(buffers))
    {
        NB_LAUNCH(nbCUDASummQuadKernel, grid, block, buffers->d_posX,
                                              buffers->d_posY,
                                              buffers->d_posZ,
                                              buffers->d_masses,
                                              buffers->d_count,
                                              buffers->d_child,
                                              buffers->d_critRadii,
                                              buffers->d_quadXX,
                                              buffers->d_quadXY,
                                              buffers->d_quadXZ,
                                              buffers->d_quadYY,
                                              buffers->d_quadYZ,
                                              buffers->d_quadZZ,
                                              buffers->d_treeStatus,
                                              nbody,
                                              nNode,
                                              theta);
        cudaError_t fe = cudaGetLastError();
        if (fe != cudaSuccess) {
            fprintf(stderr, NBODY_GPU_TAG " summarization + quadMoments launch: %s\n", cudaGetErrorString(fe));
            return NBODY_CUDA_ERROR;
        }
        return NBODY_CUDA_SUCCESS;
    }

    NB_LAUNCH(nbCUDASummarizationKernel, grid, block, buffers->d_posX,
                                               buffers->d_posY,
                                               buffers->d_posZ,
                                               buffers->d_masses,
                                               buffers->d_count,
                                               buffers->d_child,
                                               buffers->d_critRadii,
                                               buffers->d_quadXX,
                                               buffers->d_treeStatus,
                                               nbody,
                                               nNode,
                                               theta);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, NBODY_GPU_TAG " summarization launch: %s\n", cudaGetErrorString(e));
        return NBODY_CUDA_ERROR;
    }
    return NBODY_CUDA_SUCCESS;
}

/* ----- quadMoments: bottom-up quadrupole moment aggregation -----
 *
 * Same shape as summarization but for the symmetric quadrupole
 * tensor. A cell's quadXX is set to NaN by summarization to flag
 * "not yet computed"; this kernel sets it to a real value once all
 * descendants' moments are folded in. */

/* Add 6 components of symmetric quadrupole tensor in place. */
#if !defined(NBODY_CUDA_DRIVER_API)  /* device code: excluded from MinGW host pass */
__device__ __forceinline__ void incAddQuadMatrix(double* xx, double* xy, double* xz,
                                                 double* yy, double* yz, double* zz,
                                                 double bxx, double bxy, double bxz,
                                                 double byy, double byz, double bzz)
{
    *xx += bxx;
    *xy += bxy;
    *xz += bxz;
    *yy += byy;
    *yz += byz;
    *zz += bzz;
}

/* Reduce-style quadrupole: contribution from a single child mass at
 * chCM relative to the parent cell's centre kp. Mirrors the OpenCL
 * `quadCalc` (nbody_kernels.cl:1595-1612). */
__device__ __forceinline__ void quadCalc(double* qxx, double* qxy, double* qxz,
                                         double* qyy, double* qyz, double* qzz,
                                         double chx, double chy, double chz, double chw,
                                         double kpx, double kpy, double kpz)
{
    double drx = chx - kpx;
    double dry = chy - kpy;
    double drz = chz - kpz;
    /* Separate ops (no fma) to bit-match CPU's mw_sqrv in hackQuad. */
    double drSq = drx*drx + dry*dry + drz*drz;

    *qxx = chw * (3.0 * (drx * drx) - drSq);
    *qxy = chw * (3.0 * (drx * dry));
    *qxz = chw * (3.0 * (drx * drz));
    *qyy = chw * (3.0 * (dry * dry) - drSq);
    *qyz = chw * (3.0 * (dry * drz));
    *qzz = chw * (3.0 * (drz * drz) - drSq);
}

extern "C" __global__ void nbCUDAQuadMomentsKernel(double* __restrict__ d_posX,
                                        double* __restrict__ d_posY,
                                        double* __restrict__ d_posZ,
                                        double* __restrict__ d_masses,
                                        int*    __restrict__ d_child,
                                        double* __restrict__ d_quadXX,
                                        double* __restrict__ d_quadXY,
                                        double* __restrict__ d_quadXZ,
                                        double* __restrict__ d_quadYY,
                                        double* __restrict__ d_quadYZ,
                                        double* __restrict__ d_quadZZ,
                                        struct NBodyCUDATreeStatus* d_treeStatus,
                                        int nbody,
                                        int nNode)
{
    __shared__ int bottom;
    __shared__ volatile int child[NBODY_CUDA_NSUB * NBODY_CUDA_BLOCK];
    __shared__ int maxDepth;

    if (threadIdx.x == 0)
    {
        bottom = d_treeStatus->bottom;
        maxDepth = d_treeStatus->maxDepth;
    }
    __threadfence();
    __syncthreads();

    const int inc = blockDim.x * gridDim.x;
    int k = (bottom & (-NBODY_GPU_WARPSIZE)) + (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (k < bottom) k += inc;

    if (maxDepth > NBODY_CUDA_MAXDEPTH + 1)
    {
        d_treeStatus->errorCode = maxDepth;
        return;
    }

    int missing = 0;
    int stalled = 0;      /* consecutive polls that found a child not ready */
    /* Accumulators persist across the missing-child poll loop. */
    double kqxx = 0.0, kqxy = 0.0, kqxz = 0.0;
    double kqyy = 0.0, kqyz = 0.0;
    double kqzz = 0.0;
    double kpx = 0.0, kpy = 0.0, kpz = 0.0;
    /* Per-cell snapshot of children: index, mass, pos, and (for cells)
     * the child's already-computed quadXX..ZZ. After all children
     * ready, aggregate in fixed octant order so the result is
     * deterministic across runs. */
    int    qc_chld[NBODY_CUDA_NSUB];
    double qc_chx[NBODY_CUDA_NSUB], qc_chy[NBODY_CUDA_NSUB], qc_chz[NBODY_CUDA_NSUB];
    double qc_chw[NBODY_CUDA_NSUB];
    double qc_qxx[NBODY_CUDA_NSUB], qc_qxy[NBODY_CUDA_NSUB], qc_qxz[NBODY_CUDA_NSUB];
    double qc_qyy[NBODY_CUDA_NSUB], qc_qyz[NBODY_CUDA_NSUB], qc_qzz[NBODY_CUDA_NSUB];
    int    qc_n = 0;

    while (k <= nNode)
    {
        int ch;
        double qChxx = 0.0;  /* sentinel value used in poll-loop while-condition */

        kpx = d_posX[k];
        kpy = d_posY[k];
        kpz = d_posZ[k];

        /* HAVE_CONSISTENT_MEMORY branch: always enter (cells with
         * already-computed quad moments were filtered by the
         * bottom-up start index). */
        {
            if (missing == 0)
            {
                int j = 0;
                #pragma unroll
                for (int i = 0; i < NBODY_CUDA_NSUB; ++i)
                {
                    ch = d_child[NBODY_CUDA_NSUB * k + i];
                    if (ch >= 0)
                    {
                        qc_chld[j] = ch;
                        if (ch < nbody)  /* isBody */
                        {
                            qc_chx[j] = d_posX[ch];
                            qc_chy[j] = d_posY[ch];
                            qc_chz[j] = d_posZ[ch];
                            qc_chw[j] = d_masses[ch];
                            /* NaN for child quad → "no quad recurrence". */
                            qc_qxx[j] = NB_DEV_NAN();
                        }
                        else /* isCell */
                        {
                            qChxx = NBODY_SYNC_LOADD(d_quadXX, ch);
                            if (!isnan(qChxx))
                            {
                                /* Already ready — snapshot now. */
                                qc_chx[j] = NBODY_SYNC_LOADD(d_posX, ch);
                                qc_chy[j] = NBODY_SYNC_LOADD(d_posY, ch);
                                qc_chz[j] = NBODY_SYNC_LOADD(d_posZ, ch);
                                qc_chw[j] = NBODY_SYNC_LOADD(d_masses, ch);
                                qc_qxx[j] = qChxx;
                                qc_qxy[j] = NBODY_SYNC_LOADD(d_quadXY, ch);
                                qc_qxz[j] = NBODY_SYNC_LOADD(d_quadXZ, ch);
                                qc_qyy[j] = NBODY_SYNC_LOADD(d_quadYY, ch);
                                qc_qyz[j] = NBODY_SYNC_LOADD(d_quadYZ, ch);
                                qc_qzz[j] = NBODY_SYNC_LOADD(d_quadZZ, ch);
                            }
                            else
                            {
                                /* Not ready — push to missing and
                                 * mark slot to fill in poll. */
                                child[NBODY_CUDA_BLOCK * missing + threadIdx.x] = ch;
                                ++missing;
                                qc_qxx[j] = NB_DEV_NAN();
                            }
                        }
                        ++j;
                    }
                }
                qc_n = j;
                __threadfence();
                __threadfence_block();
            }

            /* Poll missing children with volatile reads. Snapshot
             * into the same compacted slot. */
            if (missing != 0)
            {
                do
                {
                    ch = child[NBODY_CUDA_BLOCK * (missing - 1) + threadIdx.x];
                    qChxx = *(volatile double*) &d_quadXX[ch];
                    if (!isnan(qChxx))
                    {
                        --missing;
                        for (int s = 0; s < qc_n; ++s)
                        {
                            if (qc_chld[s] == ch && isnan(qc_qxx[s]))
                            {
                                qc_chx[s] = *(volatile double*) &d_posX[ch];
                                qc_chy[s] = *(volatile double*) &d_posY[ch];
                                qc_chz[s] = *(volatile double*) &d_posZ[ch];
                                qc_chw[s] = *(volatile double*) &d_masses[ch];
                                qc_qxx[s] = qChxx;
                                qc_qxy[s] = *(volatile double*) &d_quadXY[ch];
                                qc_qxz[s] = *(volatile double*) &d_quadXZ[ch];
                                qc_qyy[s] = *(volatile double*) &d_quadYY[ch];
                                qc_qyz[s] = *(volatile double*) &d_quadYZ[ch];
                                qc_qzz[s] = *(volatile double*) &d_quadZZ[ch];
                                break;
                            }
                        }
                    }
                }
                while ((!isnan(qChxx)) && (missing != 0));
            }
            if (missing != 0 && ++stalled > NB_SPIN_LIMIT)
            {
                d_treeStatus->errorCode = NB_ERR_QUAD_STALLED;
                d_treeStatus->assertionLine = NB_ERR_QUAD_STALLED;
                break;
            }

            /* Final aggregation in fixed octant 0..qc_n-1 order
             * (deterministic across runs). */
            if (missing == 0)
            {
                kqxx = kqxy = kqxz = 0.0;
                kqyy = kqyz = 0.0;
                kqzz = 0.0;
                for (int s = 0; s < qc_n; ++s)
                {
                    double quadxx = 0.0, quadxy = 0.0, quadxz = 0.0;
                    double quadyy = 0.0, quadyz = 0.0;
                    double quadzz = 0.0;
                    quadCalc(&quadxx, &quadxy, &quadxz,
                             &quadyy, &quadyz, &quadzz,
                             qc_chx[s], qc_chy[s], qc_chz[s], qc_chw[s],
                             kpx, kpy, kpz);
                    /* If child is a cell, its quadXX..ZZ are non-NaN;
                     * add the recurrence term. Bodies have NaN sentinel. */
                    if (qc_chld[s] >= nbody)
                    {
                        incAddQuadMatrix(&quadxx, &quadxy, &quadxz,
                                         &quadyy, &quadyz, &quadzz,
                                         qc_qxx[s], qc_qxy[s], qc_qxz[s],
                                         qc_qyy[s], qc_qyz[s], qc_qzz[s]);
                    }
                    incAddQuadMatrix(&kqxx, &kqxy, &kqxz,
                                     &kqyy, &kqyz, &kqzz,
                                     quadxx, quadxy, quadxz,
                                     quadyy, quadyz, quadzz);
                }
            }

            if (missing == 0)
            {
                /* Publish the off-diagonal/non-XX entries first; the
                 * XX write below acts as the "ready" flag for any
                 * other cell waiting on this one. */
                d_quadXY[k] = kqxy;
                d_quadXZ[k] = kqxz;
                d_quadYY[k] = kqyy;
                d_quadYZ[k] = kqyz;
                d_quadZZ[k] = kqzz;

                __threadfence();
                d_quadXX[k] = kqxx;
                __threadfence();

                k += inc;
                stalled = 0;
            }
        }
    }
}

/* ----- summarization and quadrupole moments in one launch -----
 *
 * nbCUDASummarizationKernel and nbCUDAQuadMomentsKernel are both chains
 * of waits, a tree level at a time from the leaves up: a cell needs its
 * child cells' masses and centres for the first, their moments for the
 * second. Neither does much work; what they cost is one wait per level
 * (0.19 + 0.32 ms per step on an A100, the same at a quarter of its
 * SMs). Here one thread does both for its cell, the second as soon as
 * the first is done, so the two chains run through the tree at the same
 * time instead of one after the other.
 *
 * Every cell goes through exactly the arithmetic of the two kernels:
 *  - stage 0 is nbCUDASummarizationKernel's body, unchanged;
 *  - stage 1 is nbCUDAQuadMomentsKernel's, with the children's masses
 *    and centres taken from stage 0 (the values that kernel would load
 *    again: a child's centre and mass are written once, before its mass
 *    is published, and stage 0 read them after seeing that mass) and
 *    this cell's centre from stage 0 (the value it stored).
 * A cell's moments are published after its mass, both behind a
 * __threadfence(), and a parent starts stage 1 only after all its
 * children's masses, so seeing a child's XX moment still means that
 * everything of that child is visible.
 *
 * The threads wait for the same child cells as before, so the grid rule
 * of nbCUDASpinGrid holds unchanged. */
extern "C" __global__ void nbCUDASummQuadKernel(double* __restrict__ d_posX,
                                     double* __restrict__ d_posY,
                                     double* __restrict__ d_posZ,
                                     double* __restrict__ d_masses,
                                     int*    __restrict__ d_count,
                                     int*    __restrict__ d_child,
                                     double* __restrict__ d_critRadii,
                                     double* __restrict__ d_quadXX,
                                     double* __restrict__ d_quadXY,
                                     double* __restrict__ d_quadXZ,
                                     double* __restrict__ d_quadYY,
                                     double* __restrict__ d_quadYZ,
                                     double* __restrict__ d_quadZZ,
                                     struct NBodyCUDATreeStatus* d_treeStatus,
                                     int nbody,
                                     int nNode,
                                     double theta)
{
    __shared__ int bottom;
    __shared__ volatile int child[NBODY_CUDA_NSUB * NBODY_CUDA_BLOCK];
    __shared__ double rootSize;
    __shared__ int maxDepth;

    if (threadIdx.x == 0)
    {
        rootSize = d_treeStatus->radius;
        bottom = d_treeStatus->bottom;
        maxDepth = d_treeStatus->maxDepth;
    }
    __threadfence();
    __syncthreads();

    const int inc = blockDim.x * gridDim.x;
    int k = (bottom & (-NBODY_GPU_WARPSIZE)) + (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (k < bottom) k += inc;

    /* As nbCUDAQuadMomentsKernel: no moments for a tree deeper than the
     * cap (the summarization still runs). */
    const bool doQuad = !(maxDepth > NBODY_CUDA_MAXDEPTH + 1);
    if (!doQuad)
        d_treeStatus->errorCode = maxDepth;

    int stage = 0;        /* 0: mass and centre of cell k; 1: its moments */
    int missing = 0;      /* children the current stage still waits for */
    int stalled = 0;      /* consecutive polls that found a child not ready */
    double cm = 0.0, px = 0.0, py = 0.0, pz = 0.0;
    int    cnt = 0;
    /* Children of cell k in compacted octant order (see
     * nbCUDASummarizationKernel), and the child cells' moments. */
    int    cell_chld[NBODY_CUDA_NSUB];
    double cell_m[NBODY_CUDA_NSUB];
    double cell_x[NBODY_CUDA_NSUB];
    double cell_y[NBODY_CUDA_NSUB];
    double cell_z[NBODY_CUDA_NSUB];
    double qc_qxx[NBODY_CUDA_NSUB], qc_qxy[NBODY_CUDA_NSUB], qc_qxz[NBODY_CUDA_NSUB];
    double qc_qyy[NBODY_CUDA_NSUB], qc_qyz[NBODY_CUDA_NSUB], qc_qzz[NBODY_CUDA_NSUB];
    int    cell_n = 0;

    while (k <= nNode)
    {
        if (stage == 0)
        {
            double m = 0.0;
            int    ch;

            if (missing == 0)
            {
                /* Fresh cell: zero accumulators and scan all 8 children. */
                cm = 0.0;
                px = 0.0;
                py = 0.0;
                pz = 0.0;
                cnt = 0;
                int j = 0;

                #pragma unroll
                for (int i = 0; i < NBODY_CUDA_NSUB; ++i)
                {
                    ch = d_child[NBODY_CUDA_NSUB * k + i];
                    if (ch >= 0)
                    {
                        if (i != j)
                        {
                            d_child[NBODY_CUDA_NSUB * k + i] = -1;
                            d_child[NBODY_CUDA_NSUB * k + j] = ch;
                        }

                        cell_chld[j] = ch;
                        m = NBODY_SYNC_LOADD(d_masses, ch);
                        if (m < 0.0)
                        {
                            child[NBODY_CUDA_BLOCK * missing + threadIdx.x] = ch;
                            ++missing;
                            cell_m[j] = -1.0;  /* sentinel: fill in poll */
                        }
                        else
                        {
                            if (ch >= nbody) cnt += NBODY_SYNC_LOADI(d_count, ch) - 1;
                            cell_m[j] = m;
                            cell_x[j] = NBODY_SYNC_LOADD(d_posX, ch);
                            cell_y[j] = NBODY_SYNC_LOADD(d_posY, ch);
                            cell_z[j] = NBODY_SYNC_LOADD(d_posZ, ch);
                        }
                        ++j;
                    }
                }
                cell_n = j;
                __threadfence();
                __threadfence_block();
                cnt += j;
            }

            if (missing != 0)
            {
                do
                {
                    ch = child[NBODY_CUDA_BLOCK * (missing - 1) + threadIdx.x];
                    m = *(volatile double*) &d_masses[ch];
                    if (m >= 0.0)
                    {
                        --missing;
                        if (ch >= nbody) cnt += NBODY_SYNC_LOADI(d_count, ch) - 1;
                        for (int s = 0; s < cell_n; ++s)
                        {
                            if (cell_chld[s] == ch && cell_m[s] < 0.0)
                            {
                                cell_m[s] = m;
                                cell_x[s] = *(volatile double*) &d_posX[ch];
                                cell_y[s] = *(volatile double*) &d_posY[ch];
                                cell_z[s] = *(volatile double*) &d_posZ[ch];
                                break;
                            }
                        }
                    }
                }
                while ((m >= 0.0) && (missing != 0));
            }
            if (missing != 0 && ++stalled > NB_SPIN_LIMIT)
            {
                d_treeStatus->errorCode = NB_ERR_SUMM_STALLED;
                d_treeStatus->assertionLine = NB_ERR_SUMM_STALLED;
                break;
            }

            if (missing == 0)
            {
                /* Aggregation and finalization: nbCUDASummarizationKernel. */
                cm = 0.0;
                px = 0.0;
                py = 0.0;
                pz = 0.0;
                #pragma unroll
                for (int s = 0; s < NBODY_CUDA_NSUB; ++s)
                {
                    if (s >= cell_n) break;
                    cm += cell_m[s];
                    px += cell_m[s] * cell_x[s];
                    py += cell_m[s] * cell_y[s];
                    pz += cell_m[s] * cell_z[s];
                }

                d_count[k] = cnt;
                double cx = d_posX[k];  /* geometric centre saved by buildTree */
                double cy = d_posY[k];
                double cz = d_posZ[k];

                double psize = d_critRadii[k];

                px /= cm;
                py /= cm;
                pz /= cm;

                double rc2;
                if (theta == 0.0)
                {
                    double twoR = 2.0 * rootSize;
                    rc2 = twoR * twoR;
                }
                else
                {
                    double dx = px - cx;
                    double dy = py - cy;
                    double dz = pz - cz;
                    double dr = sqrt(dx*dx + dy*dy + dz*dz);
                    double rc = (psize / theta) + dr;
                    rc2 = rc * rc;
                }

                bool xTest = (px < cx - psize) || (px > cx + psize);
                bool yTest = (py < cy - psize) || (py > cy + psize);
                bool zTest = (pz < cz - psize) || (pz > cz + psize);
                if (xTest || yTest || zTest)
                {
                    d_treeStatus->errorCode = 2; /* NBODY_KERNEL_TREE_STRUCTURE_ERROR */
                }

                d_posX[k] = px;
                d_posY[k] = py;
                d_posZ[k] = pz;

                d_critRadii[k] = rc2;

                /* "moments not computed yet", until stage 1 publishes them */
                d_quadXX[k] = NB_DEV_NAN();

                __threadfence();  /* Make data visible before publishing the mass. */
                d_masses[k] = cm;

                stalled = 0;
                if (!doQuad)
                {
                    k += inc;
                }
                else
                {
                    /* Stage 1 for the same cell: take the moments of the
                     * child cells that have them, list the others. */
                    stage = 1;
                    #pragma unroll
                    for (int s = 0; s < NBODY_CUDA_NSUB; ++s)
                    {
                        if (s >= cell_n) break;
                        const int c = cell_chld[s];
                        qc_qxx[s] = NB_DEV_NAN();     /* a body, or a cell not ready */
                        if (c >= nbody)
                        {
                            const double q = NBODY_SYNC_LOADD(d_quadXX, c);
                            if (!isnan(q))
                            {
                                qc_qxx[s] = q;
                                qc_qxy[s] = NBODY_SYNC_LOADD(d_quadXY, c);
                                qc_qxz[s] = NBODY_SYNC_LOADD(d_quadXZ, c);
                                qc_qyy[s] = NBODY_SYNC_LOADD(d_quadYY, c);
                                qc_qyz[s] = NBODY_SYNC_LOADD(d_quadYZ, c);
                                qc_qzz[s] = NBODY_SYNC_LOADD(d_quadZZ, c);
                            }
                            else
                            {
                                child[NBODY_CUDA_BLOCK * missing + threadIdx.x] = c;
                                ++missing;
                            }
                        }
                    }
                    __threadfence();
                    __threadfence_block();
                }
            }
        }

        if (stage == 1)
        {
            double qChxx = 0.0;
            if (missing != 0)
            {
                do
                {
                    const int ch = child[NBODY_CUDA_BLOCK * (missing - 1) + threadIdx.x];
                    qChxx = *(volatile double*) &d_quadXX[ch];
                    if (!isnan(qChxx))
                    {
                        --missing;
                        for (int s = 0; s < cell_n; ++s)
                        {
                            if (cell_chld[s] == ch && isnan(qc_qxx[s]))
                            {
                                qc_qxx[s] = qChxx;
                                qc_qxy[s] = *(volatile double*) &d_quadXY[ch];
                                qc_qxz[s] = *(volatile double*) &d_quadXZ[ch];
                                qc_qyy[s] = *(volatile double*) &d_quadYY[ch];
                                qc_qyz[s] = *(volatile double*) &d_quadYZ[ch];
                                qc_qzz[s] = *(volatile double*) &d_quadZZ[ch];
                                break;
                            }
                        }
                    }
                }
                while ((!isnan(qChxx)) && (missing != 0));
            }
            if (missing != 0 && ++stalled > NB_SPIN_LIMIT)
            {
                d_treeStatus->errorCode = NB_ERR_QUAD_STALLED;
                d_treeStatus->assertionLine = NB_ERR_QUAD_STALLED;
                break;
            }

            if (missing == 0)
            {
                /* Aggregation in compacted octant order and publication:
                 * nbCUDAQuadMomentsKernel. */
                double kqxx = 0.0, kqxy = 0.0, kqxz = 0.0;
                double kqyy = 0.0, kqyz = 0.0;
                double kqzz = 0.0;
                for (int s = 0; s < cell_n; ++s)
                {
                    double quadxx = 0.0, quadxy = 0.0, quadxz = 0.0;
                    double quadyy = 0.0, quadyz = 0.0;
                    double quadzz = 0.0;
                    quadCalc(&quadxx, &quadxy, &quadxz,
                             &quadyy, &quadyz, &quadzz,
                             cell_x[s], cell_y[s], cell_z[s], cell_m[s],
                             px, py, pz);
                    if (cell_chld[s] >= nbody)
                    {
                        incAddQuadMatrix(&quadxx, &quadxy, &quadxz,
                                         &quadyy, &quadyz, &quadzz,
                                         qc_qxx[s], qc_qxy[s], qc_qxz[s],
                                         qc_qyy[s], qc_qyz[s], qc_qzz[s]);
                    }
                    incAddQuadMatrix(&kqxx, &kqxy, &kqxz,
                                     &kqyy, &kqyz, &kqzz,
                                     quadxx, quadxy, quadxz,
                                     quadyy, quadyz, quadzz);
                }

                d_quadXY[k] = kqxy;
                d_quadXZ[k] = kqxz;
                d_quadYY[k] = kqyy;
                d_quadYZ[k] = kqyz;
                d_quadZZ[k] = kqzz;

                __threadfence();
                d_quadXX[k] = kqxx;
                __threadfence();

                k += inc;
                stalled = 0;
                stage = 0;
            }
        }
    }
}
#endif /* !NBODY_CUDA_DRIVER_API (device code) */

extern "C" NBodyStatus_int nbCUDALaunchQuadMoments(struct NBodyCUDABuffers* buffers,
                                                   int nNode)
{
    if (!buffers || !buffers->d_treeStatus || !buffers->d_quadXX) return NBODY_CUDA_ERROR;

    /* nbCUDALaunchSummarization already computed the moments. */
    if (nbCUDAFuseSummQuad(buffers)) return NBODY_CUDA_SUCCESS;

    const int block = NBODY_CUDA_BLOCK;
    const int grid = nbCUDASpinGrid(buffers, nNode);

    NB_LAUNCH(nbCUDAQuadMomentsKernel, grid, block, buffers->d_posX,
                                             buffers->d_posY,
                                             buffers->d_posZ,
                                             buffers->d_masses,
                                             buffers->d_child,
                                             buffers->d_quadXX,
                                             buffers->d_quadXY,
                                             buffers->d_quadXZ,
                                             buffers->d_quadYY,
                                             buffers->d_quadYZ,
                                             buffers->d_quadZZ,
                                             buffers->d_treeStatus,
                                             buffers->nbody,
                                             nNode);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, NBODY_GPU_TAG " quadMoments launch: %s\n", cudaGetErrorString(e));
        return NBODY_CUDA_ERROR;
    }
    return NBODY_CUDA_SUCCESS;
}

/* Mega-pack: 16 doubles per index = exactly one 128-byte cache line.
 * Combines pos+mass + critRadii + quad into a single contiguous
 * layout so forceTree's leader read (pos+mass) and all-lane
 * broadcasts (critRadii, quad) hit the SAME cache line for cell n.
 * Replaces the prior pmpack + quadPack split.
 *
 * Layout per index k:
 *   k*16 + 0..2 = posX, posY, posZ
 *   k*16 + 3    = mass
 *   k*16 + 4    = critRadii (rc^2 after summarization for cells; 0 for bodies)
 *   k*16 + 5..10 = quad XX, XY, XZ, YY, YZ, ZZ
 *   k*16 + 11..15 = padding to keep cell-aligned cache lines
 *
 * Run after QuadMoments (so quad components are settled). For bodies
 * (k < nbody), d_critRadii[k] is 0 and d_quad** is NaN — we zero
 * those to keep ForceTree's NaN check from spuriously rejecting body
 * cases that go through the same code path. */
#if !defined(NBODY_CUDA_DRIVER_API)  /* device code: excluded from MinGW host pass */
extern "C" __global__ void nbCUDACellPackKernel(
    const double* __restrict__ d_posX,
    const double* __restrict__ d_posY,
    const double* __restrict__ d_posZ,
    const double* __restrict__ d_masses,
    const double* __restrict__ d_critRadii,
    const double* __restrict__ d_quadXX,
    const double* __restrict__ d_quadXY,
    const double* __restrict__ d_quadXZ,
    const double* __restrict__ d_quadYY,
    const double* __restrict__ d_quadYZ,
    const double* __restrict__ d_quadZZ,
    double* __restrict__ d_cellPacked,
    int nNode,
    int nbody)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k > nNode) return;
    const int o = k * 16;
    d_cellPacked[o + 0]  = d_posX[k];
    d_cellPacked[o + 1]  = d_posY[k];
    d_cellPacked[o + 2]  = d_posZ[k];
    d_cellPacked[o + 3]  = d_masses[k];
    if (k < nbody)
    {
        /* Bodies don't have rc^2 or quad — zero so the same read
         * path in forceTree works without an n-vs-nbody branch
         * on the packed read. */
        d_cellPacked[o + 4]  = 0.0;
        d_cellPacked[o + 5]  = 0.0;
        d_cellPacked[o + 6]  = 0.0;
        d_cellPacked[o + 7]  = 0.0;
        d_cellPacked[o + 8]  = 0.0;
        d_cellPacked[o + 9]  = 0.0;
        d_cellPacked[o + 10] = 0.0;
    }
    else
    {
        d_cellPacked[o + 4]  = d_critRadii[k];
        d_cellPacked[o + 5]  = d_quadXX[k];
        d_cellPacked[o + 6]  = d_quadXY[k];
        d_cellPacked[o + 7]  = d_quadXZ[k];
        d_cellPacked[o + 8]  = d_quadYY[k];
        d_cellPacked[o + 9]  = d_quadYZ[k];
        d_cellPacked[o + 10] = d_quadZZ[k];
    }
    d_cellPacked[o + 11] = 0.0;
    d_cellPacked[o + 12] = 0.0;
    d_cellPacked[o + 13] = 0.0;
    d_cellPacked[o + 14] = 0.0;
    d_cellPacked[o + 15] = 0.0;
}
#endif /* !NBODY_CUDA_DRIVER_API (device code) */

static NBodyStatus_int nbCUDALaunchFlatPack(struct NBodyCUDABuffers* buffers, int nNode, int useQuad);

extern "C" NBodyStatus_int nbCUDALaunchCellPack(struct NBodyCUDABuffers* buffers,
                                                int nNode)
{
    if (!buffers || !buffers->d_cellPacked) return NBODY_CUDA_ERROR;
    buffers->flatValid = 0;
    if (nbCUDAWillUseFlatWalk(buffers))
    {
        return nbCUDALaunchFlatPack(buffers, nNode, 1);
    }
    /* useQuad-off path: d_quad** may be NULL. Detect and zero
     * the quad slots from the kernel by skipping them; for now
     * we require useQuad. (forceTree's useQuad branch handles
     * the !useQuad case via the existing quad-zero pattern.) */
    if (!buffers->d_quadXX)
    {
        /* Without quad allocated, just use pmpack for pos+mass and
         * a separate critRadii path. Not currently exercised. */
        return NBODY_CUDA_ERROR;
    }
    const int block = NBODY_CUDA_BLOCK;
    const int grid  = (nNode + 1 + block - 1) / block;
    NB_LAUNCH(nbCUDACellPackKernel, grid, block, buffers->d_posX,
                                           buffers->d_posY,
                                           buffers->d_posZ,
                                           buffers->d_masses,
                                           buffers->d_critRadii,
                                           buffers->d_quadXX,
                                           buffers->d_quadXY,
                                           buffers->d_quadXZ,
                                           buffers->d_quadYY,
                                           buffers->d_quadYZ,
                                           buffers->d_quadZZ,
                                           buffers->d_cellPacked,
                                           nNode,
                                           buffers->nbody);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, NBODY_GPU_TAG " cellPack launch: %s\n", cudaGetErrorString(e));
        return NBODY_CUDA_ERROR;
    }
    return NBODY_CUDA_SUCCESS;
}

/* Magic-number wire encoding for the leapfrog branch selector.
 * Both the force-tree kernel and the integration kernel compare the
 * runtime `branch` value against these. Defined here (before Phase 5)
 * so the force-tree kernel can reference them; the Phase 2 section
 * below uses the same constants. */
#if !defined(NBODY_CUDA_DRIVER_API)  /* device code: excluded from MinGW host pass */
__device__ __constant__ double kFullKickBranch  = -125.0;
__device__ __constant__ double kSecondHalfBranch = -1024.0;

/* ----- Phase 5: Barnes-Hut tree-walk force kernel -----
 *
 * Translation of nbody_kernels.cl:1902-2253 (forceCalculation).
 *
 * Each warp acts as a single tree-walker: lane 0 of the warp drives a
 * shared per-warp depth-first stack, broadcasts the next child to every
 * lane via shared memory, and the whole warp evaluates the opening
 * criterion in lockstep. The CUDA `__all_sync(NBODY_WARP_FULLMASK, pred)`
 * primitive replaces the OpenCL `allBlock[]` shared-memory ballot — it
 * collapses the 32-lane vote into a single instruction with implicit
 * convergence.
 *
 * The persistent kernel stripes bodies across (block * grid) threads;
 * threads that finish their assigned bodies still participate in every
 * subsequent warp-vote so the warp stays in lockstep with whichever
 * lanes still have work. Each lane's accumulators (px, py, pz, ax, ay,
 * az, depth, skipSelf) become irrelevant once it's out of bodies, so it
 * doesn't matter what they vote — only that they vote.
 *
 * Hard-coded assumptions for this branch (matches the canonical
 * milkyway@home N-body workunit): TREECODE = TRUE, BH86 = FALSE,
 * SW93 = FALSE, EXACT = FALSE. The opening radius for every cell has
 * been pre-computed by the bounding-box / summarization kernels and
 * lives in d_critRadii[], so this kernel never references `theta`
 * directly. USE_QUAD is a runtime flag (`useQuad`); the shared quad
 * stack arrays are always allocated but only loaded/used when the flag
 * is set. USE_EXTERNAL_POTENTIAL is dropped — that lives in Phase 5b.
 *
 * Walk, then evaluate: the warp walks the union of its lanes' trees
 * (cheap compares only) and each lane appends the nodes it accepts to
 * its own list in d_ilist; nbFtEvalList then evaluates every lane's
 * list in order, so each lane still sums exactly its own interactions in
 * tree order (bit-identical to evaluating them during the walk). The
 * split matters for cost: neighbouring bodies accept a region at
 * different tree levels, so during the walk only ~45% of lanes accepted
 * any given node (OCS WU) and the FP64-heavy accept block ran for the
 * rest idle; working through per-lane lists keeps lanes busy until the
 * shortest list ends. Lists are flushed when one fills (ilistCap). */

/* Evaluate the interactions a lane recorded during the tree walk, in
 * recording order (= the CPU's tree order). The body of the loop is the
 * walk's former accept block, unchanged. Every lane works through its
 * OWN list, so all lanes are busy until the shortest list ends; inside
 * the walk, the accept block ran once per visited node for whichever
 * lanes accepted it (measured ~45% of lanes on the OCS WU). */
__device__ __forceinline__ void nbFtEvalList(
    const int* __restrict__ myList, int cnt,
    double px, double py, double pz, int tp, int nbody,
    const double* __restrict__ d_cellPacked,
    const int* __restrict__ d_eps2idx,
    const double* s_eps2, int eps2Size, double eps2Min, int useQuad,
    double& ax, double& ay, double& az)
{
    int maxCnt = cnt;
    for (int off = NBODY_GPU_WARPSIZE / 2; off > 0; off >>= 1)
        maxCnt = max(maxCnt, __shfl_xor_sync(NBODY_WARP_FULLMASK, maxCnt, off));
    for (int e = 0; e < maxCnt; ++e)
    {
        if (e < cnt)
        {
            const int n = myList[(size_t) e * NBODY_GPU_WARPSIZE];
            const double* pm = d_cellPacked + (size_t) n * 16;
            const double nm_loc = pm[3];
            const double dx = pm[0] - px;
            const double dy = pm[1] - py;
            const double dz = pm[2] - pz;
            double rSq = dx*dx + dy*dy + dz*dz;
            const bool isBody = (n < nbody);

            /* Single-particle (body or accepted cell)
             * Plummer-softened gravity contribution.
             * Separate ops (no fma) to bit-match CPU's
             *   acc0.x += mor3 * dr.x;
             * which compiles to mulsd+addsd under SSE2.
             *
             * v71: match CPU's TWO-divisions form exactly:
             *   drab = sqrt(drSq); phii = Mass/drab; mor3 = phii/drSq
             * Previous form `Mass / (rSq * r)` is 1 mul + 1 div,
             * which differs from CPU's 2 div by ~1 ULP per cell
             * visit. Compounds over thousands of cells per body
             * per step over 64673 steps. */
            /* v1.97 per-type softening, mirrors CPU nbGravity:
             * a cell uses ctx->eps2_min; a body uses
             * eps2_array[q_index * eps2_size + p_index] with
             * q = visited node, p = this body (tp). */
            const double eps2 = isBody
                              ? s_eps2[__ldg(&d_eps2idx[n]) * eps2Size + tp]
                              : eps2Min;
            rSq += eps2;
            const double r    = sqrt(rSq);
            const double phii = nm_loc / r;
            const double ai   = phii / rSq;

            ax += ai * dx;
            ay += ai * dy;
            az += ai * dz;

            if (useQuad && n >= nbody)
            {
                /* Quad components live at d_cellPacked
                 * offset n*16 + 5..10, the line pm points
                 * into. NaN-check stays as defense against
                 * partial-init in any cell. */
                const double* qp = d_cellPacked + (size_t)n * 16 + 5;
                const double q_xx = qp[0];
                const double q_xy = qp[1];
                const double q_xz = qp[2];
                const double q_yy = qp[3];
                const double q_yz = qp[4];
                const double q_zz = qp[5];

                const bool qok = !(isnan(q_xx) || isnan(q_xy) || isnan(q_xz)
                                || isnan(q_yy) || isnan(q_yz) || isnan(q_zz));
                if (qok)
                {
                    const double dr5inv = 1.0 / (rSq * rSq * r);

                    const double qdx = q_xx*dx + q_xy*dy + q_xz*dz;
                    const double qdy = q_xy*dx + q_yy*dy + q_yz*dz;
                    const double qdz = q_xz*dx + q_yz*dy + q_zz*dz;

                    const double drQdr = qdx*dx + qdy*dy + qdz*dz;

                    const double phiQuad = 2.5 * (dr5inv * drQdr) / rSq;

                    ax += phiQuad * dx;
                    ay += phiQuad * dy;
                    az += phiQuad * dz;

                    ax -= dr5inv * qdx;
                    ay -= dr5inv * qdy;
                    az -= dr5inv * qdz;
                }
            }

        }
    }
}

extern "C" __global__
void nbCUDAForceTreeKernel(
    const double* __restrict__ d_posX,
    const double* __restrict__ d_posY,
    const double* __restrict__ d_posZ,
    const double* __restrict__ d_masses,
    double* __restrict__ d_velX,
    double* __restrict__ d_velY,
    double* __restrict__ d_velZ,
    double* __restrict__ d_accX,
    double* __restrict__ d_accY,
    double* __restrict__ d_accZ,
    const int* __restrict__ d_sort,
    const int* __restrict__ d_child,
    const double* __restrict__ d_critRadii,
    const double* __restrict__ d_cellPacked,    /* hot path uses this */
    const int* __restrict__ d_eps2idx,          /* per-index softening index (v1.97) */
    struct NBodyCUDATreeStatus* d_treeStatus,
    int    nbody,
    int    nNode,
    const double* __restrict__ d_eps2,          /* eps2Size^2 softening matrix */
    int    eps2Size,
    double eps2Min,   /* used for any interaction with a cell (CPU: ctx->eps2_min) */
    double timestep,
    int    useQuad,
    int    updateVel,
    double branch,
    int* __restrict__ d_ilist,                  /* interaction lists, ilistCap per thread */
    int    ilistCap)
{
    /* Block layout: NBODY_CUDA_BLOCK / NBODY_GPU_WARPSIZE warps,
     * each running an independent tree walk. Per-warp scratch is
     * indexed by `base = threadIdx.x / WARPSIZE`. */
    constexpr int kWarpsPerBlock = NBODY_CUDA_BLOCK / NBODY_GPU_WARPSIZE;
    constexpr int kStackSlots    = NBODY_CUDA_MAXDEPTH * kWarpsPerBlock;

    /* Single per-block scalars set by thread 0. */
    __shared__ unsigned int maxDepth;
    __shared__ double s_eps2[NBODY_CUDA_EPS2_MAX_TYPES * NBODY_CUDA_EPS2_MAX_TYPES];

    /* (formerly per-warp child broadcast slots — now broadcast via
     * __shfl_sync register-to-register, which is faster than the
     * shared-mem write+read+__syncwarp triple.) */

    /* Per-warp DFS stacks (MAXDEPTH entries each). */
    __shared__ volatile int    pos [kStackSlots];
    __shared__ volatile int    node[kStackSlots];

    /* Note: there used to be __shared__ quad{XX,XY,XZ,YY,YZ,ZZ}[]
     * depth-stacks here (~9.7 KB), populated on every cell-open path
     * via volatile loads of d_quad** at the child's index, with NaN
     * fallback. The values were never READ anywhere — the accept
     * path uses the child's quad directly via d_quadPacked. The
     * stacks were vestigial from an earlier version; removing them
     * frees 9.7 KB of shared memory per block AND eliminates the 6
     * per-open-path volatile loads (~6s wall on long WU). The
     * root-cell quad snapshot (rootQXX..ZZ) was dead for the same
     * reason and is gone too. */

    /* Thread 0 reads the per-step tree status + root cell data once. */
    if (threadIdx.x == 0)
    {
        maxDepth = (unsigned int) d_treeStatus->maxDepth;

        /* Allow MAXDEPTH+1: buildTree can leave maxDepth one over due to
         * its increment-then-check loop. Bailing here would skip every
         * body's force calc and the simulation immediately blows up. */
        if (maxDepth > (unsigned int) (NBODY_CUDA_MAXDEPTH + 1))
        {
            d_treeStatus->errorCode = (int) maxDepth;
        }
    }
    /* Softening matrix into shared memory (ordered by the barrier below). */
    for (int t = threadIdx.x; t < eps2Size * eps2Size; t += blockDim.x)
        s_eps2[t] = d_eps2[t];
    __threadfence();
    __syncthreads();

    if (maxDepth > (unsigned int) (NBODY_CUDA_MAXDEPTH + 1))
    {
        return;
    }

    /* Per-warp scratch indices. */
    const unsigned int base  = threadIdx.x / NBODY_GPU_WARPSIZE;
    const unsigned int sbase = base * NBODY_GPU_WARPSIZE;
    const int          j     = (int) (base * NBODY_CUDA_MAXDEPTH);
    const bool         leader = (threadIdx.x == sbase);
    const int          lane   = (int) (threadIdx.x - sbase);

    /* Children of node `cacheNode` (warp-uniform; -1 = none): lane c < 8
     * holds child slot c and that child's packed pos/critRadius. The
     * tree is read-only during this kernel, so the cache stays valid
     * across bodies too. */
    /* This lane's interaction list: entry e at myList[e * WARPSIZE]
     * (lanes interleaved, so list traffic is coalesced). */
    const size_t warpGlobal = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) / NBODY_GPU_WARPSIZE;
    int* const myList = d_ilist + warpGlobal * (size_t) ilistCap * NBODY_GPU_WARPSIZE + lane;

    int    cacheNode = -1;
    int    cN = -1;
    double cX = 0.0, cY = 0.0, cZ = 0.0, cCrit = 0.0;

    /* Persistent body stride: one pass per lane, then the lane jumps
     * forward by total launched threads. Inactive lanes still vote in
     * every __all_sync below to keep the warp's predicate mask sane. */
    const int stride = (int) (blockDim.x * gridDim.x);
    int k = (int) (blockIdx.x * blockDim.x + threadIdx.x);

    /* Cached per-body values (only meaningful when k < nbody). */
    double px = 0.0, py = 0.0, pz = 0.0;
    int    i  = -1;
    int    tp = 0;   /* this body's softening index (v1.97, Body.eps2Index) */

    while (true)
    {
        /* Outer-loop convergence point: every lane in the warp
         * participates in the tree walk together, regardless of whether
         * it still has a body to process. */
        const bool alive = (k < nbody);
        if (alive)
        {
            i  = d_sort[k];      /* permuted body index */
            /* __ldg: read-only / texture-cache load. Bypasses the
             * -dlcm=cv L1-bypass set globally for buildTree
             * determinism; safe here because d_pos* is mutated by
             * the integration kernel which runs AFTER forceTree, so
             * the values are stable for the duration of this launch. */
            px = __ldg(&d_posX[i]);
            py = __ldg(&d_posY[i]);
            pz = __ldg(&d_posZ[i]);
            tp = __ldg(&d_eps2idx[i]);
        }
        else
        {
            i = -1;
        }

        /* Compute the warp-wide mask of lanes that still have work.
         * Used below in __all_sync so dead lanes don't pollute the
         * opening-criterion vote. Exit when no lane has work left. */
        const NBODY_WARP_MASK_T liveMask = __ballot_sync(NBODY_WARP_FULLMASK, alive);
        if (liveMask == 0)
        {
            break;
        }

        double ax = 0.0, ay = 0.0, az = 0.0;

        /* Per-lane skip depth — when this lane has accepted a cell at
         * iteration K (depth==K when the cell was processed), set
         * lane_skip_depth = K. The lane skips contributions while
         * depth > lane_skip_depth (warp descended into the cell's
         * subtree). When warp pops back so depth <= lane_skip_depth,
         * lane resets to active. */
        int lane_skip_depth = -1;
        int cnt = 0;   /* entries in myList */

        /* Push root onto this warp's stack (lane 0 only). */
        int depth = j;
        if (leader)
        {
            node[j] = nNode;
            pos[j]  = 0;
        }
        /* Volta+ uses independent thread scheduling: lanes in a warp
         * may run out of step until an explicit sync. The OpenCL
         * mem_fence here was sufficient on AMD wavefronts (lockstep);
         * on CUDA we need __syncwarp so followers actually see the
         * leader's writes to node/pos/dq before reading them. */
        __syncwarp();

        bool skipSelf = false;
        do
        {
            int curPos;

            /* Stack frame at `depth` still has more children to process. */
            while ((curPos = pos[depth]) < NBODY_CUDA_NSUB)
            {
                /* Child fetch, one frame at a time: when the walk enters
                 * (or pops back to) a node, lanes 0..7 load all 8 child
                 * slots and each child's packed pos/mass/critRadius in
                 * parallel; every child visit is then a register shuffle
                 * from lane curPos. The old code had the leader load one
                 * child index and then, dependent on it, that child's
                 * cell line, for every child in turn -- two serial
                 * global-memory latencies per visit that the whole warp
                 * waited on. Same values, same visiting order, so the
                 * results are unchanged. frameNode is read from shared
                 * memory by every lane, so cacheNode stays warp-uniform. */
                const int frameNode = node[depth];
                if (frameNode != cacheNode)
                {
                    if (lane < NBODY_CUDA_NSUB)
                    {
                        cN = d_child[NBODY_CUDA_NSUB * frameNode + lane];
                        if (cN >= 0)
                        {
                            /* 16 doubles per index, one 128-byte line:
                             * [0..2] pos, [3] mass, [4] critRadius,
                             * [5..10] quad (mass/quad: nbFtEvalList). */
                            const double* pm = d_cellPacked + (size_t)cN * 16;
                            cX    = pm[0];
                            cY    = pm[1];
                            cZ    = pm[2];
                            cCrit = pm[4];
                        }
                    }
                    cacheNode = frameNode;
                }
                if (leader)
                {
                    pos[depth] = curPos + 1;
                }
                /* Broadcast child curPos from its lane (the shuffle also
                 * orders the leader's pos[] write for the other lanes). */
                const int n = __shfl_sync(NBODY_WARP_FULLMASK, cN, curPos);
                const double nx_loc = __shfl_sync(NBODY_WARP_FULLMASK, cX, curPos);
                const double ny_loc = __shfl_sync(NBODY_WARP_FULLMASK, cY, curPos);
                const double nz_loc = __shfl_sync(NBODY_WARP_FULLMASK, cZ, curPos);
                const double childCrit = __shfl_sync(NBODY_WARP_FULLMASK, cCrit, curPos);

                if (n >= 0)
                {
                    const double dx = nx_loc - px;
                    const double dy = ny_loc - py;
                    const double dz = nz_loc - pz;
                    double rSq = dx*dx + dy*dy + dz*dz;

                    /* Reset skip mode when warp has popped back at or
                     * above this lane's accept depth. */
                    if (lane_skip_depth >= 0 && depth <= lane_skip_depth)
                    {
                        lane_skip_depth = -1;
                    }

                    /* Per-lane open/accept against CHILD's own rc²
                     * (matches CPU's nbGravity per-body decision).
                     * Lanes in skip mode or with no body assigned sit
                     * out (don't contribute, don't vote). Warp pushes
                     * iff ANY live+active lane wants to open.
                     *
                     * IMPORTANT: use mask 0xFFFFFFFFu (all lanes), not
                     * liveMask. __any_sync's return value is UNDEFINED
                     * for lanes not in the mask — so dead lanes would
                     * see a different `warpOpens` than live lanes and
                     * the per-lane `++depth` would diverge, breaking
                     * the warp-uniform stack invariant. With full mask
                     * we suppress dead lanes' vote via `&& alive`. */
                    const bool isBody = (n < nbody);
                    const bool laneActive = alive && (lane_skip_depth < 0);
                    const bool laneAccepts = laneActive && (isBody || (rSq >= childCrit));
                    const bool laneWantsOpen = laneActive && !isBody && !(rSq >= childCrit);
                    const bool warpOpens = __any_sync(NBODY_WARP_FULLMASK, laneWantsOpen);
                    const bool accept = laneAccepts;

                    if (accept)
                    {
                        /* Record the interaction; it is evaluated in
                         * nbFtEvalList (same arithmetic, same order). */
                        myList[(size_t) cnt * NBODY_GPU_WARPSIZE] = n;
                        ++cnt;

                        /* Self-interaction flag: dx,dy,dz are 0 so the
                         * accumulator is unchanged, but we record that
                         * it happened so the host can verify the body
                         * is still present in its own leaf cell. */
                        if (n == i)
                        {
                            skipSelf = true;
                        }

                        /* Mark this lane as done with this cell's subtree. */
                        if (!isBody)
                        {
                            lane_skip_depth = depth;
                        }
                    }

                    /* A lane's list is full: evaluate every lane's list
                     * now (warp-uniform: the vote is). */
                    if (__any_sync(NBODY_WARP_FULLMASK, cnt >= ilistCap))
                    {
                        nbFtEvalList(myList, cnt, px, py, pz, tp, nbody, d_cellPacked, d_eps2idx,
                                     s_eps2, eps2Size, eps2Min, useQuad, ax, ay, az);
                        cnt = 0;
                    }

                    /* Warp-uniform descent: push iff any active lane
                     * voted to open. Lanes that already accepted sit
                     * out via lane_skip_depth. */
                    if (warpOpens)
                    {
                        ++depth;
                        if (leader)
                        {
                            node[depth] = n;
                            pos[depth]  = 0;
                        }
                        __syncwarp();
                    }
                }
                else
                {
                    /* NULL slot: per OpenCL comment, all subsequent
                     * children at this level are also NULL — bail out
                     * one level (but never below this warp's stack base). */
                    depth = max(j, depth - 1);
                }
            }
            --depth;  /* pop */
        }
        while (depth >= j);

        nbFtEvalList(myList, cnt, px, py, pz, tp, nbody, d_cellPacked, d_eps2idx,
                     s_eps2, eps2Size, eps2Min, useQuad, ax, ay, az);

        /* Writeback / leapfrog correction — only meaningful when this
         * lane actually has a body. Inactive lanes did the tree walk
         * for warp-vote sake but skip the writes. */
        if (alive)
        {
            const double accX = d_accX[i];
            const double accY = d_accY[i];
            const double accZ = d_accZ[i];

            d_accX[i] = ax;
            d_accY[i] = ay;
            d_accZ[i] = az;

            /* FULL_KICK (interior re-kick) branch only: apply the
             * old-vs-new acceleration delta to v. The compare-by-double
             * matches the OpenCL kernel's magic-number wire encoding. */
            if (branch == kFullKickBranch)
            {
                double vx = d_velX[i];
                double vy = d_velY[i];
                double vz = d_velZ[i];

                /* Separate ops to bit-match CPU's bodyAdvanceVel:
                 *   dv = mw_mulvs(a, dtHalf);  mw_incaddv(Vel(p), dv);
                 * which is `vx += dtHalf * (ax - accX)` (mulsd + addsd). */
                const double dtHalf = 0.5 * timestep;
                vx += dtHalf * (ax - accX);
                vy += dtHalf * (ay - accY);
                vz += dtHalf * (az - accZ);

                if (updateVel)
                {
                    d_velX[i] = vx;
                    d_velY[i] = vy;
                    d_velZ[i] = vz;
                }
            }

            if (!skipSelf)
            {
                /* Tree incest: this body wasn't found in its own leaf,
                 * which means the tree is malformed at the workunit's
                 * tolerance. NBODY_KERNEL_TREE_INCEST = 4 (OR-flag). */
                d_treeStatus->errorCode = 4;
            }
        }

        /* Advance to the next assigned body. Per-lane advance is fine
         * because the warp-vote loop above is already convergent at
         * this point — every lane is past the tree walk. */
        k += stride;
    }
}

/* ----- Flat-tree force walk -----
 *
 * The union walk above moves a whole warp through the tree together: one
 * shared stack, every node any lane needs is visited by all lanes. Here
 * every body walks its own tree, with no stack, over the depth-first
 * node array:
 *
 *   node accepted (body, or cell far enough away)  -> idx = node.next
 *   cell opened                                    -> idx = idx + 2
 *
 * A node visit is one 64-byte load and one compare, and a body only
 * visits its own nodes. Accepted nodes go to a short per-thread list in
 * shared memory, which is evaluated whenever it fills, so the FP64
 * sqrt/divides run with every lane busy. Each body still adds exactly
 * its own interactions in tree order, with the arithmetic of
 * nbFtEvalList, so the result is bit-identical to the union walk.
 *
 * Depth-first index of a node, with the bodies in Morton order (rank r),
 * lo/hi = the sorted-body range a cell covers, P = number of ancestors of
 * a cell that start at the same body, S[r] = number of cells starting at
 * body r, and T = exclusive prefix sum of (2 S + present), a cell taking
 * two slots (NBFlatNode):
 *
 *   cell:  T[lo] + 2 P          next = T[hi]
 *   body:  T[r] + 2 S[r]        next = index + 1
 *
 * (everything that starts before a node precedes it; cells starting at
 * the same body are nested and come shallowest first; a subtree ends
 * where the first node starting at hi begins.) */

extern "C" __global__ void nbCUDAFlatScanKernel(const int* __restrict__ d_flatS,
                                                const int* __restrict__ d_flatPresent,
                                                int* __restrict__ d_flatT,
                                                int* __restrict__ d_blockSum,
                                                int nbody, int pass)
{
    /* T = exclusive prefix sum of v[r] = 2 S[r] + present[r], a body per
     * thread, in two launches:
     *   pass 0: d_blockSum[b] = sum of v over block b;
     *   pass 1: T[r] = (sum of the earlier blocks' sums) + (sum of v over
     *           the earlier threads of the block).
     * Within a block the sums go by groups of 32 threads first, so a
     * thread adds at most 7 group sums and 31 values. (The earlier single
     * block of 1024 threads, 40 bodies per thread, took 0.16 ms per step
     * on an A100: all of its loads came from one SM.) Integer sums: the
     * order of the additions does not matter. */
    __shared__ int part[NB_SCAN_THREADS];
    __shared__ int grp[NB_SCAN_THREADS / 32];
    __shared__ int opart[NB_SCAN_THREADS];
    __shared__ int ogrp[NB_SCAN_THREADS / 32];
    const int nthr = (int) blockDim.x;
    const int tid  = (int) threadIdx.x;
    const int blk  = (int) blockIdx.x;
    const int r    = blk * nthr + tid;
    const int v    = (r < nbody) ? 2 * d_flatS[r] + d_flatPresent[r] : 0;

    part[tid] = v;
    if (pass == 1)
    {
        /* this thread's share of the earlier blocks' sums */
        int o = 0;
        for (int j = tid; j < blk; j += nthr) o += d_blockSum[j];
        opart[tid] = o;
    }
    __syncthreads();

    if ((tid & 31) == 0)
    {
        int g = 0;
        for (int j = tid; j < tid + 32 && j < nthr; ++j) g += part[j];
        grp[tid >> 5] = g;
        if (pass == 1)
        {
            int og = 0;
            for (int j = tid; j < tid + 32 && j < nthr; ++j) og += opart[j];
            ogrp[tid >> 5] = og;
        }
    }
    __syncthreads();

    const int ngrp = (nthr + 31) >> 5;
    if (pass == 0)
    {
        if (tid == 0)
        {
            int t = 0;
            for (int j = 0; j < ngrp; ++j) t += grp[j];
            d_blockSum[blk] = t;
        }
        return;
    }

    if (r >= nbody) return;
    int run = 0;
    for (int j = 0; j < ngrp; ++j) run += ogrp[j];
    for (int j = 0; j < (tid >> 5); ++j) run += grp[j];
    for (int j = tid & ~31; j < tid; ++j) run += part[j];
    d_flatT[r] = run;
    if (r == nbody - 1)
    {
        d_flatT[nbody] = run + v;    /* total node count */
        d_flatT[nbody + 1] = 0;      /* integer walk test usable until the pack kernel says otherwise */
    }
}

/* ----- Integer / single-precision walk test -----
 *
 * The walk's test for a node is  drSq >= rc2  with drSq the FP64 squared
 * distance to the body, 8 FP64 operations per visit. Almost always the
 * node is nowhere near its opening radius, and a much coarser distance
 * settles the test. Positions are mapped to integers,
 *
 *     I(x) = floor(x * scale),   scale = NB_FW_SCALE(root cell edge),
 *
 * so the integers lie inside (-2^30, 2^30). For a body p and a node q
 * let Di be the length of the integer difference vector and D the true
 * distance times scale. Each integer is within 1 + 2^-23 of x * scale
 * (the product is rounded once, then floored), so each component of the
 * integer difference is within 1 + 2^-22 of the true scaled component,
 * and |Di - D| < sqrt(3) (1 + 2^-22) < 1.7321.
 *
 * The walk computes r2 = Di^2 in single precision: three int-to-float
 * conversions, three squares, two additions, each rounded to within
 * 2^-24 relative, so r2 = Di^2 (1 + e), |e| < 2^-21. With Rc = sqrt(rc2)
 * * scale, the node stores
 *
 *     tHi >= (Rc + 3)^2 (1 + 2^-20)       tLo <= (Rc - 3)^2 (1 - 2^-20)
 *
 * (computed with a 2^-19 margin in FP64, which covers the rounding to
 * float). Then
 *
 *     r2 >= tHi  =>  Di > Rc + 3  =>  D > Rc + 1.26
 *     r2 <  tLo  =>  Di < Rc - 3  =>  D < Rc - 1.26
 *
 * i.e. the true distance differs from the opening radius by more than
 * 1.26 / Rc relative, at least 2^-40 because Rc < NB_FW_RC_MAX = 2^40,
 * while the FP64 drSq is within 2^-50 relative of the true squared
 * distance. So in both cases the FP64 test gives the same answer, and
 * anything in between runs the FP64 test itself. Results are therefore
 * bit-identical; only the cost of a visit changes.
 *
 * Special cases: a body has tHi = 0 (always accepted, as the FP64 test
 * does for a body); a cell whose Rc is 2^40 units or more is always
 * inside (every distance is below 2^32 units) and gets tLo = tHi =
 * NB_FW_NEVER; a negative or NaN rc2 gets bounds that never decide.
 * Whenever a position does not map into (-2^30, 2^30) (out of the root
 * cell, infinite, NaN) or the root cell edge is outside [1e-100, 1e100]
 * (so that no square can overflow or lose its precision to underflow),
 * the integer test is switched off: for the whole step by the pack
 * kernel if it is a node, for the one body by the walk. */

/* I(x); clears *ok when x does not map into (-2^30, 2^30). */
static __device__ __forceinline__ int nbFlatWalkCoord(double x, double scale, bool* ok)
{
    const double u = x * scale;
    if (!(fabs(u) < NB_FW_LIMIT))
    {
        *ok = false;
        return 0;
    }
    return (int) floor(u);
}

static __device__ __forceinline__ bool nbFlatWalkEdgeOk(double edge)
{
    return (edge > 1.0e-100) && (edge < 1.0e100);
}

static __device__ __forceinline__ void nbFlatWalkBounds(double rc2, double scale, float* tLo, float* tHi)
{
    const double rc = sqrt(rc2) * scale;
    if (rc >= NB_FW_RC_MAX)
    {
        *tLo = NB_FW_NEVER;         /* r2 < tLo always: open */
        *tHi = NB_FW_NEVER;
    }
    else if (rc >= 0.0)
    {
        const double margin = 1.0 / 524288.0;       /* 2^-19 */
        const double hi = (rc + 3.0) * (rc + 3.0) * (1.0 + margin);
        const double lo = (rc > 3.0) ? (rc - 3.0) * (rc - 3.0) * (1.0 - margin) : 0.0;
        *tLo = (float) lo;
        *tHi = (float) hi;
    }
    else                            /* NaN: rc2 negative or NaN */
    {
        *tLo = 0.0f;                /* never decides: FP64 test */
        *tHi = NB_FW_NEVER;
    }
}

extern "C" __global__ void nbCUDAFlatPackKernel(
    const double* __restrict__ d_posX,
    const double* __restrict__ d_posY,
    const double* __restrict__ d_posZ,
    const double* __restrict__ d_masses,
    const double* __restrict__ d_critRadii,
    const double* __restrict__ d_quadXX,
    const double* __restrict__ d_quadXY,
    const double* __restrict__ d_quadXZ,
    const double* __restrict__ d_quadYY,
    const double* __restrict__ d_quadYZ,
    const double* __restrict__ d_quadZZ,
    const int* __restrict__ d_sortedIdx,
    const int* __restrict__ d_eps2idx,
    const int* __restrict__ d_flatLo,
    const int* __restrict__ d_flatHi,
    const int* __restrict__ d_flatP,
    const int* __restrict__ d_flatS,
    const int* __restrict__ d_flatPresent,
    const int* __restrict__ d_flatT,
    struct NBFlatNode* __restrict__ d_flatNodes,
    struct NBFlatWalk* __restrict__ d_flatWalk,
    int* d_walkOff,                 /* &d_flatT[nbody + 1] */
    const struct NBodyCUDATreeStatus* __restrict__ d_treeStatus,
    int nNode,
    int nbody,
    int useQuad)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k > nNode) return;

    const double edge  = d_treeStatus->radius;
    const double scale = NB_FW_SCALE(edge);
    bool walkOk = nbFlatWalkEdgeOk(edge);

    if (k < nbody)
    {
        /* k is a sorted rank: the body, if the tree holds it (a body
         * dropped at the depth cap is in no cell and must not be walked). */
        if (d_flatPresent[k])
        {
            const int i = d_sortedIdx[k];
            const int f = d_flatT[k] + 2 * d_flatS[k];
            struct NBFlatNode nd;
            nd.x = d_posX[i];
            nd.y = d_posY[i];
            nd.z = d_posZ[i];
            nd.mass = d_masses[i];
            nd.rc2 = 0.0;
            nd.next = f + 1;
            nd.body = i;
            nd.eps2idx = d_eps2idx[i];
            nd.pad0 = 0;
            nd.pad1 = 0.0;
            d_flatNodes[f] = nd;

            struct NBFlatWalk w;
            w.ix = nbFlatWalkCoord(nd.x, scale, &walkOk);
            w.iy = nbFlatWalkCoord(nd.y, scale, &walkOk);
            w.iz = nbFlatWalkCoord(nd.z, scale, &walkOk);
            w.tLo = 0.0f;
            w.tHi = 0.0f;           /* a body is always accepted */
            w.next = nd.next;
            w.body = nd.body;
            w.pad = 0;
            d_flatWalk[f] = w;
            if (!walkOk) *d_walkOff = 1;
        }
    }
    else if (k >= d_treeStatus->bottom)
    {
        /* k is a cell index. */
        const int f = d_flatT[d_flatLo[k]] + 2 * d_flatP[k];
        struct NBFlatNode nd;
        nd.x = d_posX[k];
        nd.y = d_posY[k];
        nd.z = d_posZ[k];
        nd.mass = d_masses[k];
        nd.rc2 = d_critRadii[k];
        nd.next = d_flatT[d_flatHi[k]];
        nd.body = -1;
        nd.eps2idx = -1;
        nd.pad0 = 0;
        nd.pad1 = 0.0;
        if (useQuad)
        {
            const double q_xx = d_quadXX[k];
            const double q_xy = d_quadXY[k];
            const double q_xz = d_quadXZ[k];
            const double q_yy = d_quadYY[k];
            const double q_yz = d_quadYZ[k];
            const double q_zz = d_quadZZ[k];
            double* q = (double*) (d_flatNodes + f + 1);
            q[0] = q_xx;
            q[1] = q_xy;
            q[2] = q_xz;
            q[3] = q_yy;
            q[4] = q_yz;
            q[5] = q_zz;
            /* pad0 = "quadrupole term applies": the walk's NaN test on
             * the six moments, done once here instead of per interaction. */
            nd.pad0 = !(isnan(q_xx) || isnan(q_xy) || isnan(q_xz)
                     || isnan(q_yy) || isnan(q_yz) || isnan(q_zz));
        }
        d_flatNodes[f] = nd;

        struct NBFlatWalk w;
        w.ix = nbFlatWalkCoord(nd.x, scale, &walkOk);
        w.iy = nbFlatWalkCoord(nd.y, scale, &walkOk);
        w.iz = nbFlatWalkCoord(nd.z, scale, &walkOk);
        nbFlatWalkBounds(nd.rc2, scale, &w.tLo, &w.tHi);
        w.next = nd.next;
        w.body = nd.body;
        w.pad = 0;
        d_flatWalk[f] = w;
        if (!walkOk) *d_walkOff = 1;
    }
}

extern "C" __global__
void nbCUDAForceFlatKernel(
    const double* __restrict__ d_posX,
    const double* __restrict__ d_posY,
    const double* __restrict__ d_posZ,
    double* __restrict__ d_velX,
    double* __restrict__ d_velY,
    double* __restrict__ d_velZ,
    double* __restrict__ d_accX,
    double* __restrict__ d_accY,
    double* __restrict__ d_accZ,
    const int* __restrict__ d_sort,
    const int* __restrict__ d_eps2idx,
    const struct NBFlatNode* __restrict__ d_flatNodes,
    const struct NBFlatWalk* __restrict__ d_flatWalk,
    const int* __restrict__ d_flatT,
    struct NBodyCUDATreeStatus* d_treeStatus,
    int    nbody,
    const double* __restrict__ d_eps2,
    int    eps2Size,
    double eps2Min,
    double timestep,
    int    useQuad,
    int    updateVel,
    double branch)
{
    /* The only shared memory of this kernel: see NB_FF_CAP. */
    __shared__ int    s_list[NB_FF_BLOCK * NB_FF_CAP];

    const int k = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= nbody) return;

    const int nNodes = d_flatT[nbody];
    const int i  = d_sort[k];
    const double px = d_posX[i];
    const double py = d_posY[i];
    const double pz = d_posZ[i];
    const int    tp = d_eps2idx[i];

    /* Integer walk test (see nbFlatWalkBounds): this body's integer
     * position, and whether the test may be used for it. */
    const double fwEdge  = d_treeStatus->radius;
    const double fwScale = NB_FW_SCALE(fwEdge);
    bool fwOk = (d_flatT[nbody + 1] == 0) && nbFlatWalkEdgeOk(fwEdge);
    const int pix = nbFlatWalkCoord(px, fwScale, &fwOk);
    const int piy = nbFlatWalkCoord(py, fwScale, &fwOk);
    const int piz = nbFlatWalkCoord(pz, fwScale, &fwOk);
    const bool fwOff = !fwOk;

    /* This thread's list: entry e at myList[e * NB_FF_BLOCK] (threads
     * interleaved, one bank per lane). */
    int* const myList = s_list + threadIdx.x;

    double ax = 0.0, ay = 0.0, az = 0.0;
    bool skipSelf = false;

    int idx = 0;
    while (idx < nNodes)
    {
        /* Walk: collect up to NB_FF_CAP accepted nodes. */
        int cnt = 0;
        while (idx < nNodes && cnt < NB_FF_CAP)
        {
            /* Everything the visit needs is in one 32-byte record,
             * loaded at once (no load waits on another). */
            const struct NBFlatWalk* w = d_flatWalk + idx;
            const int   wx  = w->ix;
            const int   wy  = w->iy;
            const int   wz  = w->iz;
            const float tLo = w->tLo;
            const float tHi = w->tHi;
            const int   qn  = w->next;
            const int   qb  = w->body;
            const float fx = (float) (wx - pix);
            const float fy = (float) (wy - piy);
            const float fz = (float) (wz - piz);
            const float r2 = fx*fx + fy*fy + fz*fz;

            bool accept = (r2 >= tHi);
            if (fwOff | !(accept | (r2 < tLo)))
            {
                /* Too close to the opening radius to call (or the
                 * integer test is off): the FP64 test. */
                const struct NBFlatNode* q = d_flatNodes + idx;
                const double dx = q->x - px;
                const double dy = q->y - py;
                const double dz = q->z - pz;
                const double rSq = dx*dx + dy*dy + dz*dz;
                accept = (qb >= 0) | (rSq >= q->rc2);
            }
#ifdef NB_FW_SELFCHECK
            else
            {
                /* Developer check: the FP64 test must agree whenever the
                 * integer test decides (errorCode 5 if it ever does not). */
                const struct NBFlatNode* q = d_flatNodes + idx;
                const double dx = q->x - px;
                const double dy = q->y - py;
                const double dz = q->z - pz;
                const double rSq = dx*dx + dy*dy + dz*dz;
                if (accept != ((qb >= 0) | (rSq >= q->rc2)))
                    d_treeStatus->errorCode = 5;
            }
#endif

            if (accept)
            {
                /* The body itself contributes nothing (the CPU skips it;
                 * the union walk added an exact +0.0); seeing it is the
                 * tree-incest check. */
                if (qb != i)
                {
                    myList[cnt * NB_FF_BLOCK] = idx;
                    ++cnt;
                }
                else
                {
                    skipSelf = true;
                }
                if (qn <= idx)
                {
                    /* `next` must move forward; anything else would loop
                     * here for ever. */
                    d_treeStatus->errorCode = NB_ERR_WALK_ORDER;
                    d_treeStatus->assertionLine = NB_ERR_WALK_ORDER;
                    idx = nNodes;
                    break;
                }
                idx = qn;
            }
            else
            {
                idx += 2;       /* open: first child follows the cell's two slots */
            }
        }

        /* Evaluate, in list (= tree) order. Arithmetic: nbFtEvalList. */
        for (int e = 0; e < cnt; ++e)
        {
            const int n = myList[e * NB_FF_BLOCK];
            const struct NBFlatNode* q = d_flatNodes + n;
            const double nm_loc = q->mass;
            const double dx = q->x - px;
            const double dy = q->y - py;
            const double dz = q->z - pz;
            double rSq = dx*dx + dy*dy + dz*dz;
            const int qe = q->eps2idx;
            const bool isBody = (q->body >= 0);

            const double eps2 = isBody
                              ? d_eps2[qe * eps2Size + tp]
                              : eps2Min;
            rSq += eps2;
            const double r    = sqrt(rSq);
            const double phii = nm_loc / r;
            const double ai   = phii / rSq;

            ax += ai * dx;
            ay += ai * dy;
            az += ai * dz;

            /* pad0 is set for cells whose six moments are all non-NaN
             * (and only when useQuad): see nbCUDAFlatPackKernel. */
            if (q->pad0)
            {
                const double* qp = (const double*) (q + 1);
                const double q_xx = qp[0];
                const double q_xy = qp[1];
                const double q_xz = qp[2];
                const double q_yy = qp[3];
                const double q_yz = qp[4];
                const double q_zz = qp[5];
                {
                    const double dr5inv = 1.0 / (rSq * rSq * r);

                    const double qdx = q_xx*dx + q_xy*dy + q_xz*dz;
                    const double qdy = q_xy*dx + q_yy*dy + q_yz*dz;
                    const double qdz = q_xz*dx + q_yz*dy + q_zz*dz;

                    const double drQdr = qdx*dx + qdy*dy + qdz*dz;

                    const double phiQuad = 2.5 * (dr5inv * drQdr) / rSq;

                    ax += phiQuad * dx;
                    ay += phiQuad * dy;
                    az += phiQuad * dz;

                    ax -= dr5inv * qdx;
                    ay -= dr5inv * qdy;
                    az -= dr5inv * qdz;
                }
            }
        }
    }

    /* Writeback / leapfrog correction, as in nbCUDAForceTreeKernel. */
    {
        const double accX = d_accX[i];
        const double accY = d_accY[i];
        const double accZ = d_accZ[i];

        d_accX[i] = ax;
        d_accY[i] = ay;
        d_accZ[i] = az;

        if (branch == kFullKickBranch)
        {
            double vx = d_velX[i];
            double vy = d_velY[i];
            double vz = d_velZ[i];

            const double dtHalf = 0.5 * timestep;
            vx += dtHalf * (ax - accX);
            vy += dtHalf * (ay - accY);
            vz += dtHalf * (az - accZ);

            if (updateVel)
            {
                d_velX[i] = vx;
                d_velY[i] = vy;
                d_velZ[i] = vz;
            }
        }

        if (!skipSelf)
        {
            d_treeStatus->errorCode = 4;   /* tree incest */
        }
    }
}
#endif /* !NBODY_CUDA_DRIVER_API (device code) */

/* Which force walk to use: the flat per-body walk needs the Morton tree
 * build (it supplies the sorted-body ranges). NBODY_FORCE_WALK=union
 * keeps the union walk (developer switch). */
static int nbCUDAUseFlatWalk(void)
{
    static int cached = -1;
    if (cached < 0)
    {
        const char* e = getenv("NBODY_FORCE_WALK");
        cached = (e && strcmp(e, "union") == 0) ? 0 : 1;
    }
    return cached;
}

/* Whether this step's force walk will be the flat one: decided by
 * nbCUDALaunchCellPack (which the host calls for quadrupole runs), and
 * asked earlier by nbCUDALaunchSort to skip the d_sort copy. */
static int nbCUDAWillUseFlatWalk(const struct NBodyCUDABuffers* buffers)
{
    return nbCUDAUseFlatWalk() && buffers->useQuad && buffers->sortedIdxValid
        && buffers->d_sortedIdx && buffers->d_flatNodes && buffers->d_quadXX;
}

/* Build the depth-first node array from this step's tree. */
static NBodyStatus_int nbCUDALaunchFlatPack(struct NBodyCUDABuffers* buffers, int nNode, int useQuad)
{
    const int nbody = buffers->nbody;
    /* d_flatT (the node index scan) comes with the tree build. */
    const int block = NBODY_CUDA_BLOCK;
    const int grid  = (nNode + 1 + block - 1) / block;
    NB_LAUNCH(nbCUDAFlatPackKernel, grid, block,
              buffers->d_posX, buffers->d_posY, buffers->d_posZ,
              buffers->d_masses, buffers->d_critRadii,
              buffers->d_quadXX, buffers->d_quadXY, buffers->d_quadXZ,
              buffers->d_quadYY, buffers->d_quadYZ, buffers->d_quadZZ,
              (const int*) buffers->d_sortedIdx, (const int*) buffers->d_eps2idx,
              (const int*) buffers->d_flatLo, (const int*) buffers->d_flatHi,
              (const int*) buffers->d_flatP, (const int*) buffers->d_flatS,
              (const int*) buffers->d_flatPresent, (const int*) buffers->d_flatT,
              buffers->d_flatNodes, buffers->d_flatWalk, buffers->d_flatT + nbody + 1,
              buffers->d_treeStatus, nNode, nbody, useQuad);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
    {
        fprintf(stderr, NBODY_GPU_TAG " flatPack launch: %s\n", cudaGetErrorString(e));
        return NBODY_CUDA_ERROR;
    }
    buffers->flatValid = 1;
    return NBODY_CUDA_SUCCESS;
}

extern "C" NBodyStatus_int nbCUDALaunchForceTree(struct NBodyCUDABuffers* buffers,
                                                 int nbody,
                                                 int nNode,
                                                 double theta,
                                                 int useQuad,
                                                 int updateVel,
                                                 double timestep,
                                                 NBodyCUDAIntegrationPhase phase)
{
    /* `theta` is encoded into d_critRadii by the bounding-box / summary
     * pass, so the kernel itself never reads it. Accept it for API
     * symmetry with the OpenCL launcher. */
    (void) theta;

    if (!buffers || !buffers->d_treeStatus || !buffers->d_child ||
        !buffers->d_critRadii || !buffers->d_sort)
    {
        return NBODY_CUDA_ERROR;
    }
    if (nbody <= 0 || nbody != buffers->nbody) return NBODY_CUDA_ERROR;
    if (useQuad && !buffers->d_quadXX) return NBODY_CUDA_ERROR;
    if (!buffers->d_eps2) return NBODY_CUDA_ERROR;

    const int block = NBODY_CUDA_BLOCK;
    /* One body per thread (the kernel's grid-stride loop then runs once).
     * The old 2*numSMs grid left the GPU at low occupancy and made the
     * last pass over the bodies only partly full; per-body results don't
     * depend on the grid. Never go below the old size for tiny runs. */
    int       grid  = 2 * (buffers->numSMs > 0 ? buffers->numSMs : 1);
    {
        const int perBody = (nbody + block - 1) / block;
        if (perBody > grid) grid = perBody;
    }
    if (grid < 1) grid = 1;

    const double branch = (double) (int) phase;  /* preserves wire encoding */

    if (buffers->flatValid)
    {
        const int fgrid = (nbody + NB_FF_BLOCK - 1) / NB_FF_BLOCK;
        NB_LAUNCH(nbCUDAForceFlatKernel, fgrid, NB_FF_BLOCK,
                  buffers->d_posX, buffers->d_posY, buffers->d_posZ,
                  buffers->d_velX, buffers->d_velY, buffers->d_velZ,
                  buffers->d_accX, buffers->d_accY, buffers->d_accZ,
                  (const int*) buffers->d_sortedIdx, (const int*) buffers->d_eps2idx,
                  (const struct NBFlatNode*) buffers->d_flatNodes,
                  (const struct NBFlatWalk*) buffers->d_flatWalk,
                  (const int*) buffers->d_flatT,
                  buffers->d_treeStatus, nbody,
                  buffers->d_eps2, buffers->eps2Size, buffers->eps2Min,
                  timestep, useQuad, updateVel, branch);
        cudaError_t fe = cudaGetLastError();
        if (fe != cudaSuccess)
        {
            fprintf(stderr, NBODY_GPU_TAG " forceFlat launch: %s\n", cudaGetErrorString(fe));
            return NBODY_CUDA_ERROR;
        }
        return NBODY_CUDA_SUCCESS;
    }

    /* Per-thread interaction lists: the walk records up to ilistCap
     * accepted nodes per lane before the warp evaluates them. Bigger
     * means fuller lanes during evaluation (lists of different lengths
     * average out) at ilistCap * 4 bytes per launched thread. */
    static int ilistCap = 0;
    if (ilistCap == 0)
    {
        const char* e = getenv("NBODY_FT_ILIST_CAP");
        ilistCap = e ? atoi(e) : 512;
        if (ilistCap < 8) ilistCap = 8;
    }
    {
        const size_t need = (size_t) grid * block * (size_t) ilistCap;
        if (buffers->ilistInts < need)
        {
            if (buffers->d_ilist) cudaFree(buffers->d_ilist);
            buffers->d_ilist = NULL;
            buffers->ilistInts = 0;
            if (cudaMalloc((void**) &buffers->d_ilist, need * sizeof(int)) != cudaSuccess)
            {
                fprintf(stderr, NBODY_GPU_TAG " forceTree: interaction list alloc failed\n");
                return NBODY_CUDA_ERROR;
            }
            buffers->ilistInts = need;
        }
    }

    NB_LAUNCH(nbCUDAForceTreeKernel, grid, block, buffers->d_posX,
                                           buffers->d_posY,
                                           buffers->d_posZ,
                                           buffers->d_masses,
                                           buffers->d_velX,
                                           buffers->d_velY,
                                           buffers->d_velZ,
                                           buffers->d_accX,
                                           buffers->d_accY,
                                           buffers->d_accZ,
                                           buffers->d_sort,
                                           buffers->d_child,
                                           buffers->d_critRadii,
                                           buffers->d_cellPacked,
                                           buffers->d_eps2idx,
                                           buffers->d_treeStatus,
                                           nbody,
                                           nNode,
                                           buffers->d_eps2,
                                           buffers->eps2Size,
                                           buffers->eps2Min,
                                           timestep,
                                           useQuad,
                                           updateVel,
                                           branch,
                                           buffers->d_ilist, ilistCap);

    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
    {
        fprintf(stderr, NBODY_GPU_TAG " forceTree launch: %s\n", cudaGetErrorString(e));
        return NBODY_CUDA_ERROR;
    }
    return NBODY_CUDA_SUCCESS;
}

/* ----- Phase 5b: external Milky Way + LMC potential kernel -----
 *
 * Adds the contribution of the Milky Way's static external potential
 * (bulge + 1 or 2 disk components + halo) and an optionally-active
 * moving LMC point-mass to the per-body acceleration. Runs after the
 * tree-walk force kernel and before integration. Mirrors the
 * inline-potential block at nbody_kernels.cl:2199-2225 plus the
 * potential model functions at lines 267-560 of the same file.
 *
 * The kernel itself is small; the work lives in the __device__
 * helpers below, one per supported potential model. Helpers all
 * return a 3-vector acceleration (ax,ay,az) by reference.
 */

#define NBODY_CUDA_SQR(x) ((x) * (x))

/* Spherical (bulge) models.
 * Hernquist:  acc = -mass / (r * (a + r)^2) * pos
 * Plummer:    acc = -mass / (a^2 + r^2)^(3/2) * pos    */
#if !defined(NBODY_CUDA_DRIVER_API)  /* device code: excluded from MinGW host pass */
__device__ __forceinline__ void nbCUDAAccelHernquistSphere(
    double px, double py, double pz, double r,
    double mass, double scale,
    double* ax, double* ay, double* az)
{
    const double tmp = scale + r;
    const double c   = -mass / (r * (tmp * tmp));
    *ax += c * px;
    *ay += c * py;
    *az += c * pz;
}

__device__ __forceinline__ void nbCUDAAccelPlummerSphere(
    double px, double py, double pz, double r,
    double mass, double scale,
    double* ax, double* ay, double* az)
{
    const double tmp = sqrt(NBODY_CUDA_SQR(scale) + NBODY_CUDA_SQR(r));
    /* CPU computes mass / mw_pow(tmp, 3.0) where mw_pow is crlibm pow_rn.
     * crlibm's y=3 special case `x*(x*x)` only fires when x's low 32
     * mantissa bits are zero (the "yl == 0" check uses x's split, not
     * y's). For sqrt-derived tmp values the low bits are almost never
     * zero, so crlibm takes the general exp(3*log(x)) path producing a
     * correctly-rounded x^3. `tmp * tmp * tmp` does TWO multiplies and
     * is 1 ULP off the correctly-rounded result. Use vendored pow_rn
     * to bit-match CPU. */
    const double tmp3 = cuda_crlibm_pow_rn(tmp, 3.0);
    const double c   = -mass / tmp3;
    *ax += c * px;
    *ay += c * py;
    *az += c * pz;
}

/* Disk models.
 * Miyamoto-Nagai: closed-form 3D potential commonly used for the MW disk. */
__device__ __forceinline__ void nbCUDAAccelMiyamotoNagaiDisk(
    double px, double py, double pz,
    double mass, double a, double b,
    double* ax, double* ay, double* az)
{
    /* GCC with -O2 -fno-math-errno optimizes pow(x,2) -> x*x and
     * pow(x,0.5) -> sqrt(x). NVCC doesn't, so use x*x and sqrt
     * directly to actually match what CPU emits, not the textual
     * mw_pow calls. */
    const double zp  = sqrt(pz*pz + b*b);
    const double azp = a + zp;
    const double rp  = px*px + py*py + azp*azp;
    /* v72: combine vendored pow_rn with v71 BH gravity 2-div fix to
     * see if both fixes together close the gap (vs each in isolation
     * causing redistribution). */
    const double rth = cuda_crlibm_pow_rn(rp, 1.5);
    *ax += -mass * px / rth;
    *ay += -mass * py / rth;
    *az += -mass * pz * azp / (zp * rth);
}

/* Halo models.
 * Logarithmic: matches CPU's logHaloAccel formulation exactly:
 *   denom = d² + x² + y² + (z/q)²
 *   k     = -2 V² / denom
 *   ax    = k * x
 *   ay    = k * y
 *   az    = k * z / q²
 * Order matters for FP rounding — keep one denom for all three. */
__device__ __forceinline__ void nbCUDAAccelLogHalo(
    double px, double py, double pz,
    double vhalo, double scaleLength, double flattenZ,
    double* ax, double* ay, double* az)
{
    const double v0 = vhalo;
    const double q  = flattenZ;
    const double d  = scaleLength;
    /* CPU's mw_pow(x, 2.0) optimizes to x*x with -O2; use that. */
    const double zoq = pz / q;
    const double denom = d*d + px*px + py*py + zoq*zoq;
    const double k = -2.0 * v0 * v0 / denom;
    *ax += k * px;
    *ay += k * py;
    *az += k * pz / (q * q);
}

/* NFW halo (vhalo-parametrized). Mirrors CPU's nfwHaloAccel
 * (nbody_potential.c:675-684) operation order EXACTLY:
 *
 *   M = vhalo² * a / 0.2162165954
 *   ar = a + r
 *   c = (-M/r²) * (log(ar/a)/r - 1/ar)
 *
 * Earlier form `c = a*v²*(r - ar*log(...))/(0.2162... * r³ * ar)` is
 * algebraically equivalent but uses a different FP operation order.
 * That difference produces ~1 ULP per cell visit which compounds
 * chaotically in long-WU dwarf-disruption integrations, the same
 * pattern that affects NFWMass long-WU bin-flip divergence. */
__device__ __forceinline__ void nbCUDAAccelNFWHalo(
    double px, double py, double pz, double r,
    double vhalo, double scaleLength,
    double* ax, double* ay, double* az)
{
    const double a  = scaleLength;
    const double M  = NBODY_CUDA_SQR(vhalo) * a / 0.2162165954;
    const double ar = a + r;
    const double c  = (-M / (r * r)) * (cuda_crlibm_log_rn(ar / a) / r - 1.0 / ar);
    *ax += c * px;
    *ay += c * py;
    *az += c * pz;
}

/* NFWMass halo: NFW profile parametrized by enclosed mass instead of
 * vhalo. Mirrors CPU's NFWMHaloAccel (nbody_potential.c:622-632):
 *
 *   c = (-M / r²) * (log((a+r)/a)/r - 1/(a+r))
 *   acc = pos * c
 *
 * Operation order matches CPU's expression so per-step rounding
 * tracks crlibm log_rn → CUDA __device__ log to ~1 ULP.
 * Numerical note: the (log(ar/a)/r − 1/ar) cancellation loses
 * precision for very small r, but the upstream r-clamp in
 * nbExtAcceleration (r ≥ 2^−8) keeps us safely away from that
 * regime. The CPU has the same cancellation pattern. */
__device__ __forceinline__ void nbCUDAAccelNFWMassHalo(
    double px, double py, double pz, double r,
    double mass, double scaleLength,
    double* ax, double* ay, double* az)
{
    const double a  = scaleLength;
    const double M  = mass;
    const double ar = a + r;
    const double c  = (-M / (r * r)) * (cuda_crlibm_log_rn(ar / a) / r - 1.0 / ar);
    *ax += c * px;
    *ay += c * py;
    *az += c * pz;
}

/* Spherical NFW (Erkal variant). Mirrors CPU's
 * SphericalNFWerkalHaloAccel (nbody_potential.c:665-672) operation
 * order EXACTLY:
 *
 *   ar  = a + r
 *   tmp = M / (log(1 + 15.3) - 15.3/(1 + 15.3))   // c = 15.3 hard-coded
 *   c   = tmp * (r - ar*log(1 + r/a)) / (r³ * ar)
 *
 * The normalization constant `log(16.3) - 15.3/16.3` is computed
 * per call (rather than precomputed on host) so the FP rounding
 * matches CPU bit-for-bit — both call crlibm log_rn once, both
 * subtract the same way. */
__device__ __forceinline__ void nbCUDAAccelSphericalNFWerkalHalo(
    double px, double py, double pz, double r,
    double mass, double scaleLength,
    double* ax, double* ay, double* az)
{
    const double a   = scaleLength;
    const double M   = mass;
    const double ar  = a + r;
    const double tmp = M / (cuda_crlibm_log_rn(1.0 + 15.3) - (15.3 / (1.0 + 15.3)));
    const double c   = tmp * (r - (ar * cuda_crlibm_log_rn(1.0 + (r / a)))) / (r * r * r * ar);
    *ax += c * px;
    *ay += c * py;
    *az += c * pz;
}

/* Plummer LMC: same formula as Plummer bulge but with the LMC's
 * current position as the centre. Force on a body at `pos` from a
 * Plummer point-mass at `lmcPos`. */
__device__ __forceinline__ void nbCUDAAccelPlummerLMC(
    double px, double py, double pz,
    double lmcX, double lmcY, double lmcZ,
    double mass, double scale,
    double* ax, double* ay, double* az)
{
    const double dx   = lmcX - px;
    const double dy   = lmcY - py;
    const double dz   = lmcZ - pz;
    /* CPU plummerLmcAccel uses `mass / mw_pow(tmp, 3.0)`. The earlier
     * comment claimed crlibm's pow(x,3) takes a special-case
     * `x * (x * x)` path. Wrong: that path is gated on x's low-32
     * mantissa bits being zero (`yl = x_low; if (yl == 0)` in pow.c).
     * For sqrt-derived tmp the bits are almost never zero, so crlibm
     * uses the general exp(3*log(x)) path which is correctly-rounded
     * to a different value than `tmp * (tmp * tmp)` (1 ULP off, since
     * direct mul does two roundings). Use vendored pow_rn to match. */
    const double dist = sqrt(dx*dx + dy*dy + dz*dz);
    const double tmp  = sqrt(scale*scale + dist*dist);
    const double tmp3 = cuda_crlibm_pow_rn(tmp, 3.0);
    const double c    = mass / tmp3;
    *ax += dx * c;
    *ay += dy * c;
    *az += dz * c;
}

extern "C" __global__ void nbCUDAExternalPotentialKernel(
    const double* __restrict__ d_posX,
    const double* __restrict__ d_posY,
    const double* __restrict__ d_posZ,
    double* __restrict__ d_accX,
    double* __restrict__ d_accY,
    double* __restrict__ d_accZ,
    int    nbody,
    /* External potential params packed by host. */
    int    sphereType, double sphereMass, double sphereScale,
    int    diskType,   double diskMass,   double diskScaleLength, double diskScaleHeight,
    int    disk2Type,  double disk2Mass,  double disk2ScaleLength, double disk2ScaleHeight,
    int    haloType,   double haloVHalo,  double haloScaleLength,  double haloFlattenZ,
    double haloMass,   /* used by NFWMass halo only */
    /* LMC params. */
    int    lmcType,    double lmcMass,    double lmcScale,
    double lmcPosX,    double lmcPosY,    double lmcPosZ,
    int    skipLMC)
{
    const unsigned int inc = blockDim.x * gridDim.x;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
         (int) i < nbody;
         i += inc)
    {
        const double px = d_posX[i];
        const double py = d_posY[i];
        const double pz = d_posZ[i];
        /* Match CPU's nbExtAcceleration r-clamp (nbody_potential.c:680):
         *   real limit = mw_pow(2.0,-8.0);
         *   r = (|pos| <= limit) * limit + (|pos| > limit) * |pos|
         * which clamps r to >= 2^-8 for bodies near origin. The
         * earlier comment claimed to match this but the code wasn't
         * actually clamping — a v70 fix. Same branchless form as CPU
         * to bit-match. */
        const double absPos = sqrt(NBODY_CUDA_SQR(px) + NBODY_CUDA_SQR(py) + NBODY_CUDA_SQR(pz));
        const double limit  = 0.00390625;  /* 2^-8, exact in FP */
        const double r = (double)(absPos <= limit) * limit
                       + (double)(absPos >  limit) * absPos;

        double ax = 0.0, ay = 0.0, az = 0.0;

        /* IMPORTANT: order of accumulation matches CPU's
         * nbExtAcceleration EXACTLY: Disk → Disk2 → Halo → Bulge →
         * LMC. Reordering changes per-body force at ULP level which
         * compounds over 3418 steps and shifts BetaAvg/VelAvg
         * histogram bin assignments. */

        /* Primary disk. */
        switch (diskType)
        {
            case 1: /* Miyamoto-Nagai */
                nbCUDAAccelMiyamotoNagaiDisk(px, py, pz, diskMass,
                                              diskScaleLength, diskScaleHeight,
                                              &ax, &ay, &az);
                break;
            default: break;       /* other disk types: TODO */
        }

        /* Optional secondary disk. */
        if (disk2Type == 1)       /* Miyamoto-Nagai */
        {
            nbCUDAAccelMiyamotoNagaiDisk(px, py, pz, disk2Mass,
                                          disk2ScaleLength, disk2ScaleHeight,
                                          &ax, &ay, &az);
        }

        /* Halo. */
        switch (haloType)
        {
            case 1: /* Logarithmic */
                nbCUDAAccelLogHalo(px, py, pz, haloVHalo, haloScaleLength, haloFlattenZ,
                                    &ax, &ay, &az);
                break;
            case 2: /* NFW */
                nbCUDAAccelNFWHalo(px, py, pz, r, haloVHalo, haloScaleLength,
                                    &ax, &ay, &az);
                break;
            case 4: /* NFWMass — see NBodyCUDAHaloType / nbCUDAAccelNFWMassHalo */
                nbCUDAAccelNFWMassHalo(px, py, pz, r, haloMass, haloScaleLength,
                                        &ax, &ay, &az);
                break;
            case 5: /* SphericalNFWerkal — Erkal-variant spherical NFW */
                nbCUDAAccelSphericalNFWerkalHalo(px, py, pz, r, haloMass, haloScaleLength,
                                                  &ax, &ay, &az);
                break;
            default: break;       /* triaxial, AS, WE etc. — TODO */
        }

        /* Bulge (spherical) — added AFTER disk+halo to match CPU. */
        switch (sphereType)
        {
            case 1: /* Hernquist */
                nbCUDAAccelHernquistSphere(px, py, pz, r, sphereMass, sphereScale,
                                            &ax, &ay, &az);
                break;
            case 2: /* Plummer */
                nbCUDAAccelPlummerSphere(px, py, pz, r, sphereMass, sphereScale,
                                          &ax, &ay, &az);
                break;
            default: break;
        }

        /* LMC moving point-mass (last per CPU order).
         * Skipped on the FULL_KICK intermediate-correction step to
         * match the OpenCL `if (branch != -125.0)` guard. lmcScale2
         * is unused by the Plummer formula; threaded through for
         * future Hernquist-cutoff variants. */
        if (!skipLMC)
        {
            switch (lmcType)
            {
                case 1: /* Plummer */
                    nbCUDAAccelPlummerLMC(px, py, pz,
                                          lmcPosX, lmcPosY, lmcPosZ,
                                          lmcMass, lmcScale,
                                          &ax, &ay, &az);
                    break;
                default: break;   /* Hernquist / cutoff variants TODO */
            }
        }

        d_accX[i] += ax;
        d_accY[i] += ay;
        d_accZ[i] += az;
    }
}
#endif /* !NBODY_CUDA_DRIVER_API (device code) */

extern "C" NBodyStatus_int nbCUDALaunchExternalPotential(
    struct NBodyCUDABuffers* buffers,
    int nbody,
    const NBodyCUDAExternalPotential* pot,
    NBodyCUDALMCType lmcType,
    double lmcMass,
    double lmcScale,
    double lmcScale2,
    double lmcPosX,
    double lmcPosY,
    double lmcPosZ,
    int skipLMC)
{
    if (!buffers || nbody != buffers->nbody) return NBODY_CUDA_ERROR;
    (void) lmcScale2;  /* reserved for Hernquist-cutoff LMC, not yet implemented */

    /* Default: no external potential, kernel is a no-op. */
    NBodyCUDAExternalPotential zero;
    if (!pot) { memset(&zero, 0, sizeof(zero)); pot = &zero; }

    const int block = NBODY_CUDA_BLOCK;
    const int grid  = (nbody + block - 1) / block;

    NB_LAUNCH(nbCUDAExternalPotentialKernel, grid, block, 
        buffers->d_posX, buffers->d_posY, buffers->d_posZ,
        buffers->d_accX, buffers->d_accY, buffers->d_accZ,
        nbody,
        pot->sphereType, pot->sphereMass, pot->sphereScale,
        pot->diskType,   pot->diskMass,   pot->diskScaleLength, pot->diskScaleHeight,
        pot->disk2Type,  pot->disk2Mass,  pot->disk2ScaleLength, pot->disk2ScaleHeight,
        pot->haloType,   pot->haloVHalo,  pot->haloScaleLength,  pot->haloFlattenZ,
        pot->haloMass,

        (int) lmcType, lmcMass, lmcScale,
        lmcPosX, lmcPosY, lmcPosZ,
        skipLMC);

    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
    {
        fprintf(stderr, NBODY_GPU_TAG " externalPotential launch: %s\n", cudaGetErrorString(e));
        return NBODY_CUDA_ERROR;
    }
    return NBODY_CUDA_SUCCESS;
}

#undef NBODY_CUDA_SQR

/* ----- Phase 2: leapfrog integration kernel ----- */

/* Branch selector constants (kFullKickBranch / kSecondHalfBranch) are
 * defined just before the Phase 5 force-tree kernel above so both
 * kernels can share them. Match the OpenCL kernel's magic-number
 * encoding (kernels/nbody_kernels.cl:2369-2422). */

/* Leapfrog integration kernel. One body per thread, strided by
 * gridDim.x*blockDim.x so the same kernel works for nbody >> launched
 * threads if a future caller wants to cap occupancy. Mirrors
 * nbody_kernels.cl:2366-2428 line-for-line in arithmetic. */
#if !defined(NBODY_CUDA_DRIVER_API)  /* device code: excluded from MinGW host pass */
extern "C" __global__ void nbCUDAIntegrationKernel(double* __restrict__ d_posX,
                                        double* __restrict__ d_posY,
                                        double* __restrict__ d_posZ,
                                        double* __restrict__ d_velX,
                                        double* __restrict__ d_velY,
                                        double* __restrict__ d_velZ,
                                        const double* __restrict__ d_accX,
                                        const double* __restrict__ d_accY,
                                        const double* __restrict__ d_accZ,
                                        const int    nbody,
                                        const double timestep,
                                        const double branch,
                                        const double lmcAccX,
                                        const double lmcAccY,
                                        const double lmcAccZ)
{
    const unsigned int inc = blockDim.x * gridDim.x;

    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
         (int) i < nbody;
         i += inc)
    {
        double px = d_posX[i];
        double py = d_posY[i];
        double pz = d_posZ[i];

        double ax = d_accX[i];
        double ay = d_accY[i];
        double az = d_accZ[i];

        /* LMC frame-acceleration adjustment: the first half-step in the
         * KDK pair adds it; the FULL_KICK case (interior re-kick) does not. */
        if (branch != kFullKickBranch)
        {
            ax += lmcAccX;
            ay += lmcAccY;
            az += lmcAccZ;
        }

        double vx = d_velX[i];
        double vy = d_velY[i];
        double vz = d_velZ[i];

        const double dvx = (0.5 * timestep) * ax;
        const double dvy = (0.5 * timestep) * ay;
        const double dvz = (0.5 * timestep) * az;

        vx += dvx;
        vy += dvy;
        vz += dvz;

        /* Separate ops to bit-match CPU's bodyAdvancePos:
         *   dr = mw_mulvs(Vel(p), dt);  mw_incaddv(Pos(p), dr);
         * which is `px += timestep * vx` (mulsd + addsd). */
        px += timestep * vx;
        py += timestep * vy;
        pz += timestep * vz;

        if (branch == kFullKickBranch)
        {
            vx += dvx;
            vy += dvy;
            vz += dvz;
        }

        if (branch == kFullKickBranch || branch != kSecondHalfBranch)
        {
            d_posX[i] = px;
            d_posY[i] = py;
            d_posZ[i] = pz;
        }

        d_velX[i] = vx;
        d_velY[i] = vy;
        d_velZ[i] = vz;
    }
}
#endif /* !NBODY_CUDA_DRIVER_API (device code) */

extern "C" NBodyStatus_int nbCUDALaunchIntegration(struct NBodyCUDABuffers* buffers,
                                                   double timestep,
                                                   int nbody,
                                                   NBodyCUDAIntegrationPhase phase,
                                                   double lmcAccX,
                                                   double lmcAccY,
                                                   double lmcAccZ)
{
    if (!buffers || nbody != buffers->nbody || nbody <= 0)
    {
        return NBODY_CUDA_ERROR;
    }

    const int block = NBODY_CUDA_BLOCK;
    const int grid  = (nbody + block - 1) / block;
    const double branch = (double) (int) phase;  /* preserves the magic encoding */

    NB_LAUNCH(nbCUDAIntegrationKernel, grid, block, buffers->d_posX,
                                             buffers->d_posY,
                                             buffers->d_posZ,
                                             buffers->d_velX,
                                             buffers->d_velY,
                                             buffers->d_velZ,
                                             buffers->d_accX,
                                             buffers->d_accY,
                                             buffers->d_accZ,
                                             nbody,
                                             timestep,
                                             branch,
                                             lmcAccX,
                                             lmcAccY,
                                             lmcAccZ);

    /* Catch launch-time errors (bad config, OOM, etc.). */
    cudaError_t launchErr = cudaGetLastError();
    if (launchErr != cudaSuccess)
    {
        fprintf(stderr, NBODY_GPU_TAG " integration kernel launch failed: %s\n",
                cudaGetErrorString(launchErr));
        return NBODY_CUDA_ERROR;
    }

    /* Synchronous semantics: callers expect the device pos/vel to be
     * coherent on return. Asynchronous launch + later sync is a Phase 6
     * optimization. */
    return NBODY_CUDA_SUCCESS;
}

#endif /* NBODY_CUDA */
