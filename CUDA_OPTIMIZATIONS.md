# CUDA backend optimization log

Notes covering the optimizations made to the CUDA nbody backend on the
`cuda-port-optimization` branch. Maintained alongside the source — when
adding a new optimization that survives review, append a row here.

The two correctness invariants for every change:

1. **Bit-identical to the legacy CUDA buildTree path** on the three
   reference WUs (`WU_1020392708`, `WU_1020960249`, `WU_1021003732`)
   running `--use-cuda --nthreads 4`.
2. **Deterministic across runs** — three back-to-back runs of the long
   WU must produce the same bit-identical `search_likelihood`.

Anything that breaks either gets reverted, no exceptions.

## Reference baselines (V100, --use-cuda --nthreads 4)

| WU              | Legacy GPU      | Final Morton + opts |  Δ      |
|-----------------|-----------------|---------------------|---------|
| WU_1020392708   | ~198 s          | 189 s               |  -9 s   |
| WU_1020960249   | ~514 s          | 483 s               | -31 s   |
| WU_1021003732   | ~519 s          | 476 s               | -43 s (-8.3%) |

All return the same bit-identical `search_likelihood` as legacy:

- WU_1020392708: `-802.605484255098872`
- WU_1020960249: `-616.882830894192125`
- WU_1021003732: `-56.612484736922859`

3-run determinism verified on the long WU after every committed
optimization.

## Pre-Morton optimizations (already in repo before the Morton work)

| Commit      | Description                                                    |
|-------------|----------------------------------------------------------------|
| `d961a49f`  | opt #1 — raise CUDA checkpoint cadence 50 → 500 steps          |
| `e55a7478`  | opt #3 + #4 — NVCC `--restrict`, PTXAS spill/lmem warnings    |
| `2418776b`  | opt #7 — drop per-kernel `cudaDeviceSynchronize`               |
| `2b1abbc5`  | multi-GPU dispatch wrapper + broader SM_ARCHS in the fatbin    |
| `3bf07cd3`  | NFW (vhalo) op order fix + `SphericalNFWerkal` halo support    |
| `ac491cc4`  | Plummer `pow_rn(tmp, 3.0)` — closed CPU↔GPU divergence on long WUs |

## Morton path foundation (this session)

The legacy `atomicCAS`-based `nbCUDABuildTreeKernel` left cell-index
allocation order dependent on warp scheduling. Pinned host memory in
the per-step pipeline (`cudaMallocHost` anywhere) perturbed CUDA
scheduling and flipped downstream FP results.

Morton replaces buildTree with a deterministic Sort → level-by-level
fused-kernel approach. **Morton is the default tree builder.** The
legacy atomicCAS path can be re-selected for debugging via the env
var `NBODY_BUILDTREE_MORTON=0`. (Default flipped because BOINC has no
clean way to set env vars, and Morton is bit-identical + deterministic
+ faster on all reference WUs.)

| Commit      | What                                                            |
|-------------|-----------------------------------------------------------------|
| `bbe8e8cc`  | Initial 21-bit Morton tree-build path (compute + sort + per-level fused kernel + counter swap). Deterministic on short/medium but mismatched legacy on long. |
| `f7f71b31`  | **Morton v5** — 128-bit Morton (42 bits/axis) + MAXDEPTH-overflow that places `d_sortedIdx[e-1]` to match legacy's lossy overflow. Bit-identical to legacy on all 3 WUs. |
| `94afdd57`  | **Three opts at once**: CUB `DeviceRadixSort` + preallocated workspace (fixed thrust merge-sort non-determinism), CUDA-graph capture of the full Morton pipeline (~50 launches → 1), opt #8 elaborate (pinned host buffer + async D2H of bodies + cudaEvent sync for bestLikelihood eval overlap). |
| `71d379c2`  | Removed dead count/scan/emit Morton kernels from initial bring-up |

### Notes on the 128-bit "Morton" type

It's a 128-bit *integer* key, not 128-bit FP. The GPU has no FP128
support and doesn't need any here. Stored as
`struct Morton128 { uint64_t lo, hi; }` — two regular 64-bit ints
side by side. All operations decompose into pairs of 64-bit integer
ops with manual carry handling for shifts. Body positions remain FP64
throughout — the Morton code is just a spatial-quantization label.

### Notes on MAXDEPTH overflow

Legacy's `nbCUDABuildTreeKernel` exits its split loop via
`depth > NBODY_CUDA_MAXDEPTH` when two bodies still share an octant at
depth 26 (0-indexed = legacy's depth 27 by its 1-indexed convention).
After loop exit, `d_child[NSUB*n+j] = i` overwrites whatever body was
at that slot — net effect: one body retained, the other lost,
errorCode = 1 set.

Morton v5 replicates this exact behavior. At MAXDEPTH overflow in the
fused kernel:
```c
d_child[slot] = d_sortedIdx[e - 1];
d_treeStatus->errorCode = 1;
```
The heuristic "keep the highest-body_idx body in the octant range"
(matching legacy's stride-based thread arrival order) produced a
bit-identical match on the first try.

## forceTree memory-bound optimizations

Profile (V100, short WU, nsys): forceTree is **92.2 % of GPU time**
(117 s of 127 s GPU). Everything else combined is <8 %. All
optimization effort below targets forceTree's per-cell-visit memory
traffic and shared-memory layout.

| Commit      | Δ on long WU  | Description                                  |
|-------------|---------------|----------------------------------------------|
| `074f04d6`  | -1 s          | `__ldg()` for per-body initial pos read (stable within a forceTree launch; mutated only by Integration, which runs *after*). `__shfl_sync` register-broadcast replacing the per-warp shared-memory leader broadcast (4 stores + 128 reads + `__syncwarp` per cell visit → 5 shfls). |
| `b692c035`  | -5 s          | Pack the 6 separate `d_quad**` arrays into `d_quadPacked` (8 doubles/cell, slots 6..7 padded) so the 6 accept-case quad reads hit 1 cache line instead of 6. New post-QuadMoments pack kernel. |
| `d852f009`  | **-19 s**     | **Removed dead `__shared__` per-warp quad stacks + `rootQXX..ZZ` snapshots.** They were written on every cell-open path and at kernel start, but read nowhere — the accept path uses the visited node's own quad directly. Freed 9.7 KB shared mem; removed 6 volatile global loads per cell-open path. Biggest single perf win of the session. |
| `32927419`  | -3 s          | Pack `(posX, posY, posZ, mass)` per index into `d_posMassPacked` (4 doubles = 32 bytes / index). Leader read becomes 1 cache line instead of 4 separate loads from `d_pos*`/`d_masses`. |
| `48508625`  | -3 s          | **Mega-pack** — combine pos+mass + critRadii + quad into a single 128-byte / cell layout (`d_cellPacked`, 16 doubles / index). All ForceTree cell-data reads (leader's pos+mass, all-lane broadcast of critRadii, all-lane broadcast of 6 quad components on accept) hit the **same cache line** for cell n. |
| `3a40bd74`  | 0             | Cleanup — removed `d_posMassPacked` + `d_quadPacked` + their kernels/launchers/header decls + their old params from the forceTree signature. All superseded by `d_cellPacked`. -159 lines. |

### Final mega-pack layout per cell

```
d_cellPacked[n * 16 + 0..2]  = posX, posY, posZ
d_cellPacked[n * 16 + 3]     = mass
d_cellPacked[n * 16 + 4]     = critRadii (rc² after summarization; 0 for bodies)
d_cellPacked[n * 16 + 5..10] = quad XX, XY, XZ, YY, YZ, ZZ
d_cellPacked[n * 16 + 11..15] = padding (0)
```

Refreshed once per step by `nbCUDACellPackKernel` after `QuadMoments`.
Body slots zero out critRadii and quad so the same access path serves
both bodies and cells without a branch.

## Tried-and-reverted (documented for future readers)

| Idea | Why reverted |
|------|--------------|
| `__launch_bounds__(NBODY_CUDA_BLOCK, 4)` on forceTree | Drops regs 76→64 on V100 (50% occupancy), but **breaks bit-identity on long WU** (Δ 0.04). PTX op counts identical to baseline — the divergence is from ptxas SASS-level rescheduling of independent FP ops under different register pressure. Not fixable in source without hand-written PTX. |
| `__launch_bounds__(NBODY_CUDA_BLOCK, 3)` (same nominal occupancy as natural) | Bit-identical AND deterministic but consistently **8 s slower** on the long WU (516 s vs 508 s). Fewer regs forced more register-reuse copies despite no `LOCAL:0` spill. |
| `__ldg()` on per-cell `d_pos`/`d_masses` reads in forceTree | Breaks bit-identity (Δ 0.02 on long WU). Cell range of `d_pos`/`d_masses` IS mutated within a step by Summarization; the read-only cache can hold stale values across the cell-recycle boundary. |
| Removing the NaN-check on packed quad reads | Risky — kept the defensive check. |
| Grid 3× numSMs in forceTree (24 warps/SM vs 16) | Bit-identical but **0 s wall-time change** on long WU. The kernel isn't bottlenecked by warps-in-flight — single-walk serial deps cap perf at current warp count. |
| Software-managed L2 prefetch of next-sibling `d_cellPacked` line | Bit-identical but **+28 s on long WU** (-5.9 % regression). HW L2 prefetcher + Morton-order temporal locality already cover the next-sibling line; the extra `d_child` load + asm op consumed an LD/ST slot per leader iter with no payoff. |
| **FMA fusion** (`--fmad=true`) | Δ headline **3.87** on short WU. **Lyapunov-amplified**: 0.5 ULP per fused op × ~6.8e11 ops × exp(170) Lyapunov gain = O(1) divergence by end of run. Same root cause prevents per-lane walks (Δ 1.182 from `project_per_lane_walk_doesnt_help`). |
| **2-div → 1-div + 1-mul** in forceTree accept path | Δ headline **71.76** on short WU. *Wall time was -5.6 % real* (268 s vs 284 s under same MPS overhead) — confirming the perf hypothesis — but precision blowup is the same Lyapunov mechanism as FMA. |

## What's left (not pursued)

| Idea | Expected win | Why deferred |
|------|--------------|--------------|
| Top-of-tree caching in shared mem (root + 8 level-1 children) | ~1-2 s | Profile says only ~70 GB of cumulative bandwidth saved; high code complexity for the win. |
| Whole-step CUDA graph capture (everything, not just Morton) | <2 s | Per-step argument changes (LMC pos, branch flag, dt) make capture re-instantiation per step prohibitive; long-kernel launch overhead is already amortized. |
| Raise `NBODY_CUDA_MAXDEPTH` for higher BH precision | precision, not perf | Diverges from legacy by retaining the bodies legacy drops; invalidates the bit-identical invariant. Would also need lifting in forceTree's safety check and per-warp depth-stack size. |
| Algorithmic change (FMM, kd-tree, …) | unknown | Major rewrite; not a drop-in. |
| FP64 tensor-core path (sm_80+ A100/H100) | ~30 % on A100 only | BH walk math is scalar/vector (3-vector dots, 3×3 matvec) — doesn't naturally fit MMA m8n8k4 / m16n8k16 tile shapes. Direct-N²-with-MMA would be 8× more work × 2× faster per op = net slower. Hybrid BH + batched-cell MMA accumulation could work but is multi-week effort. |

## MAXDEPTH body-drop — long-WU divergence root cause (2026-06-10)

The GPU buildTree (legacy AND Morton, which replicated legacy) capped tree
depth at `NBODY_CUDA_MAXDEPTH = 26` and silently **discarded one body** when
two bodies still shared an octant at the cap (errorCode=1 — set on device,
never read by the host until now). The CPU tree (`nbLoadBody`,
nbody_tree.c) has no depth cap. One dropped body = the GPU simulating
39,999 bodies vs the CPU's 40,000 — a physics difference no FP matching
can close, which Lyapunov amplification then turns into O(0.1) likelihood
divergence and a failed validation.

Deep trees come from dense dwarf cores (long evolution time + heavy LMC),
which is why the divergence correlated with nStep: the "~50k-step tipping
point" observed in invalid-task statistics was P(tree exceeds depth 26),
not error accumulation. WU_1020960249 (49.6k steps, tree stays ≤ cap) was
already bit-identical; WU_1021003732 (50.5k steps, tree wants depth 28)
diverged by 0.109.

Fix: `NBODY_CUDA_MAXDEPTH` 26 → **41** — the hard ceiling of the 128-bit
Morton key (42 bits/axis; octant slice at `p = 123 − 3·depth` is valid for
depth ≤ 41). Cell size at depth 42 is ~1e-10 kpc, seven orders below the
softening length — unreachable in practice.

Verification (V100):
- Short WU: exact `-802.605484255098872`, maxDepth=25, 188 s — byte-identical
  tree for WUs that never hit the old cap (the fix is a no-op for them).
- Long WU GPU ×3 runs: `-56.503712855116632` deterministic, maxDepth=29, 475 s.
- Long WU CPU (16 threads, 2809 s): **all 8 metrics bit-identical to GPU**.
- Old GPU value `-56.612484736922859` was the dropped-body artifact.

Also added: `errorCode` in the end-of-run stderr diagnostic (`cumulative
maxDepth=N errorCode=M`, warns "bodies dropped!" on 1), and a
`--abort-nsteps=N` CLI flag (default 0 = off) replacing the interim
hardcoded 60k early-abort that predated this root-cause fix.

## HIP/AMD port (2026-06-10)

The same GPU backend now builds for AMD GPUs via `./build_hip.sh`
(→ `build_hip/bin/milkyway_nbody`). Single source: `nbody_cuda.cu`
compiles unchanged under hipcc; `nbody_hip_compat.h` maps the cuda*
host API to hip* and shims `cub::DeviceRadixSort` onto rocPRIM (which
has the decomposer support for the 128-bit Morton key that hipCUB
lacks). The CUDA build is untouched — all HIP code is behind
`__HIP__` / `NBODY_HIP` gates, and a CUDA regression run after the
port reproduced -802.605484255098872 exactly.

Port specifics:
- `-ffp-contract=off` is the hipcc analog of `--fmad=false` (verified
  at the ISA level: same source emits v_mul_f64+v_add_f64 vs
  v_fma_f64). Explicit fma() still emits IEEE v_fma_f64, matching
  CUDA's explicit-fma semantics.
- Warp-sync builtins are native in ROCm ≥ 6.2 but require 64-bit
  masks → `NBODY_WARP_FULLMASK` (same 32-bit literal under CUDA).
- wave32 (RDNA) only for now; wave64 (CDNA) devices are rejected at
  init. The per-lane walk's RESULTS are warp-width agnostic by
  design, but the masks/indexing need parameterizing first.
- **NBODY_SYNC_LOAD volatile loads** in the Summarization/QuadMoments
  first-scan paths are the AMD equivalent of `-Xptxas -dlcm=cv`
  (which has no HIP counterpart). Without them, the per-CU L0 can
  serve stale child data after the ready-flag is seen → 3-run
  scatter of O(10-100) on the short WU. With them: bit-identical and
  deterministic. CUDA expansion is a plain read (dlcm=cv already
  covers it there).
- Deployment: no static HIP runtime exists (unlike cudart_static) —
  the binary needs libamdhip64 + libhsa-runtime64 at runtime (bundle
  with $ORIGIN rpath for BOINC). libamd_comgr is NOT needed (kernels
  are precompiled).

Verified on RX 6800 XT (gfx1030): short WU -802.605484255098872
bit-identical to CPU/CUDA, 3-run deterministic; step-0 accelerations
bit-identical to V100 across all 40 000 bodies. Runtime ~600 s vs
V100's 188 s (~3.2×, consistent with the FP64-rate gap).

Follow-up (same day): 16-arch fat binary + dist packaging + wave64.
- Arch list = Einstein@home's eah_HierarchSearchGCT_hip set (15) plus
  gfx90a/CDNA2: gfx906 908 90a 1010 1012 1030 1031 1032 1034 1035
  1100 1101 1102 1103 1200 1201. Single fat binary (~30 MB).
- Wave64 (gfx906/908/90a) masks/indexing parameterized via
  NBODY_GPU_WARPSIZE. ROCm 7 gotcha: __AMDGCN_WAVEFRONT_SIZE__ was
  REMOVED — detect via the __GFX9__ family macro (wave64) instead;
  getting this wrong compiles wave64 constants into wave32 code and
  two warps share one DFS stack (observed: -4717 garbage). wave64
  arches are compile-verified only — no CDNA/Vega20 silicon here.
- build_hip.sh assembles build_hip/dist/: binary + libamdhip64 +
  libhsa-runtime64 + librocprofiler-register (+SONAME links) +
  README. Exe rpath = $ORIGIN so bundled libs win; falls back to a
  host ROCm. Verified: 16-arch dist binary reproduces the exact
  short-WU value on gfx1030 with the bundled libs loading.
- Do NOT inspect fat binaries in place with llvm-objdump
  --offloading: it EXTRACTS bundle entries to files next to the
  binary. Use a /tmp copy.

## Phase 1 (Lyapunov-blocked optimizations) — 2026-05-13

Tried, blocked by N-body chaos. Both are real per-op rounding-rewrites in the
force path. Both compound to O(1) divergence over 17 008 steps via Lyapunov
amplification factor of ~exp(170) ≈ 10⁷⁴. **Any** FP-semantics change in the
integrator/force loop hits this wall — including FMA, fewer-div forms, and
per-lane walks. Documented here so future readers don't re-test them.

The pattern is: small per-op rounding (≤ 1 ULP) × many ops (~7×10¹¹) × Lyapunov
gain (~exp(170)) = O(1) absolute Δ on individual metrics. The 1e-10 precision
target proposed during this phase is *itself* incompatible with the chaos —
any change stricter than ~10⁻³ relative is.

## Profiling

Measured 2026-05-13, V100 SXM2 16GB, short WU = WU_1020392708.

```
nsys profile --trace=cuda,nvtx ./milkyway_nbody ...
nsys stats --report cuda_gpu_kern_sum ...
```

| Kernel                      | GPU time | % of GPU |
|-----------------------------|---------:|---------:|
| `nbCUDAForceTreeKernel`     |  117.0 s |  92.2 %  |
| `nbCUDAQuadMomentsKernel`   |    4.7 s |   3.7 %  |
| `nbCUDASummarizationKernel` |    3.0 s |   2.4 %  |
| `nbCUDACellPackKernel`      |   0.95 s |   0.7 %  |
| `nbCUDAExternalPotentialKernel` |  0.62 s | 0.5 %  |
| `nbCUDABoundingBoxKernel`   |   0.30 s |   0.2 %  |
| `nbCUDAIntegrationKernel`   |   0.12 s |   0.1 %  |
| (everything else combined)  |  <0.1 s  |  ~0 %    |

forceTree per-launch: **6.88 ms** × 17,008 launches.

ForceTree resource usage on sm_70 after the cleanups:
- 67-73 registers / thread (down from 76 baseline)
- 3,340 bytes shared / block (down from 13,372 baseline)
- 0 bytes local memory spill

## Interaction-list force walk + phase-1 dedup (PR #2, 2026-12-05)

PR #2 (ahorek, merge `a483a26f`) plus follow-ups `34cf7621`. All of it is in
the single GPU source, so CUDA, Linux HIP and both Windows driver-API apps
get it. Results are unchanged: every run below gives the eight likelihood
lines of the CPU reference bit for bit.

What changed:
- **Force step**: bodies are processed in Morton order (`nbCUDASortCopyKernel`),
  one body per thread; the walk first collects an interaction list
  (`d_ilist`, 512 entries per body by default) and then evaluates it
  (`nbFtEvalList`), with an 8-lane child cache.
- **Body generation (phase 1)**: `nbCUDAPhase1FunDedupKernel` evaluates the 15
  distinct stencil probes per node instead of 29 terms, takes a per-node
  energy, and the host batches about 14 integrals per body into one launch.
- **CPU path**: linearised tree and AVX2 / AVX-512 / ASIMD group walks
  (`--simd=auto|none|avx2|avx512|asimd`), `--progress` output.

Follow-up fixes (`34cf7621`):
- NVIDIA limits a block to 65536 registers. The linked phase-1 kernel needs
  158 (sm_70) to 204 (sm_80..90) registers per thread, so the PR's 480-thread
  block failed to launch ("too many resources requested for launch") and
  phase 1 silently ran on the CPU. CUDA now uses 16 nodes per block (240
  threads), HIP keeps 32 (480); `NB_P1_NODES_PER_BLOCK` is shared by the
  kernel and both launch paths, and a failed launch prints a message.
- The `NBODY_PHASE1_FUN_KERNEL` guard is back, so `get_density` is not emitted
  out of line and `tools/check_hip_longjump.py` passes on gfx1100-1103.
- Runtime-API phase-1 copies: pinned + async on CUDA; zero-copy through
  `hipHostMalloc` buffers on Linux HIP (0.23 -> 0.14 ms per call on a
  Radeon VII).

Two things to check after touching a kernel's block size, because a lost
offload produces no error and no wrong result:
- `cuobjdump -res-usage` on the **linked** binary (the pre-link object shows
  94 registers for the phase-1 kernel, the linked one 158);
- `--progress` prints "phase-1 GPU calls N, avg X ms" only when the GPU is
  really used.

Task wall time, previous release app (`381df5f9`) -> this code, `--nthreads 4
--use-gpu`, GPU board power sampled at 1 Hz:

| GPU (app) | reported task, 2417 steps | real task, 10768 steps | 40k reference WU, 11211 steps | ms/step | energy per task (Wh) |
|---|---|---|---|---|---|
| RX 6800 XT, gfx1030 (Linux HIP) | 102.5 -> 21.8 s | 380.0 -> 84.4 s | 392.8 -> 84.4 s | 29-32 -> 5.3-6.4 | 3.63 / 15.02 / 15.09 -> 0.90 / 3.96 / 3.73 |
| RX 9060 XT, gfx1200 (Linux HIP) | 309.3 -> 48.1 s | 1251.0 -> 221.3 s | 1262.4 -> 214.1 s | 101-111 -> 15-19 | 4.06 / 17.19 / 17.19 -> 0.80 / 3.71 / 3.52 |
| Radeon VII, gfx906 wave64 (Linux HIP) | 100.7 -> 27.2 s | 368.1 -> 96.1 s | 394.5 -> 98.0 s | 28-31 -> 6.4-7.3 | 3.61 / 13.95 / 14.38 -> 1.05 / 3.94 / 3.78 |
| Tesla V100 (Linux CUDA) | 37.9 -> 20.3 s | 116.3 -> 62.7 s | 138.4 -> 70.1 s | 7.5-8.5 -> 3.6-4.1 | 1.30 / 4.73 / 5.21 -> 0.68 / 2.35 / 2.45 |
| RTX 3080 Ti (Windows CUDA) | 188.5 -> 39.3 s | 699.5 -> 163.8 s | 727.6 -> 167.1 s | 55-60 -> 11-14 | 6.58 / 25.89 / 26.55 -> 1.56 / 6.54 / 6.58 |

Force-phase board power rises on the AMD cards (RX 6800 XT 146-149 W ->
181-186 W, RX 9060 XT 49-50 W -> 62 W, Radeon VII 141 W -> 154-162 W) and on
the 3080 Ti (130-135 W -> 145-147 W); it falls slightly on the V100
(155-164 W -> 144-150 W). The V100 and Radeon VII rows were measured with the
two cards running at the same time on one host.

CPU path, reported task, 16 threads on a Xeon E5-2697A v4: 113.0 s before,
80.2 s with AVX2, 96.3 s with `--simd none`; identical results. AVX-512 was
first run later (next section).

Other checks on this code:
- Linux HIP release build: two multi-type softening tests and a `kill -9` in
  the middle of the force phase followed by a resume from the checkpoint, on
  RX 6800 XT and RX 9060 XT.
- Windows HIP: the 16-arch code object the exe embeds, driven by the same
  module-API host path built for Linux (`build_hip_driver.sh`), on RX 6800 XT
  and RX 9060 XT. The module-API path steps about 15% slower than the native
  Linux app on the RX 6800 XT (6.55 vs 5.60 ms/step; before this change the
  gap was about 3%, 31.2 vs 30.1 ms/step) and about 2.5% slower on the
  RX 9060 XT (16.94 vs 16.52 ms/step). Not investigated. The Windows HIP exe
  itself has not been run on a Windows machine with an AMD card.
- Windows CUDA release exe on the RTX 3080 Ti (the Windows row above).
- Linux CUDA release build (Ubuntu 20.04 container): run on the 3080 Ti
  under WSL2.
- aarch64 CPU-only build (ASIMD and `--simd none`) on a Jetson Orin Nano:
  both softening tests, the reported task and the 40k reference WU.
- Phase-1 harness (`tools/phase1_harness`): 3,240,000 nodes, 0 mismatches on
  the V100 (16-node blocks) and the Radeon VII (32-node blocks).

Build note: `build_cuda_win.sh` / `build_hip_win.sh` cache the cross-built
BOINC libraries in `BUILD_DIR/winlibs`. The cache is now tied to the BOINC
commit (`winlibs/BOINC_REV`): libraries from an older BOINC checkout than the
headers made a standalone run report "GPU device 0 (BOINC-assigned)".

## CPU walk without gathers, SSE4.1 kernel, Windows text parsing (PR #3, 2026-12-05)

PR #3 (ahorek, merge 2dc2317b) changes the CPU group walk only:
- The AVX2 and AVX-512 kernels fetched a leaf's softening values with a
  gather. Each group now copies the eps2 rows for its lanes into a small
  table once (`eps2Row[k][lane]`) and a leaf is one plain load. The ASIMD
  kernel uses the same table. With more than `NB_EPS2_ROWS_MAX` (16) particle
  types the scalar walk is used.
- AVX2: masked adds instead of blends. The accumulators start at +0.0 and can
  never become -0.0, so adding a masked +0.0 leaves the bits unchanged.
- New 2-lane SSE4.1 kernel (`nbody_grav_sse.c`, `--simd sse4`), written for
  cores with 128-bit vector units. `auto` does not select it: the order is
  still avx512, avx2, asimd, none.

Wall time, CPU path, all results identical to the references (reported 1.97
task / 2-type softening test B / 4-type softening test C):

| Machine, build | Variant | Before | PR #3 |
|---|---|---|---|
| Xeon E5-2697A v4, Linux, 16 threads | avx2 | 81.2 / 51.6 / 57.0 s | 79.8 / 51.4 / 56.8 s |
| | sse4 | - | 84.7 / 53.6 / 59.2 s |
| | none | - | 94.1 / 56.8 / 63.8 s |
| Ryzen 7 7800X3D, Windows exe, 16 threads | avx512 | 48.1 / 34.3 / 36.9 s | 48.1 / 34.4 / 36.9 s |
| | avx2 | 55.6 / 36.9 / 40.0 s | 56.1 / 36.9 / 40.0 s |
| | sse4 | - | 59.7 / 38.9 / 42.5 s |
| | none | - | 75.7 s (task only) |
| Ryzen 7 7800X3D, Linux build under WSL2 | avx512 | 40.4 s (task) | 39.8 s (task), 31.3 s (B) |
| Jetson Orin Nano, 6 threads, test B twice | asimd | 274.0, 274.6 s | 274.0, 273.4 s |

So the change is neutral within noise on these three CPUs. This is the first
time the AVX-512 kernel ran on hardware (`auto` selects it on the 7800X3D);
it matches the references before and after the PR. No machine with E-cores
was available, so the SSE4.1 kernel's intended case is unmeasured; on the two
x86 CPUs here it is 4-7% slower than AVX2.

### Windows: sscanf is not correctly rounded

The Windows runs of test C (manual body file, 4 particle types) gave
-96453.058127573 instead of -96453.058120782, with every SIMD variant, with
the release exe from before the PR, and on the GPU path as well. Tests
without a body file matched.

Cause: `sscanf("%lf")` in the Windows C runtime (msvcrt, also MinGW's own
`__mingw_sscanf`) converts decimal text through an extended-precision
intermediate and rounds twice. In `bodies_types_m2_m3.in` 2 of the 27000
numbers come out one ulp off, which is enough to change the result. `strtod`
and `strtof` in the same toolchain agree with glibc (1,500,000 random and
near-halfway strings, 0 differences; `sscanf` differed on 104,314 of them).

Fix: `mwSscanfStrtod` (`milkyway_util.c`), a small sscanf for the directives
the input readers use (white space, literals, `%lf`, `%d`, `%u`, `%s`) that
converts `%lf` with `strtod`. `mw_sscanf` is that function on Windows and
plain `sscanf` elsewhere, so Linux and aarch64 code is unchanged. It is used
by the histogram reader, the manual-bodies reader and the particle-data
header reader. Checked against glibc `sscanf` on every line of the histogram
and body files, whole and cut at random points, with all 20 format strings:
744,720 calls, same return value and same stored bytes every time.

With the fix the Windows exe matches the references on test C (avx512, avx2,
sse4, none and the GPU path on the RTX 3080 Ti), test B and the reported
task. Every Windows exe built before this commit has the fault for
workunits that load a body file.

## Build & test recipe

```bash
# Build (in build/ created by build_cuda.sh)
cd build && make -j8 milkyway_nbody

# Run (Morton tree is now the default)
./bin/milkyway_nbody \
    -f nbody_parameters.lua -h histogram.txt \
    --seed <seed> -np 12 -p <12 params> \
    --nthreads 4 --use-cuda

# Force legacy buildTree (debug only)
NBODY_BUILDTREE_MORTON=0 ./bin/milkyway_nbody ...

# 3-run determinism check
bash /tmp/morton_3run.sh WU_1021003732 milkyway_nbody.morton

# Profile (drops a .nsys-rep)
nsys profile --trace=cuda,nvtx -o /tmp/nsys_out ./milkyway_nbody ...
nsys stats --report cuda_gpu_kern_sum /tmp/nsys_out.nsys-rep
```

Diagnostic env vars:
- `NBODY_BUILDTREE_MORTON=0` — force legacy buildTree (Morton is default)
- `NBODY_CUDA_STEP_HEARTBEAT=N` — print steps-per-second every N steps
- `NBODY_BUILDTREE_MORTON_PROFILE=1` — per-phase timing for the first 5 Morton builds
- `NBODY_FORCE_ORDER`, `NBODY_FT_ILIST_CAP` — force-step body order and interaction-list size (PR #2)
- `NBODY_CPU_LINEAR_TREE`, `NBODY_CPU_SIMD` — CPU tree layout and SIMD variant (`--simd` is the CLI form)
- `NBODY_P1_CPU_BATCH`, `NBODY_P1_SPEC_*`, `NBODY_P1_PREDICT` — phase-1 batching, speculation and path prediction

None of these is needed in production; BOINC cannot set environment
variables, so anything a user must control has to be a command-line option.
