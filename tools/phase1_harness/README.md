# Phase-1 device integrand harness

Bit-compares the GPU port of the dwarf distribution-function integrand
(`nbody/include/nbody_cuda_phase1_integrand.h`, both the app's
nbCUDAPhase1FunDedupKernel and a per-thread reference kernel) against the same header compiled as host
C++ over crlibm, for every supported dwarf type pair (Plummer, NFW with and
without cutoff, Cored with and without cutoff, General Hernquist, Einasto
n>1 and n<1), both isDark values, ~3.2M nodes including 15% below 2h to
exercise the forward stencil branch. Every node carries its own energy, in
runs of 1..400 nodes per energy, the way the app batches the nodes of many
integrals into one launch. Expected result: 0 mismatches
(NaN-flagged nodes are the atan accurate-phase fallback and are recomputed
on the CPU in production).

Run after any change to the integrand header or to the CPU functions it
mirrors (nbody_dwarf_potential.c, nbody_math_funcs.c, nbody_mixeddwarf.c fun()).

```
B=build_cm197_cuda   # any configured CUDA build dir
INC="-I $B/include -I /home/ian/builds/boinc -I /home/ian/builds/boinc/api -I /home/ian/builds/boinc/lib -I popt/include -I lua/include -I milkyway/include -I dSFMT -I nbody/include -I crlibm -I $B/crlibm -I openpa/include"
gcc -O2 -std=gnu99 -DDOUBLEPREC=1 -DDSFMT_MEXP=19937 -fopenmp $INC -c tools/phase1_harness/gen_dwarfs.c -o /tmp/gen_dwarfs.o
# link with the app's own link line (see $B/nbody/CMakeFiles/milkyway_nbody.dir/link.txt), replacing main.c.o
c++ -pthread -fopenmp /tmp/gen_dwarfs.o $B/nbody/CMakeFiles/milkyway_nbody.dir/cmake_device_link.o -o /tmp/gen_dwarfs \
    -Wl,--start-group $B/lib/libnbody.a $B/lib/libnbody_lua.a $B/lib/libmilkyway_lua.a $B/lib/libnbody.a $B/lib/libmilkyway.a $B/lib/libpopt.a $B/lib/liblua51.a -lm \
    /usr/local/cuda-12.9/targets/x86_64-linux/lib/libcudart_static.a -ldl -lrt -lpthread $B/lib/libcrlibm.a -Wl,--end-group \
    /home/ian/builds/boinc/api/libboinc_api.a /home/ian/builds/boinc/lib/libboinc.a $B/lib/libdsfmt.a -lrt -lcudadevrt -lcudart_static
/usr/local/cuda-12.9/bin/nvcc -O2 -arch=sm_70 --fmad=false -Xptxas -dlcm=cv -std=c++17 -I nbody/include -I crlibm -I $B/crlibm -I milkyway/include -I $B/include -DDOUBLEPREC=1 \
    tools/phase1_harness/test_fun.cu -o /tmp/test_fun $B/lib/libcrlibm.a
cd /tmp && ./gen_dwarfs && ./test_fun 20000
```

HIP/AMD (no NVIDIA GPU needed; test_fun.cu maps the few runtime calls to
HIP under `__HIP__`). Same gen_dwarfs build, linked against a HIP build dir
(no cmake_device_link.o; replace the cudart libs with libamdhip64.so):

```
B=build_cm197_hip1200   # any configured HIP build dir
c++ -pthread -fopenmp /tmp/gen_dwarfs.o -o /tmp/gen_dwarfs \
    -Wl,--start-group $B/lib/libnbody.a $B/lib/libnbody_lua.a $B/lib/libmilkyway_lua.a $B/lib/libnbody.a $B/lib/libmilkyway.a $B/lib/libpopt.a $B/lib/liblua51.a -lm -lrt $B/lib/libcrlibm.a -Wl,--end-group \
    /opt/rocm/lib/libamdhip64.so /home/ian/builds/boinc/api/libboinc_api.a /home/ian/builds/boinc/lib/libboinc.a $B/lib/libdsfmt.a -lrt
/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1200 -ffp-contract=off -std=c++17 -I nbody/include -I crlibm -I $B/crlibm -I milkyway/include -I $B/include -DDOUBLEPREC=1 \
    tools/phase1_harness/test_fun.cu -o /tmp/test_fun -L$B/lib -lcrlibm
```

Validated 2026-10-14 at b5905f06: RX 9060 XT (gfx1200, ROCm 7.2) and Tesla V100 (sm_70,
CUDA 12.9), 3240000 nodes each, 0 mismatches.

Validated 2026-12-01 after the single-call-site / flatten change to the block kernel
(PR #1): RX 6800 XT (gfx1030, ROCm 7.2.1, hipcc -O3) and Tesla V100 (sm_70, CUDA 12.9),
3240000 nodes each, 0 mismatches.

Validated 2026-12-05 after the 15-evaluation kernel with per-node energies (PR #2,
nbCUDAPhase1FunDedupKernel): Radeon VII (gfx906, wave64, ROCm 7.2.1, hipcc -O3, 32 nodes per
block) and Tesla V100 (sm_70, CUDA 12.9, 16 nodes per block), 3240000 nodes each,
0 mismatches.

test_fun.cu carries its own copy of both kernels. The app kernel is sliced out of
nbody_cuda.cu: the "Block geometry of nbCUDAPhase1FunDedupKernel" comment with its defines,
and the kernel from the "Phase-1 integrand fun(ri, energy) on the GPU" comment to the
"Per-thread variant" comment; re-slice both whenever they change. The per-thread kernel
(nbCUDAPhase1FunKernel, here with a per-node energy) is a harness reference: the app
compiles its own copy only with -DNBODY_PHASE1_FUN_KERNEL, because its many call sites keep
nbp1::get_density alive as an out-of-line function.

The harness also stops with "dedup kernel launch failed" if the block does not fit the
card. That is how the NVIDIA limit shows up (65536 registers per block; see the geometry
comment), but note the harness is a single nvcc translation unit and the app links its
device code separately, so the register counts differ: check the app with
`cuobjdump -res-usage bin/milkyway_nbody`, or run it with --progress and look for
"phase-1 GPU calls" in the body-generation lines.

This harness runs on one card and cannot see layout-dependent compiler faults on other
targets. For those, `tools/check_hip_longjump.py <code object or HIP binary>` disassembles
every embedded AMD target and fails if an out-of-line device function contains a long jump
through its return address (the 1.97 phase-1 hang on gfx1100-gfx1103). build_hip.sh and
build_hip_win.sh run it on every build.
