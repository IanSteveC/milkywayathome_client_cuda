#!/usr/bin/env python3
"""Fail if AMD device code contains a long jump through a function's return address.

Background: the AMDGPU backend (seen with ROCm 7.2.1) relaxes a branch that is
out of short-branch range (about +-131 KB) into

    s_getpc_b64 s[N:N+1] ; s_add_u32 ; s_addc_u32 ; s_setpc_b64 s[N:N+1]

In a kernel the scratch pair is free. In an out-of-line device function it can
pick s[30:31], which holds that function's return address, and it never
restores it. A lane that takes such a jump "returns" into the function's own
body and the kernel never finishes. This hit nbp1::get_density on
gfx1100-gfx1103 in the 1.97 release (phase 1 hung for Plummer dwarfs).

The check cannot be replaced by a run on one card: the code is laid out
differently per target, so every target in the build has to be inspected.

usage: check_hip_longjump.py [--rocm DIR] FILE
  FILE  a HIP code object bundle (hipcc --genco output), or an ELF executable
        or shared object with a .hip_fatbin section (normal hipcc build)
exit:   0 clean, 1 faulty long jump found, 2 could not inspect
"""
import argparse
import concurrent.futures
import os
import re
import struct
import subprocess
import sys
import tempfile

MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
RET_REG = "s[30:31]"          # AMDGPU return-address register pair
BRANCH_RANGE = 131072          # short-branch reach in bytes (16-bit word offset)
WINDOW = 6                     # getpc .. setpc distance (gfx12 inserts waits/sext)


def fatbin_bytes(path, readelf):
    """Return the bundle bytes: the file itself, or its .hip_fatbin section."""
    data = open(path, "rb").read()
    if data.startswith(MAGIC):
        return data
    if not data.startswith(b"\x7fELF"):
        sys.exit(f"check_hip_longjump: {path}: neither a code object bundle nor an ELF file")
    out = subprocess.run([readelf, "-S", "--wide", path], capture_output=True, text=True).stdout
    for line in out.splitlines():
        m = re.search(r"\]\s+\.hip_fatbin\s+\S+\s+[0-9a-f]+\s+([0-9a-f]+)\s+([0-9a-f]+)", line)
        if m:
            off, size = int(m.group(1), 16), int(m.group(2), 16)
            return data[off:off + size]
    print(f"check_hip_longjump: {path}: no .hip_fatbin section", file=sys.stderr)
    sys.exit(2)


def bundle_entries(blob):
    """Yield (triple, bytes) for every device entry of every bundle in blob."""
    pos = blob.find(MAGIC)
    while pos >= 0:
        base = pos
        (count,) = struct.unpack_from("<Q", blob, base + len(MAGIC))
        p = base + len(MAGIC) + 8
        end = base
        for _ in range(count):
            off, size, tlen = struct.unpack_from("<QQQ", blob, p)
            p += 24
            triple = blob[p:p + tlen].decode()
            p += tlen
            end = max(end, base + off + size)
            if "amdgcn" in triple and size:
                yield triple, blob[base + off:base + off + size]
        pos = blob.find(MAGIC, max(end, base + len(MAGIC)))


def inspect(triple, elf, objdump, readelf):
    """Return (triple, faulty, other, biggest) for one device ELF."""
    mcpu = triple.rsplit("-", 1)[-1]
    with tempfile.NamedTemporaryFile(suffix=".elf", delete=False) as f:
        f.write(elf)
        tmp = f.name
    try:
        syms = subprocess.run([readelf, "-s", "--wide", tmp], capture_output=True, text=True).stdout
        dis = subprocess.run([objdump, "-d", f"--mcpu={mcpu}", "--no-show-raw-insn", tmp],
                             capture_output=True, text=True)
    finally:
        os.unlink(tmp)
    if dis.returncode != 0 or not dis.stdout:
        return triple, None, None, None
    names, sizes = set(), {}
    for line in syms.splitlines():
        p = line.split()
        if len(p) >= 8 and p[1 - 1].rstrip(":").isdigit():
            names.add(p[7])
            if p[3] == "FUNC":
                sizes[p[7]] = int(p[2])
    kernels = {n[:-3] for n in names if n.endswith(".kd")}

    faulty, other = {}, {}
    cur, recent = None, []           # recent: (insn index, register) of getpc
    idx = 0
    for line in dis.stdout.splitlines():
        m = re.match(r"^[0-9a-f]+ <(.*)>:$", line)
        if m:
            cur, recent = m.group(1), []
            continue
        if cur is None or cur in kernels:
            continue
        idx += 1
        m = re.search(r"\bs_getpc_b64 (s\[\d+:\d+\])", line)
        if m:
            recent.append((idx, m.group(1)))
            continue
        m = re.search(r"\bs_setpc_b64 (s\[\d+:\d+\])", line)
        if m:
            reg = m.group(1)
            if any(r == reg and idx - i <= WINDOW for i, r in recent):
                bucket = faulty if reg == RET_REG else other
                bucket[cur] = bucket.get(cur, 0) + 1
            recent = [(i, r) for i, r in recent if idx - i <= WINDOW]
    biggest = max(((sz, n) for n, sz in sizes.items() if n not in kernels), default=(0, ""))
    return triple, faulty, other, biggest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rocm", default=os.environ.get("ROCM_PATH", "/opt/rocm"))
    ap.add_argument("file")
    a = ap.parse_args()
    objdump = os.path.join(a.rocm, "llvm/bin/llvm-objdump")
    readelf = os.path.join(a.rocm, "llvm/bin/llvm-readelf")
    for tool in (objdump, readelf):
        if not os.access(tool, os.X_OK):
            print(f"check_hip_longjump: missing {tool}", file=sys.stderr)
            return 2

    entries = list(bundle_entries(fatbin_bytes(a.file, readelf)))
    if not entries:
        print(f"check_hip_longjump: {a.file}: no AMD device code found", file=sys.stderr)
        return 2

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(entries))) as ex:
        results = list(ex.map(lambda e: inspect(e[0], e[1], objdump, readelf), entries))

    bad = failed = 0
    worst = (0, "", "")
    for triple, faulty, other, biggest in results:
        arch = triple.rsplit("-", 1)[-1]
        if faulty is None:
            print(f"[longjump] {arch}: could not disassemble", file=sys.stderr)
            failed += 1
            continue
        for fn, n in sorted(faulty.items()):
            print(f"[longjump] {arch}: FAULTY  {fn}: {n} long jump(s) through the return address {RET_REG}")
            bad += 1
        for fn, n in sorted(other.items()):
            print(f"[longjump] {arch}: note    {fn}: {n} long jump(s) through a scratch register")
        if biggest[0] > worst[0]:
            worst = (biggest[0], biggest[1], arch)
    if failed:
        return 2
    margin = f"largest out-of-line function {worst[1]} = {worst[0]} bytes on {worst[2]} " \
             f"({100.0 * worst[0] / BRANCH_RANGE:.0f}% of the short-branch range)" if worst[0] else \
             "no out-of-line device functions"
    if bad:
        print(f"[longjump] FAILED: {bad} faulty function(s) across {len(results)} target(s). "
              "A lane that takes such a jump never returns. Inline the function into its kernel.")
        return 1
    print(f"[longjump] OK: {len(results)} target(s), no long jump through a return address; {margin}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
