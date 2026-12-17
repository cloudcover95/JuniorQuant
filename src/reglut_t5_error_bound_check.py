#!/usr/bin/env python3
"""Measured error bound for the t5 register-blocked LUT ("reglut") ternary kernel.

Source (read-only, R&D kernel-lab sandbox, 2026-12-17):
  rd/sandbox/src/kernels.c  k_tern_t5_reglut, rl_build, k_init (LUT5)
  rd/sandbox/src/bench.py   pack_t5, q_tern (absmean scale)
  rd/research/DESIGN_JEPA_TRITPACK_2026-12-17.md  H5 / lane bar
Origin: reimplemented from first principles by the Winsor & Quant Error lane.
No third-party code. RegLUT (arXiv 2612.08817, code MIT) is an idea only.

Kernel contract (from kernels.c):
  Y[b, m] = scale[m] * sum_k trit(W5[m, k]) * X[b, k]
  W row-major [M, K] packed t5: 5 trits/byte, least-significant base-3 digit
  first, digit = trit + 1 (0,1,2 -> -1,0,1); rb = ceil(K/5) bytes per row.
  Bytes >= 243 decode as trit 0 on every lane (k_init).
  rl_build: for activation row b and group j, T[b][j][v] = sum_i trit_i(v) *
  x[5j+i] (x = 0 past K), fp32, over all 256 byte values.
  Lookup: weight byte used directly as index; tiles of RL_TG = 128 groups;
  per tile the lookups are summed (fp32) and added to Y, Y zeroed on tile 0.
  Final pass: Y[b, m] *= scale[m] (fp32).

Reference: f64, same codes, same fp32-rounded X and scales, math.fsum.
Error metrics per case: max abs err, and max rel err = max|Y-R| / max|R|
(the sandbox's test_kernels.py definition). Pass bar: max rel err <= 1e-6
(lane standard). R&D reported <= 2.3e-7 for tern_t5_reglut.

Two paths:
  default    stdlib fp32 emulation of k_tern_t5_reglut. The output says the
             C kernel was NOT compared.
  --lib PATH load a locally built libkernels.so through ctypes and run the
             real C k_tern_t5_reglut on the same cases against the same f64
             reference and 1e-6 bar (fails loudly). Also reports C vs
             emulation agreement. Needs AVX-512 and OpenMP at build time.
Build the library outside this repo from the R&D sandbox copy (its build.sh):
  gcc -O3 -march=native -fopenmp -shared -fPIC -o libkernels.so src/kernels.c -lm
The .so and C sources are not committed here.

Ports named only (docstrings, never dialed): Home, OSai, FieldCore,
Flagstaff, JuniorLLM; bitnetd 127.0.0.1:8765, i2sd 127.0.0.1:8767.
No sockets, no network, binds nothing. Stdlib only (struct, math, random,
array, ctypes).
Flags: mint false, socket false, layer_one false, fetch false, ue5_launch false.

Usage: python3 src/reglut_t5_error_bound_check.py [--selftest] [--lib PATH] [--threads N]
Exit 0 = pass; nonzero with a loud message = bound violated or selftest failed.
"""
import array
import ctypes
import math
import random
import struct
import sys

THRESHOLD = 1e-6
RD_REPORTED = 2.3e-7
RL_TG = 128
SEEDS = (1, 7, 1645)


def f32(x):
    """Round a Python float to IEEE-754 binary32."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


# ---- t5 format ---------------------------------------------------------------
def build_lut5(flip=None):
    """LUT5 lanes 0..4 as in k_init. flip=(byte, lane) injects a regression."""
    lut = []
    for v in range(256):
        x = v
        row = []
        for _ in range(5):
            d = (x % 3) if v < 243 else 1
            x //= 3
            row.append(float(d - 1))
        lut.append(row)
    if flip is not None:
        v, i = flip
        lut[v][i] = -lut[v][i] if lut[v][i] != 0.0 else 1.0
    return lut


def pack_t5(rows, K):
    """bench.py pack_t5: pad missing tail digits with 1 (trit 0)."""
    n5 = (K + 4) // 5
    out = []
    for tr in rows:
        d = [1] * (n5 * 5)
        for k in range(K):
            d[k] = tr[k] + 1
        out.append(bytes(sum(d[5 * j + i] * 3 ** i for i in range(5))
                         for j in range(n5)))
    return out


def unpack_t5(packed_row, K, lut):
    rb = (K + 4) // 5
    out = []
    for j in range(rb):
        out.extend(int(t) for t in lut[packed_row[j]])
    return out[:K]


# ---- kernel under test (fp32 emulation of k_tern_t5_reglut) ------------------
def rl_build(xp, j, K, lut):
    xv = [0.0] * 5
    for i in range(5):
        k = 5 * j + i
        xv[i] = xp[k] if k < K else 0.0
    t = [0.0] * 256
    for v in range(256):
        l = lut[v]
        # C: l0*x0 + l1*x1 + l2*x2 + l3*x3 + l4*x4, left to right, fp32
        s = f32(l[0] * xv[0])
        for i in range(1, 5):
            s = f32(s + f32(l[i] * xv[i]))
        t[v] = s
    return t


def reglut(W, X, scale, M, K, B, lut=None, scale_mul=1.0):
    lut = lut if lut is not None else build_lut5()
    rb = (K + 4) // 5
    Y = [0.0] * (B * M)
    for j0 in range(0, rb, RL_TG):
        tg = min(j0 + RL_TG, rb) - j0
        for b in range(B):
            xp = X[b]
            Tall = [rl_build(xp, j0 + jj, K, lut) for jj in range(tg)]
            for m in range(M):
                wr = W[m]
                s = 0.0
                for jj in range(tg):
                    s = f32(s + Tall[jj][wr[j0 + jj]])
                idx = b * M + m
                Y[idx] = s if j0 == 0 else f32(Y[idx] + s)
    for bm in range(B * M):
        Y[bm] = f32(Y[bm] * f32(scale[bm % M] * scale_mul))
    return Y


# ---- f64 reference from the same codes --------------------------------------
def reference_f64(W, X, scale, M, K, B):
    lut = build_lut5()  # pristine decode: the reference never sees injections
    R = []
    trits = [unpack_t5(W[m], K, lut) for m in range(M)]
    for b in range(B):
        xb = [float(v) for v in X[b]]
        for m in range(M):
            t = trits[m]
            R.append(float(scale[m]) * math.fsum(t[k] * xb[k] for k in range(K)))
    return R


def measure(Y, R):
    errs = [abs(float(y) - r) for y, r in zip(Y, R)]
    mx = max(errs) if errs else 0.0
    denom = max((abs(r) for r in R), default=0.0)
    rel = mx / denom if denom > 0 else mx
    finite = all(math.isfinite(y) for y in Y)
    return mx, rel, finite


# ---- cases -------------------------------------------------------------------
def make_case(M, K, B, seed, kind="normal"):
    rng = random.Random(seed * 1000003 + M * 101 + K * 7 + B)
    if kind == "zero":
        rows = [[0] * K for _ in range(M)]
    elif kind == "plus":
        rows = [[1] * K for _ in range(M)]
    elif kind == "minus":
        rows = [[-1] * K for _ in range(M)]
    elif kind == "alt":
        rows = [[(1 if (k + m) % 2 == 0 else -1) for k in range(K)] for m in range(M)]
    else:
        Wf = [[rng.gauss(0, 1) for _ in range(K)] for _ in range(M)]
        rows = []
        scales = []
        for w in Wf:
            s = sum(abs(v) for v in w) / K  # absmean, bench.py q_tern
            s = s if s > 0 else 1.0
            rows.append([max(-1, min(1, int(math.floor(v / s + 0.5)) if v >= 0
                                    else -int(math.floor(-v / s + 0.5)))) for v in w])
            scales.append(f32(s))
    if kind != "normal":
        scales = [f32(sum(abs(rng.gauss(0, 1)) for _ in range(K)) / K) for _ in range(M)]
    if kind == "bigx":
        X = [[f32(rng.uniform(-1e3, 1e3)) for _ in range(K)] for _ in range(B)]
    elif kind == "tinyx":
        X = [[f32(rng.uniform(-1e-3, 1e-3)) for _ in range(K)] for _ in range(B)]
    else:
        X = [[f32(rng.gauss(0, 1)) for _ in range(K)] for _ in range(B)]
    return rows, pack_t5(rows, K), X, scales


SHAPES = [
    # (M, K, B, kind, note)
    (4, 1, 1, "normal", "K=1 odd, single trit"),
    (3, 4, 2, "normal", "K=4 < 5"),
    (5, 5, 1, "normal", "K=5 exact byte"),
    (7, 6, 3, "normal", "K=6 odd tail"),
    (8, 37, 3, "normal", "K=37 tail"),
    (6, 513, 2, "normal", "K=513 odd"),
    (4, 641, 1, "normal", "rb=129: 2 tiles, partial tail tile"),
    (3, 1285, 2, "normal", "rb=257: 3 tiles"),
    (4, 64, 1, "zero", "all-zero codes"),
    (4, 33, 2, "plus", "all +1, odd K"),
    (4, 33, 2, "minus", "all -1, odd K"),
    (5, 101, 4, "alt", "alternating +-1, odd K"),
    (4, 200, 2, "bigx", "large activations"),
    (4, 200, 2, "tinyx", "tiny activations"),
    (1, 7, 1, "normal", "M=B=1"),
    (9, 1100, 5, "normal", "B=5, 2 tiles"),
]


def run_cases(lut=None, scale_mul=1.0, verbose=True):
    worst_abs = 0.0
    worst_rel = 0.0
    failures = []
    n = 0
    for (M, K, B, kind, note) in SHAPES:
        for seed in SEEDS:
            rows, W, X, scales = make_case(M, K, B, seed, kind)
            Y = reglut(W, X, scales, M, K, B, lut=lut, scale_mul=scale_mul)
            R = reference_f64(W, X, scales, M, K, B)
            mx, rel, finite = measure(Y, R)
            n += 1
            worst_abs = max(worst_abs, mx)
            worst_rel = max(worst_rel, rel)
            ok = finite and rel <= THRESHOLD
            if not ok:
                failures.append((M, K, B, kind, seed, mx, rel))
            if verbose:
                print("case M=%d K=%d B=%d %-6s seed=%-4d max_abs=%.3e max_rel=%.3e %s  (%s)"
                      % (M, K, B, kind, seed, mx, rel, "ok" if ok else "FAIL", note))
    # invalid bytes >= 243 must decode as all-zero trits, as k_init does
    for seed in SEEDS:
        rng = random.Random(seed)
        M, K, B = 3, 23, 2
        W = [bytes(rng.randrange(243, 256) if (j + m) % 2 else rng.randrange(243)
                   for j in range((K + 4) // 5)) for m in range(M)]
        X = [[f32(rng.gauss(0, 1)) for _ in range(K)] for _ in range(B)]
        scales = [f32(0.5 + rng.random()) for _ in range(M)]
        Y = reglut(W, X, scales, M, K, B, lut=lut, scale_mul=scale_mul)
        R = reference_f64(W, X, scales, M, K, B)
        mx, rel, finite = measure(Y, R)
        n += 1
        ok = finite and rel <= THRESHOLD
        if not ok:
            failures.append((M, K, B, "invalid", seed, mx, rel))
        if verbose:
            print("case M=%d K=%d B=%d %-6s seed=%-4d max_abs=%.3e max_rel=%.3e %s  (bytes>=243 -> trit 0)"
                  % (M, K, B, "inval", seed, mx, rel, "ok" if ok else "FAIL"))
    return n, worst_abs, worst_rel, failures


# ---- optional real C kernel via ctypes ---------------------------------------
def load_clib(path):
    lib = ctypes.CDLL(path)
    f32p = ctypes.POINTER(ctypes.c_float)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    lib.k_tern_t5_reglut.argtypes = [u8p, f32p, f32p, f32p, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.k_tern_t5_reglut.restype = None
    if hasattr(lib, "k_init"):
        lib.k_init()
    return lib


def _ptr(a, t):
    return ctypes.cast(a.buffer_info()[0], ctypes.POINTER(t))


def c_reglut(lib, W, X, scale, M, K, B, threads=1):
    wa = array.array("B", b"".join(W))
    xa = array.array("f", [v for row in X for v in row])
    sa = array.array("f", list(scale))
    ya = array.array("f", [float("nan")] * (B * M))
    lib.k_tern_t5_reglut(_ptr(wa, ctypes.c_uint8), _ptr(xa, ctypes.c_float),
                         _ptr(ya, ctypes.c_float), _ptr(sa, ctypes.c_float),
                         M, K, B, threads)
    return list(ya)


def all_cases():
    """Yield (M, K, B, kind, seed, W, X, scales) for every seeded case."""
    for (M, K, B, kind, note) in SHAPES:
        for seed in SEEDS:
            rows, W, X, scales = make_case(M, K, B, seed, kind)
            yield M, K, B, kind, seed, W, X, scales
    for seed in SEEDS:
        rng = random.Random(seed)
        M, K, B = 3, 23, 2
        W = [bytes(rng.randrange(243, 256) if (j + m) % 2 else rng.randrange(243)
                   for j in range((K + 4) // 5)) for m in range(M)]
        X = [[f32(rng.gauss(0, 1)) for _ in range(K)] for _ in range(B)]
        scales = [f32(0.5 + rng.random()) for _ in range(M)]
        yield M, K, B, "inval", seed, W, X, scales


def check_c(path, threads=1, verbose=True):
    try:
        lib = load_clib(path)
    except (OSError, AttributeError) as e:
        print("!" * 70)
        print("REGLUT T5 C KERNEL NOT LOADED from %s: %s" % (path, e))
        print("!" * 70)
        return 1
    n = 0
    wc_abs = wc_rel = ce_abs = 0.0
    ident = 0
    fails = []
    for (M, K, B, kind, seed, W, X, scales) in all_cases():
        Yc = c_reglut(lib, W, X, scales, M, K, B, threads)
        Ye = reglut(W, X, scales, M, K, B)
        R = reference_f64(W, X, scales, M, K, B)
        ca, cr, fin = measure(Yc, R)
        da, dr, _ = measure(Yc, [float(v) for v in Ye])
        same = all(a == b for a, b in zip(Yc, Ye))
        ident += same
        n += 1
        wc_abs = max(wc_abs, ca)
        wc_rel = max(wc_rel, cr)
        ce_abs = max(ce_abs, da)
        ok = fin and cr <= THRESHOLD
        if not ok:
            fails.append((M, K, B, kind, seed, ca, cr))
        if verbose:
            print("C case M=%d K=%d B=%d %-6s seed=%-4d C_max_abs=%.3e C_max_rel=%.3e "
                  "C_vs_emu_abs=%.3e identical=%s %s"
                  % (M, K, B, kind, seed, ca, cr, da, same, "ok" if ok else "FAIL"))
    print("C summary lib=%s threads=%d cases=%d C_worst_max_abs=%.3e C_worst_max_rel=%.3e "
          "C_vs_emu_worst_abs=%.3e bit_identical=%d/%d threshold=%.0e rd_reported<=%.1e"
          % (path, threads, n, wc_abs, wc_rel, ce_abs, ident, n, THRESHOLD, RD_REPORTED))
    if fails:
        print("!" * 70)
        print("REGLUT T5 C KERNEL ERROR BOUND VIOLATED: %d case(s) above %.0e max rel err"
              % (len(fails), THRESHOLD))
        for f in fails:
            print("  FAIL M=%d K=%d B=%d %s seed=%d max_abs=%.3e max_rel=%.3e" % f)
        print("!" * 70)
        return 1
    print("PASS C k_tern_t5_reglut error bound: worst max rel err %.3e <= %.0e" % (wc_rel, THRESHOLD))
    return 0


def check(verbose=True):
    n, wa, wr, fails = run_cases(verbose=verbose)
    print("summary cases=%d worst_max_abs=%.3e worst_max_rel=%.3e threshold=%.0e rd_reported<=%.1e"
          % (n, wa, wr, THRESHOLD, RD_REPORTED))
    if fails:
        print("!" * 70)
        print("REGLUT T5 ERROR BOUND VIOLATED: %d case(s) above %.0e max rel err" % (len(fails), THRESHOLD))
        for f in fails:
            print("  FAIL M=%d K=%d B=%d %s seed=%d max_abs=%.3e max_rel=%.3e" % f)
        print("!" * 70)
        return 1
    print("PASS reglut t5 error bound: worst max rel err %.3e <= %.0e" % (wr, THRESHOLD))
    return 0


def selftest():
    fails = []

    def expect(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            fails.append(msg)

    lut = build_lut5()
    # LUT decode: least-significant digit first, digit = trit + 1
    expect(lut[0] == [-1.0] * 5, "LUT5[0] = all -1")
    expect(lut[121] == [0.0] * 5, "LUT5[121] = all 0 (121 = 11111 base 3)")
    expect(lut[242] == [1.0] * 5, "LUT5[242] = all +1")
    expect(lut[1 + 2 * 3 + 0 * 9 + 1 * 27 + 2 * 81] == [0.0, 1.0, -1.0, 0.0, 1.0],
           "LUT5 digit order least-significant first")
    expect(all(lut[v] == [0.0] * 5 for v in range(243, 256)), "bytes >= 243 -> trit 0")
    # pack round trip incl. odd K
    rows = [[1, 0, -1, 1, -1, 0, 1], [-1, -1, 0, 0, 1, 1, -1]]
    p = pack_t5(rows, 7)
    expect(all(unpack_t5(p[m], 7, lut) == rows[m] for m in range(2)), "t5 pack/unpack round trip K=7")
    expect(len(p[0]) == 2, "t5 row bytes = ceil(K/5)")

    rc = check(verbose=True)
    expect(rc == 0, "clean kernel within bound")

    # regression injections must be caught
    injections = [
        ("flipped LUT entry byte 200 lane 2", dict(lut=build_lut5(flip=(200, 2)))),
        ("flipped LUT entry byte 5 lane 0", dict(lut=build_lut5(flip=(5, 0)))),
        ("flipped LUT entry byte 121 lane 4 (0 -> 1)", dict(lut=build_lut5(flip=(121, 4)))),
        ("wrong scale x1.0001", dict(scale_mul=1.0001)),
        ("wrong scale x1.01", dict(scale_mul=1.01)),
    ]
    for name, kw in injections:
        n, wa, wr, fl = run_cases(verbose=False, **kw)
        caught = len(fl) > 0
        print("inject %-42s cases_failed=%d/%d worst_max_rel=%.3e -> %s"
              % (name, len(fl), n, wr, "CAUGHT" if caught else "MISSED"))
        expect(caught, "regression caught: " + name)

    print("selftest", "PASS" if not fails else "FAIL", "(%d failures)" % len(fails))
    return 1 if fails else 0


def _opt(argv, name, default=None):
    if name in argv:
        i = argv.index(name)
        if i + 1 >= len(argv):
            raise SystemExit("%s needs a value" % name)
        return argv[i + 1]
    for a in argv:
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def main(argv):
    lib = _opt(argv, "--lib")
    threads = int(_opt(argv, "--threads", "1"))
    if "--selftest" in argv:
        rc = selftest()
        if lib is not None:
            rc = max(rc, check_c(lib, threads))
        return rc
    if lib is not None:
        return check_c(lib, threads)
    rc = check(verbose=True)
    print("NOTE: emulation only; the C kernel was NOT compared (pass --lib PATH to a built libkernels.so)")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
