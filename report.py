"""Join verified Fortran medians to the matching Kokkos reference cases."""
import csv
import math


def cases(filename, compiler=None):
    result = {}
    with open(filename) as f:
        for r in csv.DictReader(f):
            key = r["order"], r["variant"], int(r["threads"]), compiler or r["compiler"]
            if key in result:
                raise ValueError(f"duplicate case: {key}")
            if not 0 <= float(r["true_rel_res" if compiler else "max_true_res"]) <= 1e-8:
                raise ValueError(f"residual check failed: {key}")
            ms = 1000 * float(r["median_time_s"])
            if not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"invalid median: {key}")
            result[key] = ms
    return result


fast = cases("results.csv", "Kokkos")
baseline = cases("results-before-fast-math.csv", "Kokkos")
if fast.keys() != baseline.keys():
    raise ValueError(f"mismatched Kokkos cases: {fast.keys() ^ baseline.keys()}")
kokkos = {key: min(ms, baseline[key]) for key, ms in fast.items()}
timings = cases("fortran-results.csv")
compilers = ["gfortran", "flang", "lfortran"]
expected = {(order, variant, n, fc) for order, variant, n, _ in kokkos for fc in compilers}
if expected != timings.keys():
    raise ValueError(f"mismatched cases: {expected ^ timings.keys()}")

print("# CPU timings: median milliseconds per solve\n")
print("Five timed solves after one warmup. Lower is better. See [methodology](README.md#fortran).")
print("Kokkos best selects the lower GCC 16.2 median per core count, not the fastest individual solve.")
print("Its 1→16 ratio can therefore compare different builds. Both builds are shown below.")
print("GFortran uses partial auto-parallelization at 2–16 cores; its SpMV and reductions remain serial.")
for order, variant in dict.fromkeys((o, v) for o, v, _, _ in kokkos):
    print()
    print(f"## {order} / {variant}\n")
    print("| Implementation | 1 | 2 | 4 | 8 | 16 | 1→16 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    rows = [("**Kokkos best**", "Kokkos", kokkos),
            ("Kokkos default", "Kokkos", baseline),
            ("Kokkos `-ffast-math`", "Kokkos", fast)]
    for label, fc, data in rows + [(fc, fc, timings) for fc in compilers]:
        values = [data[order, variant, n, fc] for n in (1, 2, 4, 8, 16)]
        cells = " | ".join(f"{ms:.2f}" for ms in values)
        print(f"| {label} | {cells} | {values[0]/values[-1]:.2f}× |")
