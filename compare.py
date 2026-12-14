"""Run the Fortran ports on the cases recorded in the Kokkos results."""
import csv
import statistics
import subprocess
import sys

from sweep import environment


def measure(compiler, threads, problem, variant, repeats):
    binary = {"gfortran": f"build/gnu/cg-{threads}", "flang": "build/flang/cg",
              "lfortran": "build/lf/cg"}[compiler]
    cmd = [binary, f"data/{problem}.bin", variant, str(repeats)]
    output = subprocess.check_output(cmd, env=environment(threads), text=True, timeout=180)
    fields = output.split()  # List-directed output may wrap across records.
    if len(fields) != repeats * 7:
        raise ValueError(f"unexpected output from {cmd}: {output}")
    samples = [fields[i:i+7] for i in range(0, len(fields), 7)]
    for n, nnz, it, seconds, rec, true, error in samples:
        if not (0 < float(seconds) and 0 <= float(rec) <= 1e-8 and
                0 <= float(true) <= 1e-8 and 0 <= float(error) <= 1e-3):
            raise ValueError(f"invalid measurement from {cmd}: {output}")
    return samples


compilers = ("gfortran", "flang", "lfortran")
for compiler in compilers:
    for variant in ("plain", "fused", "delta", "split", "jacobi", "hybrid"):
        sample, = measure(compiler, 4, "25-blocked", variant, 1)
        # Reduction order can move the tolerance crossing by an iteration.
        if sample[:2] != ["625", "5067"] or int(sample[2]) <= 0:
            raise ValueError(f"unexpected small solve: {compiler} {variant} {sample}")

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["order", "variant", "threads", "compiler", "repeats", "iterations_min",
                 "iterations_max", "median_time_s", "min_time_s", "max_true_res", "max_rel_err"])
with open("results.csv") as reference:
    for row in csv.DictReader(reference):
        order, variant = row["order"], row["variant"]
        threads, repeats = int(row["threads"]), int(row["repeats"])
        problem = order if row["side"] == "0" else f"{row['side']}-{order}"
        for compiler in compilers:
            samples = measure(compiler, threads, problem, variant, repeats)
            if any(s[:2] != [row["n"], row["nnz"]] for s in samples):
                raise ValueError(f"wrong problem: {problem}")
            iterations = [int(s[2]) for s in samples]
            times = [float(s[3]) for s in samples]
            writer.writerow([order, variant, threads, compiler, repeats, min(iterations),
                             max(iterations), statistics.median(times), min(times),
                             max(float(s[5]) for s in samples), max(float(s[6]) for s in samples)])
            sys.stdout.flush()
