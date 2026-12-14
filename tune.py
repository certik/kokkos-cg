"""Compare fixed Kokkos builds and an LFortran executable in rotating order."""
import argparse
import csv
import math
import statistics
import subprocess
import sys

from sweep import environment


def measure(binary, case, fortran):
    side, order, variant = case["side"], case["order"], case["variant"]
    threads, repeats = int(case["threads"]), int(case["repeats"])
    if fortran:
        problem = order if side == "0" else f"{side}-{order}"
        args = [f"data/{problem}.bin"]
    else:
        args = ["mesh" if side == "0" else side, order]
    cmd = [binary, *args, variant, str(repeats)]
    output = subprocess.check_output(cmd, env=environment(threads), text=True, timeout=180)
    if fortran:
        fields = output.split()
        if len(fields) != 7 * repeats:
            raise ValueError(f"unexpected output from {cmd}: {output}")
        samples = [fields[i:i + 7] for i in range(0, len(fields), 7)]
    else:
        fields = output.strip().split(",")
        if len(fields) != 14 or fields[3:7] != [order, variant, str(threads), str(repeats)]:
            raise ValueError(f"unexpected output from {cmd}: {output}")
        samples = [fields[1:3] + fields[7:9] + fields[11:14]]
    for n, nnz, it, seconds, rec, true, error in samples:
        if not (n == case["n"] and nnz == case["nnz"] and int(it) > 0
                and math.isfinite(float(seconds)) and float(seconds) > 0
                and 0 <= float(rec) <= 1e-8 and 0 <= float(true) <= 1e-8
                and 0 <= float(error) <= 1e-3):
            raise ValueError(f"invalid measurement from {cmd}: {output}")
    return statistics.median(float(sample[3]) for sample in samples) * 1000


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    names = ["original", "gcc_csr", "gcc_sell", "clang_sell", "lfortran"]
    for name in names:
        parser.add_argument(name, help="path to executable")
    binaries = vars(parser.parse_args())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["order", "variant", "cores", *(name + "_ms" for name in names)])
    with open("results.csv") as reference:
        for i, case in enumerate(csv.DictReader(reference)):
            start = i % len(names)
            times = {name: measure(binaries[name], case, name == "lfortran")
                     for name in names[start:] + names[:start]}
            writer.writerow([case["order"], case["variant"], case["threads"],
                             *(f"{times[name]:.3f}" for name in names)])
            sys.stdout.flush()
