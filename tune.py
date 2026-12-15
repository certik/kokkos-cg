"""Compare fixed Kokkos builds and an LFortran executable in rotating order."""
import argparse
import csv
import math
import os
import statistics
import subprocess
import sys
import time

from sweep import environment


def measure(binary, case, fortran, layout=None):
    side, order, variant = case["side"], case["order"], case["variant"]
    threads, repeats = int(case["threads"]), int(case["repeats"])
    if fortran:
        problem = order if side == "0" else f"{side}-{order}"
        args = [f"data/{problem}.bin"]
    else:
        args = ["mesh" if side == "0" else side, order]
    cmd = [binary, *args, variant, str(repeats)]
    if layout:
        cmd.append(layout)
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


def other_cpu_seconds():
    """Linux busy CPU time excluding the benchmark subprocesses."""
    import resource
    with open("/proc/stat") as stats:
        user, nice, system, _, _, irq, softirq, steal = map(int, stats.readline().split()[1:9])
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    busy = (user + nice + system + irq + softirq + steal) / os.sysconf("SC_CLK_TCK")
    return busy - children.ru_utime - children.ru_stime


def wait_for_idle():
    for _ in range(180):
        before = other_cpu_seconds()
        time.sleep(1)
        if other_cpu_seconds() - before < 0.85:
            return
    raise RuntimeError("host remained busy for three minutes")


def sweep(binaries, guard=False, max_other_cpus=1.0):
    names = list(binaries)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["order", "variant", "cores", *(name + "_ms" for name in names)])
    with open("results.csv") as reference:
        for i, case in enumerate(csv.DictReader(reference)):
            start = i % len(names)
            for attempt in range(10):
                if guard:
                    wait_for_idle()
                    begin = time.monotonic()
                    before = other_cpu_seconds()
                times = {name: measure(binaries[name], case, name.startswith("lfortran"),
                                       name.split("_")[-1] if name.startswith("lfortran_") else None)
                         for name in names[start:] + names[:start]}
                if not guard:
                    break
                other = (other_cpu_seconds() - before) / (time.monotonic() - begin)
                print(f"row {i+1}, attempt {attempt+1}: {other:.2f} other CPUs", file=sys.stderr)
                if other < max_other_cpus:
                    break
            else:
                raise RuntimeError(f"host busy for ten attempts at row {i+1}")
            writer.writerow([case["order"], case["variant"], case["threads"],
                             *(f"{times[name]:.3f}" for name in names)])
            sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layouts", action="store_true",
                        help="measure both CSR and SELL with the same Fortran binary")
    parser.add_argument("--baseline", help="same SELL source built with the previous LFortran")
    parser.add_argument("--tuned", help="additional GCC SELL executable with solver-specific tuning")
    parser.add_argument("--wide", help="additional wide-slice GCC SELL executable")
    parser.add_argument("--symmetric", action="store_true", help="include the tiled symmetric layout")
    parser.add_argument("--edges", action="store_true", help="include the flat symmetric edge layout")
    parser.add_argument("--guard", action="store_true",
                        help="on Linux, wait for idle and repeat entire rows with unrelated CPU load")
    parser.add_argument("--max-other-cpus", type=float, default=1.0,
                        help="reject guarded rows at this average background CPU load (default: 1)")
    parser.add_argument("original", nargs="?", help="original GCC executable")
    parser.add_argument("gcc_csr")
    parser.add_argument("gcc_sell")
    parser.add_argument("clang_sell", nargs="?", help="Clang SELL executable")
    parser.add_argument("lfortran")
    args = parser.parse_args()
    if not math.isfinite(args.max_other_cpus) or args.max_other_cpus <= 0:
        parser.error("--max-other-cpus must be finite and positive")
    if args.max_other_cpus != 1.0 and not args.guard:
        parser.error("--max-other-cpus requires --guard")
    if bool(args.original) != bool(args.clang_sell):
        parser.error("provide both original and clang_sell, or omit both")
    if args.baseline and not args.layouts:
        parser.error("--baseline requires --layouts")
    if args.symmetric and not args.layouts:
        parser.error("--symmetric requires --layouts")
    if args.edges and not args.layouts:
        parser.error("--edges requires --layouts")
    binaries = {name: getattr(args, name)
                for name in ("original", "gcc_csr", "gcc_sell", "tuned", "wide", "clang_sell", "lfortran")
                if getattr(args, name)}
    if args.layouts:
        binaries["lfortran_csr"] = binaries.pop("lfortran")
        if args.baseline:
            binaries["lfortran_baseline_sell"] = args.baseline
        binaries["lfortran_sell"] = args.lfortran
        if args.symmetric:
            binaries["lfortran_symmetric"] = args.lfortran
        if args.edges:
            binaries["lfortran_edges"] = args.lfortran
    sweep(binaries, args.guard, args.max_other_cpus)
