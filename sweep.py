"""Run one process per case, pinned to one hardware thread per physical core."""
import argparse
import os
from pathlib import Path
import subprocess


def physical_cores():
    groups = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        siblings = (base / "topology/thread_siblings_list").read_text().strip()
        cache = (base / "cache/index3/shared_cpu_list").read_text().strip()
        groups.setdefault(cache, {}).setdefault(siblings, cpu)
    return [list(group.values()) for group in groups.values()]


def environment(count, compact=False):
    groups = physical_cores()
    # Balance across L3 caches, keeping adjacent row ranges on the same cache.
    cpus = [c for group in groups for c in group]
    if not compact:
        spread = [group[i] for i in range(max(map(len, groups)))
                  for group in groups if i < len(group)]
        cpus = [c for c in cpus if c in spread[:count]]
    if not 0 < count <= len(cpus):
        raise ValueError(f"cannot select {count} physical cores")
    places = ",".join(f"{{{c}}}" for c in cpus[:count])
    return dict(os.environ, OMP_NUM_THREADS=str(count), OMP_PLACES=places,
                OMP_PROC_BIND="close", OMP_DYNAMIC="false")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size")
    parser.add_argument("order")
    parser.add_argument("variants", nargs="+")
    parser.add_argument("--binary", default="build/cg", help="Kokkos executable to benchmark")
    parser.add_argument("--cores", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    for count in args.cores:
        for variant in args.variants:
            subprocess.run([args.binary, args.size, args.order, variant, str(args.repeats)],
                           env=environment(count, args.compact), check=True)
