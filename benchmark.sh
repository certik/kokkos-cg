#!/usr/bin/env bash
set -eu
OMP_NUM_THREADS=1 OMP_PROC_BIND=false build/cg --header
python sweep.py 384 blocked plain jacobi hybrid
python sweep.py 384 spatial plain jacobi
python sweep.py 384 shuffled jacobi
python sweep.py mesh grouped delta split plain fused jacobi
python sweep.py mesh rcm delta
python sweep.py mesh thermal plain
