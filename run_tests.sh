#!/bin/bash
# University of Florida
# Author: Bohdan Purtell
# Course: EEL4930, Intro to HPC / GPU Computing, Lab 1
# Module: "run_tests.sh"
# Runs every Lab 1 correctness case, Compute Sanitizer and timing; logs to [logs/].
#
# AI-ASSISTED: this test runner was written with an AI coding assistant to
# streamline running every required test case in one go. Verified by running
# it on a HiPerGator B200 node; output is in logs/.
#
# Run inside a GPU allocation after `module load cuda/13.0.2`.
set -u
cd "$(dirname "$0")"
mkdir -p logs

LARGE_N=${LARGE_N:-100000003}   # not a multiple of 256; ~400 MB per vector
status=0
exec > >(tee "logs/run_$(date +%Y%m%d_%H%M%S).log") 2>&1

echo "== Environment =="
date
hostname
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
nvcc --version | tail -2
echo

echo "== Correctness (256 threads/block) =="
for n in 1 255 256 257 1000 "$LARGE_N"; do
    ./vector_add "$n" 0 || status=1
    echo
done

echo "== Invalid input (expect usage error, exit 1) =="
./vector_add 0 0; echo "exit=$?"
echo

echo "== Compute Sanitizer (debug build) =="
compute-sanitizer --tool memcheck ./vector_add_debug 1000 0 || status=1
compute-sanitizer --tool memcheck ./vector_add_debug 257 0 || status=1
echo

echo "== Timing =="
./vector_add "$LARGE_N" 20 || status=1
echo
echo "overall status=$status"

exit "$status"
