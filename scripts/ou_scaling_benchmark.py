#!/usr/bin/env python3
"""
Medium-Dimensional (d = 4, 8, 16, 32) OU Mixture Scaling Benchmark
==================================================================
Benchmarks finite-sample bias of the unconstrained variational Fokker-Planck
velocity estimator against exact analytical total entropy production and
high-precision float64 stratified Monte Carlo references (Table S4 and Fig. S3).
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.mlp_variational_benchmark import run_ou_scaling_benchmark

if __name__ == "__main__":
    run_ou_scaling_benchmark(seed=2028)
