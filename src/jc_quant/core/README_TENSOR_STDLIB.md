# tensor stdlib migration (2026-12-30)
tensor_utils_stdlib.py replaces the float/tensor path of
tensor_utils.py against trit compute: junior_absmean trit
quantization, deterministic zero-pad (legacy injected random
noise to dodge SVD convergence faults — removed, JUNIOR_SVD=0),
stdlib only (legacy imported mlx/numpy/pandas/pyarrow), parquet
rejected as a data path. Candidate alongside the legacy module;
api_gateway still imports tensor_utils until Cloud flips it.
