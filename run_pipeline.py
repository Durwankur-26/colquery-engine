import os
import h5py
import numpy as np
import pandas as pd

from colquery.operators import verify_with_pandas
from colquery.radix_bitonic import run_unit3_demo
from colquery.external_sort import (
    generate_binary_dataset,
    njit_heapsort_idx,
    external_merge_sort_hdf5,
    plot_io_scaling,
)
from colquery.cost_model import collect_cost_benchmarks, fit_cost_models
from colquery.learned_index import train_learned_index


def main(run_spark: bool = False):
    os.makedirs("data", exist_ok=True)
    rng = np.random.default_rng(42)

    left_df = pd.DataFrame({
        "key": rng.integers(1, 500, size=2000),
        "val": rng.uniform(0.0, 100.0, size=2000),
    })
    right_df = pd.DataFrame({
        "key": np.arange(1, 500),
        "tag": rng.integers(0, 10, size=499),
    })
    u1 = verify_with_pandas(left_df, right_df)
    print("[Unit I] Operator Verification:", u1)

    u3 = run_unit3_demo()
    print("[Unit III] Radix + Bitonic:", u3)

    _ = njit_heapsort_idx(np.array([3, 1, 2], dtype=np.int64))

    bench_df = collect_cost_benchmarks()
    u2 = fit_cost_models(bench_df)
    print("[Unit II] Cost Model:", u2)

    raw_mm = "data/main_input.memmap"
    out_h5 = "data/main_sorted.h5"
    n_main = 250000
    generate_binary_dataset(raw_mm, n_rows=n_main, cardinality=100000, skew=1.2)
    u4 = external_merge_sort_hdf5(raw_mm, n_main, out_h5, buffer_mb=1.0)
    plot_p = plot_io_scaling(bench_df)
    print(f"[Unit IV] External Sort: {u4} | Plot={plot_p}")

    with h5py.File(out_h5, "r") as hf:
        arr = hf["sorted_records"][:]
    pd.DataFrame({"key": arr["key"], "val": arr["val"], "group": arr["group"]}).to_parquet("data/spark_input.parquet", index=False)

    if run_spark:
        from colquery.spark_bench import run_spark_sort_benchmark
        sp = run_spark_sort_benchmark("data/spark_input.parquet", "data/spark_sorted.parquet")
        print("[Unit V - PySpark]", sp)

    u5_dl = train_learned_index(out_h5)
    print("[Unit V - PyTorch Learned Index]", u5_dl)


if __name__ == "__main__":
    main(run_spark=False)