import gc
import heapq
import os
import time
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from numba import njit


REC_DTYPE = np.dtype([
    ("key", np.int64),
    ("val", np.float64),
    ("group", np.int32),
])


def _close_memmap(mm):
    if hasattr(mm, "flush"):
        mm.flush()
    if hasattr(mm, "_mmap") and mm._mmap is not None:
        mm._mmap.close()
    del mm
    gc.collect()


def generate_binary_dataset(path: str, n_rows: int, cardinality: int = 100000, skew: float = 1.2, seed: int = 42) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rng = np.random.default_rng(seed)
    mm = np.memmap(path, dtype=REC_DTYPE, mode="w+", shape=(n_rows,))

    step = min(n_rows, 200000)
    for start in range(0, n_rows, step):
        end = min(start + step, n_rows)
        sz = end - start
        raw = rng.zipf(skew, size=sz) if skew > 1.0 else rng.integers(1, cardinality + 1, size=sz)
        mm["key"][start:end] = (raw % cardinality).astype(np.int64)
        mm["val"][start:end] = rng.uniform(0.0, 1000.0, size=sz)
        mm["group"][start:end] = rng.integers(0, 16, size=sz, dtype=np.int32)

    _close_memmap(mm)
    return path


@njit
def njit_heapsort_idx(keys: np.ndarray) -> np.ndarray:
    n = keys.shape[0]
    idx = np.arange(n, dtype=np.int64)
    for start in range(n // 2 - 1, -1, -1):
        root = start
        while True:
            child = 2 * root + 1
            if child >= n:
                break
            if child + 1 < n and keys[idx[child]] < keys[idx[child + 1]]:
                child += 1
            if keys[idx[root]] < keys[idx[child]]:
                tmp = idx[root]
                idx[root] = idx[child]
                idx[child] = tmp
                root = child
            else:
                break
    for end in range(n - 1, 0, -1):
        tmp = idx[end]
        idx[end] = idx[0]
        idx[0] = tmp
        root = 0
        while True:
            child = 2 * root + 1
            if child >= end:
                break
            if child + 1 < end and keys[idx[child]] < keys[idx[child + 1]]:
                child += 1
            if keys[idx[root]] < keys[idx[child]]:
                tmp = idx[root]
                idx[root] = idx[child]
                idx[child] = tmp
                root = child
            else:
                break
    return idx


def external_merge_sort_hdf5(
    in_memmap_path: str,
    n_rows: int,
    out_h5_path: str,
    buffer_mb: float = 4.0,
    work_dir: str = "data/runs",
) -> dict:
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out_h5_path), exist_ok=True)

    chunk_rows = max(1024, int((buffer_mb * 1024 * 1024) // REC_DTYPE.itemsize))
    t0 = time.perf_counter()

    src = np.memmap(in_memmap_path, dtype=REC_DTYPE, mode="r", shape=(n_rows,))
    run_paths = []
    run_lens = []

    for i, start in enumerate(range(0, n_rows, chunk_rows)):
        end = min(start + chunk_rows, n_rows)
        chunk = np.array(src[start:end], copy=True)
        order = njit_heapsort_idx(chunk["key"])
        sorted_chunk = chunk[order]

        r_path = os.path.join(work_dir, f"sorted_run_{i}.memmap")
        r_mm = np.memmap(r_path, dtype=REC_DTYPE, mode="w+", shape=sorted_chunk.shape)
        r_mm[:] = sorted_chunk[:]
        _close_memmap(r_mm)
        run_paths.append(r_path)
        run_lens.append(len(sorted_chunk))

    _close_memmap(src)

    run_mms = [np.memmap(p, dtype=REC_DTYPE, mode="r", shape=(ln,)) for p, ln in zip(run_paths, run_lens)]
    pos = [0] * len(run_mms)
    heap = []
    for r_i, mm in enumerate(run_mms):
        if run_lens[r_i] > 0:
            heapq.heappush(heap, (int(mm[0]["key"]), r_i))

    out_buf_sz = min(chunk_rows, 50000)
    out_buf = np.empty(out_buf_sz, dtype=REC_DTYPE)
    b_ptr = 0
    written = 0

    with h5py.File(out_h5_path, "w") as hf:
        ds = hf.create_dataset("sorted_records", shape=(n_rows,), dtype=REC_DTYPE, compression="gzip", chunks=True)
        while heap:
            _, r_i = heapq.heappop(heap)
            p = pos[r_i]
            out_buf[b_ptr] = run_mms[r_i][p]
            b_ptr += 1
            pos[r_i] = p + 1

            if pos[r_i] < run_lens[r_i]:
                heapq.heappush(heap, (int(run_mms[r_i][pos[r_i]]["key"]), r_i))

            if b_ptr == out_buf_sz:
                ds[written : written + b_ptr] = out_buf[:b_ptr]
                written += b_ptr
                b_ptr = 0

        if b_ptr > 0:
            ds[written : written + b_ptr] = out_buf[:b_ptr]
            written += b_ptr

    for mm in run_mms:
        _close_memmap(mm)
    for p in run_paths:
        if os.path.exists(p):
            os.remove(p)

    elapsed = time.perf_counter() - t0
    return {
        "n_rows": n_rows,
        "buffer_mb": buffer_mb,
        "n_runs": len(run_paths),
        "elapsed_sec": elapsed,
        "h5_path": out_h5_path,
    }


def plot_io_scaling(bench_df: pd.DataFrame, out_path: str = "plots/io_scaling.png") -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.lineplot(data=bench_df, x="n_rows", y="elapsed_sec", hue="buffer_mb", marker="o", ax=axes[0])
    axes[0].set_title("External Merge-Sort Scaling vs. Buffer Size")
    axes[0].set_xlabel("Rows")
    axes[0].set_ylabel("Execution Time (s)")

    sns.boxplot(data=bench_df, x="skew", y="elapsed_sec", hue="cardinality", ax=axes[1])
    axes[1].set_title("Execution Time by Key Skew & Cardinality")
    axes[1].set_xlabel("Zipf Skew Parameter")
    axes[1].set_ylabel("Execution Time (s)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path