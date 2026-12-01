import numpy as np
from numba import guvectorize, int64


@guvectorize([(int64[:], int64[:])], "(n)->(n)", nopython=True)
def bitonic_sort_gu(arr, out):
    n = arr.shape[0]
    for i in range(n):
        out[i] = arr[i]
    k = 2
    while k <= n:
        j = k // 2
        while j > 0:
            for i in range(n):
                ixj = i ^ j
                if ixj > i:
                    if (i & k) == 0:
                        if out[i] > out[ixj]:
                            tmp = out[i]
                            out[i] = out[ixj]
                            out[ixj] = tmp
                    else:
                        if out[i] < out[ixj]:
                            tmp = out[i]
                            out[i] = out[ixj]
                            out[ixj] = tmp
            j //= 2
        k *= 2


def radix_partition(keys: np.ndarray, vals: np.ndarray, bits: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_u = np.asarray(keys, dtype=np.uint64)
    n_parts = 1 << bits
    mask = np.uint64(n_parts - 1)
    buckets = (k_u & mask).astype(np.int64)

    order = np.argsort(buckets, kind="stable")
    p_keys = np.take(keys, order)
    p_vals = np.take(vals, order)
    counts = np.bincount(buckets, minlength=n_parts)
    offsets = np.cumsum(np.concatenate(([0], counts[:-1])))
    return p_keys, p_vals, offsets


def simd_filter_take(keys: np.ndarray, vals: np.ndarray, low: int, high: int) -> tuple[np.ndarray, np.ndarray]:
    mask = (keys >= np.int64(low)) & (keys <= np.int64(high))
    idx = np.flatnonzero(mask)
    return np.take(keys, idx), np.take(vals, idx)


def run_unit3_demo(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 100000, size=(128, 64), dtype=np.int64)
    sorted_blocks = bitonic_sort_gu(blocks)
    is_sorted = bool(np.all(sorted_blocks[:, :-1] <= sorted_blocks[:, 1:]))

    keys = rng.integers(0, 50000, size=50000, dtype=np.int64)
    vals = rng.random(50000, dtype=np.float32)
    p_keys, p_vals, offsets = radix_partition(keys, vals, bits=4)
    f_keys, _ = simd_filter_take(p_keys, p_vals, 10000, 30000)

    return {
        "bitonic_blocks_sorted": is_sorted,
        "radix_partitions": int(len(offsets)),
        "filtered_rows": int(len(f_keys)),
    }