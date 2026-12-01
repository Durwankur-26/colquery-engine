import h5py
import numpy as np
import pandas as pd
import pytest

from colquery.operators import MemoryBudgetExceededError, ScanOp, ExternalSortOp, verify_with_pandas
from colquery.radix_bitonic import bitonic_sort_gu, radix_partition
from colquery.external_sort import generate_binary_dataset, external_merge_sort_hdf5
from colquery.learned_index import train_learned_index


def test_memory_budget_error():
    rows = [{"key": i} for i in range(20)]
    op = ExternalSortOp(ScanOp(rows), key_col="key", max_rows_in_mem=5, strict=True)
    with pytest.raises(MemoryBudgetExceededError):
        list(op)


def test_pandas_verification():
    left = pd.DataFrame({"key": [3, 1, 2, 1], "val": [80.0, 60.0, 10.0, 90.0]})
    right = pd.DataFrame({"key": [1, 2, 3], "tag": [10, 20, 30]})
    res = verify_with_pandas(left, right, min_val=50.0)
    assert res["exact_match"] is True


def test_bitonic_and_radix():
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 1000, size=(8, 32), dtype=np.int64)
    out = bitonic_sort_gu(arr)
    assert np.all(out[:, :-1] <= out[:, 1:])

    keys = rng.integers(0, 500, size=1000, dtype=np.int64)
    vals = rng.random(1000, dtype=np.float32)
    pk, _, offs = radix_partition(keys, vals, bits=3)
    assert len(pk) == 1000 and len(offs) == 8


def test_external_sort_and_learned_index(tmp_path):
    mm_p = str(tmp_path / "in.memmap")
    h5_p = str(tmp_path / "out.h5")
    generate_binary_dataset(mm_p, n_rows=20000, cardinality=5000, skew=1.2)
    res = external_merge_sort_hdf5(mm_p, 20000, h5_p, buffer_mb=0.1, work_dir=str(tmp_path / "runs"))
    assert res["n_runs"] > 1

    with h5py.File(h5_p, "r") as hf:
        keys = hf["sorted_records"]["key"][:]
    assert np.all(keys[:-1] <= keys[1:])

    li = train_learned_index(h5_p, epochs=5)
    assert li["indexed_rows"] == 20000