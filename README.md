# ColQuery: Out-of-Core External Merge-Sort & Columnar Query Execution Engine

**Database Internals** — A Python-based columnar query execution engine featuring Volcano-style streaming operators, statistical cost modeling, Numba-accelerated radix/bitonic sorting, RAM-bounded external k-way merge-sort to HDF5, PySpark distributed sort benchmarking, and a PyTorch CDF learned index.

## Architecture & Syllabus Coverage

* **Unit I (`src/colquery/operators.py`):** Volcano iterator pipeline (`ScanOp`, `FilterOp`, `HashJoinOp`, `ExternalSortOp`) with `MemoryBudgetExceededError` guards and row-for-row Pandas verification.
* **Unit II (`src/colquery/cost_model.py`):** Factorial benchmark harness across row counts, cardinality, Zipf skew, and buffer sizes, modeled via Patsy + `statsmodels` OLS (`R² ≈ 0.78`) and a `scikit-learn` `HistGradientBoostingRegressor` pipeline.
* **Unit III (`src/colquery/radix_bitonic.py`):** Vectorized radix partitioning, `np.take` SIMD-style range filtering, and a Numba `@guvectorize` in-register bitonic sort kernel.
* **Unit IV (`src/colquery/external_sort.py`):** Structured `np.memmap` chunking, `@njit` in-place heapsort, disk-spilled k-way min-heap merge directly into gzip-compressed HDF5, and Matplotlib/Seaborn scaling plots (`plots/io_scaling.png`).
* **Unit V (`src/colquery/spark_bench.py`, `src/colquery/learned_index.py`):** Packaged `colquery-0.1.0-py3-none-any.whl` executed via `spark-submit` to inspect PySpark's Catalyst sort/shuffle plan, alongside a PyTorch MLP learned index approximating the sorted-key CDF.

## Quick Start

```bash
python -m venv venv
venv\Scripts\activate
pip install -e .
pytest -v
python run_pipeline.py
pip wheel . -w dist/ --no-deps
```

## Unit V PySpark Benchmark Output (250,000 Rows)

* **Execution:** `spark-submit --py-files colquery-0.1.0-py3-none-any.whl run_spark.py`
* **Result:** `{'spark_rows': 250000, 'spark_sort_sec': 9.54, 'out_path': 'spark_sorted.parquet'}`
* **Catalyst Physical Plan:**

```text
AdaptiveSparkPlan isFinalPlan=false
+- Sort [key#0L ASC NULLS FIRST], true, 0
   +- Exchange rangepartitioning(key#0L ASC NULLS FIRST, 4), ENSURE_REQUIREMENTS, [plan_id=8]
      +- FileScan parquet [key#0L,val#1,group#2] Batched: true, Format: Parquet
```