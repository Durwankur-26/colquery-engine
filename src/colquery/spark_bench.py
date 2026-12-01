import time
from pyspark.sql import SparkSession


def run_spark_sort_benchmark(parquet_in: str, parquet_out: str) -> dict:
    spark = (
        SparkSession.builder.appName("ColQuerySortBenchmark")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    try:
        df = spark.read.parquet(parquet_in)
        t0 = time.perf_counter()
        sorted_df = df.orderBy("key")

        print("=== PySpark Catalyst Sort/Shuffle Plan ===")
        sorted_df.explain(True)

        sorted_df.write.mode("overwrite").parquet(parquet_out)
        cnt = sorted_df.count()
        elapsed = time.perf_counter() - t0
        return {"spark_rows": cnt, "spark_sort_sec": elapsed, "out_path": parquet_out}
    finally:
        spark.stop()