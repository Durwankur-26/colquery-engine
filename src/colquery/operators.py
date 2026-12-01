from abc import ABC, abstractmethod
import heapq
import os
import tempfile
import pickle
import pandas as pd


class MemoryBudgetExceededError(Exception):
    pass


class QueryOp(ABC):
    @abstractmethod
    def __iter__(self):
        pass


class ScanOp(QueryOp):
    def __init__(self, records):
        self.records = records

    def __iter__(self):
        for row in self.records:
            yield row


class FilterOp(QueryOp):
    def __init__(self, child: QueryOp, pred):
        self.child = child
        self.pred = pred

    def __iter__(self):
        for row in self.child:
            if self.pred(row):
                yield row


class ExternalSortOp(QueryOp):
    def __init__(self, child: QueryOp, key_col: str, max_rows_in_mem: int = 5000, strict: bool = False):
        self.child = child
        self.key_col = key_col
        self.max_rows = max_rows_in_mem
        self.strict = strict

    def _spill_run(self, buf: list[dict], tmp_dir: str, idx: int) -> str:
        buf.sort(key=lambda r: r[self.key_col])
        path = os.path.join(tmp_dir, f"run_{idx}.pkl")
        with open(path, "wb") as f:
            pickle.dump(buf, f)
        return path

    @staticmethod
    def _read_run(path: str):
        with open(path, "rb") as f:
            rows = pickle.load(f)
        for r in rows:
            yield r

    def __iter__(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            runs = []
            buf = []
            for row in self.child:
                buf.append(row)
                if len(buf) > self.max_rows:
                    if self.strict:
                        raise MemoryBudgetExceededError(f"Buffer exceeded {self.max_rows} rows")
                    runs.append(self._spill_run(buf, tmp_dir, len(runs)))
                    buf = []
            if buf:
                runs.append(self._spill_run(buf, tmp_dir, len(runs)))

            if not runs:
                return

            iters = [self._read_run(p) for p in runs]
            heap = []
            for i, it in enumerate(iters):
                try:
                    item = next(it)
                    heapq.heappush(heap, (item[self.key_col], i, item))
                except StopIteration:
                    pass

            while heap:
                _, i, item = heapq.heappop(heap)
                yield item
                try:
                    nxt = next(iters[i])
                    heapq.heappush(heap, (nxt[self.key_col], i, nxt))
                except StopIteration:
                    pass


class HashJoinOp(QueryOp):
    def __init__(self, build_op: QueryOp, probe_op: QueryOp, key_col: str, max_build_rows: int = 50000):
        self.build_op = build_op
        self.probe_op = probe_op
        self.key_col = key_col
        self.max_build_rows = max_build_rows

    def __iter__(self):
        ht = {}
        cnt = 0
        for row in self.build_op:
            cnt += 1
            if cnt > self.max_build_rows:
                raise MemoryBudgetExceededError(f"Hash table exceeded {self.max_build_rows} rows")
            k = row[self.key_col]
            ht.setdefault(k, []).append(row)

        for prow in self.probe_op:
            matches = ht.get(prow[self.key_col])
            if matches:
                for brow in matches:
                    merged = dict(brow)
                    for k, v in prow.items():
                        if k != self.key_col:
                            merged[f"r_{k}"] = v
                    yield merged


def verify_with_pandas(left_df: pd.DataFrame, right_df: pd.DataFrame, min_val: float = 50.0) -> dict:
    l_recs = left_df.to_dict("records")
    r_recs = right_df.to_dict("records")

    q_plan = ExternalSortOp(
        HashJoinOp(
            FilterOp(ScanOp(l_recs), lambda r: r["val"] >= min_val),
            ScanOp(r_recs),
            key_col="key",
        ),
        key_col="key",
        max_rows_in_mem=1000,
    )
    eng_df = pd.DataFrame(list(q_plan))

    ref_df = (
        left_df.loc[left_df["val"] >= min_val]
        .merge(right_df.rename(columns={"tag": "r_tag"}), on="key", how="inner")
        .sort_values("key", kind="mergesort")
        .reset_index(drop=True)
    )

    match = bool(len(eng_df) == len(ref_df) and (eng_df["key"].to_numpy() == ref_df["key"].to_numpy()).all())
    return {"engine_rows": len(eng_df), "pandas_rows": len(ref_df), "exact_match": match}