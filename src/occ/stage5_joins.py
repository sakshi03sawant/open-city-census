"""Stage 5: find joinable pairs three ways and compare them.

Part A, metadata tier (all portals): the 2014 method. Schemas are compared by
the Jaccard similarity of their normalized attribute names; single-linkage
clustering at a range of thresholds reproduces Figure 10 of Barbosa et al.
(share of initial clusters that remain), and pairs of tables that share at
least one attribute name are counted as name-joinable.

Part B, content tier (NYC sample): candidate join-key columns from stage 3 are
paired by
  1. name      identical normalized column names (the 2014 approach);
  2. value     set containment estimated with MinHash LSH Ensemble over the
               raw values (the Lazo-style approach; datasketch implementation);
  3. normalized  the same search after normalizing values (case, spacing,
               punctuation, leading zeros, borough abbreviations), a cheap
               stand-in for semantic value matching.
Every candidate pair from any method then gets its exact containment computed
from the stored value sets, so the methods can be compared on the same pairs.

Outputs:
  data/snapshot=<id>/joins/column_pairs.parquet   candidate pairs with exact scores
  data/snapshot=<id>/joins/dataset_edges.parquet  dataset-level join graph
  results/schema_similarity_clusters.csv, results/name_joinability_by_city.csv
  labels/join_pairs_to_label.csv                  sheet to fill in by hand
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from occ.common import ROOT, load_config, provenance, results_dir, snapshot_dir
from occ.detectors import norm_name

SCHEME = "affine32"  # datasketch >= 2.0 permutation scheme; stored hash values must match it
THRESHOLDS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]

BORO_NORM = {"mn": "manhattan", "new york": "manhattan", "bk": "brooklyn", "bklyn": "brooklyn",
             "kings": "brooklyn", "bx": "bronx", "the bronx": "bronx", "qn": "queens",
             "si": "staten island", "richmond": "staten island", "staten is": "staten island"}


def norm_value(v: str) -> str:
    s = re.sub(r"[^\w\s]", " ", str(v).casefold())
    s = re.sub(r"\s+", " ", s).strip()
    if re.fullmatch(r"\d+(\.0+)?", s):
        s = str(int(float(s)))
    return BORO_NORM.get(s, s)


# ---------------------------------------------------------------- Part A ---

class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb
            return True
        return False


def schema_pairs(schemas: list[frozenset]) -> dict[tuple[int, int], int]:
    """Intersection sizes of every pair of schemas that share at least one name."""
    inv = defaultdict(list)
    for i, s in enumerate(schemas):
        for a in s:
            inv[a].append(i)
    inter = defaultdict(int)
    for ids in inv.values():
        for i, j in combinations(ids, 2):
            inter[(i, j)] += 1
    return inter


def part_a(assets: pd.DataFrame, columns: pd.DataFrame):
    tables = assets[assets["type"] == "dataset"][["city", "id"]]
    cols = columns.merge(tables.rename(columns={"id": "dataset_id"}), on=["city", "dataset_id"])
    cols = cols[~cols["column_name"].astype(str).str.startswith(":")]
    cols["attr"] = cols["column_name"].map(norm_name)
    clusters, joinable = [], []
    for city, g in cols.groupby("city"):
        sch = g.groupby("dataset_id")["attr"].apply(frozenset)
        ids, schemas = list(sch.index), list(sch.values)
        n = len(schemas)
        if n < 2:
            continue
        inter = schema_pairs(schemas)
        sims = {k: v / len(schemas[k[0]] | schemas[k[1]]) for k, v in inter.items()}
        for t in THRESHOLDS:
            uf = UnionFind(n)
            comps = n
            for (i, j), s in sims.items():
                if s >= t - 1e-9 and uf.union(i, j):
                    comps -= 1
            clusters.append({"city": city, "threshold": t, "n_tables": n,
                             "pct_initial_clusters_remaining": round(100 * comps / n, 2)})
        exact_dup = {i for (i, j), s in sims.items() if s >= 1 - 1e-9} | {j for (i, j), s in sims.items() if s >= 1 - 1e-9}
        joinable.append({"city": city, "n_tables": n, "n_pairs": n * (n - 1) // 2,
                         "name_joinable_pairs": len(inter),
                         "pct_pairs_name_joinable": round(100 * len(inter) / (n * (n - 1) / 2), 3),
                         "pct_tables_with_identical_schema": round(100 * len(exact_dup) / n, 2)})
    return pd.DataFrame(clusters), pd.DataFrame(joinable)


# ---------------------------------------------------------------- Part B ---

def minhashes(values: pd.DataFrame, num_perm: int, normalize: bool, spark=None):
    """MinHash per column (datasketch, seed 1), computed in Spark tasks when a session is given."""
    rows = [(r.column_uid, r.values) for r in values.itertuples()]

    def work(part):
        from datasketch import MinHash
        for uid, vals in part:
            s = {norm_value(v) for v in vals} if normalize else set(vals)
            s.discard("")
            m = MinHash(num_perm=num_perm, seed=1, scheme=SCHEME)
            m.update_batch([v.encode("utf8") for v in s])
            yield uid, m.hashvalues.tolist(), len(s)

    if spark is not None:
        out = spark.sparkContext.parallelize(rows, max(2, min(len(rows) // 50, 64))).mapPartitions(work).collect()
    else:
        out = list(work(rows))
    return out


def lsh_candidates(mh, num_perm: int, threshold: float, num_part: int, weights=(0.1, 0.9)) -> set[tuple[str, str]]:
    from datasketch import MinHash, MinHashLSHEnsemble
    # Weighted toward recall: every candidate is verified with exact containment later.
    lsh = MinHashLSHEnsemble(threshold=threshold, num_perm=num_perm, num_part=num_part, weights=tuple(weights))
    objs = {uid: (MinHash(num_perm=num_perm, seed=1, scheme=SCHEME, hashvalues=np.array(hv)), size)
            for uid, hv, size in mh if size > 0}
    lsh.index([(uid, m, size) for uid, (m, size) in objs.items()])
    pairs = set()
    for uid, (m, size) in objs.items():
        for other in lsh.query(m, size):
            if other != uid:
                pairs.add(tuple(sorted((uid, other))))
    return pairs


def containment(a: set, b: set) -> tuple[float, float]:
    if not a or not b:
        return 0.0, 0.0
    i = len(a & b)
    return i / len(a), i / len(b)


def part_b(cfg, prof: pd.DataFrame, values: pd.DataFrame, spark=None):
    s5 = cfg["stage5_joins"]
    t = s5["containment_threshold"]
    values = values.copy()
    values["attr"] = values["column_name"].map(norm_name)
    ds_of = dict(zip(values["column_uid"], values["dataset_id"]))

    # 1. name matching
    name_pairs = set()
    for _, g in values.groupby("attr"):
        uids = sorted(g["column_uid"])
        for a, b in combinations(uids, 2):
            name_pairs.add((a, b))
    # 2. and 3. value containment (raw, normalized)
    mh_raw = minhashes(values, s5["num_perm"], False, spark)
    mh_norm = minhashes(values, s5["num_perm"], True, spark)
    w = s5.get("lsh_weights", [0.1, 0.9])
    val_pairs = lsh_candidates(mh_raw, s5["num_perm"], t, s5["lsh_num_part"], w)
    norm_pairs = lsh_candidates(mh_norm, s5["num_perm"], t, s5["lsh_num_part"], w)

    if s5.get("exclude_same_dataset"):
        f = lambda ps: {p for p in ps if ds_of[p[0]] != ds_of[p[1]]}
        name_pairs, val_pairs, norm_pairs = f(name_pairs), f(val_pairs), f(norm_pairs)

    raw_sets = {r.column_uid: set(r.values) - {""} for r in values.itertuples()}
    norm_sets = {u: {norm_value(v) for v in s} - {""} for u, s in raw_sets.items()}
    names = dict(zip(values["column_uid"], values["attr"]))
    rtype = dict(zip(prof["column_uid"], prof["regex_type"]))
    rows = []
    for a, b in name_pairs | val_pairs | norm_pairs:
        cab, cba = containment(raw_sets[a], raw_sets[b])
        nab, nba = containment(norm_sets[a], norm_sets[b])
        rows.append({
            "uid_a": a, "uid_b": b, "dataset_a": ds_of[a], "dataset_b": ds_of[b],
            "found_by_name": (a, b) in name_pairs, "found_by_value": (a, b) in val_pairs,
            "found_by_normalized": (a, b) in norm_pairs, "names_equal": names[a] == names[b],
            "containment_raw": max(cab, cba), "containment_norm": max(nab, nba),
            "jaccard_raw": len(raw_sets[a] & raw_sets[b]) / max(1, len(raw_sets[a] | raw_sets[b])),
            "type_a": rtype.get(a), "type_b": rtype.get(b),
        })
    pairs = pd.DataFrame(rows)
    pairs["value_joinable"] = pairs["containment_raw"] >= t
    pairs["norm_joinable"] = pairs["containment_norm"] >= t
    return pairs, raw_sets


def label_sheet(pairs: pd.DataFrame, raw_sets: dict, assets: pd.DataFrame, n: int, seed: int):
    """Seeded sample of candidate pairs, drawn evenly from the three methods."""
    rng = random.Random(seed)
    pools = {m: pairs[pairs[f"found_by_{m}"]] for m in ("name", "value", "normalized")}
    chosen, per = [], n // 3
    for m, pool in pools.items():
        ids = [i for i in pool.index if i not in chosen]
        chosen += rng.sample(ids, min(per, len(ids)))
    rest = [i for i in pairs.index if i not in chosen]
    chosen += rng.sample(rest, min(n - len(chosen), len(rest)))
    names = dict(zip(assets["id"], assets["name"]))
    lab = pairs.loc[chosen, ["uid_a", "uid_b", "found_by_name", "found_by_value", "found_by_normalized"]].copy()

    def ex(u):
        s = sorted(raw_sets[u])
        return json.dumps(random.Random(u).sample(s, min(8, len(s))))

    lab.insert(2, "dataset_a_name", lab["uid_a"].map(lambda u: names.get(u.split(":")[0])))
    lab.insert(3, "dataset_b_name", lab["uid_b"].map(lambda u: names.get(u.split(":")[0])))
    lab.insert(4, "examples_a", lab["uid_a"].map(ex))
    lab.insert(5, "examples_b", lab["uid_b"].map(ex))
    lab["is_join"] = ""
    return lab.sample(frac=1, random_state=seed)  # shuffle so the method is not obvious from order


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--master")
    ap.add_argument("--no-spark", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    snap = snapshot_dir(cfg)
    assets = pd.read_parquet(snap / "metadata" / "assets.parquet")
    columns = pd.read_parquet(snap / "metadata" / "columns.parquet")
    prof = pd.read_parquet(snap / "profile" / "column_profile.parquet")
    values = pd.read_parquet(snap / "profile" / "column_values")
    out = snap / "joins"
    out.mkdir(exist_ok=True)
    rd = results_dir()

    spark = None
    if not args.no_spark:
        from pyspark.sql import SparkSession
        spark = (SparkSession.builder.appName("occ-stage5-joins")
                 .master(args.master or cfg["stage3_profile"]["spark_master"])
                 .config("spark.driver.memory", "6g").config("spark.driver.maxResultSize", "2g").getOrCreate())

    with provenance(cfg, "stage5_joins", n_candidate_columns=len(values)) as prov:
        clusters, joinable = part_a(assets, columns)
        clusters.to_csv(rd / "schema_similarity_clusters.csv", index=False)
        joinable.to_csv(rd / "name_joinability_by_city.csv", index=False)

        pairs, raw_sets = part_b(cfg, prof, values, spark)
        pairs.to_parquet(out / "column_pairs.parquet", index=False)
        joined = pairs[pairs["value_joinable"] | pairs["norm_joinable"]]
        edges = (joined.groupby(["dataset_a", "dataset_b"])
                 .agg(n_column_pairs=("uid_a", "size"), max_containment=("containment_norm", "max"))
                 .reset_index())
        edges.to_parquet(out / "dataset_edges.parquet", index=False)

        lab = label_sheet(pairs, raw_sets, assets, cfg["evaluation"]["join_label_sample"],
                          cfg["evaluation"]["seed"])
        p = ROOT / "labels" / "join_pairs_to_label.csv"
        p.parent.mkdir(exist_ok=True)
        if p.exists():
            old = pd.read_csv(p, dtype=str, keep_default_na=False)
            done = dict(zip(old["uid_a"] + "|" + old["uid_b"], old["is_join"]))
            lab["is_join"] = (lab["uid_a"] + "|" + lab["uid_b"]).map(done).fillna("")
        lab.to_csv(p, index=False)

        prov.update(n_pairs=len(pairs), by_name=int(pairs["found_by_name"].sum()),
                    by_value=int(pairs["found_by_value"].sum()),
                    by_normalized=int(pairs["found_by_normalized"].sum()),
                    value_joinable=int(pairs["value_joinable"].sum()),
                    norm_joinable=int(pairs["norm_joinable"].sum()), dataset_edges=len(edges))
        print("  " + json.dumps({k: prov[k] for k in ("n_pairs", "by_name", "by_value", "by_normalized",
                                                     "value_joinable", "norm_joinable", "dataset_edges")}))
    if spark:
        spark.stop()


if __name__ == "__main__":
    main()
