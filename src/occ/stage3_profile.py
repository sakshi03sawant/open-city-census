"""Stage 3: profile every column of the downloaded tables with Spark.

Each Spark task loads one table and, for every column, computes null share
(counting null-like tokens such as "N/A" and "unknown"), distinct count, average
value length, a rule-based semantic type (detectors.py) and, optionally, the
datamart-profiler types used by the Auctus search engine. It also keeps the
distinct values of columns that can serve as join keys, for stage 5.

Outputs (under data/snapshot=<id>/profile/):
  column_profile.parquet   one row per column
  column_values/<id>.parquet  distinct values of join-candidate columns, one file per table
"""
from __future__ import annotations

import argparse
import json
import random
import warnings

import pandas as pd

from occ.common import load_config, provenance, results_dir, snapshot_dir
from occ.detectors import detect, is_null, name_hint

DM_MAP = {  # datamart-profiler semantic/structural type -> our vocabulary
    "http://schema.org/latitude": "latitude", "http://schema.org/longitude": "longitude",
    "http://schema.org/DateTime": "datetime", "http://schema.org/identifier": "identifier",
    "http://schema.org/Boolean": "boolean", "http://schema.org/address": "address",
    "http://schema.org/GeoCoordinates": "point", "http://schema.org/GeoShape": "point",
    "http://schema.org/AdministrativeArea": "neighborhood", "http://schema.org/postalCode": "zip_code",
    "http://schema.org/URL": "url", "http://schema.org/Enumeration": "category",
    "https://metadata.datadrivendiscovery.org/types/MissingData": "other",
}
DM_PRIORITY = ["latitude", "longitude", "point", "address", "zip_code", "datetime", "url", "boolean",
               "identifier", "neighborhood", "category"]

# Types that make poor join keys (measures, dates, free text, flags).
NON_KEY_TYPES = {"measure", "money", "percentage", "count", "date", "datetime", "time", "month",
                 "free_text", "boolean", "latitude", "longitude", "point", "url", "email", "phone"}


def dm_type(col_meta: dict) -> str:
    sem = [DM_MAP.get(s) for s in col_meta.get("semantic_types", [])]
    sem = [s for s in sem if s]
    for t in DM_PRIORITY:
        if t in sem:
            return t
    st = col_meta.get("structural_type", "")
    if st.endswith("Integer") or st.endswith("Float"):
        return "measure"
    if st.endswith("GeoCoordinates") or st.endswith("GeoShape"):
        return "point"
    return "free_text" if st.endswith("Text") else "other"


def profile_table(path: str, dataset_id: str, cfg: dict):
    """Profiles one table; yields (profile_row, values_row_or_None) per column."""
    s3, s5 = cfg["stage3_profile"], cfg["stage5_joins"]
    df = pd.read_parquet(path)
    if df.empty:
        return
    dm = {}
    if s3.get("use_datamart_profiler"):
        try:
            import datamart_profiler
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                meta = datamart_profiler.process_dataset(
                    df.head(s3["datamart_sample_rows"]), coverage=False, plots=False, indexes=False)
            dm = {c["name"]: dm_type(c) for c in meta.get("columns", [])}
        except Exception as e:  # the profiler fails on some odd tables; we record it and go on
            dm = {"__error__": f"{type(e).__name__}"}
    n = len(df)
    for pos, col in enumerate(df.columns):
        s = df[col].astype(str).str.strip()
        nulls = s.map(is_null)
        nonnull = s[~nulls]
        uniq = pd.unique(nonnull)
        rng = random.Random(f"{dataset_id}-{col}")
        sample = list(uniq if len(uniq) <= 2000 else rng.sample(list(uniq), 2000))
        sem = detect(col, sample)
        avg_len = float(nonnull.str.len().mean()) if len(nonnull) else 0.0
        examples = rng.sample(list(uniq), min(15, len(uniq)))
        null_share = float(nulls.mean())
        is_key = (len(uniq) >= s5["min_distinct"] and null_share <= s5["max_null_share"]
                  and sem not in NON_KEY_TYPES and avg_len <= 60)
        prof = {
            "dataset_id": dataset_id, "position": pos, "column_name": col,
            "column_uid": f"{dataset_id}:{col}", "n_rows": n, "n_null": int(nulls.sum()),
            "null_share": null_share, "n_distinct": int(len(uniq)),
            "distinct_ratio": float(len(uniq) / max(1, len(nonnull))), "avg_len": avg_len,
            "name_hint": name_hint(col), "regex_type": sem,
            "datamart_type": dm.get(col, "error" if "__error__" in dm else None),
            "examples": json.dumps([str(x)[:80] for x in examples]),
            "join_candidate": bool(is_key),
        }
        vals = None
        if is_key:
            keep = list(uniq[: s5["max_distinct_per_column"]])
            vals = {"column_uid": prof["column_uid"], "dataset_id": dataset_id, "column_name": col,
                    "values": [str(v) for v in keep]}
        yield prof, vals


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--master", help="Spark master (default from config; use 'yarn' on Dataproc)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    snap = snapshot_dir(cfg)
    city = cfg["stage2_download"]["city"]
    cdir = snap / "content" / city
    man = pd.read_parquet(cdir / "manifest.parquet")
    man = man[man["error"].isna() & (man["n_rows_downloaded"] > 0)]
    jobs = [(str(cdir / f"{d}.parquet"), d) for d in man["dataset_id"]]
    out = snap / "profile"
    out.mkdir(exist_ok=True)

    from pyspark.sql import SparkSession
    master = args.master or cfg["stage3_profile"]["spark_master"]
    spark = (SparkSession.builder.appName("occ-stage3-profile").master(master)
             .config("spark.driver.memory", "4g").getOrCreate())
    sc = spark.sparkContext
    with provenance(cfg, "stage3_profile", spark_master=master, n_tables=len(jobs)) as prov:
        cfg_b = sc.broadcast({k: v for k, v in cfg.items() if not k.startswith("_")})

        vdir = out / "column_values"
        vdir.mkdir(exist_ok=True)
        for old in vdir.glob("*.parquet"):
            old.unlink()
        vdir_s = str(vdir)

        def run(part):
            # Distinct values can be large, so each task writes them to its own file
            # (a shared filesystem path; use HDFS/GCS on a cluster) and only the small
            # per-column profiles go back to the driver.
            import pandas as _pd
            for path, did in part:
                vals = []
                for prof, v in profile_table(path, did, cfg_b.value):
                    if v:
                        vals.append(v)
                    yield json.dumps(prof)
                if vals:
                    _pd.DataFrame(vals).to_parquet(f"{vdir_s}/{did}.parquet", index=False)

        rows = (sc.parallelize(jobs, max(2, min(len(jobs), 128))).mapPartitions(run)).collect()
        pdf = pd.DataFrame([json.loads(r) for r in rows])
        pdf.to_parquet(out / "column_profile.parquet", index=False)
        dm_err = int((pdf["datamart_type"] == "error").sum())
        prov.update(n_columns=len(pdf), n_join_candidates=int(pdf["join_candidate"].sum()),
                    datamart_errors=dm_err)
        (pdf["regex_type"].value_counts().rename_axis("regex_type").reset_index(name="n_columns")
         .to_csv(results_dir() / "nyc_regex_type_counts.csv", index=False))
        print(f"  {len(pdf)} columns profiled, {prov['n_join_candidates']} join candidates")
    spark.stop()


if __name__ == "__main__":
    main()
