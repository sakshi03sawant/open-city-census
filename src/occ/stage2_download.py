"""Stage 2: download the contents of a seeded sample of NYC tabular datasets.

Candidates are Socrata assets of type `dataset` that are not derived views
(no parent dataset) and have at least one row. A seeded random sample of
`max_datasets` of them is downloaded through the SODA CSV endpoint:

* datasets with at most `max_rows` rows are downloaded whole;
* larger ones are sampled as `sample_chunks` chunks of `chunk_rows` rows at
  seeded random offsets, ordered by the system row id so reruns get the same rows.

Every value is stored as a string; typing happens in stages 3 and 4.

Outputs (under data/snapshot=<id>/content/<city>/):
  <dataset_id>.parquet   table contents
  manifest.parquet       what was downloaded, how many rows, whether sampled
"""
from __future__ import annotations

import argparse
import io
import random
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from occ.common import Http, load_config, provenance, snapshot_dir


def select_datasets(assets: pd.DataFrame, city: str, n: int, seed: int) -> pd.DataFrame:
    cand = assets[(assets["city"] == city) & (assets["type"] == "dataset")
                  & (assets["parent_fxf"].fillna("") == "")
                  # n_rows is missing where Socrata timed out on count(*): very large tables.
                  & ((assets["n_rows"] > 0) | assets["n_rows"].isna()).fillna(True)]
    cand = cand.sort_values("id")
    if len(cand) > n:
        cand = cand.sample(n=n, random_state=seed)
    return cand


def fetch_csv(http: Http, host: str, did: str, params: dict) -> pd.DataFrame:
    r = http.get(f"https://{host}/resource/{did}.csv", params)
    r.raise_for_status()
    if not r.content.strip():
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(r.content), dtype=str, keep_default_na=False, low_memory=False)


def probe_size(http: Http, host: str, did: str) -> int:
    """Lower bound on the row count of a table whose count(*) timed out:
    the largest probe offset at which a row still exists."""
    for off in (20_000_000, 5_000_000, 1_000_000, 200_000, 50_000):
        try:
            r = http.get(f"https://{host}/resource/{did}.json", {"$limit": 1, "$offset": off, "$order": ":id"})
            if r.status_code == 200 and r.json():
                return off
        except Exception:
            pass
    return 50_000


def download_one(http: Http, row, s2: dict, out_dir) -> dict:
    did, host = row.id, row.host
    t0 = time.time()
    count_known = not pd.isna(row.n_rows)
    n = int(row.n_rows) if count_known else probe_size(http, host, did)
    rec = {"dataset_id": did, "n_rows_total": n if count_known else None, "n_rows_lower_bound": n,
           "sampled": n > s2["max_rows"], "error": None}
    try:
        if n <= s2["max_rows"]:
            df = fetch_csv(http, host, did, {"$limit": s2["max_rows"], "$order": ":id"})
        else:
            rng = random.Random(f"{s2['seed']}-{did}")
            k, size = s2["sample_chunks"], s2["chunk_rows"]
            offsets = sorted(rng.sample(range(0, max(1, n - size), size), k=min(k, max(1, (n - size) // size))))
            parts = [fetch_csv(http, host, did, {"$limit": size, "$offset": o, "$order": ":id"}) for o in offsets]
            df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        df.to_parquet(out_dir / f"{did}.parquet", index=False)
        rec.update(n_rows_downloaded=len(df), n_columns=df.shape[1])
    except Exception as e:
        rec.update(n_rows_downloaded=0, n_columns=0, error=f"{type(e).__name__}: {e}"[:300])
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    s2 = cfg["stage2_download"]
    http = Http(cfg)
    snap = snapshot_dir(cfg)
    assets = pd.read_parquet(snap / "metadata" / "assets.parquet")
    out_dir = snap / "content" / s2["city"]
    out_dir.mkdir(parents=True, exist_ok=True)

    with provenance(cfg, "stage2_download", city=s2["city"]) as prov:
        sel = select_datasets(assets, s2["city"], s2["max_datasets"], s2["seed"])
        done = {p.stem for p in out_dir.glob("*.parquet")} - {"manifest"}
        todo = [r for r in sel.itertuples() if r.id not in done]
        print(f"  {len(sel)} datasets selected, {len(todo)} to download")
        with ThreadPoolExecutor(cfg["http"]["threads"]) as ex:
            recs = list(ex.map(lambda r: download_one(http, r, s2, out_dir), todo))
        old = pd.read_parquet(out_dir / "manifest.parquet") if (out_dir / "manifest.parquet").exists() else None
        man = pd.DataFrame(recs)
        if old is not None:
            man = pd.concat([old[~old["dataset_id"].isin(man.get("dataset_id", []))], man], ignore_index=True)
        man = man[man["dataset_id"].isin(sel["id"])]
        man.to_parquet(out_dir / "manifest.parquet", index=False)
        ok = man[man["error"].isna()]
        prov.update(n_selected=len(sel), n_ok=len(ok), n_errors=int(man["error"].notna().sum()),
                    n_sampled=int(ok["sampled"].sum()), rows_downloaded=int(ok["n_rows_downloaded"].sum()))
        print(f"  ok={len(ok)} errors={prov['n_errors']} rows={prov['rows_downloaded']:,}")


if __name__ == "__main__":
    main()
