"""Stage 1: crawl metadata for every asset on the 20 original city portals.

For each city of the 2014 study we find out whether its portal still runs
Socrata (now Tyler Data & Insights). For the portals that do, we page through
the Socrata Discovery API and store one row per asset and one row per column.
Optionally we also count the rows of every tabular dataset with SoQL.

Outputs (under data/snapshot=<id>/metadata/):
  raw/<city>.jsonl.gz   raw Discovery API records, as returned
  portals.parquet       one row per city: status, host, platform
  assets.parquet        one row per asset
  columns.parquet       one row per column of each asset
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import pandas as pd

from occ.common import Http, load_config, provenance, results_dir, snapshot_dir


def catalog_count(http: Http, host: str) -> tuple[int | None, str]:
    """Number of assets the host's own catalog lists for itself (None if not Socrata),
    and the canonical host name after redirects (e.g. data.sfgov.org -> data.sf.gov)."""
    # The home page may redirect to a city web site, so the canonical host is taken
    # from where the catalog API request itself ends up.
    try:
        r = http.get(f"https://{host}/api/catalog/v1",
                     {"domains": host, "search_context": host, "limit": 0})
        canon = urlparse(r.url).hostname or host
        if r.status_code != 200 or "json" not in r.headers.get("content-type", ""):
            return None, host
        n = r.json().get("resultSetSize")
        if canon != host:  # e.g. data.sfgov.org -> data.sf.gov: count on the new host
            r2 = http.get(f"https://{canon}/api/catalog/v1",
                          {"domains": canon, "search_context": canon, "limit": 0})
            if r2.status_code == 200 and r2.json().get("resultSetSize"):
                return r2.json()["resultSetSize"], canon
        return n, host
    except Exception:
        return None, host


def guess_platform(html: str, url: str) -> str:
    h = (html or "")[:200000].lower() + " " + url.lower()
    if "arcgis" in h or "hub.arcgis" in h or "opendata.arcgis" in h:
        return "ArcGIS Hub"
    if "ckan" in h:
        return "CKAN"
    if "opendatasoft" in h:
        return "Opendatasoft"
    if "socrata" in h or "tyler" in h:
        return "Socrata (not listed in catalog)"
    return "unknown"


def resolve_portal(http: Http, city: dict) -> dict:
    """Decides where a 2014 portal lives today and on which platform."""
    out = {"key": city["key"], "name": city["name"], "host_2014": city["host_2014"],
           "datasets_2013": city["datasets_2013"], "redirect_url": None,
           "http_status": None, "host_2026": None, "platform": None, "status": None,
           "catalog_assets": None}
    tried = []
    # Where does the old address take us?
    try:
        r = http.s.get(f"http://{city['host_2014']}/", timeout=http.timeout, allow_redirects=True)
        out["redirect_url"], out["http_status"] = r.url, r.status_code
        final_host = urlparse(r.url).hostname
        page = r.text
    except Exception as e:  # DNS failure, refused connection, TLS error ...
        out["redirect_url"], final_host, page = f"error: {type(e).__name__}", None, ""
    for h in [city["host_2014"], final_host, *city.get("aliases", [])]:
        if not h or h in tried:
            continue
        tried.append(h)
        n, canon = catalog_count(http, h)
        if n:
            out.update(host_2026=canon, platform="Socrata", status="on Socrata", catalog_assets=n)
            return out
    if final_host is None:
        out.update(status="offline", platform="none")
    else:
        out.update(status="left Socrata", host_2026=final_host, platform=guess_platform(page, out["redirect_url"]))
        # Check aliases that are not Socrata, e.g. Boston's CKAN portal.
        for h in city.get("aliases", []):
            try:
                r = http.s.get(f"https://{h}/", timeout=http.timeout)
                if r.status_code == 200:
                    out.update(host_2026=h, platform=guess_platform(r.text, r.url))
                    break
            except Exception:
                pass
    return out


def crawl_catalog(http: Http, host: str, page_size: int):
    offset, total = 0, None
    while total is None or offset < total:
        d = http.json(f"https://{host}/api/catalog/v1",
                      {"domains": host, "search_context": host, "limit": page_size, "offset": offset})
        total = d.get("resultSetSize", 0)
        res = d.get("results", [])
        if not res:
            break
        yield from res
        offset += len(res)


def _domain_meta(cls: dict) -> dict:
    return {m.get("key"): m.get("value") for m in cls.get("domain_metadata", []) or []}


def flatten(rec: dict, city: str, host: str) -> tuple[dict, list[dict]]:
    r = rec.get("resource", {})
    cls = rec.get("classification", {}) or {}
    dm = _domain_meta(cls)
    freq = next((v for k, v in dm.items() if k and re.search(r"frequency", k, re.I)), None)
    pv = r.get("page_views") or {}
    asset = {
        "city": city, "host": host, "id": r.get("id"), "name": r.get("name"),
        "description": r.get("description") or "",
        "type": r.get("type"), "lens_view_type": r.get("lens_view_type"),
        "lens_display_type": r.get("lens_display_type"), "provenance": r.get("provenance"),
        "parent_fxf": ",".join(r.get("parent_fxf") or []),
        "created_at": r.get("createdAt"), "updated_at": r.get("updatedAt"),
        "data_updated_at": r.get("data_updated_at"), "metadata_updated_at": r.get("metadata_updated_at"),
        "page_views_total": pv.get("page_views_total"), "page_views_last_month": pv.get("page_views_last_month"),
        "download_count": r.get("download_count"),
        "category": cls.get("domain_category") or ((cls.get("categories") or [None])[0]),
        "tags": "|".join((cls.get("domain_tags") or []) + (cls.get("tags") or [])),
        "update_frequency": freq,
        "n_columns": len(r.get("columns_name") or []),
        "permalink": rec.get("permalink") or rec.get("link"),
    }
    cols = []
    names = r.get("columns_name") or []
    fields = r.get("columns_field_name") or []
    types = r.get("columns_datatype") or []
    descs = r.get("columns_description") or []
    for i, n in enumerate(names):
        cols.append({"city": city, "dataset_id": asset["id"], "position": i, "column_name": n,
                     "field_name": fields[i] if i < len(fields) else None,
                     "socrata_type": types[i] if i < len(types) else None,
                     "column_description": descs[i] if i < len(descs) else None})
    return asset, cols


def count_rows(http: Http, host: str, dataset_id: str, timeout: int = 25) -> int | None:
    """One SoQL count(*) with a short timeout and no retries.

    Socrata answers "service unavailable" for count(*) on some very large tables;
    those are left as missing and reported, not retried for minutes.
    """
    try:
        r = http.s.get(f"https://{host}/resource/{dataset_id}.json", params={"$select": "count(*)"}, timeout=timeout)
        if r.status_code != 200:
            return None
        row = r.json()[0]
        return int(next(iter(row.values())))
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--cities", help="comma-separated city keys (default: all)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    http = Http(cfg)
    s1 = cfg["stage1_metadata"]
    out = snapshot_dir(cfg) / "metadata"
    (out / "raw").mkdir(parents=True, exist_ok=True)
    cities = cfg["cities"]
    if args.cities:
        keep = set(args.cities.split(","))
        cities = [c for c in cities if c["key"] in keep]

    with provenance(cfg, "stage1_metadata") as prov:
        with ThreadPoolExecutor(cfg["http"]["threads"]) as ex:
            portals = list(ex.map(lambda c: resolve_portal(http, c), cities))
        for p in portals:
            print(f"  {p['name']:<20} {p['status']:<13} {p['host_2026'] or '-':<28} {p['platform']}")
        assets, columns = [], []
        for p in portals:
            if p["status"] != "on Socrata":
                continue
            host = p["host_2026"]
            raw_p = out / "raw" / f"{p['key']}.jsonl.gz"
            if raw_p.exists():  # a finished crawl of this snapshot: reuse it
                recs = (json.loads(line) for line in gzip.open(raw_p, "rt"))
                src = "stored"
            else:
                tmp = raw_p.with_suffix(".tmp")
                with gzip.open(tmp, "wt") as raw:
                    for rec in crawl_catalog(http, host, s1["page_size"]):
                        raw.write(json.dumps(rec) + "\n")
                tmp.rename(raw_p)
                recs = (json.loads(line) for line in gzip.open(raw_p, "rt"))
                src = "crawled"
            n = 0
            for rec in recs:
                a, cs = flatten(rec, p["key"], host)
                assets.append(a)
                columns.extend(cs)
                n += 1
            print(f"  {src} {p['key']}: {n} assets")
        adf = pd.DataFrame(assets).drop_duplicates(["city", "id"])
        cdf = pd.DataFrame(columns).drop_duplicates(["city", "dataset_id", "position"])
        pd.DataFrame(portals).to_parquet(out / "portals.parquet", index=False)
        cdf.to_parquet(out / "columns.parquet", index=False)

        adf["n_rows"] = pd.NA
        if s1.get("count_rows"):
            # Counts are cached in row_counts.parquet so an interrupted run resumes.
            cache_p = out / "row_counts.parquet"
            cache = pd.read_parquet(cache_p) if cache_p.exists() else pd.DataFrame(columns=["city", "id", "n_rows"])
            if s1.get("retry_failed_counts", False):
                cache = cache[cache["n_rows"].notna()]  # failed counts are retried
            have = set(zip(cache["city"], cache["id"]))
            tab = adf[(adf["type"] == "dataset")]
            todo = [t for t in zip(tab["city"], tab["host"], tab["id"]) if (t[0], t[2]) not in have]
            print(f"  counting rows of {len(todo)} datasets ({len(have)} cached) ...")
            new, step = [], 200
            with ThreadPoolExecutor(s1.get("count_threads", 16)) as ex:
                for i in range(0, len(todo), step):
                    chunk = todo[i:i + step]
                    counts = list(ex.map(lambda t: count_rows(http, t[1], t[2], s1.get("count_timeout_s", 25)), chunk))
                    new += [{"city": c, "id": d, "n_rows": n} for (c, _, d), n in zip(chunk, counts)]
                    pd.concat([cache, pd.DataFrame(new)], ignore_index=True).to_parquet(cache_p, index=False)
                    print(f"    {min(i + step, len(todo))}/{len(todo)}")
            cache = pd.concat([cache, pd.DataFrame(new)], ignore_index=True)
            adf = adf.drop(columns="n_rows").merge(cache, on=["city", "id"], how="left")
            prov["row_count_failures"] = int(adf.loc[adf["type"] == "dataset", "n_rows"].isna().sum())
        adf["n_rows"] = pd.to_numeric(adf["n_rows"], errors="coerce").astype("Int64")
        adf.to_parquet(out / "assets.parquet", index=False)
        pd.DataFrame(portals).to_csv(results_dir() / "portals_2026.csv", index=False)
        prov.update(n_portals=len(portals), n_on_socrata=sum(p["status"] == "on Socrata" for p in portals),
                    n_assets=len(adf), n_columns=len(cdf))


if __name__ == "__main__":
    main()
