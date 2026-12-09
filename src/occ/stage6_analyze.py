"""Stage 6: answer the five research questions with SparkSQL and draw the figures.

All stage outputs are registered as tables of a small star schema and queried
with SparkSQL:
  dim_portal    (stage 1)  one row per 2014 city
  dim_dataset   (stage 1)  one row per asset
  dim_column    (stage 1)  one row per column, from metadata
  fact_profile  (stage 3)  one row per profiled NYC column
  fact_type     (stage 4)  rule / datamart / LLM type per column
  fact_join     (stage 5)  candidate column pairs with exact containment
Tables go to results/*.csv; figures (Vega-Lite via Altair) to results/figures/.
2013 numbers come from baseline/barbosa2014.yaml.
"""
from __future__ import annotations

import argparse
import json

import altair as alt
import pandas as pd
import yaml
from scipy.stats import spearmanr

from occ.common import ROOT, load_config, provenance, results_dir, snapshot_dir
from occ.detectors import SPATIAL, TEMPORAL

FIG_W, FIG_H = 420, 260


def save(chart: alt.Chart, name: str):
    d = results_dir() / "figures"
    chart.save(str(d / f"{name}.vl.json"))
    chart.save(str(d / f"{name}.svg"))
    chart.save(str(d / f"{name}.png"), scale_factor=2)


def sql(spark, q: str) -> pd.DataFrame:
    return spark.sql(q).toPandas()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--master")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    snap = snapshot_dir(cfg)
    rd = results_dir()
    base = yaml.safe_load((ROOT / "baseline" / "barbosa2014.yaml").read_text())
    snapshot_ts = pd.Timestamp(cfg["snapshot"], tz="UTC")

    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.appName("occ-stage6-analyze")
             .master(args.master or cfg["stage3_profile"]["spark_master"])
             .config("spark.driver.memory", "4g").config("spark.sql.session.timeZone", "UTC").getOrCreate())

    def reg(name, path):
        if path.exists():
            spark.read.parquet(str(path)).createOrReplaceTempView(name)
            return True
        return False

    reg("dim_portal", snap / "metadata" / "portals.parquet")
    reg("dim_dataset", snap / "metadata" / "assets.parquet")
    reg("dim_column", snap / "metadata" / "columns.parquet")
    has_prof = reg("fact_profile", snap / "profile" / "column_profile.parquet")
    has_type = reg("fact_type", snap / "types" / "column_types.parquet")
    has_join = reg("fact_join", snap / "joins" / "column_pairs.parquet")
    summary = {}

    with provenance(cfg, "stage6_analyze") as prov:
        # ---------------- RQ1: size and growth ----------------
        portals = sql(spark, "SELECT * FROM dim_portal")
        counts = sql(spark, """
            SELECT city,
                   COUNT(*) AS assets_2026,
                   SUM(CASE WHEN type = 'dataset' THEN 1 ELSE 0 END) AS datasets_2026,
                   SUM(CASE WHEN type = 'dataset' AND parent_fxf = '' THEN 1 ELSE 0 END) AS base_tables_2026,
                   SUM(CASE WHEN parent_fxf <> '' OR type IN ('filter','chart','map') THEN 1 ELSE 0 END) AS derived_views_2026,
                   SUM(COALESCE(n_rows, 0)) AS total_rows_2026
            FROM dim_dataset GROUP BY city""")
        growth = portals.merge(counts, left_on="key", right_on="city", how="left").drop(columns=["city"])
        growth["growth_factor_assets"] = (growth["assets_2026"] / growth["datasets_2013"]).round(2)
        growth["growth_factor_tables"] = (growth["datasets_2026"] / growth["datasets_2013"]).round(2)
        growth.to_csv(rd / "rq1_portal_growth.csv", index=False)
        on = growth[growth["status"] == "on Socrata"]
        summary["rq1"] = {
            "portals_2014": len(growth), "still_on_socrata": int(len(on)),
            "left_socrata": growth.loc[growth["status"] != "on Socrata", "name"].tolist(),
            "datasets_2013_all_20": int(growth["datasets_2013"].sum()),
            "datasets_2013_still_on_socrata": int(on["datasets_2013"].sum()),
            "assets_2026": int(on["assets_2026"].sum()), "datasets_2026": int(on["datasets_2026"].sum()),
            "base_tables_2026": int(on["base_tables_2026"].sum()),
            "derived_share_2026": round(float(on["derived_views_2026"].sum() / on["assets_2026"].sum()), 3),
        }
        if len(on) >= 3:
            rho, p = spearmanr(on["datasets_2013"], on["assets_2026"])
            summary["rq1"]["spearman_2013_vs_2026_counts"] = {"rho": round(float(rho), 3), "p": float(p)}

        types = sql(spark, "SELECT type, COUNT(*) AS n FROM dim_dataset GROUP BY type ORDER BY n DESC")
        types["share"] = (types["n"] / types["n"].sum()).round(4)
        types.to_csv(rd / "rq1_asset_types.csv", index=False)
        summary["rq1"]["share_tabular_datasets"] = round(float(types.loc[types["type"] == "dataset", "share"].sum()), 3)

        sizes = sql(spark, """
            SELECT CASE WHEN n_rows < 1000 THEN '0-1K' WHEN n_rows < 10000 THEN '1K-10K'
                        WHEN n_rows < 100000 THEN '10K-100K' WHEN n_rows < 1000000 THEN '100K-1M'
                        WHEN n_rows < 10000000 THEN '1M-10M' ELSE '10M+' END AS bucket,
                   COUNT(*) AS n
            FROM dim_dataset WHERE type = 'dataset' AND n_rows IS NOT NULL GROUP BY 1""")
        n_unknown = int(sql(spark, "SELECT COUNT(*) AS n FROM dim_dataset WHERE type = 'dataset' AND n_rows IS NULL")["n"][0])
        summary.setdefault("rq1", {})
        order = ["0-1K", "1K-10K", "10K-100K", "100K-1M", "1M-10M", "10M+"]
        sizes["pct_2026"] = (100 * sizes["n"] / sizes["n"].sum()).round(1)
        sizes["pct_2013"] = sizes["bucket"].map(base["table_size_distribution_pct"]).fillna(0.0)
        sizes = sizes.set_index("bucket").reindex(order).fillna(0).reset_index()
        sizes.to_csv(rd / "rq1_table_sizes.csv", index=False)

        schema = sql(spark, """
            SELECT n_columns FROM dim_dataset WHERE type = 'dataset' AND n_columns > 0""")
        summary["rq1"]["tables_row_count_timed_out"] = n_unknown
        summary["rq1"]["pct_tables_under_20_columns"] = round(float((schema["n_columns"] < 20).mean() * 100), 1)

        g = growth[growth["status"] == "on Socrata"].melt(
            id_vars=["name"], value_vars=["datasets_2013", "datasets_2026"], var_name="year", value_name="n")
        g["year"] = g["year"].str[-4:]
        save(alt.Chart(g, title="Datasets per portal, 2013 vs 2026").mark_bar().encode(
            y=alt.Y("name:N", sort="-x", title=None), x=alt.X("n:Q", title="Tabular datasets"),
            color=alt.Color("year:N", scale=alt.Scale(range=["#9aa5b1", "#1f6feb"]), title=None),
            yOffset="year:N").properties(width=FIG_W, height=22 * len(on)), "rq1_growth")
        sz = sizes.melt(id_vars=["bucket"], value_vars=["pct_2013", "pct_2026"], var_name="year", value_name="pct")
        sz["year"] = sz["year"].str[-4:]
        save(alt.Chart(sz, title="Table size distribution (rows)").mark_bar().encode(
            x=alt.X("bucket:N", sort=order, title="Rows"), y=alt.Y("pct:Q", title="% of tables"),
            color=alt.Color("year:N", scale=alt.Scale(range=["#9aa5b1", "#1f6feb"]), title=None),
            xOffset="year:N").properties(width=FIG_W, height=FIG_H), "rq1_table_sizes")

        # ---------------- RQ2: content ----------------
        cats = sql(spark, """
            SELECT city, category, COUNT(*) AS n FROM dim_dataset
            WHERE type = 'dataset' AND category IS NOT NULL GROUP BY city, category""")
        top = cats.sort_values(["city", "n"], ascending=[True, False]).groupby("city").head(3)
        top.to_csv(rd / "rq2_top_categories.csv", index=False)

        # Spatial / temporal attributes from metadata (all portals): Socrata types and names.
        meta_sp = sql(spark, r"""
            SELECT d.city, d.id,
                   MAX(CASE WHEN c.socrata_type IN ('point','location','multipolygon','polygon','line','multiline','multipoint')
                             OR lower(c.column_name) RLIKE '(^|[^a-z])(lat|latitude|lon|lng|longitude|zip|zipcode|postcode|address|borough|boro|bbl|bin|x_coord|y_coord)([^a-z]|$)'
                            THEN 1 ELSE 0 END) AS spatial,
                   MAX(CASE WHEN c.socrata_type IN ('calendar_date','date','floating_timestamp','fixed_timestamp')
                             OR lower(c.column_name) RLIKE '(date|year|time|month)' THEN 1 ELSE 0 END) AS temporal
            FROM dim_dataset d JOIN dim_column c ON d.city = c.city AND d.id = c.dataset_id
            WHERE d.type = 'dataset' GROUP BY d.city, d.id""")
        sp = meta_sp.groupby("city")[["spatial", "temporal"]].mean().round(3).reset_index()
        sp.to_csv(rd / "rq2_spatiotemporal_by_city_metadata.csv", index=False)
        summary["rq2"] = {"share_tables_spatial_all": round(float(meta_sp["spatial"].mean()), 3),
                          "share_tables_temporal_all": round(float(meta_sp["temporal"].mean()), 3)}
        if has_prof:
            tt = sql(spark, "SELECT dataset_id, regex_type FROM fact_profile")
            tt["spatial"] = tt["regex_type"].isin(SPATIAL)
            tt["temporal"] = tt["regex_type"].isin(TEMPORAL)
            per = tt.groupby("dataset_id")[["spatial", "temporal"]].any()
            summary["rq2"]["nyc_content_share_spatial"] = round(float(per["spatial"].mean()), 3)
            summary["rq2"]["nyc_content_share_temporal"] = round(float(per["temporal"].mean()), 3)
            prev = (tt.groupby("regex_type")["dataset_id"].nunique() / tt["dataset_id"].nunique()).round(3)
            prev = prev.rename("share_of_tables").reset_index().sort_values("share_of_tables", ascending=False)
            prev.to_csv(rd / "rq2_nyc_type_prevalence.csv", index=False)
            save(alt.Chart(prev.head(20), title="NYC: share of tables containing each type (rules)").mark_bar(
                color="#1f6feb").encode(y=alt.Y("regex_type:N", sort="-x", title=None),
                                       x=alt.X("share_of_tables:Q", axis=alt.Axis(format="%"), title="Tables")
                                       ).properties(width=FIG_W, height=FIG_H + 120), "rq2_type_prevalence")

        # ---------------- RQ3: quality and freshness ----------------
        q = sql(spark, """
            SELECT city, id, description, update_frequency, data_updated_at, updated_at, created_at,
                   n_rows, page_views_total, page_views_last_month, download_count, n_columns
            FROM dim_dataset WHERE type = 'dataset'""")
        q["desc_words"] = q["description"].fillna("").str.split().str.len()
        q["no_usable_description"] = q["desc_words"] < 10
        q["data_updated"] = pd.to_datetime(q["data_updated_at"].fillna(q["updated_at"]), utc=True, errors="coerce")
        q["days_since_update"] = (snapshot_ts - q["data_updated"]).dt.days
        freq_days = {"daily": 1, "weekly": 7, "monthly": 31, "quarterly": 92, "biannually": 183,
                     "semi-annually": 183, "annually": 366, "yearly": 366, "several times per day": 1,
                     "hourly": 1, "real time": 1, "real-time": 1, "biweekly": 14, "twice a month": 16}
        f = q["update_frequency"].fillna("").str.lower().str.strip()
        q["claimed_days"] = f.map(lambda s: next((v for k, v in freq_days.items() if k in s), None))
        q["stale_vs_claim"] = q["claimed_days"].notna() & (q["days_since_update"] > 2 * q["claimed_days"])
        rq3 = q.groupby("city").agg(
            tables=("id", "size"), pct_no_usable_description=("no_usable_description", "mean"),
            pct_with_claimed_frequency=("claimed_days", lambda s: s.notna().mean()),
            pct_stale_vs_claim=("stale_vs_claim", "sum"),
            median_days_since_update=("days_since_update", "median"),
            pct_not_updated_30d=("days_since_update", lambda s: (s > 30).mean())).reset_index()
        claimed = q.groupby("city")["claimed_days"].apply(lambda s: s.notna().sum())
        rq3["pct_stale_vs_claim"] = (rq3["pct_stale_vs_claim"] / rq3["city"].map(claimed).clip(lower=1))
        for c in ["pct_no_usable_description", "pct_with_claimed_frequency", "pct_stale_vs_claim", "pct_not_updated_30d"]:
            rq3[c] = (100 * rq3[c]).round(1)
        rq3.to_csv(rd / "rq3_quality_by_city.csv", index=False)
        summary["rq3"] = {
            "pct_no_usable_description": round(100 * float(q["no_usable_description"].mean()), 1),
            "pct_not_updated_in_30_days": round(100 * float((q["days_since_update"] > 30).mean()), 1),
            "pct_stale_vs_claimed_frequency": round(100 * float(q.loc[q["claimed_days"].notna(), "stale_vs_claim"].mean()), 1)
            if q["claimed_days"].notna().any() else None,
            "baseline_2013_pct_never_modified_in_30_days": base["pct_tables_never_modified_30d"],
        }
        if has_prof:
            sparse = sql(spark, """
                SELECT dataset_id, SUM(n_null) / SUM(n_rows) AS sparseness FROM fact_profile GROUP BY dataset_id""")
            summary["rq3"]["nyc_pct_tables_sparseness_le_0.1"] = round(100 * float((sparse["sparseness"] <= 0.1).mean()), 1)
            summary["rq3"]["baseline_2013_pct_sparseness_le_0.1"] = base["pct_tables_sparseness_0_to_0.1"]
            empty_cols = sql(spark, "SELECT dataset_id, AVG(CASE WHEN null_share > 0.9 THEN 1.0 ELSE 0.0 END) AS s FROM fact_profile GROUP BY dataset_id")
            summary["rq3"]["nyc_pct_tables_mostly_empty_columns"] = round(100 * float((empty_cols["s"] > 0.5).mean()), 1)
            sparse.to_csv(rd / "rq3_nyc_sparseness.csv", index=False)

        # ---------------- RQ4: joinability ----------------
        clusters = pd.read_csv(rd / "schema_similarity_clusters.csv")
        save(alt.Chart(clusters, title="Schema similarity: % of initial clusters remaining (2014 Fig. 10 method)")
             .mark_line(point=True).encode(x=alt.X("threshold:Q", scale=alt.Scale(reverse=True), title="Jaccard threshold"),
                                           y=alt.Y("pct_initial_clusters_remaining:Q", title="% clusters remaining"),
                                           color=alt.Color("city:N", title=None))
             .properties(width=FIG_W, height=FIG_H), "rq4_schema_clusters")
        at1 = clusters[clusters["threshold"] == 1.0].set_index("city")["pct_initial_clusters_remaining"]
        summary["rq4"] = {"pct_clusters_remaining_at_sim1": at1.to_dict(),
                          "baseline_2013_pct_clusters_remaining_at_sim1": base["pct_clusters_remaining_at_sim1"]}
        if has_join:
            j = sql(spark, "SELECT * FROM fact_join")
            meth = []
            for m, col in [("name (2014)", "found_by_name"), ("value containment (LSH Ensemble)", "found_by_value"),
                           ("normalized values", "found_by_normalized")]:
                s = j[j[col]]
                meth.append({"method": m, "candidate_pairs": len(s),
                             "exact_containment_ge_t": int((s["value_joinable"] | s["norm_joinable"]).sum()),
                             "pct_confirmed_by_values": round(100 * float((s["value_joinable"] | s["norm_joinable"]).mean()), 1) if len(s) else None})
            meth = pd.DataFrame(meth)
            meth.to_csv(rd / "rq4_join_methods.csv", index=False)
            true_val = j[j["value_joinable"] | j["norm_joinable"]]
            summary["rq4"].update({
                "column_pairs_value_joinable": int(len(true_val)),
                "pct_value_joins_with_different_names": round(100 * float((~true_val["names_equal"]).mean()), 1) if len(true_val) else None,
                "pct_name_matches_without_value_overlap": round(100 * float((~(j.loc[j["found_by_name"], "value_joinable"] | j.loc[j["found_by_name"], "norm_joinable"])).mean()), 1),
                "joins_only_after_normalization": int((j["norm_joinable"] & ~j["value_joinable"]).sum()),
            })
            jt = true_val.assign(key_type=true_val["type_a"].fillna("other")).groupby("key_type").size()
            jt = jt.rename("n_pairs").reset_index().sort_values("n_pairs", ascending=False)
            jt.to_csv(rd / "rq4_join_key_types.csv", index=False)
            save(alt.Chart(meth, title="NYC: candidate pairs per method and share confirmed by values").mark_bar(color="#1f6feb")
                 .encode(y=alt.Y("method:N", title=None), x=alt.X("candidate_pairs:Q", title="Candidate column pairs"),
                         tooltip=["pct_confirmed_by_values"]).properties(width=FIG_W, height=120), "rq4_methods")
            edges = pd.read_parquet(snap / "joins" / "dataset_edges.parquet")
            deg = pd.concat([edges["dataset_a"], edges["dataset_b"]]).value_counts()
            n_tables = int(sql(spark, "SELECT COUNT(DISTINCT dataset_id) AS n FROM fact_profile")["n"][0])
            summary["rq4"].update({"nyc_tables_profiled": n_tables, "nyc_dataset_edges": int(len(edges)),
                                   "nyc_pct_tables_joinable_to_another": round(100 * len(deg) / max(1, n_tables), 1),
                                   "nyc_median_degree_of_joinable_tables": float(deg.median()) if len(deg) else 0})
            names = dict(zip(q["id"], sql(spark, "SELECT id, name FROM dim_dataset").set_index("id").reindex(q["id"])["name"]))
            graph = {"nodes": [{"id": d, "name": names.get(d, d), "degree": int(k)} for d, k in deg.items()],
                     "links": [{"source": r.dataset_a, "target": r.dataset_b, "weight": int(r.n_column_pairs)}
                               for r in edges.itertuples()]}
            (rd / "nyc_join_graph.json").write_text(json.dumps(graph))

        # ---------------- RQ5: use ----------------
        u = q.copy()
        u["views"] = pd.to_numeric(u["page_views_total"], errors="coerce")
        u["downloads"] = pd.to_numeric(u["download_count"], errors="coerce")
        summary["rq5"] = {
            # Socrata reports lifetime totals (up to 12+ years, incl. automated traffic), so they are
            # not comparable with the 2013 counts; last month's views are the fairer comparison.
            "pct_tables_views_gt_100": round(100 * float((u["views"] > 100).mean()), 1),
            "pct_tables_views_last_month_gt_100": round(100 * float(
                (pd.to_numeric(u["page_views_last_month"], errors="coerce") > 100).mean()), 1),
            "median_views_last_month": float(pd.to_numeric(u["page_views_last_month"], errors="coerce").median()),
            "median_downloads_total": float(u["downloads"].median()),
            "pct_tables_downloads_lt_100": round(100 * float((u["downloads"] < 100).mean()), 1),
            "baseline_2013_pct_views_gt_100": base["pct_tables_views_gt_100"],
            "baseline_2013_pct_downloads_lt_100": base["pct_tables_downloads_lt_100"],
            "spearman": {},
        }
        if has_join:
            u["join_degree"] = u["id"].map(deg).fillna(0)
        for feat in ["desc_words", "days_since_update", "n_columns"] + (["join_degree"] if has_join else []):
            sub = u if feat != "join_degree" else u[u["id"].isin(set(sql(spark, "SELECT DISTINCT dataset_id FROM fact_profile")["dataset_id"]))]
            for target in ["views", "downloads"]:
                d = sub[[feat, target]].dropna()
                if len(d) > 10:
                    rho, p = spearmanr(d[feat], d[target])
                    summary["rq5"]["spearman"][f"{feat}~{target}"] = {"rho": round(float(rho), 3), "p": float(p), "n": len(d)}
        pd.DataFrame([{"pair": k, **v} for k, v in summary["rq5"]["spearman"].items()]).to_csv(rd / "rq5_correlations.csv", index=False)

        (rd / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        prov.update(figures=sorted(p.name for p in (rd / "figures").glob("*.svg")))
        print(json.dumps(summary, indent=2, default=str)[:3000])
    spark.stop()


if __name__ == "__main__":
    main()
