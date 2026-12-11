"""Score the automatic steps against the hand labels in labels/.

labels/types_to_label.csv       fill `true_type` (one type from detectors.VOCAB);
                                fill `true_type_second_pass` for a subset a week later.
labels/join_pairs_to_label.csv  fill `is_join` with y or n.

Writes results/evaluation.json and results/eval_*.csv. Rows left blank are skipped.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from occ.common import ROOT, load_config, provenance, results_dir, snapshot_dir
from occ.detectors import VOCAB

# date and datetime are scored as one class: the 2014 study did not separate them.
COARSE = {"datetime": "date"}


def c(t):
    return COARSE.get(t, t)


def eval_types(cfg) -> dict | None:
    p = ROOT / "labels" / "types_to_label.csv"
    if not p.exists():
        return None
    lab = pd.read_csv(p, dtype=str, keep_default_na=False)
    lab = lab[lab["true_type"].str.strip() != ""]
    if lab.empty:
        return None
    bad = sorted(set(lab["true_type"]) - set(VOCAB))
    types = pd.read_parquet(snapshot_dir(cfg) / "types" / "column_types.parquet")
    d = lab.merge(types, on="column_uid", how="left")
    out = {"n_labeled": len(d), "unknown_label_values": bad, "accuracy": {}, "per_type": []}
    for m in ["regex_type", "datamart_type", "llm_type"]:
        s = d[d[m].notna()]
        if len(s):
            out["accuracy"][m] = round(float((s[m].map(c) == s["true_type"].map(c)).mean()), 3)
    # Fairer score: only columns whose true type the annotator can output at all
    # (datamart-profiler has no count, money, percentage or NYC-specific types).
    out["accuracy_on_own_vocabulary"] = {}
    for m in ["regex_type", "datamart_type", "llm_type"]:
        if types[m].notna().any():
            can = set(types[m].dropna().map(c))
            s = d[d[m].notna() & d["true_type"].map(c).isin(can)]
            out["accuracy_on_own_vocabulary"][m] = {
                "n": len(s), "accuracy": round(float((s[m].map(c) == s["true_type"].map(c)).mean()), 3)}
    for t, g in d.groupby(d["true_type"].map(c)):
        row = {"true_type": t, "n": len(g)}
        for m in ["regex_type", "datamart_type", "llm_type"]:
            s = g[g[m].notna()]
            row[m] = round(float((s[m].map(c) == t).mean()), 3) if len(s) else None
        out["per_type"].append(row)
    pd.DataFrame(out["per_type"]).to_csv(results_dir() / "eval_types_per_type.csv", index=False)
    twice = lab[lab["true_type_second_pass"].str.strip() != ""]
    if len(twice):
        out["self_agreement"] = {"n": len(twice), "agreement": round(float(
            (twice["true_type"].map(c) == twice["true_type_second_pass"].map(c)).mean()), 3)}
    return out


def eval_joins(cfg) -> dict | None:
    p = ROOT / "labels" / "join_pairs_to_label.csv"
    if not p.exists():
        return None
    lab = pd.read_csv(p, dtype=str, keep_default_na=False)
    lab = lab[lab["is_join"].str.strip().str.lower().isin(["y", "n", "yes", "no"])]
    if lab.empty:
        return None
    lab["truth"] = lab["is_join"].str.lower().str.startswith("y")
    for m in ["found_by_name", "found_by_value", "found_by_normalized"]:
        lab[m] = lab[m].str.lower() == "true"
    pooled_true = int(lab["truth"].sum())
    out = {"n_labeled": len(lab), "n_true_joins": pooled_true, "methods": []}
    for m in ["found_by_name", "found_by_value", "found_by_normalized"]:
        s = lab[lab[m]]
        tp = int((s["truth"]).sum())
        out["methods"].append({
            "method": m.replace("found_by_", ""), "n_proposed": len(s),
            "precision": round(tp / len(s), 3) if len(s) else None,
            "recall_vs_pooled": round(tp / pooled_true, 3) if pooled_true else None})
    true = lab[lab["truth"]]
    if len(true):
        out["pct_true_joins_missed_by_name_matching"] = round(100 * float((~true["found_by_name"]).mean()), 1)
        out["pct_true_joins_missed_by_raw_value_matching"] = round(100 * float((~true["found_by_value"]).mean()), 1)
    pd.DataFrame(out["methods"]).to_csv(results_dir() / "eval_join_methods.csv", index=False)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    with provenance(cfg, "evaluate") as prov:
        res = {"types": eval_types(cfg), "joins": eval_joins(cfg)}
        (results_dir() / "evaluation.json").write_text(json.dumps(res, indent=2))
        prov.update(types_labeled=(res["types"] or {}).get("n_labeled", 0),
                    joins_labeled=(res["joins"] or {}).get("n_labeled", 0))
        print(json.dumps(res, indent=2))
        if not res["types"] or not res["joins"]:
            print("\n  Some label files are still empty: fill labels/*.csv by hand, then rerun this step.")


if __name__ == "__main__":
    main()
