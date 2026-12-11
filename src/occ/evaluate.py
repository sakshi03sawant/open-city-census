"""Score the automatic steps against the hand labels in labels/.

labels/types_to_label.csv       fill `true_type` (one type from detectors.VOCAB);
                                fill `true_type_second_pass` for a subset a week later.
labels/join_pairs_to_label.csv  fill `is_join` with y or n.

Writes results/evaluation.json and results/eval_*.csv. Rows left blank are skipped.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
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
    out["weighted"] = weighted_join_estimates(cfg, lab)
    rows = []
    for r in out["methods"]:
        w = out["weighted"]["methods"].get(r["method"], {}) if out["weighted"] else {}
        rows.append({**r, **{f"weighted_{k}": v for k, v in w.items()}})
    pd.DataFrame(rows).to_csv(results_dir() / "eval_join_methods.csv", index=False)
    return out


METHODS = ["found_by_name", "found_by_value", "found_by_normalized"]


def _estimates(lab: pd.DataFrame) -> dict:
    t = lab["w"] * lab["truth"]
    total_true = t.sum()
    res = {}
    for m in METHODS:
        f = lab[m]
        res[m.replace("found_by_", "")] = (float(t[f].sum() / lab["w"][f].sum()), float(t[f].sum() / total_true))
    return res


def weighted_join_estimates(cfg, lab: pd.DataFrame, n_boot: int = 2000, seed: int = 11) -> dict | None:
    """Precision and recall over all candidate pairs, not just the labeled sample.

    The labeled pairs were drawn evenly from the three methods, so pairs found by
    name are over-represented compared with the population of candidate pairs.
    Each pair belongs to one stratum (which methods found it); weighting every
    labeled pair by population size / sample size of its stratum gives
    Horvitz-Thompson style estimates. A stratified bootstrap gives 95% intervals.
    """
    p = snapshot_dir(cfg) / "joins" / "column_pairs.parquet"
    if not p.exists():
        return None
    pairs = pd.read_parquet(p, columns=METHODS)
    key = lambda d: d[METHODS].astype(int).astype(str).agg("".join, axis=1)
    pop = key(pairs).value_counts()
    lab = lab.copy()
    lab["stratum"] = key(lab)
    smp = lab["stratum"].value_counts()
    lab["w"] = lab["stratum"].map(pop / smp)
    point = _estimates(lab)
    rng = np.random.default_rng(seed)
    groups = [g for _, g in lab.groupby("stratum")]
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        b = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])
        if not b["truth"].any():
            continue
        for k, v in _estimates(b).items():
            boots[k].append(v)
    methods = {}
    for k, (prec, rec) in point.items():
        arr = np.array(boots[k])
        pl, ph = np.nanpercentile(arr[:, 0], [2.5, 97.5])
        rl, rh = np.nanpercentile(arr[:, 1], [2.5, 97.5])
        methods[k] = {"precision": round(prec, 3), "precision_ci95": [round(float(pl), 3), round(float(ph), 3)],
                      "recall": round(rec, 3), "recall_ci95": [round(float(rl), 3), round(float(rh), 3)]}
    return {"n_candidate_pairs": int(len(pairs)),
            "strata": {s: {"population": int(pop.get(s, 0)), "labeled": int(smp.get(s, 0))} for s in sorted(pop.index)},
            "est_share_of_candidates_that_are_joins": round(float((lab["w"] * lab["truth"]).sum() / lab["w"].sum()), 3),
            "methods": methods}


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
