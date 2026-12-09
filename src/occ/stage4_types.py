"""Stage 4: annotate semantic types with an LLM on a seeded sample of columns.

For a seeded random sample of profiled NYC columns we ask a small Claude model
to pick one type from the shared vocabulary (detectors.VOCAB), given the
dataset name, the column name and up to 15 sample values. Every response is
cached in results/llm_cache.jsonl, which is committed, so a rerun from a clean
clone reproduces the same labels without calling the API.

It also writes the hand-labeling sheet for the type evaluation.

Outputs:
  data/snapshot=<id>/types/column_types.parquet   regex / datamart / llm type per column
  results/llm_cache.jsonl                         cached LLM responses
  labels/types_to_label.csv                       sheet to fill in by hand
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import pandas as pd

from occ.common import ROOT, load_config, provenance, results_dir, snapshot_dir
from occ.detectors import VOCAB

PROMPT = """You annotate columns of open government tables with a semantic type.

Dataset: {dataset}
Column name: {column}
Sample values: {values}

Choose exactly one type from this list:
{vocab}

Guidance: borough means a New York City borough; bbl is a 10-digit borough-block-lot tax lot id; bin is a 7-digit building id; identifier is any other id or code; category is a small set of labels; count is a non-negative integer count; measure is any other number; free_text is sentences or long descriptions.

Answer with only a JSON object: {{"type": "<one type from the list>"}}"""


def cache_path():
    return results_dir() / "llm_cache.jsonl"


def load_cache() -> dict:
    p = cache_path()
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["key"]] = r
    return out


def annotate(client, model: str, prompt: str) -> dict:
    resp = client.messages.create(
        model=model, max_tokens=1024, output_config={"effort": "low"},
        messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    t = "other"
    if resp.stop_reason == "end_turn":
        try:
            start, end = text.index("{"), text.rindex("}") + 1
            t = json.loads(text[start:end]).get("type", "other")
        except (ValueError, json.JSONDecodeError):
            t = "other"
    if t not in VOCAB:
        t = "other"
    return {"type": t, "raw": text[:300], "stop_reason": resp.stop_reason,
            "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--no-llm", action="store_true", help="use only cached responses")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    s4, ev = cfg["stage4_types"], cfg["evaluation"]
    snap = snapshot_dir(cfg)
    prof = pd.read_parquet(snap / "profile" / "column_profile.parquet")
    assets = pd.read_parquet(snap / "metadata" / "assets.parquet")[["id", "name"]].rename(
        columns={"id": "dataset_id", "name": "dataset_name"})
    prof = prof.merge(assets.drop_duplicates("dataset_id"), on="dataset_id", how="left")
    out = snap / "types"
    out.mkdir(exist_ok=True)

    # One seeded sample is shared by the LLM and the hand labels, so all three
    # annotators (rules, datamart-profiler, LLM) are scored on the same columns.
    nonempty = prof[prof["n_distinct"] > 0]
    n = max(s4["llm_columns"], ev["type_label_sample"])
    sample = nonempty.sample(n=min(n, len(nonempty)), random_state=s4["seed"]).copy()

    cache = load_cache()
    client = None
    with provenance(cfg, "stage4_types", model=s4["llm_model"]) as prov:
        llm_types, in_tok, out_tok, calls, cached = [], 0, 0, 0, 0
        for r in sample.itertuples():
            vals = json.loads(r.examples)[: s4["values_per_column"]]
            prompt = PROMPT.format(dataset=r.dataset_name, column=r.column_name,
                                   values=json.dumps(vals), vocab=", ".join(VOCAB))
            key = hashlib.sha256(f"{s4['llm_model']}\n{prompt}".encode()).hexdigest()[:20]
            if key in cache:
                res = cache[key]
                cached += 1
            elif args.no_llm:
                llm_types.append(None)
                continue
            else:
                try:
                    if client is None:
                        import anthropic
                        client = anthropic.Anthropic()
                    res = annotate(client, s4["llm_model"], prompt)
                except Exception as e:  # missing credentials, network, rate limit
                    print(f"  LLM call failed ({type(e).__name__}: {e}); continuing without LLM types")
                    args.no_llm = True
                    llm_types.append(None)
                    continue
                res["key"] = key
                cache[key] = res
                calls += 1
                with open(cache_path(), "a") as f:
                    f.write(json.dumps(res) + "\n")
            in_tok += res.get("input_tokens", 0)
            out_tok += res.get("output_tokens", 0)
            llm_types.append(res["type"])
        sample["llm_type"] = llm_types

        types = prof[["column_uid", "dataset_id", "column_name", "regex_type", "datamart_type"]].merge(
            sample[["column_uid", "llm_type"]], on="column_uid", how="left")
        types.to_parquet(out / "column_types.parquet", index=False)

        # Hand-labeling sheet: same columns, annotator outputs hidden in other columns
        # so they can be covered while labeling. Existing labels are kept.
        lab = sample.head(ev["type_label_sample"])[
            ["column_uid", "dataset_name", "column_name", "examples"]].copy()
        lab["true_type"] = ""
        lab["true_type_second_pass"] = ""
        p = ROOT / "labels" / "types_to_label.csv"
        p.parent.mkdir(exist_ok=True)
        if p.exists():
            old = pd.read_csv(p, dtype=str, keep_default_na=False)
            keep = old.set_index("column_uid")[["true_type", "true_type_second_pass"]]
            lab = lab.set_index("column_uid")
            lab.update(keep)
            lab = lab.reset_index()
        lab.to_csv(p, index=False)

        # Haiku 5.5 list price: $0.10 / $0.50 per million input / output tokens.
        cost = in_tok / 1e6 * 0.10 + out_tok / 1e6 * 0.50
        prov.update(n_sampled=len(sample), llm_calls=calls, llm_cached=cached,
                    llm_typed=int(sample["llm_type"].notna().sum()),
                    input_tokens=in_tok, output_tokens=out_tok, est_cost_usd=round(cost, 4))
        print(f"  LLM-typed {prov['llm_typed']} columns ({calls} new calls, {cached} cached), est ${cost:.4f}")


if __name__ == "__main__":
    main()
