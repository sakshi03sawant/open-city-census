# Open City Census: Open Urban Data in 2026

CS-GY 9223 E Data Engineering, Fall 2026. Project 5: *Open Urban Data, Understanding the Landscape*.
Team **Open City Census** (Project Group 11): Sakshi Sawant.

This project redoes the 2014 study by Barbosa et al.,
[*Structured Open Urban Data: Understanding the Landscape*](https://doi.org/10.1089/big.2014.0020),
with 2026 data and newer methods. It measures how the 20 city portals of that
study have changed, what their data contains, and how much of it can be joined.
It compares three ways of finding joins: attribute-name matching (the 2014 method),
value containment with MinHash and LSH Ensemble (a containment-search method in the same family as Lazo), and matching on
normalized values.

## Research questions

1. **Size and growth.** How many datasets, rows and columns does each portal hold now, and how has that changed since 2013? What share are derived views?
2. **Content.** Which categories and semantic types dominate? What share of tables have spatial or temporal attributes?
3. **Quality and freshness.** How many datasets lack a usable description, have mostly empty columns, or are updated less often than their metadata claims?
4. **Joinability.** How many pairs can be joined, and how do name matching, value containment and normalized-value matching compare? What share of real joins does name matching miss?
5. **Use.** Do views and downloads relate to description quality, freshness or joinability?

## First findings (snapshot of December 9, 2026)

The full numbers are in [`results/summary.json`](results/summary.json) and [`results/evaluation.json`](results/evaluation.json).

- **Portals.** 11 of the 20 portals from 2013 are still on Socrata. Boston moved to CKAN; Madison, Raleigh and Baltimore moved to ArcGIS Hub. Redmond now redirects to Socrata's own site, and De Leon, Wellington, Salt Lake City and Weatherford are offline.
- **Size.** The 11 remaining portals hold 7,067 tables, about as many as in 2013 (7,145), among 12,843 assets in all. Change is uneven: Austin, Oakland, Edmonton and New Orleans tripled their tables; Seattle and Kansas City lost over 80%. 30% of assets are derived views. 69% of tables have fewer than 20 columns.
- **Content.** 37% of tables have a spatial attribute in their metadata and 62% have a temporal one.
- **Quality.** 12% of tables have a description shorter than ten words. 76% of tables were not updated in the last 30 days (71% in 2013), and 31% are older than their stated update frequency allows.
- **Schemas.** Schemas are more distinct than in 2013. In NYC, 85% of schema clusters stay separate at similarity 1.0 (46% in 2013).
- **Joins (394 NYC tables, 5.0M rows).** Of the column pairs with value containment ≥ 0.8, 81% have different attribute names, so the 2014 name-based method would miss them. Conversely, 69% of attribute-name matches do not reach containment 0.8 on raw or normalized values. Normalizing values adds 1,476 joinable pairs. 71% of the sampled tables can be joined with at least one other sampled table.
- **Use.** Socrata now reports lifetime view and download totals. These have grown for up to twelve years and include automated traffic, so they cannot be compared with the 2013 numbers. Measured by views in the last month, 45% of tables had more than 100 views; in 2013, 43% had more than 100 views since publication, a different measure.

- **Evaluation (hand labels).** 200 NYC column pairs were labeled (122 real joins). The sample over-represents pairs found by name, so each pair is weighted to the population of 38,481 candidate pairs. Estimated precision / recall: attribute names 0.93 / 0.47, value containment 0.40 / 0.63, normalized values 0.40 / 0.75 (95% bootstrap intervals in [`results/evaluation.json`](results/evaluation.json)). Name matching finds fewer than half of the real joins. On 200 labeled columns, the rule-based types are 65% correct and datamart-profiler 31% (57% on the types it supports).

**Limitations.**
- Socrata timed out counting the rows of 522 very large tables. They are reported as "count timed out", and stage 2 estimates a lower bound on their size by probing offsets.
- The LLM type annotator runs only when Claude API credentials are available; its answers are then cached in `results/llm_cache.jsonl`. It was not run for the December 9 snapshot, so the type evaluation covers the rule-based annotator and datamart-profiler.

## Pipeline

```
1 crawl metadata ─► 2 download NYC tables ─► 3 profile columns (Spark) ─► 4 annotate types (rules, datamart-profiler, LLM)
                                                                                     │
                     7 evaluate vs hand labels ◄─ 6 analyze + figures (SparkSQL) ◄─ 5 find joinable pairs (Spark + LSH Ensemble)
```

| Stage | Module | What it does | Output |
|---|---|---|---|
| 1 | `occ.stage1_metadata` | Checks where each of the 20 portals of the 2014 study lives today; crawls every asset through the Socrata Discovery API; counts rows with SoQL | `metadata/{portals,assets,columns}.parquet` |
| 2 | `occ.stage2_download` | Seeded sample of NYC tabular datasets via the SODA CSV endpoint; large tables are sampled in seeded chunks | `content/nyc/*.parquet` |
| 3 | `occ.stage3_profile` | Spark job: null share, distinct counts, rule-based types, datamart-profiler types, distinct values of join-key columns | `profile/*.parquet` |
| 4 | `occ.stage4_types` | Claude (Haiku 5.5) types a seeded sample of columns; responses cached in `results/llm_cache.jsonl` | `types/column_types.parquet` |
| 5 | `occ.stage5_joins` | 2014-style schema similarity for all portals; name / value / normalized-value join discovery for NYC; exact containment for every candidate | `joins/*.parquet` |
| 6 | `occ.stage6_analyze` | Registers a star schema (`dim_portal`, `dim_dataset`, `dim_column`, `fact_profile`, `fact_type`, `fact_join`) and answers RQ1–RQ5 with SparkSQL; Vega-Lite figures | `results/` |
| 7 | `occ.evaluate` | Accuracy of the three type annotators and precision/recall of the three join methods against hand labels | `results/evaluation.json` |

Raw and intermediate data go under `data/snapshot=<id>/` (not committed). Small
result tables, figures, provenance records and the LLM cache are committed in `results/`.

## Reproduce

Requirements: Python 3.12, Java 17 (for Spark), about 5 GB of disk.

```bash
git clone <this repo> && cd open-city-census
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
./run.sh                 # all stages
./run.sh --from 3        # reuse the stored snapshot, rerun from stage 3
```

Settings are in `config.yaml`. `snapshot` fixes the snapshot id; sampling uses fixed seeds.

Optional environment variables:

* `SOCRATA_APP_TOKEN`: Socrata app token, for higher rate limits.
* Claude API credentials (`ant auth login` or `ANTHROPIC_API_KEY`) for stage 4. Without them stage 4 uses only the committed cache.

**What reproduces exactly.** Given the same stored snapshot, stages 3–7 are deterministic: the samples are seeded and the LLM answers come from the committed cache. Rerunning stages 1–2 against the live portals gives a new snapshot, because portals change daily.

**Provenance.** Each stage writes `results/provenance/<stage>.json` with the snapshot id, git commit, config hash, Python version, start and end time and runtime, plus stage-specific counts (for stage 4, LLM tokens and estimated cost).

### Running on the course Dataproc cluster

Stages 3, 5 and 6 are Spark jobs. On Dataproc, copy `data/snapshot=<id>/` to the cluster and run, for example:

```bash
PYTHONPATH=src spark-submit --master yarn --py-files src.zip -m occ.stage3_profile --master yarn
```

or start the module with `--master yarn` from a Python environment that has `pyspark`.

## Hand labels

`labels/types_to_label.csv` and `labels/join_pairs_to_label.csv` are produced by stages 4 and 5.
Fill `true_type` (one value of `occ.detectors.VOCAB`) and `is_join` (`y`/`n`) by hand, then run `./run.sh --from 7`.
To check labeling consistency, fill `true_type_second_pass` for a subset some days later without looking at the first pass.

## Repository layout

```
config.yaml              all settings, including the 20 cities and their 2013 counts
baseline/barbosa2014.yaml numbers reported in the 2014 paper
src/occ/                 pipeline stages, type detectors, shared helpers
labels/                  hand-label sheets
results/                 tables (csv/json), figures (svg/png/vega-lite), provenance
run.sh                   runs everything
```

## References

1. Barbosa, Pham, Silva, Vieira, Freire. Structured Open Urban Data: Understanding the Landscape. *Big Data* 2(3), 2014. Code: [ViDA-NYU/urban-data-study](https://github.com/ViDA-NYU/urban-data-study).
2. Fernandez, Min, Nava, Madden. Lazo: A Cardinality-Based Method for Coupled Estimation of Jaccard Similarity and Containment. ICDE 2019.
3. Zhu, Nargesian, Pu, Miller. LSH Ensemble: Internet-Scale Domain Search. PVLDB 9(12), 2016 (implemented in `datasketch`).
4. Dong et al. DeepJoin: Joinable Table Discovery with Pre-trained Language Models. PVLDB 16, 2023.
5. Castelo et al. Auctus: A Dataset Search Engine for Data Discovery and Augmentation. PVLDB 14, 2021 (`datamart-profiler`).
6. Feuer, Liu, Hegde, Freire. ArcheType: Column Type Annotation Using Large Language Models. PVLDB 17, 2024.
