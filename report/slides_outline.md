# Slides: Open Urban Data in 2026 (7 minutes)

The final deck is [open_city_census_slides.pptx](open_city_census_slides.pptx) (10 slides); its speaker notes supersede this early outline.

Figures are in `report/figures/`. Speaker notes run about 45 seconds per slide.

---

## 1. Title
**Open Urban Data in 2026: Revisiting the Landscape**
Team Open City Census: Sakshi Sawant. CS-GY 9223 E Data Engineering, Project 5.
GitHub: https://github.com/sakshi03sawant/open-city-census

*Notes:* "In 2014, Barbosa and colleagues studied the open data portals of 20 cities. I redid that study twelve years later with a Spark pipeline, and compared the 2014 way of finding joins with newer value-based methods."

---

## 2. Questions
- RQ1 Size and growth: what happened to the 20 portals?
- RQ2 Content: which types of data, and how much is spatial or temporal?
- RQ3 Quality: descriptions, freshness, empty values
- RQ4 Joinability: attribute names (2014) vs. value containment (Lazo-style) vs. normalized values
- RQ5 Use: what relates to views and downloads?

*Notes:* "The five questions follow the original paper, with RQ4 extended to new methods. Joinability matters most for integration, so it gets the most attention."

---

## 3. Pipeline
Seven stages, one config file, provenance on every output:
Crawl metadata → Download NYC sample → Profile (Spark) → Annotate types → Find joins (Spark + LSH Ensemble) → Analyze (SparkSQL star schema) → Evaluate vs. hand labels

*Notes:* "All 20 portals were crawled through the Socrata Discovery API. For NYC, I downloaded a seeded sample of 394 tables, 5 million rows. Spark profiles every column, computes MinHash signatures and runs the analysis as SQL over a star schema. Every stage records the snapshot, git commit, config hash and runtime."

---

## 4. What happened to the 20 portals (Table 1)
- 11 still on Socrata; 4 moved (Boston to CKAN; Madison, Raleigh, Baltimore to ArcGIS Hub); 4 offline; Redmond redirects to Socrata's own site
- 7,067 tables today vs. 7,145 in 2013 for the same cities (12,843 assets in all)
- Growth is uneven: Austin ×10, Oakland ×7.5; Seattle and Kansas City fewer than a third as many

*Notes:* "The 2014 study assumed one platform. Today, almost half the cities have moved or disappeared, so a single-platform census no longer covers the landscape."

---

## 5. Bigger tables, stale metadata (Figure: rq1_table_sizes)
- Tables under 1,000 rows: 49% (2013: 65%); over 1M rows: 6.6% (2013: 0.3%)
- Not updated in 30 days: 76% (2013: 71%)
- 31% are older than their stated update frequency allows
- 12% have a description under 10 words

*Notes:* "Tables are bigger, but freshness hasn't improved. A third of tables claim a frequency they don't keep."

---

## 6. Schemas are more distinct (Figure: rq4_schema_clusters)
- NYC: 85% of schema clusters stay separate at similarity 1.0 (2013: 46%)
- So name-based overlap suggests fewer integration opportunities than in 2013

*Notes:* "This replicates Figure 10 of the original paper. If you only look at attribute names, NYC looks far less integrable than in 2013. The next slide shows why that's misleading."

---

## 7. Names miss most value joins (Figure: rq4_methods)
- 38,481 candidate column pairs from 394 NYC tables
- 81% of value-contained pairs have different names: invisible to the 2014 method
- Normalizing values adds 1,476 joinable pairs
- Most joins go through council district, community board, census tract or ZIP code

*Notes:* "Value containment finds many joins that name matching cannot see. For example, a column called 'postcode' joins with one called 'zip'."

---

## 8. Evaluation against hand labels
200 labeled join pairs (122 real joins), weighted to all 38,481 candidate pairs:

| Method | Precision | Recall |
|---|---|---|
| Names (2014) | 0.93 | 0.47 |
| Value containment | 0.40 | 0.63 |
| Normalized values | 0.40 | 0.75 |

200 column types: rule-based 65% correct; datamart-profiler 31% overall, 57% on the types it supports.

*Notes:* "Weighted to all candidate pairs, name matching is almost always right but finds fewer than half of the real joins. Value methods find more, but six in ten of their proposals are coincidences."

---

## 9. Takeaways and limitations
- The landscape consolidated: table counts held steady overall, some cities tripled and others shrank, and 9 of 20 moved or vanished
- Metadata quality didn't improve
- Combine name and value methods for join discovery
- Limitations: NYC-only content sample; 522 row counts timed out; LLM annotator not run; one annotator for the labels
- Code and results: https://github.com/sakshi03sawant/open-city-census

*Notes:* "Thank you. Everything is reproducible from the repository with one command."
