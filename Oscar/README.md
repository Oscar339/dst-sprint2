# Oscar

Working notebooks, scratch and dead ends. Not marked directly — this is the
evidence of contribution the brief asks for. The tidied versions are in
`report/02-Data.ipynb` and `report/05-Scaling.ipynb`.

Reading order for my part (data and scaling):

1. `PLAN.md` — the project pitch: question, data, model and plan
2. `01-Planning.ipynb` — the data-feasibility check: can free Yahoo prices
   label EDGAR-CORPUS? (No: 26% coverage and survivorship bias), and the
   other sources considered
3. `02-Merge-Kogan-EDGAR.ipynb` — downloads the Kogan corpus, streams
   EDGAR-CORPUS and joins them
4. `03-Item7-Source.ipynb` — chooses which copy of Item 7 FinBERT reads
5. `04-Volatility-Checking.ipynb` — checks the volatility labels and saves the
   text flags
6. `05-Scaling.ipynb` — the first FinBERT speed tests and scaling working
7. `01-Introduction.ipynb` — the numbers and figure for the report's
   introduction

| File | What it is |
|---|---|
| `extract_finbert.py` | FinBERT reads every report, saved in resumable shards (about 12 hours on a laptop GPU) |
| `build_dataset.py` | stacks the shards into `dataset.csv` and the embedding arrays |
| `make_handover.py` | packs those into the single `data/processed/data.pkl` handed to the group |
| `scale_sources.py` | sources the numbers for the scaling ladder in `report/05-Scaling.ipynb` §6 |
| `intro_numbers.py` | the numbers quoted in `01-Introduction.ipynb` |
| `Report-Draft.md` | an early Markdown draft of the report, **superseded** by `report/01-Report.tex` |
| `SUPPLEMENT-HANDOVER.md` | the spec used to build supplement notebooks 03, 04 and 06 with AI assistance (written before 05 and 06 swapped numbers) |
| `supplement-notes.md` | the claim-by-claim check of the report against the supplement (same numbering caveat: its "05" is now `06-Results`, "06" is now `05-Scaling`) |
