# Data

Following the unit's practice:

* `data/raw/` — datasets exactly as published: downloaded, never edited.
  **Not committed.**
* `data/processed/` — anything derived, made by code (the joined dataset,
  FinBERT vectors, word counts). **Not committed.** The supplement notebooks
  download it from the repository's
  [`data-v1` release](https://github.com/Oscar339/dst-sprint2/releases/tag/data-v1)
  and check each file against its SHA-256; the steps at the top of
  `report/02-Data.ipynb` rebuild it from `data/raw/`.
* `data/output/` — final outputs, committed: figures, the shared train/test
  split (`splits.csv`), every model's scores and the timing results. Files
  are prefixed by the member whose working notebook made them (`alex-`,
  `louis-`, `scaling-`).

We commit the code that makes these files, not the raw or processed files
themselves (GitHub size limits, and binary data bloats the history). The same
goes for model weights: the FinBERT models are downloaded in code from
Hugging Face.

## Release `data-v1`

| File | Size | Contents | Needed by |
|---|---|---|---|
| `processed-small.zip` | 3.7 MB | `dataset.csv` (one row per report: IDs, labels, word counts, flags), the Kogan–EDGAR merge, the Item 7 source choice, text flags and S&P 500 prices | every notebook |
| `edgar-text.zip` | 722 MB | the matched EDGAR-CORPUS Item 1 and Item 7 text, one file per year | rebuilding FinBERT vectors |
| `data.pkl` | 1.6 GB | FinBERT chunk vectors for every report, as handed to the group | `03`, `04` reruns |
| `SHA256SUMS.txt` | — | checksums of the three files above | — |

## Datasets used

| Dataset | What we take from it | Source | Licence / terms | Cite |
|---|---|---|---|---|
| 10-K Corpus (Kogan et al., 2009) | 30,465 10-Ks filed 1996–2006: Item 7 text and log volatility over the 12 months before and after filing, computed from CRSP | <https://www.cs.cmu.edu/~ark/10K/> | free download for research, no login | Kogan et al. (2009) |
| EDGAR-CORPUS (Loukas et al., 2021) | Item 1, a second copy of Item 7, and Item 1A (only to count how often it exists), joined to Kogan on CIK and filing year | [eloukas/edgar-corpus](https://huggingface.co/datasets/eloukas/edgar-corpus) | Apache 2.0 | Loukas et al. (2021) |
| FinBERT, ProsusAI | pretrained model that turns text chunks into vectors | [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) | CC BY-NC-SA 4.0 | Araci (2019) |
| FinBERT, Yang et al. | second pretrained encoder | [yiyanghkust/finbert-pretrain](https://huggingface.co/yiyanghkust/finbert-pretrain) | none stated on the model card | Yang et al. (2020) |

After the join and checks, 27,142 reports remain (3,323, or 10.9%,
excluded; 2,179 of those have no EDGAR-CORPUS match). Every exclusion and
check is in `report/02-Data.ipynb`.

## Datasets considered

The brief gives credit for showing "there is no more appropriate data source in
your chosen category". The checks behind these decisions are in
`Oscar/01-Planning.ipynb` and `Oscar/PLAN.md`.

| Dataset | Source | Size | Why kept / rejected |
|---|---|---|---|
| Kogan et al. 10-K Corpus | CMU | ~350 MB | **Kept (labels and Item 7).** The only free 10-K dataset with volatility labels from CRSP, which keeps companies after they are delisted, and the paper's scores give a benchmark |
| EDGAR-CORPUS | Hugging Face | ~14 GB for our years | **Kept (Item 1).** Every 10-K 1993–2020 split into sections, but no prices, so it cannot be the main dataset alone |
| Yahoo Finance prices (`yfinance`) | Yahoo | — | **Rejected for labels.** Our test on 2004 filings matched Kogan's CRSP labels closely (correlation 0.99), but only 26% of reports could be labelled, and the companies lost were about 23% more volatile: survivorship bias on the very thing we predict |
| WRDS / CRSP | Bristol library subscription | — | Same price source as Kogan, but access is meant for Business and Economics masters students, and the data is licensed so cannot go in a public repo |
| Bloomberg, LSEG Workspace, S&P Capital IQ Pro | licensed terminals | — | Keep delisted companies, but licensed (not shareable) and slow to bulk-download |
| Stocks-Yearly-Sections10K | Hugging Face | — | Every 10-K section since 2001 with tickers, but downloads need a paid subscription, and no prices |
| NCCU extended 10-K corpus (Tsai & Wang), 1996–2013 | clip.csie.org/10K | — | Kogan's setup with more years and labels; the site's security certificate had expired so we could not download it |
| Earnings-call datasets (EC, Qin & Yang 2019; MAEC, Li et al. 2020) | papers' repos | small | Public text with volatility labels, but small, 2015–18 only, a different kind of text, and a later paper found most volatility windows misaligned |
