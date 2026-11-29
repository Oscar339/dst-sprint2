# Data Science Toolbox — Sprint 2: Data at Scale (Neural Networks)

Assessed Sprint 2 for [Data Science Toolbox](https://dsbristol.github.io/dst/)
(MATHM0029, University of Bristol, 2026-27). Brief:
[Assessment2.pdf](https://dsbristol.github.io/dst/assets/assessments/Assessment2.pdf).
Laid out after the unit's
[example project](https://github.com/dsbristol/dst_example_project), as were
[Sprint 0](https://github.com/Oscar339/dst-sprint0) and
[Sprint 1](https://github.com/Oscar339/dst-sprint1).

**Deadline: Wednesday 2 December 2026, 12:00 (week 11).**
Group content is final by **Monday 30 November, 12:00** (48 hours before), so
each of us can write the individual reflection.

## The task

Choose an application domain and apply **neural networks** in a way that would
scale to a deployable data-science solution: (a) pick a scientific / analysis
question, (b) find out how the model performs computationally, and (c) apply it
to answer the question. It must run on a laptop or Colab, but we must argue how
it would work if the data grew by a **factor of 1000**, and that it would make
efficient use of high-performance resources (GPUs, clusters) at that scale.

Credit goes to the implementation (beyond off-the-shelf, multiple
implementations, the maths of our choices), the application (a well-chosen and
well-documented dataset, compared with a "real" data-science setting), the
correctness of the methods, and the robustness of the conclusions.

## Project Group

* **Oscar Butler** — proposed the question and data (`Oscar/PLAN.md`); built
  the dataset by joining Kogan et al.'s corpus to EDGAR-CORPUS, choosing the
  Item 7 source and checking the labels; ran FinBERT over every report (about
  12 hours on a laptop GPU) and handed the vectors to the group as
  `data.pkl`; ran the scaling experiments; assembled the LaTeX report.
* **Alex Robinson** — wrote the shared scoring code (baselines, paired
  bootstrap, level/spread split); built the ridge baseline with map/reduce
  sums, the attention network, the second encoder (Yang et al.'s FinBERT) and
  fine-tuning; ran all the Colab T4 training runs and timings.
* **Louis Mulryan** — built the MLPs on word counts and on FinBERT vectors,
  including gated MLPs, the Huber loss, and within-year against pooled
  versions.

Equity: equal, a third each.

### Who wrote which part of the report

`report/01-Report.pdf` is written as a single paper, so authorship is recorded
here rather than in the report.

| Section | Author |
|---|---|
| 1 Introduction | Oscar Butler |
| 2 Data | Oscar Butler |
| 3 Methods: scoring, linear baseline, attention network, second encoder, fine-tuning | Alex Robinson |
| 4 Neural models for volatility prediction (the MLPs) | Louis Mulryan |
| 5 Results | Alex Robinson, Louis Mulryan |
| 6 Computational cost and scaling | Oscar Butler (using Alex's Colab T4 timings) |
| 7 Discussion and conclusion | Alex Robinson |

### Whose work each supplement notebook shows

| Notebook | Whose work | Working notebooks it draws on |
|---|---|---|
| `02-Data` | Oscar Butler | `Oscar/02-Merge-Kogan-EDGAR`, `03-Item7-Source`, `04-Volatility-Checking`, `extract_finbert.py`, `build_dataset.py` |
| `03-FinBERT-Models` | Alex Robinson | `Alex/` notebooks 02–05b (ridge, attention, Yang encoder, fine-tuning) and `scoring.py` |
| `04-MLP` | Louis Mulryan | `Louis/08-Neural-Models-Combined-Alligned` |
| `05-Scaling` | Oscar Butler, with Alex Robinson's Colab T4 timings | `Oscar/05-Scaling`, `scale_sources.py`; `Alex/04-Second-encoder`, `05-Fine-tuning` timings |
| `06-Results` | all three | the saved results of 03 and 04 |

## Domain and data

**Question:** does the text of a company's annual report (its 10-K) help
predict how volatile its share price will be over the next 12 months, beyond
what last year's volatility already tells us?

* **Kogan et al. (2009) 10-K Corpus** — 30,465 10-K reports filed 1996–2006,
  with Item 7 (Management's Discussion and Analysis) and, for each report, the
  log volatility of the share price over the 12 months before and after
  filing. The labels come from CRSP, which keeps companies after they are
  delisted, so the data has no survivorship bias.
* **EDGAR-CORPUS (Loukas et al., 2021)** — the full text of 10-Ks from 1993 to
  2020. We take Item 1 (Business) and a second copy of Item 7 from it, joined
  to Kogan on the company's SEC number (CIK) and filing year.
* After the join and checks, **27,142 reports** remain (10.9% excluded,
  mostly reports with no EDGAR-CORPUS match). Test years are 2001–2006, each
  predicted from the years before it (`data/output/splits.csv`).
* Each report's text is turned into vectors by two pretrained FinBERT models,
  [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) (Araci, 2019)
  and [yiyanghkust/finbert-pretrain](https://huggingface.co/yiyanghkust/finbert-pretrain)
  (Yang et al., 2020).

Why this data and not others, and every join and check, is in
`report/02-Data.ipynb` and section 2 of the report.

## Reading order

All report content is in `report/`, numbered `NN-Name.ext` in reading order.
`01-Report.pdf` is the report; the notebooks after it are the supplement,
which the report cites as "(Supplement: *notebook*, §n)".

1. `01-Report.pdf` — the report (source `01-Report.tex`, references in
   `references.bib`).
2. `02-Data.ipynb` (Oscar) — the data, how it was joined and checked, and the
   shared train/test years (`data/output/splits.csv`), which later notebooks
   load.
3. `03-FinBERT-Models.ipynb` (Alex) — the shared scoring, the linear baseline,
   the attention network, the second encoder and fine-tuning. The GPU runs are
   in `Alex/`; this notebook redraws their saved results.
4. `04-MLP.ipynb` (Louis) — the MLPs on word counts and FinBERT vectors,
   from `Louis/08-Neural-Models-Combined-Alligned.ipynb`.
5. `05-Scaling.ipynb` (Oscar, with Alex's Colab T4 timings) — FinBERT's speed
   on CPU, laptop GPU and T4, the full runs against the speed tests, and what
   1000× more data would take. Redraws from the saved timings in
   `data/output/scaling-*.csv`; set `MEASURE = True` to re-time.
6. `06-Results.ipynb` (combined) — every model compared on the same test
   reports.

Each notebook downloads the data it needs (about 2.3 GB in all) from the
repository's [`data-v1` release](https://github.com/Oscar339/dst-sprint2/releases/tag/data-v1)
into `data/processed/`. Every notebook runs on a laptop in a few minutes. The
long GPU runs (FinBERT reading the reports, network training, fine-tuning)
are not repeated: each notebook names the working notebook that ran them and
loads the saved results from `data/output/`.

### Requirements

Python 3.13. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Neural networks use [PyTorch](https://pytorch.org/). It runs on CPU; it uses a
GPU (CUDA, or Apple `mps`) automatically where the notebook supports it.

The data is not committed. The notebooks download the built files from the
`data-v1` release and check each against its SHA-256. To rebuild them from the
raw sources instead (a 14 GB stream of EDGAR-CORPUS, then about 11 hours of
FinBERT on a GPU), follow the steps listed at the top of
`report/02-Data.ipynb`. Any manual step is stated in the notebook where it
happens.

## Evidence

Each member's working, including dead ends, is in their own folder:

* `Oscar/` — the data build, FinBERT extraction and scaling experiments.
* `Alex/` — the scoring code, ridge, attention network, Yang encoder and
  fine-tuning, including the Colab runs.
* `Louis/` — the MLP experiments; `08-Neural-Models-Combined-Alligned` is the final
  version.

## References

The report's full list is in `report/references.bib`.

### Data

* Kogan, S., Levin, D., Routledge, B. R., Sagi, J. S. and Smith, N. A. (2009).
  Predicting Risk from Financial Reports with Regression. *NAACL-HLT 2009*.
  Corpus: <https://www.cs.cmu.edu/~ark/10K/>.
* Loukas, L., Fergadiotis, M., Androutsopoulos, I. and Malakasiotis, P. (2021).
  EDGAR-CORPUS: Billions of Tokens Make The World Go Round. *Third Workshop on
  Economics and Natural Language Processing*.
  Data: <https://huggingface.co/datasets/eloukas/edgar-corpus>.

### Models and methods

* Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained
  Language Models. <https://arxiv.org/abs/1908.10063>.
* Yang, Y., Uy, M. C. S. and Huang, A. (2020). FinBERT: A Pretrained Language
  Model for Financial Communications. <https://arxiv.org/abs/2006.08097>.
* Devlin, J., Chang, M.-W., Lee, K. and Toutanova, K. (2019). BERT:
  Pre-training of Deep Bidirectional Transformers for Language Understanding.
  *NAACL-HLT 2019*.
* Ilse, M., Tomczak, J. M. and Welling, M. (2018). Attention-based Deep
  Multiple Instance Learning. *ICML 2018*.
* Dean, J. and Ghemawat, S. (2004). MapReduce: Simplified Data Processing on
  Large Clusters. *OSDI 2004*.

### Analogous results

* Kogan et al. (2009), above: the original text-to-volatility benchmark, which
  we reproduce for 2006.
* Xia, B., Rawte, V. D., Zaki, M. J. and Gupta, A. (2022). FETILDA: An
  Effective Framework for Fin-tuned Embeddings for Long Financial Text
  Documents. <https://arxiv.org/abs/2206.06952>.
