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

## The task, in one paragraph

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

Equity: _to be agreed_ (the brief asks for this).

### Who wrote which part

`report/01-Report.pdf` is written as a single paper, so authorship is recorded
here rather than in the report. _To be confirmed by all three of us._

| Part | Author |
|---|---|
| Report 1 Introduction | Oscar Butler |
| Report 2 Data | Oscar Butler |
| Report 3.1–3.4 Methods: scoring, linear baseline, attention network, second encoder | Alex Robinson |
| Report 3 Methods: the MLPs | Louis Mulryan _(to be written)_ |
| Report 4 Results | Alex Robinson, Louis Mulryan _(to be written)_ |
| Report 5 Computational cost and scaling | Oscar Butler (using Alex's Colab T4 timings) |
| Report 6 Discussion and conclusion | Alex Robinson |
| Supplement `02-Data`, `06-Scaling` | Oscar Butler |
| Supplement `03-FinBERT-Models` | Alex Robinson's work |
| Supplement `04-MLP` | Louis Mulryan's work |
| Supplement `05-Results` | all three |

Code and annotations in the supplement were written with AI assistance; the
report text was written by us (see the report's "Use of AI" section).

## Domain and data

_To be chosen._ Document the search for data as we go in
[`data/README.md`](data/README.md): every candidate considered and why it was
kept or rejected, since the brief rewards showing there is no more appropriate
source.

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
   from `Louis/05-Neural-Models-Combined-v2.ipynb`.
5. `05-Results.ipynb` — every model compared on the same test reports.
6. `06-Scaling.ipynb` (Oscar, with Alex's Colab T4 timings) — FinBERT's speed
   on CPU, laptop GPU and T4, the full runs against the speed tests, and what
   1000× more data would take. Redraws from the saved timings in
   `data/output/scaling-*.csv`; set `MEASURE = True` to re-time.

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

Data is downloaded and built by the steps listed at the top of
`report/02-Data.ipynb` into `data/raw/` and `data/processed/` (not committed).
Any manual step is stated in the notebook where it happens.

## Evidence

Each member's working, including dead ends, is in their own folder:

* `Oscar/`
* `Alex/`
* `Louis/`

## References

### Data

_To be added once the dataset is chosen._

### Papers

_Add as we go, and link our results to those on analogous problems. Websites
and other non-paper sources count too: cite them._
