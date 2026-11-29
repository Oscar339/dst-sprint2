# Alex

Working notebooks, scratch and dead ends. Not marked directly: this is the
evidence of contribution the brief asks for. The tidied version is
`report/03-FinBERT-Models.ipynb`, which redraws the saved results of the
notebooks here.

My part: the shared scoring, the linear baseline, the attention network, the
second encoder (Yang et al.'s FinBERT) and fine-tuning.

## How the work went

Each model was built twice. The first versions (02, 03, 04, 05) fit in **two
steps**: the straight line on last year's volatility first, then the text on
what the line left over. That gave small gains (about −1% against the line).
`02b` found that fitting last year's volatility and the text **together**,
with last year's volatility not penalised, gives much more (the ridge goes from
−1.0% to −3.8% on the paper window), and the "b" and "c" notebooks redo each
model that way. The joint versions are the ones the report uses; the two-step
ones are kept as the first attempt.

## Reading order

| # | Notebook | What it does | Runs on | Writes to `data/output/` |
|---|---|---|---|---|
| 0 | `00-Getting-the-data.ipynb` | Gets Oscar's `data.pkl` onto your machine | laptop | |
| 1 | `01-Research-and-Plan.md` | The research behind the models, what we decided to build, and the plan as of 16 November (before the joint fit) | | |
| 2 | `02-Linear-models.ipynb` | Baselines and the two-step ridge, and the comparison with Kogan et al. (2009) | laptop, ~3 min | `alex-02-ridge-results.csv` |
| 2b | `02b-Joint-ridge.ipynb` | **The joint fit**: two-step against joint ridge, why they differ (Frisch–Waugh–Lovell), and a pooled version that also predicts each year's level | laptop | `alex-02b-*.csv` |
| 3 | `03-Attention-network.ipynb` | The attention network over chunk vectors, two-step, early stopping only | Colab T4 | `alex-03-attention-*.csv` |
| 3b | `03b-Attention-refit.ipynb` | The same network, refitted on the whole window for the chosen epochs | Colab T4 | `alex-03b-refit-*.csv` |
| 3c | `03c-Joint-attention.ipynb` | The attention network fitted jointly; also the joint ridge on Yang's vectors | Colab T4 | `alex-03c-*.csv` |
| 4 | `04-Second-encoder.ipynb` | Reads every report with Yang et al.'s FinBERT (68 min on a T4), timings, and the two-step models on its vectors | Colab T4 | `alex-04-*.csv` |
| 4b | `04b-Joint-second-encoder.ipynb` | The joint attention network on Yang's vectors | Colab T4 | `alex-04b-joint-*.csv` |
| 5 | `05-Fine-tuning.ipynb` | Fine-tunes Yang's FinBERT on the two-step target (2006, paper window, one seed) | Colab T4, ~2 h | `alex-05-*.csv` |
| 5b | `05b-Joint-fine-tuning.ipynb` | Fine-tuning fitted jointly, with a refit | Colab T4, ~2.5 h | `alex-05b-*.csv` |

Every notebook's results section reads the saved files in `data/output/`, so
it runs on a laptop without repeating the GPU work. The Colab notebooks clone
the repo, read `data.pkl` and the text from the shared Google Drive folder
`sprint2-data`, and save to Drive after each seed or epoch, so a stopped
session carries on where it left off.

## Modules

| File | What it is |
|---|---|
| `scoring.py` | Shared scoring for every model in the group: the training windows, the baselines, the paired bootstrap and the level/spread split. Any model written as `predict(df, train, test)` can use it |
| `ridge_sums.py` | Ridge regression from per-year sums (map/reduce), so any training window is fitted without reading the reports again. Used by 02 and 04 |
| `attention.py` | The attention network of 03, as a module, so 03b, 03c, 04 and 04b reuse it unchanged |
| `joint.py` | The joint fits: the within-year (and pooled) ridge with last year's volatility unpenalised, and the joint attention network. Used by 02b, 03c and 04b |

## Data

`02-Linear-models.ipynb` and `02b` need `data/processed/data.pkl` (from
`00-Getting-the-data.ipynb`) and download Kogan et al.'s small label files
into `data/raw/kogan/` the first time.
