# Supplement handover: build `report/03`, `04` and `05`

You are building three Jupyter notebooks for the supplement of a university
group project (Data Science Toolbox, Bristol, Sprint 2: "10-K text -> stock
volatility"). Read this whole file before writing anything. Work from VS Code
in this repository.

## 1. What the supplement is (from the brief, `Assessment2.pdf`)

- The supplement is assessed, but only for **how well it supports the claims in
  the report** (`report/01-Report.pdf`, source `report/01-Report.tex`).
- It must **run top to bottom** in the reading order, and a) obtain the data,
  b) analyse it, c) produce the figures and tables. "You may lose marks if
  your script needs debugging." Any manual or long step "should be carefully
  noted".
- Annotations should be short **factual statements of what was done and why**.
  They don't need to be polished. AI-written code and annotations are allowed
  in the supplement, and only there.
- Figures and tables must be displayed and **numbered**.
- Reference the sources you rely on: papers, websites, and the member notebook
  that produced each result.

## 2. The supplement's files (reading order)

| File | Status | Who builds it |
|---|---|---|
| `report/01-Report.pdf` | exists | do not touch |
| `report/02-Data.ipynb` | exists | do not touch |
| `report/03-FinBERT-Models.ipynb` | **new** | you |
| `report/04-MLP.ipynb` | **new** | you |
| `report/05-Results.ipynb` | **new** | you |
| `report/06-Scaling.ipynb` | exists | do not touch |

`03` is Alex Robinson's work, `04` is Louis Mulryan's, and `05` compares
everyone's models.

## 3. Hard rules

1. **Do not edit, move or delete anything** outside the three new notebooks
   and `Oscar/supplement-notes.md` (§9). In particular, never touch `Alex/`,
   `Louis/`, `Oscar/` (apart from that one file), `report/01-Report.*`,
   `report/02-Data.ipynb`, `report/06-Scaling.ipynb`, `README.md`, or any
   existing file in `data/output/`.
2. **No git commands that change anything**: no commit, push, pull, checkout,
   branch, reset or stash. Read-only `git log` and `git diff` are fine.
3. **Install nothing.** Use the shared environment
   `/Users/oscarbutler/Claude/DST/.venv` (Python 3.13: numpy, pandas,
   matplotlib, scipy, scikit-learn, torch, transformers). If something seems
   to need a new package, stop and say so in the notes file.
4. **Never change a number in the report, and never add a claim the report
   doesn't make.** If the supplement gives a different number from the
   report, show what the data gives and log the mismatch in the notes file
   (§9). Oscar decides what to do about it.
5. **Do not change any model's code, features or hyperparameters.** Copy the
   members' code (or import it from `Alex/*.py`) so that results reproduce
   exactly as they ran.
6. **Write results only to new files.** A rerun writes to
   `data/processed/rerun/` and *compares* against the saved CSV in
   `data/output/`; it never overwrites it.
7. **Each notebook stands on its own.** Every notebook starts with the
   get-data cell (§5), defines its own paths, and runs in a fresh kernel.

## 4. How each notebook is built

Use this pattern in all three (it matches `02-Data` and `06-Scaling`):

1. **Title cell**: the title, then one sentence on what the notebook supports
   in the report (e.g. "Evidence for Section 3 (Methods) of the report"), the
   author (e.g. "Work by Alex Robinson; working notebooks in `Alex/`"), and
   this line: *"Code and annotations in this notebook were assembled with AI
   assistance (ChatGPT) from the authors' working notebooks."*
2. **"Where every result comes from" table**, with columns: result | saved file in
   `data/output/` | made by (member notebook) | machine | run time | rerun
   here? Get machine and run time from the member notebook's own text or
   outputs. If you can't find them, write "not recorded". Don't guess.
3. **Get-data cell** (§5), then a settings cell with
   `RERUN = False  # True: recompute the CPU-feasible steps and compare with the saved results`.
4. **Sections numbered to match the report's subsections** (listed per
   notebook below), so that the report can cite `\supp{03-FinBERT-Models, \S2}`.
   Each section starts with one or two lines on what it shows, then reproduces
   the tables and figures behind the report's numbers *from the saved CSVs*.
5. **`if RERUN:` cells** only for steps that run on a CPU in under about 15
   minutes. Each prints the largest absolute difference against the saved CSV.
   GPU steps (FinBERT reading, attention-network training, the second encoder,
   fine-tuning) are **never** rerun here. Instead, show the model definition
   (import it from `Alex/attention.py` / `Alex/joint.py`, or copy the class) and
   write a markdown cell naming the member notebook that ran it.
6. With `RERUN = False`, the whole notebook must finish in **under 2 minutes**
   without a GPU.
7. A closing **"What this shows"** cell that restates, in one or two lines
   each, the report claims this notebook supports. Write no new
   interpretation.

The results CSVs all share one schema:
`model, window, test_year, train_reports, test_reports, mse, baseline_mse,
diff, ci_low, ci_high, change_pct, level, baseline_level, spread,
baseline_spread, spread_change_pct, spread_ci_low_pct, spread_ci_high_pct`.

- `window` is `paper` or `strict` (the two training windows; see `02-Data` §7).
- `test_year` is 2001–2006.
- `baseline_mse` is the **straight line**: OLS of next year's log volatility on
  last year's, with no text. It's identical across every file for a given
  window and year, as is the test set.
- `change_pct` is the percentage change in MSE against the straight line
  (negative is better). `ci_low`/`ci_high` are the paired-bootstrap 95%
  interval on `diff`.
- `level`/`spread` are the two parts of the MSE: mean error squared, plus the
  within-year variance of the errors.
- "Mean over years" in the report means the plain mean of `change_pct` over
  the 6 test years. For seeded models, it's also averaged over the 5 seeds
  (the rows named `..., seed k`; ignore any "5 seeds averaged" row unless
  stated).

## 5. The get-data cell (use exactly this in all three notebooks)

The processed data is published as a GitHub release (`data-v1`) on this repo.
`NEED` lists the assets this notebook needs. Set it per notebook:

- `03-FinBERT-Models`: `NEED = ["processed-small.zip"]`, plus `"data.pkl"` when `RERUN`
- `04-MLP`: `NEED = []`, or all three assets when `RERUN`
- `05-Results`: `NEED = []`

Put `RERUN` in the same cell, above `NEED`, so that `NEED` can depend on it.

```python
# Get the data. The processed data (built by the steps listed at the top of
# 02-Data) is published as the repository's GitHub release "data-v1".
# Each file is downloaded once into data/processed/ and checked against its
# SHA-256 checksum.
import hashlib, urllib.request, zipfile
from pathlib import Path

ROOT = Path("..")                        # this notebook lives in report/
PROCESSED = ROOT / "data" / "processed"  # not committed; filled from the release
OUTPUT = ROOT / "data" / "output"        # saved results (committed)
PROCESSED.mkdir(parents=True, exist_ok=True)

RELEASE = "https://github.com/Oscar339/dst-sprint2/releases/download/data-v1/"
ASSETS = {  # file: (SHA-256, a file that exists once it has been unpacked)
    "processed-small.zip": ("64e0ecd98e9fafe4f99dfabeab8e8bf3e285289dbd8c429b5b4a98cc0eea6e8e", "dataset.csv"),
    "edgar-text.zip":      ("bec219ac3f4faaef7bb1af98cffd03fce02ed6a186f64d8ab8bb78f6aa4895bc", "edgar_matched/2006.jsonl.gz"),
    "data.pkl":            ("460c7d8e27ad5439ecd8253217304a271742a3990242c2c2ca29ca094e06c5ab", "data.pkl"),  # 1.6 GB
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def get(name):
    checksum, unpacked = ASSETS[name]
    if (PROCESSED / unpacked).exists():
        print(f"{name}: already in data/processed/")
        return
    target = PROCESSED / name
    if not target.exists():
        print(f"{name}: downloading from the data-v1 release ...")
        part = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(RELEASE + name, part)
        part.rename(target)
    assert sha256(target) == checksum, f"{name} is corrupt: delete it from data/processed/ and run again"
    if name.endswith(".zip"):
        with zipfile.ZipFile(target) as z:
            z.extractall(PROCESSED)
        target.unlink()
    print(f"{name}: ready")

for name in NEED:
    get(name)
```

## 6. `report/03-FinBERT-Models.ipynb` (Alex's work; report Section 3)

Sources: `Alex/02-Linear-models`, `02b-Joint-ridge`, `03-Attention-network`,
`03b-Attention-refit`, `03c-Joint-attention`, `04-Second-encoder`,
`04b-Joint-second-encoder`, `05-Fine-tuning`, `05b-Joint-fine-tuning`, plus
`Alex/scoring.py`, `ridge_sums.py`, `attention.py` and `joint.py`. Read them all
first.

Sections:

**§1 Scoring** (report 3.1)
- How a model is scored: the MSE on log volatility, the two baselines
  (copy last year, the straight line), the paired bootstrap, and the
  level/spread split. Show the code from `Alex/scoring.py` (import it and
  print or describe the key functions).
- Table: the straight line's level as a share of its MSE, per year.
- RERUN: recompute the straight line from `data.pkl` and check it against
  `baseline_mse`.

**§2 The linear baseline** (report 3.2)
- Table and figure: two-step vs joint within-year ridge, and joint pooled vs
  joint within-year ridge, both windows, with the level/spread split. These
  show the pooled gain is all level (2003/2004) and disappears on strict.
- The map/reduce form of ridge (per-year sums of XᵀX and Xᵀy), using
  `Alex/ridge_sums.py`.
- The comparison with Kogan et al. (2009): from `Alex/02-Linear-models`, the
  straight line on Kogan's own data and window scores 0.1403 for 2006, against
  0.1402 for Kogan's best text model (a number quoted from the paper). That
  notebook downloads Kogan's small label files into `data/raw/kogan/`; copy
  that code. It's quick, so run it by default if it takes under a minute.
- **The unmatched reports, computed fresh.** The report says the 11% of Kogan
  reports not matched to EDGAR-CORPUS are the hardest to predict, with 3–6×
  the error of copying last year. No notebook currently computes this; it's
  only written in `Alex/01-Research-and-Plan.md`. Compute it from
  `data/processed/kogan_edgar_merged.csv` (every Kogan report with its labels
  and match flags; inspect its columns first). Give the share unmatched and,
  per year, the copy-last-year MSE for matched against unmatched reports. If
  the result is not 11% / 3–6×, log it (§9).
- RERUN: refit the joint within-year ridge (both windows) from `data.pkl` and
  compare with `alex-02b-joint-ridge-results.csv`.

**§3 The attention network** (report 3.3)
- Show the model (`Alex/attention.py`, `Alex/joint.py`), and say it was trained
  on a Colab T4 in `Alex/03c-Joint-attention.ipynb`.
- Table: joint attention (refit) against the joint ridge, per window, as the
  mean over 5 seeds, plus the seed spread (§7 defines it).
- The 240 two-step comparison runs (`alex-03-attention-results.csv`,
  `alex-03-attention-runs.csv`): attention on Item 7, Item 1 and both, and mean
  pooling on Item 7. Table and a figure.
- The effect of the refit: no refit vs refit, from `alex-03c-joint-attention-results.csv`.
- The learnt weights (78% effective number of chunks; 78% of weight on Item 7
  against 62% of chunks) exist only as printed output in
  `Alex/03-Attention-network.ipynb` (cells 24–25). Quote that output in a
  markdown cell and cite the notebook and cell. Don't rerun it.

**§4 The second encoder** (report 3.4)
- Yang et al.'s FinBERT against ProsusAI's: joint ridge (`alex-03c-yang-joint-ridge-results.csv`)
  and joint attention (`alex-04b-joint-results.csv`), CLS vs token mean, both
  windows; and two-step vs joint (`alex-04-ridge-results.csv`, `alex-04-results.csv`).
- Embedding timing (`alex-04-embedding-timing.csv`) as a small table only. The
  scaling analysis itself is in `06-Scaling`.

**§5 Fine-tuning** (report 3.4 placeholder and 6.1; Alex is still writing this)
- `alex-05b-results.csv` (joint, one test year 2006, paper window, one seed,
  refit and no refit) and `alex-05-results.csv` (two-step, −1.5%), set against
  the frozen models' 2006 paper-window scores. Training curve from
  `alex-05b-history.csv`, cost from `alex-05b-timing.csv`. Trained on a
  Colab T4 in `Alex/05b-Joint-fine-tuning.ipynb`. Make it clear that this is
  one year and one seed.

## 7. `report/04-MLP.ipynb` (Louis's work)

Source: **`Louis/08-Neural-Models-Combined-Alligned.ipynb` only.** It writes
`data/output/louis-05-neural-models-aligned-results.csv`. Ignore Louis's other
notebooks.

Louis's text for the report hasn't been written yet, so this notebook should
present his final notebook clearly rather than target particular sentences.

- Keep his section structure (5.1–5.9, renumbered §1–§9), and copy his
  model code, features and settings unchanged.
- Add the get-data cell, and fix paths so it runs from `report/`. His notebook
  imports `scoring.py` from `Alex/` via `sys.path`; keep that.
- With `RERUN = False`, results come from the aligned CSV. All training goes
  under `if RERUN:`, writing to `data/processed/rerun/` and comparing.
  Find out roughly how long his full training takes, from his outputs or by
  timing one split, and state it in the settings cell.
- It must be clear which models are **within-year** and which are
  **pooled**. The pooled models (`network: ...`, `gated MLP: ...` without
  "(within-year)") show big gains on the paper window. The report argues
  that pooled gains come from guessing the year's level rather than from
  ranking companies. Show the level/spread split for both, and don't present
  the pooled models as the best ones.
- Show the word-count model ("words only") against "words + last year" as
  well.
- Drop his section 5.9 (computational cost) unless it holds a number the
  report quotes. The report's word-count cost figures (0.19 GB sparse matrix,
  91 s counting on one core) are in `06-Scaling` §7; check where they come
  from and note it in §9.

## 8. `report/05-Results.ipynb` (combined; report Sections 4 and 6)

This notebook reads saved CSVs only, needs no data download, and needs no
`RERUN`.

**§1 The final models side by side.** One table, both windows, mean
`change_pct` over years (and over seeds), with the seed SD and the share of
the gain that comes from spread. Rows:

| Row | File | `model` filter |
|---|---|---|
| copy last year | `louis-05-neural-models-aligned-results.csv` | `copy last year` |
| within-year slope, no text | `alex-02b-joint-ridge-results.csv` | `no-text within-year slope` |
| joint ridge, ProsusAI Item 7 | `alex-02b-joint-ridge-results.csv` | `joint within-year ridge, Item 7` |
| joint attention, ProsusAI Item 7 (refit) | `alex-03c-joint-attention-results.csv` | `joint attention, Item 7, refit, seed *` |
| joint ridge, Yang CLS | `alex-03c-yang-joint-ridge-results.csv` | `joint within-year ridge, Item 7, Yang cls` |
| joint attention, Yang token mean (refit) | `alex-04b-joint-results.csv` | `... Yang mean, refit, seed *` |
| joint attention, Yang CLS (refit) | `alex-04b-joint-results.csv` | `... Yang cls, refit, seed *` |
| MLP, FinBERT Item 7, within-year | louis aligned | `network (within-year): FinBERT Item 7 + last year (Huber, refit), seed *` |
| gated MLP, FinBERT Item 7, within-year | louis aligned | `gated MLP (within-year): FinBERT ..., seed *` |
| MLP, word counts, within-year | louis aligned | `network: within-year words + last year (refit), seed *` |
| gated MLP, word counts, within-year | louis aligned | `gated MLP (within-year): BoW ..., seed *` |
| fine-tuned Yang, joint (2006, paper only) | `alex-05b-results.csv` | `joint fine-tuned ..., refit, seed 0` |

**§2 By year.** A figure of `change_pct` by test year for the main rows, with
seed spread as error bars, for each window.

**§3 Level and spread.** Within-year against pooled for ridge (Alex 02b) and
the MLPs (Louis), showing the pooled gains are level.

**§4 Seed spread.** Define it as the standard deviation of `change_pct`
across the 5 seeds, for each window and year, then averaged over years. The
report says "about 1.2 to 1.4 percentage points per year". Report what each
seeded model gives.

**§5 How the text was fitted.** Two-step vs joint, and ProsusAI vs Yang,
collected in one table. These are the report's "what made the difference"
points (Section 6.1).

**§6 In financial terms.** Report 6.2 says the straight line's typical error is
about 43% of the true volatility, and the best model's about 41%. Compute
`exp(sqrt(mean MSE)) - 1` on the paper window for the straight line and for
each final model. A quick check gives about 42.8% for the line and 41.6% for
Yang attention (token mean), so log the 41% vs 42% wording in §9.

## 9. Claims to check, and the notes file

As you work, create `Oscar/supplement-notes.md` with one table:
**report claim | report section | supplement location (notebook §) | value the
supplement gives | match?** Cover every number in report Sections 3, 4 and 6.
Below the table, list anything you couldn't reproduce, anything that needed
a guess, and anything that took longer than expected.

Claims already checked against the CSVs, as a starting point (mean over the
6 years, and over seeds where seeded):

| Claim in report | Value in the CSVs |
|---|---|
| joint within-year ridge, Item 7: −3.8% paper, −2.3% strict | −3.82 / −2.25 |
| two-step within-year ridge: −1.0% / 0.0% | −1.02 / −0.03 |
| no-text within-year slope: 0.5% / 0.0% | −0.46 / −0.04 |
| joint pooled ridge, Item 7: −5.9% paper | −5.85 (strict −1.58) |
| joint attention, refit: −3.9% / −1.9% | −3.87 / −1.86 |
| refit gain (joint attention): 0.7 / 0.1 points | 0.73 / 0.09 |
| attention vs mean pooling (two-step, Item 7, paper): 0.3% | 0.28 |
| 240 attention runs | 240 rows in `alex-03-attention-runs.csv` |
| Yang joint ridge, CLS: −4.5% / −2.6% | −4.54 / −2.62 |
| Yang joint attention, token mean: −5.1% / −2.6% | −5.09 / −2.58 |
| Yang joint attention, CLS, strict: −2.0% | −1.99 |
| word counts within-year: −0.2% to −2.4% (paper) | −0.21 (MLP) to −2.43 (gated) |
| straight line level share: 44% in 2003, 30% in 2001 | 0.44 / 0.30 |
| fine-tuning two-step: −1.5% (2006) | −1.51 |
| seed spread "1.2 to 1.4 points per year" | SD for joint attention: 1.22 paper / 1.15 strict. Check the other models |

## 10. Definition of done

- [ ] All three notebooks run in a fresh kernel with
      `jupyter nbconvert --to notebook --execute --inplace report/0X-Name.ipynb`
      using `/Users/oscarbutler/Claude/DST/.venv/bin/python`, with
      `RERUN = False`, without errors or warnings that matter. They are saved
      **with outputs**.
- [ ] `03` has also been run once with `RERUN = True`, the differences were
      printed and are about 0, and it was then set back to `False` and rerun.
- [ ] Every figure and table is numbered and has a one-line caption.
- [ ] `Oscar/supplement-notes.md` covers every number in Sections 3, 4 and 6.
- [ ] Nothing outside the allowed files has changed (`git status` shows only
      the three new notebooks and the notes file, plus untracked files in
      `data/processed/`).
