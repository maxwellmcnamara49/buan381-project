# BUAN/ECON 381 project: predicting college earnings and mortgage denials

An interactive, single-file activity (`index.html`) that teaches how to choose a prediction model by its expected out-of-sample error. It works through two problems with the same four steps (data, candidate models, partition / cross-validation / benchmark, tuning and regularization):

- **Regression.** Dataset A, U.S. College Scorecard, 2,997 institutions. Predict median earnings ten years after entry.
- **Classification.** Dataset B, HMDA 2024, San Diego County, 50,439 cleaned applications (an embedded random sample of 2,500 is used on the page). Predict whether an application is denied.

**Live page:** https://maxwellmcnamara49.github.io/buan381-project/  
**Repository:** https://github.com/maxwellmcnamara49/buan381-project

## Open the activity
Open `index.html` in any current browser. It needs no network: the data, the code and both replication scripts are inside the file. Defaults: seed 381, 70% training, K = 5.

## Files
| Path | What it is |
|---|---|
| `index.html` | the activity |
| `codebook.md` | data sources and every cleaning step |
| `prompt-log.md` | the prompts that produced the page |
| `data/` | raw and cleaned CSV files, the two seed-381 partitions |
| `scripts/replication.py`, `scripts/replication.R` | rebuild every number from the data and compare it with the page |

## Run the replication scripts
Both scripts read the four files the page exports (`dataset_A_college_scorecard_2997.csv`, `dataset_B_hmda_sample_2500.csv` and the two `partition_*` files), which are in `data/`.

```
pip install numpy pandas scipy
python scripts/replication.py --data data
Rscript scripts/replication.R
```

The R script looks for the four files in the current folder, in `data/` and next to itself, so it needs no option when you run it from the project folder. In R or RStudio use `source("scripts/replication.R")` from the project folder, or point it at the files with `options(buan381.data = "path/to/data")` first. If you paste the script into the console instead, set the working directory to the `data` folder first with `setwd("data")`. Both scripts save a comparison table (`comparison_r.csv` and `comparison_python.csv`) in the current folder.

Each prints a table comparing every value with the one the page prints to its console at the defaults, and flags any difference beyond three significant digits. At the default settings both report 594 values compared and 0 flagged (338 for Parts 2-3 and 6-8, 114 for the Part 4 table, 142 for acceptance test 4).

## Conventions
Seeded mulberry32 generator, default seed 381; every random panel has a seed field, a "Lock seed" box and a "Restore defaults" link. Blue is training data and red is holdout data. Notation: C(beta), beta, lambda; "expected in-sample error" and "expected out-of-sample error".
