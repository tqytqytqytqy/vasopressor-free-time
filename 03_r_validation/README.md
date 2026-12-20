# Mortality checks in R

Use R 4.6 with the stats package. The R scripts reuse local study inputs and do not reconstruct patient cohorts from raw records.

- check.R and refit.R are invoked by their Python callers with arguments and a local standard-input stream. Keep input streams and logs private.
- independent.R reads the prepared MIMIC-IV model matrix from the vasopressor_core/main/private folder under VASO_WORK. Set VASO_OUT to a private directory before calling Rscript --vanilla 03_r_validation/independent.R from the working root. The leave-one-out range describes changes in point estimates, not a confidence interval.

| Source | Related tables or figures | Task |
| --- | --- | --- |
| [check.R](check.R) | S8D–E, S18 | Refits logistic models and checks standardised risks, risk differences and confidence limits using inputs passed locally by `clinical/pre_restart.py`. |
| [independent.R](independent.R) | S5, S7A, S18 | Refits the MIMIC-IV mortality model and checks the risk difference across 2,827 patient deletions using the existing analysis matrix. |
| [refit.R](refit.R) | S7–S8 | Refits mortality models for the inputs supplied by Code/compete.py via standard input. |
