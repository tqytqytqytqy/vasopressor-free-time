# Reproducing the analyses

The three-cohort comparison and mortality models can run from prepared clinical inputs without the archived score benchmarks. The extended scoring and simulation scripts also compare their results with earlier local calculations. A complete rerun from raw records requires local inputs and tools outside this release.

Start with the [private workspace setup](README.md#running-locally) and [input dictionary](INPUTS.md). Run these Bash examples from the exported workspace with the Python 3.12 environment active, R 4.6 on the path and Python assertions enabled. Use a fresh workspace for each run. Keep inputs, outputs and logs outside Git. Some scripts write beside their source files.

## 1. Prepare the cohort inputs

**SICdb Table 1 only.** In a private exported copy with the Python dependencies installed and `SICDB_ZIP` set, run `python 02_scoring_simulation/sic/table1_sic.py`. This [standalone script](02_scoring_simulation/sic/table1_sic.py) reads the archive and its checksum list, and writes `baseline_summary.json` beside the script. It does not require either US database.

**All three cohorts.** Set the four additional directory variables below before starting. The [cohort guide](01_cohort/README.md) identifies the scripts for each source.

| Source | Required local inputs beyond the database release |
| --- | --- |
| MIMIC-IV | `MIMIC_LINK_CHECKS` holds `source_manifest.json` and `private/cohort.npz`. The linkage script compares reconstructed rows with that index and verifies the compressed files against `members[stem].gzip_sha256` in the manifest. `MIMIC_LOOKUP` and `MIMIC_RENAL` hold indexed feature arrays and their schemas. Keep the same cohort order across files. |
| SICdb | `SICDB_CHECKS` holds `source_manifest.json` and `medication_source_manifest.json`. The first manifest lists `streams` entries for `cases.csv.gz` and `d_references.csv.gz`. The second uses `streams.medication`. Each entry needs `member` and `gzip_sha256` for the compressed member. |
| eICU | The source directory needs `SHA256SUMS.txt`. Rebuilding the vital-sign files requires the local `eicu_core/aux/private/vparse` executable, which is not distributed. The feature stage can instead read compatible, previously verified `vitalPeriodic.bin` and `vitalAperiodic.bin` files from that private directory. |

With those prerequisites in place, run each script in its own process. If using existing eICU vital-sign files, omit only the `readv.py` command below.

~~~bash
set -eu
umask 077
export MIMIC_LINK_CHECKS="${MIMIC_LINK_CHECKS:?linkage checks}"
export MIMIC_LOOKUP="${MIMIC_LOOKUP:?procedure and code status inputs}"
export MIMIC_RENAL="${MIMIC_RENAL:?renal inputs}"
export SICDB_CHECKS="${SICDB_CHECKS:?SICdb manifests}"
V="$VASO_WORK/vasopressor_core"
E="$VASO_WORK/eicu_core"
B="$VASO_OUT"

python "$VASO_WORK/mimic_link/link.py"
python "$V/main/ingest.py"
python "$V/main/course.py"
python "$V/main/features.py"
python "$V/sic/main.py"

python "$E/main/read.py"
python "$E/main/core.py"
python "$E/aux/sources.py"
python "$E/aux/readlab.py"
python "$E/aux/readv.py"
python "$E/main/features.py"
python "$E/main/plus.py"
~~~

The first call to `marks()` from `course.py` builds the MIMIC-IV procedure cache if absent. The MIMIC-IV and eICU stages produce separate private model matrices. SICdb analyses reread the licensed archive. Stop if a checksum, cohort index or row-order check fails. Record the code revision, installed package versions and source versions locally.

## 2. Check the main comparison and mortality models

Keep `B` as the base results directory in the same shell. The command-specific assignments below send each calculation to its own destination.

~~~bash
mkdir "$B/core" "$B/models" "$B/deletions" "$B/r"
VASO_OUT="$B/core" python "$PACK/Code/compete.py"
VASO_OUT="$B/core" python "$PACK/Code/linkage.py"
VASO_OUT="$B/models" python "$PACK/Code/models.py"
VASO_OUT="$B/r" Rscript --vanilla 03_r_validation/independent.R
~~~

- **Paired scores.** In `core/paired.csv`, select `item=diff`. The 7-day comparison starts at cessation and retains qualifying hours before death. Compare `n` and `mean` (4 h minus 24 h) with Table 2A. [compete.py](02_scoring_simulation/Code/compete.py) checks both quantities.
- **Mortality.** The hour 24 models use a different risk set. In `models/associations.csv` select MIMIC-IV, `model=clinical`, `comparison=state`, `basis=linear`, `scenario=main`. Compare `rd` with `baseline` in `r/independent_check.csv` (percentage points, full-cohort standardisation). The R refit uses the same prepared matrix. Its deletion range measures the influence of individual observations. Use the model interval to describe sampling uncertainty.
- **Other R checks.** `compete.py` calls `refit.R` locally. For the pre-restart models run `python "$PACK/clinical/pre_restart.py"`, which calls `check.R` and writes under `clinical/`. See the [R guide](03_r_validation/README.md).

The [leave-one-out script](02_scoring_simulation/diagnostics/leave_one_out/diagnostics.py) reads **two fixed inputs** from `$PACK/Results`, irrespective of `VASO_OUT`. For an archive comparison, supply the preserved `deletion.csv` and `associations.csv` there. For a within-run check only, use the following two commands in a fresh export with no existing `Results` directory.

~~~bash
mkdir "$PACK/Results"
cp "$B/models/deletion.csv" "$B/models/associations.csv" "$PACK/Results/"
~~~

With either set of inputs, run the check separately. `deletion_check.csv` covers all patient deletions in MIMIC-IV and SICdb and all hospital deletions in eICU. `standardisation_check.csv` compares full-cohort and two-group standardisation.

~~~bash
VASO_OUT="$B/deletions" python "$PACK/diagnostics/leave_one_out/diagnostics.py"
~~~

## 3. Score extended follow-up

The full [score matrix](02_scoring_simulation/score/score_matrix.py) expects three comparison files under `$ANCHOR`. These are local reference summaries, not PhysioNet tables.

| Reference | What the script checks |
| --- | --- |
| `paired_corrected.csv` | Columns `database`, `item`, `mean`, `positive`, `lo` and `hi` cover the window means, counts with a positive difference, bootstrap limits and the death-zero contrast. The current `core/paired.csv` is a separate calculation. |
| `post_unit.csv` | New later-unit records by database and horizon. `Code/linkage.py` generates the corresponding summary in `$B/core`. |
| `Decision/risk.csv` | US cohorts at 4, 8, 12 and 24 h. Select `horizon=24`, `stratum=all`, `event=restart` by `db` and landmark `k`. The check compares `n`, `count`, `lo` and `hi` for the next 24 h. The original generator is outside this release. |

Without these files, use the first command below for cohort checks only. It does not write the score matrix.

~~~bash
python "$PACK/score/score_matrix.py" MIMIC-IV SICdb eICU
~~~

Run the full matrix only with verified references. Do not substitute rounded manuscript values or disable checks.

~~~bash
mkdir "$B/score"
VASO_OUT="$B/score" python "$PACK/score/score_matrix.py"
~~~

## 4. Compare simulated arms

Use `PRIOR_ROOT="$PACK"` as in the setup. The earlier scenarios feed the final checks. Keep `--mc` to generate `sim/monte.csv` alongside `sim/perturbation.csv`. The bridge calculation then supplies `bridge/bridge_contrasts.csv`.

~~~bash
mkdir "$B/early" "$B/final" "$B/audit"
VASO_OUT="$B/early" python "$PACK/simulation/stress_peer.py"
export PRIOR_SCORE="$B/score/score.csv"
export PRIOR_SIM="$B/early/simulation.csv"
VASO_OUT="$PRIOR_ROOT/sim" python "$PACK/sim/round2.py" --mc
VASO_OUT="$PRIOR_ROOT/bridge" python "$PACK/bridge/bridge.py"
VASO_OUT="$B/final" python "$PACK/sim_r7/analyse.py"
VASO_OUT="$B/audit" python "$PACK/sim_r7/audit.py"
~~~

Read `final/grid.csv` for the cessation cohort and `final/start_scores.csv` and `final/start_perturbation.csv` for the first-infusion cohort. Arm differences are modified minus reference. The scenarios hold later care and survival fixed. They cannot estimate a clinical treatment effect. Keep `audit/bounds.csv` (sign changes by second) separate from `score/bounds.csv` (restart ascertainment).

## 5. Selected supplementary analyses

For MIMIC-IV respiratory status at hour 24, run `clinical/dose.py`, `tier/tiers.py`, `status/run.py` and `status/verify_status.py` in sequence under `$PACK`. Each script writes beside its source. The resulting `status/risk.csv` stratifies outcomes by respiratory evidence and cannot replace the multi-landmark `Decision/risk.csv`.

See the [analysis index](02_scoring_simulation/README.md) for the remaining scripts. Some have additional historical inputs. For example, `score/confirmation.py` needs `$PACK/Results/cohort_flow.csv`, and `diagnostics/leave_one_out/timing_check.py` needs `$VASO_WORK/reference_checks/mort/audit_sens.csv`.
