# Vasopressor-free time

Analysis code for *How ICU discharge and cessation confirmation rules shape vasopressor-free time: a retrospective multicohort study with simulated trial comparisons*.

How does ICU discharge affect a trial endpoint when confirmation requires 4 or 24 hours off vasopressors? Paired scores subtract the 24-hour score from the 4-hour score. Simulated comparisons subtract the reference arm from the modified arm. The simulation holds subsequent care and survival fixed.

## Where to start

- [Clinical input dictionary](INPUTS.md) maps source tables and item codes to eligibility, measurement windows, missing values, derived features and the hour 24 mortality models.
- [Reproduction guide](REPRODUCING.md) lists local prerequisites and commands in order. It distinguishes a comparison with archived results from a consistency check on a new run.

The code assumes access to licensed records and local study inputs. Downloading the databases alone will not reconstruct every result. For a calculation that only needs the authorised SICdb archive, see [the Table 1 example](REPRODUCING.md#1-prepare-the-cohort-inputs).

## Find a calculation

The guides link **each script** to the manuscript tables and figures it supports. Figure references identify calculations behind the plots.

| Directory | Scope |
| --- | --- |
| [01_cohort](01_cohort/README.md) | Cohort entry and clinical features. Fig. 1, Table 1 and Tables S1–S3. |
| [02_scoring_simulation](02_scoring_simulation/README.md) | Paired scores, mortality and simulation. Tables 2–3, Fig. 2 and supplementary analyses. |
| [03_r_validation](03_r_validation/README.md) | Mortality model refits and leave-one-out checks. Tables S5, S7, S8 and S18. |

Use [compete.py](02_scoring_simulation/Code/compete.py) for the primary paired comparison retaining qualifying hours before death and [score_matrix.py](02_scoring_simulation/score/score_matrix.py) for extended follow-up. See [analyse.py](02_scoring_simulation/sim_r7/analyse.py) for first-infusion results and simulated comparisons with zero credit for death by day 7.

## Running locally

Use **Python 3.12** with NumPy, pandas and SciPy, and **R 4.6** with the stats package. The dependency list is unpinned. Some scripts also invoke Rscript or ripgrep with compressed-file support.

Obtain authorised access separately to [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/), [SICdb v1.0.8](https://physionet.org/content/sicdb/1.0.8/) and [eICU-CRD v2.0](https://physionet.org/content/eicu-crd/2.0/). No patient identifiers, data files or credentials are included. Field names describe the database schemas.

**Run only in a protected copy outside version control.** Some modules read inputs on import, write files beside the scripts or pass model rows to a local R process. Keep all inputs, caches, logs and outputs private. Load only trusted local caches.

Run the following Bash commands from the repository root. Set `PRIVATE_RUN` to a new directory outside the clone. Set `MIMIC_ROOT`, `SIC_ARCHIVE` and `EICU_ROOT` to the local database locations and `REFERENCE_DIR` to a separate directory for comparison files. Use absolute paths locally. For the primary analysis only, `REFERENCE_DIR` may be empty. This setup exports the checked-out commit without its Git history.

~~~bash
set -euo pipefail
umask 077
mkdir "${PRIVATE_RUN:?set a new private working directory}"
git archive HEAD | tar -xf - -C "$PRIVATE_RUN"
cd "$PRIVATE_RUN"
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export VASO_WORK="$PWD/01_cohort"
export PACK="$PWD/02_scoring_simulation"
export PRIOR_ROOT="$PACK"
export VASO_OUT="$PWD/results"
export ANCHOR="${REFERENCE_DIR:?local reference summaries}"
export MIMIC_IV_DIR="${MIMIC_ROOT:?folder containing hosp and icu}"
export SICDB_ZIP="${SIC_ARCHIVE:?licensed SICdb zip file}"
export EICU_DIR="${EICU_ROOT:?folder containing patient and infusionDrug files}"
export PYTHONPATH="$PACK/Code:$PACK/score"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
mkdir -p "$VASO_OUT" "$VASO_WORK/eicu_core/main/private" "$VASO_WORK/eicu_core/main/agg"
~~~

Continue with the [reproduction guide](REPRODUCING.md) before running any clinical scripts. Check the local manifests, feature caches, eICU vital-sign parser or its binary outputs, and any comparison files required for the selected analysis. The release covers the calculations behind the figures. It does not include the figure-rendering workflow.

The [MIT license](LICENSE) applies to the code. Each database retains its own access terms.
