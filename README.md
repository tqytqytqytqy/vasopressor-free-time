# Vasopressor-free time

Analysis code for *How ICU discharge and cessation confirmation rules shape vasopressor-free time: a retrospective multicohort study with simulated trial comparisons*.

How does ICU discharge affect a trial endpoint when confirmation requires 4 or 24 hours off vasopressors? Paired scores subtract the 24-hour score from the 4-hour score. Simulated comparisons subtract the reference arm from the modified arm. The simulation holds subsequent care and survival fixed.

## Find a calculation

The guides link **each script** to the manuscript tables and figures it supports. Figure references identify calculations behind the plots.

| Directory | Scope |
| --- | --- |
| [01_cohort](01_cohort/README.md) | Cohort entry and clinical features. Fig. 1, Table 1 and Tables S1–S3. |
| [02_scoring_simulation](02_scoring_simulation/README.md) | Paired scores, mortality and simulation. Tables 2–3, Fig. 2 and supplementary analyses. |
| [03_r_validation](03_r_validation/README.md) | Mortality model refits and leave-one-out checks. Tables S5, S7, S8 and S18. |

Start with [score_matrix.py](02_scoring_simulation/score/score_matrix.py) for the main comparison retaining qualifying hours before death. See [analyse.py](02_scoring_simulation/sim_r7/analyse.py) for first-infusion results and simulated comparisons with zero credit for death by day 7.

## Running locally

Use **Python 3.12** with NumPy, pandas and SciPy, and **R 4.6** with the stats package. The dependency list is unpinned. Some scripts also invoke Rscript or ripgrep with compressed-file support.

Obtain authorised access separately to [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/), [SICdb v1.0.8](https://physionet.org/content/sicdb/1.0.8/) and [eICU-CRD v2.0](https://physionet.org/content/eicu-crd/2.0/). No patient identifiers, data files or credentials are included. Field names describe the database schemas.

**Run only in a protected copy outside version control.** Some modules read inputs on import, write files beside the scripts or pass model rows to a local R process. Keep all inputs, caches, logs and outputs private. Load only trusted local caches.

From a clean clone, use a new private directory. Set PRIVATE_RUN, MIMIC_ROOT, SIC_ARCHIVE, EICU_ROOT and REFERENCE_DIR locally first. This Bash example prepares the environment without accessing records.

~~~bash
set -eu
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
mkdir -p "$VASO_OUT" "$VASO_WORK/eicu_core/main/private" "$VASO_WORK/eicu_core/main/agg"
~~~

A full rerun also needs study-specific feature caches, local source checksums, a separate vital-sign parser and earlier reference summaries. See the directory guides for these prerequisites. These inputs and the figure-rendering workflow are outside this release.

The [MIT license](LICENSE) applies to the code. Each database retains its own access terms.
