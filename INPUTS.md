# Clinical input dictionary

This guide maps source fields to cohort entry, Table 1, the hour 24 mortality models and selected sensitivity analyses. Numeric item codes below identify variables in the source dictionaries. Keep all records, local keys, derived arrays and outputs in protected storage outside the repository.

## Clocks and eligibility

Use the versions and environment variables in the [setup guide](README.md#running-locally). The [reproduction guide](REPRODUCING.md) explains how the files fit together. Measure baseline time from index unit entry in seconds for MIMIC-IV and SICdb and in minutes for eICU. Use the following rules for the main cessation cohort.

- Select the **first** vasopressor course. It must start in [0, 72) hours, include norepinephrine and span at least 6 hours. Join overlaps and gaps of at most 30 minutes across agents. Count bridged gaps in the course span. For the two sources with continuous records, exclude those gaps when computing actual infusion time.
- Let T be the end of that course. Hour 4 and hour 24 mean T + 4 hours and T + 24 hours. Require observation beyond hour 4 and no restart through hour 4. A restart exactly at hour 24 counts in (4, 24] hours. A complete interval of exactly 24 hours qualifies under the 24-hour rule even if restart occurs at its endpoint.
- For mortality, require observation beyond hour 24, retaining patients who restarted earlier. For next-day restart risk at hour 24, also exclude anyone who already restarted. The separate [first-infusion analysis](02_scoring_simulation/sim_r7/cohorts.py) starts at first course onset and does not require cessation.

| Source | Index record and observation boundary | Drug fields |
| --- | --- | --- |
| MIMIC-IV 3.1 | Link `hosp/patients`, `hosp/admissions` and `icu/icustays` as in [link.py](01_cohort/mimic_link/link.py). Select the first eligible adult stay, then require valid clocks and age ≥25 at hospital and ICU admission. Age equals anchor age plus admission year minus anchor year. End at the earliest ICU exit, hospital discharge or death. | `icu/inputevents` uses `starttime`, `endtime`, positive `amount` and `rate`, and `Continuous Med`. See [course.py](01_cohort/vasopressor_core/main/course.py) for accepted statuses. |
| SICdb 1.0.8 | In `cases`, choose the earliest eligible case by `OffsetAfterFirstAdmission`, breaking ties by case key. Require recorded `AgeOnAdmission` ≥25 in five-year bands and 0 ≤ `ICUOffset` < `TimeOfStay`. Subtract `ICUOffset` from event times. Stop at case closure or earlier death. | [source.py](01_cohort/vasopressor_core/sic/source.py) links `medication.DrugID` to `d_references.ReferenceGlobalID`. Require `IsSingleDose` = 0, positive `AmountPerMinute` and `OffsetDrugEnd` > `Offset`. |
| eICU-CRD 2.0 | In `patient`, require one hospitalisation in the earliest discharge year, the first unit visit, compatible admission offsets and age ≥25. Encode `> 89` as 90. Use the minimum of the available unit and hospital discharge offsets and require that minimum to be positive. | [core.py](01_cohort/eicu_core/main/core.py) uses `infusionDrug.drugname`, `infusionoffset`, `drugrate` and `infusionrate`. Exclude volume and total-infused entries. |

### Vasopressor mapping

| Agent | MIMIC-IV itemid | SICdb DrugID | eICU accepted names |
| --- | --- | --- | --- |
| Norepinephrine | 221906 | 1562 | Norepinephrine, Levophed |
| Epinephrine | 221289, 229617 | 1502 | Epinephrine |
| Dopamine | 221662 | 1618 | Dopamine |
| Phenylephrine | 221749, 229630, 229631, 229632 | 1593 | Phenylephrine, Neo-Synephrine and spelling variants |
| Vasopressin | 222315 | 1550, 1764 | Vasopressin |
| Angiotensin II | 229709, 229764 | — | — |

MIMIC-IV and SICdb use half-open infusion intervals [start, end). In eICU, update each drug only if the two numeric fields agree on positive versus zero, or one field is missing and the other valid. If both a positive rate and a zero remain for one agent in the same minute, discard that agent-minute. A stop requires an explicit zero for every active agent. Silence cannot establish cessation or continuous infusion duration.

For [first events](02_scoring_simulation/Code/compete.py), death, live exit and an unclassified end compete with restart. An unknown destination does not imply live discharge. Hours after exit enter only analyses with an explicit extension rule.

## Measurements through hour 4

Select the latest valid observation in the preceding 6 hours for vital signs and 24 hours for laboratory results, including both endpoints. Exclude conflicting simultaneous readings at equal priority. Leave missing values missing in descriptive tables. The laboratory window can extend before unit entry.

| Feature and accepted range | MIMIC-IV | SICdb | eICU |
| --- | --- | --- | --- |
| Heart rate, 20–260 beats/min | `chartevents` 220045 | `data_float_h` 707 | `vitalPeriodic.heartrate` |
| Mean arterial pressure, 20–180 mmHg | `chartevents` 220052 or 225312 before 220181 for ties | `data_float_h` 703 before 706 for ties | `vitalPeriodic.systemicmean` before `vitalAperiodic.noninvasivemean` for ties |
| Creatinine, 0.1–40 mg/dL | `labevents` 50912, 52546 | `laboratory` 367, 368 | `lab` creatinine |
| Lactate, 0.1–40 mmol/L | `labevents` 50813, 52442, 53154 | `laboratory` 454, 465, 657 | `lab` lactate |
| Platelets, 1–2500 K/µL | `labevents` 51265, 53189 | — | — |

A dash means the variable was not used here. Apply the following source-specific timing checks.

- [MIMIC-IV](01_cohort/vasopressor_core/main/features.py) requires `charttime` ≤ `storetime` ≤ hour 4. Exclude flagged vital signs and invalid laboratory comments using [ingest.py](01_cohort/vasopressor_core/main/ingest.py).
- [SICdb](02_scoring_simulation/sic/table1_sic.py) uses `LaboratoryID`, `LaboratoryValue` and `Offset`. Decode `rawdata` as 60 little-endian 32-bit floats per hour at 60-second increments. Ignore zero and nonfinite values. Separate entry times are unavailable. These measurements are descriptive.
- [eICU](01_cohort/eicu_core/aux/aux.py) uses `observationoffset` for vital signs. Labs require matching `labname` and `labmeasurenamesystem`, with `labresultoffset` ≤ `labresultrevisedoffset` ≤ hour 4.

## Local feature inputs

The scripts below require additional local inputs. The original MIMIC-IV cache builders and the eICU vital-sign parser are outside this release. Preserve row order when joining feature matrices to their cohort. Do not substitute empty arrays for missing inputs.

### MIMIC-IV

`MIMIC_LINK_CHECKS` holds a source manifest and the reference `private/cohort.npz`. [link.py](01_cohort/mimic_link/link.py) reconstructs the 13 columns in order and checks equality against that reference. Both `MIMIC_LOOKUP` and `MIMIC_RENAL` require a `private_schema.json` mapping array names to ordered column names, plus `private/<name>.npz` files with a numeric `rows` matrix. Their cohort arrays must agree on local patient key, age, ICU end and death. Time fields ending in `_h` or `_hours` are hours relative to ICU entry.

| Directory and input | Source and fields consumed |
| --- | --- |
| Both • `cohort` | Index linkage above. Checks use `patient_id`, `age`, `icu_end_h` and `death_h`. Use the same local key throughout. |
| Lookup • `procedures_full_index_hospital` | `icu/procedureevents` in the index admission. Keep the local key, `itemid`, `start_h`, `end_h`, `store_h`, `actual` and `index_stay`. [Procedure audit](02_scoring_simulation/status/audit.py) lists the ten item codes and accepted statuses. |
| Lookup • `rhythm_codestatus_full_index_icu` and `AF_categories.json` | Encode `icu/chartevents` 220048, 223758 and 228687 by item and trimmed value in first-seen order. Retain the local key, item, `t_hours`, `store_hours`, `category_code` and warning. The local dictionary maps `code` to `itemid` and `value`. Only 223758 and 228687 define treatment limits. [Clinical checks](02_scoring_simulation/clinical/checks.py) expect the original category ordering for comfort measures. |
| Renal • `renal_history_flags` | From `hosp/diagnoses_icd`, use ICD-9 5856 or ICD-10 N186 for end-stage kidney disease, V451 or Z992 for dialysis dependence, after stripping dots. Retain the local key with `prior_esrd`, `prior_dialysis_dependence`, `index_hospital_esrd` and `index_hospital_dialysis_dependence`. Prior admissions must end before ICU entry. |
| Renal • `rrt_intervals` | `icu/procedureevents` 225441, 225802, 225803, 225805, 225809 and 225955. Use the local key, `start_h`, `actual_status`, `valid_interval` (end after start) and `index_icu_link`. Require all three flags for recorded kidney replacement therapy. |

### eICU and SICdb

The eICU [vital-sign reader](01_cohort/eicu_core/aux/readv.py) depends on an external `vparse` executable. The [consumer](01_cohort/eicu_core/aux/aux.py) expects `vitalPeriodic.bin` and `vitalAperiodic.bin` in the auxiliary private directory. Each 16-byte record contains the local unit key and minute offset as two little-endian signed 32-bit integers, then MAP and heart rate as two little-endian 32-bit floats. Keep rows for eligible candidate stays with at least one measure. Use NaN for absent measures, including heart rate in the aperiodic stream.

SICdb reads the authorised archive directly. The local `SICDB_CHECKS` manifests identify the archive member and compressed checksum for each source. See the [cohort guide](01_cohort/README.md).

## Mortality model inputs

[Data preparation](02_scoring_simulation/Code/data_source.py) and [model fitting](02_scoring_simulation/Code/models.py) use restart status at hour 24, age per decade, recorded female sex, log₂ first-course span in hours and any additional target agent during that course. The basic model is primary in SICdb and eICU.

- **Outcome**. Count deaths in (24, 192] hours after cessation. MIMIC-IV uses admission death time and hospital death flag. SICdb uses `OffsetOfDeath`, including recorded deaths after case closure. eICU uses hospital discharge status and offset, excluding unknown outcomes, unit exit after hospital exit and unit death followed by live hospital discharge.
- **Status**. Separate no restart, restarted then off again for ≥4 hours, support at hour 24 and restarted then off for <4 hours. In eICU, support requires a positive rate in (23, 24] hours without a subsequent all-drug stop. Keep unresolved status separate.
- **Clinical models**. Impute cohort medians for missing continuous measurements before transformations. Divide heart rate and MAP by 10. Use log₂ creatinine in both US cohorts. Add log₂ lactate and platelets and a missing-lactate flag in MIMIC-IV, or a missing-creatinine flag in eICU.

| Additional feature | Derivation |
| --- | --- |
| MIMIC-IV `nemax`, `nelast`, `nelastagent` | Peak and last norepinephrine rates in µg/kg/min, each capped at its 99th percentile before log₂ transformation, plus whether norepinephrine ended with the course. These differ from the multi-agent [equivalent rates](02_scoring_simulation/dose_r7/mimic.py) in Table 1. |
| `surgop`, `imv` | Latest surgical service in `hosp/services` or operative marker 225469, 225470, 225478 or 229585 by hour 4. Ventilation requires item 225792 spanning hour 4 in the index stay. |
| `infection` | Within the 72 hours ending at hour 4, pair an IV antibiotic order in `hosp/prescriptions` with a selected `hosp/microbiologyevents` specimen. Order start minus specimen time must lie in [−24, 72] hours. |
| `priorK`, `lim` | Prior renal history or qualifying therapy started by hour 4. For resuscitation limits, both chart and storage times must be at or before hour 4. Use the status terms in [features.py](01_cohort/vasopressor_core/main/features.py). |
| `prevadm`, `burden` | Use admissions discharged before the index hospital admission. Count earlier diagnoses of heart failure, chronic kidney disease, cancer, diabetes, liver and lung disease, capped at three categories. |
| eICU `op`, `vent`, `timeto` | Operating or recovery room or PACU admission from `patient.unitadmitsource`. Use invasive ventilation or airway evidence in `treatment` or `respiratoryCare` in the 6 hours through hour 4. Calculate log₂(1 + days from unit entry to cessation). |

## Selected sensitivity analyses

- [MIMIC-IV procedure and sedation markers](01_cohort/vasopressor_core/proc/context_marks.py) use `procedureevents` and `inputevents` around a restart. The narrow window runs from 60 minutes before to 30 minutes after restart. The broader window extends 2 hours in either direction. The [eICU approach](01_cohort/eicu_core/aux/aux.py) uses treatment, airway and infusion records.
- For the [pre-restart model](02_scoring_simulation/clinical/pre_restart.py), restrict both measurement and storage to before restart. Select the latest valid heart rate and MAP within 1 hour and lactate within 24 hours.
- For respiratory status at hour 24 in MIMIC-IV, [run.py](02_scoring_simulation/status/run.py) selects device 226732, modes 223849 and 229314, and tidal volume 224685 during (18, 24] hours. [Classification](02_scoring_simulation/status/core.py) checks recording time and airway procedures. A literal “None” cannot confirm room air.
