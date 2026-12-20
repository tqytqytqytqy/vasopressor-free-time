# Cohort construction

Table numbers indicate downstream use. The study used a recorded age threshold of 25 years, with a separate US sensitivity analysis at 18 years.

- **MIMIC-IV**. Set MIMIC_IV_DIR to the folder containing the compressed hosp and icu tables. MIMIC_LINK_CHECKS points to a local source manifest and the reference cohort index. Set MIMIC_LOOKUP and MIMIC_RENAL to your protected procedure and renal feature directories. These include cohort indices, schemas, event arrays and local mappings. The stages are linkage, ingestion, procedure markers, courses and features.
- **SICdb**. SICDB_ZIP points to the authorised archive. SICDB_CHECKS contains the local source_manifest.json and medication_source_manifest.json with archive member names and checksums. The source reader verifies the checksums before the course analysis.
- **eICU**. EICU_DIR points to the directory containing the compressed tables and SHA256SUMS.txt. Prepare the main read and core stages and the auxiliary inputs before features and plus. Rebuilding the vital-sign cache in readv.py requires the original local vparse executable in the auxiliary private directory. That helper and the caches are not distributed.

Run each stage in a separate Python process to avoid name conflicts between cohort modules. Never save data or generated outputs in the Git checkout.

| Source | Related tables or figures | Task |
| --- | --- | --- |
| [eicu_core/aux/aux.py](eicu_core/aux/aux.py) | Table 1, S3, S7 | Derives laboratory, treatment and vital-sign covariates from the local eICU cache. |
| [eicu_core/aux/readlab.py](eicu_core/aux/readlab.py) | Table 1, S3 | Reads selected laboratory and treatment records. |
| [eicu_core/aux/readv.py](eicu_core/aux/readv.py) | Table 1, S3 | Reads compressed eICU vital signs through the local vparse helper. |
| [eicu_core/aux/sources.py](eicu_core/aux/sources.py) | Table 1, S3 | Prepares eICU medication, respiratory and procedure inputs. |
| [eicu_core/main/core.py](eicu_core/main/core.py) | Fig. 1, S1–S3, S13 | Interprets charted rates and explicit stops and derives the eICU cohort. |
| [eicu_core/main/features.py](eicu_core/main/features.py) | Table 1, S5–S8 | Derives eICU patient features, treatment state and mortality variables. |
| [eicu_core/main/plus.py](eicu_core/main/plus.py) | Table 1, S7, S13 | Adds APACHE information and repeated zero-rate documentation checks. |
| [eicu_core/main/read.py](eicu_core/main/read.py) | Fig. 1, Table 1 | Verifies eICU source files and reads patient and infusion records. |
| [mimic_link/link.py](mimic_link/link.py) | Fig. 1, S13D | Links admissions to ICU stays and checks the first eligible adult stay against the local cohort index. |
| [vasopressor_core/main/course.py](vasopressor_core/main/course.py) | Tables 1–2, S1–S3 | Groups infusion intervals into courses and defines the first cessation and restart. |
| [vasopressor_core/main/features.py](vasopressor_core/main/features.py) | Table 1, S5–S8 | Derives covariates and hour 24 treatment status and prepares mortality model inputs. |
| [vasopressor_core/main/ingest.py](vasopressor_core/main/ingest.py) | Table 1, S3, S14–S15 | Extracts medication intervals, vital signs, laboratory measurements and infection markers. |
| [vasopressor_core/main/shared.py](vasopressor_core/main/shared.py) | Tables 1–2, Fig. 1 | Applies the recorded-age threshold, sets observation boundaries and loads indexed clinical features. |
| [vasopressor_core/proc/context_marks.py](vasopressor_core/proc/context_marks.py) | S3, S15 | Identifies procedure and sedation markers around restart. |
| [vasopressor_core/sic/main.py](vasopressor_core/sic/main.py) | Table 2, S1–S3, S7 | Builds SICdb courses, event times and paired summaries. |
| [vasopressor_core/sic/source.py](vasopressor_core/sic/source.py) | Fig. 1, Table 1 | Reads SICdb case, drug dictionary and medication streams and applies case-entry criteria. |
