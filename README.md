# Placement Intelligence & Personalized Career Analytics Platform

A data science and machine learning system for a college Training & Placement Office (TPO).
It turns historical placement records into company-level recruitment intelligence, scores each
student's profile against those patterns, identifies skill gaps, and produces a prioritised,
evidence-backed improvement plan — while giving the TPO a dashboard over the whole cohort.

> **Analyze the past, understand the present, and prepare for the future.**

---

## Quick start

```bash
pip install -r requirements.txt
```

```bash
python -m src.pipeline
```

```bash
streamlit run app/Home.py
```

The pipeline reads `data/raw/synthetic_placements.csv`, cleans it, engineers features and trains
the models. The app opens at <http://localhost:8501>.

---

## Data status

The configured input is `data/raw/synthetic_placements.csv`. It contains 7,779 illustrative drive
records with 14 company names, including Cognizant, Infosys, Zoho and Bosch. Google is not present
in this file. The rows and outcomes are synthetic, so the metrics are not evidence about real
companies or students. The filename is historical; the pipeline uses this file because it is
explicitly configured in `config/column_mapping.yaml`.

Do not run `python -m src.pipeline --regenerate` for this dataset. That option is only for the
generated fallback data and is blocked while `source.file` is configured. Run
`python -m src.pipeline` to rebuild the processed data, reports and models from the configured CSV.

### Switching to another TPO dataset

1. Put the file in `data/raw/` (`.csv`, `.xlsx`, `.xls`, `.parquet` or `.json` all work).
2. Open `config/column_mapping.yaml` and set:
   ```yaml
   source:
     file: "data/raw/your_file.xlsx"
     sheet: 0
   ```
3. Check the `mapping:` block. Each canonical field lists the column names it will accept
   (case, spaces, dots and underscores are ignored). Add whatever the real sheet calls them.
4. Run `python -m src.pipeline`. The loader reports every column it could not find and every
   raw column it did not use — that report is your checklist.

Missing columns are filled with `NaN` rather than crashing, so a partial sheet still runs end to
end. **Nothing outside `config/column_mapping.yaml` needs to change.**

### If you also get student resumes

Drop them in `data/resumes/` (PDF, DOCX or TXT). `src/resume/parser.py` extracts skills, CGPA,
projects, internships and certifications; `parse_directory()` batch-processes a folder. If the
resumes never materialise, the module is self-contained — deleting `src/resume/parser.py` and
`extract.py` costs you the upload feature and nothing else, since `skills_db.py` (the taxonomy)
is used throughout and must stay.

---

## What the modules do

| Module                                   | Responsibility                                                                |
| ---------------------------------------- | ----------------------------------------------------------------------------- |
| `src/config.py`                          | Paths, canonical schema, scoring weights, effort constants                    |
| `src/data/generate_synthetic.py`         | Realistic stand-in dataset with genuine, learnable signal                     |
| `src/data/loader.py`                     | Maps any source file to the canonical schema; normalises messy outcome labels |
| `src/data/preprocess.py`                 | Range-checking, de-duplication, imputation, feature engineering               |
| `src/resume/skills_db.py`                | Skill taxonomy (~120 skills, 12 categories) and alias normalisation           |
| `src/resume/extract.py`                  | Text extraction from PDF/DOCX/TXT                                             |
| `src/resume/parser.py`                   | Section classification + entity extraction → structured profile               |
| `src/analysis/company_intel.py`          | Statistical profile of each company's past selections; demand trends          |
| `src/analysis/selection_vs_rejection.py` | What separated selected from rejected candidates                              |
| `src/scoring/company_fit.py`             | The 0–100 Company-Fit Score with component breakdown                          |
| `src/scoring/skill_gap.py`               | Missing skills ranked by how much they differentiated outcomes                |
| `src/models/train.py`                    | Model selection across 4 classifiers, calibration, honest metrics             |
| `src/models/predict.py`                  | Scoring student profiles                                                      |
| `src/models/explain.py`                  | SHAP global and local explanations, with a permutation fallback               |
| `src/recommend/engine.py`                | Prioritised recommendations and What-If simulation                            |
| `app/`                                   | Streamlit interface (5 pages)                                                 |

---

## Design decisions worth knowing

**The fit score is anchored at 50.** A score of 50 means "your profile matches the median
candidate this company previously selected". It is a _similarity_ measure, not a probability.
The ML estimate — shown alongside it — is the probability-like number, and it is calibrated
(isotonic) so it can be read as one.

**Comparisons exclude candidates who were never shortlisted.** Comparing selected students
against everyone who applied would mostly rediscover the CGPA eligibility filter and inflate
every other gap. `selection_vs_rejection` compares against candidates who _were_ shortlisted
and still did not get an offer.

**Gaps are ranked by what differentiated, not by what was common.** Nearly every selected
candidate lists DSA and Git — so do the rejected ones. The engine separates "common among
selections" from "present in selections and absent in rejections", and ranks by the latter.

**Recommendations are measured, not guessed.** Each suggestion is produced by building a
modified copy of the profile, re-running the scorer and the model, and reporting the actual
deltas. Priority is fit-points gained per week of estimated effort, so a 3-week certification
worth 4 points outranks a 20-week CGPA push worth 5.

**Eligibility floors are distinguished from gradients.** `detect_thresholds()` reports both the
highest value below which essentially nobody was selected (a gate) and the cut that most raises
the selection rate (a target). Conflating them tells students a soft trend is a hard rule.

**The platform states what it cannot know.** Every company page reports the share of
strong-profile candidates who were rejected anyway. On the synthetic data this often exceeds
70%, which is exactly the point: resume-derived scores explain part of the outcome, not all of it.

---

## Testing

```bash
python -m pytest tests -q
```

35 tests cover the column-mapping contract, outcome normalisation, cleaning rules, scoring
bounds and monotonicity, what-if consistency, and resume-parser extraction accuracy.

---

## Project layout

```
config/column_mapping.yaml   ← the only file to edit when real data arrives
data/raw/                    ← put the TPO file here
data/resumes/                ← put student resumes here
data/processed/              ← cached cleaned dataset
models/                      ← trained models + metrics
notebooks/                   ← EDA walkthrough
reports/                     ← pipeline summary + exports
src/                         ← all logic
app/                         ← Streamlit UI
tests/                       ← pytest suite
```

---

## Known limitations

- **Aptitude and communication scores** are rarely recorded in placement sheets. If the TPO data
  lacks them, those components score a neutral 50 and the UI says so.
- **DSA proficiency from resumes** is inferred from coding-platform stats (problems solved,
  contest rating) via a heuristic mapping. It is presented as an editable estimate, not a fact.
- **Company profiles need volume.** Below 8 historical selections a profile is flagged
  "indicative only" throughout the UI. Several companies in a real single-year export will fall
  below that line.
- **Streamlit session state** is per-browser-session; a page refresh clears the profile. The
  sidebar offers profile download/restore as JSON to work around this. Nothing is stored
  server-side.
- **Selection bias.** The data only contains students who applied. Students who self-selected out
  of a drive are invisible, so selection rates describe applicants, not the whole cohort.
