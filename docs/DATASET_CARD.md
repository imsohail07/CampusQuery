# Dataset Card — Northstar Institute FAQ

## Identity
- Dataset file: `data/college_faq.csv`
- Institution: Northstar Institute of Technology (fictional)
- Records: 100 curated FAQ records
- Categories: 10
- Format: UTF-8 CSV
- Intended use: Local development, retrieval experiments, and evaluation of a dataset-grounded RAG chatbot.

## Important provenance statement
Northstar Institute of Technology is fictional. All policies, contact addresses, timings, fees, eligibility rules, and service descriptions in this dataset are synthetic examples created for this assignment. They must not be represented as facts about a real institution.

Email addresses use the reserved `.example` domain and are not real contact addresses.

## Schema
| Column | Type | Description |
|---|---|---|
| `record_id` | string | Stable unique identifier for a FAQ record |
| `category` | string | One of the ten FAQ subject areas |
| `question` | string | Canonical question represented by the record |
| `answer` | string | Dataset-authoritative answer for that question |
| `keywords` | string | Semicolon-separated retrieval hints |

## Categories
Admissions; Academics; Fees and Scholarships; Examinations; Hostel and Residential Life; Library; Placements and Careers; Student Support; Campus Facilities; IT Services.

## Data quality decisions
- Leading/trailing whitespace is removed by the loader.
- Repeated whitespace is normalized.
- Exact duplicate rows are removed.
- Missing required values and conflicting duplicate IDs cause validation errors.
- The loader retains only the declared schema columns for deterministic downstream processing.

## Limitations
This is a deliberately bounded FAQ corpus, not an official policy handbook. An answer absent from the records must be treated as unavailable. The chatbot must not infer institution policy from general model knowledge.
