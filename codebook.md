# Codebook: BUAN/ECON 381 project (two datasets)

Regression task: U.S. Department of Education College Scorecard, institution-level data (Dataset A). Classification task: HMDA 2024 mortgage applications, San Diego County (Dataset B).

## 1. Prediction problems
- **Regression (Dataset A).** Predict the median earnings, in dollars, of a college's former students 10 years after they entered, from the college's tuition, average faculty salary, spending per student, Pell share, federal loan share, undergraduate enrollment, part-time share, control and predominant degree, in order to decide which colleges a student-loan lender or employer should treat as stronger bets. Key numeric input for the polynomial models: the numeric input with the highest correlation with earnings, expected to be `faculty_salary_monthly` (Pearson 0.65 in a first look; Step 2 confirms it).
- **Classification (Dataset B).** Predict whether a mortgage application is denied (1) or approved (0) from loan amount, income, property value, debt-to-income ratio, loan-to-value ratio, loan term, loan type, loan purpose, lien position and line-of-credit flag, in order to decide which applicants need a stronger file or a different loan type.
- The two tasks use different sources and different outputs.

## 2. Dataset A: College Scorecard (regression)

### 2.1 Provenance
- **Source:** U.S. Department of Education, College Scorecard (collegescorecard.ed.gov/data). It combines federal student-aid records, Treasury earnings records and the Integrated Postsecondary Education Data System (IPEDS) surveys that colleges file with the federal government.
- **How it was collected:** Schools report to IPEDS and to federal student aid systems. Earnings are measured from tax records of former students who received federal aid, and the Department of Education publishes the institution-level aggregates.
- **File:** "Most Recent Institution-Level Data", `Most-Recent-Cohorts-Institution_11022026.zip`, containing `Most-Recent-Cohorts-Institution.csv` with 6,272 institutions and 3,379 fields. The site lists the data as last updated 10 June 2026. Downloaded 2026-12-18. The zip is saved untouched as `Most-Recent-Cohorts-Institution_11022026_RAW.zip`.
- **SHA-256 of the zip:** `4c31be45bb6defc17a972a8084a88d3d7ba4a4044884ea9529c03c7570a7305d`
- **License / terms:** U.S. government data published for public use. The Data.gov listing points to a license page; the exact wording still needs to be copied here. Cite U.S. Department of Education, College Scorecard, with the download date.
- **Variable dictionary:** `CollegeScorecardDataDictionary.xlsx` (sheet "Institution_Data_Dictionary" and the "Most_Recent_Inst_Cohort_Map" sheet, which gives the year each variable describes).
- **One row** is one institution (a campus group with one federal OPE ID).

### 2.2 Variables used
| Variable | Source field | Type | Definition and recode |
|---|---|---|---|
| `earnings` | MD_EARN_WNE_P10 | output, dollars | Median earnings of students working and not enrolled 10 years after entry. Pooled 2011-12 and 2012-13 entry cohorts, measured in 2022 and 2023, in 2024 dollars. Only students who received federal aid are included. |
| `tuition_in_state` | TUITIONFEE_IN | numeric, dollars | In-state tuition and fees, academic year 2025-26. |
| `faculty_salary_monthly` | AVGFACSAL | numeric, dollars | Average monthly salary of full-time instructional faculty, 2024-25. |
| `instr_spend_per_fte` | INEXPFTE | numeric, dollars | Instructional spending per full-time-equivalent student, FY2024. |
| `pct_pell` | PCTPELL | numeric, percent | Share of undergraduates receiving a Pell grant, 2024-25. Decimal share multiplied by 100. |
| `pct_fed_loan` | PCTFLOAN | numeric, percent | Share of undergraduates receiving a federal student loan, 2024-25. Decimal share multiplied by 100. |
| `undergrad_enrollment` | UGDS | numeric, students | Degree- or certificate-seeking undergraduates, fall 2024. |
| `pct_part_time` | PPTUG_EF | numeric, percent | Share of degree- or certificate-seeking undergraduates enrolled part time, fall 2024. Decimal share multiplied by 100. |
| `control` | CONTROL | category | Public (1), Private nonprofit (2), Private for-profit (3). |
| `predominant_degree` | PREDDEG | category | Certificate (1), Associate (2), Bachelor (3). |

### 2.3 Leakage and variables not used
- Other outcomes of the same former students are measured after they leave school, so they are removed: the earnings measures at other horizons (6 and 8 years), loan repayment and default rates, median debt, completion and retention rates.
- Fields that measure the earnings cohort itself (`FIRST_GEN`, `MEDIAN_HH_INC`; the dictionary marks them discontinued) are not used.
- Admission rate and SAT averages are reported by fewer than a third of schools (mostly selective four-year schools), and cost of attendance duplicates tuition, so none of the three is used.
- **Timing caveat.** The school characteristics describe 2024-26, while the earnings are for students who entered in 2011-13. The task therefore asks what a school's current profile says about the earnings of its former students, which is a cross-sectional question, not a forecast for a new cohort.

### 2.4 Cleaning log
| Step | Rows before | Rows after | Dropped |
|---|---:|---:|---:|
| Raw file as downloaded (Most-Recent-Cohorts-Institution.csv, one row per institution) | 6,272 | 6,272 | 0 |
| Keep institutions currently operating (CURROPER = 1) | 6,272 | 6,196 | 76 |
| Keep institutions whose predominant degree is certificate, associate's or bachelor's (PREDDEG = 1, 2, 3); drops not-classified and graduate-only schools | 6,196 | 5,487 | 709 |
| Drop institutions with no reported median earnings (blank or privacy suppressed) | 5,487 | 4,816 | 671 |
| Drop institutions missing any numeric input (tuition, faculty salary, spending, Pell share, loan share, enrollment, part-time share) | 4,816 | 2,997 | 1,819 |
| Drop institutions with zero reported undergraduate enrollment | 2,997 | 2,997 | 0 |

**Result:** 2,997 institutions, and every one is used (no sampling is needed). Median earnings: mean $53,941, median $50,211, standard deviation $16,795, range $19,092 to $166,642. The cleaned file is `scorecard_regression_clean_full.csv`.

## 3. Dataset B: HMDA 2024, San Diego County (classification)

### 3.1 Provenance
- **Source:** Home Mortgage Disclosure Act (HMDA) public loan-level data, published by the FFIEC / CFPB.
- **How it was collected:** Lenders covered by HMDA report each mortgage application and its outcome to regulators. The CFPB publishes the public version with some fields modified or rounded to protect applicant privacy (loan amounts and property values appear rounded, e.g. values ending in 5,000).
- **Retrieved from:** HMDA Data Browser, ffiec.cfpb.gov/data-browser/data/2024 (data year 2024, drawn from the One Year static dataset).
- **Filters used at download:** County 06073 San Diego County, California. Action Taken = 1 (originated), 2 (approved but not accepted), 3 (denied). No institution filter.
- **Downloaded:** 2026-12-16. **Raw file:** `hmda_2024_sandiego_county_actions_1-2-3_RAW.csv` (originally `county_06073_actions_taken_1-2-3.csv`), 66,815 rows x 99 fields, never edited.
- **SHA-256:** `8acf27baf68e41ffecbfe0939e790d6ecddf92191c47672b390fc0a2d1c701f0`
- **License / terms:** The Data.gov listing for the national snapshot says "License not specified". Cite FFIEC/CFPB as the source and the download date. (To confirm: hmdahelp@cfpb.gov.)
- **Field definitions:** FFIEC HMDA data fields documentation, linked from the Data Browser page.

### 3.2 Variables used
| Variable | Type | Definition and recode |
|---|---|---|
| `denied` | output, 0/1 | 1 if action_taken = 3 (denied). 0 if action_taken = 1 (originated) or 2 (approved but not accepted). |
| `loan_amount` | numeric, dollars | Loan amount (rounded in the public data). |
| `income` | numeric, dollars | Applicant income. HMDA reports thousands of dollars, multiplied by 1,000. |
| `property_value` | numeric, dollars | Value of the property securing the loan (rounded in the public data). |
| `dti` | numeric, percent | Debt-to-income ratio. Exact values 36 to 49 kept. Bins converted to midpoints: <20% -> 15, 20%-<30% -> 25, 30%-<36% -> 33, 50%-60% -> 55, >60% -> 65. |
| `ltv` | numeric, percent | Combined loan-to-value ratio (`loan_to_value_ratio`). |
| `loan_term` | numeric, months | Months until the loan matures. |
| `loan_type` | category | Conventional, FHA, VA, USDA. |
| `loan_purpose` | category | Purchase (1), Home improvement (2), Other purpose (4), Refinance (31), Cash-out refinance (32). |
| `lien_subordinate` | 0/1 | 1 if second lien (lien_status = 2). |
| `open_end_loc` | 0/1 | 1 if an open-end line of credit such as a HELOC. |

### 3.3 Leakage and variables not used
- `interest_rate`, `rate_spread`, `total_loan_costs`, `total_points_and_fees`, `origination_charges`, `discount_points`, `lender_credits` and the other pricing fields are filled in only for loans that were made (`interest_rate` is blank for 100% of denied rows), so they are removed.
- `denial_reason-1` to `denial_reason-4` and `aus-1` to `aus-5` come from the lender's decision process and are removed. `purchaser_type` and `action_taken` encode the outcome and are not inputs.
- Applicant and co-applicant race, ethnicity, sex and age fields (and the derived versions) are protected characteristics and are not used as predictors.
- The public HMDA data has no credit score, which limits how well denial can be predicted.

### 3.4 Cleaning log
Shared population filters:
| Step | Rows before | Rows after | Dropped |
|---|---:|---:|---:|
| Raw file as downloaded (action_taken = 1, 2, 3; San Diego County; 2024) | 66,815 | 66,815 | 0 |
| Keep one-unit properties (total_units = 1) | 66,815 | 64,563 | 2,252 |
| Keep principal residences (occupancy_type = 1) | 64,563 | 58,383 | 6,180 |
| Keep non-business-purpose loans (business_or_commercial_purpose = 2) | 58,383 | 58,087 | 296 |
| Drop reverse mortgages (reverse_mortgage = 1 or 1111) | 58,087 | 57,287 | 800 |
| Drop loan_purpose = 5 (not applicable) | 57,287 | 57,287 | 0 |

Classification-specific steps:
| Step | Rows before | Rows after | Dropped |
|---|---:|---:|---:|
| Start from common population | 57,287 | 57,287 | 0 |
| Drop rows missing loan_amount, income, property_value, DTI, LTV or loan_term (blank or 'Exempt') | 57,287 | 51,082 | 6,205 |
| Drop non-positive income | 51,082 | 50,504 | 578 |
| Drop outliers: income > $5M, loan_amount > $10M or property_value > $20M (placeholder / data-entry values) | 50,504 | 50,462 | 42 |
| Keep 0 < LTV <= 150 | 50,462 | 50,439 | 23 |

Other recodes: "Exempt" values in numeric fields treated as missing; `income` converted from thousands to dollars; `dti` converted as described above; `lien_status` recoded to `lien_subordinate`; `open-end_line_of_credit` renamed `open_end_loc` and recoded 0/1; `loan_to_value_ratio` renamed `ltv`; `loan_type` and `loan_purpose` recoded to text labels.

**Result:** 50,439 applications, denial rate 21.8% (the 2,500-row sample has 22.2%). The minority class clears the 20% requirement, but not by a wide margin.

### 3.5 Sampling
A simple random sample of 2,500 applications, drawn with seed 381 (`DataFrame.sample(n=2500, random_state=381)`). The full cleaned file (`hmda_classification_clean_full_50439.csv`) is kept in the repository for reference; the R and Python scripts read the sample and the partition files.

## 4. Known limitations
- **Scorecard:** earnings cover only former students who received federal aid, so they describe aided students, not all graduates.
- **Scorecard:** requiring every numeric input removed 1,819 of 4,816 institutions with earnings (38%), mostly schools that do not report faculty salary or tuition. The remaining schools skew toward established colleges, and only 280 are private for-profit schools.
- **Scorecard:** the inputs are measured years after the earnings cohort entered school (see section 2.3).
- **HMDA:** rows missing debt-to-income ratio or other key fields were dropped rather than imputed (6,205 of 57,287 rows). Missing debt-to-income was similar for denied and approved applications in the raw file (11% vs 10%).
- **HMDA:** approved-but-not-accepted loans count as approved. HELOCs are included and carry a flag. The less common class is 21.8% of rows, just above the 20% minimum.
- Both datasets have right-skewed numeric variables (earnings, tuition, income, property value).

## Appendix. Files in this repository (`data/`)
- `hmda_2024_sandiego_county_actions_1-2-3_RAW.csv` and `Most-Recent-Cohorts-Institution_11022026_RAW.zip`: the raw downloads, never edited.
- `scorecard_regression_clean_full.csv`: Dataset A, the 2,997 cleaned institutions. `dataset_A_college_scorecard_2997.csv` is the same file under the name the page and the scripts use.
- `hmda_classification_clean_full_50439.csv`: all 50,439 cleaned HMDA applications. `dataset_B_hmda_sample_2500.csv` is the seed-381 sample of 2,500 that the page uses.
- `partition_A_seed381_train70_k5.csv` and `partition_B_seed381_train70_k5.csv`: the page's training/holdout split and fold of every row at seed 381, 70% training, K = 5.
