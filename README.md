# Risk Model: Readmission and Churn

A risk score says who is likely to have an outcome. A business needs to know who to act on. This project takes two predictive models from raw public data to that decision: it scores each person's risk, calibrates the scores so they mean what they say, sets the targeting threshold from the intervention's cost and value, explains what drives the risk, and ships a batch scoring job with drift checks and a small API.

One pipeline runs two case studies:

- **Healthcare:** will a discharged diabetic patient be readmitted within 30 days? The decision is who gets post-discharge care-transition outreach.
- **Tech:** will a music-streaming subscriber let their plan lapse? The decision is who gets a retention offer.

## Both models pay for themselves only when targeted at the top of the risk ranking

| Case | Data | Test AUC (logistic → boosted) | Chosen threshold | Targets | Outcomes reached | Net value per 1,000 people |
| --- | --- | --- | --- | --- | --- | --- |
| Readmission | UCI, 99,343 hospital encounters | 0.665 → **0.677** | risk ≥ 12.1% | 35% of patients | 58% of readmissions | **+$55,469** (treat everyone: −$64,276) |
| Churn | KKBox, 79,933 subscribers | 0.911 → **0.928** | risk ≥ 56.5% | 9% of subscribers | 78% of churners | **+NT$8,017** (treat everyone: −NT$121,806) |

In both cases, reaching everyone loses money, and reaching the right slice makes money. The thresholds were chosen on a validation set and then applied once to the test set. They capture 96% (readmission) and 99% (churn) of the best net value any threshold could have reached on the test data.

The churn case also shows why the pipeline cuts every feature off at a decision date. The same model built on KKBox the way many competition notebooks built it scores an AUC of **0.996**, a result created by leakage (see below).

## How the pipeline works

1. **Build point-in-time features** (`scripts/build_features.py`). Each case's features use only what was known at the moment the decision would be made.
2. **Split without leakage** (`scripts/train.py`): 60% train, 20% validation, 20% test. Readmission splits by patient, so no patient appears on both sides; churn splits subscribers at random within one cohort.
3. **Fit two models.** A logistic regression baseline (one-hot categories, log-scaled numerics), then LightGBM gradient boosting with early stopping on the validation set.
4. **Calibrate.** Isotonic regression on the validation set maps boosted scores to probabilities, so a 30% score means about 30% of such people have the outcome. The decision step depends on that.
5. **Evaluate on the test set:** AUC, precision-recall AUC, Brier score, log loss, top-decile lift, and a calibration chart.
6. **Set the decision threshold.** Net value of acting on the top *k* people = (share of outcomes the intervention prevents × value per prevented outcome × outcomes reached) − (cost × *k*). The threshold that maximizes it on validation is stored with the model, and the result is reported across a range of values.
7. **Explain.** TreeSHAP contributions (LightGBM's built-in `pred_contrib`) rank the drivers of risk.
8. **Score and monitor** (`scripts/score.py`). The batch job scores a file, flags who to target, and compares the batch with the training data using the Population Stability Index (PSI) for every feature and for the score.
9. **Serve** (`src/riskmodel/api.py`). A FastAPI endpoint scores records on request with the same model and threshold.

`tests/test_pipeline.py` checks the leakage guards, the readmission exclusions and the API.

## Healthcare case: prior hospital stays drive readmission risk, and outreach pays when aimed at the top third

### The data excludes patients who could not be readmitted

The [UCI Diabetes 130-US Hospitals dataset](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) covers 101,766 inpatient encounters of diabetic patients at 130 US hospitals, 1999–2008. Following Strack et al. (2014), the pipeline drops encounters that ended in death or hospice, leaving **99,343 encounters from 69,990 patients**, of whom **11.4%** were readmitted within 30 days.

Features: age, prior-year inpatient, ER and outpatient visits, length of stay, lab tests, procedures, medications, number of diagnoses, diagnosis groups (ICD-9 chapters), admission type and source, discharge destination, admitting specialty, payer, HbA1c and glucose results, and diabetes medications and changes.

The data carries no dates, so the split can't be by time. It's by patient instead: train 59,814, validation 19,727, test 19,802 encounters, with no patient in more than one set.

### The boosted model ranks better than the baseline, and both are calibrated

| Model | AUC | PR-AUC | Brier | Top-decile readmission rate (lift) |
| --- | --- | --- | --- | --- |
| Logistic regression | 0.665 | 0.215 | 0.095 | 26.5% (2.4×) |
| Gradient boosting, calibrated | **0.677** | **0.227** | **0.094** | **28.5% (2.5×)** |

An AUC near 0.68 is typical for this dataset; 30-day readmission is hard to predict from a single encounter's record. The model's value is in the ranking: the top decile is readmitted at 28.5%, two and a half times the 11.2% test rate.

![Readmission calibration](results/readmission/calibration.png)

### Outreach is worth it for the riskiest 35%, under the base-case assumptions

Base case (assumptions, not sourced figures): outreach costs **$400** per patient, prevents **20%** of the readmissions it reaches, and each prevented readmission is worth **$15,000**. Outreach breaks even for a patient whose risk is above $400 ÷ (20% × $15,000) = 13.3%.

![Readmission net value](results/readmission/net_value.png)

The threshold chosen on validation (risk ≥ 12.1%) targets 35% of test patients and reaches 58% of the readmissions, for an expected net value of **$55,469 per 1,000 discharged patients**. Reaching every patient would lose $64,276 per 1,000.

The right share depends heavily on what a prevented readmission is worth:

| Value per prevented readmission | Best share to target | Net value per 1,000 patients |
| --- | --- | --- |
| $5,000 | 1% | +$1,656 |
| $10,000 | 10% | +$17,534 |
| $15,000 (base case) | 25% | +$57,620 |
| $20,000 | 40% | +$124,270 |
| $25,000 | 60% | +$203,050 |

### Prior inpatient stays and discharge destination drive the risk

![Readmission drivers](results/readmission/drivers.png)

A patient's inpatient stays in the prior year matter most: frequent recent admissions mark the patients most likely to return. Where the patient was discharged to (home, home health, a skilled nursing facility) comes second. Payer, primary diagnosis group, admitting specialty, older age, more diagnoses and longer stays follow.

## Tech case: a clean churn model, and what the leaky one would have claimed

### KKBox's transaction file mostly records the outcome itself

The [KKBox Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge) (WSDM Cup 2018) labels 970,960 subscribers of a Taiwanese music-streaming service as churned or not, using the v2 files. A subscriber churns if they don't buy a new subscription within 30 days of their plan expiring.

Looking at the data before modeling showed a problem. 840,892 of the labeled subscribers have no transaction before March 2017; their only records are March payments, which are mostly the renewals that decide the label. Having any March transaction cuts the churn rate to about 5%; having none puts it at 79%. Features built from those records leak the answer.

### The pipeline cuts every feature off at a decision date

The clean version scores each subscriber as of **March 8, 2017**, using only what was known then:

- **Who is included:** subscribers with a transaction from before March whose plan runs past March 8 and ends within 60 days of it. Their renewal decision is coming up and can't already be in the data. Beyond 60 days, KKBox marks most subscribers as churned even though their plan hasn't ended, a labeling quirk no retention team could act on, so they're left out.
- **What the features use:** transactions dated before March 8, listening logs from March 1–7, and membership details (city, age, registration channel and date).

That leaves **79,933 subscribers**, of whom **10.1%** churned. They're split at random (train 47,959, validation 15,987, test 15,987), since the labels cover only one cohort and no time-based split is possible.

### The leaky version looks better and means nothing

| Version | Subscribers | AUC (logistic → boosted) | PR-AUC (boosted) |
| --- | --- | --- | --- |
| Leaky: all subscribers, all March transactions and logs | 970,960 | 0.972 → **0.996** | 0.961 |
| Clean: features cut off at March 8 | 79,933 | 0.911 → **0.928** | 0.845 |

The leaky model's near-perfect score comes from reading the renewals themselves. Only the clean model could be used on a real subscriber before their plan ends.

Even the clean model's 0.928 likely overstates what a retention team would see. Its strongest feature is the days since a subscriber's first *recorded* transaction: about 2,500 subscribers whose first visible transaction falls 31–60 days before the decision date churn at 90%. That pattern appears to come from how KKBox assembled the v2 files rather than from subscriber behavior. It uses only information from before the decision date, so it isn't leakage, but it shouldn't be read as a behavioral finding.

![Churn calibration](results/churn/calibration.png)

### A retention offer pays only for subscribers above 56% risk

Base case (assumptions): the offer is one free month, costing **NT$149** (the price of a 30-day plan); it keeps **30%** of the would-be churners it reaches; and a kept subscriber is worth **NT$894**, six more months at NT$149. The offer breaks even above NT$149 ÷ (30% × NT$894) = 55.6% risk.

![Churn net value](results/churn/net_value.png)

The threshold chosen on validation (risk ≥ 56.5%) targets 9% of test subscribers and reaches 78% of the churners, for an expected **NT$8,017 per 1,000 subscribers**. Sending the offer to everyone would lose NT$121,806 per 1,000.

| Value of a kept subscriber | Best share to target | Net value per 1,000 subscribers |
| --- | --- | --- |
| NT$447 (3 months) | None: the offer never pays | NT$0 |
| NT$894 (6 months, base case) | 9% | +NT$8,062 |
| NT$1,341 (9 months) | 9% | +NT$18,844 |
| NT$1,788 (12 months) | 10% | +NT$29,878 |

### Listening behavior adds signal on top of account history

![Churn drivers](results/churn/drivers.png)

Beyond the history-length artifact above, the drivers are what a retention team would expect: how soon the plan expires, how long the subscriber has been registered (longer lowers risk), payment method, time since the last payment, and age. First-week listening adds signal: subscribers who skip more songs early are at higher risk, and those who listen more hours are at lower risk.

## The scoring job flags shifted batches before anyone acts on their scores

`scripts/score.py` scores a batch and writes a drift report. Each feature's PSI compares the batch with the training data: below 0.10 is stable, 0.10–0.25 is worth a look, above 0.25 is an alert.

To show the checks working, each case was scored twice: once on its held-out test set, and once on a deliberately shifted demo batch built from it (`scripts/make_demo_batches.py`).

| Batch | Records | Score PSI | Feature alerts |
| --- | --- | --- | --- |
| Readmission, test set | 19,802 | 0.001 (stable) | None |
| Readmission, patients aged 70+ only (demo) | 8,874 | 0.163 (watch) | Age (PSI 4.52), payer (0.27) |
| Churn, test set | 15,987 | 0.000 (stable) | None |
| Churn, subscribers with no first-week listening (demo) | 2,800 | 1.118 (alert) | All six listening features |

The reports name the features that moved, which tells a reviewer where to look before the scores reach a care team or a marketing system.

## Run it

```bash
pip install -r requirements.txt
bash scripts/get_data.sh                         # UCI readmission data
# KKBox: sign in to Kaggle, accept the competition rules, download
# train_v2, members_v3, transactions_v2 and user_logs_v2 (.csv.7z),
# extract the CSVs into data/raw/
python scripts/build_features.py                 # about 1 minute
python scripts/train.py readmission              # about 30 seconds
python scripts/train.py churn                    # about 30 seconds
python scripts/train.py churn_leaky              # comparison only; about 5 minutes
python scripts/make_demo_batches.py
python scripts/score.py churn data/batches/churn_test.parquet --name test_batch
uvicorn riskmodel.api:app --app-dir src --port 8000
pytest -q
```

Example API call:

```bash
curl -X POST localhost:8000/score/churn -H 'content-type: application/json' \
  -d '{"records": [{"last_auto_renew": 0, "days_until_expiry": 30, "log_active_days": 1}]}'
```

Fields a record omits are treated as missing, the same way the batch job treats them.

## Assumptions and limitations

- **Costs, effects and values are assumptions** chosen to be plausible, not sourced figures. The threshold tables show how the decision changes as the value assumption moves; the cost and effect assumptions shift the break-even risk the same way.
- **Neither dataset supports a time-based split.** UCI has no dates, and the KKBox labels cover one cohort. Readmission is split by patient, and churn features are cut off at a decision date.
- **The churn AUC is inflated by a data artifact** (see above). Treat the churn case as a demonstration of leakage control and decision-setting, not as an estimate of how well churn can be predicted.
- **The drift demos use filtered subsets of the test set**, not real later data.
- **Effects are applied uniformly.** Real interventions work better for some people than others; [a companion project](https://github.com/alpittampalli/uplift-targeting-study) models that directly. A risk score says who is likely to be readmitted or to churn; an uplift model says whom the intervention would actually change.

## Repository layout

```
scripts/
  get_data.sh            download the UCI data
  build_features.py      point-in-time feature tables for every case
  train.py               fit, calibrate, evaluate, set threshold, explain; saves the model
  score.py               batch scoring job with drift report
  make_demo_batches.py   shifted batches for the drift demo
src/riskmodel/
  data_readmission.py    UCI cleaning and features
  data_churn.py          KKBox features as of a decision date (clean and leaky versions)
  cases.py               per-case settings and assumptions
  model.py               calibrated LightGBM model, logistic baseline, drift references
  evaluate.py            metrics, net-value threshold, charts
  monitor.py             PSI drift checks
  api.py                 FastAPI scoring service
  labels.py              plain-language feature names
tests/test_pipeline.py   leakage guards, exclusions, API
results/<case>/          metrics.json, calibration, net value, drivers, threshold sensitivity, monitoring
```

## Data and citation

Raw data isn't redistributed here.

- UCI Diabetes 130-US Hospitals: CC BY 4.0. Strack, B. et al. (2014), "Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records," *BioMed Research International*.
- KKBox Churn Prediction Challenge (WSDM Cup 2018): available through Kaggle under the competition's rules.

Code: MIT License.
