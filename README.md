# ECG Signal Lab

[**Open the live interactive dashboard**](https://anika-ecg-signal-lab.streamlit.app/)

An end-to-end portfolio project for analyzing 12-lead ECG time series and comparing a transparent feature-based baseline with a compact convolutional neural network. The experiment uses **real PTB-XL v1.0.3 recordings**, the dataset's official patient-separated folds, and a held-out test set. The [interactive dashboard](app.py) lets you inspect selected test records and both models' scores.

![Lead II before and after filtering](results/signal_processing.png)

## Research question

How well can record-level time and frequency features and a 1D CNN identify the five PTB-XL diagnostic superclasses from 10-second ECGs? Which classes and recordings are hardest to classify?

The task is **multi-label**: a record can have more than one superclass. The classes are normal ECG (NORM), myocardial infarction (MI), ST/T change (STTC), conduction disturbance (CD), and hypertrophy (HYP). These are dataset annotations, not beat-level labels.

## Dataset and evaluation

- **Source:** [PTB-XL v1.0.3 on PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/), 100 Hz 12-lead recordings.
- **Included records:** 21,388 with at least one of the five diagnostic superclasses; no failed waveform reads in this run.
- **Split:** folds 1–8 train (17,084 records), fold 9 validation (2,146), fold 10 test (2,158). The provided folds keep patients separate; the preparation code verifies this.
- **Labels:** diagnostic SCP statements mapped to their superclass using `scp_statements.csv`.
- **Metrics:** macro and micro F1, macro PR-AUC, macro ROC-AUC, exact-match accuracy, and per-class precision, recall, F1, and PR-AUC. Thresholds are chosen on the validation fold only.

![Class distribution](results/class_distribution.png)
![Class co-occurrence](results/label_cooccurrence.png)

## Signal analysis

Each waveform is checked for sample rate, length, lead count, and finite values. A zero-phase 0.5–40 Hz Butterworth bandpass is applied to the 100 Hz data. The baseline receives 96 features: per-lead standard deviation, interquartile range, amplitude range, root-mean-square amplitude, mean absolute sample-to-sample change, and power in three frequency bands. The CNN receives a per-record, per-lead standardized version of the same filtered waveform.

The dashboard and charts show raw and filtered lead II, a power spectrum, and approximate R-peak markers. Those markers are exploratory estimates, not validated beat annotations. Ten-second recordings are too short for a robust heart-rate-variability study.

![Frequency content](results/frequency_spectrum.png)

## Models

| Model | Input | Method |
|---|---|---|
| Feature baseline | 96 engineered time and frequency features | Median imputation, standardization, and one class-balanced logistic regression per label |
| ECG CNN | 12 × 1,000 filtered, standardized samples | Four strided 1D convolution blocks, global average pooling, dropout, and five logits; weighted binary cross-entropy |

The CNN checkpoint is selected by validation macro PR-AUC. Its training uses a fixed seed and early stopping. `results/feature_baseline.joblib` and `results/ecg_cnn.pt` contain the fitted models.

## Results

Results from the completed run are recorded in [metrics.csv](results/metrics.csv) and [per_class_metrics.csv](results/per_class_metrics.csv). These are **test-fold** results from the actual run:

| Model | Macro F1 | Macro PR-AUC | Macro ROC-AUC | Exact-match accuracy |
|---|---:|---:|---:|---:|
| Feature baseline | 0.626 | 0.645 | 0.839 | 0.408 |
| ECG CNN | **0.710** | **0.766** | **0.907** | **0.564** |

The CNN improved test macro PR-AUC by 0.121. A 500-repeat **paired patient bootstrap** gave a 95% percentile interval of **0.099–0.140** for that difference; see [bootstrap_intervals.json](results/bootstrap_intervals.json). It performed best on NORM (PR-AUC 0.912) and worst on HYP (PR-AUC 0.486; F1 0.496), the least represented class in the test fold (262 positives). On HYP, the feature baseline's PR-AUC was higher (0.601), so the CNN's overall gain does not hold for every class. These figures describe this split and training run; they do not measure clinical utility.

![Held-out per-class model comparison](results/model_comparison.png)

![CNN validation performance by epoch](results/training_history.png)

The [error examples](results/error_examples.csv) list high-confidence false positives and false negatives for review. These examples help identify failure patterns; they are not clinical adjudications.

## Run the interactive demo

The demo includes 27 selected test recordings and saved predictions, so it works immediately after installation. It offers record and class selection, raw/filtered traces, lead selection, time zoom, frequency analysis, and model comparisons.

```bash
git clone https://github.com/anika-nur/ecg-signal-lab.git
cd ecg-signal-lab
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. To present the project, show record **9** (normal), **162** (four matching labels), and **274** (a missed hypertrophy label).

## Reproduce the full experiment

Use Python 3.12. The dataset archive is about 1.7 GB; the 100 Hz waveforms extracted from it use about 0.54 GB. Processed arrays and the local environment need additional space. Raw data and the processing cache are intentionally excluded from this deliverable.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-training.txt

python -m ecg_lab.download --dest data
python -m ecg_lab.run --data-dir data --cache-dir cache --results-dir results --prepare
streamlit run app.py
```

For subsequent model runs, omit `--prepare` to reuse the cache. `--epochs` and `--batch-size` can change the CNN training budget. `--limit` is only for development and should not be used for a reported test result.

To run the focused validity tests after installing `pytest`:

```bash
python -m pip install pytest
python -m pytest -q tests
```

## Deploy on Streamlit Community Cloud

Connect this repository at [share.streamlit.io](https://share.streamlit.io), select branch `main`, entrypoint `app.py`, and Python **3.12**. The root `requirements.txt` contains the lightweight dashboard dependencies. No secrets or full dataset download are required. Training dependencies are in `requirements-training.txt`.

## Files

| Path | Purpose |
|---|---|
| `ecg_lab/download.py` | Download and extract the 100 Hz PTB-XL data |
| `ecg_lab/data.py` | Build labels, verify folds, and cache waveforms and features |
| `ecg_lab/signal.py` | Filtering, feature extraction, quality indicators, exploratory peaks |
| `ecg_lab/modeling.py` | Baseline and CNN training |
| `ecg_lab/evaluation.py` | Threshold selection and multi-label metrics |
| `ecg_lab/report.py` | Portfolio figures |
| `ecg_lab/run.py` | Full experiment and dashboard example export |
| `app.py` | Interactive Streamlit record explorer |
| `results/` | Metrics, predictions, charts, model artifacts, and selected ECG examples |

## Interpretation and limits

The test set is separated by patient *within PTB-XL*. Results do not establish performance on other hospitals, devices, or patient populations. Dataset labels may be imperfect, and apparent model scores are not calibrated clinical probabilities. No clinical decisions should be based on this project or dashboard.

## Attribution

The ECG direction was inspired by [yigit-cankurtaran/finishing-project](https://github.com/yigit-cankurtaran/finishing-project). This repository's analysis, feature baseline, evaluation, and dashboard are independent implementations. The selected dashboard waveforms are derived from [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) by Wagner and colleagues, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They were selected and filtered for this project; the complete dataset remains available from PhysioNet. Cite the dataset DOI: [10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45).
