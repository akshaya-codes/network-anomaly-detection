# Intelligent Anomaly Detection in Network Traffic: A Feature Reduction Approach

**Can an intrusion detector use fewer features without getting worse? And does it still work on a different day's traffic?** This project tests both questions on the CICIDS2017 dataset, and reports the failures as openly as the successes.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-explainability-8A2BE2)

### Key findings at a glance

| Method | Features | Same-day F1 (Tuesday) | Friday DDoS F1 |
|---|---:|---:|---:|
| Baseline Random Forest | 68 | 99.84% | 77.80% |
| Mutual information | 20 | 99.36% | 77.87% |
| Correlation filter (0.95) | 44 / 41 | 99.92% | 28.89% |
| **RFE** | **20** | **99.92%** | **80.12%** |

- **RFE keeps 20 of 68 features** (about 70% fewer) with no loss in same-day accuracy, and roughly halves training time. Its 80.12% on Friday DDoS traffic is a single run: across three resampled training sets it averaged 76.6% ± 4.3%, against 77.8% with all 68 features, so on unseen traffic it is comparable to the baseline rather than better.
- **Near-perfect same-day scores don't transfer to other days.** Training on Tuesday and testing on Wednesday, the model detected none of the attacks. Infiltration traffic was also missed.
- **Interpretability:** permutation importance and SHAP show which flow features drive the model's decisions.

<p align="center">
  <img src="results/global_shap_importance.png" width="48%" alt="Global SHAP feature importance">
  <img src="results/permutation_importance.png" width="48%" alt="Permutation importance">
</p>


## 1. Project Overview

This project investigates feature reduction techniques for network traffic anomaly detection. It compares a Random Forest classifier trained with the original feature set against classifiers using selected subsets of features.

The project also evaluates cross-day generalisation, performance on Friday DDoS traffic, robustness across random seeds and samples, model interpretability, and an exploratory Isolation Forest approach.

## 2. Objectives

- Establish a baseline using Random Forest classification.
- Compare mutual-information-based feature selection, correlation-based feature reduction, and Recursive Feature Elimination (RFE).
- Measure detection performance and computational costs.
- Evaluate generalisation across different days of network traffic.
- Examine feature importance using permutation importance and SHAP.
- Explore unsupervised anomaly detection using Isolation Forest.

## 3. Technologies Used

- Python
- pandas and NumPy
- scikit-learn
- Matplotlib
- SHAP

## 4. Project Structure

```text
network-anomaly-detection/
├── data/
│   └── raw/                  # CICIDS2017 CSVs (not committed, see Dataset)
├── results/                  # Experiment outputs (CSV) and plots
├── src/                      # Python implementation
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

## 5. Dataset

The project uses the [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) network traffic dataset from the Canadian Institute for Cybersecurity. The CSVs are about 850 MB, so they are **not included in this repository**.

To reproduce the experiments, download the **MachineLearningCSV** archive from the dataset page and put the CSV files in `data/raw/`. Keep the original file names, for example `Tuesday-WorkingHours.pcap_ISCX.csv` and `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`.

The available files include Monday, Tuesday, Wednesday, Thursday, and Friday traffic. The experiments primarily use Tuesday traffic for the baseline and feature-selection comparisons, Wednesday traffic for cross-day validation, Friday afternoon DDoS traffic for additional evaluation, and Thursday afternoon Infiltration traffic for multi-attack validation.

The supervised experiments use binary labels:

- `BENIGN` → 0
- Other non-empty attack labels → 1

## 6. Feature Selection Methods

### Baseline Random Forest

Uses the available numeric traffic features after data cleaning and preprocessing.

### Mutual-Information-Based Selection

Ranks features according to their estimated mutual information with the target and evaluates a reduced set of 20 features.

### Correlation-Based Reduction

Removes highly correlated features using a correlation threshold of 0.95. The number of retained features can vary by dataset and experiment.

### Recursive Feature Elimination (RFE)

Uses recursive feature elimination to select a reduced set of 20 features.

## 7. Additional Experiments

- **Cross-day validation:** Trains on Tuesday and evaluates on Wednesday.
- **Friday DDoS evaluation:** Trains using Tuesday and Wednesday traffic and tests on Friday afternoon DDoS traffic.
- **Repeated-seed experiment:** Evaluates variability across multiple random seeds on a fixed sampled dataset.
- **Sampling robustness:** Evaluates variability across independently sampled datasets.
- **Multi-attack validation:** Tests on Thursday afternoon Infiltration traffic.
- **Permutation importance:** Measures how shuffling individual features affects model performance.
- **SHAP analysis:** Examines global feature contributions and individual predictions.
- **Isolation Forest:** Explores unsupervised anomaly detection, including a version with a threshold calibrated to a target false-positive rate.

## 8. Running the Project

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run scripts from the project root so relative dataset and results paths resolve correctly.

### Main supervised experiments

```bash
python src/train_baseline.py
python src/feature_reduction.py
python src/correlation_reduction.py
python src/rfe_reduction.py
```

### Validation experiments

```bash
python src/cross_day_validation.py
python src/cross_day_feature_comparison.py
python src/friday_feature_comparison.py
python src/friday_repeated_experiment.py
python src/friday_sampling_robustness.py
python src/multi_attack_validation.py
```

### Interpretability and anomaly detection

```bash
python src/feature_importance_analysis.py
python src/global_shap_importance.py
python src/shap_explanation.py
python src/explain_predictions.py
python src/normal_profile_detection.py
python src/normal_profile_calibrated.py
python src/inspect_anomaly_scores.py
```

### Result auditing

```bash
python src/audit_results.py
python src/check_saved_results.py
python src/compare_results.py
python src/summarize_robustness.py
python src/compare_shap_selection.py
```

**Note:** Scripts may overwrite existing CSVs, plots, or summaries. Run only the experiments you intend to regenerate. Some analysis scripts depend on outputs produced by earlier experiments. The commands above are grouped by purpose, not a guarantee that every script can be run in any order.

## 9. Results and Interpretation

The initial Tuesday experiment produced very high classification metrics for the baseline and reduced-feature models. In this experiment, correlation-based reduction retained 44 features and RFE retained 20 features while maintaining strong classification performance.

Results differed substantially on Friday afternoon DDoS traffic. RFE achieved the highest F1-score in the single recorded comparison, at approximately 80.12%, while correlation-based reduction achieved approximately 28.89%. The repeated experiments temper this: RFE averaged 78.7% ± 1.3% across three random seeds and 76.6% ± 4.3% across three resampled training sets, against a stable 77.8% for the 68-feature baseline. RFE's advantage on unseen DDoS traffic is therefore within run-to-run variation.

Cross-day evaluation from Tuesday to Wednesday exposed a major generalisation problem: the baseline classified all test records as benign and detected none of the attacks. The Thursday Infiltration evaluation likewise failed to detect the attack records.

The exploratory Isolation Forest experiment calibrated to a target false-positive rate of 5% failed to detect any attacks at the evaluated threshold, indicating that this configuration was ineffective for the tested data.

Overall, the experiments suggest that reducing the number of features can lower computational costs while preserving competitive performance in some settings, although the benefits vary by selection method and evaluation scenario. Performance on a same-day sampled test set does not guarantee reliable detection across different days or attack types.

## 10. Limitations

- Results depend on the datasets, sampling strategy, preprocessing, and random seeds used.
- Performance on a sampled same-day test split may overstate real-world generalisation.
- Cross-day and attack-specific evaluations revealed substantial detection failures.
- Correlation-based selection is dependent on the feature ordering and chosen threshold.
- SHAP and permutation importance describe model behaviour on the evaluated data; they do not establish causal relationships.
- The Isolation Forest approach requires further investigation before it can be considered an effective detector.
- Runtime measurements depend on the hardware and software environment.

## 11. Conclusion

This project compares feature reduction methods for supervised network traffic anomaly detection and investigates their effects on predictive performance and computational cost.

The experiments suggest that feature reduction can lower computational costs while preserving competitive performance in some settings, although the benefits vary by selection method and evaluation scenario. However, the cross-day and attack-specific results demonstrate that generalisation remains a central challenge. Future work should investigate improved generalisation, more representative training data, and evaluation across additional attack categories and traffic distributions.

---

Built by [Akshaya Rajan](https://github.com/akshaya-codes).
