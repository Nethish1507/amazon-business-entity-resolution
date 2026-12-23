
# Business Entity Resolution — ML Challenge 2026

A machine learning solution for identifying matching business records across multiple independent data sources.

This project combines candidate generation, feature engineering, and an ensemble of **XGBoost and LightGBM DART** models.

## 1. Project Overview

Business Entity Resolution identifies records that refer to the same real-world business despite differences in business names, addresses, abbreviations, spelling, and formatting.

The pipeline follows these stages:

1. Business data normalization.
2. Candidate generation using blocking.
3. Similarity and address feature extraction.
4. XGBoost and LightGBM ensemble classification.
5. Threshold-based matching decisions.
6. Submission generation and validation.

## 2. Technical Approach

### Feature Engineering

The training pipeline uses 42 features, including:

- Character bigram and trigram Jaccard similarity.
- Normalized Levenshtein similarity.
- Consonant-skeleton similarity.
- City, state, and ZIP matching.
- Street-number matching and conflict detection.
- Name token and bigram overlap.
- IDF-weighted name similarity.
- Address last-token matching.

### Machine Learning

The ensemble combines:

- XGBoost
- LightGBM DART

The prediction pipeline blends model probabilities and applies configurable decision thresholds.

## 3. Project Structure

```text
.
├── src/
│   ├── train_model.py
│   ├── predict_submission.py
│   ├── baseline.py
│   └── eda.py
├── utils/
│   └── validate_submission.py
├── docs/
│   ├── challenge_brief.md
│   └── methodology.md
├── dataset/                 # Local competition data
├── output/                  # Generated predictions
├── requirements.txt
├── .gitignore
└── README.md
```

## 4. Requirements

- Python 3.10 or later
- NumPy
- Polars
- XGBoost
- LightGBM
- RapidFuzz

Install dependencies:

```bash
pip install -r requirements.txt
```

## 5. Dataset Structure

Place the competition data in this layout:

```text
dataset/
├── train/
│   ├── train_source1.tsv
│   ├── train_source2.tsv
│   ├── train_source3.tsv
│   └── train_ground_truth.tsv
└── test/
    ├── test_source1.tsv
    ├── test_source2.tsv
    └── test_source3.tsv
```

The dataset is not included in this repository.

## 6. Running the Project

Run commands from the repository root.

### Exploratory Data Analysis

```bash
python src/eda.py
```

### Train the Model

```bash
python src/train_model.py --samples 12000 --val-samples 2500 --save-path model_xgb.pkl
```

### Generate Predictions

```bash
python src/predict_submission.py --test-dir dataset/test --output-dir output --model-path model_xgb.pkl
```

Optional prediction parameters:

| Parameter | Default | Description |
|---|---:|---|
| `--max-candidates` | 50 | Maximum candidates |
| `--batch-size` | 100000 | Inference batch size |
| `--min-primary-candidates` | 2 | Minimum primary candidates |

### Validate Submission

```bash
python utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir dataset/test
```

For the optional ID-existence diagnostic:

```bash
python utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir dataset/test --check-ids
```

The ID-existence diagnostic may require several GB of memory.

## 7. Generated Outputs

The prediction pipeline is designed to generate:

- `output/matching_results.tsv`
- `output/candidate_pairs.tsv`

Validate the generated files before submission.

## 8. Reproducibility

The repository contains source code and dependency information. Competition datasets, trained model binaries, generated outputs, virtual environments, and large submission archives are excluded from Git.

To reproduce the workflow, obtain the permitted competition dataset, install dependencies, train the model, and run inference.

## 9. Documentation

- [Methodology](docs/methodology.md)
- [Original Competition Brief](docs/challenge_brief.md)

## 10. Disclaimer

This repository documents an independent competition solution. Competition rules, data access restrictions, and submission requirements take precedence over these general project instructions.
