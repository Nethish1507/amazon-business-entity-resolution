
# Technical Methodology — Business Entity Resolution

## 1. Executive Summary

This project implements a hybrid business entity resolution pipeline using candidate generation, similarity-based feature engineering, and machine learning classification.

The solution combines XGBoost and LightGBM DART models with a validation-based decision engine to identify matching business records across multiple independent data sources.

## 2. Problem Analysis

Business records from different sources may describe the same organization using inconsistent names and addresses.

Common variations include:

- Differences in spelling and punctuation.
- Abbreviations and legal business suffixes.
- Different address formats.
- Missing address components.
- Differences in street numbers, postal codes, and locations.

Comparing every possible pair would be computationally expensive. The solution therefore uses blocking to reduce the candidate search space before classification.

## 3. Solution Architecture

The pipeline consists of the following stages:

1. Data loading and preprocessing.
2. Business name and address normalization.
3. Country-partitioned candidate generation.
4. Similarity feature extraction.
5. Hard-negative sampling during training.
6. XGBoost and LightGBM ensemble training.
7. Validation-based threshold optimization.
8. Candidate scoring and final match generation.

**Approach type:** Blocking + Ensemble Classification + Rule-based Decision Engine.

## 4. Candidate Generation (Blocking)

### 4.1 Blocking Keys

The implementation generates multiple blocking keys from normalized business names and addresses.

**Name-based keys:**

- Individual name tokens of sufficient length.
- Four-character name prefixes.
- Four-character name suffixes.
- First six alphanumeric characters of the compact name.

**Address-based keys:**

- Informative address words.
- Combinations of extracted numbers and address words.

Frequent or uninformative tokens are excluded using predefined token filters.

### 4.2 Inverted Index

An inverted index maps each blocking key to the auxiliary records containing that key.

For each Source 1 record:

1. Retrieve records sharing one or more blocking keys.
2. Count the number of shared keys for each candidate.
3. Rank candidates by their vote count.
4. Retain up to the configured candidate limit.

The default maximum is 50 candidates per Source 1 record.

### 4.3 Hard-Negative Mining

The training pipeline uses hard-negative mining with a documented 10:1 negative-to-positive sampling ratio.

This provides challenging non-matching examples for training the classification models.

### 4.4 Fallback Candidate Recovery

The prediction pipeline includes a secondary blocking mechanism.

When primary blocking produces fewer candidates than the configured minimum, fallback blocking is used.

Fallback candidates are ranked using shared fallback-key votes, with name token-set similarity used as an additional ranking signal.

This helps recover potential matches that may have been missed by the primary blocking strategy.

## 5. Feature Engineering

The training pipeline uses 42 features to represent similarities and conflicts between business records.

### 5.1 Business Name Features

- Token-sort similarity.
- Token-set similarity.
- Normalized string similarity.
- Partial string similarity.
- Jaro-Winkler similarity.
- Name length ratio.
- Exact normalized-name match.
- Compact-name equality.
- Compact-name Jaro-Winkler similarity.
- Consonant-skeleton similarity.
- Character bigram Jaccard similarity.
- Character trigram Jaccard similarity.
- Token-bigram Jaccard similarity.
- Normalized Levenshtein similarity.
- Token containment.
- IDF-weighted token similarity.

### 5.2 Address Features

Address features capture similarities and differences between the available address information.

These include:

- Address availability indicators.
- Address token-sort similarity.
- Address token-set similarity.
- Address string similarity.
- Address token Jaccard similarity.
- Address character bigram similarity.
- Numeric information overlap.
- Extracted location information.
- Street-number and state conflict indicators.

The implementation also extracts postal codes, state information, and street numbers for comparison.

### 5.3 IDF Weighting

The training pipeline builds an inverse document frequency table from business-name tokens.

Rare tokens receive greater weight than common tokens.

This helps distinguish informative shared business-name tokens from generic words.

## 6. Machine Learning Models

The solution uses two gradient-boosting models:

**XGBoost**

Used as one component of the ensemble classification system.

**LightGBM DART**

Used as the second component of the ensemble.

Both models are trained using the engineered candidate-pair features.

### 6.1 Probability Blending

The prediction probability is calculated using a weighted combination:

\[
P = wP_{XGB} + (1-w)P_{LGB}
\]

Where:

- \(P\) is the blended prediction probability.
- \(P_{XGB}\) is the XGBoost probability.
- \(P_{LGB}\) is the LightGBM probability.
- \(w\) is the selected XGBoost blend weight.

The blend weight is selected during validation.

## 7. Decision Engine and Threshold Optimization

Rather than relying on one fixed probability threshold, the solution uses a multi-parameter decision engine.

The training code evaluates combinations of:

| Parameter | Values evaluated |
|---|---|
| XGBoost blend weight | 0.3, 0.5, 0.7 |
| Base threshold | 0.80, 0.84, 0.88, 0.92, 0.95 |
| Confidence delta | 0.05, 0.08, 0.12, 0.16 |
| Singleton guard | 0.80, 0.85, 0.90 |

### 7.1 Singleton Guard

The highest-ranked candidate must satisfy the configured singleton guard before the decision engine accepts matches for that Source 1 record.

### 7.2 Confidence Delta

The probability difference between the highest-ranked candidate and another candidate is checked.

A candidate must be sufficiently close to the highest-ranked candidate, according to the configured confidence delta.

### 7.3 Conflict-Based Threshold Adjustment

The implementation applies stricter decision thresholds when:

- Numeric address conflicts are detected.
- State conflicts are detected.
- Street-number conflicts are detected.

These conflict conditions raise the required threshold to 0.99.

When address information is unavailable, the required threshold is increased to at least 0.92 or the base threshold plus 0.05, whichever is greater.

### 7.4 Validation Objective

The training process evaluates the decision parameters using macro F0.5 on the validation set.

The parameter combination with the best validation score is retained in the saved model payload.

## 8. Prediction and Output Generation

The prediction pipeline:

1. Loads the trained XGBoost and LightGBM models.
2. Reads the test source records.
3. Generates primary blocking candidates.
4. Uses fallback candidate recovery where required.
5. Extracts features and scores candidate pairs.
6. Applies the ensemble decision engine.
7. Writes the final output files.

Generated files:

- `output/matching_results.tsv`
- `output/candidate_pairs.tsv`

The submission validator checks the output structure and consistency before submission.

## 9. Reproducibility

### Training

```bash
python src/train_model.py --samples 12000 --val-samples 2500 --save-path model_xgb.pkl
```

### Prediction

```bash
python src/predict_submission.py --test-dir dataset/test --output-dir output --model-path model_xgb.pkl
```

### Validation

```bash
python utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir dataset/test
```

## 10. Limitations and Considerations

- Candidate generation quality affects the matches available to the classifier.
- A true match excluded during blocking cannot be recovered by the classifier.
- Thresholds optimized on validation data may not generalize perfectly to unseen distributions.
- Fallback blocking improves candidate recovery but does not guarantee that every true match is retrieved.
- Full test inference may require substantial memory and processing time.
- Competition datasets and trained model binaries are not included in the public source repository.

## 11. Conclusion

The solution combines blocking, detailed similarity feature engineering, ensemble classification, and a validation-optimized decision engine.

Its main design objective is to reduce unnecessary comparisons while retaining multiple opportunities to identify matching businesses, including records that require secondary candidate recovery.
