# Psychological Stress Detection from Space Audio — Ensemble ML

> **Novel cross-dataset evaluation:** Trained on RAVDESS, tested on real NASA Apollo mission audio

## Results
| Metric   | RAVDESS   | NASA Apollo Audio |
|----------|-----------|-------------------|
| Accuracy | **83.8%** | **67.9%**         |
| F1-Score | 0.8365    | —                 |
| AUC-ROC  | 0.9146    | —                 |

## Feature Engineering
- 262-dim acoustic features → consensus selection → 60 dims
- F1 improvement: 0.7818 → 0.7897

## Tech Stack
`Python` `librosa` `XGBoost` `LightGBM` `Stacking Ensemble` `Scikit-learn`

## Author
**Saket Tripathi**
[LinkedIn](https://linkedin.com/in/saket-tripathi-178819286) | [GitHub](https://github.com/Tripathijii147)
