# Space Stress Detection 🚀🎙️

Audio-based stress detection for astronaut communication, using self-supervised speech representations and sequence modeling.

## Overview
This project detects stress in speech using an **Attention-BiLSTM** architecture built on top of **wav2vec 2.0** embeddings. It targets high-stakes, noisy communication environments — modeled here using real NASA Apollo mission audio combined with the RAVDESS emotional speech dataset — where accurately reading an astronaut's stress state from voice alone matters for operational safety.

## Datasets
- **NASA Apollo mission recordings** — real astronaut-to-mission-control audio with overlapping speech, transmission artifacts, and background noise.
- **RAVDESS** — controlled, well-labeled emotional speech recordings, mapped into stress / non-stress binary labels.
- ~3,660 labeled audio segments after preprocessing, split 80:20 train/test.

## Pipeline
1. **Preprocessing** — voice activity detection, segmentation (3–5s clips), resampling/normalization to 16kHz, noise handling, label mapping.
2. **Feature extraction** — [wav2vec 2.0](https://arxiv.org/abs/2006.11477) embeddings, used both as fixed-length (mean-pooled) and sequence-based (T×768) representations.
3. **Modeling** — baselines (Logistic Regression, SVM, XGBoost, MLP) vs. sequence models (BiLSTM, Transformer, Attention-BiLSTM) vs. a final ensemble.
4. **Attention mechanism** — learns per-timestep weights over BiLSTM hidden states to focus on the most stress-informative parts of the signal.

## Results

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.720 | 0.680 | 0.780 |
| SVM (RBF) | 0.740 | 0.670 | 0.800 |
| XGBoost | 0.750 | 0.690 | 0.820 |
| BiLSTM (sequence) | 0.780 | 0.754 | 0.848 |
| Transformer | 0.761 | 0.702 | 0.816 |
| Attention-BiLSTM | 0.777 | 0.738 | 0.853 |
| **Ensemble (Proposed)** | **0.794** | **0.766** | 0.852 |

# 📈 Results

## Model Comparison

<p align="center">
  <img src="model_comparison.png" width="850">
</p>

---

## ROC Curve

<p align="center">
  <img src="roc_curve.png" width="700">
</p>

## Training Setup
- Framework: PyTorch
- Batch size: 8 | Learning rate: 3e-4 | Epochs: 25
- Optimizer: Adam | Loss: Binary Cross-Entropy with class weighting
- Max sequence length: 200 timesteps
- Dynamic threshold tuning based on validation F1-score

## Tech Stack
`Python` · `PyTorch` · `wav2vec 2.0 (Transformers)` · `scikit-learn` · `XGBoost`

## Authors
Saket Tripathi, Shradha Singh — Dept. of Computer Science and Engineering, Central University of Jharkhand

## Citation
If you use this work, please cite the accompanying paper: *"Audio Signal Recognition for Stress Detection in Space Communication Systems Using Self-Supervised Learning and Deep Neural Architectures."*

## License
MIT (or update as preferred)
