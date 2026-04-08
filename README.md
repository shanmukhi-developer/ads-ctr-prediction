# Ads CTR Prediction — LightGBM on Criteo Dataset

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-3.3+-green.svg)](https://lightgbm.readthedocs.io)
[![Dataset](https://img.shields.io/badge/Dataset-Criteo%20Display%20Ads-orange.svg)](https://www.kaggle.com/c/criteo-display-ad-challenge)
[![AUC](https://img.shields.io/badge/AUC-0.76-brightgreen.svg)]()

> End-to-end click-through rate prediction pipeline on the industry-standard Criteo benchmark — featuring ad ranking, bidding simulation, and SHAP explainability.

---

## Results at a Glance

| Model | AUC | Log Loss |
|---|---|---|
| Dummy Baseline | 0.50 | 0.58 |
| Logistic Regression | ~0.68 | ~0.51 |
| **LightGBM** ✅ | **~0.76** | **~0.47** |

| Metric | Score | vs Random |
|---|---|---|
| Precision@100 | ~0.63 | **2.5× lift** |
| Precision@1000 | ~0.46 | **1.8× lift** |

---

## What This Project Does

Click-Through Rate (CTR) prediction is the core ML problem in digital advertising.
Given an ad impression, predict: **will this user click?**

Higher CTR predictions allow ad systems to:
- Rank better ads first (more clicks → better user experience)
- Bid more efficiently in real-time auctions (higher CTR = higher bid justified)
- Reduce wasted ad spend on low-quality placements

This project builds the full pipeline — from raw data to a ranked, explainable, business-ready system.

---

## Project Structure

```
ads-ctr-prediction/
│
├── ctr_prediction.py       # Complete pipeline (11 steps)
├── requirements.txt        # Dependencies
├── README.md               # This file
│
└── outputs/                # Generated plots
    ├── eda.png             # Class distribution + missing values
    ├── roc_curves.png      # ROC comparison — all models
    ├── bidding_simulation.png
    ├── shap_importance.png # Top 20 features (bar)
    └── shap_beeswarm.png   # Feature impact direction
```

---

## Pipeline Overview

```
Raw Criteo Data (500K rows)
        │
        ▼
 1. EDA — class imbalance, missing values, distributions
        │
        ▼
 2. Feature Engineering
    ├── Frequency encoding (26 categorical columns)
    ├── Log1p transform  (13 numerical columns)
    └── Median imputation (missing values)
        │
        ▼
 3. Model Training + Comparison
    ├── Dummy baseline
    ├── Logistic Regression
    └── LightGBM (early stopping, class_weight balanced)
        │
        ▼
 4. Evaluation
    ├── AUC-ROC + Log Loss
    └── ROC curve comparison
        │
        ▼
 5. Ad Ranking System
    └── Precision@K (K = 10, 50, 100, 500, 1000)
        │
        ▼
 6. Bidding Simulation
    └── Tiered strategy: ₹1 / ₹4 / ₹8 / ₹15 based on CTR
        │
        ▼
 7. SHAP Explainability
    └── Feature importance + impact direction
```

---

## Dataset

**Criteo Display Advertising Challenge** — the de facto benchmark for CTR prediction in ML research.

- **Source:** [Kaggle — Criteo Display Ad Challenge](https://www.kaggle.com/c/criteo-display-ad-challenge)
- **Full size:** 45M rows | **Used:** 500K rows
- **Features:** 13 numerical (I1–I13) + 26 categorical (C1–C26), all anonymized
- **Label:** `click` — 1 (clicked) or 0 (not clicked)
- **Real CTR:** ~25% positive rate (authentic industry distribution)

> The same dataset is used as a benchmark in papers by Google, Facebook, and Microsoft for CTR model research.

---

## How to Run

### Option A — Google Colab (recommended, free)

**1.** Open [Google Colab](https://colab.research.google.com) → New notebook

**2.** Download the dataset:
```python
import kagglehub
path = kagglehub.dataset_download("mrkmakr/criteo-dataset")
print(path)  # note this path
```

**3.** Install dependencies:
```python
!pip install lightgbm shap --quiet
```

**4.** Copy `ctr_prediction.py` contents into cells and run top to bottom.
Update the path in Cell 2:
```python
path = "/root/.cache/kagglehub/datasets/mrkmakr/criteo-dataset/versions/1/dac"
df = pd.read_csv(f"{path}/train.txt", sep="\t", header=None, names=col_names, nrows=500_000)
```

**5.** Download outputs:
```python
from google.colab import files
import os
for f in os.listdir('outputs'):
    files.download(f'outputs/{f}')
```

### Option B — Local

```bash
git clone https://github.com/YOUR_USERNAME/ads-ctr-prediction
cd ads-ctr-prediction
pip install -r requirements.txt
# Download dataset from Kaggle, place train.txt in dac/ folder
python ctr_prediction.py
```

---

## Key Technical Decisions

**Why frequency encoding over one-hot?**
The 26 categorical columns contain thousands of unique hashed values. One-hot encoding would produce millions of columns and crash memory. Frequency encoding replaces each value with its occurrence count — preserving signal, keeping one column per feature. Standard practice in production ad systems.

**Why LightGBM over XGBoost?**
LightGBM uses leaf-wise tree growth vs level-wise in XGBoost — significantly faster on large tabular data with equal or better accuracy. It is the model used in production at Flipkart, Grab, and Microsoft Ads. On Criteo specifically, LightGBM trains ~3× faster than XGBoost with matching AUC.

**Why AUC + Log Loss over Accuracy?**
CTR data is imbalanced (~75% non-clicks). Accuracy is misleading — always predicting "no click" gives 75% accuracy but zero usefulness. AUC measures ranking quality (can the model separate clicks from non-clicks?). Log Loss measures probability calibration (are predicted probabilities well-calibrated for bidding decisions?).

**Why Precision@K?**
In production, only K ads are shown per screen. Precision@K directly answers the business question: "Of the top K ads I ranked and displayed, how many actually converted?" More actionable than AUC for product decisions.

---

## Skills Demonstrated

| Area | Specifics |
|---|---|
| ML Pipeline | End-to-end: EDA → features → train → evaluate → deploy logic |
| Feature Engineering | Frequency encoding, log-transform, missing value strategy |
| Gradient Boosting | LightGBM, early stopping, class imbalance handling |
| Evaluation | AUC-ROC, Log Loss, Precision@K, lift analysis |
| Business Translation | CTR scores → ranking → bidding → revenue logic |
| Explainability | SHAP values, feature importance, impact direction |
| Industry Benchmark | Criteo dataset used in academic + production research |

---

## References

- [Criteo Display Advertising Challenge (Kaggle 2014)](https://www.kaggle.com/c/criteo-display-ad-challenge)
- [Predicting CTR at Scale — Facebook Research (2014)](https://research.fb.com/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/)
- [LightGBM Paper — Microsoft Research (NeurIPS 2017)](https://papers.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)
- [SHAP — Unified Model Interpretability (NeurIPS 2017)](https://arxiv.org/abs/1705.07874)

---

*Built as part of an ML portfolio targeting Data Scientist roles in ads/recommendation systems.*
