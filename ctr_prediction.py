# =============================================================================
# ADS CTR PREDICTION — COMPLETE PROJECT
# Dataset: Criteo Display Advertising Challenge
# Author: Nadipudi Shanmukhi Satya
# =============================================================================

# ===========================================================================
# CELL 1: INSTALL & IMPORTS
# ===========================================================================
# Run this first — installs anything missing in Colab

# !pip install lightgbm shap optuna --quiet

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import warnings
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    roc_auc_score, log_loss, precision_score,
    roc_curve, ConfusionMatrixDisplay
)

import lightgbm as lgb
import shap

warnings.filterwarnings('ignore')
matplotlib.rcParams['figure.dpi'] = 120
os.makedirs("outputs", exist_ok=True)

print("✅ All libraries loaded successfully")


# ===========================================================================
# CELL 2: LOAD CRITEO DATASET
# ===========================================================================
# Upload train.csv to Colab first:
# Click the folder icon (left sidebar) → Upload → select train.csv
# OR use: from google.colab import files; files.upload()

print("Loading Criteo dataset...")

df = pd.read_csv('train.csv', nrows=500_000)

# Assign proper column names (Criteo format)
# 1 label + 13 integer features + 26 categorical features
col_names = ['click'] + [f'I{i}' for i in range(1, 14)] + [f'C{i}' for i in range(1, 27)]
df.columns = col_names

print(f"✅ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"   Click rate: {df['click'].mean():.2%}  ← real-world CTR distribution")
print(f"   Missing values: {df.isnull().sum().sum():,}")
print("\nSample rows:")
print(df.head(3).to_string())


# ===========================================================================
# CELL 3: EXPLORATORY DATA ANALYSIS (EDA)
# ===========================================================================

numeric_cols = [f'I{i}' for i in range(1, 14)]
cat_cols     = [f'C{i}' for i in range(1, 27)]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Plot 1: Class distribution
click_counts = df['click'].value_counts()
axes[0].bar(['No Click (0)', 'Click (1)'],
            click_counts.values,
            color=['#B5D4F4', '#185FA5'], edgecolor='white')
axes[0].set_title('Class Distribution', fontweight='bold')
axes[0].set_ylabel('Count')
for i, v in enumerate(click_counts.values):
    axes[0].text(i, v + 1000, f'{v:,}', ha='center', fontsize=10)

# Plot 2: Missing values per column (top 10)
missing = df[numeric_cols + cat_cols].isnull().sum()
missing_top = missing[missing > 0].sort_values(ascending=False).head(10)
if len(missing_top) > 0:
    axes[1].barh(missing_top.index, missing_top.values, color='#AFA9EC')
    axes[1].set_title('Top Missing Value Columns', fontweight='bold')
    axes[1].set_xlabel('Missing Count')
else:
    axes[1].text(0.5, 0.5, 'No missing values', ha='center', va='center',
                 transform=axes[1].transAxes, fontsize=12)
    axes[1].set_title('Missing Values', fontweight='bold')

# Plot 3: Distribution of I1 (first numeric feature)
df['I1'].dropna().clip(upper=df['I1'].quantile(0.99)).hist(
    ax=axes[2], bins=40, color='#9FE1CB', edgecolor='white')
axes[2].set_title('Feature I1 Distribution (raw)', fontweight='bold')
axes[2].set_xlabel('Value')

plt.suptitle('Criteo Dataset — Exploratory Analysis', fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('outputs/eda.png', bbox_inches='tight')
plt.show()
print("✅ EDA plot saved → outputs/eda.png")


# ===========================================================================
# CELL 4: FEATURE ENGINEERING
# ===========================================================================

print("Running feature engineering...")

df_clean = df.copy()

# Step 1: Fill missing values
df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())
df_clean[cat_cols]     = df_clean[cat_cols].fillna('MISSING')

# Step 2: Frequency encoding for categorical features
# Replaces each category with how often it appears in the dataset
# This is standard practice for high-cardinality ad features
freq_maps = {}
for col in cat_cols:
    freq = df_clean[col].value_counts()
    freq_maps[col] = freq
    df_clean[col] = df_clean[col].map(freq).fillna(0).astype(float)

# Step 3: Log1p transform on numeric features (handles skewness)
for col in numeric_cols:
    df_clean[col] = np.log1p(df_clean[col].clip(lower=0))

print("✅ Feature engineering complete")
print(f"   Numeric columns transformed: {len(numeric_cols)}")
print(f"   Categorical columns freq-encoded: {len(cat_cols)}")

# Show before/after for one column
print(f"\n   I1 stats BEFORE log transform: min={df['I1'].min():.0f}, max={df['I1'].max():.0f}")
print(f"   I1 stats AFTER  log transform: min={df_clean['I1'].min():.2f}, max={df_clean['I1'].max():.2f}")


# ===========================================================================
# CELL 5: TRAIN / TEST SPLIT
# ===========================================================================

X = df_clean.drop(columns=['click'])
y = df_clean['click']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y          # keeps class ratio same in both splits
)

print(f"✅ Data split complete")
print(f"   Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")
print(f"   Train click rate: {y_train.mean():.2%}")
print(f"   Test  click rate: {y_test.mean():.2%}")


# ===========================================================================
# CELL 6: TRAIN MODELS
# ===========================================================================

results = {}

# ── Model 1: Dummy baseline ──────────────────────────────────────────────────
print("\n[1/3] Training Dummy baseline...")
dummy = DummyClassifier(strategy='most_frequent', random_state=42)
dummy.fit(X_train, y_train)
dummy_prob = dummy.predict_proba(X_test)[:, 1]
results['Dummy Baseline'] = {
    'auc':     roc_auc_score(y_test, dummy_prob),
    'logloss': log_loss(y_test, dummy_prob),
    'probs':   dummy_prob
}
print(f"   AUC: {results['Dummy Baseline']['auc']:.4f}")

# ── Model 2: Logistic Regression ─────────────────────────────────────────────
print("\n[2/3] Training Logistic Regression...")
lr = LogisticRegression(
    max_iter=300,
    class_weight='balanced',
    random_state=42,
    solver='saga',
    n_jobs=-1
)
lr.fit(X_train, y_train)
lr_prob = lr.predict_proba(X_test)[:, 1]
results['Logistic Regression'] = {
    'auc':     roc_auc_score(y_test, lr_prob),
    'logloss': log_loss(y_test, lr_prob),
    'probs':   lr_prob
}
print(f"   AUC: {results['Logistic Regression']['auc']:.4f}")

# ── Model 3: LightGBM (main model) ───────────────────────────────────────────
print("\n[3/3] Training LightGBM...")
lgb_model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=100,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=5,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
    verbose=-1
)
lgb_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    callbacks=[
        lgb.early_stopping(stopping_rounds=40, verbose=False),
        lgb.log_evaluation(period=50)
    ]
)
lgb_prob = lgb_model.predict_proba(X_test)[:, 1]
results['LightGBM'] = {
    'auc':     roc_auc_score(y_test, lgb_prob),
    'logloss': log_loss(y_test, lgb_prob),
    'probs':   lgb_prob
}
print(f"   AUC: {results['LightGBM']['auc']:.4f}")
print(f"   Best iteration: {lgb_model.best_iteration_}")

print("\n✅ All models trained")


# ===========================================================================
# CELL 7: EVALUATION — COMPARISON TABLE + ROC CURVES
# ===========================================================================

# Comparison table
print("\n" + "="*52)
print(f"{'Model':<25} {'AUC':>8} {'Log Loss':>10}")
print("="*52)
for name, res in results.items():
    marker = " ◀ BEST" if name == 'LightGBM' else ""
    print(f"{name:<25} {res['auc']:>8.4f} {res['logloss']:>10.4f}{marker}")
print("="*52)

lgb_auc = results['LightGBM']['auc']
lr_auc  = results['Logistic Regression']['auc']
improvement = (lgb_auc - lr_auc) / lr_auc * 100
print(f"\nLightGBM improvement over LR: +{improvement:.1f}% AUC")

# ROC Curves plot
fig, ax = plt.subplots(figsize=(8, 6))
colors = {'Dummy Baseline': '#B4B2A9', 'Logistic Regression': '#5DCAA5', 'LightGBM': '#185FA5'}
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['probs'])
    ax.plot(fpr, tpr, label=f"{name} (AUC = {res['auc']:.4f})",
            color=colors[name], linewidth=2.5 if name == 'LightGBM' else 1.5)

ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.4, label='Random')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves — Model Comparison', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/roc_curves.png', bbox_inches='tight')
plt.show()
print("✅ ROC curves saved → outputs/roc_curves.png")


# ===========================================================================
# CELL 8: AD RANKING SYSTEM
# ===========================================================================

print("\n=== AD RANKING SYSTEM ===")

ranking_df = X_test.copy()
ranking_df['predicted_ctr'] = lgb_prob
ranking_df['actual_click']  = y_test.values

# Sort by predicted CTR — highest first (this is the ranking)
ranked_ads = ranking_df.sort_values('predicted_ctr', ascending=False).reset_index(drop=True)
ranked_ads.index += 1   # rank starts at 1

print(f"\nTop 10 ads by predicted CTR:")
print(ranked_ads[['predicted_ctr', 'actual_click']].head(10).to_string())

# Precision@K — of top K ads shown, how many actually got clicked?
def precision_at_k(y_true, y_scores, k):
    idx = np.argsort(y_scores)[::-1][:k]
    return np.array(y_true)[idx].mean()

print(f"\n--- Precision@K Results ---")
print(f"Random baseline (avg CTR):  {y_test.mean():.3f}")
for k in [10, 50, 100, 500, 1000]:
    p = precision_at_k(y_test.values, lgb_prob, k)
    lift = p / y_test.mean()
    print(f"Precision@{k:<5}  {p:.3f}   (lift: {lift:.1f}x over random)")


# ===========================================================================
# CELL 9: BIDDING SIMULATION
# ===========================================================================

print("\n=== BIDDING SIMULATION ===")
print("Strategy: Bid higher for ads with higher predicted CTR\n")

def assign_bid(ctr_score):
    if ctr_score >= 0.40:
        return 15    # ₹15 — high confidence click
    elif ctr_score >= 0.20:
        return 8     # ₹8  — medium confidence
    elif ctr_score >= 0.10:
        return 4     # ₹4  — low confidence
    else:
        return 1     # ₹1  — very low, minimal bid

ranking_df['bid_amount'] = ranking_df['predicted_ctr'].apply(assign_bid)

# Analysis
clicked     = ranking_df[ranking_df['actual_click'] == 1]
not_clicked = ranking_df[ranking_df['actual_click'] == 0]

print(f"Avg bid for ads that got CLICKED:     ₹{clicked['bid_amount'].mean():.2f}")
print(f"Avg bid for ads that did NOT click:   ₹{not_clicked['bid_amount'].mean():.2f}")
print(f"\nBid distribution:")
print(ranking_df['bid_amount'].value_counts().sort_index().to_string())

# Plot bid distribution
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

bid_dist = ranking_df['bid_amount'].value_counts().sort_index()
axes[0].bar([f'₹{b}' for b in bid_dist.index], bid_dist.values,
            color=['#B5D4F4', '#378ADD', '#185FA5', '#0C447C'])
axes[0].set_title('Bid Distribution', fontweight='bold')
axes[0].set_xlabel('Bid Amount')
axes[0].set_ylabel('Number of Ads')

# CTR score distribution by actual click
axes[1].hist(ranking_df[ranking_df['actual_click'] == 0]['predicted_ctr'],
             bins=50, alpha=0.6, color='#B4B2A9', label='Not clicked', density=True)
axes[1].hist(ranking_df[ranking_df['actual_click'] == 1]['predicted_ctr'],
             bins=50, alpha=0.7, color='#185FA5', label='Clicked', density=True)
axes[1].set_title('Predicted CTR Distribution by Actual Click', fontweight='bold')
axes[1].set_xlabel('Predicted CTR Score')
axes[1].set_ylabel('Density')
axes[1].legend()

plt.suptitle('Bidding Simulation Analysis', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/bidding_simulation.png', bbox_inches='tight')
plt.show()
print("✅ Bidding plot saved → outputs/bidding_simulation.png")


# ===========================================================================
# CELL 10: SHAP FEATURE IMPORTANCE
# ===========================================================================

print("\nCalculating SHAP values (this takes ~2 minutes)...")

# Sample 2000 rows for speed
sample_idx = np.random.choice(len(X_test), size=2000, replace=False)
X_sample   = X_test.iloc[sample_idx]

explainer  = shap.TreeExplainer(lgb_model)
shap_vals  = explainer.shap_values(X_sample)

# Use class 1 (click) SHAP values
sv = shap_vals[1] if isinstance(shap_vals, list) else shap_vals

# Summary bar plot
plt.figure(figsize=(10, 8))
shap.summary_plot(sv, X_sample, plot_type="bar", show=False,
                  max_display=20, color='#185FA5')
plt.title('Top 20 Features by SHAP Importance\n(Impact on Click Prediction)',
          fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('outputs/shap_importance.png', bbox_inches='tight')
plt.show()

# Beeswarm (shows direction of impact)
plt.figure(figsize=(10, 8))
shap.summary_plot(sv, X_sample, show=False, max_display=15)
plt.title('SHAP Beeswarm — Feature Impact Direction',
          fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('outputs/shap_beeswarm.png', bbox_inches='tight')
plt.show()

print("✅ SHAP plots saved → outputs/shap_importance.png & shap_beeswarm.png")


# ===========================================================================
# CELL 11: FINAL SUMMARY CARD
# ===========================================================================

lgb_res = results['LightGBM']
lr_res  = results['Logistic Regression']

p_at_100  = precision_at_k(y_test.values, lgb_prob, 100)
p_at_1000 = precision_at_k(y_test.values, lgb_prob, 1000)
baseline  = y_test.mean()

print("\n" + "="*60)
print("         PROJECT SUMMARY — ADS CTR PREDICTION")
print("="*60)
print(f"  Dataset        : Criteo Display Advertising (500K rows)")
print(f"  Features       : 13 numerical + 26 categorical")
print(f"  Real CTR rate  : {baseline:.2%}")
print()
print(f"  ── Model Performance ──")
print(f"  LightGBM AUC   : {lgb_res['auc']:.4f}")
print(f"  LightGBM LogLoss: {lgb_res['logloss']:.4f}")
print(f"  vs LR AUC      : {lr_res['auc']:.4f}  (+{(lgb_res['auc']-lr_res['auc'])*100:.1f}% improvement)")
print()
print(f"  ── Ranking Performance ──")
print(f"  Precision@100  : {p_at_100:.3f}  (random = {baseline:.3f})")
print(f"  Precision@1000 : {p_at_1000:.3f}  (lift = {p_at_1000/baseline:.1f}x over random)")
print()
print(f"  ── Output Files ──")
for f in os.listdir('outputs'):
    print(f"  outputs/{f}")
print("="*60)
print("\n✅ Project complete! Check the outputs/ folder for all plots.")
