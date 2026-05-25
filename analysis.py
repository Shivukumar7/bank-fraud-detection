'''analysis.py
Bank Fraud Detection & Exploratory Analysis
================================================
This script demonstrates a quick‑start workflow for a Kaggle *Bank Fraud Detection* dataset.
It loads the data, performs minimal preprocessing, trains three models (Linear Regression,
Decision Tree Classifier and K‑Means clustering) and saves a set of polished visualisations.
The visual style follows a dark‑mode, gradient‑accented aesthetic using seaborn and matplotlib.

Make sure the dataset CSV is placed at ``data/bank_fraud.csv`` (relative to this script).
Generated plots are saved in the ``outputs`` directory.
''' 

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "bank_transactions_data_2.csv") if os.path.isfile(os.path.join(BASE_DIR, "bank_transactions_data_2.csv")) else os.path.join(BASE_DIR, "data", "bank_fraud.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Helper: premium plot styling
# ---------------------------------------------------------------------------
def set_premium_style():
    """Apply a modern dark‑mode aesthetic with gradient accents.
    The style is applied globally; call once before any plotting.
    """
    sns.set_theme(style="darkgrid")
    plt.rcParams.update({
        "figure.facecolor": "#1e1e2f",
        "axes.facecolor": "#2e2e3f",
        "savefig.facecolor": "#1e1e2f",
        "text.color": "#e0e0ff",
        "axes.labelcolor": "#e0e0ff",
        "xtick.color": "#c0c0e0",
        "ytick.color": "#c0c0e0",
        "axes.edgecolor": "#555577",
        "grid.color": "#444466",
        "font.family": "Arial",
        "font.size": 12,
        "axes.titleweight": "bold",
        "lines.linewidth": 2,
        "lines.markeredgewidth": 0.5,
    })
    # Custom color palette – a harmonious teal‑purple gradient
    custom_palette = sns.color_palette(["#6c5ce7", "#00b894", "#fdcb6e", "#e84393"])
    sns.set_palette(custom_palette)

set_premium_style()

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
if not os.path.isfile(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Place the CSV there before running.")

df = pd.read_csv(DATA_PATH)
print(f"Dataset loaded – shape: {df.shape}")

# ---------------------------------------------------------------------------
# Basic preprocessing
# ---------------------------------------------------------------------------
# The original dataset does not contain a fraud label. We create a synthetic one
# based on the transaction amount: the top 5% highest amounts are labeled as fraud (1),
# everything else as legit (0). This is only for demonstration purposes.

# Create synthetic Class column
amount_series = df["TransactionAmount"]
threshold = amount_series.quantile(0.95)
df["Class"] = (amount_series > threshold).astype(int)

# Set target columns – use the actual column names in the dataset
target_class = "Class"
regression_target = "TransactionAmount"

# Identify numeric and categorical columns (excluding the targets)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_feats = [c for c in numeric_cols if c not in [target_class, regression_target]]
categorical_feats = df.select_dtypes(exclude=[np.number]).columns.tolist()

preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_feats),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_feats),
    ]
)

# ---------------------------------------------------------------------------
# Train / test split (common for all supervised models)
# ---------------------------------------------------------------------------
X = df.drop(columns=[target_class, regression_target])
y_class = df[target_class]
y_reg = df[regression_target]

X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
    X, y_class, y_reg, test_size=0.2, random_state=42, stratify=y_class
)

# ---------------------------------------------------------------------------
# Linear Regression – predict transaction amount
# ---------------------------------------------------------------------------
lin_reg_pipe = Pipeline(steps=[("preprocess", preprocess), ("model", LinearRegression())])
lin_reg_pipe.fit(X_train, y_reg_train)

y_reg_pred = lin_reg_pipe.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_reg_test, y_reg_pred))
r2 = r2_score(y_reg_test, y_reg_pred)
print(f"Linear Regression – RMSE: {rmse:.2f}, R²: {r2:.3f}")

# Plot: True vs Predicted Amount
plt.figure(figsize=(8, 6))
plt.scatter(y_reg_test, y_reg_pred, alpha=0.6, edgecolor="#fdcb6e")
plt.plot([y_reg_test.min(), y_reg_test.max()], [y_reg_test.min(), y_reg_test.max()], "--", color="#6c5ce7")
plt.title("Linear Regression – True vs Predicted Transaction Amount")
plt.xlabel("True Amount")
plt.ylabel("Predicted Amount")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "linear_regression_scatter.png"), dpi=300)
plt.close()

# ---------------------------------------------------------------------------
# Decision Tree Classifier – fraud detection
# ---------------------------------------------------------------------------
clf_pipe = Pipeline(steps=[("preprocess", preprocess), ("model", DecisionTreeClassifier(max_depth=5, random_state=42))])
clf_pipe.fit(X_train, y_class_train)

y_class_proba = clf_pipe.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_class_test, y_class_proba)
print(f"Decision Tree – ROC AUC: {auc:.3f}")

fpr, tpr, _ = roc_curve(y_class_test, y_class_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.3f})", color="#00b894")
plt.plot([0, 1], [0, 1], "--", color="#e84393")
plt.title("Decision Tree – Fraud Detection ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "decision_tree_roc.png"), dpi=300)
plt.close()

# ---------------------------------------------------------------------------
# K‑Means clustering – unsupervised insight
# ---------------------------------------------------------------------------
# For clustering we use the pre‑processed matrix (no target). The preprocessing may return a sparse matrix, so we avoid scaling.
cluster_pipe = Pipeline(steps=[("preprocess", preprocess)])
X_cluster = cluster_pipe.fit_transform(X)

# Ensure dense array for KMeans and PCA
if hasattr(X_cluster, "toarray"):
    X_cluster_dense = X_cluster.toarray()
else:
    X_cluster_dense = X_cluster

kmeans = KMeans(n_clusters=2, random_state=42)
clusters = kmeans.fit_predict(X_cluster_dense)

# Reduce to 2‑D for visualisation using PCA
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_cluster_dense)

plt.figure(figsize=(8, 6))
palette = sns.color_palette(["#6c5ce7", "#fdcb6e"], n_colors=2)
for idx, color in enumerate(palette):
    plt.scatter(
        X_pca[clusters == idx, 0],
        X_pca[clusters == idx, 1],
        label=f"Cluster {idx}",
        alpha=0.7,
        edgecolor="white",
        s=60,
        color=color,
    )
plt.title("K‑Means Clustering (2‑D PCA projection)")
plt.xlabel("PC 1")
plt.ylabel("PC 2")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "kmeans_pca.png"), dpi=300)
plt.close()

# ---------------------------------------------------------------------------
# Additional quick visualisations
# ---------------------------------------------------------------------------
# 1. Class distribution histogram
plt.figure(figsize=(6,4))
df[target_class].value_counts().plot(kind="bar", color="#e84393")
plt.title("Fraud vs Legit Transaction Count")
plt.xlabel("Class (0 = Legit, 1 = Fraud)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "class_distribution.png"), dpi=300)
plt.close()

# 2. Correlation heat‑map of numeric features
plt.figure(figsize=(10,8))
corr = df[numeric_feats + [target_class, regression_target]].corr()
sns.heatmap(corr, cmap="YlGnBu", annot=False, fmt=".2f", linewidths=0.5)
plt.title("Correlation Heat‑Map")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=300)
plt.close()

print("All plots saved to", OUTPUT_DIR)
