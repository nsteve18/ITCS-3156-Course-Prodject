import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

# Optional: pip install xgboost
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("Note: xgboost not installed. Run `pip install xgboost` to include XGBoost.")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
os.makedirs("outputs", exist_ok=True)
sns.set_theme(style="whitegrid")


def load_fraud_data(csv_path="creditcard.csv"):
    """Loads ULB creditcard.csv if present; otherwise creates a realistic fallback dataset."""
    if os.path.exists(csv_path):
        print(f"Loading dataset from {csv_path}...")
        df = pd.read_csv(csv_path)
    else:
        print(f"'{csv_path}' not found. Generating synthetic fallback dataset (50,000 rows, ~0.17% fraud)...")
        X_syn, y_syn = make_classification(
            n_samples=50000,
            n_features=28,
            n_informative=12,
            n_redundant=6,
            weights=[0.9983, 0.0017],
            flip_y=0.0002,
            random_state=RANDOM_STATE,
        )
        cols = [f"V{i}" for i in range(1, 29)]
        df = pd.DataFrame(X_syn, columns=cols)
        df["Time"] = np.sort(np.random.uniform(0, 172792, size=len(df)))
        # Skewed transaction amounts; frauds slightly more concentrated in specific ranges
        base_amt = np.random.lognormal(mean=3.5, sigma=1.3, size=len(df))
        fraud_amt = np.random.lognormal(mean=4.1, sigma=1.6, size=len(df))
        df["Amount"] = np.where(y_syn == 1, fraud_amt, base_amt)
        df["Class"] = y_syn

    # Remove exact duplicates if any exist
    dups = df.duplicated().sum()
    if dups > 0:
        print(f"Dropping {dups} exact duplicate rows...")
        df = df.drop_duplicates().reset_index(drop=True)

    assert df.isnull().sum().sum() == 0, "Dataset contains missing values!"
    return df


def generate_eda_plots(df):
    """Generates EDA charts for Section 2.2 of the report."""
    # 1. Class Imbalance Plot (Linear & Log scale)
    counts = df["Class"].value_counts().sort_index()
    pcts = df["Class"].value_counts(normalize=True).sort_index() * 100

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["Legitimate (0)", "Fraud (1)"]
    colors = ["#2b5c8f", "#d95f02"]

    bars0 = axes[0].bar(labels, counts.values, color=colors)
    axes[0].set_title("Transaction Counts (Linear Scale)")
    axes[0].set_ylabel("Number of Transactions")
    for bar, cnt, pct in zip(bars0, counts.values, pcts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{cnt:,}\n({pct:.3f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    bars1 = axes[1].bar(labels, counts.values, color=colors)
    axes[1].set_yscale("log")
    axes[1].set_title("Transaction Counts (Log Scale)")
    axes[1].set_ylabel("Log10 Count")
    for bar, cnt in zip(bars1, counts.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.15,
            f"{cnt:,}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig("outputs/eda_class_imbalance.png", dpi=300)
    plt.close()

    # 2. Transaction Amount & Hour-of-Day Distributions
    df_eda = df.copy()
    df_eda["Hour"] = ((df_eda["Time"] // 3600) % 24).astype(int)
    df_eda["LogAmount"] = np.log1p(df_eda["Amount"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(
        data=df_eda,
        x="Class",
        y="LogAmount",
        hue="Class",
        palette=["#2b5c8f", "#d95f02"],
        legend=False,
        ax=axes[0],
    )
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["Legitimate (0)", "Fraud (1)"])
    axes[0].set_title("Log(1 + Amount) Distribution by Class")
    axes[0].set_ylabel("log1p(Amount)")

    fraud_hourly = df_eda[df_eda["Class"] == 1]["Hour"].value_counts().sort_index()
    axes[1].bar(fraud_hourly.index, fraud_hourly.values, color="#d95f02")
    axes[1].set_title("Fraudulent Transactions by Hour of Day")
    axes[1].set_xlabel("Hour (0–23)")
    axes[1].set_ylabel("Fraud Count")
    axes[1].set_xticks(range(0, 24, 2))

    plt.tight_layout()
    plt.savefig("outputs/eda_amount_and_time.png", dpi=300)
    plt.close()

    # 3. Top Feature Correlations with Class
    corrs = df.corr(numeric_only=True)["Class"].drop("Class").sort_values(key=abs, ascending=False)
    top_cols = corrs.head(10).index.tolist() + ["Class"]
    corr_matrix = df[top_cols].corr()

    plt.figure(figsize=(9, 7))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
    plt.title("Correlation Matrix: Top Features vs. Fraud Class")
    plt.tight_layout()
    plt.savefig("outputs/eda_correlation_heatmap.png", dpi=300)
    plt.close()
    print("Saved EDA plots to 'outputs/' folder.")


def preprocess_data(df):
    """Stratified train-test split first, then fit scaler strictly on train set."""
    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # RobustScaler handles extreme transaction amount outliers better than standard mean/std alone
    scaler = RobustScaler()
    scale_cols = [c for c in ["Time", "Amount"] if c in X_train.columns]

    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
    X_test[scale_cols] = scaler.transform(X_test[scale_cols])

    return X_train, X_test, y_train, y_test


def evaluate_models(X_train, X_test, y_train, y_test):
    """Trains models, evaluates on test set, and plots PR curve + best model confusion matrix."""
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / max(pos_count, 1)

    models = {
        "Logistic Regression (Balanced)": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    if HAS_XGB:
        models["XGBoost (scale_pos_weight)"] = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    results = []
    fitted_models = {}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    pr_ax = axes[0]
    roc_ax = axes[1]

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        fitted_models[name] = clf

        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]

        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        results.append({
            "Model": name,
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
            "PR-AUC": round(pr_auc, 4),
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
        })

        PrecisionRecallDisplay.from_predictions(y_test, y_prob, name=name, ax=pr_ax)
        RocCurveDisplay.from_predictions(y_test, y_prob, name=name, ax=roc_ax)

    pr_ax.set_title("Precision-Recall Curves (Test Set)")
    roc_ax.set_title("ROC Curves (Test Set)")
    plt.tight_layout()
    plt.savefig("outputs/model_pr_roc_curves.png", dpi=300)
    plt.close()

    results_df = pd.DataFrame(results).sort_values(by="PR-AUC", ascending=False)
    best_model_name = results_df.iloc[0]["Model"]
    best_clf = fitted_models[best_model_name]

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_estimator(
        best_clf,
        X_test,
        y_test,
        display_labels=["Legitimate (0)", "Fraud (1)"],
        cmap="Blues",
        values_format="d",
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_model_name}")
    plt.tight_layout()
    plt.savefig("outputs/best_model_confusion_matrix.png", dpi=300)
    plt.close()

    return results_df


if __name__ == "__main__":
    df = load_fraud_data("creditcard.csv")
    print(f"Dataset shape: {df.shape} | Fraud count: {(df['Class'] == 1).sum()} ({df['Class'].mean()*100:.4f}%)")

    generate_eda_plots(df)
    X_train, X_test, y_train, y_test = preprocess_data(df)
    print(f"Train shape: {X_train.shape} (Frauds: {y_train.sum()}) | Test shape: {X_test.shape} (Frauds: {y_test.sum()})")

    results_df = evaluate_models(X_train, X_test, y_train, y_test)
    print("\n=== MODEL COMPARISON TABLE ===")
    print(results_df.to_markdown(index=False))
    results_df.to_csv("outputs/model_results.csv", index=False)