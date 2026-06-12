import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

def plot_class_distribution(class_counts):
    # Class distribution bar chart
    fig, ax = plt.subplots(figsize=(6, 4))
    values = [class_counts.get(0, 0), class_counts.get(1, 0)]
    ax.bar(["Legitimate (0)", "Fraud (1)"], values, color=["#2ecc71", "#e74c3c"])
    ax.set_title("Class Distribution")
    ax.set_ylabel("Count")
    for i, v in enumerate(values):
        ax.text(i, v + v * 0.01, f"{v:,}", ha="center", fontsize=10)
    plt.tight_layout()
    return fig

def plot_amount_distribution(df):
    # Transaction amount histograms
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(df[df["Class"] == 0]["Amount"], bins=50, color="#2ecc71", alpha=0.7)
    axes[0].set(title="Amount — Legitimate", xlabel="Amount", ylabel="Count", xlim=(0, 500))
    axes[1].hist(df[df["Class"] == 1]["Amount"], bins=50, color="#e74c3c", alpha=0.7)
    axes[1].set(title="Amount — Fraud", xlabel="Amount", ylabel="Count")
    plt.tight_layout()
    return fig

def plot_time_distribution(df):
    # Transaction time distribution
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(df[df["Class"] == 0]["Time"], bins=50, alpha=0.5, label="Legitimate", color="#2ecc71")
    ax.hist(df[df["Class"] == 1]["Time"], bins=50, alpha=0.5, label="Fraud", color="#e74c3c")
    ax.set(title="Transaction Time Distribution", xlabel="Time", ylabel="Count")
    ax.legend()
    plt.tight_layout()
    return fig

def plot_correlation_with_target(correlation_dict):
    # Feature correlations bar chart
    features, values = list(correlation_dict.keys()), list(correlation_dict.values())
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(features, values, color=["#e74c3c" if v < 0 else "#2ecc71" for v in values])
    ax.set(title="Feature Correlation with Target (Class)", xlabel="Pearson Correlation")
    ax.axvline(x=0, color="black", linewidth=0.5)
    plt.tight_layout()
    return fig

def plot_confusion_matrix(cm, title):
    # Confusion matrix heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Legitimate", "Fraud"], yticklabels=["Legitimate", "Fraud"], ax=ax)
    ax.set(title=f"Confusion Matrix — {title}", ylabel="Actual", xlabel="Predicted")
    plt.tight_layout()
    return fig

def plot_roc_curve(fpr, tpr, auc_score, title):
    # ROC curve
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#3498db", lw=2, label=f"AUC = {auc_score:.4f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    ax.set(title=f"ROC Curve — {title}", xlabel="False Positive Rate", ylabel="True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig

def plot_roc_curves_combined(model1, model2):
    # Compare model ROC curves
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(model1["fpr"], model1["tpr"], lw=2, label=f"{model1['name']} (AUC={model1['roc_auc']:.4f})")
    ax.plot(model2["fpr"], model2["tpr"], lw=2, label=f"{model2['name']} (AUC={model2['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    ax.set(title="ROC Curve Comparison", xlabel="False Positive Rate", ylabel="True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig

def plot_model_comparison(comparison_df):
    # Performance metrics comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    comparison_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-Score", "ROC AUC"]].plot(kind="bar", ax=ax, rot=0)
    ax.set(title="Model Comparison", ylabel="Score", ylim=(0, 1.05))
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig

def plot_cluster_fraud_rates(cluster_summary):
    # Fraud rate per cluster
    fig, ax = plt.subplots(figsize=(7, 4))
    rates = cluster_summary["Fraud Rate (%)"]
    colors = plt.cm.RdYlGn_r(rates / rates.max()) if rates.max() > 0 else ["#2ecc71"] * len(rates)
    ax.bar(cluster_summary["Cluster"].astype(str), rates, color=colors)
    ax.set(title="Fraud Rate by Cluster", xlabel="Cluster", ylabel="Fraud Rate (%)")
    for i, v in enumerate(rates):
        ax.text(i, v + 0.01, f"{v:.2f}%", ha="center", fontsize=9)
    plt.tight_layout()
    return fig