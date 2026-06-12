import pandas as pd
import numpy as np
from sklearn.cluster import KMeans

def perform_clustering(X_scaled, y, n_clusters, random_state):
    # Apply K-Means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    cluster_df = pd.DataFrame({
        "cluster": labels,
        "is_fraud": y.values if hasattr(y, "values") else np.array(y),
    })

    # Summarize fraud concentration per cluster
    summary_rows = []
    for c in range(n_clusters):
        mask = cluster_df["cluster"] == c
        total = int(mask.sum())
        fraud_count = int(cluster_df.loc[mask, "is_fraud"].sum())
        fraud_rate = fraud_count / total if total > 0 else 0.0
        
        summary_rows.append({
            "Cluster": c,
            "Total": total,
            "Fraud": fraud_count,
            "Legitimate": total - fraud_count,
            "Fraud Rate (%)": round(fraud_rate * 100, 4),
        })

    return {
        "n_clusters": n_clusters,
        "labels": labels,
        "summary": pd.DataFrame(summary_rows),
    }