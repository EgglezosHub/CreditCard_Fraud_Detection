import plotly.graph_objects as go
from sklearn.cluster import KMeans
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.pipeline import run_pipeline
from src.visualization import compute_tsne_map
from src.config import RANDOM_STATE
from src.plots import (
    plot_class_distribution, plot_amount_distribution, plot_time_distribution,
    plot_correlation_with_target, plot_confusion_matrix, plot_roc_curve,
    plot_roc_curves_combined, plot_model_comparison, plot_cluster_fraud_rates,
)

#app configuration and styling
st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")
st.markdown("""
<style>
    .block-container { max-width: 760px; padding-left: 2rem; padding-right: 2rem; margin: 0 auto; }
    h1 { font-size: 2rem !important; font-weight: 700 !important; margin-bottom: 0.2rem !important; }
    h2 { font-size: 1.4rem !important; font-weight: 600 !important; margin-top: 1.5rem !important; }
    h3 { font-size: 1.15rem !important; font-weight: 600 !important; }
    .stMetric { background: #f8f9fa; border-radius: 8px; padding: 12px 16px; }
    div[data-testid="stSidebar"] { min-width: 220px; max-width: 260px; }
    .stDataFrame { font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

#cache heavy computations
@st.cache_data(show_spinner="Running analysis pipeline...")
def cached_pipeline():
    return run_pipeline()

@st.cache_data(show_spinner="Computing t-SNE map (this takes ~30 seconds)...")
def cached_tsne(X, y):
    return compute_tsne_map(X, y, RANDOM_STATE)

#load data and pipeline results
results = cached_pipeline()
data_info = results["data_info"]
eda = results["eda_summary"]
prep = results["preprocessing"]
m1, m2 = results["model1"], results["model2"]
clust = results["clustering"]
comparison = results["comparison"]
df = results["df"]

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "Overview", "Dataset Understanding", "Preprocessing", 
    "Exploratory Data Analysis", "Logistic Regression", "Decision Tree", 
    "Clustering Analysis", "Model Comparison", "Data Landscape", "Conclusions"
])

if page == "Overview":
    st.title("Credit Card Fraud Detection")
    st.markdown("""
    This project implements an end-to-end machine learning pipeline for detecting
    fraudulent credit card transactions.

    **What this project covers:**
    - Dataset understanding and preprocessing
    - Exploratory Data Analysis (EDA)
    - Handling severe class imbalance with SMOTE
    - Two classification models: Logistic Regression and Decision Tree
    - K-Means clustering as advanced analysis technique
    - Model evaluation with appropriate metrics for imbalanced data
    - Model comparison and conclusions
    """)
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", f"{data_info['shape'][0]:,}")
    col2.metric("Fraud Cases", f"{data_info['class_counts'].get(1, 0):,}")
    fraud_pct = data_info["class_counts"].get(1, 0) / data_info["shape"][0] * 100
    col3.metric("Fraud Percentage", f"{fraud_pct:.3f}%")

elif page == "Dataset Understanding":
    st.title("Dataset Understanding")

    st.subheader("Basic Information")
    st.write(f"**Shape:** {data_info['shape'][0]:,} rows × {data_info['shape'][1]} columns")
    st.write(f"**Total null values:** {data_info['total_nulls']}")
    st.write(f"**Duplicate rows:** {data_info['duplicates']}")

    st.subheader("Class Distribution")
    st.write(f"Legitimate: **{data_info['class_counts'].get(0, 0):,}** — Fraud: **{data_info['class_counts'].get(1, 0):,}**")
    st.pyplot(plot_class_distribution(data_info["class_counts"]))

    st.subheader("First 10 Rows")
    st.dataframe(data_info["head"], use_container_width=True)

    st.subheader("Descriptive Statistics")
    st.dataframe(data_info["describe"], use_container_width=True)

    st.subheader("Column Data Types")
    dtypes_df = pd.DataFrame(list(data_info["dtypes"].items()), columns=["Column", "Type"])
    st.dataframe(dtypes_df, use_container_width=True)

elif page == "Preprocessing":
    st.title("Data Preprocessing")

    st.subheader("Pipeline Order (No Data Leakage)")
    st.markdown("""
    1. **Train/Test Split** : split the data first, before any transformation
    2. **Feature Scaling** : fit StandardScaler on training data only, then transform both sets
    3. **SMOTE** : applied only on the training set to balance classes
    """)
    st.markdown("---")
    
    st.subheader("Split Sizes")
    st.write(f"Training set: **{prep['original_train_shape'][0]:,}** samples")
    st.write(f"Test set: **{prep['original_test_shape'][0]:,}** samples")

    st.subheader("Before SMOTE (Training Set)")
    before = prep["original_train_class"]
    st.write(f"Legitimate: **{before.get(0, 0):,}** — Fraud: **{before.get(1, 0):,}**")

    st.subheader("After SMOTE (Training Set)")
    after = prep["smote_train_class"]
    st.write(f"Legitimate: **{after.get(0, 0):,}** — Fraud: **{after.get(1, 0):,}**")
    st.write(f"Training set size after SMOTE: **{prep['smote_train_shape'][0]:,}** samples")
    
    st.info("SMOTE generates synthetic minority samples so the model sees equal numbers of fraud and legitimate transactions during training. It is only applied to the training set to prevent data leakage.")

elif page == "Exploratory Data Analysis":
    st.title("Exploratory Data Analysis")

    st.subheader("Transaction Amount")
    col1, col2 = st.columns(2)
    col1.metric("Mean Amount (Legit)", f"${eda['legit_amount_mean']:.2f}")
    col2.metric("Mean Amount (Fraud)", f"${eda['fraud_amount_mean']:.2f}")
    col3, col4 = st.columns(2)
    col3.metric("Median (Legit)", f"${eda['legit_amount_median']:.2f}")
    col4.metric("Median (Fraud)", f"${eda['fraud_amount_median']:.2f}")
    st.pyplot(plot_amount_distribution(df))

    st.markdown("---")
    st.subheader("Transaction Time Distribution")
    st.pyplot(plot_time_distribution(df))

    st.markdown("---")
    st.subheader("Feature Correlation with Target")
    st.pyplot(plot_correlation_with_target(eda["correlation_with_target"]))

elif page == "Logistic Regression":
    st.title("Logistic Regression")
    st.caption("Classification Model 1 : Linear baseline")
    st.markdown("Logistic Regression is a linear model that estimates the probability of a transaction being fraudulent. It works well as a baseline for binary classification.")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{m1['accuracy']:.4f}")
    col2.metric("Precision", f"{m1['precision']:.4f}")
    col3.metric("Recall", f"{m1['recall']:.4f}")
    col4.metric("F1-Score", f"{m1['f1']:.4f}")

    st.subheader("Confusion Matrix")
    st.pyplot(plot_confusion_matrix(m1["confusion_matrix"], m1["name"]))

    st.subheader("ROC Curve")
    st.pyplot(plot_roc_curve(m1["fpr"], m1["tpr"], m1["roc_auc"], m1["name"]))
    st.write(f"**ROC AUC:** {m1['roc_auc']:.4f}")

elif page == "Decision Tree":
    st.title("Decision Tree")
    st.caption("Classification Model 2 : Rule-based")
    st.markdown("A Decision Tree is a rule-based model that splits data based on feature thresholds. It captures non-linear patterns and provides a clear contrast to the linear Logistic Regression model.")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{m2['accuracy']:.4f}")
    col2.metric("Precision", f"{m2['precision']:.4f}")
    col3.metric("Recall", f"{m2['recall']:.4f}")
    col4.metric("F1-Score", f"{m2['f1']:.4f}")

    st.subheader("Confusion Matrix")
    st.pyplot(plot_confusion_matrix(m2["confusion_matrix"], m2["name"]))

    st.subheader("ROC Curve")
    st.pyplot(plot_roc_curve(m2["fpr"], m2["tpr"], m2["roc_auc"], m2["name"]))
    st.write(f"**ROC AUC:** {m2['roc_auc']:.4f}")

elif page == "Clustering Analysis":
    st.title("K-Means Clustering")
    st.caption("Advanced Technique : Behavioral grouping")
    st.markdown(f"K-Means clustering groups transactions into {clust['n_clusters']} clusters based on behavioral similarity. This is used for an additional analysis to understand whether fraud concentrates in certain transaction patterns.")
    st.markdown("---")
    
    st.subheader("Cluster Summary")
    st.dataframe(clust["summary"], use_container_width=True)

    st.subheader("Fraud Rate by Cluster")
    st.pyplot(plot_cluster_fraud_rates(clust["summary"]))
    st.info("Clusters with higher fraud rates suggest that certain transaction patterns are more associated with fraud. This does not replace the classification models but provides additional behavioral insight.")

elif page == "Model Comparison":
    st.title("Model Comparison")

    st.subheader("Metrics Table")
    st.dataframe(comparison, use_container_width=True)

    st.subheader("Metrics Bar Chart")
    st.pyplot(plot_model_comparison(comparison))

    st.subheader("ROC Curves (Overlay)")
    st.pyplot(plot_roc_curves_combined(m1, m2))
    st.markdown("---")
    
    st.subheader("Interpretation")
    better_f1 = m1["name"] if m1["f1"] >= m2["f1"] else m2["name"]
    better_auc = m1["name"] if m1["roc_auc"] >= m2["roc_auc"] else m2["name"]
    better_recall = m1["name"] if m1["recall"] >= m2["recall"] else m2["name"]

    st.markdown(f"""
    - **Best F1-Score:** {better_f1}
    - **Best ROC AUC:** {better_auc}
    - **Best Recall:** {better_recall}

    In fraud detection, recall is critical because missing a fraud case
    (false negative) is more costly than flagging a legitimate transaction
    (false positive). However, precision also matters to avoid overwhelming
    investigators with false alarms. The F1-score balances both.
    """)

elif page == "Data Landscape":
    st.title("Interactive Data Landscape")
    st.caption("t-SNE Network Map : Exploring Fraud Clusters")
    st.markdown("""
    This interactive map uses t-SNE to compress transaction features into a 2D space. 
    Transactions that behave similarly are grouped together. 
    
    To show how the system catches fraud, there are "detection lines" connecting 
    known fraudulent transactions (red) to their primary behavioral cluster centers (yellow stars).
    Zoom, pan, and hover over individual points for more details
    """)
    st.markdown("---")

    from src.preprocessing import scale_features, split_data
    from src.config import TARGET_COL
    from sklearn.preprocessing import StandardScaler

    #scale data for t-SNE clustering map
    X_full = df.drop(columns=[TARGET_COL])
    y_full = df[TARGET_COL]
    scaler_tsne = StandardScaler()
    X_scaled_full = pd.DataFrame(scaler_tsne.fit_transform(X_full), columns=X_full.columns, index=X_full.index)

    with st.spinner("Generating interactive map..."):
        tsne_df = cached_tsne(X_scaled_full, y_full)
        
        #calculate cluster centers
        kmeans_2d = KMeans(n_clusters=5, random_state=42, n_init=10)
        tsne_df['cluster'] = kmeans_2d.fit_predict(tsne_df[['x', 'y']])
        centers = kmeans_2d.cluster_centers_

        #split legitimate and fraud points
        legit = tsne_df[tsne_df["label"] == 0]
        fraud = tsne_df[tsne_df["label"] == 1]

        fig = go.Figure()

        #plot legitimate points
        fig.add_trace(go.Scatter(
            x=legit["x"], y=legit["y"], mode='markers',
            marker=dict(color='#4A90D9', size=4, opacity=0.3), name='Legitimate', hoverinfo='none'
        ))

        #plot detection links
        edge_x, edge_y = [], []
        for _, row in fraud.iterrows():
            cluster_idx = int(row['cluster'])
            center_x, center_y = centers[cluster_idx]
            edge_x.extend([center_x, row['x'], None])
            edge_y.extend([center_y, row['y'], None])

        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y, mode='lines',
            line=dict(width=0.5, color='rgba(231, 76, 60, 0.5)'), name='Detection Links', hoverinfo='none'
        ))

        #plot fraud points
        fig.add_trace(go.Scatter(
            x=fraud["x"], y=fraud["y"], mode='markers',
            marker=dict(color='#E74C3C', size=8, line=dict(color='white', width=1)),
            name='Fraud', text=[f"Fraud Point<br>Cluster: {int(c)}" for c in fraud['cluster']], hoverinfo='text'
        ))

        #plot çluster centers
        fig.add_trace(go.Scatter(
            x=centers[:, 0], y=centers[:, 1], mode='markers',
            marker=dict(symbol='star', color='#F1C40F', size=16, line=dict(color='black', width=1)),
            name='Behavioral Centers', text=[f"Center {i}" for i in range(len(centers))], hoverinfo='text'
        ))

        #chart configuration
        fig.update_layout(
            title="Interactive Fraud Detection Network",
            plot_bgcolor='#0d1117', paper_bgcolor='#0d1117', font=dict(color='white'),
            xaxis=dict(showgrid=False, zeroline=False, visible=False),
            yaxis=dict(showgrid=False, zeroline=False, visible=False),
            height=700, margin=dict(l=0, r=0, b=0, t=40),
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(0,0,0,0.5)")
        )

        st.plotly_chart(fig, use_container_width=True)

    st.info("**How to interact:** Use the mouse to zoom in on the clusters. The yellow stars represent the centers of different behavioral patterns. The red lines show which behavioral profile caught each fraudulent transaction.")

elif page == "Conclusions":
    st.title("Conclusions")
    better = m1["name"] if m1["f1"] >= m2["f1"] else m2["name"]

    st.markdown(f"""
    ### Key Findings

    1. The dataset is extremely imbalanced : fraud represents only ~0.17% of
       transactions. This required SMOTE to balance the training data

    2. Accuracy is misleading : a model predicting "legitimate" for everything
       would achieve ~99.83% accuracy but catch zero fraud. Metrics like recall,
       precision, F1-score, and ROC AUC are essential

    3. {better} achieved the best overall performance measured by F1-score,
       balancing fraud detection with false-alarm control

    4. Clustering and t-SNE revealed that fraud is not evenly distributed across
       transaction patterns, some behavioral clusters have notably higher
       fraud concentrations, and fraud forms visible hotspots in the data landscape.

    ### Limitations

    - Features V1–V28 are PCA-transformed, so their real-world meaning is hidden.
    - SMOTE creates synthetic data which may not perfectly represent real fraud.
    """)