import pandas as pd

from src.config import DATA_PATH, RANDOM_STATE, TEST_SIZE, N_CLUSTERS, TARGET_COL
from src.data_loader import load_data, get_data_info
from src.preprocessing import split_data, scale_features, apply_smote
from src.eda import get_eda_summary
from src.models import train_logistic_regression, train_decision_tree
from src.clustering import perform_clustering
from src.evaluation import evaluate_model

def run_pipeline():
    # 1. Load data
    df = load_data(DATA_PATH)
    data_info = get_data_info(df)

    # 2. Exploratory Data Analysis
    eda_summary = get_eda_summary(df)

    # 3. Preprocessing
    X_train, X_test, y_train, y_test = split_data(df, TARGET_COL, TEST_SIZE, RANDOM_STATE)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    X_train_res, y_train_res = apply_smote(X_train_scaled, y_train, RANDOM_STATE)

    preprocessing_info = {
        "original_train_shape": X_train.shape,
        "original_test_shape": X_test.shape,
        "smote_train_shape": X_train_res.shape,
        "original_train_class": y_train.value_counts().to_dict(),
        "smote_train_class": pd.Series(y_train_res).value_counts().to_dict(),
    }

    # 4. Train models
    lr_model = train_logistic_regression(X_train_res, y_train_res, RANDOM_STATE)
    dt_model = train_decision_tree(X_train_res, y_train_res, RANDOM_STATE)

    # 5. Evaluate models
    lr_results = evaluate_model(lr_model, X_test_scaled, y_test)
    lr_results["name"] = "Logistic Regression"

    dt_results = evaluate_model(dt_model, X_test_scaled, y_test)
    dt_results["name"] = "Decision Tree"

    # 6. Clustering analysis
    X_full = df.drop(columns=[TARGET_COL])
    X_full_scaled = pd.DataFrame(scaler.transform(X_full), columns=X_full.columns, index=X_full.index)
    cluster_results = perform_clustering(X_full_scaled, df[TARGET_COL], N_CLUSTERS, RANDOM_STATE)

    # 7. Model comparison
    comparison = pd.DataFrame([
        {
            "Model": lr_results["name"],
            "Accuracy": round(lr_results["accuracy"], 4),
            "Precision": round(lr_results["precision"], 4),
            "Recall": round(lr_results["recall"], 4),
            "F1-Score": round(lr_results["f1"], 4),
            "ROC AUC": round(lr_results["roc_auc"], 4),
        },
        {
            "Model": dt_results["name"],
            "Accuracy": round(dt_results["accuracy"], 4),
            "Precision": round(dt_results["precision"], 4),
            "Recall": round(dt_results["recall"], 4),
            "F1-Score": round(dt_results["f1"], 4),
            "ROC AUC": round(dt_results["roc_auc"], 4),
        },
    ])

    return {
        "df": df,
        "data_info": data_info,
        "eda_summary": eda_summary,
        "preprocessing": preprocessing_info,
        "model1": lr_results,
        "model2": dt_results,
        "clustering": cluster_results,
        "comparison": comparison,
    }