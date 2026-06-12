import numpy as np

def get_eda_summary(df):
    #compute summary statistics and correlations
    return {
        "amount_stats": df["Amount"].describe().to_dict(),
        "time_stats": df["Time"].describe().to_dict(),
        "fraud_amount_mean": float(df[df["Class"] == 1]["Amount"].mean()),
        "legit_amount_mean": float(df[df["Class"] == 0]["Amount"].mean()),
        "fraud_amount_median": float(df[df["Class"] == 1]["Amount"].median()),
        "legit_amount_median": float(df[df["Class"] == 0]["Amount"].median()),
        "correlation_with_target": df.corr(numeric_only=True)["Class"]
            .drop("Class")
            .sort_values()
            .to_dict(),
    }