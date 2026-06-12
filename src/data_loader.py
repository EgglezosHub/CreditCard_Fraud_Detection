import pandas as pd

def load_data(filepath):
    #load dataset
    return pd.read_csv(filepath)

def get_data_info(df):
    #collect basic dataset properties
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "null_counts": df.isnull().sum().to_dict(),
        "total_nulls": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "class_counts": df["Class"].value_counts().to_dict(),
        "head": df.head(10),
        "describe": df.describe(),
    }