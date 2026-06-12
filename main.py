from src.pipeline import run_pipeline

def main():
    results = run_pipeline()

    #print basic dataset info
    info = results["data_info"]
    print(f"Dataset shape: {info['shape']}")
    print(f"Total null values: {info['total_nulls']}")
    print(f"Duplicate rows: {info['duplicates']}")
    print(f"Class distribution: {info['class_counts']}\n")

    #print classification model comparison
    print("=" * 60, "\nMODEL COMPARISON\n", "=" * 60, sep="")
    print(results["comparison"].to_string(index=False), "\n")

    #print clustering analysis summary
    print("=" * 60, "\nCLUSTERING SUMMARY\n", "=" * 60, sep="")
    print(results["clustering"]["summary"].to_string(index=False), "\n")

    #determine best model based on F1-Score
    m1, m2 = results["model1"], results["model2"]
    better = m1["name"] if m1["f1"] >= m2["f1"] else m2["name"]
    print(f"Best model by F1-Score: {better}")

if __name__ == "__main__":
    main()