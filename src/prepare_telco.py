from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RAW = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
OUT = Path("data/processed")
SEED = 42

def main():
    if not RAW.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW}. Download the IBM Telco Customer Churn CSV "
            "and place it at this path."
        )
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW)
    required = {"customerID", "Churn"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected Telco schema; missing columns: {sorted(missing)}")

    # TotalCharges is often stored as text and may contain blank strings.
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    df = df.drop_duplicates(subset=["customerID"]).drop(columns=["customerID"])
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    df = df.dropna(subset=["Churn"])
    df["Churn"] = df["Churn"].astype(int)

    train, test = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df["Churn"]
    )
    train.to_csv(OUT / "telco_train.csv", index=False)
    test.to_csv(OUT / "telco_test.csv", index=False)
    print(f"Saved train={train.shape}, test={test.shape}")
    print("Target distribution (train):")
    print(train["Churn"].value_counts(normalize=True).sort_index())

if __name__ == "__main__":
    main()
