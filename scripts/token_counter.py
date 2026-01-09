import argparse
import pandas as pd

def classify_effort(model: str) -> str:
    m = (str(model) or "").lower()
    if "-low" in m:
        return "low"
    if "-medium" in m or "-med" in m:
        return "medium"
    return "unknown"

def main(path: str) -> None:
    df = pd.read_csv(path)
    df["effort"] = df["model"].apply(classify_effort)
    df["total_tokens"] = df["output_tokens"].fillna(0)

    summary = (
        df.groupby("effort", dropna=False)["total_tokens"]
        .sum()
        .reset_index()
        .sort_values("effort")
    )
    print(summary.to_string(index=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize tokens by thinking effort")
    parser.add_argument("csv_path", help="Path to the OpenAI API log CSV")
    args = parser.parse_args()
    main(args.csv_path)