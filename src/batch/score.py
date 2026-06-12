import argparse, sys, time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from predict import load_model, predict

def score_file(input_path, output_path, model_path="models/model.joblib", chunk_size=1000):
    load_model(model_path)
    df = pd.read_parquet(input_path) if input_path.endswith(".parquet") else pd.read_csv(input_path)
    total = len(df)
    print(f"[batch] Scoring {total:,} rows...")
    results = []
    t0 = time.perf_counter()
    for i in range(0, total, chunk_size):
        results.extend(predict(df.iloc[i:i+chunk_size]))
        print(f"\r[batch] {min(i+chunk_size,total):,}/{total:,}", end="", flush=True)
    elapsed = time.perf_counter() - t0
    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"\n[batch] Done! {total:,} rows in {elapsed:.1f}s -> {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model",  default="models/model.joblib")
    parser.add_argument("--chunk",  type=int, default=1000)
    args = parser.parse_args()
    score_file(args.input, args.output, args.model, args.chunk)