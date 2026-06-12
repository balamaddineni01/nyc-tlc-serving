# NYC TLC Tip Predictor — One Model, Two Serving Paths

Predicts whether a NYC taxi trip will result in a tip.
Implements both a real-time REST API and a batch scoring pipeline
using the same shared model and feature engineering code.

## Dataset
- File: yellow_tripdata_2024-01.parquet (January 2024)
- Source: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- Rows after credit-card filter: 2,319,046
- Training sample: 100,000 rows
- Tip rate: 95.1%

## Model
- Algorithm: GradientBoostingClassifier
- Accuracy: 0.9634
- ROC-AUC: 0.7335
- Target: tipped = 1 if tip_amount > 0 (credit card trips only)

## Post-outcome fields excluded (data leakage)
- tip_amount — this IS the label
- total_amount — includes the tip
- improvement_surcharge — computed post-trip

## Quick Start

### 1. Download data
```bash
python3 -c "
import urllib.request
from pathlib import Path
Path('data').mkdir(exist_ok=True)
urllib.request.urlretrieve(
  'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet',
  'data/yellow_tripdata_2024-01.parquet'
)
print('Done!')
"
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python src/train.py --data data/yellow_tripdata_2024-01.parquet --model models/model.joblib --sample 100000
```

### 4. Run online API (local)
```bash
PYTHONPATH=src uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### 5. Run online API (Docker)
```bash
docker build -t nyc-tlc-serving .
docker run -p 8000:8000 -v $(pwd)/models:/app/models:ro nyc-tlc-serving
```

### 6. Test the API
```bash
curl http://localhost:8000/healthz

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tpep_pickup_datetime":  "2024-01-15 08:30:00",
    "tpep_dropoff_datetime": "2024-01-15 08:45:00",
    "trip_distance": 3.5, "passenger_count": 1,
    "PULocationID": 161, "DOLocationID": 236,
    "RatecodeID": 1, "fare_amount": 14.5,
    "extra": 0.5, "mta_tax": 0.5, "tolls_amount": 0.0
  }'
```

### 7. Run batch scoring
```bash
PYTHONPATH=src python src/batch/score.py \
  --input  data/yellow_tripdata_2024-01.parquet \
  --output data/scored_output.csv \
  --model  models/model.joblib \
  --chunk  1000
```

## Benchmark Results (Docker, MacBook M2)
| Metric | Value |
|--------|-------|
| p50 latency | 10.0 ms |
| p95 latency | 12.9 ms ✅ (target < 150ms) |
| p99 latency | 40.4 ms |
| mean latency | 10.9 ms |
| throughput | ~92 req/s |

## Architecture