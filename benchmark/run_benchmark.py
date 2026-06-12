import requests, time, statistics, sys

url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
n   = int(sys.argv[2]) if len(sys.argv) > 2 else 200

trip = {
    "tpep_pickup_datetime":  "2024-01-15 08:30:00",
    "tpep_dropoff_datetime": "2024-01-15 08:45:00",
    "trip_distance": 3.5, "passenger_count": 1,
    "PULocationID": 161, "DOLocationID": 236,
    "RatecodeID": 1, "fare_amount": 14.5,
    "extra": 0.5, "mta_tax": 0.5, "tolls_amount": 0.0
}

print(f"Warming up...")
for _ in range(10):
    requests.post(f"{url}/predict", json=trip)

print(f"Benchmarking {n} requests...")
latencies = []
for _ in range(n):
    t0 = time.perf_counter()
    requests.post(f"{url}/predict", json=trip)
    latencies.append((time.perf_counter() - t0) * 1000)

latencies.sort()
print(f"\n{'='*40}")
print(f"p50  : {latencies[int(n*0.50)]:.1f} ms")
print(f"p95  : {latencies[int(n*0.95)]:.1f} ms  <- target < 150ms")
print(f"p99  : {latencies[int(n*0.99)]:.1f} ms")
print(f"mean : {statistics.mean(latencies):.1f} ms")
print(f"max  : {max(latencies):.1f} ms")
print(f"{'='*40}")