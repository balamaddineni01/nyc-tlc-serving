from pydantic import BaseModel, Field
from typing import List, Optional

class TripRequest(BaseModel):
    tpep_pickup_datetime: str
    tpep_dropoff_datetime : str
    trip_distance: float = Field(..., ge=0)
    passenger_count: Optional[int] =1
    PULocationID: int
    DOLocationID: int
    RatecodeID: Optional[int]=1
    fare_amount: float=Field(...,ge=0)
    extra: float=0.5
    mta_tax: float = 0.5
    tolls_amount: float=0.5
    
    
class TripResponse(BaseModel):
    tipped: bool
    tip_probability: float  

class BatchTripRequest(BaseModel):
    trips: List[TripRequest]

class BatchTripResponse(BaseModel):
    predictions: List[TripResponse]
    count: int

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    