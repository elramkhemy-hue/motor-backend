from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])
model = joblib.load("model.joblib")
history = []

class Reading(BaseModel):
    timestamp: str
    current_mA: float
    voltage_V: float
    power_mW: float
    vibration: int
    temperature_C: float

@app.post("/ingest")
def ingest(r: Reading):
    X = pd.DataFrame([[r.current_mA, r.voltage_V, r.power_mW,
                       r.vibration, r.temperature_C]],
                     columns=["current_mA", "voltage_V", "power_mW",
                              "vibration", "temperature_C"])
    label = str(model.predict(X)[0])
    record = r.model_dump()
    record["prediction"] = label
    record["alert"] = label != "normal"
    history.append(record)
    return record

@app.get("/latest")
def latest():
    return history[-1] if history else {}

@app.get("/history")
def get_history(n: int = 100):
    return history[-n:]