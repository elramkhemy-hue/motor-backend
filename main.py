import os
import sqlite3
from contextlib import closing

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

model = joblib.load("model.joblib")

# --- storage -------------------------------------------------------------
# On Railway, mount a volume at /data so the database survives restarts.
DATA_DIR = os.environ.get("DATA_DIR", "/data")
if not (os.path.isdir(DATA_DIR) and os.access(DATA_DIR, os.W_OK)):
    DATA_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(DATA_DIR, "motor.db")


def db():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with closing(db()) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                current_mA REAL,
                voltage_V REAL,
                power_mW REAL,
                vibration INTEGER,
                temperature_C REAL,
                prediction TEXT,
                alert INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


init_db()


def row_to_dict(row):
    d = dict(row)
    d.pop("id", None)
    d.pop("created_at", None)
    d["alert"] = bool(d["alert"])
    return d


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

    with closing(db()) as conn:
        conn.execute(
            "INSERT INTO readings (timestamp, current_mA, voltage_V, power_mW,"
            " vibration, temperature_C, prediction, alert)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (record["timestamp"], record["current_mA"], record["voltage_V"],
             record["power_mW"], record["vibration"], record["temperature_C"],
             record["prediction"], int(record["alert"])))
        conn.commit()
    return record


@app.get("/latest")
def latest():
    with closing(db()) as conn:
        row = conn.execute(
            "SELECT * FROM readings ORDER BY id DESC LIMIT 1").fetchone()
    return row_to_dict(row) if row else {}


@app.get("/history")
def get_history(n: int = 100):
    with closing(db()) as conn:
        rows = conn.execute(
            "SELECT * FROM readings ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    return [row_to_dict(r) for r in reversed(rows)]


@app.get("/stats")
def stats():
    with closing(db()) as conn:
        total = conn.execute("SELECT COUNT(*) FROM readings").fetchone()[0]
        rows = conn.execute(
            "SELECT prediction, COUNT(*) c FROM readings GROUP BY prediction"
        ).fetchall()
    return {"total": total, "by_prediction": {r["prediction"]: r["c"] for r in rows}}
