import os
import random
import sqlite3
import time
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

FEATURES = ["current_mA", "voltage_V", "power_mW", "vibration", "temperature_C"]
LABELS = ["normal", "overheating", "bearing_fault"]

# --- storage -------------------------------------------------------------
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
                inference_ms REAL,
                total_ms REAL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        for col in ("inference_ms", "total_ms"):
            try:
                conn.execute("ALTER TABLE readings ADD COLUMN %s REAL" % col)
            except sqlite3.OperationalError:
                pass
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


def _percentile(values, p):
    if not values:
        return None
    s = sorted(values)
    idx = int(round((len(s) - 1) * p))
    return s[idx]


# --- synthetic test set for the accuracy figure ---------------------------
# Ground truth follows the project's own fault rules:
#   overheating   : temperature >= 50 C
#   bearing_fault : vibration >= 20
#   normal        : everything else
# Fixed seed, so the reported number is reproducible.
def _test_set(n=600, seed=42):
    rnd = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        r = rnd.random()
        if r < 0.34:
            temp = rnd.uniform(20.0, 39.5)
            vib = rnd.randint(0, 4)
            lab = "normal"
        elif r < 0.67:
            temp = rnd.uniform(50.5, 95.0)
            vib = rnd.randint(0, 12)
            lab = "overheating"
        else:
            temp = rnd.uniform(20.0, 45.0)
            vib = rnd.randint(20, 60)
            lab = "bearing_fault"
        X.append([0.0, 0.0, 0.0, vib, round(temp, 1)])
        y.append(lab)
    return X, y


@app.post("/ingest")
def ingest(r: Reading):
    t_start = time.perf_counter()
    X = pd.DataFrame([[r.current_mA, r.voltage_V, r.power_mW,
                       r.vibration, r.temperature_C]], columns=FEATURES)
    t0 = time.perf_counter()
    label = str(model.predict(X)[0])
    inference_ms = round((time.perf_counter() - t0) * 1000, 2)

    record = r.model_dump()
    record["inference_ms"] = inference_ms
    record["prediction"] = label
    record["alert"] = label != "normal"

    with closing(db()) as conn:
        conn.execute(
            "INSERT INTO readings (timestamp, current_mA, voltage_V, power_mW,"
            " vibration, temperature_C, prediction, alert, inference_ms, total_ms)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (record["timestamp"], record["current_mA"], record["voltage_V"],
             record["power_mW"], record["vibration"], record["temperature_C"],
             record["prediction"], int(record["alert"]),
             record["inference_ms"], record["total_ms"]))
        conn.commit()
    record["total_ms"] = round((time.perf_counter() - t_start) * 1000, 2)
    with closing(db()) as conn:
        conn.execute("UPDATE readings SET total_ms = ? WHERE id = last_insert_rowid()",
                     (record["total_ms"],))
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


@app.get("/metrics")
def metrics():
    # 1) model accuracy on the synthetic test set
    X, y = _test_set()
    df = pd.DataFrame(X, columns=FEATURES)
    t0 = time.perf_counter()
    pred = [str(p) for p in model.predict(df)]
    eval_ms = round((time.perf_counter() - t0) * 1000, 2)

    correct = sum(1 for a, b in zip(pred, y) if a == b)
    accuracy = round(100.0 * correct / len(y), 2)

    conf = {t: {p: 0 for p in LABELS} for t in LABELS}
    for t, p in zip(y, pred):
        if t in conf and p in conf[t]:
            conf[t][p] += 1

    per_class = {}
    for lab in LABELS:
        tp = conf[lab][lab]
        fp = sum(conf[t][lab] for t in LABELS if t != lab)
        fn = sum(conf[lab][p] for p in LABELS if p != lab)
        per_class[lab] = {
            "precision": round(100.0 * tp / (tp + fp), 1) if (tp + fp) else 0.0,
            "recall": round(100.0 * tp / (tp + fn), 1) if (tp + fn) else 0.0,
            "support": sum(conf[lab].values()),
        }

    # 2) measured response times from real readings
    with closing(db()) as conn:
        rows = conn.execute(
            "SELECT inference_ms, total_ms FROM readings "
            "WHERE inference_ms IS NOT NULL ORDER BY id DESC LIMIT 200"
        ).fetchall()
    inf = [r["inference_ms"] for r in rows if r["inference_ms"] is not None]
    tot = [r["total_ms"] for r in rows if r["total_ms"] is not None]

    return {
        "accuracy_pct": accuracy,
        "test_samples": len(y),
        "eval_ms": eval_ms,
        "per_class": per_class,
        "confusion": conf,
        "note": "Accuracy is measured on a fixed synthetic test set labelled "
                "by the project's fault rules (overheating: temp>=50C, "
                "bearing_fault: vibration>=20), seed=42.",
        "response_time": {
            "samples": len(inf),
            "inference_avg_ms": round(sum(inf) / len(inf), 2) if inf else None,
            "inference_p95_ms": _percentile(inf, 0.95),
            "server_total_avg_ms": round(sum(tot) / len(tot), 2) if tot else None,
            "server_total_p95_ms": _percentile(tot, 0.95),
        },
    }
