"""API de inferencia: carga el modelo por alias del Model Registry."""
import os
import socket
from contextlib import asynccontextmanager
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
NOMBRE_MODELO = os.getenv("MODEL_NAME", "sushi-revenue")
ALIAS = os.getenv("MODEL_ALIAS", "production")
POD = os.getenv("HOSTNAME", socket.gethostname())

estado = {}


@asynccontextmanager
async def lifespan(app):
    mlflow.set_tracking_uri(TRACKING_URI)
    mv = MlflowClient().get_model_version_by_alias(NOMBRE_MODELO, ALIAS)
    estado["modelo"] = mlflow.sklearn.load_model(f"models:/{NOMBRE_MODELO}@{ALIAS}")
    estado["version"], estado["run_id"] = mv.version, mv.run_id
    yield


app = FastAPI(title="Sushi revenue", lifespan=lifespan)


class Pedido(BaseModel):
    party_size: int = Field(ge=1, le=6)
    month: int = Field(ge=1, le=12)
    channel: Literal["dine_in", "takeaway", "delivery"]
    customer_segment: Literal["regular", "occasional", "one_time"]
    day_of_week: Literal["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    is_local: bool
    is_weekend: bool
    is_holiday: bool

def _mensaje(e):
    """Traduce un error de validación de Pydantic a un mensaje claro en español."""
    tipo, ctx = e["type"], e.get("ctx", {})
    if tipo == "missing":
        return "es obligatorio y no fue enviado"
    if tipo == "greater_than_equal":
        return f"debe ser mayor o igual a {ctx['ge']}"
    if tipo == "less_than_equal":
        return f"debe ser menor o igual a {ctx['le']}"
    if tipo == "literal_error":
        return f"valor no permitido; opciones válidas: {ctx['expected'].replace(' or ', ' o ')}"
    if tipo in ("int_parsing", "int_type", "int_from_float"):
        return "debe ser un número entero"
    if tipo in ("bool_parsing", "bool_type"):
        return "debe ser true o false"
    if tipo == "json_invalid":
        return "el cuerpo de la petición no es un JSON válido"
    return e["msg"]


@app.exception_handler(RequestValidationError)
async def error_validacion(request, exc):
    detalles = []
    for e in exc.errors():
        valor = e.get("input")
        detalles.append({
            "campo": "cuerpo" if e["type"] == "json_invalid" else ".".join(str(x) for x in e["loc"] if x != "body") or "cuerpo",
            "mensaje": _mensaje(e),
            "valor_recibido": valor if isinstance(valor, (str, int, float, bool, type(None))) else None,
        })
    return JSONResponse(status_code=422, content={"error": "Datos de entrada inválidos", "detalles": detalles})


@app.get("/health")
def health():
    return {"status": "ok", "pod": POD}


@app.post("/predict")
def predict(pedido: Pedido):
    X = pd.DataFrame([pedido.model_dump()])
    cols = ["is_local", "is_weekend", "is_holiday"]
    X[cols] = X[cols].astype(int)
    revenue = float(estado["modelo"].predict(X)[0])
    return {
        "revenue_predicho": round(revenue, 2),
        "pod": POD,
        "model_version": estado["version"],
        "run_id": estado["run_id"],
    }