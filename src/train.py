"""Entrena 6 configuraciones, las registra en MLflow y marca la mejor con el alias 'production'.

Uso: python -m src.train      (con el servidor MLflow corriendo en :5000)
Split temporal: entrena con 2015-2022 y prueba con 2023-2024.
"""
import os

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 42
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENTO = "sushi-revenue"
NOMBRE_MODELO = "sushi-revenue"
ALIAS = "production"

NUMERICAS = ["party_size", "month"]
CATEGORICAS = ["channel", "customer_segment", "day_of_week"]
BOOLEANAS = ["is_local", "is_weekend", "is_holiday"]
FEATURES = NUMERICAS + CATEGORICAS + BOOLEANAS
TARGET = "revenue"
CORTE = "2023-01-01"

CONFIGS = [
    ("rf", RandomForestRegressor, {"n_estimators": 50, "max_depth": 6}),
    ("rf", RandomForestRegressor, {"n_estimators": 100, "max_depth": 10}),
    ("rf", RandomForestRegressor, {"n_estimators": 200, "max_depth": 14}),
    ("gbr", GradientBoostingRegressor, {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1}),
    ("gbr", GradientBoostingRegressor, {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05}),
    ("gbr", GradientBoostingRegressor, {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.03}),
]


def cargar_datos(ruta="data/sushi_orders.csv"):
    df = pd.read_csv(ruta, parse_dates=["date"])
    df[BOOLEANAS] = df[BOOLEANAS].astype(int)
    return df


def construir_pipeline(clase, params):
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS)],
        remainder="passthrough",
    )
    return Pipeline([("pre", pre), ("modelo", clase(random_state=SEED, **params))])


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENTO)
    client = MlflowClient()

    df = cargar_datos()
    entreno, prueba = df[df.date < CORTE], df[df.date >= CORTE]
    X_tr, y_tr = entreno[FEATURES], entreno[TARGET]
    X_te, y_te = prueba[FEATURES], prueba[TARGET]

    resultados = []
    for nombre, clase, params in CONFIGS:
        with mlflow.start_run(run_name=f"{nombre}-{params['n_estimators']}") as run:
            modelo = construir_pipeline(clase, params).fit(X_tr, y_tr)
            pred = modelo.predict(X_te)
            mae, r2 = mean_absolute_error(y_te, pred), r2_score(y_te, pred)

            mlflow.log_params({"algoritmo": nombre, "seed": SEED, "corte_temporal": CORTE, **params})
            mlflow.log_metrics({"mae": mae, "r2": r2})
            info = mlflow.sklearn.log_model(
                modelo,
                name="modelo",
                signature=infer_signature(X_te, pred),
                registered_model_name=NOMBRE_MODELO,
                serialization_format="cloudpickle",   # evita el error de skops en MLflow 3.18
            )
            resultados.append((mae, run.info.run_id, info.registered_model_version))
            print(f"{run.info.run_name}: MAE={mae:.2f} R2={r2:.3f} (v{info.registered_model_version})")

    mae, run_id, version = min(resultados)
    client.set_registered_model_alias(NOMBRE_MODELO, ALIAS, version)
    print(f"\nAlias '{ALIAS}' -> versión {version} (run {run_id}, MAE={mae:.2f})")


if __name__ == "__main__":
    main()