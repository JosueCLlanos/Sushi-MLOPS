"""Concept drift: degradación del MAE sobre lotes sucesivos y criterio de reentrenamiento.

Criterio: alarma si el MAE supera en más de CAIDA (25 %) al MAE de referencia
(promedio de los primeros N_REF lotes) durante N_LOTES lotes consecutivos.
"""
import os

from sklearn.metrics import mean_absolute_error

from src.drift import CATEGORICAS, NUMERICAS

FEATURES = NUMERICAS + CATEGORICAS
BOOLEANAS = ["is_local", "is_weekend", "is_holiday"]
N_REF, CAIDA, N_LOTES = 6, 0.25, 3


def preparar(lote):
    X = lote[FEATURES].copy()
    X[BOOLEANAS] = X[BOOLEANAS].astype(int)
    return X


def mae_por_lotes(modelo, lotes):
    return [mean_absolute_error(l["revenue"], modelo.predict(preparar(l))) for l in lotes]


def alarma(maes, n_ref=N_REF, caida=CAIDA, n_lotes=N_LOTES):
    """Devuelve (mae_ref, índice del lote donde salta la alarma, o None)."""
    ref = sum(maes[:n_ref]) / n_ref
    umbral = ref * (1 + caida)
    seguidos = 0
    for i in range(n_ref, len(maes)):
        seguidos = seguidos + 1 if maes[i] > umbral else 0
        if seguidos >= n_lotes:
            return ref, i
    return ref, None


if __name__ == "__main__":
    import matplotlib
    import mlflow
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.drift import data_drift, estado
    from src.simulate import aplicar_concept_drift, cargar, lotes_mensuales

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    modelo = mlflow.sklearn.load_model("models:/sushi-revenue@production")

    base, prueba = cargar()
    lotes = lotes_mensuales(prueba)
    con_deriva = aplicar_concept_drift(lotes)
    maes_ok, maes_cd = mae_por_lotes(modelo, lotes), mae_por_lotes(modelo, con_deriva)

    ref, idx = alarma(maes_cd)
    print(f"MAE referencia={ref:.2f}  umbral={ref * (1 + CAIDA):.2f}  alarma en lote: {idx}")

    ref_in = pd.concat(lotes[:12])                     # entradas del periodo sin deriva
    nuevo_in = pd.concat(con_deriva[12:]).sample(1000, random_state=0)
    print("Data drift de las entradas tras el cambio:", estado(data_drift(ref_in, nuevo_in)))

    plt.figure(figsize=(9, 4))
    plt.plot(maes_ok, marker="o", label="sin deriva")
    plt.plot(maes_cd, marker="o", label="con concept drift")
    plt.axhline(ref * (1 + CAIDA), color="red", ls="--", label="umbral (+25 %)")
    if idx is not None:
        plt.axvline(idx, color="orange", ls=":", label=f"alarma (lote {idx})")
    plt.xlabel("Lote mensual (2023-2024)")
    plt.ylabel("MAE")
    plt.legend()
    plt.tight_layout()
    os.makedirs("docs/evidencias", exist_ok=True)
    plt.savefig("docs/evidencias/concept_drift.png", dpi=120)
    print("Gráfica: docs/evidencias/concept_drift.png")