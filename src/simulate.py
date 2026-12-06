"""Genera lotes de datos para probar el drift.

normal      -> mismo origen que el entrenamiento (debe dar VERDE)
data_drift  -> cambia la distribución de las entradas (debe dar ROJO)
"""
import numpy as np
import pandas as pd

CORTE = "2023-01-01"


def cargar(ruta="data/sushi_orders.csv"):
    df = pd.read_csv(ruta, parse_dates=["date"])
    return df[df.date < CORTE].reset_index(drop=True), df[df.date >= CORTE].reset_index(drop=True)


def lote_normal(base, n=1000, seed=0):
    """Muestra del mismo origen que el baseline."""
    return base.sample(n, random_state=seed).reset_index(drop=True)


def lote_data_drift(base, n=1000, seed=0):
    """Deriva deliberada: más delivery, grupos más grandes y más pedidos en diciembre."""
    rng = np.random.default_rng(seed)
    lote = lote_normal(base, n, seed)
    es_delivery = rng.random(n) < 0.6
    lote.loc[es_delivery, "channel"] = "delivery"
    lote["party_size"] = (lote["party_size"] + 2).clip(upper=6)
    diciembre = rng.random(n) < 0.4
    lote.loc[diciembre, "month"] = 12
    return lote

def lotes_mensuales(prueba):
    """Divide 2023-2024 en lotes mensuales sucesivos."""
    return [g.reset_index(drop=True) for _, g in prueba.groupby(prueba.date.dt.to_period("M"))]


def aplicar_concept_drift(lotes, inicio=12, factor=0.4):
    """Mismas entradas, distinta relación: desde el lote 'inicio' el delivery gasta 'factor' veces lo de antes."""
    salida = []
    for i, lote in enumerate(lotes):
        lote = lote.copy()
        if i >= inicio:
            lote.loc[lote.channel == "delivery", "revenue"] *= factor
        salida.append(lote)
    return salida