"""Detección de data drift contra el baseline de entrenamiento.

- Numéricas (party_size, month): Kolmogorov-Smirnov de dos muestras.
- Categóricas y booleanas: chi-cuadrado contra las proporciones del baseline.
- Umbral: ALFA / nº de variables (corrección de Bonferroni).
"""
import pandas as pd
from scipy.stats import chisquare, ks_2samp

NUMERICAS = ["party_size", "month"]
CATEGORICAS = ["channel", "customer_segment", "day_of_week", "is_local", "is_weekend", "is_holiday"]
ALFA = 0.01
UMBRAL = ALFA / (len(NUMERICAS) + len(CATEGORICAS))   # 0.01 / 8 = 0.00125


def data_drift(baseline, lote):
    filas = []
    for col in NUMERICAS:
        stat, p = ks_2samp(baseline[col], lote[col])
        filas.append((col, "KS", stat, p))
    for col in CATEGORICAS:
        prop = baseline[col].value_counts(normalize=True)
        obs = lote[col].value_counts().reindex(prop.index, fill_value=0)
        esperado = prop * len(lote)
        stat, p = chisquare(obs, esperado)
        filas.append((col, "chi2", stat, p))
    rep = pd.DataFrame(filas, columns=["variable", "prueba", "estadistico", "p_value"])
    rep["drift"] = rep.p_value < UMBRAL
    return rep


def estado(reporte):
    return "ROJO" if reporte.drift.any() else "VERDE"


if __name__ == "__main__":
    from src.simulate import cargar, lote_data_drift, lote_normal

    base, _ = cargar()
    for nombre, lote in [("normal", lote_normal(base)), ("data_drift", lote_data_drift(base))]:
        rep = data_drift(base, lote)
        print(f"\n=== {nombre}: {estado(rep)} (umbral p < {UMBRAL}) ===")
        print(rep.round(4).to_string(index=False))