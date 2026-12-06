import pytest

from src.drift import data_drift, estado
from src.simulate import cargar, lote_data_drift, lote_normal


@pytest.fixture(scope="module")
def base():
    return cargar()[0]


def test_data_drift_verde_con_datos_normales(base):
    assert estado(data_drift(base, lote_normal(base))) == "VERDE"


def test_data_drift_rojo_con_datos_derivados(base):
    rep = data_drift(base, lote_data_drift(base))
    assert estado(rep) == "ROJO"
    assert {"channel", "party_size", "month"} <= set(rep[rep.drift].variable)

# ---------- concept drift ----------
import warnings

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.concept_drift import alarma, mae_por_lotes, preparar
from src.simulate import aplicar_concept_drift, lotes_mensuales


@pytest.fixture(scope="module")
def escenario():
    warnings.filterwarnings("ignore")
    base, prueba = cargar()
    pre = ColumnTransformer(
        [("c", OneHotEncoder(handle_unknown="ignore"), ["channel", "customer_segment", "day_of_week"])],
        remainder="passthrough",
    )
    modelo = Pipeline([("p", pre), ("m", RandomForestRegressor(50, max_depth=8, random_state=42, n_jobs=-1))])
    modelo.fit(preparar(base), base["revenue"])
    return modelo, lotes_mensuales(prueba)


def test_concept_drift_sin_alarma_en_periodo_normal(escenario):
    modelo, lotes = escenario
    assert alarma(mae_por_lotes(modelo, lotes))[1] is None


def test_concept_drift_dispara_alarma_tras_el_cambio(escenario):
    modelo, lotes = escenario
    _, idx = alarma(mae_por_lotes(modelo, aplicar_concept_drift(lotes, inicio=12)))
    assert idx is not None and idx >= 12