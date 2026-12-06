# Sushi MLOps

Modelo de regresión que predice el `ingresos` de un pedido de un restaurante de sushi, llevado desde
el entrenamiento hasta un despliegue en Kubernetes con réplicas y monitoreo de drift.

**Stack:** MLflow (experimentos y Model Registry) · FastAPI · Docker · Kubernetes (Dgiocker Desktop) · Streamlit

## Arquitectura

```
Streamlit (local) ──► Service LoadBalancer :8000 ──► 3 pods (FastAPI)
                                                          │ al arrancar
                                                          ▼
                                    Servidor MLflow (local :5000, Model Registry)
                                    models:/sushi-revenue@production
```

## Estructura

| Ruta | Contenido |
|---|---|
| `data/sushi_orders.csv` | Dataset (Kaggle, 83.890 pedidos) |
| `src/train.py` | Entrena 6 configuraciones, las registra en MLflow y asigna el alias `production` |
| `src/drift.py` | Data drift: KS (numéricas) y chi-cuadrado (categóricas) |
| `src/concept_drift.py` | Concept drift: MAE por lotes, criterio de reentrenamiento y gráfica |
| `src/simulate.py` | Generación de lotes normales y con deriva |
| `api/main.py` | API de inferencia; carga `models:/sushi-revenue@production` |
| `ui/app.py` | Interfaz Streamlit que consume la API desplegada en Kubernetes |
| `k8s/` | Deployment (3 réplicas) y Service (LoadBalancer) |
| `tests/` | Pruebas automatizadas de drift |
| `docs/` | Documento de arquitectura y evidencias |

---

# Guía paso a paso

Los comandos son para el **cmd de Windows**, en **una sola línea** (el `\` de Linux/Mac no funciona).
Vas a usar **tres terminales**: una para el servidor MLflow (queda ocupada), otra para el trabajo
normal y, al final, una para la interfaz. Todas se abren en la carpeta raíz del proyecto.

## 0. Requisitos previos

| Herramienta | Cómo comprobarla | Qué debe verse |
|---|---|---|
| Python 3.12 o superior | `python --version` | `Python 3.12.x` o mayor |
| Docker Desktop abierto | `docker version` | versiones de Client y Server, sin error |
| Kubernetes activado | Docker Desktop → Settings → Kubernetes → *Enable Kubernetes* | indicador verde |
| kubectl | `kubectl version --client` | una versión |
| Git | `git --version` | una versión |

## 1. Clonar e instalar

**Terminal B:**
```
git clone <URL-DEL-REPOSITORIO>
cd sushi-mlops
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Comprueba que existe `data\sushi_orders.csv`. Si no está, descárgalo de Kaggle y colócalo ahí.

## 2. Levantar el servidor MLflow

**Terminal A** (actívale también el entorno con `.venv\Scripts\activate` y déjala abierta todo el tiempo):
```
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --serve-artifacts --allowed-hosts host.docker.internal:5000,localhost:5000,127.0.0.1:5000
```
- `--serve-artifacts`: los pods descargan el modelo por HTTP.
- `--allowed-hosts`: permite que los pods lleguen al servidor por `host.docker.internal`.
  Sin esta opción, la API falla con `403 Invalid Host header`.

✅ Abre http://localhost:5000: debe verse la interfaz de MLflow, aún sin runs.

## 3. Entrenar y registrar el modelo

**Terminal B:**
```
python -m src.train
```
Tarda unos minutos y termina con una línea como
`Alias 'production' -> versión 1 (run ..., MAE=29.34)`.

✅ En http://localhost:5000:
- Experimento `sushi-revenue` con **6 runs** (`rf-50`, `rf-100`, `rf-200`, `gbr-100`, `gbr-200`, `gbr-300`).
- Pestaña *Models* → `sushi-revenue` con **6 versiones** y el alias `production` en la de menor MAE.

> Cada vez que ejecutes `src.train` se registran 6 versiones nuevas y el alias se mueve a la mejor
> de esa ejecución.

## 4. (Opcional) Probar la API sin Kubernetes

```
uvicorn api.main:app --port 8000
```
Abre http://localhost:8000/docs, prueba `POST /predict` y detén el servidor con `Ctrl+C`.
**El puerto 8000 debe quedar libre** antes del paso 6.

## 5. Construir la imagen Docker

```
docker build -t sushi-api:1.0 .
docker images sushi-api
```
✅ Debe aparecer `sushi-api` con la etiqueta `1.0` (pesa ~1,3 GB).

## 6. Desplegar en Kubernetes

```
kubectl config use-context docker-desktop
kubectl apply -f k8s/
kubectl get pods
```
✅ En unos segundos deben verse **3 pods** con `READY 1/1` y `STATUS Running`.
(`ContainerCreating` es normal los primeros segundos; cada pod carga el modelo al arrancar.)

```
kubectl get svc sushi-api
```
✅ `EXTERNAL-IP` debe ser `localhost`.

## 7. Probar el servicio desplegado

Crea un archivo `payload.json` en la raíz:
```json
{"party_size": 2, "month": 6, "channel": "dine_in", "customer_segment": "regular", "day_of_week": "Friday", "is_local": true, "is_weekend": false, "is_holiday": false}
```
Envía una petición:
```
curl -X POST -H "Content-Type: application/json" -d @payload.json http://localhost:8000/predict
```
✅ La respuesta incluye `revenue_predicho`, `pod`, `model_version` y `run_id`.

**Interfaz (Terminal C**, con el entorno activado**):**
```
streamlit run ui/app.py
```
Se abre en http://localhost:8501. Pulsa *Predecir* varias veces y observa el nombre del pod.

## 8. Demos de Kubernetes

| Demo | Comandos |
|---|---|
| Réplicas Running | `kubectl get pods -o wide` |
| Balanceo | `for /L %i in (1,1,10) do @curl -s -X POST -H "Content-Type: application/json" -d @payload.json http://localhost:8000/predict & echo.` (el campo `pod` debe cambiar) |
| Autorreparación | `kubectl delete pod NOMBRE-DEL-POD` y luego `kubectl get pods` (aparece un pod nuevo y el servicio sigue respondiendo) |
| Escalado | `kubectl scale deployment sushi-api --replicas=5`, `kubectl get pods`, y para volver `kubectl scale deployment sushi-api --replicas=3` |

Las evidencias de la entrega están en `docs/evidencias/`.

## 9. Drift y pruebas

```
python -m pytest -q
python -m src.drift
python -m src.concept_drift
```
✅ `pytest`: **4 passed**.
✅ `src.drift`: el lote normal da **VERDE** y el lote con deriva da **ROJO**.
✅ `src.concept_drift` (necesita el servidor MLflow): alarma en el lote 16, entradas en **VERDE**,
y genera `docs/evidencias/concept_drift.png`.

## 10. Cambiar el modelo desplegado

Los pods cargan el modelo **al arrancar**. Si mueves el alias a otra versión, reinícialos:
```
python -c "import mlflow; from mlflow.tracking import MlflowClient as C; mlflow.set_tracking_uri('http://localhost:5000'); C().set_registered_model_alias('sushi-revenue','production',2)"
kubectl rollout restart deployment sushi-api
```
(Cambia el `2` por la versión que quieras.)

## 11. Apagar todo

```
kubectl delete -f k8s/
```
Después `Ctrl+C` en la terminal del servidor MLflow y en la de Streamlit.

---


## Modelo desplegado

- Modelo registrado: `sushi-revenue`, 6 versiones.
- Alias `production`: versión 1, run `rf-50` (`fc7b7576e54648dc9e6d74ee3bcb0aa3`).
- Métricas en 2023-2024: MAE = 29,34 · R² = 0,633.

## Monitoreo de drift

- **Data drift:** umbral p < 0,00125 (α = 0,01 con corrección de Bonferroni sobre 8 variables).
- **Concept drift:** alarma si el MAE supera en más de un 25 % la referencia durante 3 lotes seguidos.

Detalle, decisiones y evidencias en [`docs/arquitectura.md`](docs/arquitectura.md).