# Documento de arquitectura — Sushi MLOps

## 1. Problema y dataset
Regresión: predecir el `ingresos(revenue)` (USD) de un pedido de un restaurante de sushi.
Dataset: `sushi_orders.csv` (Kaggle), 83.890 filas. Entradas (8): `party_size`, `month`,
`channel`, `customer_segment`, `day_of_week`, `is_local`, `is_weekend`, `is_holiday`.
Se excluyen `cogs`, `gross_profit`, `discount`, `tip`, `delivery_fee` y `total_collected`
porque se calculan a partir del `revenue` (fuga de datos).
Split temporal: entrenamiento 2015-2022, prueba 2023-2024.

## 2. Reparto de trabajo
| Componente | Integrante |
|---|---|
| Todo el proyecto | Josue Choque LLanos |

## 3. Arquitectura


    Streamlit (local) -> Service LoadBalancer :8000 -> 3 pods de la API (FastAPI)
                                                          | al arrancar
                                                          v
                                    Servidor MLflow (local :5000, Model Registry)
                                    models:/sushi-revenue@production

## 4. Modelo desplegado
- Modelo registrado: `sushi-revenue`
- Versiones registradas: [6]
- Versión desplegada (alias `production`): **v[1]**
- Run de origen: `fc7b7576e54648dc9e6d74ee3bcb0aa3` (nombre del run: rf-50)
- Métricas del run: MAE = 29.336, R² = 0.632
- Motivo de la elección: menor MAE de los 6 runs en la vista de comparación de MLflow.

## 5. Decisiones de arquitectura
- **MLflow fuera del clúster:** más facil de manejar y se muestra en vivo; los pods lo alcanzan por `host.docker.internal`.
- **Carga por alias:** la API carga `models:/sushi-revenue@production`, no una ruta de archivo.
  Cambiar de versión es mover el alias, sin reconstruir la imagen (hay que reiniciar los pods).
- **Pipeline completo en el modelo:** el one-hot encoding va dentro del modelo registrado.
- **`--serve-artifacts`:** los pods descargan el modelo por HTTP.
- **Service LoadBalancer** en Docker Desktop: acceso directo por `localhost:8000`.
- **Respuesta con `pod`, `model_version` y `run_id`:** da trazabilidad y permite demostrar el balanceo.

## 6. Evidencias de Kubernetes
| Demo | Evidencia |
|---|---|
| Réplicas Running | `docs/evidencias/01-replicas-running.txt` |
| Balanceo | `docs/evidencias/02-balanceo.txt` |
| Autorreparación | `docs/evidencias/03-autorreparacion.txt` |
| Escalado | `docs/evidencias/04-escalado.txt` |
| Evidencias documento captura de pantalla | `docs/evidencia/Evidencias.docx` |

## 7. Monitoreo de drift
**Data drift** (`src/drift.py`): KS para las numéricas, chi-cuadrado para las categóricas y
booleanas, contra el baseline de entrenamiento. Umbral: p < 0,00125 (α = 0,01 con corrección de Bonferroni sobre 8 variables). Lote normal → VERDE; lote con deriva → ROJO.

**Concept drift** (`src/concept_drift.py`): MAE sobre lotes mensuales de 2023-2024.
Escenario: desde el lote 12 el delivery gasta un 60 % menos por pedido.
Criterio de reentrenamiento: MAE > 125 % de la referencia (promedio de los 6 primeros lotes)
durante 3 lotes consecutivos. Resultado: referencia 27,62, umbral 34,53, alarma en el lote 16.
Gráfica: `docs/evidencias/concept_drift.png`.
Las entradas de 2024 comparadas con las de 2023 dan VERDE: el data drift no ve este cambio.

**Retraso de etiquetas:** mientras llega el `revenue` real, el equipo vigila el data drift y la distribución de las predicciones, evalúa con una ventana atrasada, etiqueta una muestra
prioritaria y mantiene un modelo de respaldo.

## 8. Limitaciones
- [Ejemplo: el modelo usa solo variables de contexto, por eso el R² es moderado.]
- [Ejemplo: el servidor MLflow corre en la máquina local, no en el clúster.]