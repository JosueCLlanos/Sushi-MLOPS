"""UI mínima (extra): envía el formulario a la API desplegada en Kubernetes."""
import requests
import streamlit as st

API_URL = "http://localhost:8000/predict"   # Service LoadBalancer de Docker Desktop

st.title("Predicción de Ingresos por pedido")
c1, c2 = st.columns(2)
party_size = c1.slider("Comensales", 1, 6, 2)
month = c2.slider("Mes", 1, 12, 6)
channel = c1.selectbox("Canal", ["dine_in", "takeaway", "delivery"])
segment = c2.selectbox("Segmento", ["regular", "occasional", "one_time"])
day = c1.selectbox("Día", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
is_local = c2.checkbox("Cliente local", True)
is_weekend = c1.checkbox("Fin de semana")
is_holiday = c2.checkbox("Feriado")

if st.button("Predecir"):
    try:
        r = requests.post(API_URL, timeout=10, json={
            "party_size": party_size, "month": month, "channel": channel,
            "customer_segment": segment, "day_of_week": day,
            "is_local": is_local, "is_weekend": is_weekend, "is_holiday": is_holiday,
        })
        if r.status_code == 422:
            st.error("Datos inválidos:")
            for d in r.json()["detalles"]:
                st.write(f"- **{d['campo']}**: {d['mensaje']} (recibido: {d['valor_recibido']})")
        else:
            r.raise_for_status()
            d = r.json()
            st.metric("Revenue predicho (USD)", d["revenue_predicho"])
            st.caption(f"Pod: {d['pod']} · modelo v{d['model_version']} · run {d['run_id'][:8]}")
    except requests.RequestException as e:
        st.error(f"No se pudo consultar la API en Kubernetes: {e}")