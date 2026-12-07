import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Sensor RUL & Drift Guard", layout="wide")
st.title("Sensor RUL & Drift Guard — Control Room")

tab_infer, tab_drift, tab_shadow = st.tabs(
    [
        "1. Live Inference & Fault Simulator",
        "2. Drift Guard (Evidently AI)",
        "3. Shadow Deployment Leaderboard",
    ]
)

with tab_infer:
    st.subheader("Simulazione Telemetria Motore Turbofan")
    col_btn, col_unit = st.columns([1, 2])

    with col_btn:
        if st.button("Carica campione reale da Validation Set"):
            resp = requests.get(f"{API_URL}/samples", params={"n": 1}, timeout=10)
            if resp.ok:
                st.session_state["sample"] = resp.json()["samples"][0]
            else:
                st.error(f"Errore API /samples: {resp.text}")

    with col_unit:
        unit_id = st.text_input("Engine Unit ID", value="engine-FD001-042")

    default_sample = st.session_state.get(
        "sample",
        {
            "s_2": 642.35,
            "s_3": 1589.70,
            "s_4": 1400.60,
            "s_7": 554.36,
            "s_8": 2388.06,
            "s_9": 9046.19,
            "s_11": 47.47,
            "s_12": 521.66,
            "s_13": 2388.02,
            "s_14": 8138.62,
            "s_15": 8.4195,
            "s_17": 392.0,
            "s_20": 39.06,
            "s_21": 23.4190,
        },
    )

    st.markdown("**Iniezione Staratura / Degrado Sensori (Drift Simulator)**")
    degradation_pct = st.slider(
        "Shift artificiale su temperature/pressioni critiche (s_4, s_11, s_14) [%]",
        min_value=-5.0,
        max_value=8.0,
        value=0.0,
        step=0.5,
    )

    factor = 1.0 + (degradation_pct / 100.0)
    payload = {"unit_id": unit_id, **default_sample}
    for crit_sensor in ["s_4", "s_11", "s_14"]:
        payload[crit_sensor] = round(float(payload[crit_sensor]) * factor, 4)

    with st.expander("Ispeziona payload JSON inviato all'API"):
        st.json(payload)

    c_single, c_batch = st.columns(2)
    with c_single:
        if st.button("Esegui Predizione Singola (POST /predict)", type="primary"):
            res = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            if res.ok:
                data = res.json()
                c1, c2, c3 = st.columns(3)
                c1.metric("Predicted RUL (Champion v1)", f"{data['predicted_rul']} cicli")
                c2.metric("Latenza Champion", f"{data['latency_ms']} ms")
                c3.metric("Shadow Challenger", "OK" if data["shadow_executed"] else "Errore")
            else:
                st.error(f"Errore {res.status_code}: {res.text}")

    with c_batch:
        if st.button("Invia Batch Flotta (25 motori distinti)"):
            samples_res = requests.get(f"{API_URL}/samples", params={"n": 25}, timeout=10)
            if samples_res.ok:
                samples = samples_res.json()["samples"]
                ruls = []
                for idx, s in enumerate(samples):
                    batch_payload = {"unit_id": f"fleet-unit-{idx + 1:02d}", **s}
                    for crit_sensor in ["s_4", "s_11", "s_14"]:
                        batch_payload[crit_sensor] = round(float(batch_payload[crit_sensor]) * factor, 4)
                    r = requests.post(f"{API_URL}/predict", json=batch_payload, timeout=10)
                    if r.ok:
                        ruls.append(r.json()["predicted_rul"])
                st.success(f"Inviate {len(ruls)} predizioni (shift {degradation_pct:+.1f}%). RUL medio: {sum(ruls) / len(ruls):.1f} cicli.")
            else:
                st.error(f"Errore /samples: {samples_res.text}")

with tab_drift:
    st.subheader("Monitoraggio Data & Prediction Drift")
    window = st.slider("Finestra mobile (ultime N predizioni su Postgres)", 5, 500, 25, step=5)
    if st.button("Calcola Report Evidently AI"):
        res = requests.get(f"{API_URL}/monitor/drift", params={"window_size": window}, timeout=20)
        if res.ok:
            report = res.json()
            if report["status"] != "ok":
                st.warning(report.get("message", "Dati insufficienti"))
            else:
                m1, m2, m3 = st.columns(3)
                m1.metric("Dataset Drift Rilevato", "ALLARME" if report["dataset_drift_detected"] else "OK")
                m2.metric("Quota Feature in Drift", f"{report['drift_share'] * 100:.1f}%")
                m3.metric("Prediction Drift", "ALLARME" if report["prediction_drift_detected"] else "OK")
                st.write("**Sensori fuori distribuzione:**", report["drifted_features"] or "Nessuno")
                st.json(report)
        else:
            st.error(f"Errore API: {res.text}")

with tab_shadow:
    st.subheader("Confronto Produzione: Champion v1 vs Challenger v2")
    if st.button("Aggiorna Metriche Shadow"):
        res = requests.get(f"{API_URL}/shadow/summary", timeout=10)
        if res.ok:
            s = res.json()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Totale Richieste", s["total_predictions"])
            c2.metric("RUL Medio Champion", f"{s['avg_champion_rul']} cicli")
            c3.metric("RUL Medio Challenger", f"{s['avg_challenger_rul']} cicli")
            c4.metric("Delta Assoluto Medio", f"{s['mean_abs_delta_rul']} cicli")
            st.write(f"**Latenza Media:** Champion {s['avg_champion_latency_ms']} ms | Challenger {s['avg_challenger_latency_ms']} ms")
        else:
            st.warning(res.json().get("detail", "Nessun dato disponibile"))
