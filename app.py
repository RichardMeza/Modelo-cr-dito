# app.py
# Aplicación Streamlit para predicción de aprobación de crédito con Random Forest.

import numpy as np
import pandas as pd
import streamlit as st
import joblib
from pathlib import Path


st.set_page_config(
    page_title="Predicción de Crédito - Random Forest",
    page_icon="💳",
    layout="wide"
)

MODEL_PATH = Path("modelo_random_forest_credito.pkl")
METRICS_PATH = Path("metricas_modelo.pkl")

CATEGORICAL_COLS = [
    "Sexo", "Casado", "Educacion", "Prioridad",
    "Historial", "Ubicacion", "Independiente"
]

NUMERIC_COLS = [
    "Hijos", "Tarjetas", "Edad", "Deuda", "Saldo",
    "CrediScore", "Años_empleo", "Ingresos"
]

FEATURES = CATEGORICAL_COLS + NUMERIC_COLS


@st.cache_resource
def cargar_modelo():
    modelo = joblib.load(MODEL_PATH)
    metricas = joblib.load(METRICS_PATH) if METRICS_PATH.exists() else None
    return modelo, metricas


def formulario_cliente():
    st.sidebar.header("Datos del solicitante")

    # Se mantienen códigos numéricos porque el notebook trabajó con variables ya codificadas.
    sexo = st.sidebar.selectbox("Sexo", [0, 1])
    casado = st.sidebar.selectbox("Casado", [0, 1])
    educacion = st.sidebar.selectbox("Educación", [0, 1])
    prioridad = st.sidebar.selectbox("Prioridad", [0, 1])
    historial = st.sidebar.selectbox("Historial crediticio", [0, 1])
    ubicacion = st.sidebar.selectbox("Ubicación", [0, 1, 2])
    independiente = st.sidebar.selectbox("Independiente", [0, 1])

    st.sidebar.divider()

    hijos = st.sidebar.number_input("Hijos", min_value=0.0, max_value=10.0, value=1.0, step=1.0)
    tarjetas = st.sidebar.number_input("Tarjetas", min_value=0.0, max_value=20.0, value=2.0, step=1.0)
    edad = st.sidebar.number_input("Edad", min_value=18.0, max_value=100.0, value=35.0, step=1.0)
    deuda = st.sidebar.number_input("Deuda", min_value=0.0, value=1000.0, step=100.0)
    saldo = st.sidebar.number_input("Saldo", min_value=0.0, value=2000.0, step=100.0)
    crediscore = st.sidebar.number_input("CrediScore", min_value=0.0, value=5.0, step=1.0)
    anios_empleo = st.sidebar.number_input("Años de empleo", min_value=0.01, max_value=60.0, value=5.0, step=0.5)
    ingresos = st.sidebar.number_input("Ingresos", min_value=1.0, value=2500.0, step=100.0)

    data = pd.DataFrame([{
        "Sexo": sexo,
        "Casado": casado,
        "Educacion": educacion,
        "Prioridad": prioridad,
        "Historial": historial,
        "Ubicacion": ubicacion,
        "Independiente": independiente,
        "Hijos": hijos,
        "Tarjetas": tarjetas,
        "Edad": edad,
        "Deuda": deuda,
        "Saldo": saldo,
        "CrediScore": crediscore,
        "Años_empleo": anios_empleo,
        "Ingresos": ingresos
    }])

    return data[FEATURES]


def mostrar_metricas(metricas):
    if not metricas:
        st.info("No se encontraron métricas guardadas.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metricas.get('accuracy', 0):.3f}")
    c2.metric("AUC", f"{metricas.get('auc', 0):.3f}")
    c3.metric("Precision", f"{metricas.get('precision', 0):.3f}")
    c4.metric("F1-score", f"{metricas.get('f1_score', 0):.3f}")

    with st.expander("Ver parámetros y matriz de confusión"):
        st.write("Mejores parámetros:", metricas.get("best_params", {}))
        if "confusion_matrix" in metricas:
            cm = pd.DataFrame(
                metricas["confusion_matrix"],
                index=["Real 0", "Real 1"],
                columns=["Predicho 0", "Predicho 1"]
            )
            st.dataframe(cm, use_container_width=True)


def main():
    st.title("Predicción de Crédito con Random Forest")
    st.write(
        "Aplicación basada en el modelo ganador del notebook. "
        "Permite ingresar las características de un solicitante y estimar si el crédito será aprobado."
    )

    if not MODEL_PATH.exists():
        st.error(
            "No se encontró el archivo modelo_random_forest_credito.pkl. "
            "Primero ejecuta entrenar_modelo.py en la misma carpeta donde está Credito.xlsx."
        )
        st.stop()

    modelo, metricas = cargar_modelo()

    tab1, tab2 = st.tabs(["Predicción individual", "Información del modelo"])

    with tab1:
        datos = formulario_cliente()

        col_a, col_b = st.columns([1, 1])

        with col_a:
            st.subheader("Datos ingresados")
            st.dataframe(datos, use_container_width=True)

        with col_b:
            st.subheader("Resultado")

            if st.button("Predecir crédito", type="primary"):
                pred = modelo.predict(datos)[0]
                prob = modelo.predict_proba(datos)[0]

                prob_no = prob[0]
                prob_si = prob[1]

                if pred == 1:
                    st.success("Resultado: Crédito aprobado")
                else:
                    st.error("Resultado: Crédito no aprobado")

                st.metric("Probabilidad de aprobación", f"{prob_si:.2%}")
                st.metric("Probabilidad de no aprobación", f"{prob_no:.2%}")

                st.progress(float(prob_si))

    with tab2:
        st.subheader("Desempeño del modelo Random Forest")
        mostrar_metricas(metricas)

        st.markdown(
            """
            El modelo utiliza las variables predictoras del archivo original, después de imputar valores faltantes
            y aplicar las transformaciones usadas en el notebook para variables como edad, deuda, saldo,
            CrediScore, años de empleo e ingresos.
            """
        )


if __name__ == "__main__":
    main()