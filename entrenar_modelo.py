# entrenar_modelo.py
# Entrena y guarda el modelo Random Forest para la app Streamlit.
# Coloca el archivo Credito.xlsx en esta misma carpeta antes de ejecutar.

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix


RANDOM_STATE = 120

TARGET = "Credito"

CATEGORICAL_COLS = [
    "Sexo", "Casado", "Educacion", "Prioridad",
    "Historial", "Ubicacion", "Independiente"
]

NUMERIC_COLS = [
    "Hijos", "Tarjetas", "Edad", "Deuda", "Saldo",
    "CrediScore", "Años_empleo", "Ingresos"
]

FEATURES = CATEGORICAL_COLS + NUMERIC_COLS


def transformar_numericas(X):
    """
    Aplica las mismas transformaciones usadas en el notebook.
    Recibe un arreglo/DataFrame con columnas:
    Hijos, Tarjetas, Edad, Deuda, Saldo, CrediScore, Años_empleo, Ingresos
    """
    X = pd.DataFrame(X, columns=NUMERIC_COLS).copy()

    X["Edad"] = np.sqrt(X["Edad"])
    X["Deuda"] = np.sqrt(X["Deuda"] + 1)
    X["Saldo"] = np.log(X["Saldo"] + 1)
    X["CrediScore"] = np.log(X["CrediScore"] + 2)

    # Evita log(0) o valores negativos en caso de datos nuevos
    X["Años_empleo"] = np.log(np.maximum(X["Años_empleo"], 0.0001))
    X["Ingresos"] = np.log(np.maximum(X["Ingresos"], 0.0001))

    return X


def cargar_y_preparar_datos(ruta_excel="Credito.xlsx"):
    df = pd.read_excel(ruta_excel, sheet_name="Credito")

    # El notebook elimina la primera columna, que corresponde al ID.
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    else:
        df = df.iloc[:, 1:]

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    return X[FEATURES], y


def main():
    X, y = cargar_y_preparar_datos("Credito.xlsx")

    preprocesador = ColumnTransformer(
        transformers=[
            ("cat", SimpleImputer(strategy="most_frequent"), CATEGORICAL_COLS),
            ("num", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="mean")),
                ("transformaciones", FunctionTransformer(transformar_numericas, validate=False))
            ]), NUMERIC_COLS)
        ],
        remainder="drop"
    )

    rf = RandomForestClassifier(
        n_jobs=-1,
        oob_score=True,
        random_state=25
    )

    param_grid = {
        "modelo__n_estimators": [100, 300],
        "modelo__max_features": ["sqrt", "log2"]
    }

    pipeline = Pipeline(steps=[
        ("preprocesador", preprocesador),
        ("modelo", rf)
    ])

    grid = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=10,
        scoring="accuracy",
        n_jobs=-1
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    grid.fit(X_train, y_train)

    mejor_modelo = grid.best_estimator_

    y_pred = mejor_modelo.predict(X_test)
    y_prob = mejor_modelo.predict_proba(X_test)[:, 1]

    metricas = {
        "best_params": grid.best_params_,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "auc": float(roc_auc_score(y_test, y_prob)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "features": FEATURES,
        "categorical_cols": CATEGORICAL_COLS,
        "numeric_cols": NUMERIC_COLS
    }

    joblib.dump(mejor_modelo, "modelo_random_forest_credito.pkl")
    joblib.dump(metricas, "metricas_modelo.pkl")

    print("Modelo guardado como: modelo_random_forest_credito.pkl")
    print("Métricas guardadas como: metricas_modelo.pkl")
    print(metricas)


if __name__ == "__main__":
    main()