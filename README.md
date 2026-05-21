# App Streamlit - Predicción de Crédito con Random Forest

## Archivos incluidos

- `entrenar_modelo.py`: entrena y guarda el modelo Random Forest.
- `app.py`: aplicación Streamlit.
- `requirements.txt`: librerías necesarias.

## Pasos para ejecutar

1. Coloca el archivo `Credito.xlsx` en esta misma carpeta.
2. Instala dependencias:

```bash
pip install -r requirements.txt
```

3. Entrena el modelo:

```bash
python entrenar_modelo.py
```

4. Ejecuta la app:

```bash
streamlit run app.py
```

## Nota

La aplicación mantiene la lógica del notebook:
- variable objetivo: `Credito`
- modelo ganador: Random Forest
- imputación de faltantes
- transformaciones logarítmicas y raíz cuadrada en variables numéricas