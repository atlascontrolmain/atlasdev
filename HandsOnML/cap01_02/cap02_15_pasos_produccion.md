# Cap. 2: pasos esenciales para mandar un modelo a producción

> Guía rápida para cuando quieras poner en producción un modelo de sklearn (el de housing o cualquier otro).
> Basado en Géron, cap. 2: "Lanza, monitorea y mantén tu sistema" (fig. 2-20).

## Idea en una línea
Entrenas **una vez** → guardas el modelo en un archivo → el servidor lo **carga una sola vez al arrancar** → cada consulta solo llama a `predict()`.

---

## Checklist

### 1. Guardar el modelo entrenado
```python
import joblib
joblib.dump(final_model, "my_california_housing_model.pkl")
```
- [ ] Guarda el **pipeline completo** (preprocesamiento + modelo), no solo el RandomForest. Así el servidor recibe datos crudos y el pipeline los transforma solo.

### 2. Preparar el código del que depende el modelo
- [ ] Mueve tus clases y funciones personalizadas (`ClusterSimilarity`, `column_ratio`, `ratio_name`, etc.) a un archivo `.py` importable.
- [ ] Ese archivo debe importarse **antes** de `joblib.load()`. Si no, la carga falla.
- [ ] Usa la misma versión de scikit-learn al guardar y al cargar (anótala en `requirements.txt`).

### 3. Elegir cómo exponer el modelo

| Opción | Cómo funciona | Cuándo usarla |
|---|---|---|
| **A. Dentro de la app web** | La app carga el `.pkl` y llama a `predict()` directo | Prototipo, demo, un solo servidor |
| **B. Servicio aparte con REST API** (recomendada) | La app web manda los datos por HTTP a un servicio que solo hace predicciones | Actualizar el modelo sin tumbar la app, escalar aparte, usarlo desde varias apps |
| **C. Nube** (Vertex AI, etc.) | Subes el modelo y la nube te da el endpoint | Cuando no quieres administrar servidores |

Flujo de la opción B:
```
Usuario → botón "Estimar precio" → servidor web → app web → (REST API) → servicio del modelo → predict() → respuesta
```

### 4. Ejemplo mínimo de la opción B (FastAPI)
```python
# app.py
from fastapi import FastAPI
import joblib
import pandas as pd
from mis_transformadores import ClusterSimilarity, column_ratio, ratio_name  # paso 2

app = FastAPI()
model = joblib.load("my_california_housing_model.pkl")  # UNA vez, al arrancar

@app.post("/predict")
def predict(distrito: dict):
    X = pd.DataFrame([distrito])
    return {"precio_estimado": float(model.predict(X)[0])}
```
Correr: `pip install fastapi uvicorn` → `uvicorn app:app --reload` → probar en `http://127.0.0.1:8000/docs`.

- [ ] **Nunca** cargues el modelo dentro de la función `predict` (sería lentísimo: lo leería del disco en cada clic).

### 5. Monitorear (después de lanzar)
- [ ] Mide el rendimiento real del modelo (con datos nuevos o con señales indirectas, como ventas).
- [ ] Vigila la **calidad de los datos de entrada** (columnas vacías, valores raros, distribución distinta a la del entrenamiento).
- [ ] Pon alertas si el rendimiento cae. Los modelos se "pudren" porque el mundo cambia.

### 6. Mantener
- [ ] Reentrena cada cierto tiempo con datos frescos (idealmente con un script automático).
- [ ] Antes de reemplazar el modelo, evalúa el nuevo con el test set y compáralo con el actual.
- [ ] Guarda **versiones** de cada modelo y de cada dataset, para poder regresar al anterior (rollback) si el nuevo sale peor.

---

## Errores típicos
| Error | Arreglo |
|---|---|
| `AttributeError: Can't get attribute 'ClusterSimilarity'` al cargar | Importa tus clases antes de `joblib.load()` (paso 2) |
| El servidor responde lento | Estás cargando el modelo en cada consulta (paso 4) |
| Resultados raros tras actualizar librerías | Versión de sklearn distinta (paso 2) |
