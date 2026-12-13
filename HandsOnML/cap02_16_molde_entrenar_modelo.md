# Molde: receta base para entrenar cualquier modelo (sklearn)

> Cierre del capítulo 2. Es la **receta base** que se repite en cualquier problema tabular.
> Como un pastel de tres leches: la receta es la misma; los pisos y la decoración (caramelo, cerezas) cambian según el pedido.
> En las tablas, lo que dice *"en este caso"* es la decoración del proyecto housing.

---

## 1. Los bloques, en orden

| Bloque | Qué se pone |
|---|---|
| 1. Datos | Cargar el dataset |
| 2. Explorar | Ver tipos de columna, faltantes, outliers, colas largas, rangos y correlaciones. **De aquí sale qué transformadores necesitas en el bloque 5** |
| 3. Split | Apartar el test set **antes de tocar nada**. Estratificado si una variable importante está desbalanceada (en este caso: `income_cat`) |
| 4. X / y | Separar features (X) y etiqueta (y) del train |
| 5. Transformadores (piezas sueltas) | Uno por problema que viste en el bloque 2 (ver tabla de la sección 2) |
| 6. 🧱 Pipeline por tipo de columna | **Junta las piezas del 5** en orden para cada grupo de columnas (en este caso: numéricas = imputer → log → escalador) |
| 7. 🧱 Preprocessing | **Junta los pipelines del 6** en un `ColumnTransformer`, cada uno con sus columnas |
| 8. Modelo | Elegir algoritmo. Probar 2 o 3 con validación cruzada y quedarte con el que prometa (en este caso: `RandomForestRegressor`) |
| 9. 🧱 Pipeline completo | **Junta 7 + 8**: preprocessing + modelo en un solo `Pipeline` |
| 10. 🧱 Búsqueda de hiperparámetros | **Mete el 9** dentro de Grid / Random / Halving con CV (en este caso: `HalvingRandomSearchCV`) |
| 11. Fit | Un solo `.fit(X, y)` sobre el 10 entrena **todo**: los transformadores aprenden sus números (medianas, medias, centros) y el modelo se entrena, para cada combinación |
| 12. Mejor modelo | `best_estimator_`. Analizar errores e importancias. Si algo falla, regresar a 5–10 **sin usar el test** |
| 13. Evaluar | Test set, **una sola vez**, + intervalo de confianza |
| 14. Guardar | `joblib.dump(modelo, ruta)` |

---

## 2. Bloque 5: qué transformador usar según lo que viste al explorar

| Lo que viste en el bloque 2 | Transformador | Ejemplo sklearn |
|---|---|---|
| Faltan valores | Imputar | `SimpleImputer(strategy="median")` |
| Columna con cola larga | Transformar | `FunctionTransformer(np.log)` |
| Columnas en rangos muy distintos | Escalar | `StandardScaler()` |
| Columna de texto / categorías | Codificar | `OneHotEncoder(handle_unknown="ignore")` |
| Combinar columnas (proporciones) | Función propia | `FunctionTransformer(column_ratio)` |
| Algo que sklearn no trae | Clase propia | (en este caso: `ClusterSimilarity`) |

> **Fit (solo train):** el transformador aprende sus números (medianas, medias, desviaciones, centros).
> **Transform:** aplica **esos mismos números** a cualquier dato nuevo (test o producción), sin volver a aprender.

---

## 3. Cómo se arman los bloques (de chico a grande)

| Capa | Contiene | Objeto |
|---|---|---|
| Pieza | Un solo paso (imputar, escalar…) | `SimpleImputer`, `StandardScaler`… |
| Pipeline por columnas | Varias piezas en orden | `make_pipeline(pieza1, pieza2, …)` |
| Preprocessing | Varios pipelines, cada uno con sus columnas | `ColumnTransformer([...])` |
| Pipeline completo | Preprocessing + modelo | `Pipeline([("preprocessing", …), ("modelo", …)])` |
| Búsqueda | Pipeline completo + hiperparámetros a probar + CV | `GridSearchCV` / `RandomizedSearchCV` / `HalvingRandomSearchCV` |
| Modelo final | El mejor pipeline completo, ya entrenado | `busqueda.best_estimator_` |

Por eso un solo `.fit()` basta: la búsqueda le pasa los datos al pipeline completo, el pipeline al preprocessing, el preprocessing a cada pieza y, al final, al modelo.

**Por qué todo va dentro del pipeline:** en cada fold de la validación cruzada, los transformadores aprenden **solo** de la parte de entrenamiento de ese fold. Si escalas o imputas **antes** del split, se te cuela información del test (*data leakage*) y tu error sale engañosamente bueno.

---

## 4. Esqueleto de código (el molde vacío)

```python
# 1. Imports
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import root_mean_squared_error
from sklearn.ensemble import RandomForestRegressor   # ← cambia según el problema

# (código propio: funciones y clases, si hacen falta)

# 1. Datos
df = pd.read_csv("ruta/datos.csv")

# 3. Split (antes de tocar nada)
train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

# 4. X / y
X = train_set.drop("ETIQUETA", axis=1)
y = train_set["ETIQUETA"].copy()

# 5-6. Pipelines por tipo de columna
num_pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
cat_pipeline = make_pipeline(SimpleImputer(strategy="most_frequent"),
                             OneHotEncoder(handle_unknown="ignore"))

# 7. Preprocessing
preprocessing = ColumnTransformer([
    ("num", num_pipeline, make_column_selector(dtype_include=np.number)),
    ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
])

# 8-9. Pipeline completo
full_pipeline = Pipeline([
    ("preprocessing", preprocessing),
    ("modelo", RandomForestRegressor(random_state=42)),
])

# 10. Búsqueda (los nombres de los parámetros: "paso__parámetro")
param_distribs = {"modelo__max_features": [2, 4, 6, 8]}
search = RandomizedSearchCV(full_pipeline, param_distribs, n_iter=4, cv=3,
                            scoring="neg_root_mean_squared_error", random_state=42)

# 11. Fit (entrena todo)
search.fit(X, y)

# 12. Mejor modelo
final_model = search.best_estimator_

# 13. Evaluar en test (una sola vez)
X_test = test_set.drop("ETIQUETA", axis=1)
y_test = test_set["ETIQUETA"].copy()
print(root_mean_squared_error(y_test, final_model.predict(X_test)))

# 14. Guardar
joblib.dump(final_model, Path(__file__).parent / "modelo_v1.pkl")
```

---

## 5. Qué cambia según el pedido (la decoración)

| Si el problema… | Cambia |
|---|---|
| Es de clasificación (categorías) en vez de regresión (número) | El modelo (`RandomForestClassifier`…) y la métrica (accuracy, F1…). Lo veo en el cap. 3 |
| Tiene una variable importante desbalanceada | Split estratificado |
| Necesita combinar columnas o algo que sklearn no trae | Funciones o clases propias en el bloque 5 (y van también en el script de carga) |
| Tiene muchas features inútiles | Agregar selección de features (ej. `SelectFromModel`) dentro del pipeline |
| Tarda mucho la búsqueda | `HalvingRandomSearchCV`, o practicar con menos filas (`.iloc[:N]`) |
| Tiene varios grupos de columnas con tratamientos distintos | Más pipelines dentro del `ColumnTransformer` (los "pisos" del pastel) |

**Lo que nunca cambia:** apartar el test primero, todo el preprocesamiento dentro del pipeline, fit solo con el train, evaluar en el test una sola vez y guardar el pipeline completo.
