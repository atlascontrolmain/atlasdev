# Cap. 2: Pipelines de transformación: `Pipeline` y `make_pipeline`

**Libro:** Hands-On Machine Learning (Géron), capítulo 2, desde la pág. 136, dataset de vivienda de California
**Fecha:** 28 de noviembre de 2026
**Script:** `HandsOnML/cap02_09_pipelines_transformacion.py`

> **Idea central:** un `Pipeline` es una línea de ensamblaje. Encadena los pasos de preparación en orden y los recuerda, para aplicarlos igual a datos nuevos (test set o predicción).

---

## 1. Cómo se arma

```python
num_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("standardize", StandardScaler()),
])
housing_num_prepared = num_pipeline.fit_transform(housing_num)
```

- Es una lista de tuplas `(nombre, estimador)`.
- **Nombres:** los que quieras, pero únicos y sin `__`. El `__` se usa después para llegar a un ajuste de un paso: `impute__strategy`.
- **Todos menos el último deben ser transformadores** (tener `fit_transform`), porque le pasan sus datos al siguiente. El último puede ser cualquier cosa, incluso un modelo.
- El pipeline **copia los métodos del último paso**: si termina en `StandardScaler`, tiene `transform`; si termina en un modelo, tiene `predict`.
- Es un **esqueleto adaptable**: tú eliges los pasos y sus ajustes (`"mean"`, `"median"`, `"most_frequent"`, `"constant"`). Aquí se usa la mediana porque los datos de vivienda tienen valores extremos.

## 2. Los 2 momentos

| Momento | Llamada | Qué pasa |
|---|---|---|
| **Entrenar** (una vez, con train) | `pipeline.fit(X)` | `fit_transform` en cada paso, solo `fit` en el último |
| **Usar** (datos nuevos) | `pipeline.transform(X)` o `.predict(X)` | cada paso solo hace `transform`, sin volver a aprender |

Primero `fit`, luego `predict`. No es "transform, fit, predict".

## 3. Pasos grandes y micropasos

`fit` y `transform` son **micropasos dentro de cada paso grande**. Todos siguen el mismo molde: crear el objeto → `fit` (aprende) → `transform` (aplica).

| Paso grande | Ejemplo | Qué aprende en `fit` | Qué hace `transform` |
|---|---|---|---|
| Limpieza | `SimpleImputer` | la mediana de cada columna | rellena los NaN |
| Preprocesamiento | `StandardScaler` | media y desviación de cada columna | escala |
| Feature engineering | `ClusterSimilarity` | **dónde están** los centros | crea 10 columnas de cercanía |

- `transform` no siempre es feature engineering. Lo es cuando **crea información nueva**.
- **El orden no es fijo.** Imputar suele ir primero (otros pasos fallan con NaN). Escalar muchas veces va al final, para que las columnas nuevas también queden escaladas.

## 4. Qué sustituyó el pipeline en mi código

| Antes (a mano) | Ahora |
|---|---|
| `imputer = SimpleImputer(...)`, `imputer.fit(...)`, `imputer.transform(...)` | lo hace el paso `"impute"` |
| `imputer.statistics_`, `housing_num.median().values` | ya no hacen falta: solo eran para revisar |
| `housing_num = housing.select_dtypes(...)` | **se queda**: al pipeline hay que darle solo las columnas numéricas |
| — | **nuevo:** el pipeline además escala |

## 5. `Pipeline` vs. `make_pipeline`

Crean **el mismo pipeline**. La única diferencia es quién pone los nombres.

| | Nombres | Cómo cambias un ajuste |
|---|---|---|
| `Pipeline([...])` | los eliges tú: `"impute"`, `"standardize"` | `impute__strategy` |
| `make_pipeline(...)` | automáticos, con el nombre de la clase en minúsculas: `"simpleimputer"`, `"standardscaler"` | `simpleimputer__strategy` |

- Si repites una clase, le agrega número: `"standardscaler-1"`, `"standardscaler-2"`.
- **`make_pipeline`**: rápido, cuando no te importan los nombres.
- **`Pipeline`**: cuando vas a referirte a los pasos por nombre (ajuste de hiperparámetros).
- Para ver los nombres: `print(num_pipeline.named_steps)`.

## 6. De vuelta a DataFrame

```python
df_housing_num_prepared = pd.DataFrame(
    housing_num_prepared, columns=num_pipeline.get_feature_names_out(),
    index=housing_num.index)
```

- **No son columnas nuevas:** son las mismas, con su nombre de vuelta. El pipeline devuelve un array de NumPy (puros números, sin nombres ni índice).
- Es **para leerlo yo**, no para el modelo: sklearn trabaja bien con el array.
- Atajo: `num_pipeline.set_output(transform="pandas")` hace que devuelva el DataFrame directo.

## 7. Lo que me puedo saltar

- **`set_config(display="diagram")`:** dibuja el pipeline como cajitas, pero solo en Jupyter. En un `.py` uso `print(num_pipeline)`.
- **`monkey_patch_get_signature_names_out()`:** parche para sklearn 1.0, donde `SimpleImputer` y `FunctionTransformer` no tenían `get_feature_names_out()`. Con una versión nueva no hace nada, porque cada parte empieza con `if not hasattr(...)`.

## 8. Lo que más confundió

### El `fit` de KMeans encuentra los clusters; no entrena con ellos

- **Entra:** latitud y longitud, con el precio solo como peso.
- **Aprende:** dónde quedan los 10 centros. Nada sobre precios; no predice.
- El modelo que predice el precio viene **después** y recibe las columnas de cercanía como entrada.

### `centros = cluster_simil.kmeans_.cluster_centers_` no es esencial

El ajuste ya ocurrió en `fit_transform`. Esa línea solo **lee** los centros guardados para graficarlos. Lo que sí se almacena y se reutiliza son los centros dentro de `kmeans_`: `transform` los usa con datos nuevos sin volver a buscarlos.

---

**Siguiente parte:** `ColumnTransformer` (preparar columnas numéricas y categóricas en un solo paso).
