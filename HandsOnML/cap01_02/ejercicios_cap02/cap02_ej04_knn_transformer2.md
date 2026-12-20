# Ejercicio 4 (cap. 2): transformador con KNN dentro de `preprocessing`

**Script:** `cap02_ej04_knn_transformer2.py` (versión del libro; el intento 1 está en `cap02_ej04_knn_transformer.py`).

## 1. Qué quedó

| Pieza | Líneas | Qué hace |
|---|---|---|
| `KNeighborsRegressorPrice` | 78–92 | Transformador propio: `fit(X, y)` entrena un `KNeighborsRegressor` con lat/lon → precio, y `transform(X)` regresa `predict(X)` como **1 columna**. |
| `knn_trans_pipeline` | 120–121 | `make_pipeline(knn_transformer, StandardScaler())`: escala la feature nueva (sale en dólares). |
| Tupla `"knn"` | 130 | Se conecta al `ColumnTransformer` con `["latitude", "longitude"]`, igual que `"geo"`. |
| Búsqueda | 136–152 | SVR + `RandomizedSearchCV` (`n_iter=50`, `cv=3`, `random_state=42`) con 1,000 filas (a propósito, por tiempo). |

**Resultado:** RMSE = `__________` (completar). Para comparar contra el ej. 2 hay que usar las mismas filas.

## 2. Por qué una clase propia

En medio de un pipeline, cada paso necesita `fit()` y `transform()`. `KNeighborsRegressor` es un **modelo** (`fit` + `predict`), así que no puede ir como paso intermedio. La clase es un **adaptador**: por fuera tiene `transform`, y por dentro llama a `predict`.

Regla para decidir:
1. Ya existe un transformador en scikit-learn → úsalo directo.
2. Es una cuenta fija que no aprende → `FunctionTransformer`.
3. Tiene que aprender de los datos y no existe → **clase propia**.

## 3. Mis errores (fails) y la corrección

| Error | Por qué falla | Corrección |
|---|---|---|
| `KNeighborsTransformer` | Regresa **distancias** a los vecinos y no usa los precios. | Clase propia con `KNeighborsRegressor`. |
| Meter `housing_labels` en el `ColumnTransformer` | El `ColumnTransformer` solo ve `X`, y `y` ya no está en `housing`. | `y` entra solo por `fit(X, y)`. |
| `ClusterSimilarity(KNeighborsRegressor(...))` | "Gemelo" = **misma estructura**, no la misma clase. | Clase nueva. |
| `make_pipeline([( ... ), ( ... )])` | Esa es la sintaxis de `Pipeline`. | `make_pipeline(paso1, paso2)` |
| Clase llamada `KNeighborsRegressor` | Tapa la clase de scikit-learn. | Nombre propio: `KNeighborsRegressorPrice`. |
| `KMeans(...)` dentro del `fit` | Copiado de `ClusterSimilarity` sin adaptar. | `KNeighborsRegressor(...)` |
| `fit(self, X, y=housing_labels)` | Cada fold de la CV trae su propio `y`. | `fit(self, X, y)` |
| `self.knn_.n_neighbors(X)` / `fit_predict` | `n_neighbors` es un **dato**. En `transform` el modelo ya está entrenado. | `self.knn_.predict(X)` |
| `range(self.n_neighbors)` en los nombres | Da 5 nombres para 1 columna. | `["knn_price"]` |
| `KNeighborsRegressor(..., mode="distance")` | `mode` es de `KNeighborsTransformer`. | `weights=...` |
| `weights="uniform"` fijo dentro del `fit` | El hiperparámetro queda decorativo y GridSearch no lo puede mover. | `weights=self.weights` y el valor en la instancia. |
| Sin escalar `knn_price` | Está en cientos de miles, aplasta a las otras features y hace lento al SVR. | `make_pipeline(knn, StandardScaler())` |
| `weights="distance"` | **Fuga de datos**: cada distrito es su propio vecino a distancia 0, así que la feature = precio real. | `weights="uniform"` |

## 4. Evaluación (2026-12-19): **7.5 / 10**

| Área | Nota |
|---|---|
| Arquitectura | 9 |
| Preguntas | 9 |
| Código | 7 |
| Autonomía | 6 |

**Debilidades a trabajar**
1. **Atributo vs. método:** sin paréntesis = dato (`n_neighbors`, `knn_`); con paréntesis = acción (`fit()`, `predict()`, `transform()`). ← prioridad
2. **Copiar y pegar sin adaptar:** revisar línea por línea qué cambia.
3. **Cómo viaja `y`:** solo por `fit(X, y)`, y el pipeline lo reparte.
4. **Buscar clases por nombre:** antes de usar una, leer qué **regresa**.

**Bien:** intento 1 hecho solo, la idea de separar el transformador, preguntas de "por qué" y correcciones aplicadas rápido.

## 5. Pendientes de limpieza
- Imports sin uso: `KNeighborsClassifier`, `KNeighborsTransformer`, `Ridge`, `LinearSVR`, `HalvingRandomSearchCV`, `GridSearchCV`, `randint`, `RandomForestRegressor`, `root_mean_squared_error`, `cross_val_score`. Además, `RandomizedSearchCV` está importado dos veces.
- Renombrar `param_grid` → `param_distribs` y `grid_search` → `rnd_search`.
