# Ejercicio 4 (cap. 2): KNN (intento 1, KNN como modelo)

> Este script **no** resuelve todavía el ejercicio 4. Es mi primer intento armado sin ayuda: usa el KNN como **modelo final**, cuando el ejercicio pide usarlo como **transformador** dentro de `preprocessing`. Ver la sección 4.

## 1. Pipeline

```python
full_pipeline = Pipeline([
    ("preprocessing", preprocessing),      # transformador (ColumnTransformer)
    ("knn", KNeighborsRegressor()),        # estimador final (regresor)
])
```

- El preprocesamiento es el mismo de ejercicios anteriores (24 features escaladas). Lo único nuevo es el **estimador final**: `KNeighborsRegressor` en lugar de `SVR`.
- El KNN predice el precio de un distrito promediando el precio de sus *k* vecinos más cercanos en el espacio de las 24 features. Como se basa en distancias, necesita features escaladas, igual que el SVR.

## 2. Hiperparámetros buscados

| Hiperparámetro | Valores | Qué controla |
|---|---|---|
| `knn__n_neighbors` | 3, 5, 7, 11, 15 | Número de vecinos *k*. Con *k* bajo el modelo es más flexible y hay riesgo de sobreajuste. Con *k* alto la predicción es más suave y hay riesgo de subajuste. |
| `knn__weights` | `uniform`, `distance` | `uniform`: todos los vecinos pesan igual. `distance`: los vecinos más cercanos pesan más. |
| `knn__p` | 1, 2 | Métrica de distancia: `p=1` Manhattan, `p=2` Euclidiana. |

Combinaciones: 5 × 2 × 2 = **20**. Son valores tipo **conteo** (k) y **categorías** (weights, p), por eso van en listas y con Grid.

## 3. Validación cruzada con GridSearchCV

```python
GridSearchCV(estimator=full_pipeline, param_grid=param_grid, cv=5,
             scoring="neg_root_mean_squared_error", n_jobs=-1, verbose=1)
grid_search.fit(housing.iloc[:2000], housing_labels.iloc[:2000])
```

- 20 combinaciones × `cv=5` = **100 entrenamientos**, más 1 reentrenamiento final del ganador (`refit`).
- `GridSearchCV` **no acepta `random_state`**: la búsqueda no sortea nada (eso solo aplica a `RandomizedSearchCV`).
- Con 2,000 filas el resultado **no se puede comparar** con los ejercicios 1–2 (5,000 filas).

**Resultado:** `best_params_` = `__________`, RMSE = `__________` (completar)

## 4. Lo que en realidad pide el ejercicio 4

Crear un **transformador personalizado** con un KNN **dentro**, y meterlo en `preprocessing`. El KNN no predice el resultado final: genera **una feature nueva** (el precio estimado según los vecinos geográficos). Esa feature se suma a las demás y el modelo final sigue siendo otro (p. ej. el SVR del ej. 2).

Pasos:
1. Clase con `BaseEstimator` + `TransformerMixin` (misma estructura que `ClusterSimilarity`).
2. `fit(X, y)`: crea y entrena el `KNeighborsRegressor` con `X` = lat/lon e `y` = precios. Aquí `y` **sí se usa**.
3. `transform(X)`: regresa las predicciones del KNN como **una columna 2D**.
4. `get_feature_names_out()`: nombre de la feature nueva.
5. Agregarla al `ColumnTransformer` como una tupla más, con `["latitude", "longitude"]`.
6. Pipeline: `preprocessing` + `SVR` (con los valores del ej. 2) → `cross_val_score` con 5,000 filas → comparar contra el RMSE del ej. 2.

## 5. Nombres técnicos (dudas)

| En mi código | Nombre técnico | Qué hace su `fit` |
|---|---|---|
| `preprocessing` | **Transformador** compuesto (`ColumnTransformer`) | Aprende medianas, medias/desviaciones, centros de KMeans y categorías. |
| `housing_prepared = preprocessing.fit_transform(housing)` | `fit_transform` del transformador | Aprende (`fit`) y convierte (`transform`) en un paso. Devuelve los **datos preparados** (16,512 × 24). |
| `KNeighborsRegressor()` / `SVR()` | **Estimador** final (predictor / regresor) | Aprende a predecir el precio. |
| `full_pipeline` | **Pipeline** (estimador compuesto) | Ejecuta en orden el `fit_transform` de los transformadores y el `fit` del estimador final. |
| `grid_search.fit(...)` | `fit` del **meta-estimador** de búsqueda | Entrena el pipeline completo para cada combinación × fold y reentrena el ganador. |

**¿`cat_pipeline` es un transformador o un imputador?** Es un **pipeline de dos transformadores**, y en conjunto también es un transformador:
- `SimpleImputer` = **imputador** (un tipo de transformador): rellena valores faltantes.
- `OneHotEncoder` = **codificador** (otro tipo de transformador): convierte categorías en columnas 0/1.

Todo imputador, codificador o escalador es un transformador, porque tiene `fit` y `transform`.
