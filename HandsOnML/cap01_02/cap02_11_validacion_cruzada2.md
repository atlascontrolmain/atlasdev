# Cap. 2: Random Forest con validación cruzada

**Libro:** Hands-On Machine Learning (Géron), capítulo 2, dataset de vivienda de California
**Fecha:** 9 de diciembre de 2026
**Script:** `HandsOnML/cap02_11_validacion_cruzada2.py`

> **Idea central:** se cambia el árbol por un **Random Forest** (muchos árboles promediados). Con validación cruzada baja a **~47k**, mucho mejor que el árbol (~67k). Pero en train da **~17k**, así que todavía sobreajusta.
>
> ⚠️ Este script es **demostrativo**: trae todo junto (bosque + Grid Search) y tarda muchísimo. Para correr solo el Grid Search usa `cap02_11_validacion_cruzada3.py`.

---

## 1. Mapa del script

| Líneas | Qué hay | ¿Nuevo? |
|---|---|---|
| 1–30 | imports | Líneas 29 (`RandomForestRegressor`) y 30 (`GridSearchCV`) |
| 32–108 | datos, split, `ClusterSimilarity`, pipelines, `preprocessing` | No (igual que el script 1) |
| **110–117** | **Random Forest + validación cruzada** | **Sí ← este README** |
| **119–121** | **RMSE del bosque en train** | **Sí ← este README** |
| 123–150 | Grid Search | Sí → ver README de `..._validacion_cruzada3` |

## 2. Crear y entrenar el bosque

```python
111  forest_reg = make_pipeline(preprocessing,
112                             RandomForestRegressor(random_state=42))
113  forest_reg.fit(housing, housing_labels)
```

- **Misma receta que el árbol**, solo cambia el último paso: `DecisionTreeRegressor` → `RandomForestRegressor`.
- **Qué es un Random Forest:** 100 árboles (default). Cada uno se entrena con una muestra al azar de los distritos, así que todos salen algo distintos. La predicción es el **promedio** de los 100.
- En regresión, por default cada árbol considera **todas** las columnas en cada división. Con `max_features` menor (lo que prueba el Grid Search) cada división ve solo algunas, y los árboles salen todavía más distintos.
- **Por qué funciona mejor:** cada árbol solo memoriza cosas distintas; al promediar, esos errores se cancelan en parte.
- `random_state=42`: para que el azar salga igual cada vez que corres.
- La línea 113 **no la usa** la validación cruzada (que hace sus propias copias). Sirve para la línea 119.

## 3. Validación cruzada del bosque

```python
115  forest_rmses = -cross_val_score(forest_reg, housing, housing_labels,
116                                  scoring="neg_root_mean_squared_error", cv=10, n_jobs=-1)
117  print(pd.Series(forest_rmses).describe())
```

- Igual que con el árbol (ver README del script 1): 10 vueltas, 10 RMSE, `describe()` los resume.
- **Nuevo: `n_jobs=-1`** = usar **todos los núcleos** del CPU. Las 10 vueltas corren en paralelo en vez de una tras otra.
- Costo: 10 vueltas × 100 árboles = **1,000 árboles**. Por eso tardó ~6 min.

**Resultado (libro, aprox.; anota los tuyos):** `mean` ≈ **47,000**, `std` ≈ 1,000.

## 4. RMSE del bosque en train

```python
119  housing_predictions = forest_reg.predict(housing)
120  forest_rmses = root_mean_squared_error(housing_labels, housing_predictions)
121  print(forest_rmses)
```

- Usa el bosque entrenado en la línea 113 y lo mide **con el mismo train**.
- **Resultado (libro):** ≈ **17,474**.
- ⚠️ **Detalle en tu código:** la línea 120 **sobrescribe** `forest_rmses`. Antes era el arreglo de 10 RMSE (línea 115); ahora es un solo número. Funciona porque ya imprimiste el resumen en la 117, pero mejor usa otro nombre:
  ```python
  forest_rmse = root_mean_squared_error(housing_labels, housing_predictions)
  print(forest_rmse)
  ```
  Convención: `forest_rmses` (plural) = los 10 de la validación cruzada; `forest_rmse` (singular) = el de train.

## 5. Cómo se lee: comparación de los 3 modelos

| Modelo | RMSE en train | RMSE validación cruzada (`mean`) |
|---|---|---|
| Lineal | ~68k | ~69k |
| Árbol | 0 | ~66.9k (tu salida) |
| **Random Forest** | **~17.5k** | **~47k** ← el mejor |

- El bosque es el mejor con datos nuevos (47k).
- Pero **17k en train vs 47k en validación = brecha grande = todavía hay overfitting.**
- **Qué se puede hacer** (según el libro): simplificar el modelo (regularizar), conseguir más datos, o **afinar hiperparámetros** → eso es el Grid Search (script 3).

## 6. `n_jobs`: dónde sí y dónde no

| Acepta `n_jobs` | No lo acepta |
|---|---|
| `cross_val_score`, `GridSearchCV`, `RandomizedSearchCV`, `RandomForestRegressor`, `ColumnTransformer` | `DecisionTreeRegressor`, `Pipeline`, `KMeans` (ya usa varios núcleos solo) |

- **Regla:** ponlo **solo en el nivel de afuera**. Si `cross_val_score` y `RandomForestRegressor` llevan los dos `-1`, compiten por los mismos núcleos y puede ir más lento.
- Para saber si algo lo acepta: busca `n_jobs` en su documentación o corre `help(Clase)`.

## Siguiente

`cap02_11_validacion_cruzada3.py`: Grid Search para afinar el bosque.
