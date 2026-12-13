# Cap. 2: Grid Search para afinar el Random Forest

**Libro:** Hands-On Machine Learning (Géron), capítulo 2, dataset de vivienda de California
**Fecha:** 9 de diciembre de 2026
**Script:** `HandsOnML/cap02_11_validacion_cruzada3.py`

> **Idea central:** en vez de adivinar hiperparámetros (como `n_clusters=10`), `GridSearchCV` prueba **todas las combinaciones** que le das, mide cada una con validación cruzada y se queda con la mejor. El ganador queda guardado, ya reentrenado, en `best_estimator_`.

---

## 1. Mapa del script

| Líneas | Qué hay | ¿Nuevo? |
|---|---|---|
| 1–108 | imports, datos, split, `ClusterSimilarity`, pipelines, `preprocessing` | No (igual que los scripts 1 y 2) |
| **111–114** | **pipeline con nombres** (`full_pipeline`) | **Sí** |
| **115–120** | **la cuadrícula** (`param_grid`) | **Sí** |
| **121–123** | **la búsqueda** (`GridSearchCV` + `fit`) | **Sí** |
| **124–125** | **ver al ganador** | **Sí** |
| **128–138** | **tabla de resultados** (`cv_res`) | **Sí** |

## 2. Pipeline con nombres (líneas 111–114)

```python
111  full_pipeline = Pipeline([
112      ("preprocessing", preprocessing),
113      ("random_forest", RandomForestRegressor(random_state=42)),
114  ])
```

- Es el mismo bosque del script 2, pero con `Pipeline` en lugar de `make_pipeline`.
- **¿Por qué?** Para **ponerle nombre** a cada paso: `"preprocessing"` y `"random_forest"`. Esos nombres se usan en el `param_grid`.
- (`make_pipeline` también pone nombres, pero automáticos y feos: `"columntransformer"`, `"randomforestregressor"`.)

## 3. La cuadrícula (líneas 115–120)

```python
115  param_grid = [
116      {'preprocessing__geo__n_clusters': [5, 8, 10],
117       'random_forest__max_features': [4, 6, 8]},
118      {'preprocessing__geo__n_clusters': [10, 15],
119       'random_forest__max_features': [6, 8, 10]},
120  ]
```

### Cómo se leen las claves (`__` = "entra a")

| Clave | Ruta | Llega a |
|---|---|---|
| `preprocessing__geo__n_clusters` | `full_pipeline` → paso `"preprocessing"` (línea 112) → transformador `"geo"` (línea 104) → parámetro `n_clusters` | `ClusterSimilarity(n_clusters=...)` (línea 91) |
| `random_forest__max_features` | `full_pipeline` → paso `"random_forest"` (línea 113) → parámetro `max_features` | `RandomForestRegressor(max_features=...)` |

- GridSearch **reemplaza** el valor original. El `n_clusters=10` de la línea 91 no es un límite; era solo una suposición.
- `n_clusters`: cuántas zonas geográficas busca KMeans.
- `max_features`: cuántas columnas (de 24) considera cada árbol al dividir. Menos = árboles más distintos = menos overfitting.

### Las cuentas

| Dict | `n_clusters` | `max_features` | Combinaciones |
|---|---|---|---|
| 1 (líneas 116–117) | 3 valores: 5, 8, 10 | 3 valores: 4, 6, 8 | 3 × 3 = **9** |
| 2 (líneas 118–119) | 2 valores: 10, 15 | 3 valores: 6, 8, 10 | 2 × 3 = **6** |
| | | **Total** | **15** |

### ¿De dónde salen esos valores?

- **Los elige el autor a mano.** No hay fórmula.
- `n_clusters`: alrededor del 10 original. `max_features`: menores que 24.
- El dict 2 explora más allá (más clusters, más features) por si lo mejor está fuera del dict 1.
- **Regla:** pocos valores separados. Si el mejor queda en una orilla, amplía el rango hacia ese lado.
- **Valores absurdos** (p. ej. 1000 clusters → zonas de pocos distritos → overfitting y lentitud): la librería **no te avisa** (solo truena si pides más clusters que distritos). Te protegen tu criterio y la validación cruzada, que les da un RMSE peor.

## 4. La búsqueda (líneas 121–123)

```python
121  grid_search = GridSearchCV(full_pipeline, param_grid, cv=3,
122                             scoring='neg_root_mean_squared_error', n_jobs=-1)
123  grid_search.fit(housing, housing_labels)
```

| Pieza | Qué es |
|---|---|
| `full_pipeline` | la receta a afinar |
| `param_grid` | las 15 combinaciones a probar |
| `cv=3` | **aquí está el 3:** cada combinación se valida con 3 pedazos (como tu `cv=10`, pero con 3 para que tarde menos) |
| `scoring=...` | RMSE negativo, igual que en `cross_val_score` |
| `n_jobs=-1` | todos los núcleos en paralelo |

### Qué pasa por dentro de la línea 123

1. Para cada una de las 15 combinaciones: arma el pipeline con esos valores y corre validación cruzada con 3 pedazos → **15 × 3 = 45 entrenamientos** de prueba (cada uno con 2/3 del train).
2. Saca el RMSE promedio de cada combinación y elige la mejor.
3. **`refit=True` (default):** arma un pipeline nuevo con la mejor combinación y lo entrena **una vez más con el 100% del train** → entrenamiento #46.
4. Los 45 de prueba se tiran: solo sirvieron para elegir.

- `fit` **no imprime nada**. Devuelve el mismo `grid_search`, ya entrenado; los resultados quedan en atributos.

## 5. Ver al ganador (líneas 124–125)

```python
124  print(grid_search.best_params_)
125  print(grid_search.best_estimator_)
```

| Atributo | Qué es | Resultado (libro) |
|---|---|---|
| `best_params_` | la mejor combinación | `{'preprocessing__geo__n_clusters': 15, 'random_forest__max_features': 6}` |
| `best_estimator_` | el **pipeline completo** con esos valores, reentrenado con el 100% del train | listo para `predict` |

- **No hace falta** otro `param_grid` con `[15]` y `[6]`. Úsalo directo:
  ```python
  final_model = grid_search.best_estimator_
  ```
- ⚠️ Solo vive en memoria. Si cierras Python, se pierde. Guárdalo:
  ```python
  import joblib
  joblib.dump(grid_search, "grid_search.pkl")      # guardar
  grid_search = joblib.load("grid_search.pkl")     # cargar otro día, sin volver a entrenar
  ```

## 6. Tabla de resultados (líneas 128–138)

```python
128  cv_res = pd.DataFrame(grid_search.cv_results_)
129  cv_res.sort_values(by="mean_test_score", ascending=False, inplace=True)
131  cv_res = cv_res[["param_preprocessing__geo__n_clusters",
132                   "param_random_forest__max_features", "split0_test_score",
133                   "split1_test_score", "split2_test_score", "mean_test_score"]]
134  score_cols = ["split0", "split1", "split2", "mean_test_rmse"]
135  cv_res.columns = ["n_clusters", "max_features"] + score_cols
136  cv_res[score_cols] = -cv_res[score_cols].round().astype(np.int64)
138  print(cv_res.head())
```

| Línea | Qué hace |
|---|---|
| 128 | `cv_results_` es un diccionario enorme (tiempos, parámetros, scores…). Se vuelve tabla: **1 fila por combinación** (15 filas). |
| 129 | Ordena de mejor a peor. `ascending=False` porque los scores son **negativos**: el más alto (−44k) es el de menor error. |
| 131–133 | Se queda solo con 6 columnas: los 2 parámetros, el RMSE de cada uno de los 3 pedazos (`split0/1/2`) y el promedio. |
| 134–135 | Renombra las columnas a nombres cortos. |
| 136 | Redondea, convierte a entero y **voltea el signo** (el `-`) → RMSE positivo. |
| 138 | `head()` = imprime las 5 mejores filas. |

**Salida (libro, aprox.; anota la tuya):**

| n_clusters | max_features | split0 | split1 | split2 | mean_test_rmse |
|---|---|---|---|---|---|
| 15 | 6 | 43,460 | 43,919 | 44,748 | **44,042** |
| 15 | 8 | 44,132 | 44,075 | 45,010 | 44,406 |
| 15 | 10 | 44,374 | 44,286 | 45,316 | 44,659 |
| 10 | 6 | 44,683 | 44,655 | 45,657 | 44,999 |
| 10 | 6 | 44,683 | 44,655 | 45,657 | 44,999 |

**Cómo se lee:**
- Cada fila = una combinación. `split0/1/2` = su RMSE en cada pedazo; `mean_test_rmse` = el promedio, que es con el que se elige.
- Ganó 15 clusters + 6 features: **~44k**, mejor que el bosque sin afinar (~47k).
- La fila `10, 6` sale **dos veces** porque esa combinación está en los dos dicts (10 está en ambas listas de `n_clusters` y 6 en ambas de `max_features`). Se entrenó dos veces para nada; no afecta el resultado.
- El mejor `n_clusters` (15) quedó **en la orilla** del rango → valdría la pena probar valores más altos (el libro lo hace después con RandomizedSearch).

## 7. Detalles de tu código

- La línea 108 (`housing_prepared = preprocessing.fit_transform(housing)`) no se usa en este script. No estorba, pero puedes borrarla para que arranque más rápido.
- Imports que ya no se usan aquí (`matplotlib`, `StratifiedShuffleSplit`, `OrdinalEncoder`, `MinMaxScaler`, etc.): no estorban, pero se pueden limpiar.

## 8. Puente a salud

- **Grid Search:** calibrar un umbral de alarma (p. ej. frecuencia cardiaca) probando varios valores y quedándote con el que mejor detecta en pacientes nuevos.
- **Costo:** 46 entrenamientos = minutos en tu laptop, pero dinero en la nube. Rangos razonables + `n_jobs` + guardar con `joblib` = menos factura. Importa cuando tengas tu empresa.

## Siguiente

RandomizedSearch (búsqueda aleatoria), analizar el mejor modelo y sus errores, y evaluar **una sola vez** con el test set.
