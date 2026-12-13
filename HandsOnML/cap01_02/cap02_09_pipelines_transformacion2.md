# Cap. 2: `ColumnTransformer`, el preprocesamiento completo

**Libro:** Hands-On Machine Learning (Géron), capítulo 2, dataset de vivienda de California
**Fecha:** 28 de noviembre de 2026
**Script:** `HandsOnML/cap02_09_pipelines_transformacion2.py`

> **Idea central:** `ColumnTransformer` manda cada grupo de columnas a **su propio pipeline** y al final pega todos los resultados lado a lado en una sola matriz. Es toda la **preparación de los datos** (preprocesamiento) en un solo objeto.

---

## 1. Dónde vamos

1. Obtener los datos
2. Separar el test set (split estratificado) y no tocarlo
3. Explorar (EDA): gráficas y correlaciones → aquí se **decide** qué transformar
4. Volver a datos limpios: `housing` y `housing_labels`
5. **Preparar los datos con `preprocessing`** ← esta parte ✅
6. Elegir y entrenar un modelo ← lo que sigue
7. Afinar el modelo
8. Evaluar con el test set (una vez, al final)

## 2. El script por bloques

| Bloque | Qué hace |
|---|---|
| Imports | Trae todo lo que se usó en el capítulo. |
| `load_housing_data()` | Descarga el `.tgz` si no existe, lo descomprime y lee el CSV. |
| `income_cat` → `train_test_split(stratify=...)` → `drop("income_cat")` | Split estratificado por ingreso. `income_cat` solo sirve para dividir y luego se borra. |
| `housing` / `housing_labels` | Datos **limpios**, sin nada hecho a mano. `X` = columnas, `y` = precio. |
| `class ClusterSimilarity` | El molde. `fit` busca los 10 centros con KMeans; `transform` mide la cercanía de cada distrito a cada centro (`rbf_kernel`). |
| `column_ratio`, `ratio_name`, `ratio_pipeline()` | Divide la 1ª columna entre la 2ª, le pone el nombre `"ratio"` y arma el pipeline (imputar → dividir → escalar). Es una función porque se usa 3 veces: cada llamada crea un pipeline nuevo. |
| `log_pipeline`, `cluster_simil`, `cat_pipeline`, `default_num_pipeline` | Los demás pipelines, listos para usarse dentro de `preprocessing`. |
| `preprocessing = ColumnTransformer([...])` | Dice qué pipeline va a qué columnas. Aquí solo se **define**, no aprende nada. |
| `preprocessing.fit_transform(housing)` | Ahora sí: aprende (medianas, medias, centros…) y transforma. |
| `print(...)` | `(16512, 24)`: mismas filas, 24 columnas nuevas, con sus nombres. |

## 3. El esqueleto (esto es lo que importa, no memorizar el código)

```python
preprocessing = ColumnTransformer([
    ("nombre1", transformador1, ["colA", "colB"]),
    ("nombre2", transformador2, ["colC"]),
    ...
],
remainder=QUE_HACER_CON_LO_DEMAS)
```

- Cada tupla: "a **estas columnas** aplícales **este pipeline**".
- Al final pega todo lado a lado.

| `remainder=` | Qué hace con las columnas que no nombraste |
|---|---|
| `"drop"` (por defecto) | las tira |
| `"passthrough"` | las deja pasar sin tocar |
| un pipeline | les aplica ese proceso |

En el script: `remainder=default_num_pipeline`. La única que sobra es `housing_median_age` → se imputa y se escala.

## 4. Qué hace cada grupo

| Nombre | Columnas | Operación | Para qué | Salen |
|---|---|---|---|---|
| `bedrooms` | `total_bedrooms / total_rooms` | división | qué parte de los cuartos son recámaras | 1 |
| `rooms_per_house` | `total_rooms / households` | división | cuartos por hogar (tamaño de las casas) | 1 |
| `people_per_house` | `population / households` | división | personas por hogar | 1 |
| `log` | 5 columnas con cola larga | logaritmo | volverlas más simétricas | 5 |
| `geo` | `latitude`, `longitude` | similitud a 10 centros | qué tan cerca está de cada zona | 10 |
| `cat` | `ocean_proximity` (texto) | one-hot | pasar texto a 0 y 1 | 5 |
| `remainder` | `housing_median_age` | imputar + escalar | — | 1 |

**Total: 24 columnas.**

- Los `total_...` son de todo el **distrito**, no de una casa.
- En los ratios **el orden de las columnas importa**: 1ª entre 2ª.
- **Orden dentro de cada pipeline:** imputar (el log, la división y el scaler fallan con NaN) → transformar → escalar (al final, para que todo quede en la misma escala).
- **Nombres de salida:** el `ColumnTransformer` pone el nombre de la tupla delante: `bedrooms__ratio`, `log__median_income`, `geo__Cluster 0 similarity`, `cat__ocean_proximity_INLAND`, `remainder__housing_median_age`.

## 5. ¿Por qué dividir? (los ratios)

- Es una **división** (cociente), no un promedio. A veces el resultado se lee como promedio (cuartos por hogar), pero `bedrooms / rooms` es una **proporción**.
- Los totales crecen con el **tamaño del distrito**: un distrito grande tiene muchos cuartos y mucha gente, sea rico o pobre.
- Dividir **quita el efecto del tamaño** y deja lo que se relaciona con el precio: cómo son las casas y cuánta gente vive en cada una. Restar o multiplicar no quita el tamaño.
- No es regla fija: se eligió por sentido común y porque en la exploración funcionó (correlación).

## 6. Qué sustituye este bloque y qué se queda

**Sustituye** (ya no va en el script final): el log a mano, los ratios a mano, el imputer a mano, el one-hot a mano, `housing_num`, `num_pipeline`, el primer `make_column_transformer`, `df_housing_num_prepared`, `similarities`.

> Si haces algo a mano **y además** lo pasa el pipeline, se aplica **dos veces** (log del log). Por eso se parte de datos limpios.

**Se queda:**
- `cat_pipeline`: el libro lo definió páginas antes y no lo repite porque no cambió. En el script hay que ponerlo **antes** de `preprocessing`, o da `NameError`.
- `class ClusterSimilarity`: sin el molde no hay `cluster_simil`.
- `cluster_simil = ClusterSimilarity(...)`: una sola vez.

Las gráficas y correlaciones se quedan en los scripts de exploración.

## 7. Detalles

- **`ratio_name(function_transformer, feature_names_in)`:** yo no la llamo; scikit-learn le pasa los dos argumentos cuando pido `get_feature_names_out()`. El primero es el propio `FunctionTransformer`; el segundo, los nombres de las columnas que entraron. Mi función no usa ninguno (siempre devuelve `["ratio"]`), por eso el editor los pinta oscuros. Es un aviso, no un error.
- **`sample_weight`:** dentro de `preprocessing`, `cluster_simil` busca los centros **sin** el precio como peso (antes se le pasaba `sample_weight=housing_labels` a mano).

## 8. Con otro dataset: de la exploración al preprocessing

| Lo que veo en la exploración | Con qué lo veo | Qué meto al preprocessing |
|---|---|---|
| Columnas de texto | `info()` | one-hot |
| Valores nulos | `info()`, `isna().sum()` | `SimpleImputer` |
| Cola larga | `hist()` | log |
| Escalas muy distintas | `describe()` | `StandardScaler` |
| Totales que dependen del tamaño | sentido común | ratios |
| Relación con lo que quiero predecir | `corr()[target]`, scatter | qué columnas importan; probar combinaciones y volver a medir |
| Ubicación / relación que no es recta | mapa (scatter lat/long) | clusters / similitud |

- Correlación **positiva o negativa** sirven igual. Lo que cuenta es qué tan lejos de 0 está.
- Correlación cerca de 0 **no** significa "no hay relación": solo mide relación en línea recta. La latitud tiene correlación baja con el precio, pero el mapa muestra que la ubicación importa mucho.

---

**Siguiente parte:** elegir y entrenar un modelo (`make_pipeline(preprocessing, LinearRegression())`).
