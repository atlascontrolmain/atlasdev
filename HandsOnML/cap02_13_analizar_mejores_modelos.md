# Cap. 2: Analizar los mejores modelos y sus errores

**Libro:** Hands-On Machine Learning (Géron), capítulo 2, dataset de vivienda de California
**Fecha:** 11 de diciembre de 2026
**Script:** `HandsOnML/cap02_13_analizar_mejores_modelos.py` (antes `cap02_13_metodos_ensemble.py`)
**Va con:** `cap02_12_busqueda_aleatoria4_corrida_prueba.py` (corrida de prueba de Halving)

> **Idea central:** antes de tocar el test set, revisa a tu mejor modelo: **qué features usa de verdad** y **en qué tipo de distritos falla**. Cada cambio que se te ocurra (ej. quitar features) es una **hipótesis**: la confirmas o la rechazas con la validación cruzada, nunca con el test set.

---

## 1. Mapa del script

| Líneas | Qué hace | ¿Nuevo? |
|---|---|---|
| 1–6 | Docstring: tema de la sección | |
| 8–42 | Imports (nuevo: `SelectFromModel`, línea 42) | ✅ 42 |
| 44–53 | Descargar y cargar `housing` | |
| 55–65 | `income_cat`, split estratificado, separar X (`housing`) e y (`housing_labels`) | |
| 67–83 | `ClusterSimilarity` (transformer personalizado) | |
| 85–120 | Pipelines de ratio, log, clusters, categorías y el `ColumnTransformer` `preprocessing` | |
| 123–126 | `full_pipeline`: preprocessing → random_forest | |
| 128–133 | `full_pipeline_select`: preprocessing → **selector** → random_forest | ✅ |
| 134–135 | `param_distribs` | |
| 137–147 | Dos `HalvingRandomSearchCV` idénticos, uno por pipeline | ✅ |
| 150–153 | Entrenar los dos con 2,000 distritos e imprimir su mejor RMSE | ✅ |
| 162–180 | Tabla `cv_res` (top 5 candidatos) de cada búsqueda | |
| 185–194 | Importancia de features del modelo normal | ✅ |
| 196–205 | Importancia de features del modelo con selector | ✅ |

## 2. Importancia de features (líneas 185–194)

```python
final_model = rnd_search.best_estimator_                              # pipeline ganador completo
feature_importances = final_model["random_forest"].feature_importances_
sorted(zip(feature_importances,
           final_model["preprocessing"].get_feature_names_out()), reverse=True)
```

| Pieza | Qué es |
|---|---|
| `best_estimator_` | el pipeline ganador ya entrenado (incluye el preprocesamiento) |
| `final_model["random_forest"]` | saca un solo paso del pipeline por su nombre |
| `feature_importances_` | cuánto usó el bosque cada feature; todas suman 1. Solo números, **sin nombres** |
| `get_feature_names_out()` | los nombres de las columnas que **salen** de ese paso |
| `zip(...)` | empareja número con nombre, en orden |
| `sorted(..., reverse=True)` | de la más importante a la menos importante |

Lo que salió: `median_income` (~0.19) se lleva mucha importancia; la mayoría queda en 0.00–0.01.

## 3. Quitar features: manual vs automático

| Camino | Cómo |
|---|---|
| **Manual** | ves la lista ordenada y quitas tú las de ~0.00 del preprocesamiento |
| **Automático** | `SelectFromModel` como un paso del pipeline (líneas 128–133) |

`SelectFromModel` entrena su propio bosque, ve las importancias y **se queda solo con las que están por encima del promedio** (default). En `transform()` tira las demás.

```
preprocessing  →  selector  →  random_forest
(saca TODAS       (tira las      (entrena con
 las features)     débiles)       las que quedaron)
```

Recomendación: manual una vez para entender qué se va; `SelectFromModel` en proyectos reales.

## 4. Resultado de mi hipótesis (2,000 distritos)

| Pipeline | Mejor RMSE (validación cruzada) |
|---|---|
| Normal | **52,512** |
| Con `SelectFromModel` | 61,677 |

**Conclusión:** quitar features **empeoró** ~9k → hipótesis rechazada, me quedo con el pipeline normal.
**Por qué:** con el umbral del promedio, casi todas las features quedan debajo (porque `median_income` sube el promedio) y se van muchas similitudes de cluster. Solas aportan poco, pero juntas le dan al modelo la ubicación.
Si quisiera quitar menos: `SelectFromModel(..., threshold="0.5*mean")`.

> Con 2,000 distritos el número no es definitivo, pero la forma de comparar es la misma.

## 5. ⚠️ Bug corregido (línea 203)

El bosque con selector recibe **menos** features, pero yo le pegaba los nombres de **todas**. `zip` no avisa: empareja en orden y corta donde se acaba la lista corta → nombres equivocados.

```diff
  feature_importances_df_select = pd.DataFrame(sorted(zip(feature_importances_select,
-            final_model_select["preprocessing"].get_feature_names_out()),
+            final_model_select[:-1].get_feature_names_out()),   # preprocessing + selector
             reverse=True), columns=['x','y'])
```

- `["preprocessing"]` = primer paso → nombres **antes** del filtro. Da igual cómo se llame la variable: el preprocesamiento es el mismo en los dos modelos.
- `[:-1]` = todos los pasos menos el último (como `[1, 2, 3][:-1] → [1, 2]`) → nombres **después** del filtro = lo que vio el bosque.
- **Analogía:** 5 alumnos en la lista, el profe saca a 2, hacen examen 3. Si pego las 3 calificaciones a la lista de 5, a Beto le sale calificación sin haber hecho el examen.
- El orden de los `.fit()` no importa: cada búsqueda usa su propia copia del pipeline.

## 6. Errores por grupo de distritos (siguiente paso, aún no en el script)

No es un RMSE **por feature** (columna), es un RMSE **por grupo de distritos** (filas). Los grupos **los invento yo**: `ocean_proximity`, `income_cat`, norte vs sur (`latitude`), o un ratio cortado en rangos con `pd.cut` (ej. baños por casa).

```python
from sklearn.model_selection import cross_val_predict

preds = cross_val_predict(final_model, housing, housing_labels, cv=3)

for cat in housing["ocean_proximity"].unique():
    mask = housing["ocean_proximity"] == cat      # filtro: solo los distritos de ese grupo
    print(cat, root_mean_squared_error(housing_labels[mask], preds[mask]))
```

| Pieza | Qué es |
|---|---|
| `cross_val_predict` | validación cruzada normal, pero devuelve **la predicción de cada distrito** (hecha cuando ese distrito estaba en el fold de validación) |
| `mask` | el filtro que arma el subconjunto |

**Cómo se compara:**
1. Cada grupo **contra el RMSE general** de la validación cruzada (número de referencia).
2. Los grupos **entre sí** (1 baño vs 2 vs 3…).

Si un grupo sale muy por encima del general → ahí está el punto débil.
- **Trampa:** las casas caras tienen errores más grandes en dólares solo por valer más. Para comparar justo: RMSE del grupo ÷ precio promedio del grupo (en %).
- Cada grupo necesita bastantes distritos (`ISLAND` tiene muy pocos → RMSE al azar).
- Si un grupo sale malo: agregar features que lo ayuden, conseguir más datos de ese tipo o documentar la limitación.

## 7. Métodos de Ensemble (teoría breve, detalle en cap. 7)

Juntar varios modelos buenos y combinar sus predicciones (ej. promedio). El grupo casi siempre le gana al mejor modelo solo, **sobre todo si se equivocan de formas distintas**. RandomForest ya es un ensemble de árboles. Ejemplo del libro: promediar RandomForest + k-vecinos más cercanos.

## 8. Mis dudas

| Mi duda | Respuesta |
|---|---|
| ¿Qué es el conjunto de validación? | La parte que el modelo no vio al entrenar y con la que lo mides mientras ajustas. En CV, el fold que dejas fuera en cada vuelta. No es el test set. |
| ¿Qué es el error de generalización? | El error con datos nuevos. Se estima al final con el test set. Overfitting = **RMSE** bajo con los datos de entrenamiento + **RMSE** alto con datos nuevos. Ej.: mi árbol de decisión, RMSE 0 en train vs ~66,868 en validación cruzada. |
| Transformer vs `transform()` | Transformer = el objeto (`SimpleImputer`, `StandardScaler`). `fit()` aprende, `transform()` aplica, `fit_transform()` ambos. `fit` solo con train. |
| ¿`TransformedTargetRegressor`? | Transforma la **etiqueta** (precio) y regresa la predicción a dólares solo. Las transformaciones de las **features** (escalar, log para colas largas) van en el pipeline. |
| ¿Correr el script muchas veces causa overfitting? | No: cada corrida entrena desde cero. El riesgo es ver el test set, ajustar y volver a verlo. |
| ¿Por qué aún no pongo el bloque del test set? | Porque se corre **una sola vez, al final**, cuando ya no voy a mover nada. |

**Siguiente:** evaluar el sistema en el test set.
