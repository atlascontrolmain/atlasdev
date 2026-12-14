# Ejercicio 1 (cap. 2): SVR + GridSearchCV

## 3. Bloques nuevos, explicados

### 3.2 Pipeline con SVR (líneas 129–132)

| Paso | Nombre | Qué hace |
|---|---|---|
| 1 | `"preprocessing"` | Limpia, escala y crea features (24 columnas). El SVR **necesita** datos escalados. |
| 2 | `"svr"` | El modelo. El nombre `"svr"` lo eliges tú, y de ahí sale el prefijo `svr__` del `param_grid`. |

### 3.3 `param_grid` (líneas 133–139)

```python
param_grid = [
    {"svr__kernel": ["linear"],
     "svr__C": [10., 30., 100., 300., 1000., 3000., 10000., 30000.]},
    {"svr__kernel": ["rbf"],
     "svr__C": [1., 3., 10., 30., 100., 300., 1000.],
     "svr__gamma": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
]
```

- **Cómo se lee una llave:** `svr__C` = entra al paso `svr` → cambia `C`. La regla del **doble guion bajo** es del **Pipeline**, no del SVR ([docs: "Access to nested parameters"](https://scikit-learn.org/stable/modules/compose.html#access-to-nested-parameters)). Es lo mismo que `preprocessing__geo__n_clusters`.
- **Por qué 2 diccionarios:** `gamma` solo existe en `rbf`. En un solo diccionario, GridSearch probaría `linear` con cada `gamma`, o sea, combinaciones repetidas e inútiles.
- **Combinaciones:** `linear` = 8; `rbf` = 7 × 6 = 42. En total **50 combinaciones × 3 folds = 150 entrenamientos**.
- **De dónde salen estos números:** son de la **solución de Géron**. Ningún código te los da. Ver la sección 5.

### 3.4 GridSearchCV (líneas 141–144)

| Argumento | Valor | Por qué |
|---|---|---|
| estimador | `full_pipeline` | Con preprocesamiento incluido. Si le pasas el `SVR` solo, le llegan datos crudos con texto. |
| `cv` | `3` | Menos folds para que termine más rápido. |
| `scoring` | `"neg_root_mean_squared_error"` | Da **RMSE**, en negativo. `neg_mean_squared_error` daría MSE, que es otra cosa. |
| `n_jobs` | `-1` | Usa todos los núcleos del CPU. |
| `fit(...iloc[:5000])` | 5,000 filas | El tiempo del SVR crece mucho más rápido que el número de filas. |

### 3.5 Qué imprime (líneas 146–147)

| Print | Qué es | Cómo se lee |
|---|---|---|
| `best_params_` | Diccionario con el ganador | Ej.: `{'svr__C': 10000.0, 'svr__kernel': 'linear'}` |
| `-best_score_` | Mejor RMSE de la validación cruzada | Se le pone `-` porque scikit-learn lo guarda en negativo. |

**Resultado del libro (notebook de Géron):** mejor = `kernel="linear"`, `C=10000`, RMSE ≈ **69,800**.
**Mi resultado:** `__________` (completar)

**Conclusión:** el SVR queda **bastante peor que el RandomForest** (~47k en el libro). Además, el mejor `C` cayó en la parte alta de la lista, lo que da una pista para el ejercicio 2: hay que buscar en un rango más amplio.

## 4. Conceptos

**SVR (Support Vector Regression).** Ajusta una función f(x) tratando de que la mayoría de los puntos queden dentro de un margen de ancho ε alrededor de ella (el "tubo ε"). Usa una pérdida *ε-insensitive*: los errores menores que ε valen 0. Durante el entrenamiento minimiza dos cosas a la vez: que la función sea lo más "plana" posible (‖w‖² pequeño) y la suma de los errores que exceden ε, con un peso `C`. Los puntos que quedan sobre el borde del tubo o fuera de él se llaman **vectores de soporte**, y son los únicos que definen el modelo.

| Hiperparámetro | Qué es | Valor alto | Valor bajo |
|---|---|---|---|
| `kernel` | Tipo de función que puede ajustar. `linear`: f(x) = w·x + b (un hiperplano). `rbf`: K(x, x') = exp(−γ‖x − x'‖²), que permite funciones no lineales midiendo la similitud entre puntos. | — | — |
| `C` | Peso de los errores fuera del tubo frente a la regularización. Es el inverso de la fuerza de regularización. | Menos regularización: el modelo se ajusta más a los datos y hay riesgo de sobreajuste. | Más regularización: función más plana y riesgo de subajuste. |
| `gamma` (solo `rbf`) | Inverso del radio de influencia de cada vector de soporte. | Influencia muy local: función muy irregular y riesgo de sobreajuste. | Influencia amplia: función suave y riesgo de subajuste. |
| `epsilon` (no se buscó) | Ancho del tubo, en unidades de la etiqueta. Por defecto vale 0.1. | — | — |

**Notas técnicas**
- El SVR se basa en distancias entre puntos, así que es **sensible a la escala** de las features. Por eso necesita `StandardScaler`.
- Su tiempo de entrenamiento crece entre O(n²) y O(n³) con el número de filas. Esa es la razón de usar 5,000 filas y `cv=3`.
- Como `epsilon = 0.1` en unidades de dólares, en la práctica casi no hay tubo, y casi todos los puntos terminan siendo vectores de soporte.

## 5. Cómo se arma un `param_grid` (receta para cualquier modelo)

Nadie conoce de antemano los valores buenos. Para buscarlos existe GridSearch.

1. **Lee la documentación del modelo** ([SVR](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html)). De ahí sacas los nombres y los valores por defecto (`C=1.0`, `gamma="scale"`). También salen con `full_pipeline.get_params()`.
2. **¿Es conteo o intensidad?**
   - Conteo (`n_clusters`, `max_features`), como los huevos de un pastel: pasos de 1 en 1 o de 2 en 2, dentro de límites lógicos.
   - Intensidad (`C`, `gamma`), como la sal: saltos que **multiplican** (×10 en la búsqueda gruesa, ×3 al afinar).
3. **Primera lista ancha** alrededor del default, con saltos ×10. Ej.: `C` = 0.1, 1, 10, 100, 1000, 10000.
4. **Corre y mira dónde cae el ganador:**
   - En la **orilla** de la lista → amplía hacia ese lado.
   - **En medio** → afina alrededor con saltos ×3.
5. Repite hasta que no mejore.

La lista de Géron ya viene "afinada" (×3), porque él ya sabía más o menos dónde estaba el ganador.

### 5.1 Lo que dice la documentación de scikit-learn

Fuentes: el ejemplo "RBF SVM parameters" y la guía de SVM ("Tips on practical use").

- **`C`**: equilibra los errores en el entrenamiento contra la simplicidad del modelo. Con `C` bajo, la función queda más suave (más regularización). Con `C` alto, el modelo intenta acertar en todos los ejemplos de entrenamiento. El default es `C = 1`. Si los datos tienen mucho ruido, conviene bajarlo.
- **`gamma`**: define la influencia de un solo ejemplo. Entre mayor es `gamma`, más cerca tienen que estar los demás puntos para que les afecte.
- **Cómo buscarlos**: con `GridSearchCV`, usando valores **espaciados exponencialmente**. Normalmente basta con una cuadrícula logarítmica de **10⁻³ a 10³**. Si el mejor valor queda en la orilla de la cuadrícula, se extiende en esa dirección en una búsqueda posterior.
- **Matiz**: la documentación lo explica con clasificación (SVC), pero `C` y `gamma` significan lo mismo en SVR. En housing, el mejor `C` salió en 10,000, **fuera** de 10³. La razón es que la etiqueta está en dólares (cientos de miles). Por eso el rango de 10⁻³ a 10³ es solo el punto de partida y aplica la regla de la orilla.

## 6. Errores que tuve y su corrección

| Error | Por qué estaba mal | Corrección |
|---|---|---|
| `LinearSVR` dentro de `ratio_pipeline` | Un modelo metido en el preprocesamiento rompe el pipeline. | `ratio_pipeline` solo lleva imputer + ratio + scaler. |
| `LinearSVR` en `full_pipeline` | El ejercicio pide `SVR` (con kernels). | `("svr", SVR())` |
| `param_distribs` con `random_forest__...` | Era del ejercicio anterior, ese paso no existe aquí y `param_grid` nunca se definió. | Escribir `param_grid` con `svr__...` |
| `GridSearchCV(svr, ...)` | El SVR solo recibe datos crudos, sin preprocesar. | `GridSearchCV(full_pipeline, ...)` |
| `scoring="neg_mean_squared_error"` | Da MSE, no RMSE. | `"neg_root_mean_squared_error"` |
| `.iloc[:1000]` | El libro pide 5,000 filas. | `.iloc[:5000]` |

## 7. Mis dudas (y respuestas)

- **¿Tengo que mover `housing` a la carpeta del ejercicio?** No. Se queda en `atlas_lab/datasets/`, y `DATA_DIR` lo encuentra desde cualquier lugar.
- **¿Los valores del `param_grid` salen de algún código?** No. Los escribe la persona. El código te da los **nombres y defaults** antes (`get_params()`) y el **ganador** después (`best_params_`).
- **¿Dónde dice la documentación que se usa `svr__C`?** En la página de SVR no viene, porque es una regla del Pipeline: `<nombre_del_paso>__<parámetro>`.

## 8. Pendientes de limpieza

- Borrar la línea 127 (`housing_prepared`).
- Quitar los imports que no se usan: `LinearSVR`, `RandomForestRegressor`, `RandomizedSearchCV`, `HalvingRandomSearchCV`, `randint`, `cross_val_score`, `root_mean_squared_error`.
