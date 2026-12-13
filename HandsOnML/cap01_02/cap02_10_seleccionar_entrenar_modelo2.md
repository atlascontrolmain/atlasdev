# Cap. 2: Árbol de decisión y overfitting (+ repaso del preprocesamiento)

**Libro:** Hands-On Machine Learning (Géron), capítulo 2, dataset de vivienda de California (pág. 144)
**Fecha:** 8 de diciembre de 2026
**Script:** `HandsOnML/cap02_10_seleccionar_entrenar_modelo2.py`

> **Idea central:** se cambia `LinearRegression` por `DecisionTreeRegressor` dentro del mismo pipeline. En train da **RMSE = 0.0**. No es un modelo perfecto: es **overfitting**, porque el árbol sin límites memoriza el train. Para medirlo sin tocar el test se necesita **validación cruzada** (lo que sigue).

---

## 1. Dónde vamos

1. Obtener los datos
2. Separar el test set (split estratificado) y no tocarlo
3. Explorar (EDA)
4. Datos limpios: `housing` y `housing_labels`
5. Preparar los datos con `preprocessing` ✅
6. Elegir y entrenar un modelo ✅ regresión lineal → **árbol de decisión** ← esta parte
7. Afinar el modelo: **validación cruzada** ← lo que sigue
8. Evaluar con el test set (una vez, al final)

## 2. Repaso: split estratificado

| Concepto | Qué es |
|---|---|
| `median_income` | **Mediana** (no media) del ingreso de los hogares del distrito, en decenas de miles de USD (3.5 = 35k). |
| `income_cat` | `median_income` cortado en 5 grupos. Solo sirve para el split; después se borra. |
| ¿Por qué estratificar? | Para que el test tenga **los mismos porcentajes de cada grupo de ingreso** que el dataset completo. No mejora la predicción: evita que el test salga sesgado y el RMSE final engañe. |
| ¿Por qué solo por ingreso? | Es la variable que más pesa en el precio. `stratify` recibe una sola columna; combinar varias crea grupos de 1–2 distritos que no se pueden repartir 80/20. |
| ¿Hay duplicidad? | No. `train_test_split` manda cada fila a **un solo** grupo. Lo de "contaminar el test" se llama **data leakage** y viene de otras cosas (p. ej. hacer el `fit` del escalado con todo el dataset antes del split). |

## 3. Repaso: `ClusterSimilarity`

- **Por qué clusters:** el precio depende de la ubicación, pero no en línea recta (lo caro está en zonas concretas). KMeans encuentra 10 centros y la RBF mide qué tan cerca está cada distrito de cada uno (1 = encima, ~0 = lejos) → 10 columnas nuevas.
- **No es la secuencia del preprocesamiento.** Es **una sola herramienta** del paso de *feature engineering*. Por dentro sigue la interfaz de siempre:
  - `__init__`: guarda la configuración. No aprende.
  - `fit`: aprende los centros, solo con train.
  - `transform`: calcula similitudes a esos centros, sin volver a aprender.
  - `get_feature_names_out`: nombra las columnas.
- Ese grupo no se escala después: la RBF ya da valores entre 0 y 1.

## 4. Repaso: los 5 pipelines

Cada pipeline es **una receta para un tipo de columna**. El `ColumnTransformer` asigna cada receta a sus columnas.

| Pipeline | Pasos | Columnas | Salen |
|---|---|---|---|
| `ratio_pipeline()` ×3 | imputar → dividir col0/col1 → escalar | cuartos/hogares, recámaras/cuartos, población/hogares | 3 |
| `log_pipeline` | imputar → log → escalar | 5 columnas con cola larga | 5 |
| `cluster_simil` | KMeans + RBF | latitude, longitude | 10 |
| `cat_pipeline` | imputar (moda) → one-hot | ocean_proximity | 5 |
| `default_num_pipeline` | imputar → escalar | lo que sobra (`housing_median_age`) | 1 |
| | | **Total** | **24** → `(16512, 24)` |

- `ratio_pipeline` es una **función** (`def`) porque se usa 3 veces y cada uso necesita su propia receta con su propio `fit`. Los demás se usan una vez, así que basta con un objeto.

## 5. Árbol de decisión

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error

tree_reg = make_pipeline(preprocessing, DecisionTreeRegressor(random_state=42))
tree_reg.fit(housing, housing_labels)

housing_predictions = tree_reg.predict(housing)
tree_rmse = root_mean_squared_error(housing_labels, housing_predictions)
print(tree_rmse)   # 0.0
```

> El libro usa `mean_squared_error(..., squared=False)`. En sklearn ≥ 1.6 ya no existe `squared`; se usa `root_mean_squared_error`.

### Cómo funciona

- Hace **preguntas de sí/no** (p. ej. ¿`median_income` > 5?) y va partiendo los distritos en grupos → ramas.
- El grupo final de cada rama es una **hoja**. Su predicción = **promedio del precio** de los distritos que caen ahí.

### Por qué da 0.0 (overfitting)

- `DecisionTreeRegressor(random_state=42)` sin más parámetros = **sin límites**: `max_depth=None` (preguntas sin fin) y `min_samples_leaf=1` (hojas de 1 distrito).
- Una hoja con 1 distrito predice **su precio exacto** → error 0 en train. Memorizó; con datos nuevos fallará.
- Frenos: `max_depth`, `min_samples_leaf` (cap. 6).
- **Punto medio:** hojas con varios distritos (resumen un patrón), pero no enormes (regresa el underfitting). Ese punto se encuentra **midiendo con validación cruzada**.

## 6. Ideas generales

- **"Regresión" = predecir un número**, no "lineal". No se asumió que el problema fuera lineal: la regresión lineal es la **línea base**.
- **Lineal underfit (~68k) → árbol overfit (0.0).** El RMSE es la regla con la que mides; el overfitting es el comportamiento.
- **Nunca confiar en el error de train.** Cualquier modelo flexible (árboles, redes) puede memorizar.
- **Ruta típica en datos de tabla:** lineal → árbol → Random Forest (siguiente en el libro) → Gradient Boosting (XGBoost, LightGBM; estándar de la industria).
- **El modelo depende del tipo de dato:** tablas → los de arriba; imágenes → CNN (ATLAS); señales y texto → modelos de secuencia o transformers (ECG, EEG, notas clínicas).

## 7. Puente a salud

- **Estratificar:** en un ensayo clínico se reparte a los pacientes por gravedad para que el grupo de prueba tenga los mismos leves y graves que el total.
- **Clusters:** agrupar pacientes en perfiles típicos y medir qué tanto se parece uno nuevo a cada perfil.
- **Overfitting:** un triage con mil preguntas, hasta que cada regla describe a un solo paciente del historial. Perfecto con los que ya viste, inútil con uno nuevo.

## Siguiente

Validación cruzada con `cross_val_score` (comparar lineal vs árbol sin tocar el test).

**Nos quedamos en:** pág. 145.
