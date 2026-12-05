# Cap. 2: Seleccionar y entrenar un modelo (regresión lineal + RMSE)

**Libro:** Hands-On Machine Learning (Géron), capítulo 2, dataset de vivienda de California
**Fecha:** 5 de diciembre de 2026
**Script:** `HandsOnML/cap02_10_seleccionar_entrenar_modelo.py`

> **Idea central:** se pega un modelo al final del `preprocessing` (`make_pipeline(preprocessing, LinearRegression())`), se entrena con `housing` + `housing_labels` y se mide con **RMSE**. Sale ~68k: el modelo hace **underfitting**. La métrica dice *cuánto* falla, no *por qué*; eso se averigua con experimentos.

---

## 1. Dónde vamos

1. Obtener los datos
2. Separar el test set (split estratificado) y no tocarlo
3. Explorar (EDA) → se **decide** qué transformar
4. Datos limpios: `housing` y `housing_labels`
5. Preparar los datos con `preprocessing` ✅
6. **Elegir y entrenar un modelo** ← esta parte
7. Afinar el modelo (validación cruzada, búsqueda de hiperparámetros) ← lo que sigue
8. Evaluar con el test set (una vez, al final)

## 2. Repaso del script (lo que pregunté al releer)

| Línea / bloque | Qué hace |
|---|---|
| `income_cat = pd.cut(median_income, bins=[0, 1.5, 3, 4.5, 6, inf])` | Mete cada distrito en un grupo de ingreso (1–5) según el intervalo donde cae. **No es un reescalado**: `median_income` ya venía en decenas de miles de USD (3.5 = 35k), topada en 0.5 y 15. El grupo 6+ junta todo lo que pasa de 60k para que no quede casi vacío. |
| `train_test_split(..., stratify=income_cat)` | El ingreso es el mejor predictor del precio. Estratificar asegura que train y test tengan las mismas proporciones de cada grupo (evita sesgo de muestreo). |
| `for set_ in (...): set_.drop("income_cat", inplace=True)` | Borra `income_cat` de **ambos** sets: ya cumplió, no debe entrar como feature. `inplace=True` modifica el set directamente. |
| `housing = strat_train_set.drop("median_house_value", axis=1)` | **X**: features de los 16,512 distritos de train, sin el precio. `drop` regresa un DataFrame nuevo. |
| `housing_labels = strat_train_set["median_house_value"].copy()` | **y**: solo una columna, el precio mediano por distrito (Series de 16,512). Trae el mismo índice que `housing`, así cada precio queda emparejado con su distrito. |

### `ClusterSimilarity`

- **`BaseEstimator`:** hace que la clase se comporte como objeto de sklearn. Da `get_params()` / `set_params()` (leen el `__init__`), para que `GridSearchCV` o `clone()` puedan ver y cambiar `n_clusters`, `gamma`, `random_state`. Por eso el `__init__` solo guarda argumentos.
- **`TransformerMixin`:** da `fit_transform()` gratis a partir de `fit` + `transform`.
- **La `X` del `fit`:** las columnas que le toquen cuando la llamen. En el `ColumnTransformer` es `("geo", cluster_simil, ["latitude", "longitude"])` → X = matriz 16,512 × 2.
- **`y=None` sin usar:** KMeans es no supervisado, no necesita el precio. Pero el pipeline llama `fit(X, y)` en todos los pasos; si la firma no acepta `y`, truena. El editor lo marca como sin uso: no es error.
- **`rbf_kernel`:** similitud entre 0 y 1 de cada distrito con cada centro: `exp(-gamma · distancia²)`. 1 encima del centro, baja como campana. `gamma` más grande = campana más angosta. 10 centros → 10 columnas.

## 3. Entrenar y predecir

```python
lin_reg = make_pipeline(preprocessing, LinearRegression())
lin_reg.fit(housing, housing_labels)          # aprende con X y y de train

housing_predictions = lin_reg.predict(housing)
print(housing_predictions[:5].round(-2))      # [242800. 375900. 127500.  99400. 324600.]
print(housing_labels.iloc[:5].values)         # [458300. 483800. 101700.  96100. 361800.]
```

- En `fit` **los dos son para entrenar**: X (features) y y (respuesta correcta). El modelo aprende la relación.
- `fit` primero pasa `housing` por `preprocessing` (24 columnas) y luego entrena `LinearRegression`.
- `predict` solo recibe X y regresa precios estimados. **No aprende nada ni modifica el modelo.**
- Predecir sobre train **no contamina el test**: el test sigue sin tocarse. Contaminar sería usarlo para entrenar o para decidir antes del final.
- Medir sobre train es **optimista** (el modelo ya vio esos datos). Aun así se ve que falla feo: 243k vs 458k.

## 4. Medir: RMSE

```python
from sklearn.metrics import root_mean_squared_error
lin_rmse = root_mean_squared_error(housing_labels, housing_predictions)
print(lin_rmse)   # ~68,628
```

`RMSE = √( promedio( (predicción − real)² ) )`, en las mismas unidades que el precio (USD).

**Orden correcto:** `fit` → `predict` → vistazo a ojo (opcional) → RMSE sobre todo train. El RMSE necesita las predicciones, no puede ir antes. Lo único que va "antes" es **la decisión** de usar RMSE.

**¿Dónde se eligió RMSE?** En el libro, en "Seleccionar una medida de rendimiento" (panorama general, inicio del cap. 2). Es una decisión de planteamiento, no de código. Elegir y calcular son momentos distintos.

**El `try/except` del notebook:** antes de sklearn 1.4 no existía `root_mean_squared_error` (se usaba `mean_squared_error(..., squared=False)`); en 1.6 quitaron `squared`. El bloque intenta la nueva y, si falla, define una con el mismo nombre. Con sklearn reciente basta el import directo.

> En un `.py`, `lin_rmse` solo en una línea no muestra nada (en el notebook sí). Hay que usar `print`.

## 5. ¿Cómo sé que 68k es malo?

No se ve en el número solo. Se compara contra:

- **La escala del target:** casi todos valen 120k–265k → fallar por 68k es un error del 25–50 %.
- **Una línea base tonta:** predecir siempre el promedio da ~115k (la desviación estándar de los precios). 68k le gana, pero poco.
- **El requisito del problema:** las estimaciones manuales de los expertos fallan por más de 30 %. Hay que ganarles.

## 6. Underfitting: ¿es el modelo o son los datos?

- El underfitting se ve en el **propio error de train**: si ni con datos que ya vio acierta, no es problema de generalizar. **No se usa el test set para esto.**
- Soluciones (cap. 1): modelo más potente, mejores features, menos restricciones. Este modelo no está regularizado → queda probar las otras dos.
- **Ninguna métrica dice la causa.** Dicen *cuánto* falla (son un termómetro: hay fiebre, no qué la causa). La causa se descubre con un **experimento**, con la misma métrica:

| Experimento | Si el RMSE baja mucho… |
|---|---|
| Mismas features, modelo más potente | el límite era el modelo |
| Mismo modelo, mejores features | faltaba información en los datos |

- Lo siguiente del libro: mismas features, árbol de decisión.
- **Validación cruzada** resuelve el problema contrario, **overfitting**: comparar train contra datos no vistos **sin tocar el test**. El test se usa una sola vez, al final.
- Para saber si las **features** sirven: correlaciones y gráficas (EDA), importancia de features (`feature_importances_`, más adelante con random forest) y quitar/agregar features midiendo el RMSE.

## 7. Métricas: cuál usar y cómo no sesgarme

| Tipo de problema | Métricas comunes |
|---|---|
| Regresión (un número) | RMSE, MAE, MSE, R², MAPE (error en %) |
| Clasificación (una clase) | accuracy, precision, recall, F1, ROC AUC (cap. 3) |

- **Ya están establecidas** y vienen en `sklearn.metrics`. No se diseñan; se **elige** cuál usar. Solo en casos raros se define una propia (p. ej. costo en pesos por tipo de error).
- **No dependen del modelo** (lineal, árbol…), dependen del **problema**.
- **Se elige una principal antes de entrenar** y con esa se comparan todos los modelos. Cambiarla porque otra "se ve mejor" es hacerse trampa, igual que asomarse al test set.
- **Números de métricas distintas no se comparan.** Para las mismas predicciones, MAE ≤ RMSE siempre; un MAE más bajo no es "más optimista", es otra escala y otra pregunta.

### RMSE vs MAE

| | MAE | RMSE |
|---|---|---|
| Cómo pesa el error | proporcional: un error de 200k pesa 10× uno de 20k | al cuadrado: pesa 100× |
| Cuándo | cada error cuesta proporcional, o hay muchos outliers que no deben dominar | un error enorme es mucho peor que varios chicos; outliers raros (distribución tipo campana) |
| Ejemplo | tiempo de entrega: 2 h tarde es el doble de malo que 1 h | dosis de un medicamento: pasarte mucho es grave |

- Ambas miden errores de **predicción**, no valores grandes del dataset. Un distrito caro bien predicho no infla ninguna.
- **Usarlas juntas sí informa:** MAE ≈ RMSE → errores parejos. RMSE ≫ MAE → pocos distritos con errores enormes.

### Si RMSE ≫ MAE: buscar, no reescalar por defecto

Primero ver **qué distritos** tienen los errores grandes y por qué:

- **Valor topado o dato raro** (aquí los precios están cortados en 500k) → limpiar o tratar aparte.
- **Le falta información al modelo** → agregar features.
- **Target sesgado** → transformarlo (log con `TransformedTargetRegressor`).
- **Modelo muy simple** → probar otro más potente.

### Outliers

- **Qué son:** valores que se salen mucho del patrón (un precio de 2M donde casi todos están entre 120k y 265k). Pueden ser reales o errores de captura.
- **Cómo verlos:** histogramas (colas largas, picos raros como el tope en 500k), boxplots (puntos fuera de los bigotes), `describe()` (max muy lejos del 75 %).
- **¿Importan o no?** Lo decide el problema, no los datos. Si son errores o casos que el modelo nunca atenderá → MAE. Si son reales y fallar sale caro → RMSE o tratarlos aparte.

## 8. Puente con Atlas

En salud los datos también son tabulares y mezclados (labs, edad, sexo, diagnósticos): el patrón `preprocessing` + modelo es el mismo. Y la elección de métrica es del problema: en diagnóstico muchas veces importa más el **recall** (no dejar pasar a un enfermo).

---

**Siguiente parte:** árbol de decisión (`DecisionTreeRegressor`) y validación cruzada (`cross_val_score`).
