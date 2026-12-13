# Cap. 2: Validación cruzada con el árbol de decisión

**Libro:** Hands-On Machine Learning (Géron), capítulo 2, dataset de vivienda de California
**Fecha:** 9 de diciembre de 2026
**Script:** `HandsOnML/cap02_11_validacion_cruzada.py`

> **Idea central:** el árbol daba RMSE = 0 en train porque se mide con datos que ya vio. `cross_val_score` lo mide con datos que **no** vio, sin tocar el test. Resultado real: **~66,868 USD**. El 0 era memoria, no un modelo perfecto.

---

## 1. Mapa del script

| Líneas | Qué hay | ¿Nuevo? |
|---|---|---|
| 1–28 | imports | Solo la línea 28 (`cross_val_score`) |
| 30–51 | cargar datos, split estratificado, `housing` / `housing_labels` | No (cap02_01 a 03) |
| 53–69 | clase `ClusterSimilarity` | No (cap02_08) |
| 71–107 | los 5 pipelines + `preprocessing` | No (cap02_09) |
| 112–113 | árbol de decisión dentro del pipeline | No (cap02_10_..._modelo2) |
| **115–116** | **validación cruzada** | **Sí ← lo de hoy** |
| 118–121 | RMSE en train + imprimir resumen | En parte |

## 2. El bloque nuevo, línea por línea

```python
115  tree_rmses = -cross_val_score(tree_reg, housing, housing_labels,
116                                scoring="neg_root_mean_squared_error", cv=10)
```

| Pieza | Qué es |
|---|---|
| `tree_reg` | La **receta** del modelo (preprocessing + árbol). `cross_val_score` la copia en blanco; no usa el `fit` de la línea 113. |
| `housing` | Las X del **train** (16,512 distritos). El test no se toca. |
| `housing_labels` | Las y del train (`median_house_value`). |
| `scoring="neg_root_mean_squared_error"` | La métrica: RMSE, pero **negativo**. Scikit-learn quiere que "más alto = mejor", y con el error es al revés, así que lo voltea. |
| `cv=10` | Partir el train en **10 pedazos**. |
| `-` al inicio | Voltea el signo para regresar a RMSE positivo. |
| `tree_rmses` | Un **arreglo de 10 números**, un RMSE por vuelta. |

### Qué pasa por dentro de la línea 115

1. Parte el train en 10 pedazos: A, B, C … J (~1,650 distritos cada uno).
2. **Vuelta 1:** copia `tree_reg` en blanco → `fit` con B…J → `predict` sobre A → RMSE #1.
3. **Vuelta 2:** **otra** copia en blanco → `fit` con A, C…J → `predict` sobre B → RMSE #2.
4. … hasta la vuelta 10. Cada copia se tira al acabar.
5. Devuelve los 10 RMSE.

- Todo esto lo hace solo. No repites nada a mano.
- Ningún modelo se evalúa con un pedazo con el que entrenó.

## 3. Imprimir y leer el resultado

```python
121  print(pd.Series(tree_rmses).describe())
```

- `pd.Series(...)` convierte el arreglo en una columna de pandas.
- `.describe()` **resume** los 10 números. No es "un solo resultado": son 10 resumidos.
- Para ver los 10 sueltos: `print(tree_rmses)`.

**Tu salida:**

| Fila | Valor | Qué significa |
|---|---|---|
| `count` | 10 | hay 10 RMSE (uno por vuelta) |
| `mean` | **66,868** | RMSE promedio → **el número que se usa para comparar modelos** |
| `std` | 2,061 | cuánto varía entre vueltas (bajo = estimación estable) |
| `min` | 63,650 | la mejor vuelta |
| `25%` | 65,338 | percentil 25 |
| `50%` | 66,802 | mediana |
| `75%` | 68,230 | percentil 75 |
| `max` | 70,095 | la peor vuelta |

**Cómo se lee:** el árbol se equivoca típicamente en ~67k USD ± 2k al predecir el **valor mediano de las casas de un distrito** (no de una casa). El RMSE castiga más los errores grandes.

## 4. Las líneas 113, 118 y 120 (RMSE en train)

```python
113  tree_reg.fit(housing, housing_labels)
118  housing_predictions = tree_reg.predict(housing)
120  tree_rmse = root_mean_squared_error(housing_labels, housing_predictions)
```

- Esto es el experimento del script anterior: entrenar con todo el train y medir **con ese mismo train** → 0.0.
- **Es otro experimento, separado de la línea 115.** La validación cruzada no usa este `fit`.
- ⚠️ `tree_rmse` se calcula pero **no se imprime**. Agrega `print(tree_rmse)` para ver el 0.0 al lado del 66,868.

## 5. Conclusión: train vs validación

| Modelo | RMSE en train | RMSE validación cruzada |
|---|---|---|
| Lineal | ~68k | ~69k (libro) |
| Árbol | **0** | **~66.9k** |

- **Train** = examen con las preguntas que estudiaste. **Validación** = preguntas nuevas.
- **Brecha grande = overfitting.** La validación cruzada no lo evita: lo **mide**.
- El árbol es casi igual de malo que la lineal con datos nuevos.

## 6. Puente a salud

- Validar un modelo de diagnóstico rotando qué hospital queda fuera del entrenamiento. Si solo funciona con los hospitales que vio, memorizó.

## Siguiente

`cap02_11_validacion_cruzada2.py`: Random Forest + Grid Search.
