# cap03_07_compromiso_precision_recall: función de decisión y umbral (teoría)

**Qué hace el script:** toma una imagen (`X[0]`, un 5), pide la puntuación que le da el `SGDClassifier` y la compara a mano con un umbral de 0.

**Avance:** hasta elegir el umbral para 90 % de precisión.

## Cómo decide el SGDClassifier

1. Calcula una **puntuación** para cada imagen con su función de decisión: multiplica cada uno de los 784 píxeles por su peso, suma todo y agrega el sesgo.
2. Compara esa puntuación con un **umbral**.
3. Puntuación mayor que el umbral: clase positiva ("es 5"). Si no: clase negativa ("no es 5").

La puntuación no es una probabilidad: puede ser negativa o valer miles. Mientras más alta, más se inclina el modelo por "es 5".

## `predict()` y `decision_function()`

| Método | Devuelve |
|---|---|
| `predict()` | La decisión ya tomada: `True` o `False`, con umbral 0 |
| `decision_function()` | La puntuación, para que yo ponga el umbral |

Por eso `y_scores > 0` da lo mismo que `predict()`.

Va `[some_digit]` con corchetes porque scikit-learn espera una lista de imágenes, aunque sea una sola.

## Qué pasa al mover el umbral

| Umbral | Precisión | Recall |
|---|---|---|
| Sube (más exigente) | Normalmente sube | Baja o se queda igual |
| Baja (menos exigente) | Normalmente baja | Sube o se queda igual |

Ese es el **compromiso precisión/recall**: con el mismo modelo, ganar en una suele costar en la otra. Mover el umbral no reentrena nada; solo cambia desde qué puntuación digo "sí".

## Ojo con este ejemplo

`X[0]` está en el conjunto de entrenamiento, así que el modelo ya la vio. Sirve para entender el umbral, no para medir qué tan bueno es el modelo.

## Subir el umbral (parte 2)

Con `threshold = 3000`, el 5 de `X[0]` da `False`: su puntuación queda por debajo, se escapa de la red (**falso negativo**). Subir el umbral no cambia el modelo ni la puntuación; solo cambia desde dónde digo "sí".

## Puntuaciones de todo el conjunto (parte 3)

Una sola imagen no sirve para elegir umbral. Para todo el entrenamiento:

`cross_val_predict(..., method="decision_function")` da la puntuación de cada imagen, calculada por un modelo que **no la vio** al entrenar.

## `precision_recall_curve`

Con las puntuaciones y las etiquetas reales devuelve tres arreglos: `precisions`, `recalls` y `thresholds`. Para cada umbral posible, su precisión y su recall. `precisions` y `recalls` traen un valor más que `thresholds`: el punto de umbral infinito (nadie marcado): **precisión 1, recall 0**. El libro lo escribe al revés; scikit-learn lo documenta así.

## Elegir un umbral para 90 % de precisión

1. Tú pones el objetivo (0.90). El umbral **no es dato de entrada**, se calcula.
2. `precisions >= 0.90` marca qué umbrales lo alcanzan.
3. `.argmax()` da la posición del **primer** `True`: el umbral más bajo que ya llega a 90 %, o sea el mayor recall posible con esa precisión.
4. `y_train_pred_90 = (y_scores >= umbral)` reemplaza a `predict()`.

Se calcula cada vez: cambia con el modelo y los datos.

**Siguiente:** graficar precisión y recall contra el umbral y la curva precisión vs recall.

