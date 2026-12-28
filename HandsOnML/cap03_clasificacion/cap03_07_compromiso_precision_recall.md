# cap03_07_compromiso_precision_recall: función de decisión y umbral (teoría)

**Qué hace el script:** toma una imagen (`X[0]`, un 5), pide la puntuación que le da el `SGDClassifier` y la compara a mano con un umbral de 0.

**Avance:** parte inicial del tema, hasta la pág. 180.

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

**Siguiente:** subir el umbral y ver qué pasa con este mismo 5.
