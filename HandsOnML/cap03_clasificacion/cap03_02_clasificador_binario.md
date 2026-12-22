# cap03_02_clasificador_binario: detector de 5 con SGD (teoría)

**Qué hace el script:** convierte las etiquetas a "¿es un 5?" (`True`/`False`), entrena un `SGDClassifier` con las 60,000 imágenes de entrenamiento y le pregunta por `X[0]`. Resultado: `[ True]`, y la etiqueta real de `X[0]` es `'5'`.

## Mis dudas y correcciones

| Lo que pensé | Por qué no | Lo correcto |
|---|---|---|
| SGD es un modelo | SGD es la forma de ajustar los pesos | El **modelo** es un clasificador lineal (784 pesos + 1 sesgo). **SGD** es el método que lo entrena. `SGDClassifier` junta los dos |
| Una imagen es un array 2D | Los 28 × 28 píxeles ya vienen aplanados | Una imagen es 1D: `(784,)`. Lo 2D es `X_train`: `(60000, 784)`. Por eso `predict([some_digit])` lleva corchetes: pide una tabla |
| Compara contra la etiqueta `'5'` | Esa es la etiqueta original de MNIST | Compara contra `y_train_5`, que ya es `True`/`False` |
| La época es cosa de SGD | Los dos métodos dan vueltas a los datos | **Época** = una vuelta completa a las 60,000 imágenes, en GD y en SGD |
| GD da un solo peso | Los pesos siempre son 784 + sesgo | GD hace **un solo ajuste** de todos los pesos por época |
| SGD puede rendir mal porque al final las imágenes lo jalan hacia un lado | Cada imagen lo jala hacia un lado **distinto** | Queda rebotando cerca del mínimo: casi igual de bueno que GD. El rebote baja porque los pasos se hacen cada vez más pequeños |
| Se entrena con un índice que sabíamos que era 5 | `X[0]` solo se usa al final, para preguntar | Se entrena con las 60,000 imágenes, cincos y no cincos |

## El ciclo de `fit()`

1. Baraja las imágenes y toma una.
2. Calcula la puntuación: cada píxel × su peso, todo sumado, más el sesgo.
3. La compara con su `True`/`False`.
4. Si falló, o acertó por poco, corrige los pesos.
5. Pasa a otra imagen con los pesos nuevos.

En `predict()` ya no se corrige nada: puntuación mayor que 0 → `True`; si no → `False`.

## GD por lotes vs. SGD

| | GD por lotes | SGD |
|---|---|---|
| Imágenes por ajuste | 60,000 | 1 |
| Ajustes por época | 1 | hasta 60,000 |
| Con pocas épocas | error todavía alto | normalmente menor error |
| Al final | se asienta en el mínimo | rebota cerca del mínimo |

No confundir con **entrenamiento por lotes** (cap. 1), que es entrenar con todos los datos de una vez y dejar el modelo fijo.

## Ojo

`X[0]` está dentro de `X_train`: el modelo ya la vio al entrenar. Que acierte no demuestra que funcione con imágenes nuevas. Eso se mide en la siguiente sección.

**Siguiente:** medidas de rendimiento.
