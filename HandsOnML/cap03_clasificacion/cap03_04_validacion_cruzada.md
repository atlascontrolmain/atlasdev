# cap03_04_validacion_cruzada: validación cruzada a mano (teoría)

**Qué hace el script:** repite con un bucle lo que `cross_val_score` hace en una línea. Las 3 exactitudes deben coincidir.

## Qué hace el bucle

`StratifiedKFold(n_splits=3)` divide `X_train` **una sola vez** en 3 pliegues de 20,000 imágenes, cada uno con 1,807 cincos.

| Vuelta | Entrena con (40,000) | Se evalúa con (20,000) |
|---|---|---|
| Clon 1 | pliegues 2 y 3 | pliegue 1 |
| Clon 2 | pliegues 1 y 3 | pliegue 2 |
| Clon 3 | pliegues 1 y 2 | pliegue 3 |

En cada vuelta: clonar, `fit()`, `predict()` y calcular aciertos / total.

## ¿`cross_val_score` o bucle?

- **`cross_val_score`:** casi siempre. Una línea y corre los pliegues en paralelo con `n_jobs=-1`.
- **Bucle a mano:** cuando necesito más control, como cambiar algo en cada pliegue, guardar cada modelo o ver `n_iter_`.

## `clone`: qué hace y cuándo usarlo

Crea un modelo nuevo **sin entrenar**, con los mismos hiperparámetros. No copia los pesos aprendidos ni contiene imágenes.

| Situación | ¿Uso `clone`? |
|---|---|
| Entrenar varias veces y que cada una sea independiente (pliegues, hiperparámetros) | Sí |
| Guardar cada copia entrenada o no tocar el modelo original | Sí |
| El modelo tiene `warm_start=True` | Indispensable: `fit()` arrastra lo aprendido y la exactitud saldría inflada |
| Mi `SGDClassifier(random_state=42)` | Los números no cambian, porque `fit()` empieza de cero, pero es buena práctica |
| Seguir entrenando o predecir con lo ya aprendido | No: la copia sale sin entrenar |

Solo funciona con modelos de scikit-learn o compatibles.

**`warm_start=True`** sirve para seguir entrenando desde los pesos ya aprendidos. Por defecto es `False`.

## Épocas y ajustes

**Ajustes totales = épocas × ajustes por época.** Una época es una pasada completa por los datos de entrenamiento.

| | Ajustes por época | Máximo con 1,000 épocas |
|---|---|---|
| Descenso de gradiente (60,000 imágenes) | 1 | 1,000 |
| SGD (60,000 imágenes) | 60,000 | 60 millones |
| SGD en cada clon (40,000 imágenes) | 40,000 | 40 millones |

El SGD para con lo que ocurra primero:

- `max_iter=1000`: máximo de épocas.
- `tol=0.001`: el error no mejora al menos 0.001 durante 5 épocas seguidas.

Son valores por defecto, aunque no los escriba. Las épocas reales quedan en `clone_clf.n_iter_` después del `fit()`.

## ¿El 65 % es culpa de mi código?

No, es el problema que plantea la teoría. El libro obtiene el mismo 65 % con el mismo modelo.

De las 5,421 imágenes del dígito "5", el SGD reconoce unas 3,530: el promedio de 47 %, 64 % y 84 % por pliegue.

- **Por qué la exactitud no lo muestra:** solo unas 9 de cada 100 imágenes son "5". Fallar muchos casi no la baja.
- **Por qué cambia entre pliegues:** cada clon ve datos distintos y el SGD termina rebotando cerca del mínimo. Cada uno acaba con una frontera algo distinta, más o menos exigente para decir "sí es 5".
- **Cómo se mejora (más adelante):** mover el umbral de decisión, escalar los datos o usar otro modelo. Primero hay que ver el error, y para eso está la matriz de confusión.

## Mis dudas y correcciones

| Lo que pensé | Lo correcto |
|---|---|
| Si el clon empieza de cero, no aprende parámetros | Sí los aprende en su `fit()`: 784 pesos y 1 sesgo. El que no aprende en el bucle es `sgd_clf`, que es el molde |
| Cada clon contiene 60,000 imágenes | El clon es solo el modelo. Entrena con 40,000 y se evalúa con 20,000 |
| En cada clon se hacen 3 pliegues | Los pliegues se hacen una vez. Son 3 entrenamientos, no 9 |
| Las épocas son solo del SGD | También existen en el descenso de gradiente normal |
| `n_iter_` se le pide a la exactitud | La exactitud es un número. `n_iter_` está en el modelo entrenado |

## Ojo

- MNIST ya viene mezclado; se ve con `print(y_train[:20])`. `shuffle=True` en `StratifiedKFold` es para datos ordenados. Si lo pongo aquí, cambian los pliegues y los números ya no coinciden con `cross_val_score`.

**Siguiente:** matriz de confusión.
