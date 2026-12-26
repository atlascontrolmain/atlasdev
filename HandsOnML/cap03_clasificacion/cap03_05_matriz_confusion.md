# cap03_05_matriz_confusion: matriz de confusión (teoría)

**Qué hace el script:** guarda una predicción limpia para cada una de las 60,000 imágenes con `cross_val_predict` y cuenta en qué acierta y en qué falla el detector de 5.

## `cross_val_score` y `cross_val_predict`

Por dentro hacen lo mismo: 3 pliegues y 3 clones. Cambia lo que devuelven.

| Función | Devuelve |
|---|---|
| `cross_val_score` | 3 calificaciones, una por pliegue |
| `cross_val_predict` | 60,000 predicciones, una por imagen |

Cada imagen la predice el clon que **no la vio** al entrenar: 3 clones × 20,000 = 60,000.

`y_train_pred` y `y_train_5` van en el mismo orden, así que se comparan posición por posición. `True` = "es 5", `False` = "no es 5".

## La matriz

`confusion_matrix(y_train_5, y_train_pred)`: las filas son lo real y las columnas lo que dijo el modelo.

| | Dijo "no 5" | Dijo "5" |
|---|---|---|
| **Era "no 5"** | TN = 53,892 | FP = 687 |
| **Era "5"** | FN = 1,891 | TP = 3,530 |

- **TN** (*True Negative*): dijo "no es 5" y acertó.
- **FP** (*False Positive*): dijo "es 5" y no era. Falsa alarma.
- **FN** (*False Negative*): dijo "no es 5" y sí era. Se le escapó.
- **TP** (*True Positive*): dijo "es 5" y acertó.

**Truco:** la segunda letra es lo que dijo el modelo (P o N). La primera es si acertó (T) o no (F).

**Lo que la exactitud escondía:** (53,892 + 3,530) / 60,000 = 95.70 %, pero se le escaparon 1,891 de los 5,421 cincos.

**Matriz perfecta:** comparar `y_train_5` contra sí misma da 54,579 y 5,421 en la diagonal, y cero en FP y FN. Es solo una referencia; ahí no hay ningún modelo.

## Qué `fit()` usar

- `sgd_clf.fit(X_train, y_train_5)` entrena el detector de 5.
- `sgd_clf.fit(X_train, y_train)` entrena **otro modelo**, que distingue los 10 dígitos.

Un `fit()` antes de `cross_val_score` o `cross_val_predict` no cambia nada, porque clonan el modelo sin entrenar.

## Cómo se ve el sobreajuste

Es una brecha grande entre la exactitud de entrenamiento, `sgd_clf.score(X_train, y_train_5)`, y la de validación cruzada, `val_cruz.mean()`. La mía es de 0.4 puntos (96.14 % contra 95.70 %).

Antes de correr el script solo se ve el **riesgo**:

1. Modelo muy flexible y sin freno, como un árbol sin `max_depth`.
2. Pocos datos para tantos parámetros.
3. Calificar solo con los datos de entrenamiento. No causa el sobreajuste, pero lo esconde.

## Qué medida va con qué problema

| Problema | Predice | Medidas |
|---|---|---|
| Regresión (cap. 2) | un número | RMSE, MAE |
| Clasificación (cap. 3) | una clase | exactitud, matriz de confusión, precisión, recall |

## Mis dudas y correcciones

| Lo que pensé | Lo correcto |
|---|---|
| Volver a ejecutar el script causa *data leakage* | No. Cada corrida empieza de cero. Hay fuga cuando el modelo entrena con información de los datos con los que se evalúa |
| Sin semilla habría sobreajuste y subiría el score | El score solo varía un poco, hacia arriba o hacia abajo. El engaño sería quedarme con la semilla que dio el mejor |
| La matriz perfecta es un ejemplo de *data leakage* | No hay modelo entrenando. Pero si un modelo real da una matriz así, lo primero es buscar una fuga |

**Siguiente:** precisión y recall.
