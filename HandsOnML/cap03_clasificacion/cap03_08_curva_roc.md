# cap03_08_curva_roc: curva ROC (teoría)

**Qué hace el script:** calcula `fpr`, `tpr` y `thresholds` con `roc_curve` y ubica el punto del umbral de 90 % de precisión: TPR 0.48, FPR 0.0053.

## Dos formas de mirar la matriz de confusión

| Miras a... | Positivos | Negativos |
|---|---|---|
| **Lo que dijo el modelo** (columnas) | **Precisión** = TP / (TP + FP) | **NPV** = TN / (TN + FN) |
| **Los reales** (filas) | **Recall = TPR** = TP / (TP + FN) | **Especificidad = TNR** = TN / (TN + FP) |

Recall y especificidad miran a los **reales**, no a lo que dijo el modelo. Ese fue el error más repetido de la sesión.

## Los dos grupos de reales

| Grupo | Fórmula | Nombre | Significa |
|---|---|---|---|
| Positivos reales (TP + FN) | TP / (TP + FN) | **Recall = TPR** | De los 5 reales, cuántos encontré |
| | FN / (TP + FN) | FNR | De los 5 reales, cuántos se me escaparon |
| Negativos reales (TN + FP) | TN / (TN + FP) | **Especificidad = TNR** | De los no-5, cuántos descarté bien |
| | FP / (TN + FP) | **FPR** | De los no-5, cuántos marqué como 5 |

Cada pareja suma 1, así que **FPR = 1 − especificidad**. La "R" de TPR, TNR y FPR es *rate* (tasa, proporción), no "real".

## La curva ROC

Eje Y = **TPR** y eje X = **FPR**, un punto por cada umbral. La diagonal es un clasificador aleatorio y una buena curva se pega a la esquina superior izquierda. Hay compromiso: más recall cuesta más falsos positivos.

## Elegir el umbral

Igual que con precisión/recall: fijas el objetivo y `argmax` da el primer índice que lo cumple. Los `thresholds` de `roc_curve` van de **mayor a menor**, por eso el libro usa `<=`. `idx_for_threshold_at_90` es un **índice** (520): el renglón de `thresholds`, `fpr` y `tpr`.

| Curva | Qué fijas | Qué obtienes |
|---|---|---|
| Precisión/recall | Precisión mínima | Umbral y recall resultante |
| ROC | Recall mínimo (TPR) o FPR máxima | Umbral y la métrica que pagas |

## Resultado (umbral de 90 % de precisión)

TPR = 0.48 y FPR = 0.0053: atrapas el 48 % de los 5 y solo el 0.53 % de los no-5 se cuelan. Es muy exigente: casi sin basura, pero pierdes más de la mitad de los 5.

## AUC

El área bajo la curva compara clasificadores: perfecto = 1 y azar = 0.5.

**Siguiente:** graficar la ROC con el punto, `roc_auc_score` y comparar con `RandomForestClassifier` (usa `predict_proba`).
