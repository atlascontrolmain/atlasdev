# cap03_08_curva_roc2_metricas_npv_pr: ROC vs. Precision-Recall y NPV (parte 2)

Continúa [cap03_08_curva_roc.md](cap03_08_curva_roc.md). Todo parte de una matriz de confusión **para un umbral dado**.

## Métricas base

| Métrica | Fórmula | Significa |
|---|---|---|
| **Sensibilidad / Recall / TPR** | TP / (TP + FN) | De los positivos reales, cuántos detectaste |
| **Especificidad / TNR** | TN / (TN + FP) | De los negativos reales, cuántos descartaste bien |
| **FPR** (1 − especificidad) | FP / (FP + TN) | Tasa de falsas alarmas sobre el total de negativos |
| **Precisión / PPV** | TP / (TP + FP) | De los que marcaste positivos, cuántos sí lo son |
| **NPV / VPN** | TN / (TN + FN) | De los que marcaste negativos, cuántos están realmente libres de la condición |

Recall, especificidad y FPR parten de los **reales** (filas). PPV y NPV parten de lo que **dijo el modelo** (columnas).

## Diferencias clave: ROC vs. Precision-Recall

| Aspecto | Curva ROC | Curva Precision-Recall |
|---|---|---|
| Ejes | Y: TPR (recall) · X: FPR (1 − especificidad) | Y: precisión (PPV) · X: recall (TPR) |
| Uso de TN | Sí (dentro de FPR) | No (ni precisión ni recall usan TN) |
| Clases desbalanceadas | Puede inflar el desempeño percibido | Más informativa sobre la clase minoritaria |
| Línea base (azar) | Diagonal, AUC = 0.5 | Línea horizontal ≈ prevalencia π |
| Dependencia de la prevalencia | Sus ejes no cambian con π | La precisión sí depende de π |

## Por qué el NPV importa junto a estas curvas

Ninguna de las dos curvas grafica el NPV en sus ejes, pero en evaluación clínica o de tamizaje (donde el desbalance es la norma) se revisa en paralelo.

**Dependencia de la prevalencia (π).** Por Bayes, PPV y NPV cambian si cambia la prevalencia poblacional, aunque la sensibilidad y la especificidad del modelo no cambien:

```
                  Sensibilidad · π
PPV = ───────────────────────────────────────────
      Sensibilidad · π + (1 − Especificidad)(1 − π)

                  Especificidad · (1 − π)
NPV = ───────────────────────────────────────────
      Especificidad · (1 − π) + (1 − Sensibilidad) · π
```

## Regla práctica de decisión

| Situación | Qué priorizar |
|---|---|
| El costo de un **falso positivo** es alto (biopsias, alertas frecuentes) | Precisión / PPV y la curva PR |
| El costo de un **falso negativo** es inaceptable (descartar una patología grave en *screening*) | Recall alto y NPV alto en el umbral operativo elegido |
| Comparas discriminación global entre cohortes con distinta prevalencia, sin fijar aún un umbral | ROC-AUC como referencia, pero reporta también PR-AUC y métricas a umbral fijo (PPV, NPV, sensibilidad, especificidad) |

## Conexión con el script

En nuestro dígito 5 la clase positiva es minoritaria (≈ 9 %), así que la línea base de la curva PR sería ≈ 0.09 y no 0.5. Con eso en mente, la ROC y su AUC se ven mejor de lo que pueden ser en la PR: por eso en `cap03_09` miraremos las dos.
