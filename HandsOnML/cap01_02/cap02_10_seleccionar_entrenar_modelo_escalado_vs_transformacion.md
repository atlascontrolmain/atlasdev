# Cap. 2: Escalado vs transformación

**Libro:** Hands-On Machine Learning (Géron), capítulo 2, dataset de vivienda de California
**Fecha:** 5 de diciembre de 2026
**Relacionado:** `HandsOnML/cap02_10_seleccionar_entrenar_modelo.md`

> **Idea central:** la **transformación** (log, raíz, PowerTransformer) cambia la **forma** de una columna con cola larga. El **escalado** (StandardScaler, etc.) pone todas las columnas en el **mismo rango** sin cambiar su forma. Son dos pasos distintos y van en ese orden: imputar → transformar → escalar.

---

## 1. La diferencia

| | Transformación | Escalado |
|---|---|---|
| Qué hace | cambia la forma de la distribución | cambia el rango, no la forma |
| Cuándo | la columna tiene cola larga (sesgada) | las columnas tienen escalas muy distintas |
| Cómo lo detecto | `hist()`: cola jalada a un lado | `describe()`: rangos muy distintos entre columnas |
| Herramientas | `np.log` con `FunctionTransformer`, raíz, `PowerTransformer` (Box-Cox, Yeo-Johnson) | `StandardScaler`, `MinMaxScaler`, `RobustScaler` |
| El orden de los datos | se conserva | se conserva |

## 2. Dónde va en la línea de trabajo

1. **EDA: se decide.** El histograma muestra la cola larga → "a esta columna le va log". `describe()` muestra escalas distintas → "hay que escalar".
2. **Preprocessing: se aplica**, dentro de cada pipeline:

```python
log_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),                            # 1. limpiar
    FunctionTransformer(np.log, feature_names_out="one-to-one"), # 2. transformar
    StandardScaler())                                            # 3. escalar
```

3. **Después de entrenar (si RMSE ≫ MAE):** reviso qué distritos tienen errores grandes. Si encuentro una columna sesgada o con outliers, **regreso** al paso 1/2 y agrego la transformación. Es un ciclo: entrenar → medir → diagnosticar → ajustar el preprocesamiento → volver a entrenar.

**¿Por qué ese orden?**
- Imputar primero: el log y el scaler fallan con NaN.
- Escalar al final: si escalas y luego aplicas log, el log deshace la escala. Además, `StandardScaler` deja valores negativos y el log de un negativo no existe.

## 3. Qué hace el escalado (ejemplo mínimo)

3 distritos, 2 columnas ya limpias:

| Distrito | total_rooms | median_income |
|---|---|---|
| A | 1000 | 2 |
| B | 2000 | 5 |
| C | 3000 | 8 |

En una misma regla, el ingreso queda aplastado en el 0: una diferencia de 1000 cuartos "pesa" muchísimo y una de 3 en ingreso casi no se nota, aunque las dos son igual de grandes **para su propia columna**.

**StandardScaler:** `z = (x − promedio) / desviación estándar`, columna por columna.
- rooms: promedio 2000, desv ≈ 816
- income: promedio 5, desv ≈ 2.45

| Distrito | z rooms | z income |
|---|---|---|
| A | −1.22 | −1.22 |
| B | 0 | 0 |
| C | +1.22 | +1.22 |

El número ya no dice "cuántos cuartos" o "cuántos dólares". Dice **qué tan arriba o abajo del promedio está el distrito en esa columna**. El orden no cambia (A < B < C); solo se quita la ventaja de las unidades.

## 4. Para qué sirve escalar

- **No es para que las columnas "se relacionen" entre sí.** Es para que el modelo las **trate parejo**.
- Sin escalar, `total_rooms` va de ~6 a ~39,000 y `median_income` de 0.5 a 15. Los modelos que miden distancias (KNN, SVM) o que aprenden por gradiente le darían más peso a la columna con números grandes **solo por su tamaño**, no porque importe más.
- Ejemplo: en la distancia entre A y B, antes de escalar ~99.99 % sale de `total_rooms`. Después, cada columna aporta según qué tan distintos son A y B dentro de su propia columna.

## 5. Qué se escala y qué no

- **Sí:** columnas numéricas (features).
- **Normalmente no:** las del one-hot (ya son 0 y 1). Por eso `cat_pipeline` no tiene scaler.
- **No necesitan:** las similitudes de cluster, que ya salen entre 0 y 1 por el `rbf_kernel`.
- **El target (`median_house_value`) no pasa por `preprocessing`**, que solo toca X. Si el target está sesgado, se transforma envolviendo al modelo:

```python
from sklearn.compose import TransformedTargetRegressor
model = TransformedTargetRegressor(LinearRegression(),
                                   func=np.log, inverse_func=np.exp)
# entrena con log(precio) y regresa predicciones en USD
```

## 6. Outliers: otra tarea (limpieza)

Transformar y escalar no es lo mismo que tratar outliers. Para outliers: quitarlos, toparlos o usar `RobustScaler`, que usa mediana y rango intercuartil y los aguanta mejor que `StandardScaler`.

## 7. Resumen en una línea por paso

| Paso | Pregunta que responde |
|---|---|
| Limpieza | ¿Faltan valores o hay outliers? |
| Transformación | ¿La columna tiene cola larga? |
| Escalado | ¿Las columnas están en rangos muy distintos? |
| Fit (solo train) | aprende medianas, promedios, desviaciones |
| Transform | aplica esos mismos números a cualquier dato nuevo, sin volver a aprender |
