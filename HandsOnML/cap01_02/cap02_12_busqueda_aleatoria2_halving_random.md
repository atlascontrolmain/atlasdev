# Cap. 2: Búsqueda por rondas (HalvingRandomSearchCV)

**Libro:** Hands-On Machine Learning (Géron), capítulo 2, dataset de vivienda de California
**Fecha:** 10 de diciembre de 2026
**Script:** `HandsOnML/cap02_12_busqueda_aleatoria2_halving_random.py` (sugerido)
**Va con:** `cap02_12_busqueda_aleatoria.md` (Grid vs Random)

> ## ⏰ PENDIENTE: armar este script
> - [ ] Crear `cap02_12_busqueda_aleatoria2_halving_random.py` copiando la parte base (datos, split, `preprocessing`, `full_pipeline`) de tu script de Random/Grid.
> - [ ] Pegar el código de la sección 4.
> - [ ] Correrlo y anotar: cuántas rondas hizo, cuántos candidatos por ronda, mejor RMSE.
> - [ ] Comparar ese RMSE y el tiempo contra tu `GridSearchCV` y tu `RandomizedSearchCV`.

> **Idea central:** un torneo por rondas. Muchas combinaciones compiten con **pocos datos** (barato); solo las mejores pasan a rondas con **más datos**. Las malas se eliminan cuando todavía eran baratas.

---

## 1. Términos

| Término | Qué es |
|---|---|
| **Candidato** | 1 **combinación** de hiperparámetros (no un valor suelto). Ej.: `n_clusters=8, max_features=6` |
| **Recursos** | cuánto le das para entrenar. Por defecto: **cuántos distritos**. También puede ser número de árboles (`n_estimators`) o épocas en redes neuronales |
| **`factor`** | cada ronda se queda con 1 de cada `factor` candidatos y les da `factor` veces más datos. Default: 3 |
| **Halving** | "partir a la mitad": eliminar candidatos en cada ronda (con `factor=3` se queda 1 de cada 3, no la mitad) |
| **Grid / Random en el nombre** | solo dice cómo se eligen los candidatos de la ronda 1: de una lista o al azar |

## 2. La analogía (pasteles)

Tienes 27 recetas y quieres la mejor.
1. Hornea las 27 como **cupcakes**. Quédate con las **9** mejores.
2. Hornea esas 9 como **pasteles medianos**. Quédate con **3**.
3. Hornea esas 3 como **pasteles completos**. Elige **1**.

| Pasteles | Machine Learning |
|---|---|
| Receta | combinación de hiperparámetros (candidato) |
| Tamaño del pastel | cuántos distritos usas para entrenar |
| Cupcake | ~611 distritos |
| Pastel completo | los 16,512 distritos |
| Probarlo | validación cruzada (RMSE) |

## 3. La versión real, paso a paso, con tus datos

**Paso 0. Generar candidatos.** Random sortea 27 combinaciones de tus 2 hiperparámetros:
- C1 = `n_clusters=8, max_features=6`
- C2 = `n_clusters=40, max_features=3`
- … hasta C27

| Ronda | Candidatos | Distritos por candidato | Qué pasa |
|---|---|---|---|
| 1 | 27 | ~611 | 27 RMSE → se quedan los **9** mejores; 18 eliminados |
| 2 | 9 | ~1,834 (×3) | 9 RMSE → se quedan **3** |
| 3 | 3 | ~5,504 (×3) | 3 RMSE → gana el de menor RMSE |
| Final | 1 | 16,512 (todos) | el ganador se reentrena y queda en `best_estimator_`, igual que en Grid |

En cada ronda se usa validación cruzada, como siempre.

**Por qué ahorra:** los 18 malos solo se entrenaron con 611 distritos, nunca con 16,512. Ese ahorro sirve para ir más rápido o para meter más candidatos con el mismo tiempo ("explorar un espacio más grande").

**Riesgo:** un candidato que solo brilla con muchos datos puede verse mal con 611 y quedar eliminado en la ronda 1. Es ahorro, no garantía.

## 4. Código para tu script

```python
from sklearn.experimental import enable_halving_search_cv  # obligatorio: es experimental
from sklearn.model_selection import HalvingRandomSearchCV
from scipy.stats import randint

param_distribs = {'preprocessing__geo__n_clusters': randint(low=3, high=50),
                  'random_forest__max_features': randint(low=2, high=20)}

halving = HalvingRandomSearchCV(
    full_pipeline, param_distribs,
    n_candidates=27, factor=3, cv=3,
    scoring='neg_root_mean_squared_error', random_state=42)
halving.fit(housing, housing_labels)

print(halving.best_params_)
print(-halving.best_score_)          # mejor RMSE (sale negativo, por eso el -)
print(halving.n_candidates_)         # candidatos por ronda, ej. [27, 9, 3]
print(halving.n_resources_)          # distritos por ronda, ej. [611, 1833, 5499]
```

| Pieza | Qué hace |
|---|---|
| `enable_halving_search_cv` | "desbloquea" las clases Halving; sin esta línea el import truena |
| `full_pipeline`, `param_distribs` | los mismos de tu script de Random |
| `n_candidates=27` | cuántas combinaciones en la ronda 1 |
| `factor=3` | 1 de cada 3 pasa de ronda, con 3 veces más datos |
| `n_candidates_`, `n_resources_` | te dejan **ver** las rondas: cuántos candidatos y cuántos datos hubo en cada una |

Los números exactos de `n_resources_` pueden variar un poco; scikit-learn los calcula solo.

## 4b. Variante: usar ÁRBOLES como recurso (sesión del 10 dic, noche)

Tu intento salió del ejemplo de la documentación (`resource='n_estimators'`). Versión corregida:

```python
param_distribs = {"preprocessing__geo__n_clusters": randint(3, 51),   # ojo: sin la ' de más; None no vale
                  "random_forest__max_features": randint(2, 11)}

rnd_search = HalvingRandomSearchCV(full_pipeline, param_distributions=param_distribs,
                                   resource='random_forest__n_estimators',
                                   n_candidates=9, min_resources='exhaust', max_resources=90,
                                   cv=3, random_state=42, n_jobs=-1,
                                   scoring='neg_root_mean_squared_error', verbose=1)
```

- Probado con datos de prueba: candidatos `[9, 3, 1]`, árboles `[10, 30, 90]`.
- Con `max_resources=10` (tu primer intento) el ganador solo tenía 9 árboles y la ronda 1 comparaba bosques de 1 árbol.
- **Cómo elegir los números (hacia atrás, `factor=3`):** árboles finales ~100 → usa 90 (se divide exacto entre 9); candidatos = potencia de 3 (9 → 3 rondas); 90 ÷ 3 = 30 ÷ 3 = 10.
- **Cómo sé que "se ve bien":** final ~100 árboles; inicio ≥10 árboles; 9 a 27 candidatos.
- **Versión con distritos (más simple):** quita `resource` y `max_resources`; usa `n_candidates=27, factor=3, min_resources='exhaust'` → distritos `[611, 1833, 5499, 16497]`.

> ⏰ **Pendiente:** "corrida de prueba": correr con `verbose=1` y `housing.iloc[:1000]` para ver el torneo en segundos, leer la salida y ajustar perillas.

## 5. Mis dudas

| Mi duda | Respuesta |
|---|---|
| ¿Hay 27 valores para evaluar? | Son 27 **combinaciones** (candidatos), no valores. |
| ¿Se evalúan todos pero con recursos limitados? | Sí, en la ronda 1. Luego solo los mejores reciben más recursos. |
| ¿Qué son los "recursos limitados"? | Por defecto, entrenar con una parte pequeña de los distritos. |
| ¿Qué regresan `best_params_`, `best_score_`, `best_estimator_`? | Receta ganadora, su RMSE (negativo) y el modelo ya entrenado. |
| ¿Qué regresan `n_candidates_` y `n_resources_`? | Cuántos compitieron y cuánto recurso tuvo cada uno, por ronda. Sirven para detectar configuraciones que no truenan pero dan malos resultados. |
| ¿Cómo supiste 9 y 90? | Prueba y error (correr, mirar las listas, ajustar) o cálculo hacia atrás dividiendo entre 3. |
