# Cap. 2: Búsqueda aleatoria (RandomizedSearchCV)

**Libro:** Hands-On Machine Learning (Géron), capítulo 2, dataset de vivienda de California
**Fecha:** 10 de diciembre de 2026
**Script:** `HandsOnML/cap02_12_busqueda_aleatoria.py` (sugerido; aún sin escribir)
**Gráfico interactivo de la sesión:** [Grid vs Random](https://claude.ai/artifact/MzQiJ5VnFdEEERhYHtjk2n)

> **Idea central:** `GridSearchCV` prueba **todas** las combinaciones de los valores que tú escribes. `RandomizedSearchCV` prueba **un número fijo** de combinaciones (`n_iter`, lo eliges tú), sorteando cada hiperparámetro dentro de un **rango**. Con el mismo presupuesto de tiempo, explora **más valores distintos** de cada hiperparámetro.

---

## 1. ¿Para qué sirve afinar hiperparámetros?

- Para bajar el **RMSE de validación cruzada** (no el de entrenamiento: bajarlo es fácil y lleva a overfitting, como el árbol con RMSE 0.0).
- **Hiperparámetro:** perilla que tú fijas *antes* de entrenar (`n_clusters`, `max_features`). El modelo no la aprende.
- En tu grid del script anterior eran dos: `preprocessing__geo__n_clusters` y `random_forest__max_features`.

## 2. Vocabulario que se cruzó en la sesión

| Término | Qué es | Ejemplo |
|---|---|---|
| **Prueba / iteración** | 1 combinación de hiperparámetros | `n_clusters=8, max_features=6` |
| **`n_iter`** | cuántas pruebas hace Random (lo eliges tú) | `n_iter=10` |
| **`cv`** | cuántas veces se entrena **cada** prueba (pliegues) | `cv=3` |
| **Entrenamientos totales** | pruebas × `cv` | 10 × 3 = 30 |
| **Hiperparámetro discreto** | solo valores sueltos o enteros | `n_clusters` = 5, 6, 7 (no existe 6.5) |
| **Hiperparámetro continuo** | cualquier valor dentro de un rango | tasa de aprendizaje 0.0013 |

## 3. Grid vs Random, lado a lado

| | GridSearchCV | RandomizedSearchCV |
|---|---|---|
| Qué le das | **listas** de valores: `[5, 8, 10]` | **rangos** (distribuciones): `randint(3, 50)` |
| Cuántas pruebas | producto de las listas (3×3 = 9; 10×10 = 100) | **`n_iter`**, tú lo fijas |
| Valores distintos de cada hiperparámetro | solo los que escribiste | hasta `n_iter` valores distintos |
| Agregar un hiperparámetro con 10 valores | tiempo **×10** | tiempo **igual** |
| 6 hiperparámetros × 10 valores | 10⁶ = **1,000,000** pruebas | las que tú digas |
| ¿Aprende de pruebas anteriores? | No | No (cada sorteo es independiente) |
| Reproducible | Sí | Sí, con `random_state=42` |

**Las combinaciones se multiplican, no se suman:** `a=[1,2,3]`, `b=[x,y,z]` → 3×3 = **9** (1x, 1y, 1z, 2x…), no 3+3 = 6.

## 4. ¿Por qué Random suele ganar? (el gráfico)

Ejemplo: 2 hiperparámetros, pero **solo A importa**; B casi no cambia el RMSE.

- **Grid 5×5 = 25 pruebas** → los puntos forman **5 columnas**. Los 5 puntos de una columna tienen el **mismo A** y solo cambian B. Como B no importa, dan casi el mismo RMSE: **son 1 prueba repetida 5 veces**.
  - Grid explora solo **5 valores de A**. **20 de 25 pruebas se desperdician.**
  - El desperdicio **no** son las otras columnas (había que probarlas para saber que eran malas); está **dentro** de cada columna.
- **Random con `n_iter=25`** → cada punto cae en su propia columna → **25 valores distintos de A** → más chance de caer en la **zona buena**.

**Cómo leer el gráfico:**
- **Puntos grandes:** cada combinación. Horizontal = A, altura = B.
- **Rayitas abajo:** la "sombra" de cada punto sobre el eje A (qué A se probó).
- **Curva de arriba:** RMSE según A. **Más abajo = menor RMSE = mejor.**
- **Zona buena (amarilla):** rango de A donde el RMSE es mínimo (el fondo del valle).
- **Círculo con anillo:** la mejor combinación que encontró cada método.

**No es garantía, es probabilidad:** si el 5% de las combinaciones son "muy buenas", con 60 sorteos la probabilidad de caer al menos una vez ahí es 1 − 0.95⁶⁰ ≈ **95%**. Grid, si la zona buena cae entre tus valores, nunca la toca.

## 5. El código del libro

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint

param_distribs = {'preprocessing__geo__n_clusters': randint(low=3, high=50),
                  'random_forest__max_features': randint(low=2, high=20)}

rnd_search = RandomizedSearchCV(
    full_pipeline, param_distributions=param_distribs, n_iter=10, cv=3,
    scoring='neg_root_mean_squared_error', random_state=42)
rnd_search.fit(housing, housing_labels)
```

| Pieza | Qué hace |
|---|---|
| `full_pipeline` | el mismo pipeline con nombres del script de Grid |
| `randint(low=3, high=50)` | sortea un **entero** entre 3 y 49 (`high` no se incluye) |
| `param_distributions=` | en Random se pasan **rangos**, no listas |
| `n_iter=10` | 10 combinaciones sorteadas |
| `cv=3` | cada una se entrena 3 veces → **30 entrenamientos** |
| `random_state=42` | el sorteo sale igual cada vez que corres el script |
| `rnd_search.best_params_` / `best_estimator_` | igual que en Grid: el ganador, ya reentrenado |
| `rnd_search.cv_results_` | la tabla de resultados, igual que `cv_res` en Grid |

### Cómo elegir la distribución (sección bonus del Colab)

La distribución = **qué valores salen más seguido** en el sorteo (un "dado cargado" o no).

| Distribución | Tipo | Cuándo | Ejemplo |
|---|---|---|---|
| `randint(a, b+1)` | discreto | todos los enteros de a a b igual de probables (`b+1` porque el límite de arriba no se incluye) | `n_clusters` de 3 a 50 |
| `uniform(loc=a, scale=b-a)` | continuo | igual que `randint` pero con decimales; sale de `a` a `a+scale` | una fracción entre 0.1 y 0.9 |
| `geom(1/scale)` | discreto | sabes más o menos el tamaño (≈`scale`), pero quieres que a veces salgan valores mucho menores o mayores | `scale=1000`: la mayoría cerca de 1000, ~10% < 100, ~10% > 2300 |
| `expon(scale=scale)` | continuo | lo mismo que `geom` pero con decimales; `scale` = el promedio | valores alrededor de 0.5, a veces muy chicos o grandes |
| `loguniform(a, b)` | continuo | **no tienes idea** del orden de magnitud: cada salto ×10 tiene la misma probabilidad | tasa de aprendizaje entre 0.01 y 100 |

**Por qué importa `loguniform`:** entre 0.01 y 100 hay 4 "pisos" (0.01–0.1, 0.1–1, 1–10, 10–100).
- `loguniform`: **25%** de los sorteos en cada piso.
- `uniform`: **~90%** cae entre 10 y 100; los pisos chicos casi nunca se prueban.
- **Puente biomédico:** es la misma idea que el **pH**: de pH 3 a pH 4 hay un salto ×10 de concentración, igual que de 4 a 5.

**Cada hiperparámetro lleva UNA distribución**, según sea discreto o continuo. Se pueden mezclar en el mismo diccionario.

```python
from scipy.stats import randint, uniform, geom, expon, loguniform

# Random Forest: parejo + tamaño aproximado
param_distribs = {
    'preprocessing__geo__n_clusters': randint(3, 51),          # discreto, parejo: 3 a 50
    'random_forest__max_samples':     uniform(loc=0.5, scale=0.5),  # continuo, parejo: 0.5 a 1.0
    'random_forest__n_estimators':    geom(1 / 100),           # discreto, ~100 árboles
}

# SVR (ejercicios del cap. 2): no sabes la escala
svr_pipeline = Pipeline([("preprocessing", preprocessing), ("svr", SVR())])
param_distribs_svr = {
    'svr__kernel': ['linear', 'rbf'],          # una lista también vale: sortea parejo
    'svr__C':      loguniform(20, 200_000),    # continuo, sin idea de la escala
    'svr__gamma':  expon(scale=1.0),           # continuo, ~1 en promedio
}
```

**Ejemplos "reales" (muestras generadas con scipy, `random_state=42`):**

| Distribución | Problema | Código | 8 sorteos |
|---|---|---|---|
| `randint` | KNN que clasifica latidos de ECG: ¿cuántos vecinos? | `randint(1, 31)` | 7, 20, 29, 15, 11, 8, 29, 21 |
| `uniform` | CNN de ATLAS: ¿qué % de neuronas apagar (dropout)? | `uniform(0.1, 0.4)` → 0.1 a 0.5 | 0.25, 0.48, 0.39, 0.34, 0.16, 0.16, 0.12, 0.45 |
| `geom` | Modelo de reingreso hospitalario: ¿cuántos árboles? (~200) | `geom(1/200)` | 94, 601, 263, 183, 34, 34, 12, 402 |
| `expon` | Ese mismo modelo (boosting): tasa de aprendizaje (~0.1) | `expon(scale=0.1)` | 0.047, 0.301, 0.132, 0.091, 0.017, 0.017, 0.006, 0.201 |
| `loguniform` | Regresión logística para cáncer de mama: fuerza `C` (ni idea si 0.001 o 1000) | `loguniform(0.001, 1000)` | 0.18, 506, 24.7, 3.9, 0.0086, 0.0086, 0.0022, 157 |

- Con `loguniform`, ~50% de los sorteos caen debajo de 1. Con `uniform(0.001, 1000)` solo ~0.1%.
- **Par 1 (randint + uniform):** CNN de ATLAS con `n_capas: randint(2, 7)` y `dropout: uniform(0.1, 0.4)` → combinaciones como (5, 0.13), (6, 0.41), (4, 0.28).
- **Par 2 (geom + expon):** boosting para días de estancia con `n_estimators: geom(1/200)` y `learning_rate: expon(scale=0.1)` → (94, 0.201), (601, 0.017), (263, 0.091).


### Variantes: `HalvingGridSearchCV` y `HalvingRandomSearchCV`

Un torneo por rondas. Ejemplo con pasteles: tienes 27 recetas.
1. Hornea las 27 como **cupcakes**. Quédate con las **9** mejores.
2. Hornea esas 9 como **pasteles medianos**. Quédate con **3**.
3. Hornea esas 3 como **pasteles completos**. Elige **1**.

Las malas se eliminan cuando todavía eran baratas.

| Pasteles | Machine Learning |
|---|---|
| Receta | combinación de hiperparámetros ("candidato") |
| Tamaño del pastel | "recursos": cuántos datos usas para entrenar (por defecto) |
| Cupcake | entrenar con pocos distritos (~600) |
| Pastel completo | entrenar con los 16,512 distritos |
| Probarlo | validación cruzada (RMSE) |

- **"Grid" o "Random" en el nombre** = cómo se eligen los candidatos de la ronda 1 (de una lista o al azar).
- **Otros "recursos" posibles:** número de árboles (`n_estimators`) o épocas en redes neuronales.
- **Ahorro con tus datos** (27 → 9 → 3 → 1, datos ×3 por ronda): ~66 mil distritos procesados vs ~446 mil normal (≈7 veces menos).
- **Riesgo:** un candidato que solo brilla con muchos datos puede quedar eliminado en la ronda 1.
- **Código:** son experimentales; antes de importarlas: `from sklearn.experimental import enable_halving_search_cv`.

## 6. Cómo decidir en tu propio proyecto

**`n_iter`:** no hay número correcto; depende de tu tiempo.
- Empieza con 10 a 20. Mira resultados.
- Si el mejor sale en la orilla del rango, amplía el rango hacia ese lado. Si tienes tiempo, sube `n_iter`.

**`cv` (pliegues):** el default de scikit-learn es **5**. El autor usó 3 por velocidad (el bosque es lento).

| Situación | `cv` |
|---|---|
| Muchos datos o modelo lento | 3 |
| Caso normal | **5** (empieza aquí) |
| Pocos datos (ej. 300 pacientes) | 10 |

Más pliegues = estimación más confiable del RMSE, pero más tiempo.

**Puente biomédico:** si un paciente tiene varias muestras (varios ECG), separa los pliegues **por paciente** con `GroupKFold`. Si no, el modelo "ve" al mismo paciente en entrenamiento y validación y el RMSE sale falsamente bueno.

**Lo que se usa en la industria:** optimización bayesiana (librería **Optuna**): sí aprende de las pruebas anteriores y dirige las siguientes hacia la zona buena.

## 7. Mis dudas de la sesión (y respuestas)

| Mi duda | Respuesta |
|---|---|
| Si Grid evalúa *todas* las combinaciones, ¿cómo va a ser mejor Random? | Grid no prueba "todas las posibles", solo todas las **de los valores que tú escribiste**. Random cubre valores que tú no listaste. |
| ¿El número fijo de Random es aleatorio? | No. `n_iter` lo eliges tú; lo aleatorio son los **valores** de cada prueba. |
| ¿Qué es continuo y discreto? | Discreto: valores sueltos (`n_clusters` = 5, 6, 7). Continuo: cualquier valor en un rango (0.0013). |
| ¿Todo esto es para bajar el RMSE? | Sí, el de **validación cruzada**, no el de entrenamiento. |
| Si Random considera más valores, ¿no tarda más? | No necesariamente. Tiempo ≈ pruebas × `cv`, y las pruebas las fijas tú. Tu Grid: 15 × 3 = 45 entrenamientos; Random `n_iter=10`: 30. |
| ¿Quién dice que `n_iter` está bien? | Tú, según tu tiempo (ver sección 6). |
| ¿"Pruebas" se refiere a `cv`? | No. Prueba = combinación. Cada combinación se entrena `cv` veces. |
| ¿Por qué `cv=3`? ¿Cuántos pliegues pongo yo? | El autor lo bajó por velocidad; el default es 5 (ver tabla de la sección 6). |
| En el ejemplo de 6 hiperparámetros × 10 valores, ¿son 6×10×3 = 180? | No: se multiplican → 10⁶ = 1,000,000 combinaciones (× 3 pliegues = 3 millones de entrenamientos). |
| ¿"No hará ninguna diferencia" significa que Random no puede probar más valores? | Significa que agregar un hiperparámetro inútil **no aumenta el tiempo** de Random (el tiempo lo fija `n_iter`), mientras que en Grid lo multiplica ×10. |
| ¿Random se salta las combinaciones que dieron peor resultado? | No. Es "a ciegas"; cada sorteo es independiente. El que sí aprende es la optimización bayesiana (Optuna). |
| Si depende de un sorteo, ¿cómo garantiza un mejor resultado? | No lo garantiza; es muy probable (≈95% con 60 sorteos para caer en el mejor 5%). |
| ¿9 pruebas es `cv=9`? | No, 9 pruebas = `n_iter=9`. |
| (Gráfico) ¿Qué son los puntos de la fila de arriba? | No son de la cuadrícula: son la **curva de RMSE**. Más abajo = mejor. |
| ¿Los 5 puntos en la zona buena son 5 valores distintos? | No. Mismo A, 5 valores distintos de B. |
| ¿El círculo es una respuesta o solo representativo? | Es la mejor de todas, pero los 5 de esa columna casi empatan porque B casi no importa. |
| ¿Qué es el desperdicio? | Los puntos repetidos **dentro** de cada columna (20 de 25), no las otras columnas. |
| ¿El tope de Grid son 25 y Random las que yo quiera? | Grid hace **exactamente** el producto de tus listas (25 era el ejemplo). Random hace `n_iter`. |
| ¿Cómo funcionan las búsquedas Halving? | Por rondas: muchos candidatos con pocos datos, los mejores pasan a rondas con más datos (ejemplo de los pasteles, sección 5). |

## 8. Siguiente paso

- Escribir `cap02_12_busqueda_aleatoria.py` con el código de la sección 5 y comparar su mejor RMSE contra el de tu Grid.
- Después: analizar el mejor modelo (importancia de cada columna) y evaluar con el **test set**.
