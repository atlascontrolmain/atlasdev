# Ejercicio 2 (cap. 2): SVR + RandomizedSearchCV

## 1. Qué cambió respecto al ejercicio 1

Todo el script es igual a `cap02_ej01_svr_grid_search.py` (carga, split, preprocesamiento y pipeline), salvo 3 cambios:

| Líneas | Antes (ej. 1) | Ahora (ej. 2) |
|---|---|---|
| 3–4 | — | `RandomizedSearchCV` y `from scipy.stats import expon, loguniform` |
| 135–139 | Listas de valores en 2 diccionarios | **Distribuciones** en 1 diccionario |
| 141–143 | `GridSearchCV(...)` | `RandomizedSearchCV(..., n_iter=200)` |

## 2. Bloques nuevos

### 2.1 Distribuciones (líneas 135–139)

```python
param_grid = {
        'svr__kernel': ['linear', 'rbf'],
        'svr__C': loguniform(20, 200_000),
        'svr__gamma': expon(scale=1.0),
    }
```

| Llave | Valor | Qué hace |
|---|---|---|
| `svr__kernel` | `['linear', 'rbf']` | Lista: en cada iteración elige una de las dos al azar, con la misma probabilidad. |
| `svr__C` | `loguniform(20, 200_000)` | Sortea `C` entre 20 y 200,000 con distribución **log-uniforme**: cada orden de magnitud (20–200, 200–2,000, 2,000–20,000, 20,000–200,000) tiene la misma probabilidad. Es la versión continua de los saltos ×10. |
| `svr__gamma` | `expon(scale=1.0)` | Sortea `gamma` de una distribución **exponencial** con media 1. Los valores pequeños salen más seguido: ~63 % de las muestras quedan por debajo de 1 y ~10 % por debajo de 0.1. |

- **Un solo diccionario:** aquí ya no hace falta separar `linear` y `rbf`. Cuando sale `linear`, el `gamma` sorteado se ignora, pero como `C` siempre es distinto, no se repiten combinaciones.
- **Lista vs. distribución:** si a una llave le das una lista, elige uno de sus elementos. Si le das una distribución de `scipy.stats`, sortea un valor continuo con su método `.rvs()`.

### 2.2 RandomizedSearchCV (líneas 141–144)

| Argumento | Valor | Qué hace |
|---|---|---|
| estimador | `full_pipeline` | El objeto que se clona y se entrena en cada combinación (preprocesamiento + SVR). |
| `param_distributions` (2.º argumento) | `param_grid` | Las distribuciones de la sección 2.1. |
| `n_iter` | `200` | Número de combinaciones sorteadas: **200 × 3 folds = 600 entrenamientos**. El libro usa 50. |
| `cv` | `3` | Igual que en el ej. 1. |
| `scoring` | `"neg_root_mean_squared_error"` | RMSE en negativo. |
| `random_state` | **no se puso** | Sin él, cada corrida sortea combinaciones distintas y el resultado cambia. |

### 2.3 Qué imprime (líneas 146–147)

| Print | Qué es |
|---|---|
| `best_params_` | Combinación ganadora (`kernel`, `C`, `gamma`), con valores "raros" como `C=157055.1`, porque son sorteados. |
| `-best_score_` | Mejor RMSE de la validación cruzada. |

**Resultado del libro (notebook de Géron, `n_iter=50`):** gana `rbf`, con `C` ≈ 157,000 y `gamma` ≈ 0.26, y un RMSE de ≈ 56–57k. Es bastante mejor que el Grid del ej. 1 (~69.8k).
**Mi resultado:** `__________` (completar)

**Conclusión:** con un número de pruebas parecido, Random encontró un `rbf` con `C` muy alto, fuera de la lista del Grid (que llegaba a `C=1000` para `rbf`). Aun así, el SVR sigue peor que el RandomForest (~47k).

## 3. Conceptos

### 3.1 GridSearchCV vs. RandomizedSearchCV

| | GridSearchCV | RandomizedSearchCV |
|---|---|---|
| Entrada | Listas de valores candidatos | Listas y/o distribuciones (rangos continuos) |
| Qué evalúa | **Todas** las combinaciones de las listas (búsqueda exhaustiva) | `n_iter` combinaciones **muestreadas** al azar |
| Número de pruebas | Producto del tamaño de las listas | `n_iter`, lo fija el usuario |
| Valores intermedios | No, solo los escritos | Sí, cualquiera dentro del rango |
| Costo al agregar un hiperparámetro | Se multiplica | No cambia (sigue siendo `n_iter`) |

La frase de la documentación, *"no se prueban todos los valores de los parámetros, sino que se muestrea un número fijo de configuraciones de las distribuciones especificadas"*, significa lo siguiente: un rango continuo tiene infinitos valores, así que no se puede recorrer completo y se toman `n_iter` muestras.

### 3.2 Por qué Random suele rendir más con el mismo presupuesto

Normalmente solo 1 o 2 hiperparámetros importan mucho. En una cuadrícula de 7 × 6, solo se prueban 7 valores distintos de `C`. Con 42 muestras aleatorias se prueban **42 valores distintos de `C`** y 42 de `gamma`. Random explora mejor el hiperparámetro que sí importa.

### 3.3 Términos

- **Estimator:** en scikit-learn, cualquier objeto con `fit()` (modelo, transformador o pipeline). En el buscador es el primer argumento, lo que se ajusta.
- **`best_estimator_`:** el pipeline ganador, ya reentrenado con los mejores hiperparámetros. Es el que se usa para predecir.

## 4. Mis dudas (y respuestas)

- **¿"Random search" es de RandomForest?** No. Random search = `RandomizedSearchCV`, un **método de búsqueda**. `RandomForestRegressor` es un **modelo**. `HalvingRandomSearchCV` es otra variante de búsqueda (elimina candidatos por rondas) y el ejercicio no la pide.
- **¿Grid/Random search sirven para encontrar las features que menos aportan?** No. Buscan **hiperparámetros**. Las features que aportan poco se ven con `feature_importances_` y se quitan con `SelectFromModel` (ejercicio 3). En `cap02_13` se combinaron las dos cosas, pero quien quitaba features era `SelectFromModel`.
- **¿En Grid ponemos los valores que creemos mejores?** No. Ponemos **candidatos**, y la búsqueda decide cuál es el mejor según el RMSE de validación cruzada.

## 5. Pendientes de limpieza

- Agregar `random_state=42` a `RandomizedSearchCV` para que el resultado sea reproducible.
- Renombrar `param_grid` → `param_distribs` y `grid_search` → `rnd_search`. Funciona igual, pero los nombres actuales confunden.
- Borrar la línea 129 (`housing_prepared`).
- Quitar los imports repetidos o sin uso: `RandomizedSearchCV` (está dos veces, líneas 3 y 25), `LinearSVR`, `RandomForestRegressor`, `GridSearchCV`, `HalvingRandomSearchCV`, `randint`, `cross_val_score`, `root_mean_squared_error`.
