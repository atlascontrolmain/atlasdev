# Cap. 2 · Evalúa tu sistema en el conjunto de prueba + guardar y cargar el modelo

**Scripts:**
- `cap02_14_evaluar_conjunto_prueba.py` (script principal: entrena, evalúa en test y guarda el modelo)
- `cap02_14_evaluar_conjunto_prueba2_cargar_modelo.py` (script de carga: carga el modelo y predice)

**Archivos relacionados:**
- Molde general para entrenar cualquier modelo: [`cap02_16_molde_entrenar_modelo.md`](cap02_16_molde_entrenar_modelo.md)
- Pasos para mandar un modelo a producción: [`cap02_15_pasos_produccion.md`](cap02_15_pasos_produccion.md)

---

## 1. Qué hicimos en esta sesión

1. Evaluamos el modelo final (el mejor de la búsqueda de hiperparámetros) en el **test set**, que estaba apartado desde el inicio del capítulo.
2. Calculamos un **intervalo de confianza del 95 %** para ese error.
3. **Guardamos** el modelo entrenado en un archivo (`rf_v1_9k.pkl`).
4. Lo **cargamos** desde otro script y lo usamos para predecir, **sin volver a entrenar**.

---

## 2. Evaluar en el test set

### Teoría
El test set es el "examen final". Hasta ahora todo se midió con validación cruzada sobre el train. El test responde una sola pregunta: **¿qué tan bien le va al modelo con datos que nunca vio?**

```python
X_test = strat_test_set.drop("median_house_value", axis=1)
y_test = strat_test_set["median_house_value"].copy()

final_predictions = final_model.predict(X_test)   # solo predict, NUNCA fit
final_rmse = root_mean_squared_error(y_test, final_predictions)
print(final_rmse)
```

| Pieza | Qué es |
|---|---|
| `X_test` | Features del test, sin el precio |
| `y_test` | Precio real de cada distrito del test (las respuestas del examen) |
| `final_model.predict(X_test)` | El pipeline completo transforma `X_test` con lo que **aprendió del train** y predice. No aprende nada nuevo |
| `final_rmse` | En promedio, cuántos dólares se equivoca el modelo con datos nuevos |

### ⚠️ Sobreajustar al test set (mi duda principal)
**Lo que yo creía:** que correr el script varias veces, con la evaluación del test incluida, ya causaba sobreajuste.

**Lo correcto:** **no.** Correr el script N veces no cambia nada: el modelo y las predicciones salen iguales (`random_state=42`).

El sobreajuste al test pasa cuando **usas el resultado del test para cambiar el modelo**. Por ejemplo: ves 43k, no te gusta, mueves hiperparámetros o features y vuelves a evaluar. Ahí el test ya te está "enseñando" y deja de ser un examen sorpresa. El número que reportes va a salir más optimista de lo real.

> **Regla:** puedes **mirar** el test las veces que quieras. Lo que no debes hacer es **decidir** con él.

Cambiar el train de 9,000 filas al dataset completo **no** es "decidir con el test", porque el motivo es el tiempo de cómputo y no el resultado.

---

## 3. Intervalo de confianza del 95 %

### Teoría
El RMSE del test es **un solo número** sacado de **un solo** test set. Si tuvieras otro test set del mismo tamaño, saldría un poco distinto. El intervalo responde: **¿entre qué valores caería el RMSE muy probablemente?**

**Bootstrap** (lo que hace `stats.bootstrap`):
1. Toma los errores al cuadrado de cada distrito del test.
2. Arma miles de "test sets falsos" sacando errores al azar **con reemplazo** (uno puede salir repetido).
3. Calcula el RMSE de cada uno.
4. Se queda con el rango donde cae el 95 % central de esos RMSE.

```python
from scipy import stats

def rmse(squared_errors):
    return np.sqrt(np.mean(squared_errors))

confidence = 0.95
squared_errors = (final_predictions - y_test) ** 2
boot_result = stats.bootstrap([squared_errors], rmse,
                              confidence_level=confidence, random_state=42)
rmse_lower, rmse_upper = boot_result.confidence_interval
```

| Pieza | Qué es |
|---|---|
| `squared_errors` | Error al cuadrado de **cada** distrito (un arreglo, no un número) |
| `rmse(...)` | La función que bootstrap le aplica a cada "test set falso" |
| `[squared_errors]` | Va entre corchetes porque `bootstrap` espera una lista de muestras |
| `confidence_interval` | Devuelve `(límite_inferior, límite_superior)` |

- No toca el modelo; solo usa las mismas `final_predictions`. Por eso va **en el mismo script**, después de la evaluación.

### Mis resultados vs. el libro

| | Train usado | RMSE test | IC 95 % |
|---|---|---|---|
| Libro (Colab) | completo | 41,424 | 39,574 – 43,779 |
| **Yo** | `iloc[:9000]` | **43,471** | **41,548 – 45,682** |

Sale un poco peor porque el modelo vio menos datos. Es lo esperado.

> Ojo: son **9,000 filas** (distritos) con todas sus columnas, no "9000×9000".

---

## 4. Guardar y cargar el modelo

### La idea
Entrenas **una vez**, guardas el modelo en un archivo y de ahí en adelante solo **cargas y predices**. Lo que te ahorras es todo el entrenamiento y la búsqueda de hiperparámetros: minutos contra 1 segundo.

> Analogía: el `.pkl` es como una **partida guardada** de un videojuego. Guarda tu progreso, pero necesitas el juego instalado para abrirla.

### Por qué hay que repetir mis funciones y mi clase en el script de carga
1. **El script 2 nunca abre el script 1.** Cuando el script 1 termina, todo lo que estaba en memoria (RAM) se borra. Lo único que sobrevive es el `.pkl`.
2. **El `.pkl` guarda los valores aprendidos, pero NO el código.** Por cada pieza guarda:
   - los números aprendidos: cortes de cada árbol, los 10 centros de KMeans, `gamma`, medias del scaler…
   - una **etiqueta con el nombre del tipo**: `sklearn.ensemble.RandomForestRegressor`, `__main__.ClusterSimilarity`, `__main__.column_ratio`…
3. **`joblib.load` lee cada etiqueta y va a buscar ese tipo:**
   - `sklearn.…` → lo encuentra en sklearn, que está instalado en mi `.envs`. ✅
   - `__main__.ClusterSimilarity` → `__main__` = "el script que se está ejecutando **ahora**" (el script 2). Si no la definí ahí, truena:
     ```
     AttributeError: Can't get attribute 'ClusterSimilarity' on <module '__main__'>
     ```
4. **El código hace falta para predecir:** `predict()` ejecuta `ClusterSimilarity.transform()` → `rbf_kernel(X, centros, gamma)`. Los **centros** vienen en el `.pkl`; la **fórmula** está en el código.

> En corto: el `.pkl` trae los **ingredientes ya medidos**; la **receta** tiene que estar en la cocina donde vas a cocinar (el script 2).

**Regla para saber qué es "código propio":** si lo escribí yo (con `def` o `class`) **y** vive dentro del modelo guardado, va en el script de carga.

**Para no copiarlo en cada script:** pasarlo a un archivo aparte (ej. `transformadores.py`) y en ambos scripts hacer `from transformadores import ...`.

---

## 5. Qué va en cada script

### Script principal (entrenar)

| Bloque | Qué se pone |
|---|---|
| 1. Imports | Librerías de datos, sklearn y `joblib` / `Path` |
| 2. Código propio | Mis funciones y clases (en este caso: `column_ratio`, `ratio_name`, `ClusterSimilarity`) |
| 3. Datos | Función para cargar el dataset (en este caso: `load_housing_data`) |
| 4. Split + X / y | Apartar el test; separar features y etiqueta del train |
| 5. Preprocessing | Transformadores → pipelines por tipo de columna → `ColumnTransformer` |
| 6. Pipeline completo + búsqueda + fit | Preprocessing + modelo, dentro de la búsqueda de hiperparámetros, y `.fit()` |
| 7. Mejor modelo + evaluación | `best_estimator_`, RMSE en test, intervalo de confianza |
| 8. Guardar | `MODEL_PATH` + `joblib.dump` (en este caso: `rf_v1_9k.pkl`) |

### Script de carga (usar)

| Bloque | Qué se pone |
|---|---|
| 1. Imports | `joblib`, `Path`, `pandas` + las librerías que use mi código propio (en este caso: `numpy`, `KMeans`, `BaseEstimator`, `TransformerMixin`, `rbf_kernel`) |
| 2. Código propio | **Todo lo que escribí con `def` o `class` y metí dentro del pipeline:** funciones de `FunctionTransformer` (en este caso: `column_ratio`, `ratio_name`) y clases de transformadores propios (en este caso: `ClusterSimilarity`). **No cuenta** lo que usé fuera del pipeline, como `load_housing_data` |
| 3. Ruta | La misma ruta del archivo guardado (en este caso: `rf_v1_9k.pkl`) |
| 4. Cargar modelo | `joblib.load(ruta)` |
| 5. Datos nuevos | Con las mismas columnas que la X del entrenamiento, sin la etiqueta (en este caso: `housing` sin `median_house_value`) |
| 6. Predecir | `.predict(datos)` + mostrar el resultado |

### El código clave

Script principal (al final):
```python
from pathlib import Path
MODEL_PATH = Path(__file__).parent / "rf_v1_9k.pkl"
joblib.dump(final_model, MODEL_PATH)
```

Script de carga:
```python
from pathlib import Path
MODEL_PATH = Path(__file__).parent / "rf_v1_9k.pkl"
final_model_reloaded = joblib.load(MODEL_PATH)

new_data = housing.drop("median_house_value", axis=1).iloc[:5]  # "distritos nuevos"
predictions = final_model_reloaded.predict(new_data)
print(predictions)
```

| Pieza | Qué hace |
|---|---|
| `Path(__file__).parent` | La carpeta donde **está el script**, no desde donde lo corro |
| `/ "rf_v1_9k.pkl"` | Le pega el nombre del archivo a esa carpeta |
| `.drop("median_house_value", axis=1)` | Quita la columna del precio (`axis=1` = columna); un distrito nuevo no la trae |
| `.iloc[:5]` | Las primeras 5 filas, que fingen ser distritos nuevos |

**¿Por qué en el Colab no hacen `drop`?** Porque ahí `housing` ya se había redefinido como `strat_train_set.drop("median_house_value", axis=1)`. En mi script 2, `housing` es el CSV crudo y todavía trae el precio.

**`load_housing_data()` no vuelve a descargar:** `if not tarball_path.is_file()` revisa si el `.tgz` ya existe y se salta la descarga. Solo repite `read_csv`, que es rápido.

---

## 6. Detalles prácticos que me salieron

| Problema / duda | Respuesta |
|---|---|
| El `.pkl` quedó en `atlas_lab/`, fuera de `HandsOnML/` | Una ruta relativa (`"rf_v1_9k.pkl"`) se guarda donde **corres** Python (la terminal estaba en `~/atlas_lab`). Solución: `Path(__file__).parent` |
| ¿Si re-corro el script, sobrescribe? | Con el mismo nombre y en la misma carpeta, sí. Con `random_state=42`, el modelo sale idéntico |
| `-rm` / `--rm`: "orden no encontrada" | El comando es `rm`; los guiones son para opciones (`rm -f archivo`) |
| No subir el modelo a GitHub | Agregar `*.pkl` al `.gitignore`. Los modelos son binarios pesados |
| Nombre del archivo | Tipo de modelo + versión + dato clave: `rf_v1_9k.pkl`; con el dataset completo: `rf_v2_full.pkl`. Sirve para saber cuál es cuál y para regresar a uno anterior (rollback) |
| ¿Cambiar a dataset completo? | Quitar `.iloc[:9000]` y re-correr el script 1. El script 2 no cambia (salvo el nombre del archivo, si uso `v2`) |

---

## 7. Lanzar, monitorear y mantener (resumen)

> Versión completa con checklist y ejemplo en FastAPI: [`cap02_15_pasos_produccion.md`](cap02_15_pasos_produccion.md)

1. **Guardar** el pipeline completo (`joblib.dump`).
2. **Código propio importable** desde un `.py`, y la misma versión de sklearn al guardar y al cargar.
3. **Exponer el modelo:** dentro de la app web, como servicio aparte con REST API (recomendado) o en la nube (Vertex AI).
4. **Cargar el modelo una sola vez** al arrancar el servidor, nunca en cada consulta.
5. **Monitorear:** el rendimiento real, la calidad de los datos de entrada y alertas. Los modelos se "pudren" porque el mundo cambia.
6. **Mantener:** reentrenar con datos frescos, comparar el nuevo contra el actual antes de reemplazarlo y guardar versiones para poder hacer rollback.

**¿El libro supone que ya sé backend?** No. Esta parte es panorama. Para un junior de ML lo que pesa es **FastAPI + Docker + una nube básica**. Kubernetes y microservicios son de backend o MLOps senior. Como fundador conviene saber lo básico para armar el MVP y para entenderle a quien contrate.

---

## 8. Mis dudas de la sesión (resumen)

| Duda | Respuesta corta |
|---|---|
| ¿Correr el script varias veces sobreajusta? | No. Sobreajusta **cambiar el modelo** por lo que viste en el test |
| ¿Evaluación e intervalo van juntos? | Sí, en el mismo script; el intervalo usa `final_predictions` |
| ¿Puedo entrenar con 9,000 filas? | Sí, para practicar. Sale un poco peor (43k vs 41k) |
| ¿Por qué dos scripts? | Uno entrena y guarda; el otro carga y usa. El segundo se salta el entrenamiento |
| ¿Hay que importar todo en el script 2? | No. Solo lo de cargar y leer datos, y lo que usa mi código propio |
| ¿Por qué repetir mis funciones y clases? | El `.pkl` guarda valores y nombres, no código |
| ¿Por qué el Colab no hace `drop`? | Ahí `housing` ya venía sin el precio |
