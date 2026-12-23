# cap03_03_medidas_rendimiento: exactitud con validación cruzada (teoría)

**Qué hace el script:** mide la exactitud del detector de 5 con validación cruzada de 3 pliegues y la compara con un `DummyClassifier`, que siempre responde "no es 5".

| Modelo | Pliegue 1 | Pliegue 2 | Pliegue 3 | Promedio |
|---|---|---|---|---|
| `SGDClassifier` | 95.04 % | 96.04 % | 96.04 % | **95.70 %** |
| `DummyClassifier` | 90.97 % | 90.97 % | 90.97 % | **90.97 %** |

## Qué hace `cross_val_score(cv=3)`

1. Divide las 60,000 imágenes en 3 pliegues de 20,000.
2. Crea 3 copias **sin entrenar** del modelo. El `fit()` anterior no cuenta.
3. Cada copia entrena con 2 pliegues (40,000) y se evalúa en el tercero (20,000), que no vio.
4. Devuelve 3 exactitudes, una por copia.

**Exactitud** (*accuracy*) = aciertos / total de imágenes.

**Pliegues estratificados:** como es un clasificador, cada pliegue conserva la proporción de clases. Los 3 tienen 1,807 cincos (9.035 %).

## Mis dudas y correcciones

| Lo que pensé | Por qué no | Lo correcto |
|---|---|---|
| Medir la precisión | *Accuracy* y *precision* son medidas distintas | Aquí medimos **exactitud**. La **precisión** (de los que marqué como 5, cuántos lo eran) viene después |
| Cada pliegue es una copia | El pliegue son datos; la copia es el modelo | 3 pliegues de datos y 3 copias del modelo |
| El dummy es más representativo que la validación cruzada del SGD | El dummy no aprende nada de las imágenes | El dummy es el **piso de comparación**. La medida de mi modelo es la del SGD |
| La validación cruzada sobreajusta | Solo mide; no ajusta el modelo final | Sirve para **detectar** el sobreajuste: exactitud alta en entrenamiento y baja en validación |

## ¿Mi modelo sobreajusta?

Casi nada: 96.14 % en entrenamiento contra 95.70 % en validación. La diferencia es de 0.4 puntos.

## Por qué la exactitud engaña aquí

- El 90.965 % de las imágenes no son 5. Responder siempre "no" ya da 90.965 % sin detectar un solo 5.
- La comparación justa del 95.70 % es contra 90.97 %, no contra 0 %. El SGD elimina cerca de la mitad de los errores del dummy (de 9.0 % a 4.3 %).
- Lo que la exactitud esconde: de las 5,421 imágenes que sí son el dígito "5", el SGD reconoce cerca de 3,530 (65 %; por pliegue: 47 %, 64 % y 84 %), aunque la exactitud casi no cambia.

**Regla:** con clases desbalanceadas, comparar siempre contra un dummy y no quedarse solo con la exactitud.

## Ojo

- `X[0]` está en `X_train`, así que acertarlo tras el `fit()` no prueba nada. En la validación cruzada sí lo evalúa una copia que no lo vio.
- `n_jobs=-1` en `SGDClassifier` no acelera un problema de 2 clases; solo reparte trabajo cuando hay más de 2. Para correr los pliegues en paralelo va en `cross_val_score`.
- El conjunto de prueba (`X_test`) sigue sin tocarse.

**Siguiente:** implementar la validación cruzada a mano.
