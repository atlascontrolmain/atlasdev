# cap03_01_mnist: el dataset MNIST (teoría)

**Dataset:** 70,000 dígitos escritos a mano (0 a 9), imágenes de 28 × 28 píxeles en escala de grises (0 = fondo, 255 = tinta). Se carga con `fetch_openml("mnist_784", as_frame=False)`.

## Mis dudas y correcciones

| Lo que pensé | Por qué no | Lo correcto |
|---|---|---|
| En `X.shape = (70000, 784)` las características van en el eje y y las imágenes en el eje x | `shape` no habla de ejes de una gráfica, habla de una tabla | **(filas, columnas)**: 70,000 filas = imágenes; 784 columnas = píxeles (características) |
| `y` es un eje | `y` es el nombre del vector de respuestas | `y` = **etiquetas**: `y[i]` dice qué dígito es la fila `X[i]`. `y.shape = (70000,)` = una etiqueta por imagen |
| Si el split ya viene hecho, ya no se pone `X[:60000], X[60000:]` | Lo que viene hecho es el **orden**, no la separación | Sí se corta a mano por posición. No se usa `train_test_split` ni estratificado. El train ya viene barajado |
| La figura de dígitos del libro son las 70,000 imágenes | Son solo una muestra | Son las **primeras 100** imágenes, dibujadas para ver cómo luce el dataset |

## Por qué 784

Cada imagen es una cuadrícula de 28 × 28. Se **aplana**: la fila 1 de píxeles, luego la fila 2 a continuación, … hasta la 28 → 28 × 28 = 784 números en una sola fila de `X`. El píxel (fila `r`, columna `c`) queda en la columna `r × 28 + c`. Para dibujarla se regresa con `X[i].reshape(28, 28)`.

## Ficha del dataset (resumen)

- **Split fijo:** primeras 60,000 = entrenamiento, últimas 10,000 = prueba.
- **Ya preprocesado:** dígito reescalado a una caja de 20 × 20 (aparecen grises por el suavizado) y centrado en 28 × 28 por centro de masa.
- **Fuentes mezcladas:** NIST tenía letra limpia (empleados del censo) y letra difícil (estudiantes). Cada set de MNIST trae mitad y mitad, para que el resultado no dependa de qué fuente elegiste.
- **Escritores distintos** en train y test (~250 cada uno): el modelo se evalúa con letra que nunca vio.

Visual interactivo de X ↔ y: https://claude.ai/artifact/9CB8UWU4fz3aAZnwy29dmH
