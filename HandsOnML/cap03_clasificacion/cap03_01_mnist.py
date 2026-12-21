# /// Inicio - exclusivo para definir tamaño de imagen
import matplotlib.pyplot as plt
plt.rc('font', size=14)
plt.rc('axes', labelsize=14, titlesize=14)
plt.rc('legend', fontsize=14)
plt.rc('xtick', labelsize=10)
plt.rc('ytick', labelsize=10)
# /// Fin

from pathlib import Path
from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt

IMAGES_PATH = Path() / "images" / "classification"
IMAGES_PATH.mkdir(parents=True, exist_ok=True)

def save_fig(fig_id, tight_layout=True, fig_extension="png", resolution=300):
    path = IMAGES_PATH / f"{fig_id}.{fig_extension}"
    if tight_layout:
        plt.tight_layout()
    plt.savefig(path, format=fig_extension, dpi=resolution)

mnist = fetch_openml('mnist_784', as_frame=False)
# fetch_openml() es un poco inusual ya que por defecto
# devuelve las entradas como un DataFrame Pandas y las etiquetas como una
# Series Pandas

# MNIST contiene imágenes, y los DataFrames no son
# ideales para eso, por lo que es preferible establecer as_frame=False
# para obtener los datos como arrays NumPy.

X, y = mnist.data, mnist.target
print(mnist.keys())

X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]

print (f'Corte de entrenamiento: X {X_train.shape}, y {y_train.shape}')
print (f'Corte de prueba: X {X_test.shape}, y {y_test.shape}')

# /// Inicio - Imagen de referencia - Primeras 100
def plot_digit(image_data):
    image = image_data.reshape(28, 28)
    plt.imshow(image, cmap="binary")
    plt.axis("off")

plt.figure(figsize=(9, 9))
for idx, image_data in enumerate(X[:100]):
    plt.subplot(10, 10, idx + 1)
    plot_digit(image_data)
plt.subplots_adjust(wspace=0, hspace=0)
save_fig("more_digits_plot", tight_layout=False)
plt.show()
# /// Fin - Imagen de referencia - Primeras 100