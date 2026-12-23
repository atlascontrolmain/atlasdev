# Medición de la precisión mediante la validación cruzada
from sklearn.linear_model import SGDClassifier
from pathlib import Path
from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.dummy import DummyClassifier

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

some_digit = X[0]

X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]

y_train_5 = (y_train == '5')  # True for all 5s, False for all other digits
y_test_5 = (y_test == '5')
sgd_clf = SGDClassifier(random_state=42) # SDG Descenso de gradiente estocastico
sgd_clf.fit(X_train, y_train_5)
print(sgd_clf.predict([some_digit]))

# Validación cruzada usando el método de scikit-learn
val_cruz=(cross_val_score(sgd_clf, X_train, y_train_5, cv=3, scoring="accuracy", n_jobs=-1))
print(val_cruz)

# Validación cruzada usando un Dummy que clasifica con "no 5" --> "no manual"
# clase más frecuente, que en este caso es la clase negativa (es decir, no 5)
dummy_clf = DummyClassifier()
dummy_clf.fit(X_train, y_train_5)
print(any(dummy_clf.predict(X_train)))

val_cruz_dummy=(cross_val_score(dummy_clf, X_train, y_train_5, cv=3, scoring="accuracy", n_jobs=-1))
print(val_cruz_dummy)

# El "some_digit" ya no afecta en Val. Cruz. cada pliegue k es una copia sin conocer los datos
# Entrena con 2 pliegues --> Evalua con el 3ero

# Val. Cruz con dummy es más representativa debido a que clasifica con "no 5"
# La mayoria de los datos del dataset son "no 5"

# ¿Por qué es mas representativo la dummy cruzada que la val cruzada "bien hecha"?
# ¿De alguna forma la val cruz normal sobreajusta?