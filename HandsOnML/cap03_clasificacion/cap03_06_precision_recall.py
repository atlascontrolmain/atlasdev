# Medición de la precisión mediante la validación cruzada
from sklearn.linear_model import SGDClassifier
from pathlib import Path
from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.dummy import DummyClassifier

# implentación val cross bucle
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
# fin implentación val cross bucle

from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix

from sklearn.metrics import precision_score, recall_score

from sklearn.metrics import f1_score

IMAGES_PATH = Path() / "images" / "classification"
IMAGES_PATH.mkdir(parents=True, exist_ok=True)
def save_fig(fig_id, tight_layout=True, fig_extension="png", resolution=300):
    path = IMAGES_PATH / f"{fig_id}.{fig_extension}"
    if tight_layout:
        plt.tight_layout()
    plt.savefig(path, format=fig_extension, dpi=resolution)
mnist = fetch_openml('mnist_784', as_frame=False)
X, y = mnist.data, mnist.target

X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]

y_train_5 = (y_train == '5')  # True for all 5s, False for all other digits
y_test_5 = (y_test == '5')
sgd_clf = SGDClassifier(random_state=42) # SDG Descenso de gradiente estocastico

sgd_clf.fit(X_train, y_train_5)
print('Exactitud sin Val Cruz: ',sgd_clf.score(X_train, y_train_5))

# Validación cruzada usando el método de scikit-learn
val_cruz=(cross_val_score(sgd_clf, X_train, y_train_5, cv=3, scoring="accuracy", n_jobs=-1))
print('Exactitud Val Cruz método de scikit-learn: ',val_cruz)

# Funcion cross_val_predict
y_train_pred = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3)

# matriz de confusión que tanto confunde un número con otro
cm = confusion_matrix(y_train_5, y_train_pred)
print(cm) # [(negativo_verdadero, falso_positivo),(falso_negativo,positivo_verdadero)] - cada componente del vector es n veces

"""Precision and Recall"""
# Que probabilidad hay de que diga que sí es 5? --> 84%
# Es alta - 84%
# Del 84% cuantos sí son un 5 --> 63%
# precision == 3530 / (687 + 3530)
# recall  == 3530 / (1891 + 3530)

precesion_recall_yes_five = ((precision_score(y_train_5, y_train_pred)),
                             (recall_score(y_train_5, y_train_pred)))
print(precesion_recall_yes_five)

# Puntuación F1 combinar media armonica y exhaustividad en una sola métrica
"""la media armónica da
mucho más peso a los valores bajos. Como resultado, el clasificador solo
obtendrá una puntuación F1 alta si tanto la exhaustividad como la precisión
son altas."""
print(f1_score(y_train_5, y_train_pred))