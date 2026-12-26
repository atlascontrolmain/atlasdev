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

IMAGES_PATH = Path() / "images" / "classification"
IMAGES_PATH.mkdir(parents=True, exist_ok=True)

def save_fig(fig_id, tight_layout=True, fig_extension="png", resolution=300):
    path = IMAGES_PATH / f"{fig_id}.{fig_extension}"
    if tight_layout:
        plt.tight_layout()
    plt.savefig(path, format=fig_extension, dpi=resolution)

mnist = fetch_openml('mnist_784', as_frame=False)

X, y = mnist.data, mnist.target

some_digit = X[0]

X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]

y_train_5 = (y_train == '5')  # True for all 5s, False for all other digits
y_test_5 = (y_test == '5')
sgd_clf = SGDClassifier(random_state=42) # SDG Descenso de gradiente estocastico

sgd_clf.fit(X_train, y_train_5)
print('Exactitu sin Val Cruz: ',sgd_clf.score(X_train, y_train_5))

# Validación cruzada usando el método de scikit-learn
val_cruz=(cross_val_score(sgd_clf, X_train, y_train_5, cv=3, scoring="accuracy", n_jobs=-1))
print('Exactitud Val Cruz método de scikit-learn: ',val_cruz)

# Validación cruzada usando un Dummy que clasifica con "no 5" --> "no manual"
# clase más frecuente, que en este caso es la clase negativa (es decir, no 5)
# la clase dummy no aprende nada y es nuestro piso de comparacion contra la val cross normal
dummy_clf = DummyClassifier()
dummy_clf.fit(X_train, y_train_5)
val_cruz_dummy=(cross_val_score(dummy_clf, X_train, y_train_5, cv=3, scoring="accuracy", n_jobs=-1))
print('Exactitud usando Dummy de No-5: ',val_cruz_dummy)

# empezamos validación cruzada usando una implementación
# definimos un numero de bucles y cada bucle hace copia nueva del modelo
skfolds = StratifiedKFold(n_splits=3)
for train_index, test_index in skfolds.split(X_train, y_train_5):
    clone_clf = clone(sgd_clf)
    X_train_folds = X_train[train_index]
    y_train_folds = y_train_5[train_index]
    X_test_fold = X_train[test_index]
    y_test_fold = y_train_5[test_index]

    clone_clf.fit(X_train_folds, y_train_folds)
    y_pred = clone_clf.predict(X_test_fold)
    n_correct = sum(y_pred == y_test_fold)
    print(n_correct / len(y_pred), clone_clf.n_iter_)

# Funcion cross_val_predict
y_train_pred = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3)
print('Prediccion de No-5: ',y_train_pred[:20])
print(y_train_5[:20])

# matriz de confusión que tanto confunde un número con otro
cm = confusion_matrix(y_train_5, y_train_pred)
print(cm) # [(negativo_verdadero, falso_positivo),(falso_negativo,positivo_verdadero)] - cada componente del vector es n veces

y_train_perfect_predictions = y_train_5  # pretend we reached perfection
print(confusion_matrix(y_train_5, y_train_perfect_predictions))