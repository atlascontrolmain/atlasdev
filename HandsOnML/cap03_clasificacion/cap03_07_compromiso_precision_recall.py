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
#print('Exactitud sin Val Cruz: ',sgd_clf.score(X_train, y_train_5))

# Validación cruzada usando el método de scikit-learn
val_cruz=(cross_val_score(sgd_clf, X_train, y_train_5, cv=3, scoring="accuracy", n_jobs=-1))
#print('Exactitud Val Cruz método de scikit-learn: ',val_cruz)

# Funcion cross_val_predict
y_train_pred = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3)

# matriz de confusión que tanto confunde un número con otro
cm = confusion_matrix(y_train_5, y_train_pred)
#print(cm) # [(negativo_verdadero, falso_positivo),(falso_negativo,positivo_verdadero)] - cada componente del vector es n veces


precesion_recall_yes_five = ((precision_score(y_train_5, y_train_pred)),
                             (recall_score(y_train_5, y_train_pred)))
#print(precesion_recall_yes_five)

#print(f1_score(y_train_5, y_train_pred))

"""precision recall trade off"""
"""mover un umbral puede hacer aumentar/bajar recall/precision"""
import matplotlib.pyplot as plt

def plot_digit(image_data):
    image = image_data.reshape(28, 28)
    plt.imshow(image, cmap="binary")
    plt.axis("off")

some_digit = X[0] # es un cinco, verdadero positivo

y_scores = sgd_clf.decision_function([some_digit])
print('Calificación de instancia: ',y_scores)
threshold = 0
y_some_digit_pred = (y_scores > threshold)
print(y_some_digit_pred) # si sí es un 5 debería regresar true

plot_digit(some_digit)
plt.show() # confirmamos lo confirmado
"""precision recall trade off"""