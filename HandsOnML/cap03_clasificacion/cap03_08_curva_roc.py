# Curva ROC tasa de verdaderos positivos -- otro recall
"""ROC es otra herramienta
común utilizada con clasificadores binarios"""


"""Recall = TPR true positive real""" """de los 5s que dije que eran reales cuales sí lo eran"""
"""Del grupo de los positivos reales TPR = falsos negativos  + verdaderos positivos"""

"""FPR false negative rate - tasa de falsos negativos - de lo que dije que no eran 5, cuantos 
de verdad no lo eran"""


####

"""Grupo de los negativos reales"""
"""Especificidad = verdaderos negativos rate de los que dije que eran negativos cuantos
en efecto SI eran negativos"""

"""ROC = (grupo de positivos verdaderos positivos y falsos negativos sumados) vs 1 - especificidad"""
"""ROC = (grupo de positivos verdaderos positivos y falsos negativos sumados) vs 1 - verdaderos negativos tasa"""
"""(verdaderos negativos tasa) = verdaderos negativos + falsos positivos"""

# Medición de la precisión mediante la validación cruzada
from sklearn.linear_model import SGDClassifier
from pathlib import Path
from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.dummy import DummyClassifier
import matplotlib.pyplot as plt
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

# Funcion cross_val_predict --> true or false 
y_train_pred = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3)

precesion_recall_yes_five = ((precision_score(y_train_5, y_train_pred)),
                             (recall_score(y_train_5, y_train_pred)))

# Esta es es la opcion que convierte nuestros True a calificaciones por instancia
y_scores = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3,
                             method="decision_function")


# Pero como sabemos cual umbral es el adecuado para nosotros
# Adecuado para nosotros? --> De acuerdo a las necesidades de lo que queramos resolver
# Con el uso de argmax nos aseguramos de conseguir el mejor precision/recall trade off para nuestro problema
from sklearn.metrics import precision_recall_curve

# Precision_recall_curve da el punto de intersección de precision vs recall para ver 
# en que punto hay un descenso agresivo de nuestro objetivo (recall o precision)
precisions, recalls, thresholds = precision_recall_curve(y_train_5, y_scores)
idx_for_90_precision = (precisions >= 0.90).argmax()
threshold_for_90_precision = thresholds[idx_for_90_precision]
#print(threshold_for_90_precision)

"""Para hacer predicciones (en el conjunto de entrenamiento por ahora), en
lugar de llamar al método predict() del clasificador, puede ejecutar este
código:"""
y_train_pred_90 = (y_scores >= threshold_for_90_precision)
print(precision_score(y_train_5, y_train_pred_90))
recall_at_90_precision = recall_score(y_train_5, y_train_pred_90)
#print(recall_at_90_precision)


from sklearn.metrics import roc_curve
fpr, tpr, thresholds = roc_curve(y_train_5, y_scores)

"""Para encontrar el punto
que corresponde a una precisión del 90%, necesitamos buscar el índice del
umbral deseado. Dado que los umbrales están listados en orden decreciente
en este caso, usamos <= en lugar de >= en la primera línea"""
idx_for_threshold_at_90 = (thresholds <= threshold_for_90_precision).argmax()
tpr_90, fpr_90 = tpr[idx_for_threshold_at_90], fpr[idx_for_threshold_at_90]
print(tpr_90, fpr_90)
print (idx_for_threshold_at_90)
print(thresholds[520])
"""Una vez más hay un compromiso: cuanto mayor es el recall (TPR), más
falsos positivos (FPR) produce el clasificador."""

"""Un buen clasificador
se mantiene lo más lejos posible de esa línea (hacia la esquina superior
izquierda).
Una forma de comparar clasificadores es medir el área bajo la curva
(AUC). Un clasificador perfecto tendrá un AUC ROC igual a 1, mientras
que un clasificador puramente aleatorio tendrá un AUC ROC igual a 0.5."""