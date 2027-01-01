# ROC --> Receptor Operative Curve 
# Grupo de los reales --> recall tpr | especificidad tnr
# Grupo de los fake positivios --> fpr | npv | precision ppv

"""costo alto de fp => (Precisión  PPV) y la curva PR"""
"""costo alto de fn => Recall alto y NPV alto en el umbral operativo elegido"""

"""ROC es TPR vs FPR | afectada por negativos"""
"""PR es Precision PPV vs Recall | ignora TN"""

"""
Escenario con números directos (umbral fijo en 0.50)
Supón que al aplicar el umbral 0.50, el modelo emite 1,000 predicciones 1 y 9,000 predicciones 0:

10,000 registros, donde solo 300 pertenecen a la clase 1 (3%) y 9,700 a la clase 0 (97%)

De los 1,000 que predijo como 1, 270 sí son 1 y 730 en realidad son 0.
De los 9,000 que predijo como 0, 8,970 sí son 0 y 30 en realidad son 1.

Métrica,Cálculo directo,Resultado,Qué mide en este dataset

Recall (TPR),270 / 300,0.90,Qué fracción de los 1 reales recuperó el modelo.

FPR,"730 / 9,700",0.075,Qué fracción de los 0 reales se etiquetó como 1.

Precision (PPV),"270 / 1,000",0.27,Qué fracción de las predicciones 1 son correctas.

NPV,"8,970 / 9,000",0.9967,Qué fracción de las predicciones 0 son correctas.

#######################
Imagina un clasificador de video que revisa 10,000 clips de cámaras de un banco en un mes. En realidad solo 50 clips muestran a un ladrón; los otros 9,950 clips son gente normal haciendo fila, limpiando o pagando.

Supón que el modelo lanza 547 alertas de robo y deja 9,453 clips sin alerta:

De los 547 clips con alerta, 45 sí son robo y 502 son gente normal.
De los 9,453 clips sin alerta, 9,448 son gente normal y 5 sí son robo.
Qué te cuenta cada pieza en este video
ROC (el espejismo del volumen): divide las 502 alertas falsas entre los 9,950 clips normales (0.05 de tasa de falsa alarma). Como hay casi diez mil clips tranquilos, ese número luce bien en ROC aunque el sistema te haga revisar cientos de falsos.
Precision-Recall (el costo de la alarma): ignora los 9,448 clips normales bien descartados y pregunta qué tan real es la alerta: 45 / 547 (8.2% de precision). Más de 9 de cada 10 veces que suena la alarma, no hay ladrón.
NPV (qué tan seguro es ignorar el clip): 9,448 / 9,453 (99.95%). Si el clasificador no marca robo, casi siempre es un día normal —pero esos 5 clips que sí tenían ladrón y pasaron sin alerta son los que rompen el banco.
Cuándo gana cada curva aquí
Usa ROC si solo quieres comparar qué tanto separan dos detectores de video sus puntuaciones en general (por ejemplo, antes de ajustar umbrales o en una prueba balanceada).
Usa PR si cada alerta activa a seguridad, bloquea puertas o manda a revisar horas de video: ahí te importa que la precision no se desplome cuando intentas atrapar a casi todos los ladrones.
Mira NPV (y los escapes) si el flujo archiva automáticamente los clips sin alerta: un 99.95% suena altísimo, pero con 5 robos colados el criterio de decisión sigue siendo insuficiente.




"""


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

val_cruz=(cross_val_score(sgd_clf, X_train, y_train_5, cv=3, scoring="accuracy", n_jobs=-1))

y_train_pred = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3)

precesion_recall_yes_five = ((precision_score(y_train_5, y_train_pred)),
                             (recall_score(y_train_5, y_train_pred)))

# Esta es es la opcion que convierte nuestros True a calificaciones por instancia
y_scores = cross_val_predict(sgd_clf, X_train, y_train_5, cv=3,
                             method="decision_function")

from sklearn.metrics import precision_recall_curve

precisions, recalls, thresholds = precision_recall_curve(y_train_5, y_scores)
idx_for_90_precision = (precisions >= 0.90).argmax()
threshold_for_90_precision = thresholds[idx_for_90_precision]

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
#print(tpr_90, fpr_90)
#print (idx_for_threshold_at_90)
#print(thresholds[520])
"""Una vez más hay un compromiso: cuanto mayor es el recall (TPR), más
falsos positivos (FPR) produce el clasificador."""

"""Un buen clasificador
se mantiene lo más lejos posible de esa línea (hacia la esquina superior
izquierda).
Una forma de comparar clasificadores es medir el área bajo la curva
(AUC). Un clasificador perfecto tendrá un AUC ROC igual a 1, mientras
que un clasificador puramente aleatorio tendrá un AUC ROC igual a 0.5."""

from sklearn.metrics import roc_auc_score
roc_auc_score(y_train_5, y_scores)
from sklearn.ensemble import RandomForestClassifier
forest_clf = RandomForestClassifier(random_state=42)
# Puntucion F1 de RFC es similar a la SGD

"""RandomForestClassifier, cuya curva PR y
puntuación F1 podamos comparar con las del SGDClassifier:"""

# para comparar puntuaciones necesitamos decision_funtion
# ajustamos RFC
# random forest Classifier no tiene para usar decision_function --> se cubre esto en otro cap
# usamos funcion predict_proba que emite un valor
# pasamos una validacion cruzada para entrenar el RDClassifier
# objetivo final --> prediga probabilidades de clase para cada imagen

y_probas_forest = cross_val_predict(forest_clf, X_train, y_train_5, cv=3,
                                    method="predict_proba")
print(y_probas_forest[:2]) # pseudo matriz de confusión
