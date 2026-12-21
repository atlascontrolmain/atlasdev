from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier

mnist = fetch_openml('mnist_784', as_frame=False)
X, y = mnist.data, mnist.target

X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]

# Detector de 5: True para los 5, False para el resto
# (las etiquetas de MNIST son strings, por eso '5' y no 5)
y_train_5 = (y_train == '5')
y_test_5 = (y_test == '5')

sgd_clf = SGDClassifier(random_state=42)
sgd_clf.fit(X_train, y_train_5)

# Probar con la primera imagen del dataset
some_digit = X[0]
print(f'Etiqueta real: {y[0]}')
print(f'¿Es un 5?: {sgd_clf.predict([some_digit])}')
