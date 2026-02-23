import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X, y = make_classification(
    n_samples=200, n_features=2, n_redundant=0, n_clusters_per_class=1, random_state=42
)

y = np.where(y == 0, -1, 1).astype(np.int32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

kernels = [
    (cv.ml.SVM_LINEAR, "LINEAR"),
    (cv.ml.SVM_POLY, "POLY"),
    (cv.ml.SVM_RBF, "RBF"),
    (cv.ml.SVM_SIGMOID, "SIGMOID"),
]

for kernel_type, kernel_name in kernels:
    svm = cv.ml.SVM_create()
    svm.setType(cv.ml.SVM_C_SVC)
    svm.setKernel(kernel_type)  
    # svm.setC(2.5) 
    # svm.setGamma(0.5)

    svm.train(X_train.astype(np.float32), cv.ml.ROW_SAMPLE, y_train)

    _, y_pred = svm.predict(X_test.astype(np.float32))
    y_pred = y_pred.flatten().astype(int)
    acc = accuracy_score(y_test, y_pred)
    print(f"Precisión con kernel {kernel_name}: {acc*100:.2f}%")

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300)
    )
    grid = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
    _, Z = svm.predict(grid)
    Z = Z.reshape(xx.shape)

    plt.figure()
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, marker='o', label="Train")
    plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, marker='x', label="Test")
    plt.title(f"Frontera de decisión - Kernel {kernel_name}\nAccuracy: {acc*100:.2f}%")
    plt.legend()
    plt.show()
