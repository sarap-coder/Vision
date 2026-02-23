import os
import joblib
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (confusion_matrix,classification_report,accuracy_score)
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

EMB_SARA = os.path.join(BASE_DIR, "sara_embeddings.npy")
EMB_NO_SARA = os.path.join(BASE_DIR, "no_sara_embeddings.npy")
MODEL_PATH = os.path.join(BASE_DIR,  "svm_sara_osnet.pkl")

SAVE_DIR = os.path.join(BASE_DIR, "metricas")
os.makedirs(SAVE_DIR, exist_ok=True)

def main():
    print("Cargando embeddings...")
    sara = np.load(EMB_SARA)
    no_sara = np.load(EMB_NO_SARA)

    print("Sara:", sara.shape)
    print("No Sara:", no_sara.shape)

    X = np.vstack([sara, no_sara])
    y = np.hstack([np.ones(len(sara)), np.zeros(len(no_sara))])


    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("\n Cargando modelo...")
    model = joblib.load(MODEL_PATH)

    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred)
    print("\n Metricas de evaluación \n")
    print(report)

    with open(os.path.join(SAVE_DIR, "reporte_metrics.txt"), "w") as f:
        f.write(report)

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")

    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "confusion_matrix.png"))
    plt.close()

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {acc:.4f}")

    pca2 = PCA(n_components=2)
    X_pca = pca2.fit_transform(X)

    X_sara = X_pca[y == 1]
    X_no_sara = X_pca[y == 0]

    plt.figure(figsize=(8,6))

    plt.scatter(X_sara[:, 0], X_sara[:, 1], c='blue', label='Sara', alpha=0.6, edgecolors='k')

    plt.scatter(X_no_sara[:, 0], X_no_sara[:, 1], c='red', label='No Sara', alpha=0.6, edgecolors='k')

    plt.title("PCA 2D – Separación de Embeddings")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    out_pca2 = os.path.join(SAVE_DIR, "pca_clusters_2d.png")
    plt.savefig(out_pca2)
    plt.close()

    print(f"\n Gráfica PCA 2D guardada en: {out_pca2}")

    print("\n TODAS LAS MÉTRICAS GENERADAS")
    print(f" Guardadas en carpeta: {SAVE_DIR}")


if __name__ == "__main__":
    main()
