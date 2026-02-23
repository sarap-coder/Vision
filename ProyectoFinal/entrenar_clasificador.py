import os
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SARA_EMB = os.path.join(BASE_DIR, "data/sara_embeddings.npy")
NO_SARA_EMB = os.path.join(BASE_DIR, "data/no_sara_embeddings.npy")

OUT_MODEL = os.path.join(BASE_DIR, "data/svm_sara_osnet.pkl")

def main():

    print("Cargando embeddings...")

    sara = np.load(SARA_EMB)
    nosara = np.load(NO_SARA_EMB)


    X = np.vstack([sara, nosara])
    y = np.hstack([
        np.ones(len(sara)),
        np.zeros(len(nosara))
    ])

    print(f"\n Total muestras: {len(X)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, shuffle=True, stratify=y, random_state=42
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(probability=True))
    ])

    param_grid = {
        "svc__C": [1, 5, 10, 20, 50],
        "svc__gamma": ["scale", 0.01, 0.05, 0.1],
        "svc__kernel": ["rbf"]
    }

    search = GridSearchCV(
        pipeline,
        param_grid,
        cv=3,
        verbose=1,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    print("\n Mejor modelo encontrado:")
    print(search.best_params_)

    best_model = search.best_estimator_

    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n Accuracy en test: {acc:.4f}")

    print("\n Matriz de confusión:")
    print(confusion_matrix(y_test, y_pred))

    print("\n Reporte:")
    print(classification_report(y_test, y_pred))

    joblib.dump(best_model, OUT_MODEL)
    print(f"\n Modelo guardado en: {OUT_MODEL}")


if __name__ == "__main__":
    main()
