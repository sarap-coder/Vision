#!/usr/bin/env python3
import os
import random
import cv2
import numpy as np
import torch
import joblib
import torchreid
from sklearn.preprocessing import normalize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

TEST_DIR = os.path.join(DATA_DIR, "imagenes_para_probar")
SVM_PATH = os.path.join("svm_sara_osnet.pkl")

def load_osnet(device):
    model = torchreid.models.build_model(
        name="osnet_x1_0",
        num_classes=1000,
        pretrained=True
    )
    model.eval().to(device)
    return model

@torch.no_grad()
def extract_embedding(model, img, device):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, (128, 256))
    t = torch.from_numpy(resized).float().permute(2,0,1) / 255.0
    t = t.unsqueeze(0).to(device)
    emb = model(t).cpu().numpy()
    emb = normalize(emb)
    return emb.squeeze(0)

def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("🔧 Usando dispositivo:", device)

    print(" Cargando modelos...")
    model_reid = load_osnet(device)
    model_svm = joblib.load(SVM_PATH)

    imgs = [f for f in os.listdir(TEST_DIR)
            if f.lower().endswith((".jpg", ".png", ".jpeg"))]

    if not imgs:
        print(" No hay imágenes en imagenes_para_probar/")
        return

    img_name = random.choice(imgs)
    img_path = os.path.join(TEST_DIR, img_name)

    print(f"\n Imagen seleccionada: {img_name}")

    img = cv2.imread(img_path)
    if img is None:
        print(" No se pudo leer la imagen")
        return

    emb = extract_embedding(model_reid, img, device).reshape(1, -1)

    prob = model_svm.predict_proba(emb)[0][1]
    pred = model_svm.predict(emb)[0]

    print("\n================ RESULTADO ================")
    print(f"Probabilidad Sara: {prob:.3f}")

    if pred == 1:
        print("Clasificación: SARA")
    else:
        print("Clasificación: NO SARA")

    print("==========================================")

if __name__ == "__main__":
    main()
