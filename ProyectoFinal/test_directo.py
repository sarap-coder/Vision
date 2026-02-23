import os
import cv2
import numpy as np
import torch
from sklearn.preprocessing import normalize
from ultralytics import YOLO
import joblib
import torchreid

BASE = os.path.dirname(os.path.abspath(__file__))

SVM_PATH = os.path.join(BASE, "svm_sara_osnet.pkl")


def load_osnet(device):
    model = torchreid.models.build_model(
        name='osnet_x1_0',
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
 
    model_reid = load_osnet(device)
    model_svm = joblib.load(SVM_PATH)
    model_yolo = YOLO("yolov8n.pt")

    print(" Iniciando webcam...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print(" No se pudo abrir la cámara.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model_yolo.predict(frame, conf=0.4, verbose=False)[0]

        best_box = None
        best_conf = 0

        for b in results.boxes:
            cls = int(b.cls[0])
            if cls != 0:
                continue
            conf = float(b.conf[0])
            if conf > best_conf:
                best_conf = conf
                best_box = b.xyxy[0].cpu().numpy()

        if best_box is None:
            cv2.putText(frame, "No person detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            cv2.imshow("SVM ReID Test", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        x1, y1, x2, y2 = map(int, best_box)
        crop = frame[y1:y2, x1:x2]

        emb = extract_embedding(model_reid, crop, device).reshape(1, -1)

        prob = model_svm.predict_proba(emb)[0][1]
        pred = model_svm.predict(emb)[0]

        label = f"P(Sara) = {prob:.2f}"
        color = (0,255,0) if pred == 1 else (0,0,255)

        if pred == 1:
            label += "  →  SARA"
        else:
            label += "  →  No Sara"
        cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
        cv2.putText(frame, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("SVM ReID Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
