#!/usr/bin/env python3
import os, glob, json, numpy as np, cv2, torch
import torchreid
from sklearn.preprocessing import normalize

PERSON = "no_sara"        
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DIR_RECORTADAS = os.path.join(BASE_DIR, "data", "recortadas", PERSON)

OUT_NPY  = os.path.join(BASE_DIR, f"data/{PERSON}_embeddings.npy")
OUT_META = os.path.join(BASE_DIR, f"data/{PERSON}_meta.json")


def construir_reid(device):
    model = torchreid.models.build_model(
        name='osnet_x1_0',
        num_classes=1000,
        pretrained=True
    )
    model.eval().to(device)
    return model

@torch.no_grad()
def extraer_embedding(model, img_bgr, device):
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, (128, 256), interpolation=cv2.INTER_LINEAR)

    t = torch.from_numpy(resized).float().permute(2,0,1) / 255.0
    t = t.unsqueeze(0).to(device)

    feat = model(t).cpu().numpy()
    feat = normalize(feat)
    return feat.squeeze(0)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = construir_reid(device)

    img_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        img_paths += sorted(glob.glob(os.path.join(DIR_RECORTADAS, ext)))

    if not img_paths:
        print(f"No se encontraron imágenes en: {DIR_RECORTADAS}")
        return

    print(f"Total imágenes encontradas para {PERSON}: {len(img_paths)}\n")

    embeddings = []

    for p in img_paths:
        img = cv2.imread(p)
        if img is None:
            print(f"Imagen corrupta ignorada: {p}")
            continue

        emb = extraer_embedding(model, img, device)
        embeddings.append(emb)

    embeddings = np.stack(embeddings, axis=0)
    np.save(OUT_NPY, embeddings)

    with open(OUT_META, "w") as f:
        json.dump({
            "person": PERSON,
            "n_images": len(embeddings),
            "paths_used": len(img_paths)
        }, f, indent=2)

    print("\nEmbeddings generados con éxito:")
    print(f" {OUT_NPY}")
    print(f" Total embeddings: {len(embeddings)}")
    print(f" Metadata guardada en: {OUT_META}")


if __name__ == "__main__":
    main()
