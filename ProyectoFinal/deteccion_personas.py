import cv2
import os
import glob

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

IN_SARA = os.path.join(DATA_DIR, "imagenes_sara")
IN_NO_SARA = os.path.join(DATA_DIR, "imagenes_no_sara")

OUT_SARA = os.path.join(DATA_DIR, "recortadas", "sara")
OUT_NO_SARA = os.path.join(DATA_DIR, "recortadas", "no_sara")

os.makedirs(OUT_SARA, exist_ok=True)
os.makedirs(OUT_NO_SARA, exist_ok=True)

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

def recortar_imagen(img_path, out_dir):
    img = cv2.imread(img_path)
    if img is None:
        print(f"No se pudo leer {img_path}")
        return

    img = cv2.GaussianBlur(img, (3,3), 0)
    img_resized = cv2.resize(img, (0,0), fx=0.8, fy=0.8)

    rects, _ = hog.detectMultiScale(
        img_resized,
        winStride=(8,8),
        padding=(8,8),
        scale=1.05
    )

    best_box = None
    best_area = 0

    for (x,y,w,h) in rects:
        if h > 90 and w > 40 and h > w * 1.4:
            area = w * h
            if area > best_area:
                best_area = area
                best_box = (x,y,w,h)

    if best_box is None:
        print(f"No se detectó persona en {img_path}")
        return

    x, y, w, h = best_box

    shrink_w = 0.4
    reduce = int(w * shrink_w)
    new_x = x + reduce // 2
    new_w = w - reduce

    crop = img_resized[y:y+h, new_x:new_x+new_w]

    base_name = os.path.basename(img_path).rsplit(".", 1)[0]
    out_name = base_name + "_crop.jpg"
    out_path = os.path.join(out_dir, out_name)

    cv2.imwrite(out_path, crop)
    print(f" Recortada: {out_path}")


def procesar_carpeta(input_dir, output_dir):
    imgs = glob.glob(os.path.join(input_dir, "**", "*.jpg"), recursive=True)
    imgs += glob.glob(os.path.join(input_dir, "**", "*.png"), recursive=True)
    imgs += glob.glob(os.path.join(input_dir, "**", "*.jpeg"), recursive=True)

    print(f"\n Procesando {input_dir} ({len(imgs)} imágenes)")

    for img_path in imgs:
        recortar_imagen(img_path, output_dir)


def main():
    procesar_carpeta(IN_SARA, OUT_SARA)
    procesar_carpeta(IN_NO_SARA, OUT_NO_SARA)
    print("\n Recortes completados")


if __name__ == "__main__":
    main()
