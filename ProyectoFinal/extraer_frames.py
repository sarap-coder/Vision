import cv2
import os
import glob

DIR = os.path.dirname(os.path.abspath(__file__))

BASE_DIR = os.path.join(DIR, "data")

VIDEOS_SARA = os.path.join(BASE_DIR, "videos_sara")
VIDEOS_NO_SARA = os.path.join(BASE_DIR, "videos_no_sara")

IMGS_SARA = os.path.join(BASE_DIR, "imagenes_sara")
IMGS_NO_SARA = os.path.join(BASE_DIR, "imagenes_no_sara")

FRAME_STEP = 5
RESIZE = None


def extraer_frames(video_path, out_dir, step=5, resize=None):
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f" No se pudo abrir el video: {video_path}")
        return

    base = os.path.splitext(os.path.basename(video_path))[0]
    frame_id = 0
    saved_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % step != 0:
            continue

        h, w = frame.shape[:2]

        if w > h:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        if resize is not None:
            frame = cv2.resize(frame, resize)

        out_path = os.path.join(out_dir, f"{base}_{saved_id:04d}.jpg")
        cv2.imwrite(out_path, frame)
        saved_id += 1

    cap.release()
    print(f" Extraídos {saved_id} frames corregidos de {video_path}")


def procesar_carpeta(input_folder, output_folder):

    video_paths = sorted(glob.glob(os.path.join(input_folder, "*.mp4")))

    if not video_paths:
        print(f"No hay vídeos en {input_folder}")
        return

    for vid in video_paths:
        name = os.path.splitext(os.path.basename(vid))[0]
        out_dir = os.path.join(output_folder, name)
        extraer_frames(vid, out_dir, FRAME_STEP, RESIZE)


def main():

    os.makedirs(IMGS_SARA, exist_ok=True)
    os.makedirs(IMGS_NO_SARA, exist_ok=True)

    procesar_carpeta(VIDEOS_SARA, IMGS_SARA)
    procesar_carpeta(VIDEOS_NO_SARA, IMGS_NO_SARA)


if __name__ == "__main__":
    main()
