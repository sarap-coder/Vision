import cv2 as cv

face_cascade = cv.CascadeClassifier('haarcascade_frontalface_default.xml')

imagenes = ['foto1.jpg', 'foto2.jpg', 'foto3.jpg']

scaleFactor = 1.1
minNeighbors = 10

for img_name in imagenes:
    img = cv.imread(img_name)

    if img is None:
        print(f"No se pudo cargar la imagen: {img_name}")
        continue

    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=scaleFactor, minNeighbors=minNeighbors)

    print(f"Detectados {len(faces)} rostros en {img_name}")

    for (x, y, w, h) in faces:
        cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv.imshow(f'Resultado - {img_name}', img)
    cv.waitKey(0)

cv.destroyAllWindows()
