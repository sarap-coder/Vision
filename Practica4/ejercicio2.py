import cv2 as cv
import numpy as np


img = cv.imread(r"C:\Users\sarap\Desktop\Opencv\DIP4E Book Images Global Edition\woman-and-baby.tif", cv.IMREAD_COLOR)
if img is None:
    raise ValueError("No se pudo cargar la imagen. Verifica la ruta.")

img_copy = img.copy()

rect = (60, 40, 600, 600)

cv.rectangle(img_copy, (rect[0], rect[1]),
             (rect[0] + rect[2], rect[1] + rect[3]),
             (0, 255, 0), 2)

cv.imshow('Rectángulo inicial', img_copy)
cv.waitKey(0)

mask = np.zeros(img.shape[:2], np.uint8)
bgdModel = np.zeros((1, 65), np.float64)
fgdModel = np.zeros((1, 65), np.float64)

cv.grabCut(img, mask, rect, bgdModel, fgdModel, 5, cv.GC_INIT_WITH_RECT)


mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')

result = img * mask2[:, :, np.newaxis]

cv.imshow('Imagen original', img)
cv.imshow('Máscara', mask2 * 255)
cv.imshow('Resultado GrabCut', result)
cv.waitKey(0)
cv.destroyAllWindows()
