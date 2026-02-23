import cv2 as cv
import numpy as np

img = cv.imread(r"C:\Users\sarap\Desktop\Opencv\DIP4E Book Images Global Edition\einstein.tif", cv.IMREAD_COLOR)

rows, cols = img.shape[:2]

def affineTransformation(img, angle=30, tx=50, ty=30, scale=1.0):

    centro = (cols // 2, rows // 2)
    M = cv.getRotationMatrix2D(centro, angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty

    dst = cv.warpAffine(img, M, (cols, rows))

    return dst


af1 = affineTransformation(img, angle=280, tx=270, ty=30)
cv.imshow("Einstein Afín", af1)
cv.waitKey(0)
cv.destroyAllWindows()