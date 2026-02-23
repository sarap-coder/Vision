import cv2 as cv
import numpy as np

img = cv.imread(r"C:\Users\sarap\Desktop\Opencv\DIP4E Book Images Global Edition\jupiter-moon-whole.tif", cv.IMREAD_COLOR)

blur = cv.blur(img, (10,10))
cv.imshow("Filtro de Media", blur)
cv.waitKey(0)
gaussian = cv.GaussianBlur(img, (5,5), 0)
cv.imshow("Filtro Gaussiano", gaussian)
cv.waitKey(0)
median = cv.medianBlur(img, 5) 
cv.imshow("Filtro de Mediana", median)
cv.waitKey(0)

kernel = np.array([[0, -1,  0],
                   [-1,  5, -1],
                   [0, -1,  0]])

sharpen = cv.filter2D(img, -1, kernel)
cv.imshow("Filtro Sharpening", sharpen)
cv.waitKey(0)
cv.destroyAllWindows()
