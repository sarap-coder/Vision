import cv2 as cv
import numpy as np

img = cv.imread(r"C:\Users\sarap\Desktop\Opencv\DIP4E Book Images Global Edition\twotone-circles.tif", cv.IMREAD_COLOR)
if img is None:
    raise ValueError("No se pudo cargar la imagen. Verifica la ruta.")

gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

_, thresh = cv.threshold(gray, 127, 255, cv.THRESH_BINARY)


contours, hierarchy = cv.findContours(thresh, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

img_contours = img.copy()
cv.drawContours(img_contours, contours, -1, (0, 255, 0), 2)

for i, c in enumerate(contours):
    M = cv.moments(c)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    else:
        cx, cy = 0, 0

    area = cv.contourArea(c)
    perimeter = cv.arcLength(c, True)

    cv.circle(img_contours, (cx, cy), 4, (0, 0, 255), -1)
    cv.putText(img_contours, f"{i+1}", (cx+10, cy), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    print(f"Contorno {i+1}: área={area:.2f}, perímetro={perimeter:.2f}, centro=({cx},{cy})")

cv.imshow('Original', img)
cv.imshow('Umbral', thresh)
cv.imshow('Contornos', img_contours)
cv.waitKey(0)
cv.destroyAllWindows()
