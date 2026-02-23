import cv2 as cv
import numpy as np

img = cv.imread(r"C:\Users\sarap\Desktop\Opencv\DIP4E Book Images Global Edition\hurricane-katrina.tif", cv.IMREAD_COLOR)
cv.imshow("Original", img)
cv.waitKey(0)
cv.destroyAllWindows()

def exponentialTransformation(img,c,gamma):
    normalizado = img / 255.0
    
    transformada = c * (normalizado ** gamma)
    
    transformada = np.clip(transformada * 255, 0, 255).astype(np.uint8)
    
    return transformada


exp1 = exponentialTransformation(img, c=5.0, gamma=0.5)
exp2 = exponentialTransformation(img, c=1.0, gamma=5.0)

cv.imshow("Gamma 0.5", exp1)
cv.imshow("Gamma 5.0", exp2)
cv.waitKey(0)
cv.destroyAllWindows()

def generalTransformation(img, alpha=1.0, beta=0.0):
    return cv.convertScaleAbs(img, alpha=alpha, beta=beta)

lin1 = generalTransformation(img, alpha=4, beta=0)
lin2 = generalTransformation(img, alpha=1.0, beta=50)

cv.imshow("Alfa 4, Beta 0", lin1)
cv.imshow("Alfa 1.0, Beta 50", lin2)
cv.waitKey(0)
cv.destroyAllWindows()
