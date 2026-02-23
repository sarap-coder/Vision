import cv2


def createROI(img, x, y, width=400, height=400):

    return img[y:y+height, x:x+width]

img = cv2.imread(r"C:\Users\sarap\Desktop\Opencv\DIP4E Book Images Global Edition\lena.tif", cv2.IMREAD_COLOR)

roi = createROI(img, 400, 400)

cv2.imshow("Imagen",roi)

cv2.waitKey(0)

cv2.imwrite("lena2.tif",roi)