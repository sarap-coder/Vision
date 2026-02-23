import cv2 as cv
import numpy as np

img = cv.imread(r"C:\Users\sarap\Desktop\Opencv\DIP4E Book Images Global Edition\building-600by600.tif", cv.IMREAD_COLOR)

rows2, cols2 = img.shape[:2]

pts1 = np.float32([[100, 100], [500, 100], [100, 500], [500, 500]])


pts2 = np.float32([[50, 150], [500, 50], [150, 550], [450, 500]])


M = cv.getPerspectiveTransform(pts1, pts2)
dst2 = cv.warpPerspective(img, M, (cols2, rows2))

cv.imshow("Building Perspectiva", dst2)
cv.waitKey(0)
cv.destroyAllWindows()
