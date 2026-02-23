import cv2 as cv
import numpy as np

digits = cv.imread('digits.png', cv.IMREAD_GRAYSCALE)

cells = [np.hsplit(row, 100) for row in np.vsplit(digits, 50)]
x = np.array(cells)
train = x[:, :].reshape(-1, 400).astype(np.float32)

k = np.arange(10)
train_labels = np.repeat(k, 500)[:, np.newaxis]

knn = cv.ml.KNearest_create()
knn.train(train, cv.ml.ROW_SAMPLE, train_labels)

test_digits = cv.imread('test_digits.png', cv.IMREAD_GRAYSCALE)
cells_test = [np.hsplit(row, 100) for row in np.vsplit(test_digits, 50)]
x_test = np.array(cells_test)
test = x_test[:, :].reshape(-1, 400).astype(np.float32)


k = 3 
ret, result, neighbours, dist = knn.findNearest(test, k)

print("Clasificación completada.")
