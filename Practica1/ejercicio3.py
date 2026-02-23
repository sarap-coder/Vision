import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- Funciones auxiliares ---
def calculateBrightnessContrast(frame):
    """
    Calcula brillo y contraste usando NumPy
    - brillo = media de intensidades en escala de grises
    - contraste = desviación estándar de intensidades
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brillo = np.mean(gray)
    contraste = np.std(gray)
    return brillo, contraste

def calculateBrightnessContrastManual(frame):
    """
    Cálculo manual de brillo y contraste:
    - brillo: media = suma(pixel)/N
    - contraste: raíz de la varianza
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pixels = gray.flatten()
    brillo = sum(pixels) / len(pixels)
    contraste = np.sqrt(sum((p - brillo) ** 2 for p in pixels) / len(pixels))
    return brillo, contraste


# --- Inicializar cámara ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("No se pudo abrir la cámara")
    exit()

# --- Configurar Matplotlib en modo interactivo ---
plt.ion()
fig, ax = plt.subplots()
line_r, = ax.plot(np.zeros(256), color='r')
line_g, = ax.plot(np.zeros(256), color='g')
line_b, = ax.plot(np.zeros(256), color='b')
ax.set_xlim([0, 256])
ax.set_ylim([0, 10000])  # puedes ajustar el rango según la escena

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- Brillo y contraste ---
    brillo, contraste = calculateBrightnessContrast(frame)
    brillo_m, contraste_m = calculateBrightnessContrastManual(frame)

    print(f"Auto: Brillo={brillo:.2f}, Contraste={contraste:.2f} | "
          f"Manual: Brillo={brillo_m:.2f}, Contraste={contraste_m:.2f}")

    # --- Separar canales de color ---
    b, g, r = cv2.split(frame)

    # --- Calcular histogramas ---
    hist_b = cv2.calcHist([b], [0], None, [256], [0, 256])
    hist_g = cv2.calcHist([g], [0], None, [256], [0, 256])
    hist_r = cv2.calcHist([r], [0], None, [256], [0, 256])

    # --- Actualizar gráficas en tiempo real ---
    line_r.set_ydata(hist_r)
    line_g.set_ydata(hist_g)
    line_b.set_ydata(hist_b)
    plt.draw()
    plt.pause(0.001)

    # --- Mostrar frame ---
    cv2.imshow('Video', frame)

    # Salir con 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
plt.close(fig)
