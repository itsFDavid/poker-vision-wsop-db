import cv2
import os
import time

os.makedirs("dataset_raw", exist_ok=True)

# 0 suele ser la cámara integrada de la MacBook (si tienes Continuity Camera activa con el iPhone, puede ser 1)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

count = 0
auto_capture = False
last_capture_time = 0

print("Controles:")
print("  [ESPACIO] -> Capturar 1 foto")
print("  [R]       -> Activar/Desactivar captura automática cada 0.5s")
print("  [Q]       -> Salir")

while True:
    ret, frame = cap.read()
    if not ret:
        print("No se pudo acceder a la cámara.")
        break

    # Si ves las letras al revés en la ventana, descomenta la siguiente línea:
    # frame = cv2.flip(frame, 1)

    display = frame.copy()
    status = "AUTO: ON" if auto_capture else "MANUAL"
    cv2.putText(display, f"Fotos: {count} | {status}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Captura Dataset Poker", display)
    key = cv2.waitKey(1) & 0xFF

    now = time.time()
    if key == ord(' ') or (auto_capture and now - last_capture_time >= 0.5):
        filename = f"dataset_raw/frame_{int(now * 1000)}.jpg"
        cv2.imwrite(filename, frame)
        count += 1
        last_capture_time = now
        print(f"Guardada: {filename}")

    elif key == ord('r'):
        auto_capture = not auto_capture

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()