import cv2
import math
import os
import time
from ultralytics import YOLO
from treys import Card, Evaluator
from collections import Counter, deque

# Cargar tu modelo entrenado
model = YOLO("runs/detect/daily_blitz-4/weights/best.pt")
evaluator = Evaluator()

# Parámetros ajustables en tiempo real
conf_threshold = 0.40
iou_threshold = 0.45
device_mode = "mps"     # Alterna entre "mps" y "cpu" con la tecla 'D'
flip_horizontal = False # Alterna con 'F'
show_raw_debug = True   # Muestra cajas crudas y log en consola (alterna con 'V')

winner_history = deque(maxlen=5)
WIN_NAME = "Daily Blitz Poker Vision"

# Configuración de capturas automáticas por mano
os.makedirs("capturas_manos", exist_ok=True)
last_saved_signature = None
last_candidate_signature = None
stable_count = 0

def yolo_to_treys(label: str):
    """Convierte etiquetas tipo '10H', 'AS', 'KC' al formato de treys ('Th', 'As', 'Kc')."""
    label = label.strip().upper()
    if len(label) < 2:
        return None
    rank = label[:-1]
    suit = label[-1].lower()
    if rank == "10":
        rank = "T"
    if rank not in "23456789TJQKA" or suit not in "cdhs":
        return None
    return f"{rank}{suit}"

def draw_green_arrow(img, direction: str, text: str):
    h, w = img.shape[:2]
    cy = int(h * 0.82)
    color = (0, 255, 0)

    if direction == "LEFT":
        pt_start = (int(w * 0.60), cy)
        pt_end = (int(w * 0.25), cy)
        cv2.arrowedLine(img, pt_start, pt_end, color, 18, tipLength=0.35)
        cv2.putText(img, f"IZQUIERDA ({text})", (int(w * 0.08), cy - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
    elif direction == "RIGHT":
        pt_start = (int(w * 0.40), cy)
        pt_end = (int(w * 0.75), cy)
        cv2.arrowedLine(img, pt_start, pt_end, color, 18, tipLength=0.35)
        cv2.putText(img, f"DERECHA ({text})", (int(w * 0.42), cy - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
    elif direction == "TIE":
        cv2.putText(img, f"EMPATE ({text})", (int(w * 0.32), cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)

def highlight_hand_group(img, cards_list, title: str, color, thickness: int = 5, pulse: bool = False):
    """Dibuja un recuadro envolvente alrededor de una mano; si pulse=True agrega relleno tenue parpadeante."""
    if not cards_list:
        return
    h, w = img.shape[:2]
    pad = 14
    x1 = max(0, min(c["box"][0] for c in cards_list) - pad)
    y1 = max(0, min(c["box"][1] for c in cards_list) - pad)
    x2 = min(w, max(c["box"][2] for c in cards_list) + pad)
    y2 = min(h, max(c["box"][3] for c in cards_list) + pad)

    if pulse:
        # Pulso suave entre 0.08 y 0.32 de opacidad (aprox. 2 parpadeos por segundo)
        t = time.time()
        wave = (math.sin(t * 7.0) + 1.0) / 2.0
        alpha = 0.08 + 0.24 * wave

        # Alterna el color entre amarillo (0, 255, 255) y rojo (0, 0, 255)
        active_color = (0, 255, 255) if int(t * 3.0) % 2 == 0 else (0, 0, 255)

        overlay = img.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), active_color, -1)
        cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)
        border_color = active_color
    else:
        border_color = color

    cv2.rectangle(img, (x1, y1), (x2, y2), border_color, thickness)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.85
    text_thickness = 2
    (tw, th), baseline = cv2.getTextSize(title, font, scale, text_thickness)
    ty = max(th + 10, y1 - 8)
    cv2.rectangle(img, (x1, ty - th - 10), (x1 + tw + 16, ty + baseline), border_color, -1)
    cv2.putText(img, title, (x1 + 8, ty - 4), font, scale, (0, 0, 0), text_thickness)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("ERROR: No se pudo abrir la cámara (índice 0).")
    exit()

# --- FORZAR APERTURA DE VENTANA EN MACOS ---
cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN_NAME, 1280, 720)
cv2.moveWindow(WIN_NAME, 100, 100)
cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_TOPMOST, 1)
cv2.waitKey(1)

print("=== CONTROLES EN VIVO (con la ventana de video seleccionada) ===")
print("  [-] / [+]  : Bajar / Subir confianza (conf)")
print("  [[] / []]  : Bajar / Subir IoU")
print("  [D]        : Cambiar entre MPS (GPU M3) y CPU")
print("  [F]        : Invertir imagen horizontalmente (Espejo)")
print("  [V]        : Activar / Desactivar cajas crudas de debug")
print("  [Q]        : Salir")

prev_time = time.time()
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("No se recibió frame de la cámara.")
        break

    if flip_horizontal:
        frame = cv2.flip(frame, 1)

    now = time.time()
    fps = 1.0 / max(now - prev_time, 1e-6)
    prev_time = now
    frame_count += 1

    results = model.predict(
        frame,
        conf=conf_threshold,
        iou=iou_threshold,
        device=device_mode,
        verbose=False
    )[0]

    raw_detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        raw_detections.append({
            "label": label,
            "treys": yolo_to_treys(label),
            "conf": conf,
            "box": (x1, y1, x2, y2),
            "cx": cx,
            "cy": cy
        })

    if show_raw_debug and frame_count % 15 == 0:
        summary = [(d["label"], round(d["conf"], 2)) for d in raw_detections]
        print(f"[{device_mode.upper()} | conf={conf_threshold:.2f} | iou={iou_threshold:.2f}] Raw ({len(summary)}): {summary}")

    if show_raw_debug:
        for d in raw_detections:
            x1, y1, x2, y2 = d["box"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 1)
            cv2.putText(frame, f"{d['label']} {d['conf']:.2f}", (x1, y2 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

    # Eliminar duplicados por clase quedándonos con el de mayor confianza
    unique = {}
    for d in raw_detections:
        if d["treys"] is None:
            continue
        if d["treys"] not in unique or d["conf"] > unique[d["treys"]]["conf"]:
            unique[d["treys"]] = d
    cards = list(unique.values())

    board, left_hand, right_hand = [], [], []
    if cards:
        ys = [c["cy"] for c in cards]
        mid_y = (min(ys) + max(ys)) / 2 if (max(ys) - min(ys)) > 80 else frame.shape[0] * 0.52

        top_cards = [c for c in cards if c["cy"] < mid_y]
        bottom_cards = [c for c in cards if c["cy"] >= mid_y]

        board = top_cards
        if bottom_cards:
            mid_x = frame.shape[1] / 2
            left_hand = [c for c in bottom_cards if c["cx"] < mid_x]
            right_hand = [c for c in bottom_cards if c["cx"] >= mid_x]

    for c in board:
        x1, y1, x2, y2 = c["box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 3)
        cv2.putText(frame, f"{c['label']} {c['conf']:.2f}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

    for c in left_hand:
        x1, y1, x2, y2 = c["box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.putText(frame, f"L:{c['label']}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    for c in right_hand:
        x1, y1, x2, y2 = c["box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.putText(frame, f"R:{c['label']}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    hud_top = f"Mesa: {len(board)}/5 | Izq: {len(left_hand)}/2 | Der: {len(right_hand)}/2 | Raw: {len(raw_detections)}"
    hud_params = f"conf: {conf_threshold:.2f} (-/+) | iou: {iou_threshold:.2f} ([/]) | dev: {device_mode.upper()} (D) | FPS: {fps:.1f}"
    cv2.putText(frame, hud_top, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    cv2.putText(frame, hud_params, (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    if len(board) == 5 and len(left_hand) == 2 and len(right_hand) == 2:
        try:
            t_board = [Card.new(c["treys"]) for c in board]
            t_left = [Card.new(c["treys"]) for c in left_hand]
            t_right = [Card.new(c["treys"]) for c in right_hand]

            score_l = evaluator.evaluate(t_board, t_left)
            score_r = evaluator.evaluate(t_board, t_right)

            name_l = evaluator.class_to_string(evaluator.get_rank_class(score_l))
            name_r = evaluator.class_to_string(evaluator.get_rank_class(score_r))

            if score_l < score_r:
                winner_history.append(("LEFT", name_l, name_r))
                result_label = f"IZQ_{name_l}_vs_{name_r}"
                highlight_hand_group(frame, left_hand, f"GANADORA: {name_l}", (0, 255, 255), thickness=5, pulse=True)
                highlight_hand_group(frame, right_hand, f"{name_r}", (160, 160, 160), thickness=2, pulse=False)
            elif score_r < score_l:
                winner_history.append(("RIGHT", name_r, name_l))
                result_label = f"DER_{name_r}_vs_{name_l}"
                highlight_hand_group(frame, right_hand, f"GANADORA: {name_r}", (0, 255, 255), thickness=5, pulse=True)
                highlight_hand_group(frame, left_hand, f"{name_l}", (160, 160, 160), thickness=2, pulse=False)
            else:
                winner_history.append(("TIE", name_l, name_r))
                result_label = f"EMPATE_{name_l}"
                highlight_hand_group(frame, left_hand, f"EMPATE: {name_l}", (0, 255, 255), thickness=4, pulse=True)
                highlight_hand_group(frame, right_hand, f"EMPATE: {name_r}", (0, 255, 255), thickness=4, pulse=True)

            # Flecha verde comentada por ahora:
            # most_common = Counter([w[0] for w in winner_history]).most_common(1)[0][0]
            # last_entry = next(w for w in reversed(winner_history) if w[0] == most_common)
            # draw_green_arrow(frame, most_common, last_entry[1])

            # Firma única de la mano actual para el pantallazo automático
            current_signature = (
                tuple(sorted(c["treys"] for c in board)),
                tuple(sorted(c["treys"] for c in left_hand)),
                tuple(sorted(c["treys"] for c in right_hand)),
            )

            if current_signature == last_candidate_signature:
                stable_count += 1
            else:
                last_candidate_signature = current_signature
                stable_count = 1

            # Guardar pantallazo cuando lleva 2 frames iguales seguidos y es una mano nueva
            if stable_count >= 2 and current_signature != last_saved_signature:
                last_saved_signature = current_signature
                ts = int(time.time())
                filename = f"capturas_manos/mano_{ts}_{result_label.replace(' ', '_')}.jpg"
                cv2.imwrite(filename, frame)
                print(
                    f"[CAPTURA GUARDADA] {filename}\n"
                    f"   Mesa: {current_signature[0]} | Izq: {current_signature[1]} ({name_l}) | Der: {current_signature[2]} ({name_r})"
                )

        except Exception as e:
            cv2.putText(frame, f"Error eval: {e}", (20, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow(WIN_NAME, frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key in (ord('-'), ord('_')):
        conf_threshold = max(0.05, round(conf_threshold - 0.05, 2))
    elif key in (ord('+'), ord('=')):
        conf_threshold = min(0.95, round(conf_threshold + 0.05, 2))
    elif key == ord('['):
        iou_threshold = max(0.10, round(iou_threshold - 0.05, 2))
    elif key == ord(']'):
        iou_threshold = min(0.95, round(iou_threshold + 0.05, 2))
    elif key == ord('d'):
        device_mode = "cpu" if device_mode == "mps" else "mps"
    elif key == ord('f'):
        flip_horizontal = not flip_horizontal
    elif key == ord('v'):
        show_raw_debug = not show_raw_debug

cap.release()
cv2.destroyAllWindows()