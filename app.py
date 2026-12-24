import base64
import json
import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
from treys import Card, Evaluator
import os
import asyncio

MODEL_PATH = os.getenv("MODEL_PATH", "runs/detect/daily_blitz-6/weights/best.pt")
DEFAULT_DEVICE = os.getenv("DEVICE_MODE", "cpu")

model = YOLO(MODEL_PATH)
evaluator = Evaluator()

app = FastAPI(title="Daily Blitz Poker Vision Web", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory="static"), name="static")

def yolo_to_treys(label: str):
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

def group_box(cards_list, pad=14):
    x1 = min(c["box"][0] for c in cards_list) - pad
    y1 = min(c["box"][1] for c in cards_list) - pad
    x2 = max(c["box"][2] for c in cards_list) + pad
    y2 = max(c["box"][3] for c in cards_list) + pad
    return [x1, y1, x2, y2]

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            raw_msg = await ws.receive_text()
            if len(raw_msg) > 1_500_000:  # ~1.5 MB máx
                continue
            try:
                payload = json.loads(raw_msg)
                conf_th = max(0.05, min(0.95, float(payload.get("conf", 0.40))))
                iou_th = max(0.10, min(0.95, float(payload.get("iou", 0.45))))
            except (ValueError, TypeError, KeyError):
                continue
            
            payload = json.loads(raw_msg)

            conf_th = float(payload.get("conf", 0.40))
            iou_th = float(payload.get("iou", 0.45))
            device_mode = DEFAULT_DEVICE

            # Decodificar imagen JPEG enviada en base64 desde el navegador
            img_b64 = payload["image"].split(",")[-1]
            img_bytes = base64.b64decode(img_b64)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            h, w = frame.shape[:2]

            results = (await asyncio.to_thread(
                model.predict,
                frame,
                imgsz=960,
                conf=conf_th,
                iou=iou_th,
                device=device_mode,
                verbose=False,
            ))[0]

            detections = []
            for box in results.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                label = model.names[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                detections.append({
                    "label": label,
                    "treys": yolo_to_treys(label),
                    "conf": round(conf, 2),
                    "box": [x1, y1, x2, y2],
                    "cx": cx,
                    "cy": cy
                })

            # Quedarnos con la detección de mayor confianza por carta
            unique = {}
            for d in detections:
                if d["treys"] is None:
                    continue
                if d["treys"] not in unique or d["conf"] > unique[d["treys"]]["conf"]:
                    unique[d["treys"]] = d
            cards = list(unique.values())

            board, left_hand, right_hand = [], [], []
            if cards:
                ys = [c["cy"] for c in cards]
                mid_y = (min(ys) + max(ys)) / 2 if (max(ys) - min(ys)) > 80 else h * 0.52
                board = [c for c in cards if c["cy"] < mid_y]
                bottom_cards = [c for c in cards if c["cy"] >= mid_y]
                if bottom_cards:
                    mid_x = w / 2
                    left_hand = [c for c in bottom_cards if c["cx"] < mid_x]
                    right_hand = [c for c in bottom_cards if c["cx"] >= mid_x]

            evaluation = None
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
                        winner = "LEFT"
                    elif score_r < score_l:
                        winner = "RIGHT"
                    else:
                        winner = "TIE"

                    evaluation = {
                        "winner": winner,
                        "left_name": name_l,
                        "right_name": name_r,
                        "left_box": group_box(left_hand),
                        "right_box": group_box(right_hand),
                        "board_cards": sorted(c["treys"] for c in board),
                        "left_cards": sorted(c["treys"] for c in left_hand),
                        "right_cards": sorted(c["treys"] for c in right_hand),
                    }
                except Exception as e:
                    evaluation = {"error": str(e)}

            await ws.send_json({
                "width": w,
                "height": h,
                "counts": {
                    "board": len(board),
                    "left": len(left_hand),
                    "right": len(right_hand),
                    "raw": len(detections),
                },
                "board": board,
                "left": left_hand,
                "right": right_hand,
                "evaluation": evaluation,
            })

    except WebSocketDisconnect:
        pass