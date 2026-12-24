import base64
import json
import logging
import os
import time
import asyncio

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
from treys import Card, Evaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("poker-vision")

MODEL_PATH = os.getenv("MODEL_PATH", "runs/detect/daily_blitz-6/weights/best.pt")
DEFAULT_DEVICE = os.getenv("DEVICE_MODE", "cpu")
IMGSZ = int(os.getenv("IMGSZ", "640"))

logger.info(f"Cargando modelo: {MODEL_PATH} | device={DEFAULT_DEVICE} | imgsz={IMGSZ}")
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
    return {"status": "ok", "imgsz": IMGSZ, "device": DEFAULT_DEVICE}

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    logger.info("Cliente WebSocket conectado")
    frame_count = 0
    try:
        while True:
            t_start = time.perf_counter()
            raw_msg = await ws.receive_text()
            if len(raw_msg) > 1_500_000:  # ~1.5 MB máx
                logger.warning(f"Payload descartado por tamaño: {len(raw_msg)/1024:.0f} KB")
                continue

            try:
                payload = json.loads(raw_msg)
                conf_th = max(0.05, min(0.95, float(payload.get("conf", 0.40))))
                iou_th = max(0.10, min(0.95, float(payload.get("iou", 0.45))))
            except (ValueError, TypeError, KeyError):
                continue

            device_mode = DEFAULT_DEVICE

            # Decodificar imagen JPEG
            t_dec0 = time.perf_counter()
            img_b64 = payload["image"].split(",")[-1]
            img_bytes = base64.b64decode(img_b64)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            decode_ms = (time.perf_counter() - t_dec0) * 1000
            h, w = frame.shape[:2]

            # Inferencia YOLO
            t_inf0 = time.perf_counter()
            results = (await asyncio.to_thread(
                model.predict,
                frame,
                imgsz=IMGSZ,
                conf=conf_th,
                iou=iou_th,
                device=device_mode,
                verbose=False,
            ))[0]
            infer_ms = (time.perf_counter() - t_inf0) * 1000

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

            unique = {}
            for d in detections:
                if d["treys"] is None:
                    continue
                if d["treys"] not in unique or d["conf"] > unique[d["treys"]]["conf"]:
                    unique[d["treys"]] = d
            cards = list(unique.values())
            if len(cards) > 9:
                cards = sorted(cards, key=lambda c: c["conf"], reverse=True)[:9]

            board, left_hand, right_hand = [], [], []
            if len(cards) == 9:
                sorted_by_y = sorted(cards, key=lambda c: c["cy"])
                board = sorted_by_y[:5]
                bottom_cards = sorted_by_y[5:]
                mid_x = sum(c["cx"] for c in bottom_cards) / 4
                left_hand = [c for c in bottom_cards if c["cx"] < mid_x]
                right_hand = [c for c in bottom_cards if c["cx"] >= mid_x]
            elif cards:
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

                    winner = "LEFT" if score_l < score_r else ("RIGHT" if score_r < score_l else "TIE")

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

            total_ms = (time.perf_counter() - t_start) * 1000
            avg_conf = round(sum(d["conf"] for d in detections) / len(detections), 2) if detections else 0.0
            payload_kb = round(len(raw_msg) / 1024, 1)

            frame_count += 1
            if frame_count % 10 == 0:  # loguear cada 10 frames para no inundar Dokploy
                logger.info(
                    f"frame={frame_count} | {w}x{h} ({payload_kb}KB) | "
                    f"dec={decode_ms:.1f}ms inf={infer_ms:.0f}ms tot={total_ms:.0f}ms | "
                    f"raw={len(detections)} uniq={len(cards)} avg_conf={avg_conf:.2f} | "
                    f"B={len(board)} L={len(left_hand)} R={len(right_hand)}"
                )

            await ws.send_json({
                "width": w,
                "height": h,
                "counts": {
                    "board": len(board),
                    "left": len(left_hand),
                    "right": len(right_hand),
                    "raw": len(detections),
                },
                "metrics": {
                    "infer_ms": round(infer_ms, 1),
                    "decode_ms": round(decode_ms, 1),
                    "total_ms": round(total_ms, 1),
                    "payload_kb": payload_kb,
                    "avg_conf": avg_conf,
                    "imgsz": IMGSZ,
                },
                "board": board,
                "left": left_hand,
                "right": right_hand,
                "evaluation": evaluation,
            })

    except WebSocketDisconnect:
        logger.info(f"Cliente WebSocket desconectado (frames={frame_count})")