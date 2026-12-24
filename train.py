from ultralytics import YOLO

# Partimos de tu modelo base con las 52 cartas
model = YOLO("base_cards.pt")

model.train(
    data="dataset_final/data.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device="mps",        # Usa la GPU integrada de tu MacBook Pro M3
    patience=12,         # Detiene si ya no mejora
    fliplr=0.0,          # Desactiva espejo horizontal para no invertir números/letras
    name="daily_blitz"
)