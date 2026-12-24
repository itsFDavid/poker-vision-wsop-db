from ultralytics import YOLO

# Partimos de tu modelo base con las 52 cartas
model = YOLO("base_cards.pt")

model.train(
    data="dataset_final/data.yaml",  
    epochs=60,                       # con fine-tuning 50-60 épocas bastan
    imgsz=960,                       # resolución alta para ver cartas pequeñas
    batch=8,                         # bájalo a 4 si tu M3 se queda corto de memoria con 960
    device="mps",
    scale=0.7,                       # encoge/agranda hasta ±70% (simula estar a 20-40 cm)
    mosaic=1.0,                      # pega 4 imágenes juntas (las cartas quedan chiquitas)
    mixup=0.1,
    degrees=5.0,                     # leve inclinación de cámara
    patience=15,
    name="daily_blitz-7-960",
)