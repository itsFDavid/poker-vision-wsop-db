import os
import shutil
from ultralytics import YOLO

# 1. Cargamos el modelo preentrenado con las 52 cartas
model = YOLO("base_cards.pt")

input_dir = "dataset_raw"
output_images = "dataset_yolo/images"
output_labels = "dataset_yolo/labels"

os.makedirs(output_images, exist_ok=True)
os.makedirs(output_labels, exist_ok=True)

# 2. Guardamos el archivo classes.txt con el orden exacto de las 52 clases del modelo
with open("dataset_yolo/classes.txt", "w") as f:
    for idx in sorted(model.names.keys()):
        f.write(f"{model.names[idx]}\n")

# 3. Auto-etiquetamos cada captura
for filename in os.listdir(input_dir):
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img_path = os.path.join(input_dir, filename)
    results = model.predict(img_path, conf=0.35, verbose=False)[0]

    # Copiamos la imagen
    shutil.copy(img_path, os.path.join(output_images, filename))

    # Escribimos las etiquetas detectadas en formato YOLO (class_id cx cy w h)
    label_name = os.path.splitext(filename)[0] + ".txt"
    with open(os.path.join(output_labels, label_name), "w") as f:
        for box in results.boxes:
            cls_id = int(box.cls[0])
            x, y, w, h = box.xywhn[0].tolist()
            f.write(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

print("¡Auto-etiquetado listo en la carpeta 'dataset_yolo'!")