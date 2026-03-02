import cv2
from pathlib import Path
import argparse
import matplotlib.pyplot as plt

'''
Visualize a YOLO format annotation (class x_center y_center w h) on an image.
Exemple usage:
python visualize_yolo.py --img /home/esteban-dreau-darizcuren/doctorat/dataset/dataset/images/train/L_frame_16295.jpg \
    --label /home/esteban-dreau-darizcuren/doctorat/dataset/dataset_yolov12/train/L_frame_16295.txt \
    --classes class1 class2 class3
'''

def draw_yolo_bboxes(image_path, label_path, class_names=None):
    """
    Affiche une image avec ses annotations YOLO (x_center, y_center, w, h)
    """

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Impossible de charger l'image : {image_path}")

    h, w, _ = img.shape

    label_path = Path(label_path)
    if not label_path.exists():
        print(f"[WARN] Pas de fichier label pour {image_path.name}")
        return img

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            print(f"[WARN] Ligne ignorée dans {label_path.name} : {line}")
            continue

        cls, x_center, y_center, bw, bh = parts
        cls = int(cls)
        x_center, y_center, bw, bh = map(float, (x_center, y_center, bw, bh))

        # Convert YOLO -> pixel coordinates
        xmin = int((x_center - bw / 2) * w)
        ymin = int((y_center - bh / 2) * h)
        xmax = int((x_center + bw / 2) * w)
        ymax = int((y_center + bh / 2) * h)

        # Draw bbox
        color = (0, 255, 0)  # green
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), color, 2)

        # Draw class text
        if class_names:
            label = class_names[cls]
        else:
            label = str(cls)

        cv2.putText(
            img, label,
            (xmin, ymin - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, color, 2
        )

    return img


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualiser une image + labels YOLO")
    parser.add_argument("--img", required=True, help="Chemin vers l'image")
    parser.add_argument("--label", required=True, help="Chemin vers le label YOLO")
    parser.add_argument("--classes", nargs="*", help="Liste des noms de classes")

    args = parser.parse_args()

    img = draw_yolo_bboxes(
        Path(args.img),
        Path(args.label),
        class_names=args.classes
    )

    # Affichage avec matplotlib
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(8, 8))
    plt.imshow(img_rgb)
    plt.axis("off")
    plt.show()
