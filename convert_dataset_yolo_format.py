import argparse
from pathlib import Path
from PIL import Image

'''
Convert annotations from custom format (class xmin ymin xmax ymax) to YOLO format (class x_center y_center width height).
Exemple usage:
python convert_dataset_yolo_format.py --images /home/esteban-dreau-darizcuren/doctorat/dataset/dataset_step_10/images \
    --labels /home/esteban-dreau-darizcuren/doctorat/dataset/dataset_step_10/labels  \
    --out /home/esteban-dreau-darizcuren/doctorat/dataset/dataset_yolo_format/dataset_step_10_yolo/labels
'''

def convert_annotations(images_dir, labels_dir, out_labels_dir):
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    out_labels_dir = Path(out_labels_dir)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    IMG_EXTS = {".jpg", ".jpeg", ".png"}

    for img_path in images_dir.iterdir():
        if img_path.suffix.lower() not in IMG_EXTS:
            continue

        label_path = labels_dir / f"{img_path.stem}.txt"

        # Taille image
        with Image.open(img_path) as im:
            w, h = im.size

        lines_out = []

        if label_path.exists():
            with open(label_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    parts = line.split()
                    if len(parts) < 5:
                        print(f"[WARN] Ligne bizarre dans {label_path.name}: {line}")
                        continue

                    cls = int(parts[0])

                    # On ignore les lignes avec "0", ce qui signifie background
                    if cls == 0:
                        continue

                    xmin, ymin, xmax, ymax = map(float, parts[1:5])

                    # Conversion old classes 1..5 -> YOLO 0..4
                    yolo_cls = cls - 1

                    # Convert CUSTOM -> YOLO
                    x_center = (xmin + xmax) / 2.0 / w
                    y_center = (ymin + ymax) / 2.0 / h
                    bw = (xmax - xmin) / w
                    bh = (ymax - ymin) / h

                    # Clamp [0,1]
                    x_center = max(0.0, min(1.0, x_center))
                    y_center = max(0.0, min(1.0, y_center))
                    bw = max(0.0, min(1.0, bw))
                    bh = max(0.0, min(1.0, bh))

                    lines_out.append(
                        f"{yolo_cls} {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}"
                    )
        else:
            print(f"[WARN] Aucun fichier label pour {img_path.name}. Création d’un label vide.")

        # Fichier YOLO généré (peut être vide → c'est OK pour YOLO)
        out_file = out_labels_dir / f"{img_path.stem}.txt"
        with open(out_file, "w") as f:
            f.write("\n".join(lines_out))

        print(f"[OK] {label_path.name if label_path.exists() else img_path.stem+'.txt'} -> {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convertir annotations (VOC xmin ymin xmax ymax) -> YOLO format.")
    parser.add_argument("--images", type=str, required=True, help="Dossier contenant les images")
    parser.add_argument("--labels", type=str, required=True, help="Dossier contenant les labels source")
    parser.add_argument("--out", type=str, default="labels_yolo", help="Dossier de sortie pour les labels YOLO")

    args = parser.parse_args()

    convert_annotations(args.images, args.labels, args.out)
