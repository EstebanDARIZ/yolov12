import argparse
from pathlib import Path
import random
import shutil

'''
Split a dataset of images and YOLO labels into train and val sets by moving files.
Example usage:
python split_img_labels.py --images /home/esteban-dreau-darizcuren/doctorat/dataset/dataset_yolo_format/dataset_step_10_yolo/images \
    --labels /home/esteban-dreau-darizcuren/doctorat/dataset/dataset_yolo_format/dataset_step_10_yolo/labels \
    --split 0.8
'''

def split_dataset(images_dir, labels_dir, split=0.8):
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)

    # On crée train/val dans les dossiers EXISTANTS
    train_img_dir = images_dir / "train"
    val_img_dir = images_dir / "val"
    train_lbl_dir = labels_dir / "train"
    val_lbl_dir = labels_dir / "val"

    # IMPORTANT : parents=True pour créer l'arbo
    train_img_dir.mkdir(parents=True, exist_ok=True)
    val_img_dir.mkdir(parents=True, exist_ok=True)
    train_lbl_dir.mkdir(parents=True, exist_ok=True)
    val_lbl_dir.mkdir(parents=True, exist_ok=True)

    IMG_EXTS = {".jpg", ".jpeg", ".png"}

    # Liste SEULEMENT des images au niveau racine
    images = [
        img for img in images_dir.iterdir()
        if img.is_file() and img.suffix.lower() in IMG_EXTS
    ]

    if not images:
        print(f"[ERREUR] Aucune image trouvée dans {images_dir}.")
        return

    print(f"[INFO] {len(images)} images trouvées dans {images_dir}")

    random.shuffle(images)
    split_idx = int(len(images) * split)

    train_files = images[:split_idx]
    val_files = images[split_idx:]

    print(f"[INFO] Train: {len(train_files)} images")
    print(f"[INFO] Val:   {len(val_files)} images")

    # ---------------------------
    #          TRAIN
    # ---------------------------
    for img in train_files:
        label = labels_dir / f"{img.stem}.txt"
        new_img = train_img_dir / img.name
        new_lbl = train_lbl_dir / f"{img.stem}.txt"

        # Déplace image
        shutil.move(str(img), str(new_img))

        # Déplace label
        if label.exists():
            shutil.move(str(label), str(new_lbl))
        else:
            new_lbl.write_text("")  # label vide si absent
            print(f"[WARN] Label absent pour {img.name} → label vide créé (train).")

    # ---------------------------
    #          VAL
    # ---------------------------
    for img in val_files:
        label = labels_dir / f"{img.stem}.txt"
        new_img = val_img_dir / img.name
        new_lbl = val_lbl_dir / f"{img.stem}.txt"

        shutil.move(str(img), str(new_img))

        if label.exists():
            shutil.move(str(label), str(new_lbl))
        else:
            new_lbl.write_text("")
            print(f"[WARN] Label absent pour {img.name} → label vide créé (val).")

    print("\n===== SPLIT TERMINÉ AVEC SUCCÈS =====")
    print(f"Images train → {train_img_dir}")
    print(f"Images val   → {val_img_dir}")
    print(f"Labels train → {train_lbl_dir}")
    print(f"Labels val   → {val_lbl_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split images + labels YOLO (move only, no copy)."
    )
    parser.add_argument("--images", required=True, help="Chemin dossier images")
    parser.add_argument("--labels", required=True, help="Chemin dossier labels YOLO")
    parser.add_argument("--split", type=float, default=0.8, help="Proportion train")

    args = parser.parse_args()
    split_dataset(args.images, args.labels, split=args.split)
