from ultralytics import YOLO
import os
from pathlib import Path
import time

# ----------------------------
# Load model
# ----------------------------
start_load = time.time()
model = YOLO('/home/esteban-dreau-darizcuren/doctorat/code/detector/yolov12/runs/detect/train/weights/best.pt')
print("Loading time:", time.time() - start_load)
model.info()

# ----------------------------
# Paths
# ----------------------------
input_dir = '/home/esteban-dreau-darizcuren/doctorat/dataset/dataset_test_2.0/images'
output_dir = '/home/esteban-dreau-darizcuren/doctorat/code/detector/yolov12/output/dataset_test'
Path(output_dir).mkdir(parents=True, exist_ok=True)

# ----------------------------
# Warmup (important)
# ----------------------------
dummy_img = os.path.join(input_dir, os.listdir(input_dir)[0])
for _ in range(5):
    _ = model(dummy_img)

# ----------------------------
# Inference + timing
# ----------------------------
num_images = 0
start_infer = time.time()

for image_file in os.listdir(input_dir):
    if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
        image_path = os.path.join(input_dir, image_file)

        results = model(image_path, conf=0.85)

        for result in results:
            output_path = os.path.join(output_dir, f'result_{image_file}')
            result.save(filename=output_path)

        num_images += 1

elapsed = time.time() - start_infer

print("\n==============================")
print(f"Images processed : {num_images}")
print(f"Total inference time : {elapsed:.3f} s")
print(f"Time per image : {elapsed/num_images:.6f} s")
print(f"FPS : {num_images/elapsed:.2f}")
print("==============================")
