from ultralytics import YOLO
import os
from pathlib import Path

import time 
from codecarbon import OfflineEmissionsTracker

# tracker = OfflineEmissionsTracker(country_iso_code="FRA")
# tracker.start()

start_load = time.time()
model = YOLO('/home/esteban-dreau-darizcuren/doctorat/code/detector/yolov12/runs/detect/train/weights/best.pt')
print("Loading time : ", time.time() - start_load)
model.info()


input_dir = '/home/esteban-dreau-darizcuren/doctorat/dataset/dataset_test_2.0/images'
output_dir = '/home/esteban-dreau-darizcuren/doctorat/code/detector/yolov12/output/dataset_test'
Path(output_dir).mkdir(parents=True, exist_ok=True)

for image_file in os.listdir(input_dir):
    if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
        image_path = os.path.join(input_dir, image_file)
        results = model(image_path, conf=0.85)
        
        for result in results:
            output_path = os.path.join(output_dir, f'result_{image_file}')
            result.save(filename=output_path)

# tracker.stop()

# results = moodel('5.png')  # inference on an image

# for result in results:
#     boxes = result.boxes  # Boxes object for bounding box outputs
#     masks = result.masks  # Masks object for segmentation masks outputs
#     keypoints = result.keypoints  # Keypoints object for pose outputs
#     probs = result.probs  # Probs object for classification outputs
#     obb = result.obb  # Oriented boxes object for OBB outputs
#     result.show()  # display to screen
#     # result.save(filename="result.jpg")  # save to disk