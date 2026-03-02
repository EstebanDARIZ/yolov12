from ultralytics import YOLO


model = YOLO("yolo12n.pt")  # load a pretrained YOLOv12n model

results = model.train(cfg="train_custom.yaml") # train the model
print("Training completed.")

# results = model("5.png")  # inference on an image
# results.show()  # display results

