import os
import cv2
import numpy as np
import torch
from yolov9.models.common import DetectMultiBackend
from yolov9.utils.general import non_max_suppression, scale_boxes
from yolov9.utils.torch_utils import select_device
from yolov9.utils.augmentations import letterbox
import matplotlib.pyplot as plt

def predict(image_path, weights='yolov9/runs/train/exp4/weights/best.pt', imgsz=640, conf_thres=0.1, iou_thres=0.45, device='0', data='yolov9/tumor-otak-11/data.yaml'):
    device = select_device(device)
    model = DetectMultiBackend(weights, device=device, data=data)
    model.eval()  # Set model to evaluation mode
    stride = model.stride
    names = model.names

    imgsz = imgsz if isinstance(imgsz, tuple) else (imgsz, imgsz)
    colors = [(139,0,139),(255,228,225),(0,100,0),(0,255,255),(0,0,255),(0,255,0),(255,0,0),(255,191,0),
    (139,139,0),(255,111,131),(147,20,255),(0,127,255),
    (205,89,105),(255,0,255),(205,82,180),(0,0,139),(144,238,144),(255,191,0)]

    # Process each image
    processed_images = []
    imgs = os.listdir(image_path)
    for file in imgs:
        img_path = os.path.join(image_path, file)
        img = cv2.imread(img_path)
        if img is None:
            continue  # Skip files that aren't valid images

        # Preprocess image
        im = letterbox(img, imgsz, stride=stride, auto=True)[0]
        im = im[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB
        im = np.ascontiguousarray(im)
        im = torch.from_numpy(im).to(device).float() / 255.0
        im = im.unsqueeze(0)  # Add batch dimension

        # Inference
        pred = model(im, augment=False, visualize=False)[0]

        # Apply NMS
        pred = non_max_suppression(pred, conf_thres, iou_thres, max_det=1000)

        # Process detections
        for i, det in enumerate(pred):
            if len(det):
                det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], img.shape).round()
                for *xyxy, conf, cls in reversed(det):
                    label = f'{names[int(cls)]} {conf:.2f}'
                    c1, c2 = (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3]))
                    cv2.rectangle(img, c1, c2, colors[int(cls) % len(colors)], thickness=2, lineType=cv2.LINE_AA)
                    cv2.putText(img, label, (c1[0], c1[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, [225, 255, 255], thickness=1, lineType=cv2.LINE_AA)

        # Save or display image
        cv2.imwrite(os.path.join("results", file), img)  # Save the processed image
        processed_images.append(img)  # Collect processed images for return

    return processed_images  # Return the list of processed images

def show_image(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img_rgb)
    plt.title('Processed Image')
    plt.show()

# Example usage
processed_images = predict(image_path='Dataset\Testing/pituitary')
for img in processed_images:
    show_image(img)