import torch
import numpy as np
import cv2
from PIL import Image
from yolov9.models.common import DetectMultiBackend
from yolov9.utils.general import non_max_suppression, scale_boxes
from yolov9.utils.torch_utils import select_device, smart_inference_mode
from yolov9.utils.augmentations import letterbox
import supervision as sv

class YOLOv9Detector:
    def __init__(self, weights='yolov9-c.pt', device='0', data='data/coco.yaml', imgsz=640):
        self.device = select_device(device)
        self.imgsz = imgsz
        self.model = DetectMultiBackend(weights, device=self.device, fp16=False, data=data)
        self.stride = self.model.stride
        self.names = self.model.names
        self.pt = self.model.pt
        self.conf_thres = 0.1  # Confidence threshold for detection
        self.iou_thres = 0.45  # IOU threshold for NMS

    def detect_tumor_regions(self, image_path):
        # Load image
        image = Image.open(image_path)
        img0 = np.array(image)
        img = letterbox(img0, self.imgsz, stride=self.stride, auto=True)[0]
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(self.device).float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # Inference
        pred = self.model(img, augment=False, visualize=False)

        # Apply NMS
        pred = non_max_suppression(pred[0][0], self.conf_thres, self.iou_thres, classes=None, max_det=1000)

        # Process detections
        tumor_regions = []
        if pred:
            det = pred[0]
            if len(det):
                det[:, :4] = scale_boxes(img.shape[2:], det[:, :4], img0.shape).round()
                for *xyxy, conf, cls in reversed(det):
                    if conf > self.conf_thres:
                        x1, y1, x2, y2 = [int(x) for x in xyxy]
                        tumor_regions.append(img0[y1:y2, x1:x2])

        return tumor_regions
