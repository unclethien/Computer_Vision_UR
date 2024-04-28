import cv2
import numpy as np

class YOLOv9Detector:
    def __init__(self, weights_path='yolov3.weights', config_path='yolov3.cfg', class_names_path='coco.names'):
        # Load YOLOv3 model and class names
        self.net = cv2.dnn.readNet(weights_path, config_path)
        with open(class_names_path, 'r') as f:
            self.classes = f.read().strip().split('\n')

    def detect_tumor_regions(self, image, confidence_threshold=0.5):
        # Convert image to blob and set input
        blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True, crop=False)
        self.net.setInput(blob)

        # Forward pass
        outputs = self.net.forward(self.get_output_layers(self.net))

        # Get bounding boxes, confidences, and class IDs
        boxes = []
        confidences = []
        class_ids = []
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > confidence_threshold:
                    center_x = int(detection[0] * image.shape[1])
                    center_y = int(detection[1] * image.shape[0])
                    w = int(detection[2] * image.shape[1])
                    h = int(detection[3] * image.shape[0])
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        # Apply non-maximum suppression to remove overlapping boxes
        indices = cv2.dnn.NMSBoxes(boxes, confidences, confidence_threshold, 0.4)

        # Extract tumor regions
        tumor_regions = []
        if len(indices) > 0:
            for i in indices.flatten():
                x, y, w, h = boxes[i]
                tumor_regions.append(image[y:y+h, x:x+w])

        return tumor_regions

    def get_output_layers(self, net):
        layer_names = net.getLayerNames()
        output_layers = [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]
        return output_layers
