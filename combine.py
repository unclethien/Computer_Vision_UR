import os
import numpy as np
from PIL import Image
from keras.applications.inception_v3 import InceptionV3, preprocess_input
from keras.models import Model
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
import cv2


import torch
import cv2
import numpy as np
from yolov9.models.common import DetectMultiBackend
from yolov9.utils.general import non_max_suppression, scale_boxes
from yolov9.utils.torch_utils import select_device, smart_inference_mode
from yolov9.utils.augmentations import letterbox
import PIL.Image
import supervision as sv

@smart_inference_mode()
def predict(image_path, weights='best.pt', imgsz=640, conf_thres=0.1, iou_thres=0.45, device='0', data='tumor-otak-11\data.yaml'):
    # Initialize
    device = select_device(device)
    model = DetectMultiBackend(weights, device=device, fp16=False, data=data)
    stride, names, pt = model.stride, model.names, model.pt

    # Load image
    image = PIL.Image.open(image_path)
    img0 = np.array(image)
    assert img0 is not None, f'Image Not Found {image_path}'
    img = letterbox(img0, imgsz, stride=stride, auto=True)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(device).float()
    img /= 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    # Init bounding box annotator and label annotator
    bounding_box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator(text_position=sv.Position.CENTER)

    # Inference
    pred = model(img, augment=False, visualize=False)

    # Apply NMS
    pred = non_max_suppression(pred[0][0], conf_thres, iou_thres, classes=None, max_det=1000)

    # Process detections
    for i, det in enumerate(pred):
        if len(det):
            det[:, :4] = scale_boxes(img.shape[2:], det[:, :4], img0.shape).round()
            for *xyxy, conf, cls in reversed(det):
                label = f'{names[int(cls)]} {conf:.2f}'
                # Transform detections to supervisions detections
                detections = sv.Detections(
                    xyxy=torch.stack(xyxy).cpu().numpy().reshape(1, -1),
                    class_id=np.array([int(cls)]),
                    confidence=np.array([float(conf)])
                )

                # Labels
                labels = [
                    f"{class_id} {confidence:0.2f}"
                    for class_id, confidence
                    in zip(detections.class_id, detections.confidence)
                ]

                img0 = bounding_box_annotator.annotate(img0, detections)
                img0 = label_annotator.annotate(img0, detections, labels)

    return img0[:, :, ::-1]

class YOLOv9Detector:
    def __init__(self, weights_path='yolov9\runs\train\exp4\weights\best.pt', config_path='yolov3.cfg', class_names_path='coco.names'):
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

class TumorClassifier:
    def __init__(self, model_weights_path='imagenet', max_iter=1500):
        self.model_weights_path = model_weights_path
        self.max_iter = max_iter
        self.model = self._initialize_model()

    def _initialize_model(self):
        base_model = InceptionV3(weights=self.model_weights_path)
        model = Model(inputs=base_model.input, outputs=base_model.get_layer('avg_pool').output)
        return model

    def _preprocess_image(self, image):
        # Resize image to the expected size [299x299]
        image = image.resize((299, 299))
        # Convert image to numpy array
        x = np.array(image)
        # Preprocess the input image array
        x = preprocess_input(np.expand_dims(x, axis=0))
        return x

    def extract_features(self, images):
        features = []
        for image in images:
            # Preprocess the image
            x = self._preprocess_image(image)
            # Get feature vector using InceptionV3
            feature_vector = self.model.predict(x)
            # Remove extra dimension
            feature_vector = np.squeeze(feature_vector)
            features.append(feature_vector)
        return features

def main():
    # Define your data folder paths
    data_folders = ['Training/glioma', 'Training/meningioma', 'Training/pituitary']

    # Initialize the YOLOv9 detector
    yolo_detector = YOLOv9Detector()

    # Initialize the tumor classifier
    classifier = TumorClassifier()

    # Load YOLOv9 output images
    yolov9_output_images = [...]  # Populate this list with YOLOv9 output images

    # Iterate through YOLOv9 output images and detect tumor regions
    for image_path in yolov9_output_images:
        image = Image.open(image_path).convert('RGB')
        tumor_regions = yolo_detector.detect_tumor_regions(np.array(image))
        yolov9_output_images.extend(tumor_regions)

    # Extract features from YOLOv9 output images
    features = classifier.extract_features(yolov9_output_images)

    # Initialize lists to store filenames, feature vectors, and labels
    filenames = []
    feature_list = []
    labels = []

    # Loop through image files in each class folder
    for i, folder in enumerate(data_folders):
        class_label = ['glioma', 'meningioma', 'pituitary'][i]
        print(f"Processing class: {class_label}")
        for file in os.listdir(folder):
            if file.endswith('.jpg'):
                print(f'Processing file: {file}')
                # Load image
                image_path = os.path.join(folder, file)
                print(f'Image path: {image_path}')
                image = Image.open(image_path).convert('RGB')

                # Extract features from tumor regions using InceptionV3
                features = classifier.extract_features(image)
                if features:
                    # Append filename to filenames list
                    filenames.append(file)
                    # Append feature vectors to feature_list
                    feature_list.extend(features)
                    # Append label
                    labels.extend([class_label] * len(features))

    # Convert feature_list and labels to numpy arrays
    features = np.array(feature_list)
    labels = np.array(labels)

    # Shuffle the data
    features, labels = shuffle(features, labels, random_state=42)

    # Split the data into training and testing sets
    train_features, test_features, train_labels, test_labels = train_test_split(features, labels, test_size=0.2,
                                                                                random_state=42)

    # Create a new logistic regression model
    classifier = LogisticRegression(max_iter=classifier.max_iter)

    # Train the model on the training data
    classifier.fit(train_features, train_labels)

    # Make predictions on the test set
    labels_pred = classifier.predict(test_features)

    # Evaluate the model
    accuracy = np.mean(labels_pred == test_labels)
    print("Accuracy:", accuracy)

    # Display detailed classification report
    print(classification_report(test_labels, labels_pred))

if __name__ == "__main__":
    main()
