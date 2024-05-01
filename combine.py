import os
import numpy as np
from keras.applications.inception_v3 import InceptionV3, preprocess_input
from keras.models import Model
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
import cv2
from PIL import Image


import torch
from yolov9.models.common import DetectMultiBackend
from yolov9.utils.general import non_max_suppression, scale_boxes
from yolov9.utils.torch_utils import select_device
from yolov9.utils.augmentations import letterbox

class YOLOv9Detector:
    def save_image(img, filename, output_dir='results'):
        """
        Saves an image to the specified directory.
        Args:
        img: The image array.
        filename: The name of the file to save the image as.
        output_dir: Directory where the image will be saved.
        """
        # Check if the directory exists, create it if not
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Save the image
        path = os.path.join(output_dir, filename)
        cv2.imwrite(path, img)
        print(f"Saved {filename} to {output_dir}")

    def detect_tumor_regions(image_path, weights='yolov9/runs/train/exp11/weights/best.pt', imgsz=640, conf_thres=0.1, iou_thres=0.45, device='0', data='yolov9/Tugas-Akhir-5/data.yaml'):
        device = select_device(device)
        model = DetectMultiBackend(weights, device=device, data=data)
        model.eval()  # Set model to evaluation mode
        stride = model.stride
        names = model.names

        imgsz = imgsz if isinstance(imgsz, tuple) else (imgsz, imgsz)

        # Process each image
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

            # Process detections and modify the image
            for i, det in enumerate(pred):
                if len(det):
                    det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], img.shape).round()
                    for *xyxy, conf, cls in reversed(det):
                        label = f'{names[int(cls)]} {conf:.2f}'
                        c1, c2 = (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3]))
                        cv2.rectangle(img, c1, c2, [255,0,0], thickness=2, lineType=cv2.LINE_AA)
                        cv2.putText(img, label, (c1[0], c1[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, [225, 255, 255], thickness=1, lineType=cv2.LINE_AA)

            # Save the modified image
            save_image(img, file)
        detect_tumor_regions(image_path)

# class YOLOv9Detector:
#     def __init__(self, weights_path='yolov9/runs/train/exp4/weights/best.pt', config_data_path='yolov9/tumor-otak-11/data.yaml', device='0'):
#         # Load YOLOv9 model and class names
#         self.net = cv2.dnn.readNet(weights_path, config_path)
#         with open(class_names_path, 'r') as f:
#             self.classes = f.read().strip().split('\n')

#     def detect_tumor_regions(self, image, confidence_threshold=0.5):
#         # Convert image to blob and set input
#         blob = cv2.dnn.blobFromImage(image, 1/255.0, (416, 416), swapRB=True, crop=False)
#         self.net.setInput(blob)

#         # Forward pass
#         outputs = self.net.forward(self.get_output_layers(self.net))

#         # Get bounding boxes, confidences, and class IDs
#         boxes = []
#         confidences = []
#         class_ids = []
#         for output in outputs:
#             for detection in output:
#                 scores = detection[5:]
#                 class_id = np.argmax(scores)
#                 confidence = scores[class_id]
#                 if confidence > confidence_threshold:
#                     center_x = int(detection[0] * image.shape[1])
#                     center_y = int(detection[1] * image.shape[0])
#                     w = int(detection[2] * image.shape[1])
#                     h = int(detection[3] * image.shape[0])
#                     x = int(center_x - w / 2)
#                     y = int(center_y - h / 2)
#                     boxes.append([x, y, w, h])
#                     confidences.append(float(confidence))
#                     class_ids.append(class_id)

#         # Apply non-maximum suppression to remove overlapping boxes
#         indices = cv2.dnn.NMSBoxes(boxes, confidences, confidence_threshold, 0.4)

#         # Extract tumor regions
#         tumor_regions = []
#         if len(indices) > 0:
#             for i in indices.flatten():
#                 x, y, w, h = boxes[i]
#                 tumor_regions.append(image[y:y+h, x:x+w])

#         return tumor_regions

#     def get_output_layers(self, net):
#         layer_names = net.getLayerNames()
#         output_layers = [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]
#         return output_layers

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


# # Example usage:
# predict(image_path='Dataset/Testing/pituitary')

def main():
    # Define your data folder paths
    data_folders = ['Dataset/Training/glioma', 'Dataset/Training/meningioma', 'Dataset/Training/pituitary']

    # Initialize the YOLOv9 detector
    yolo_detector = YOLOv9Detector()

    # Initialize the tumor classifier
    classifier = TumorClassifier()

    # List to hold images for feature extraction
    tumor_images = []

    # # Load YOLOv9 output images
    # yolov9_output_images = [...]  # Populate this list with YOLOv9 output images

    # Iterate through YOLOv9 output images and detect tumor regions
    for folder in data_folders:
        for filename in os.listdir(folder):
            if filename.endswith('.jpg'):
                file_path = os.path.join(folder, filename)
                image = Image.open(file_path).convert('RGB')
                tumor_regions = yolo_detector.detect_tumor_regions(np.array(file_path))
                tumor_images.extend(tumor_regions)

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


# def main():
#     # Define your data folder paths
#     data_folders = ['Training/glioma', 'Training/meningioma', 'Training/pituitary']

#     # Initialize the YOLOv9 detector
#     yolo_detector = YOLOv9Detector()

#     # Initialize the tumor classifier
#     classifier = TumorClassifier()

#     # Load YOLOv9 output images
#     yolov9_output_images = [...]  # Populate this list with YOLOv9 output images

#     # Iterate through YOLOv9 output images and detect tumor regions
#     for image_path in yolov9_output_images:
#         image = Image.open(image_path).convert('RGB')
#         tumor_regions = yolo_detector.detect_tumor_regions(np.array(image))
#         yolov9_output_images.extend(tumor_regions)

#     # Extract features from YOLOv9 output images
#     features = classifier.extract_features(yolov9_output_images)

#     # Initialize lists to store filenames, feature vectors, and labels
#     filenames = []
#     feature_list = []
#     labels = []

#     # Loop through image files in each class folder
#     for i, folder in enumerate(data_folders):
#         class_label = ['glioma', 'meningioma', 'pituitary'][i]
#         print(f"Processing class: {class_label}")
#         for file in os.listdir(folder):
#             if file.endswith('.jpg'):
#                 print(f'Processing file: {file}')
#                 # Load image
#                 image_path = os.path.join(folder, file)
#                 print(f'Image path: {image_path}')
#                 image = Image.open(image_path).convert('RGB')

#                 # Extract features from tumor regions using InceptionV3
#                 features = classifier.extract_features(image)
#                 if features:
#                     # Append filename to filenames list
#                     filenames.append(file)
#                     # Append feature vectors to feature_list
#                     feature_list.extend(features)
#                     # Append label
#                     labels.extend([class_label] * len(features))

#     # Convert feature_list and labels to numpy arrays
#     features = np.array(feature_list)
#     labels = np.array(labels)

#     # Shuffle the data
#     features, labels = shuffle(features, labels, random_state=42)

#     # Split the data into training and testing sets
#     train_features, test_features, train_labels, test_labels = train_test_split(features, labels, test_size=0.2,
#                                                                                 random_state=42)

#     # Create a new logistic regression model
#     classifier = LogisticRegression(max_iter=classifier.max_iter)

#     # Train the model on the training data
#     classifier.fit(train_features, train_labels)

#     # Make predictions on the test set
#     labels_pred = classifier.predict(test_features)

#     # Evaluate the model
#     accuracy = np.mean(labels_pred == test_labels)
#     print("Accuracy:", accuracy)

#     # Display detailed classification report
#     print(classification_report(test_labels, labels_pred))

# if __name__ == "__main__":
#     main()