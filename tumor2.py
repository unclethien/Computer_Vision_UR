import os
import numpy as np
from PIL import Image
from keras.applications.inception_v3 import InceptionV3, preprocess_input
from keras.models import Model

# Define your data folder path
data_folder = 'Training/meningioma'  # Change this to your meningioma folder

# Load the InceptionV3 model pre-trained on ImageNet data
base_model = InceptionV3(weights='imagenet')

# We'll extract features at the final pool layer.
model = Model(inputs=base_model.input, outputs=base_model.get_layer('avg_pool').output)

# Initialize lists to store filenames and feature vectors
filenames = []
feature_list = []

# Loop through image files in the meningioma folder
for file in os.listdir(data_folder):
    if file.endswith('.jpg'):
        print(f'Processing file: {file}')
        # Load image and resize to the expected size for InceptionV3 [299x299]
        image_path = os.path.join(data_folder, file)
        print(f'Image path: {image_path}')
        image = Image.open(image_path).convert('RGB').resize((299, 299))
        
        # Convert image to numpy array and add an extra dimension for batch size 
        x = np.expand_dims(np.array(image), axis=0)
        
        # Preprocess the input image array 
        x = preprocess_input(x)
        
        # Get feature vector 
        feature_vector = model.predict(x)
        
        # Remove extra dimension
        feature_vector = np.squeeze(feature_vector)
        
        # Append filename to filenames list
        filenames.append(file)
        
        # Append feature vector to feature_list
        feature_list.append(feature_vector)

# Convert feature_list to a numpy array
features = np.array(feature_list)

# Create labels
labels = np.full(features.shape[0], 'meningioma')  # Change this to 'meningioma'

# Save filenames and features as .npy files
np.save('filenames2.npy', filenames)  # Change this to 'filenames2.npy'
np.save('features2.npy', features)  # Change this to 'features2.npy'
np.save('labels2.npy', labels)  # Change this to 'labels2.npy'

print(filenames[:5])  # Print filenames of first five images.
print(features[:5])  # Print features of first five images.
