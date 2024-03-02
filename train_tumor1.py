import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Load features and labels from both files
features1 = np.load('features.npy', allow_pickle=True)
labels1 = np.load('labels.npy')
features2 = np.load('features2.npy', allow_pickle=True)
labels2 = np.load('labels2.npy')

# Concatenate features and labels from both files
features = np.concatenate((features1, features2), axis=0)
labels = np.concatenate((labels1, labels2), axis=0)

# Split the data into a training set and a test set
features_train, features_test, labels_train, labels_test = train_test_split(features, labels, test_size=0.2, random_state=42)

# Create a new logistic regression model
model = LogisticRegression(max_iter=1500)

# Train the model on your training data
model.fit(features_train, labels_train)

# Make predictions on the test set
labels_pred = model.predict(features_test)

# Evaluate the model
print(classification_report(labels_test, labels_pred))
