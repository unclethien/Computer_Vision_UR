import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Load training features and labels
features_train1 = np.load('features.npy', allow_pickle=True)
labels_train1 = np.load('labels.npy')
features_train2 = np.load('features2.npy', allow_pickle=True)
labels_train2 = np.load('labels2.npy')

# Concatenate training features and labels from both files
features_train = np.concatenate((features_train1, features_train2), axis=0)
labels_train = np.concatenate((labels_train1, labels_train2), axis=0)

# Load testing features and labels
features_test1 = np.load('testfeatures1.npy', allow_pickle=True)
labels_test1 = np.load('testlabels1.npy')
features_test2 = np.load('testfeatures2.npy', allow_pickle=True)
labels_test2 = np.load('testlabels2.npy')

# Concatenate test features and labels from both files
features_test = np.concatenate((features_test1, features_test2), axis=0)
labels_test = np.concatenate((labels_test1, labels_test2), axis=0)

# Create a new logistic regression model
model = LogisticRegression(max_iter=1500)

# Train the model on your training data
model.fit(features_train, labels_train)

# Make predictions on the test set
labels_pred = model.predict(features_test)

# Evaluate the model
print(classification_report(labels_test, labels_pred))
