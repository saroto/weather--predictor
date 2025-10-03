import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np

# Load the dataset
# Make sure 'seattle-weather.csv' is in the same directory as the script
try:
    data = pd.read_csv('seattle-weather.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'seattle-weather.csv' not found. Please make sure the file is in the same directory.")
    exit()

# -----------------------------------------------------------
# Step 1: Data Preparation
# -----------------------------------------------------------

# Drop the 'date' column as it's not a direct numerical feature
# We could add feature engineering here to extract month, day, etc.
data = data.drop(columns=['date'])

# Handle missing values by dropping rows with NaN values.
# This is a simple approach. For a more robust model, you might
# use imputation (e.g., filling with the mean).
data.dropna(inplace=True)

# Encode the target 'weather' column
encoder_weather = LabelEncoder()
data['weather'] = encoder_weather.fit_transform(data['weather'])

# Define features (X) and target (y)
x_columns = data[['precipitation', 'temp_max', 'temp_min', 'wind']]
y_column = data['weather']

# Scale the features
scale = StandardScaler()
x_columns = scale.fit_transform(x_columns)
print("Features have been scaled.")

# -----------------------------------------------------------
# Step 2: Splitting the Data
# -----------------------------------------------------------
x_train, x_test, y_train, y_test = train_test_split(x_columns, y_column, test_size=0.2, random_state=42)

print(f"\nTraining set size: {x_train.shape[0]} samples")
print(f"Testing set size: {x_test.shape[0]} samples")
print("\n" + "="*50 + "\n")

# -----------------------------------------------------------
# Step 3: Hyperparameter Tuning with GridSearchCV
# -----------------------------------------------------------
# Define the parameter grid to search
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, None],
    'min_samples_leaf': [1, 2, 4]
}

# Create a Random Forest Classifier model
model = RandomForestClassifier(random_state=42)

# Set up GridSearchCV
print("Starting GridSearchCV for hyperparameter tuning...")
grid_search = GridSearchCV(model, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)

# Fit GridSearchCV to the training data
grid_search.fit(x_train, y_train)
print("GridSearchCV training completed.")

# Print the best parameters found
print("\n" + "="*50 + "\n")
print("Best parameters found by GridSearchCV:")
print(grid_search.best_params_)
print("\n" + "="*50 + "\n")

# -----------------------------------------------------------
# Step 4: Making Predictions and Evaluating the Best Model
# -----------------------------------------------------------
# Make predictions using the best model found by grid search
y_pred = grid_search.best_estimator_.predict(x_test)

# Calculate and print the accuracy score
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy (with best parameters): {accuracy * 100:.2f}%")

# Create and print the confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(conf_matrix)

# Print the weather label mapping for clarity
print("\nWeather label mapping:")
for i, label in enumerate(encoder_weather.classes_):
    print(f"{i}: {label}")
