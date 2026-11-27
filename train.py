# model_training.ipynb
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, LSTM, Flatten, Dropout, Reshape

# Load dataset
data = pd.read_csv("crop_data.csv")  # your CSV file
print(data.head())

# Features and target
X = data[['rainfall', 'temperature', 'humidity', 'soil_ph']].values
y = data['yield'].values

# Normalize features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Reshape for CNN+LSTM
X_scaled = X_scaled.reshape((X_scaled.shape[0], X_scaled.shape[1], 1))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Build CNN + LSTM model
model = Sequential()
model.add(Conv1D(filters=64, kernel_size=2, activation='relu', input_shape=(X_scaled.shape[1], 1)))
model.add(LSTM(50, activation='relu', return_sequences=True))
model.add(Flatten())
model.add(Dense(50, activation='relu'))
model.add(Dense(1))  # regression output

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Train the model
history = model.fit(X_train, y_train, epochs=100, batch_size=16, validation_split=0.1)

# Evaluate
loss, mae = model.evaluate(X_test, y_test)
print("Test MAE:", mae)

# Save the model
model.save("cnn_lstm_crop_model.keras")

# Save scaler
import joblib
joblib.dump(scaler, "scaler.save")
