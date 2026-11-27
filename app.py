from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf
import joblib

app = Flask(__name__)

# Load model and scaler
model = tf.keras.models.load_model("cnn_lstm_crop_model.keras")
scaler = joblib.load("scaler.save")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        rainfall = float(request.form['rainfall'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        soil_ph = float(request.form['soil_ph'])

        # Prepare input for model
        input_data = np.array([[rainfall, temperature, humidity, soil_ph]])
        input_scaled = scaler.transform(input_data)
        input_scaled = input_scaled.reshape((input_scaled.shape[0], input_scaled.shape[1], 1))

        # Predict
        prediction = model.predict(input_scaled)
        yield_pred = round(prediction[0][0], 2)

        return render_template('result.html', prediction=yield_pred)
    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(debug=True)
