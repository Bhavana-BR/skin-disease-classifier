import os
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import io
import base64

app = Flask(__name__)

# Load model
MODEL_PATH = "models/skin_disease_model.h5"
model = load_model(MODEL_PATH)
IMG_SIZE = 224

def predict_image(img):
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    prediction = model.predict(img_array)[0][0]
    #label = "Malignant" if prediction > 0.5 else "Benign"
    if prediction > 0.7:
        label = "Malignant"
    elif prediction < 0.3:
        label = "Benign"
    else:
        label = "Uncertain - Please Consult a Doctor"
    confidence = prediction if prediction > 0.5 else 1 - prediction
    
    return label, round(float(confidence) * 100, 2)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"})

    try:
        img = Image.open(file.stream).convert("RGB")
        
        # Convert image to base64 for display
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()

        label, confidence = predict_image(img)
        
        color = "#e74c3c" if label == "Malignant" else "#2ecc71"
        
        return jsonify({
            "label": label,
            "confidence": confidence,
            "color": color,
            "image": img_str
        })
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)