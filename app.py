
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)

model = tf.keras.models.load_model("plant_disease_model.keras")

DATASET_PATH = "dataset/plantvillage dataset/color"

class_names = sorted([
    folder for folder in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, folder))
])

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    confidence = None
    image_url = None

    if request.method == "POST":
        file = request.files["image"]

        if file and file.filename:
            filename = secure_filename(file.filename)
            path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(path)

            img = Image.open(path).convert("RGB")
            img = img.resize((128, 128))

            img = np.array(img) / 255.0
            img = np.expand_dims(img, axis=0)

            result = model.predict(img)
            predicted_index = int(np.argmax(result))

            prediction = class_names[predicted_index]
            confidence = round(float(np.max(result)) * 100, 2)
            image_url = "/" + path.replace("\\", "/")

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_url=image_url
    )


if __name__ == "__main__":
    app.run(debug=True)
