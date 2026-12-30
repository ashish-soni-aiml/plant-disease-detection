
import uuid
import sqlite3
import numpy as np
import tensorflow as tf

from pathlib import Path
from datetime import datetime
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
MODEL_PATH = BASE_DIR / "models" / "plant_disease_cnn.keras"
DATASET_PATH = BASE_DIR / "dataset"
DB_PATH = BASE_DIR / "plant_history.db"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

# Load CNN model
cnn_model = tf.keras.models.load_model(str(MODEL_PATH))

CLASSES = sorted([
    folder.name
    for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
])

print("Disease Classes:", CLASSES)


# Disease information
DISEASE_INFO = {
    "Pepper__bell___Bacterial_spot": {
        "title": "Pepper Bell Bacterial Spot",
        "symptoms": "Small dark, water-soaked spots appear on leaves. Fruits may also develop lesions.",
        "prevention": "Use disease-free seeds, avoid overhead watering and remove infected plant parts.",
        "treatment": "Remove infected leaves and follow locally recommended bacterial disease management."
    },
    "Pepper__bell___healthy": {
        "title": "Pepper Bell Healthy",
        "symptoms": "Leaves appear green and healthy without visible disease spots.",
        "prevention": "Maintain proper watering, sunlight and balanced nutrients.",
        "treatment": "No disease treatment required. Continue regular plant care."
    },
    "Potato___Early_blight": {
        "title": "Potato Early Blight",
        "symptoms": "Brown spots with concentric rings appear mainly on older leaves.",
        "prevention": "Practice crop rotation and avoid wetting the leaves.",
        "treatment": "Remove infected leaves and use locally recommended fungicide if needed."
    },
    "Potato___Late_blight": {
        "title": "Potato Late Blight",
        "symptoms": "Dark water-soaked patches appear on leaves and may spread rapidly.",
        "prevention": "Use healthy seed potatoes and maintain good air circulation.",
        "treatment": "Remove infected plant material and seek locally recommended late blight control."
    },
    "Potato___healthy": {
        "title": "Potato Healthy",
        "symptoms": "Leaves appear green without visible disease symptoms.",
        "prevention": "Maintain proper irrigation and balanced soil nutrients.",
        "treatment": "No disease treatment required. Continue regular monitoring."
    },
    "Tomato_Bacterial_spot": {
        "title": "Tomato Bacterial Spot",
        "symptoms": "Small dark spots develop on leaves, stems and fruits.",
        "prevention": "Use disease-free seeds and avoid overhead irrigation.",
        "treatment": "Remove infected plant material and follow recommended disease management."
    }
}


# Create history database
def init_db():
    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_path TEXT NOT NULL,
            disease TEXT NOT NULL,
            confidence REAL NOT NULL,
            prediction_date TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


def save_history(image_path, disease, confidence):
    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        INSERT INTO history
        (image_path, disease, confidence, prediction_date)
        VALUES (?, ?, ?, ?)
    """, (
        image_path,
        disease,
        confidence,
        datetime.now().strftime("%d-%m-%Y %I:%M %p")
    ))

    connection.commit()
    connection.close()


def get_history():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    records = connection.execute("""
        SELECT * FROM history
        ORDER BY id DESC
    """).fetchall()

    connection.close()
    return records


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    confidence = None
    image_path = None
    disease_info = None
    error = None

    if request.method == "POST":

        file = request.files.get("image")

        if not file or not file.filename:
            error = "Please select a plant leaf image."

        elif not allowed_file(file.filename):
            error = "Only JPG, JPEG and PNG images are allowed."

        else:
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4().hex}_{filename}"
            filepath = UPLOAD_FOLDER / unique_filename

            try:
                file.save(str(filepath))

                image = tf.keras.utils.load_img(
                    str(filepath),
                    target_size=(128, 128)
                )

                image_array = tf.keras.utils.img_to_array(image)
                image_array = np.expand_dims(image_array, axis=0)

                predictions = cnn_model.predict(
                    image_array,
                    verbose=0
                )

                predicted_index = int(np.argmax(predictions[0]))

                prediction = CLASSES[predicted_index]

                confidence = round(
                    float(predictions[0][predicted_index]) * 100,
                    2
                )

                image_path = f"/static/uploads/{unique_filename}"

                disease_info = DISEASE_INFO.get(
                    prediction,
                    {
                        "title": prediction.replace("_", " "),
                        "symptoms": "Information is not available.",
                        "prevention": "Monitor plant health regularly.",
                        "treatment": "Consult a local agricultural expert."
                    }
                )

                # Save prediction in database
                save_history(
                    image_path,
                    disease_info["title"],
                    confidence
                )

                print("Prediction:", prediction)
                print("Confidence:", confidence)

            except Exception as e:
                print("Prediction Error:", repr(e))
                error = "Image processing failed. Please try another image."

                if filepath.exists():
                    filepath.unlink()

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_path=image_path,
        disease_info=disease_info,
        error=error
    )


# Prediction history page
@app.route("/history")
def history():
    records = get_history()
    return render_template("history.html", records=records)


@app.errorhandler(413)
def file_too_large(error):
    return render_template(
        "index.html",
        error="Image size must be less than 10 MB."
    ), 413


init_db()

if __name__ == "__main__":
    app.run(debug=True)
