
import tensorflow as tf

dataset_path = "dataset"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

model = tf.keras.models.load_model(
    "models/plant_disease_cnn.keras"
)

val_data = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

loss, accuracy = model.evaluate(val_data)

print("\nCNN Accuracy:", accuracy * 100, "%")
print("CNN Loss:", loss)
