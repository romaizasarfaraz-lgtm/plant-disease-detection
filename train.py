import tensorflow as tf
from model import model
from preprocessing import train_ds, val_ds

print("Starting Model Training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)

model.save("plant_disease_model.keras")

print("Model Training Completed!")