"""
train_eye_model.py
Trains the custom CNN that classifies a cropped eye image as OPEN or CLOSED.

Expected dataset layout (you provide the images):

    dataset/eyes/
        open/     *.jpg / *.png   (thousands of open-eye crops)
        closed/   *.jpg / *.png   (thousands of closed-eye crops)

Good public datasets to seed this with: "MRL Eye Dataset" or the
"Closed Eyes In The Wild (CEW)" dataset -- both are free to download and
already split into open/closed eye crops.

Usage:
    python train_eye_model.py
"""

import os

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 15
DATA_DIR = "dataset/eyes"
MODEL_OUT = "models/eye_model.h5"


def build_model():
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 1)),

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2, 2),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),  # 0 = closed, 1 = open
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main():
    if not os.path.isdir(DATA_DIR):
        raise SystemExit(f"Dataset not found: {DATA_DIR} (expected {DATA_DIR}/open and {DATA_DIR}/closed)")
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        brightness_range=(0.4, 1.4),  # helps generalize to low-light frames
        zoom_range=0.1,
        horizontal_flip=True,
        validation_split=0.2,
    )

    train_data = train_gen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training",
        classes=["closed", "open"],  # forces label 0=closed, 1=open
    )

    val_data = train_gen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="validation",
        classes=["closed", "open"],
    )

    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(MODEL_OUT, save_best_only=True),
    ]

    model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    model.save(MODEL_OUT)
    print(f"Saved eye model to {MODEL_OUT}")


if __name__ == "__main__":
    main()
