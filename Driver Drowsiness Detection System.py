import os
import cv2
import numpy as np
import pygame
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------------- CONFIG ----------------
IMG_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 10
MODEL_PATH = "cnn_drowsiness_model.h5"
DATASET_PATH = "dataset"

# ---------------- AUDIO ----------------
pygame.init()
pygame.mixer.init()
pygame.mixer.music.load("alarm_wakeup_remix.mp3")

# ---------------- CNN TRAINING ----------------
def train_model():
    print("[INFO] Training CNN using dataset...")

    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )

    train_data = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training"
    )

    val_data = datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="validation"
    )

    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        MaxPooling2D(2,2),

        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),

        Conv2D(128, (3,3), activation='relu'),
        MaxPooling2D(2,2),

        Flatten(),
        Dropout(0.5),
        Dense(128, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.fit(train_data, validation_data=val_data, epochs=EPOCHS)
    model.save(MODEL_PATH)

    print("[INFO] Model saved successfully!")

# ---------------- REAL-TIME DETECTION ----------------
def real_time_detection():
    print("[INFO] Starting real-time detection...")

    model = load_model(MODEL_PATH)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )

    cap = cv2.VideoCapture(0)
    drowsy_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi_gray)

            for (ex, ey, ew, eh) in eyes:
                eye_img = roi_gray[ey:ey+eh, ex:ex+ew]
                eye_img = cv2.resize(eye_img, (IMG_SIZE, IMG_SIZE))
                eye_img = eye_img / 255.0
                eye_img = eye_img.reshape(1, IMG_SIZE, IMG_SIZE, 1)

                prediction = model.predict(eye_img, verbose=0)[0][0]

                if prediction < 0.5:  # Closed Eye
                    drowsy_frames += 1
                    if drowsy_frames > 10:
                        cv2.putText(frame, "DROWSINESS ALERT!",
                                    (30, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    1,
                                    (0, 0, 255),
                                    3)
                        pygame.mixer.music.play()
                else:
                    drowsy_frames = 0
                    pygame.mixer.music.stop()

        cv2.imshow("AI Drowsiness Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------------- MAIN ----------------
if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        train_model()
    else:
        print("[INFO] Model already trained")

    real_time_detection()