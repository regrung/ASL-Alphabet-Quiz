import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os
import math
import random
import kagglehub

# Download latest version
path = kagglehub.dataset_download("grassknoted/asl-alphabet")

image_size = (64,64)
batch_size = 32 

train_dir = os.path.join(path, "asl_alphabet_train/asl_alphabet_train")

train_gen = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=image_size,
    batch_size=batch_size,
    validation_split=0.2,
    subset="training",
    seed=42
)

test_gen = tf.keras.utils.image_dataset_from_directory(
    directory=train_dir,
    image_size=image_size,
    batch_size=batch_size,
    validation_split=0.2,
    subset="validation",
    seed=42
)

total_batches = tf.data.experimental.cardinality(train_gen).numpy()
subset_batches = math.floor(total_batches * 0.4)

small_train = train_gen.take(subset_batches)

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1),
    tf.keras.layers.RandomTranslation(0.1, 0.1),
])

# for images, labels in train_gen.take(1):
#     img = images[0].numpy().astype("uint8")
#     label = labels[0].numpy()

#     plt.imshow(img)
#     plt.title(f"Label: {label}")
#     plt.axis("off")
#     plt.show()

#     img = images[22].numpy().astype("uint8")
#     label = labels[22].numpy()

#     plt.imshow(img)
#     plt.title(f"Label: {label}")
#     plt.axis("off")
#     plt.show()

# base_model = tf.keras.applications.MobileNetV2(
#     input_shape=(100,100,3),
#     include_top=False,
#     weights="imagenet"
# )
# base_model.trainable = False

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64, 64, 3)),
    data_augmentation,                      
    tf.keras.layers.Rescaling(1./255), 

    tf.keras.layers.Conv2D(32, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(128, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),
    # base_model,
    # tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(29, activation="softmax")
])

callback = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    train_gen,
    validation_data=test_gen, 
    epochs=10,
    callbacks=callback
)

loss, accuracy = model.evaluate(test_gen)
print(f"Validation accuracy: {accuracy:.2f}")

model.save("asl_tracker.keras")