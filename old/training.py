"""Train an image-based ASL letter classifier (superseded).

An earlier approach that trains a convolutional network directly on the ASL
Alphabet images and saves it as asl_tracker.keras. The current version trains on
hand landmarks instead; see get_data.py and get_training.py.

Usage:
    python training.py
"""

import tensorflow as tf
import os
import kagglehub

path = kagglehub.dataset_download("grassknoted/asl-alphabet")

image_size = (64,64)
batch_size = 32 

train_dir = os.path.join(path, "asl_alphabet_train/asl_alphabet_train")

# Both subsets must use the same seed and split so that they do not overlap.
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

# Random variations help the model generalize. Active only during training.
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1),
    tf.keras.layers.RandomTranslation(0.1, 0.1),
])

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
    tf.keras.layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(29, activation="softmax")
])

# Stop once validation loss stalls, and keep the best weights seen.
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