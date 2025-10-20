# train_small_cnn.py
import tensorflow as tf
from tensorflow.keras import layers, models
import pathlib, sys, json

data_dir = pathlib.Path("data")
if not data_dir.exists():
    sys.exit("ERROR: 'data/' not found. Expected data/background/*.png and data/drone/*.png")

img_size = (128, 128)
batch_size = 32

# 1) Load RAW datasets first
train_raw = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=img_size,
    batch_size=batch_size,
)

val_raw = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=img_size,
    batch_size=batch_size,
)

# 2) Read class names before prefetch/cache
class_names = train_raw.class_names
num_classes = len(class_names)
print("Classes:", class_names)

# (optional) Save them for your predictor script
pathlib.Path("models").mkdir(parents=True, exist_ok=True)
with open("models/class_names.json", "w") as f:
    json.dump(class_names, f)

# 3) Now add performance wrappers
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_raw.cache().prefetch(buffer_size=AUTOTUNE)
val_ds   = val_raw.cache().prefetch(buffer_size=AUTOTUNE)

# 4) Define a tiny CNN
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=img_size + (3,)),
    layers.Conv2D(16, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dense(num_classes, activation='softmax'),
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(train_ds, validation_data=val_ds, epochs=10)

model.save("models/tiny_spec_cnn.keras")
print("Saved model to models/tiny_spec_cnn and class names to models/class_names.json")
