import tensorflow as tf

# Path to resized dataset
train_dir = "resized_dataset/train"
val_dir = "resized_dataset/valid"
test_dir = "resized_dataset/test"

# Load with built-in TensorFlow utility
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=(300, 300),  # already resized
    batch_size=32,
    label_mode="binary"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    image_size=(300, 300),
    batch_size=32,
    label_mode="binary"
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=(300, 300),
    batch_size=32,
    label_mode="binary"
)

# Optional normalization step
normalization_layer = tf.keras.layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

print("✅ Datasets ready to use!")
