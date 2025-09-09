import tensorflow as tf
from tensorflow.keras import layers, models

# =====================================
# 1. Cargar dataset desde carpetas
# =====================================
train_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/train",
    image_size=(128, 128),  # MobileNetV2 espera mínimo 96x96
    batch_size=8
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/val",
    image_size=(128, 128),
    batch_size=8
)

# Normalización de imágenes (0–1)
normalization_layer = layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# =====================================
# 2. Usar MobileNetV2 como base
# =====================================
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,   # quitamos la parte de clasificación original
    weights="imagenet"   # usamos pesos preentrenados
)

# congelamos las capas para que no se reentrenen al inicio
base_model.trainable = False

# Construimos el modelo final
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dense(13, activation='softmax') 
])

# Compilar
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# =====================================
# 3. Entrenar
# =====================================
model.fit(train_ds, validation_data=val_ds, epochs=5)

loss, acc = model.evaluate(val_ds)
print(f"✅ Precisión del modelo en validación: {acc:.2f}")

# =====================================
# 4. Guardar el modelo
# =====================================
model.save("modelo.h5")
print("✅ Modelo entrenado con MobileNetV2 y guardado")
