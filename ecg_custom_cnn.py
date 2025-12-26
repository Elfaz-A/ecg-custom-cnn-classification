import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models, regularizers, callbacks
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ================================
# 1. Dataset Path and Parameters
# ================================
DATASET_PATH = r"C:\Users\Hello\Desktop\ECG_Project\ECG Dataset"
IMG_SIZE = (128, 128)
BATCH_SIZE = 8
EPOCHS = 120
SEED = 123

# ================================
# 2. Data Generators
# ================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1
)

train_gen = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True,
    seed=SEED
)

val_gen = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
    seed=SEED
)

# ================================
# 3. Verify Class Indices
# ================================
print("Class Indices:", train_gen.class_indices)

# ================================
# 4. Balanced Class Weights
# ================================
class_weights = {0:2.0, 1:1.8, 2:2.0}  # 0=Abnormal, 1=MI, 2=Normal

# ================================
# 5. Build Custom CNN
# ================================
weight_decay = 1e-4

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', kernel_regularizer=regularizers.l2(weight_decay), input_shape=(128,128,1)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu', kernel_regularizer=regularizers.l2(weight_decay)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(160, (3,3), activation='relu', kernel_regularizer=regularizers.l2(weight_decay)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),
    layers.Dropout(0.4),
    layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(weight_decay)),
    layers.Dropout(0.3),
    layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(weight_decay)),
    layers.Dropout(0.2),
    layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(weight_decay)),
    layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(weight_decay)),
    layers.Dense(3, activation='softmax')
])

# ================================
# 6. Compile Model
# ================================
loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)

model.compile(
    optimizer=tf.keras.optimizers.Adam(3e-5),
    loss=loss_fn,
    metrics=['accuracy']
)

model.summary()

# ================================
# 7. Callbacks
# ================================
lr_scheduler = callbacks.ReduceLROnPlateau(
    monitor='val_loss', factor=0.5, patience=5, verbose=1, min_lr=1e-6
)
early_stop = callbacks.EarlyStopping(
    monitor='val_loss', patience=40, restore_best_weights=True
)

# ================================
# 8. Train the Model
# ================================
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[lr_scheduler, early_stop]
)

# ================================
# 9. Evaluate Model
# ================================
val_gen.reset()
pred = model.predict(val_gen)
y_pred = np.argmax(pred, axis=1)
y_true = val_gen.classes

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=list(val_gen.class_indices.keys()), zero_division=1))

# ================================
# 10. Confusion Matrix
# ================================
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=list(val_gen.class_indices.keys()),
            yticklabels=list(val_gen.class_indices.keys()))
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig(r"C:\Users\Hello\Desktop\ECG_Project\confusion_matrix_balanced.png")
plt.show()

# ================================
# 11. Plot Training Metrics
# ================================
def plot_training_metrics(history, save_dir):
    plt.figure(figsize=(6,4))
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.title('Training and Validation Accuracy')
    plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'accuracy_plot_balanced.png'))
    plt.show()

    plt.figure(figsize=(6,4))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Training and Validation Loss')
    plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_plot_balanced.png'))
    plt.show()

plot_training_metrics(history, r"C:\Users\Hello\Desktop\ECG_Project")

# ================================
# 12. Save Model
# ================================
model.save(r"C:\Users\Hello\Desktop\ECG_Project\ecg_custom_cnn_balanced.h5")
print("Balanced model saved successfully.")
