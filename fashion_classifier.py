import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings("ignore", category=UserWarning, module='google.protobuf')
DATASET_DIR = "fashion_dataset"           
IMAGE_DIR = os.path.join(DATASET_DIR, "images")
CSV_PATH = os.path.join(DATASET_DIR, "styles.csv")
TARGET_SIZE = (128, 128)                 
BATCH_SIZE = 32
EPOCHS = 8                                
RANDOM_STATE = 42
print("Loading CSV:", CSV_PATH)
df = pd.read_csv(CSV_PATH, on_bad_lines='skip')  
df = df.dropna(subset=['id', 'masterCategory'])
df['image'] = df['id'].astype(str) + ".jpg"
classes_to_use = ['Apparel', 'Footwear', 'Accessories', 'Personal Care']
df = df[df['masterCategory'].isin(classes_to_use)].reset_index(drop=True)
print("Using classes:", classes_to_use)
print("Total samples after filter:", len(df))
train_df, val_df = train_test_split(df, test_size=0.18, random_state=RANDOM_STATE,
                                    stratify=df['masterCategory'])
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
print("Train samples:", len(train_df), "Validation samples:", len(val_df))
train_datagen = ImageDataGenerator(
    rescale=1.0/255.0,
    rotation_range=10,
    width_shift_range=0.08,
    height_shift_range=0.08,
    shear_range=0.05,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)
val_datagen = ImageDataGenerator(rescale=1.0/255.0)

train_gen = train_datagen.flow_from_dataframe(
    train_df,
    directory=IMAGE_DIR,
    x_col='image',
    y_col='masterCategory',
    target_size=TARGET_SIZE,
    class_mode='categorical',
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_gen = val_datagen.flow_from_dataframe(
    val_df,
    directory=IMAGE_DIR,
    x_col='image',
    y_col='masterCategory',
    target_size=TARGET_SIZE,
    class_mode='categorical',
    batch_size=BATCH_SIZE,
    shuffle=False,
)
def preview_images(generator, n=8):
    imgs, labels = next(generator)
    inv_class_index = {v: k for k, v in generator.class_indices.items()}
    plt.figure(figsize=(12, 6))
    for i in range(min(n, imgs.shape[0])):
        plt.subplot(2, (n+1)//2, i+1)
        plt.imshow(imgs[i])
        plt.title(inv_class_index[np.argmax(labels[i])])
        plt.axis('off')
    plt.tight_layout()
    plt.show()

print("Previewing sample images...")
preview_images(train_gen, n=8)
num_classes = len(train_gen.class_indices)
model = models.Sequential([
    layers.Input(shape=(TARGET_SIZE[0], TARGET_SIZE[1], 3)),
    layers.Conv2D(32, (3,3), activation='relu', padding='same'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    steps_per_epoch=len(train_gen),
    validation_steps=len(val_gen)
)
MODEL_PATH = "fashion_item_model_highres.h5"
model.save(MODEL_PATH)
print(f"Saved trained model to: {MODEL_PATH}")
hist_df = pd.DataFrame(history.history)
hist_df.to_csv("training_history.csv", index=False)
print("Saved training_history.csv")
print("\nEvaluating on validation set...")
val_loss, val_acc = model.evaluate(val_gen, verbose=1)
print(f"Validation accuracy: {val_acc:.4f}")
def show_predictions(generator, model, n=6):
    imgs, labels = next(generator)
    preds = model.predict(imgs)
    inv_class_index = {v: k for k, v in generator.class_indices.items()}
    plt.figure(figsize=(16, 6))
    for i in range(min(n, imgs.shape[0])):
        plt.subplot(2, (n+1)//2, i+1)
        plt.imshow(imgs[i])
        p = np.argmax(preds[i]); t = np.argmax(labels[i])
        color = 'green' if p == t else 'red'
        plt.title(f"Pred: {inv_class_index[p]}\nTrue: {inv_class_index[t]}", color=color)
        plt.axis('off')
    plt.tight_layout()
    plt.show()

print("Showing sample predictions from validation set...")
show_predictions(val_gen, model, n=8)

print("All done — model and artifacts saved in project folder.")

