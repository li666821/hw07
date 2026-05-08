import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

IMAGE_SIZE = (150, 150)
BATCH_SIZE = 32
DATA_DIR = 'chest_xray/train'
TEST_DIR = 'chest_xray/test'

def load_data(data_dir):
    images = []
    labels = []
    class_names = ['NORMAL', 'PNEUMONIA']
    
    for class_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(data_dir, class_name)
        for img_name in os.listdir(class_dir):
            if img_name.endswith('.jpeg'):
                img_path = os.path.join(class_dir, img_name)
                img = load_img(img_path, target_size=IMAGE_SIZE)
                img_array = img_to_array(img)
                images.append(img_array)
                labels.append(class_idx)
    
    images = np.array(images) / 255.0
    labels = np.array(labels)
    return images, labels, class_names

print("Loading training data...")
X_train_full, y_train_full, class_names = load_data(DATA_DIR)

print(f"Full training data shape: {X_train_full.shape}")
print(f"Labels shape: {y_train_full.shape}")
print(f"Class distribution - NORMAL: {np.sum(y_train_full == 0)}, PNEUMONIA: {np.sum(y_train_full == 1)}")

X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full)

print(f"\nAfter split:")
print(f"Training set: {X_train.shape}, NORMAL: {np.sum(y_train == 0)}, PNEUMONIA: {np.sum(y_train == 1)}")
print(f"Validation set: {X_val.shape}, NORMAL: {np.sum(y_val == 0)}, PNEUMONIA: {np.sum(y_val == 1)}")

train_datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator()

train_generator = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)
val_generator = val_test_datagen.flow(X_val, y_val, batch_size=BATCH_SIZE)

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
    MaxPooling2D((2, 2)),
    
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    
    Flatten(),
    Dropout(0.5),
    Dense(512, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()

early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
checkpoint = ModelCheckpoint('best_model.h5', monitor='val_loss', save_best_only=True)

history = model.fit(
    train_generator,
    epochs=10,
    validation_data=val_generator,
    callbacks=[early_stopping, checkpoint]
)

print("\nLoading test data...")
X_test, y_test, _ = load_data(TEST_DIR)
print(f"Test set: {X_test.shape}, NORMAL: {np.sum(y_test == 0)}, PNEUMONIA: {np.sum(y_test == 1)}")

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nTest Set Evaluation Metrics:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training vs Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training vs Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('training_curves.png')
print("\nTraining curves saved to 'training_curves.png'")

plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()
tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names)
plt.yticks(tick_marks, class_names)

thresh = cm.max() / 2.
for i, j in np.ndindex(cm.shape):
    plt.text(j, i, format(cm[i, j], 'd'),
             ha='center', va='center',
             color='white' if cm[i, j] > thresh else 'black')

plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("Confusion matrix saved to 'confusion_matrix.png'")

with open('results.txt', 'w') as f:
    f.write("=== 数据集统计 ===\n")
    f.write(f"训练集总数: {X_train.shape[0]}\n")
    f.write(f"  - NORMAL: {np.sum(y_train == 0)}\n")
    f.write(f"  - PNEUMONIA: {np.sum(y_train == 1)}\n")
    f.write(f"验证集总数: {X_val.shape[0]}\n")
    f.write(f"  - NORMAL: {np.sum(y_val == 0)}\n")
    f.write(f"  - PNEUMONIA: {np.sum(y_val == 1)}\n")
    f.write(f"测试集总数: {X_test.shape[0]}\n")
    f.write(f"  - NORMAL: {np.sum(y_test == 0)}\n")
    f.write(f"  - PNEUMONIA: {np.sum(y_test == 1)}\n\n")
    
    f.write("=== 测试集评估指标 ===\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1 Score: {f1:.4f}\n\n")
    
    f.write("=== 混淆矩阵 ===\n")
    f.write(f"              Predicted\n")
    f.write(f"              NORMAL  PNEUMONIA\n")
    f.write(f"True NORMAL   {cm[0,0]:>6}    {cm[0,1]:>6}\n")
    f.write(f"True PNEUMONIA {cm[1,0]:>5}    {cm[1,1]:>6}\n")

print("\nResults saved to 'results.txt'")
print("\n任务一完成！")