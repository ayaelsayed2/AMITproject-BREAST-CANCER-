import os
import json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print("🚀 Starting Fine-Tuned VGG16 Training Pipeline...")

# 1. مسار البيانات
DATASET_DIR = './datasets/Dataset_BUSI_with_GT' 

# 2. Data Augmentation محددة وبدون مبالغة لحفظ تفاصيل الأشعة
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    validation_split=0.2 # 20% validation
)

train_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical',
    subset='validation'
)

# ==========================================================
# تحميل الـ Class Weights اللي اتحسبت في project.py (Step 6)
# عشان نعوض الموديل عن الفئات اللي عدد صورها أقل
# ==========================================================
CLASS_WEIGHTS_PATH = 'class_weights.json'

if os.path.exists(CLASS_WEIGHTS_PATH):
    with open(CLASS_WEIGHTS_PATH, 'r') as f:
        class_weights_raw = json.load(f)
    # الـ JSON بيحفظ المفاتيح كـ string، لازم نرجعها أرقام (int) عشان Keras يفهمها
    class_weights_dict = {int(k): v for k, v in class_weights_raw.items()}
    print(f"✅ Class weights loaded: {class_weights_dict}")

    # تأكيد إن ترتيب الفئات في generator نفس ترتيب label_mapping في project.py
    print(f"Class indices detected by generator: {train_generator.class_indices}")
else:
    class_weights_dict = None
    print("⚠️ 'class_weights.json' not found. Training without class weighting.")
    print("   Run project.py first (Step 6) to generate it.")

# 3. بناء شبكة VGG16 المخصصة للـ Fine-Tuning
base_model = tf.keras.applications.VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# فتح آخر 4 طبقات في VGG16 للتعلم (Fine-Tuning) وتجميد الباقي
base_model.trainable = True
for layer in base_model.layers[:-4]:
    layer.trainable = False

# رأس التصنيف الجديد
model = models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5), # حماية قوية ضد الحفظ
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(3, activation='softmax')
])

# استخدام Learning Rate منخفض جداً للحفاظ على الأوزان السابقة
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 4. الـ Callbacks للحفاظ على أعلى دقة
checkpoint = ModelCheckpoint(
    'breast_cancer_model.keras',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, verbose=1)
early_stop = EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True)

# 5. بدء التدريب
print("⏳ Training model...")
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=val_generator,
    callbacks=[checkpoint, reduce_lr, early_stop],
    class_weight=class_weights_dict   # <-- بيستخدم الأوزان لمعالجة الـ Imbalance
)

print("✅ High-Accuracy Model saved as 'breast_cancer_model.keras'!")
