import os
import glob
import pandas as pd
import numpy as np
import cv2 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
import tensorflow as tf

# ==========================================================
# STEP 1: Load and Explore the Dataset
# ==========================================================
print("--- Step 1: Loading Dataset ---")

base_dir = 'Datasets/Dataset_BUSI_with_GT/'
categories = ['benign', 'malignant', 'normal']
data = []

for cat in categories:
    folder_path = os.path.join(base_dir, cat, '*.png')
    images = glob.glob(folder_path)
    for img_path in images:
        if '_mask' not in img_path:
            data.append({'image_path': img_path, 'label': cat})

df = pd.DataFrame(data)

print(f"Dataset Shape: {df.shape}")
print("\nFirst 5 rows of the dataset:")
print(df.head())
print("\nDataset Info:")
print(df.info())


# ==========================================================
# STEP 2: Check for and Handle Duplicates
# ==========================================================
print("\n--- Step 2: Checking Duplicates ---")

duplicate_count = df.duplicated(subset=['image_path']).sum()
print(f"Number of duplicate images found: {duplicate_count}")

if duplicate_count > 0:
    df.drop_duplicates(subset=['image_path'], keep='first', inplace=True)
    print("Duplicates handled successfully.")


# ==========================================================
# STEP 3: Apply Techniques to Handle Missing Values
# ==========================================================
print("\n--- Step 3: Checking Missing Values ---")

missing_values = df.isnull().sum()
print("Missing values per column:\n", missing_values)

if missing_values.sum() > 0:
    df.dropna(inplace=True)
    print("Missing values handled by deletion.")
else:
    print("No missing values found. Dataset is complete!")


# ==========================================================
# STEP 4: Check Outliers and Handle Them
# ==========================================================
print("\n--- Step 4: Checking Outliers (Image Dimensions & Corruption) ---")

corrupted_count = 0
image_sizes = []

print("Scanning images for dimensions and corruption... Please wait.")

for idx, row in df.iterrows():
    img = cv2.imread(row['image_path'])
    if img is None:
        corrupted_count += 1
        df.drop(idx, inplace=True)
    else:
        image_sizes.append(img.shape[:2])

print(f"Number of corrupted images removed: {corrupted_count}")

sizes_df = pd.DataFrame(image_sizes, columns=['Height', 'Width'])
print("\nSummary Statistics of Image Dimensions (To detect size outliers):")
print(sizes_df.describe())


# ==========================================================
# STEP 5: Data Visualization (Distribution, Balance & Problems)
# ==========================================================
print("\n--- Step 5: Generating Data Visualizations ---")

os.makedirs('visualizations', exist_ok=True)
print("Saving charts to 'visualizations/' folder...")

# --- PLOT 1: Class Distribution (Bar Chart) ---
plt.figure(figsize=(8, 5))
sns.countplot(x='label', data=df, palette='viridis')
plt.title('Distribution of Breast Cancer Classes')
plt.xlabel('Class Label')
plt.ylabel('Count')
plt.savefig('visualizations/1_class_distribution.png')
plt.close()

# --- PLOT 2: Class Distribution (Pie Chart) ---
plt.figure(figsize=(6, 6))
df['label'].value_counts().plot.pie(autopct='%1.1f%%', colors=['#ff9999', '#66b3ff', '#99ff99'], startangle=90)
plt.title('Percentage of Each Class')
plt.ylabel('')
plt.savefig('visualizations/2_class_pie_chart.png')
plt.close()

# --- PLOT 3: Distribution of Image Heights (Histogram) ---
plt.figure(figsize=(8, 5))
sns.histplot(sizes_df['Height'], kde=True, color='purple', bins=20)
plt.title('Distribution of Image Heights')
plt.xlabel('Height (pixels)')
plt.savefig('visualizations/3_height_distribution.png')
plt.close()

# --- PLOT 4: Distribution of Image Widths (Histogram) ---
plt.figure(figsize=(8, 5))
sns.histplot(sizes_df['Width'], kde=True, color='teal', bins=20)
plt.title('Distribution of Image Widths')
plt.xlabel('Width (pixels)')
plt.savefig('visualizations/4_width_distribution.png')
plt.close()

# --- PLOT 5: Height vs Width Scatter Plot ---
plt.figure(figsize=(8, 6))
sns.scatterplot(x='Width', y='Height', data=sizes_df, alpha=0.6, color='coral')
plt.title('Image Dimensions: Width vs Height')
plt.xlabel('Width')
plt.ylabel('Height')
plt.savefig('visualizations/5_dimensions_scatter.png')
plt.close()

print("All visualizations generated and saved successfully!")


# ==========================================================
# STEP 6: Check Imbalance and Handle It
# ==========================================================
print("\n--- Step 6: Checking Class Imbalance ---")

class_counts = df['label'].value_counts()
class_percent = df['label'].value_counts(normalize=True) * 100

print("Class Counts:\n", class_counts)
print("\nClass Percentages:\n", class_percent.round(2))

# قاموس لتحويل النصوص (Labels) لأرقام يفهمها الموديل
label_mapping = {'benign': 0, 'malignant': 1, 'normal': 2}
y_labels_temp = df['label'].map(label_mapping).values

# حساب الـ Class Weights تلقائياً عشان نعوض الفئات الأقل عدداً وقت التدريب
class_weights_array = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_labels_temp),
    y=y_labels_temp
)
class_weights_dict = dict(enumerate(class_weights_array))

print("\nComputed Class Weights (to use in model.fit):")
print(class_weights_dict)

# فحص: هل النسبة بين أكبر وأصغر فئة تتجاوز حد الـ Imbalance المقبول (70/30)؟
max_pct = class_percent.max()
min_pct = class_percent.min()
if max_pct - min_pct > 30:
    print(f"\n⚠️ Warning: Dataset is imbalanced (largest class {max_pct:.1f}% vs smallest {min_pct:.1f}%).")
    print("Class weights above will be applied during training to compensate.")
else:
    print("\n✅ Dataset classes are reasonably balanced.")

# حفظ الأوزان في ملف عشان train.py يقدر يستخدمها من غير ما نعيد الحساب
import json
with open('class_weights.json', 'w') as f:
    json.dump(class_weights_dict, f)
print("Class weights saved to 'class_weights.json' for use in train.py")


# ==========================================================
# STEP 7: Feature Transformation (Resize & Normalize)
# ==========================================================
print("\n--- Step 7: Feature Transformation (Image Preprocessing) ---")

X = []
y = []

print("Resizing and Normalizing images to 224x224... Please wait.")

for idx, row in df.iterrows():
    img = cv2.imread(row['image_path'])
    img_resized = cv2.resize(img, (224, 224))
    img_normalized = img_resized / 255.0
    X.append(img_normalized)
    y.append(label_mapping[row['label']])

X = np.array(X)
y = np.array(y)

print(f"Images Matrix Shape (X): {X.shape}")
print(f"Labels Array Shape (y): {y.shape}")
print("Feature Transformation completed successfully!")


# ==========================================================
# STEP 8: Split Data & Prepare Augmentation
# ==========================================================
print("\n--- Step 8: Splitting Dataset & Preparing Augmentation ---")

# تقسيم الداتا 70% تدريب - 15% تحقق - 15% اختبار
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print(f"Train Set Shape: {X_train.shape} (70%)")
print(f"Validation Set Shape: {X_val.shape} (15%)")
print(f"Test Set Shape: {X_test.shape} (15%)")

# حفظ الداتا المقسمة عشان train.py يستخدمها مباشرة من غير إعادة المعالجة
np.savez('processed_data.npz',
         X_train=X_train, y_train=y_train,
         X_val=X_val, y_val=y_val,
         X_test=X_test, y_test=y_test)
print("Processed & split data saved to 'processed_data.npz'")

# بناء الـ Augmentation Pipeline (بيتطبق وقت التدريب على صور Train فقط)
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomContrast(0.1)
])

print("Data Augmentation Pipeline is ready!")
print("\n========================================================")
print("🎉 CONGRATULATIONS! ALL 8 PREPROCESSING STEPS ARE COMPLETED! 🎉")
print("========================================================")
