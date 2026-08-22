import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================================
# STEP 1: Load the trained model and the processed test data
# ==========================================================
print("--- Loading Model and Test Data ---")

MODEL_PATH = 'breast_cancer_model.keras'   # غيّري الاسم لو موديلك ليه اسم مختلف
DATA_PATH = 'processed_data.npz'

model = tf.keras.models.load_model(MODEL_PATH)
print(f"Model '{MODEL_PATH}' loaded successfully.")

data = np.load(DATA_PATH)
X_test = data['X_test']
y_test = data['y_test']

print(f"Test Set Shape: {X_test.shape}")

class_names = ['benign', 'malignant', 'normal']  # لازم يكون بنفس ترتيب label_mapping في project.py


# ==========================================================
# STEP 2: Get Model Predictions on the Test Set
# ==========================================================
print("\n--- Generating Predictions ---")

y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)


# ==========================================================
# STEP 3: Core Metrics (Accuracy, Precision, Recall, F1)
# ==========================================================
print("\n--- Step: Evaluate Model Performance Using Metrics ---")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")

print("\nFull Classification Report (per class):")
print(classification_report(y_test, y_pred, target_names=class_names))


# ==========================================================
# STEP 4: Confusion Matrix
# ==========================================================
print("\n--- Generating Confusion Matrix ---")

os.makedirs('visualizations', exist_ok=True)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix - Breast Cancer Classification')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.savefig('visualizations/6_confusion_matrix.png')
plt.close()
print("Confusion matrix saved to 'visualizations/6_confusion_matrix.png'")

# طباعة تحليل مهم طبياً: هل فيه حالات Malignant اتصنفت غلط كـ Benign؟
malignant_idx = class_names.index('malignant')
benign_idx = class_names.index('benign')
false_negatives_malignant = cm[malignant_idx][benign_idx]
print(f"\n⚠️ Critical check: Malignant cases misclassified as Benign: {false_negatives_malignant}")
print("(This is the most dangerous type of error in a medical diagnosis model.)")


# ==========================================================
# STEP 5: ROC Curve & AUC (One-vs-Rest for multi-class)
# ==========================================================
print("\n--- Generating ROC Curves ---")

y_test_binarized = tf.keras.utils.to_categorical(y_test, num_classes=len(class_names))

plt.figure(figsize=(8, 6))
for i, class_name in enumerate(class_names):
    fpr, tpr, _ = roc_curve(y_test_binarized[:, i], y_pred_probs[:, i])
    auc_score = roc_auc_score(y_test_binarized[:, i], y_pred_probs[:, i])
    plt.plot(fpr, tpr, label=f'{class_name} (AUC = {auc_score:.3f})')

plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Breast Cancer Classification (One-vs-Rest)')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('visualizations/7_roc_curve.png')
plt.close()
print("ROC curve saved to 'visualizations/7_roc_curve.png'")

print("\n========================================================")
print("✅ EVALUATION COMPLETE! Check the 'visualizations/' folder.")
print("========================================================")
