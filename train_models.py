import os
import pickle
import numpy as np
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("Cat vs Dog Classifier - Model Training")
print("=" * 60)
print()

# Import ML libraries
print("[1/5] Importing libraries...")
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from scipy.stats import mode
print("✓ Libraries imported successfully")

# Configuration
IMG_SIZE = 128
train_path = "training_set/training_set"

cats_train_dir = os.path.join(train_path, "cats")
dogs_train_dir = os.path.join(train_path, "dogs")

# Check if directories exist
if not os.path.exists(cats_train_dir) or not os.path.exists(dogs_train_dir):
    print(f"✗ Error: Training directories not found!")
    print(f"  Expected: {os.path.abspath(train_path)}")
    exit(1)

# Load images
print("\n[2/5] Loading training images...")
X, y = [], []

def is_image_file(filename):
    return filename.lower().endswith(('.png', '.jpg', '.jpeg'))

# Load cats
cat_count = 0
for f in os.listdir(cats_train_dir):
    if is_image_file(f):
        try:
            img = Image.open(os.path.join(cats_train_dir, f)).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
            X.append(np.array(img))
            y.append(0)
            cat_count += 1
        except Exception as e:
            print(f"  Warning: Could not load {f}: {e}")

# Load dogs
dog_count = 0
for f in os.listdir(dogs_train_dir):
    if is_image_file(f):
        try:
            img = Image.open(os.path.join(dogs_train_dir, f)).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
            X.append(np.array(img))
            y.append(1)
            dog_count += 1
        except Exception as e:
            print(f"  Warning: Could not load {f}: {e}")

if len(X) == 0:
    print("✗ Error: No images loaded!")
    exit(1)

X = np.array(X)
y = np.array(y)
print(f"✓ Loaded {len(X)} images (Cats: {cat_count}, Dogs: {dog_count})")

# Split data
print("\n[3/5] Splitting data...")
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train = X_train / 255.0
X_val = X_val / 255.0

# Flatten for traditional ML
X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_val_flat = X_val.reshape(X_val.shape[0], -1)
print(f"✓ Training set: {X_train.shape[0]}, Validation set: {X_val.shape[0]}")

# Train SVM
print("\n[4/5] Training SVM model...")
svm_model = SVC(kernel='rbf', C=1.0, random_state=42)
svm_model.fit(X_train_flat, y_train)
svm_acc = accuracy_score(y_val, svm_model.predict(X_val_flat))
print(f"✓ SVM trained. Validation accuracy: {svm_acc:.4f}")

# Train Random Forest
print("\nTraining Random Forest model...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_flat, y_train)
rf_acc = accuracy_score(y_val, rf_model.predict(X_val_flat))
print(f"✓ Random Forest trained. Validation accuracy: {rf_acc:.4f}")

# Train Logistic Regression
print("\nTraining Logistic Regression model...")
lr_model = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
lr_model.fit(X_train_flat, y_train)
lr_acc = accuracy_score(y_val, lr_model.predict(X_val_flat))
print(f"✓ Logistic Regression trained. Validation accuracy: {lr_acc:.4f}")

# Train K-Means
print("\nTraining K-Means Clustering model...")
kmeans_model = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans_model.fit(X_train_flat)
kmeans_pred = kmeans_model.predict(X_train_flat)
cluster_labels = mode(kmeans_pred[y_train == 0])[0]
label_map = {cluster_labels: 0, 1 - cluster_labels: 1}
kmeans_val_mapped = np.array([label_map.get(p, p) for p in kmeans_model.predict(X_val_flat)])
kmeans_acc = accuracy_score(y_val, kmeans_val_mapped)
print(f"✓ K-Means trained. Validation accuracy: {kmeans_acc:.4f}")

# Save models
print("\n[5/5] Saving models...")
models_dir = 'models'
os.makedirs(models_dir, exist_ok=True)

with open(os.path.join(models_dir, 'svm_model.pkl'), 'wb') as f:
    pickle.dump(svm_model, f)
print("  ✓ SVM model saved")

with open(os.path.join(models_dir, 'rf_model.pkl'), 'wb') as f:
    pickle.dump(rf_model, f)
print("  ✓ Random Forest model saved")

with open(os.path.join(models_dir, 'lr_model.pkl'), 'wb') as f:
    pickle.dump(lr_model, f)
print("  ✓ Logistic Regression model saved")

with open(os.path.join(models_dir, 'kmeans_model.pkl'), 'wb') as f:
    pickle.dump({'model': kmeans_model, 'label_map': label_map}, f)
print("  ✓ K-Means model saved")

with open(os.path.join(models_dir, 'config.pkl'), 'wb') as f:
    pickle.dump({'IMG_SIZE': IMG_SIZE}, f)
print("  ✓ Configuration saved")

print("\n" + "=" * 60)
print("Training Complete!")
print("=" * 60)
print("\nModel Performance Summary:")
print(f"  SVM:                {svm_acc*100:.2f}%")
print(f"  Random Forest:      {rf_acc*100:.2f}%")
print(f"  Logistic Regression: {lr_acc*100:.2f}%")
print(f"  K-Means:            {kmeans_acc*100:.2f}%")
print("\nAll models saved to 'models/' directory")
print("=" * 60)