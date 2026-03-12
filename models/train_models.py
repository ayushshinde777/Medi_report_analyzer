"""
backend/models/train_models.py
===============================
FIXED: Complete model training with proper scaler handling
"""

import pandas as pd
import numpy as np
import pickle
import json
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# Directories
os.makedirs('backend/models/trained_models', exist_ok=True)

DISEASES = ['Diabetes', 'Dengue', 'Malaria', 'Anemia', 'Infection', 'Typhoid']

MODEL_PARAMS = {
    'n_estimators': 150,
    'max_depth': 20,
    'min_samples_split': 3,
    'min_samples_leaf': 1,
    'max_features': 'sqrt',
    'random_state': 42,
    'n_jobs': -1,
    'class_weight': 'balanced'
}

print("=" * 80)
print("MEDICAL DISEASE DETECTION - MODEL TRAINING")
print("=" * 80)

all_metadata = {}

for disease in DISEASES:
    print(f"\n{'=' * 80}")
    print(f"Training: {disease}")
    print(f"{'=' * 80}")
    
    # Load standardized dataset
    filename = f"datasets/standardized/{disease}_Standardized.csv"
    
    try:
        df = pd.read_csv(filename)
        print(f"✅ Loaded {disease}: {df.shape}")
        
        # Separate features and labels
        X = df.drop('Label', axis=1)
        y = df['Label']
        
        feature_names = list(X.columns)
        print(f"Features: {feature_names}")
        print(f"Classes: {sorted(y.unique())}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"\nData Split: Train={len(X_train)}, Test={len(X_test)}")
        
        # Train Random Forest
        model = RandomForestClassifier(**MODEL_PARAMS)
        model.fit(X_train, y_train)
        
        # Predictions
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        
        # Metrics
        train_acc = accuracy_score(y_train, train_pred)
        test_acc = accuracy_score(y_test, test_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        
        print(f"\n📊 Results:")
        print(f"   Train Accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)")
        print(f"   Test Accuracy:  {test_acc:.4f} ({test_acc*100:.2f}%)")
        print(f"   CV Mean: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
        
        # Classification report
        print(f"\n📋 Test Set Classification Report:")
        print(classification_report(y_test, test_pred, digits=4))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, test_pred)
        print(f"\nConfusion Matrix:")
        print(cm)
        
        # Save model
        model_path = f"backend/models/trained_models/{disease}_model.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"\n💾 Saved model: {model_path}")
        
        # Store metadata
        all_metadata[disease] = {
            'feature_names': feature_names,
            'train_accuracy': float(train_acc),
            'test_accuracy': float(test_acc),
            'cv_mean': float(cv_scores.mean()),
            'cv_std': float(cv_scores.std()),
            'num_classes': int(len(y.unique())),
            'class_labels': sorted([int(c) for c in y.unique()])
        }
        
    except FileNotFoundError:
        print(f"❌ Error: {filename} not found")
        print("   Please run dataset generation and cleaning first")
        continue

# Save metadata
metadata_path = "backend/models/trained_models/model_metadata.json"
with open(metadata_path, 'w') as f:
    json.dump(all_metadata, f, indent=2)
print(f"\n💾 Saved metadata: {metadata_path}")

# Summary
print(f"\n\n{'=' * 80}")
print("TRAINING SUMMARY")
print(f"{'=' * 80}")

summary_data = []
for disease, meta in all_metadata.items():
    summary_data.append({
        'Disease': disease,
        'Test_Acc': f"{meta['test_accuracy']:.4f}",
        'Train_Acc': f"{meta['train_accuracy']:.4f}",
        'CV_Mean': f"{meta['cv_mean']:.4f}",
        'Features': len(meta['feature_names']),
        'Classes': meta['num_classes']
    })

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))

avg_test_acc = sum([m['test_accuracy'] for m in all_metadata.values()]) / len(all_metadata)
print(f"\n📊 Average Test Accuracy: {avg_test_acc:.4f} ({avg_test_acc*100:.2f}%)")

print(f"\n✅ Training complete! Models saved in: backend/models/trained_models/")