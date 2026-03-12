"""
backend/dataset/clean_datasets.py
==================================
Cleans and standardizes datasets
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle
import os

os.makedirs('datasets/cleaned', exist_ok=True)
os.makedirs('datasets/standardized', exist_ok=True)
os.makedirs('backend/models/scalers', exist_ok=True)

DISEASES = ['Diabetes', 'Dengue', 'Malaria', 'Anemia', 'Infection', 'Typhoid']

print("=" * 70)
print("CLEANING AND STANDARDIZING DATASETS")
print("=" * 70)

for disease in DISEASES:
    filename = f"datasets/raw/{disease}_Dataset.csv"
    
    try:
        df = pd.read_csv(filename)
        print(f"\n✅ Processing {disease}: {df.shape}")
        
        # 1. Handle missing values
        df = df.fillna(df.median(numeric_only=True))
        
        # 2. Remove duplicates
        df = df.drop_duplicates()
        
        # 3. Separate features and labels
        X = df.drop('Label', axis=1)
        y = df['Label']
        
        # 4. Save cleaned version
        cleaned_df = pd.concat([X, y], axis=1)
        cleaned_df.to_csv(f"datasets/cleaned/{disease}_Cleaned.csv", index=False)
        
        # 5. Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 6. Save standardized version (NO _std suffix in column names)
        standardized_df = pd.DataFrame(X_scaled, columns=X.columns)
        standardized_df['Label'] = y.values
        standardized_df.to_csv(f"datasets/standardized/{disease}_Standardized.csv", index=False)
        
        # 7. Save scaler for prediction time
        with open(f"backend/models/scalers/{disease}_scaler.pkl", 'wb') as f:
            pickle.dump(scaler, f)
        
        print(f"   ✓ Cleaned: datasets/cleaned/{disease}_Cleaned.csv")
        print(f"   ✓ Standardized: datasets/standardized/{disease}_Standardized.csv")
        print(f"   ✓ Scaler: backend/models/scalers/{disease}_scaler.pkl")
        
    except FileNotFoundError:
        print(f"❌ File not found: {filename}")

print("\n✅ All datasets cleaned and standardized!")