"""
backend/dataset/generate_datasets.py
=====================================
FIXED: Generates realistic medical datasets with proper overlap
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

# Create directories
os.makedirs('datasets/raw', exist_ok=True)

def add_measurement_noise(values, noise_percent=2):
    """Add realistic measurement noise"""
    noise = np.random.normal(0, noise_percent/100, len(values))
    return values * (1 + noise)

def generate_realistic_diabetes(n=2000):
    """Generate realistic diabetes dataset"""
    n_per_class = n // 3
    
    # Class 0: Normal
    normal_glucose = np.concatenate([
        np.random.uniform(70, 95, int(n_per_class * 0.7)),
        np.random.uniform(95, 105, n_per_class - int(n_per_class * 0.7))
    ])
    normal_hba1c = np.concatenate([
        np.random.uniform(4.0, 5.4, int(n_per_class * 0.7)),
        np.random.uniform(5.4, 5.8, n_per_class - int(n_per_class * 0.7))
    ])
    
    normal = pd.DataFrame({
        'Fasting_Glucose_mg_dL': add_measurement_noise(normal_glucose),
        'HbA1c_percent': add_measurement_noise(normal_hba1c),
        'Random_Glucose_mg_dL': add_measurement_noise(np.random.uniform(80, 145, n_per_class)),
        'Postprandial_Glucose_mg_dL': add_measurement_noise(np.random.uniform(90, 145, n_per_class)),
        'Label': 0
    })
    
    # Class 1: Prediabetic
    prediabetic_glucose = np.concatenate([
        np.random.uniform(95, 110, int(n_per_class * 0.3)),
        np.random.uniform(110, 120, int(n_per_class * 0.4)),
        np.random.uniform(120, 130, n_per_class - int(n_per_class * 0.7))
    ])
    prediabetic_hba1c = np.concatenate([
        np.random.uniform(5.5, 5.9, int(n_per_class * 0.3)),
        np.random.uniform(5.9, 6.2, int(n_per_class * 0.4)),
        np.random.uniform(6.2, 6.6, n_per_class - int(n_per_class * 0.7))
    ])
    
    prediabetic = pd.DataFrame({
        'Fasting_Glucose_mg_dL': add_measurement_noise(prediabetic_glucose),
        'HbA1c_percent': add_measurement_noise(prediabetic_hba1c),
        'Random_Glucose_mg_dL': add_measurement_noise(np.random.uniform(130, 210, n_per_class)),
        'Postprandial_Glucose_mg_dL': add_measurement_noise(np.random.uniform(135, 210, n_per_class)),
        'Label': 1
    })
    
    # Class 2: Diabetic
    diabetic_glucose = np.concatenate([
        np.random.uniform(120, 135, int(n_per_class * 0.2)),
        np.random.uniform(135, 250, int(n_per_class * 0.6)),
        np.random.uniform(250, 350, n_per_class - int(n_per_class * 0.8))
    ])
    diabetic_hba1c = np.concatenate([
        np.random.uniform(6.3, 7.0, int(n_per_class * 0.2)),
        np.random.uniform(7.0, 10.0, int(n_per_class * 0.6)),
        np.random.uniform(10.0, 14.0, n_per_class - int(n_per_class * 0.8))
    ])
    
    diabetic = pd.DataFrame({
        'Fasting_Glucose_mg_dL': add_measurement_noise(diabetic_glucose),
        'HbA1c_percent': add_measurement_noise(diabetic_hba1c),
        'Random_Glucose_mg_dL': add_measurement_noise(np.random.uniform(190, 500, n_per_class)),
        'Postprandial_Glucose_mg_dL': add_measurement_noise(np.random.uniform(195, 450, n_per_class)),
        'Label': 2
    })
    
    df = pd.concat([normal, prediabetic, diabetic], ignore_index=True)
    return df.sample(frac=1).reset_index(drop=True)

def generate_realistic_binary(disease_name, n, normal_params, disease_params, overlap_percent=0.15):
    """Generate realistic binary classification dataset"""
    n_per_class = n // 2
    dataframes = []
    
    for label, params in [(0, normal_params), (1, disease_params)]:
        data = {}
        for param_name, (low, high) in params.items():
            if label == 0:  # Normal
                main_samples = int(n_per_class * (1 - overlap_percent))
                overlap_samples = n_per_class - main_samples
                values = np.concatenate([
                    np.random.uniform(low, high - (high-low)*0.2, main_samples),
                    np.random.uniform(high - (high-low)*0.2, high, overlap_samples)
                ])
            else:  # Disease
                main_samples = int(n_per_class * (1 - overlap_percent))
                overlap_samples = n_per_class - main_samples
                values = np.concatenate([
                    np.random.uniform(low, low + (high-low)*0.2, overlap_samples),
                    np.random.uniform(low + (high-low)*0.2, high, main_samples)
                ])
            data[param_name] = add_measurement_noise(values)
        data['Label'] = label
        dataframes.append(pd.DataFrame(data))
    
    df = pd.concat(dataframes, ignore_index=True)
    return df.sample(frac=1).reset_index(drop=True)

# Generate all datasets
print("=" * 70)
print("GENERATING REALISTIC MEDICAL DATASETS")
print("=" * 70)

datasets = {
    'Diabetes': generate_realistic_diabetes(2001),
    'Dengue': generate_realistic_binary('Dengue', 2000, 
        {'Platelet_Count_per_uL': (150000, 400000), 'WBC_Count_per_uL': (4000, 11000),
         'Hematocrit_percent': (36, 48), 'Hemoglobin_g_dL': (12, 17),
         'Neutrophils_percent': (40, 75), 'Lymphocytes_percent': (20, 45)},
        {'Platelet_Count_per_uL': (20000, 150000), 'WBC_Count_per_uL': (1500, 6000),
         'Hematocrit_percent': (40, 55), 'Hemoglobin_g_dL': (11, 18),
         'Neutrophils_percent': (25, 55), 'Lymphocytes_percent': (35, 65)}, 0.15),
    'Malaria': generate_realistic_binary('Malaria', 2000,
        {'Hemoglobin_g_dL': (12, 17), 'RBC_Count_million_per_uL': (4.5, 6.0),
         'Platelet_Count_per_uL': (150000, 400000), 'WBC_Count_per_uL': (4000, 11000),
         'MCV_fL': (80, 100), 'MCH_pg': (27, 32)},
        {'Hemoglobin_g_dL': (6, 13), 'RBC_Count_million_per_uL': (2.5, 5.0),
         'Platelet_Count_per_uL': (20000, 180000), 'WBC_Count_per_uL': (3000, 10000),
         'MCV_fL': (70, 95), 'MCH_pg': (22, 30)}, 0.18),
    'Anemia': generate_realistic_binary('Anemia', 2000,
        {'Hemoglobin_g_dL': (12, 17), 'Hematocrit_percent': (36, 50),
         'RBC_Count_million_per_uL': (4.5, 6.0), 'MCV_fL': (80, 100),
         'MCH_pg': (27, 32), 'MCHC_g_dL': (31, 35), 'RDW_percent': (11.5, 14.5)},
        {'Hemoglobin_g_dL': (5, 12.5), 'Hematocrit_percent': (20, 38),
         'RBC_Count_million_per_uL': (2.5, 4.8), 'MCV_fL': (60, 120),
         'MCH_pg': (20, 30), 'MCHC_g_dL': (25, 33), 'RDW_percent': (13, 22)}, 0.12),
    'Infection': generate_realistic_binary('Infection', 2000,
        {'WBC_Count_per_uL': (4000, 11000), 'Neutrophils_percent': (40, 70),
         'Lymphocytes_percent': (20, 45), 'Monocytes_percent': (2, 10),
         'Eosinophils_percent': (1, 6)},
        {'WBC_Count_per_uL': (9000, 30000), 'Neutrophils_percent': (65, 90),
         'Lymphocytes_percent': (5, 25), 'Monocytes_percent': (2, 12),
         'Eosinophils_percent': (0, 4)}, 0.20),
    'Typhoid': generate_realistic_binary('Typhoid', 2000,
        {'WBC_Count_per_uL': (4000, 11000), 'Neutrophils_percent': (45, 70),
         'Lymphocytes_percent': (20, 45), 'Platelet_Count_per_uL': (150000, 400000),
         'Hemoglobin_g_dL': (12, 17)},
        {'WBC_Count_per_uL': (2000, 5500), 'Neutrophils_percent': (30, 50),
         'Lymphocytes_percent': (38, 65), 'Platelet_Count_per_uL': (80000, 220000),
         'Hemoglobin_g_dL': (9, 14)}, 0.22)
}

# Save datasets
for name, df in datasets.items():
    filename = f"datasets/raw/{name}_Dataset.csv"
    df.to_csv(filename, index=False)
    print(f"✅ Saved: {filename} ({df.shape})")

print("\n✅ Dataset generation complete!")