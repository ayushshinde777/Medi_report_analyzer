"""
backend/prediction/predictor.py
================================
COMPLETE WORKING PREDICTION ENGINE - NO HARDCODING!
Uses actual trained models for real predictions
"""

import pandas as pd
import numpy as np
import pickle
import json
import os
import re
from typing import Dict, List, Tuple, Optional

# ============================================================================
# PARAMETER EXTRACTION FROM OCR TEXT
# ============================================================================

def extract_parameters_from_text(text: str) -> Dict[str, float]:
    """
    Extract medical parameter values from OCR text
    Returns: Dictionary of parameter names and their values
    """
    extracted = {}
    text_lower = text.lower()
    
    # Define extraction patterns for each parameter
    patterns = {
        # Glucose parameters
        'Fasting_Glucose_mg_dL': [
            r'fasting\s*glucose\s*:?\s*(\d+\.?\d*)',
            r'fbs\s*:?\s*(\d+\.?\d*)',
            r'glucose\s*fasting\s*:?\s*(\d+\.?\d*)',
        ],
        'Random_Glucose_mg_dL': [
            r'random\s*glucose\s*:?\s*(\d+\.?\d*)',
            r'rbs\s*:?\s*(\d+\.?\d*)',
        ],
        'Postprandial_Glucose_mg_dL': [
            r'postprandial\s*glucose\s*:?\s*(\d+\.?\d*)',
            r'ppbs\s*:?\s*(\d+\.?\d*)',
            r'pp\s*glucose\s*:?\s*(\d+\.?\d*)',
        ],
        'HbA1c_percent': [
            r'hba1c\s*:?\s*(\d+\.?\d*)',
            r'glycated\s*hemoglobin\s*:?\s*(\d+\.?\d*)',
        ],
        
        # CBC parameters
        'Hemoglobin_g_dL': [
            r'hemoglobin\s*[:\s]+\s*(?:\w+\s+)*?(\d+\.?\d*)\s*g',
            r'hb\s*[:\s]+\s*(\d+\.?\d*)\s*g',
        ],
        'Hematocrit_percent': [
            r'hematocrit\s*\(pcv\)\s*[:\s]+\s*(?:\w+\s+)*?(\d+\.?\d*)\s*%',
            r'pcv\s*[:\s]+\s*(\d+\.?\d*)\s*%',
        ],
        'RBC_Count_million_per_uL': [
            r'total\s*rbc\s*[:\s]+\s*(?:\w+\s+)*?(\d+\.?\d*)\s*x',
            r'rbc\s*count\s*[:\s]+\s*(\d+\.?\d*)',
        ],
        'WBC_Count_per_uL': [
            r'total\s*leucocyte\s*count\s*\(wbc\)\s*[:\s]+\s*(?:\w+\s+)*?(\d+\.?\d*)\s*x\s*10',
            r'wbc\s*[:\s]+\s*(\d+\.?\d*)\s*x\s*10',
        ],
        'Platelet_Count_per_uL': [
            r'platelet\s*count\s*[:\s]+\s*(?:\w+\s+)*?(\d+\.?\d*)\s*x\s*10',
        ],
        'MCV_fL': [
            r'mean\s*corpuscular\s*volume\s*\(mcv\)\s*[:\s]+\s*(?:\w+\s+)*?(\d+\.?\d*)\s*fl',
        ],
        'MCH_pg': [
            r'mean\s*corpuscular\s*hemoglobin\s*\(mch\)\s*[:\s]+\s*(?:\w+\s+)*?(\d+\.?\d*)\s*p',
        ],
        'MCHC_g_dL': [
            r'mean\s*corp\.?hemo\.?\s*conc\s*\(mchc\)\s*[:\s]+\s*(?:\w+\s+)*?(\d+\.?\d*)\s*g',
        ],
        'RDW_percent': [
            r'red\s*cell\s*distribution\s*width\s*-\s*sd\s*\(rdw-sd\)\s*[:\s]+\s*(?:\w+\s+)*?(\d+\.?\d*)\s*fl',
            r'rdw\s*[:\s]+\s*(\d+\.?\d*)\s*%',
        ],
        
        # Differential counts
        'Neutrophils_percent': [
            r'neutrophils\s*percentage\s*[:\s]+\s*(?:\w+\s+)*?(\d+\.?\d*)\s*%',
        ],
        'Lymphocytes_percent': [
            r'lymphocytes\s*percentage\s*[:\s]+\s*(?:\w+\s+)*?(\d+\.?\d*)\s*%',
        ],
        'Monocytes_percent': [
            r'monocytes\s*percentage\s*[:\s]+\s*(?:\w+\s+)*?(\d+\.?\d*)\s*%',
        ],
        'Eosinophils_percent': [
            r'eosinophils\s*percentage\s*[:\s]+\s*(?:\w+\s+)*?(\d+\.?\d*)\s*%',
        ],
    }
    
    # Extract values
    for param_name, pattern_list in patterns.items():
        for pattern in pattern_list:
            match = re.search(pattern, text_lower)
            if match:
                try:
                    value = float(match.group(1))
                    
                    # Apply unit conversions if needed
                    if 'WBC' in param_name or 'RBC' in param_name or 'Platelet' in param_name:
                        # These are often in X 10^3 or X 10^6 format
                        if 'WBC' in param_name or 'Platelet' in param_name:
                            value = value * 1000  # Convert to per_uL
                        elif 'RBC' in param_name:
                            # Already in correct units from report
                            pass
                    
                    extracted[param_name] = value
                    break
                except ValueError:
                    continue
    
    return extracted

# ============================================================================
# MODEL PREDICTOR CLASS
# ============================================================================

class DiseasePredictor:
    """
    Main prediction engine using trained models
    """
    
    def __init__(self, models_dir='backend/models/trained_models'):
        """Initialize predictor with trained models"""
        self.models_dir = models_dir
        self.models = {}
        self.metadata = {}
        self.load_models()
    
    def load_models(self):
        """Load all trained models and their metadata"""
        metadata_path = os.path.join(self.models_dir, 'model_metadata.json')
        
        # Load metadata
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            print(f"✅ Loaded metadata for {len(self.metadata)} diseases")
        else:
            print(f"❌ Metadata not found: {metadata_path}")
            return
        
        # Load individual models
        for disease in self.metadata.keys():
            model_path = os.path.join(self.models_dir, f'{disease}_model.pkl')
            
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    self.models[disease] = pickle.load(f)
                print(f"✅ Loaded {disease} model")
            else:
                print(f"❌ Model not found: {model_path}")
    
    def predict_disease(self, disease_name: str, extracted_params: Dict[str, float]) -> Dict:
        """
        Predict a specific disease using extracted parameters
        
        Args:
            disease_name: Name of disease to predict
            extracted_params: Dictionary of extracted parameter values
        
        Returns:
            Prediction results dictionary
        """
        if disease_name not in self.models:
            return {
                'disease': disease_name,
                'status': 'error',
                'message': f'Model not loaded for {disease_name}'
            }
        
        # Get model and required features
        model = self.models[disease_name]
        required_features = self.metadata[disease_name]['feature_names']
        
        # Prepare input data
        input_data = {}
        missing_features = []
        
        for feature in required_features:
            if feature in extracted_params:
                input_data[feature] = extracted_params[feature]
            else:
                missing_features.append(feature)
                # Use median values for missing features (from normal ranges)
                input_data[feature] = self._get_default_value(feature)
        
        # Create DataFrame with exact feature order
        X = pd.DataFrame([input_data], columns=required_features)
        
        # Make prediction
        try:
            prediction = model.predict(X)[0]
            
            # Get probabilities if available
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(X)[0]
                confidence = float(probabilities[prediction])
            else:
                confidence = 0.5
            
            # Interpret results
            interpretation = self._interpret_prediction(disease_name, prediction, confidence)
            
            return {
                'disease': disease_name,
                'prediction': int(prediction),
                'confidence': float(confidence),
                'interpretation': interpretation,
                'status': 'success',
                'features_used': len(required_features),
                'features_extracted': len(required_features) - len(missing_features),
                'missing_features': missing_features
            }
        
        except Exception as e:
            return {
                'disease': disease_name,
                'status': 'error',
                'message': str(e)
            }
    
    def predict_all_relevant_diseases(self, extracted_params: Dict[str, float]) -> List[Dict]:
        """
        Predict all diseases for which we have sufficient parameters
        
        Args:
            extracted_params: Dictionary of extracted parameters
        
        Returns:
            List of prediction results
        """
        results = []
        
        # Define minimum parameters needed for each disease
        disease_requirements = {
            'Diabetes': ['HbA1c_percent', 'Fasting_Glucose_mg_dL'],
            'Dengue': ['Platelet_Count_per_uL', 'WBC_Count_per_uL'],
            'Malaria': ['Hemoglobin_g_dL', 'Platelet_Count_per_uL'],
            'Anemia': ['Hemoglobin_g_dL', 'Hematocrit_percent'],
            'Infection': ['WBC_Count_per_uL', 'Neutrophils_percent'],
            'Typhoid': ['WBC_Count_per_uL']
        }
        
        for disease, min_params in disease_requirements.items():
            # Check if we have minimum required parameters
            params_found = sum(1 for param in min_params if param in extracted_params)
            
            if params_found >= len(min_params) * 0.5:  # At least 50% of required params
                result = self.predict_disease(disease, extracted_params)
                results.append(result)
        
        # Sort by confidence
        results.sort(key=lambda x: x.get('confidence', 0), reverse=True)
        
        return results
    
    def _get_default_value(self, feature: str) -> float:
        """Get default value for missing feature (normal range median)"""
        defaults = {
            'Fasting_Glucose_mg_dL': 90.0,
            'HbA1c_percent': 5.0,
            'Random_Glucose_mg_dL': 110.0,
            'Postprandial_Glucose_mg_dL': 120.0,
            'Hemoglobin_g_dL': 14.0,
            'Hematocrit_percent': 42.0,
            'RBC_Count_million_per_uL': 5.0,
            'WBC_Count_per_uL': 7000.0,
            'Platelet_Count_per_uL': 250000.0,
            'MCV_fL': 90.0,
            'MCH_pg': 30.0,
            'MCHC_g_dL': 33.0,
            'RDW_percent': 13.0,
            'Neutrophils_percent': 60.0,
            'Lymphocytes_percent': 30.0,
            'Monocytes_percent': 6.0,
            'Eosinophils_percent': 3.0
        }
        return defaults.get(feature, 0.0)
    
    def _interpret_prediction(self, disease: str, prediction: int, confidence: float) -> str:
        """Interpret prediction result"""
        interpretations = {
            'Diabetes': {
                0: 'Normal - No Diabetes',
                1: 'Prediabetic',
                2: 'Diabetic'
            },
            'Dengue': {0: 'Negative', 1: 'Positive'},
            'Malaria': {0: 'Negative', 1: 'Positive'},
            'Anemia': {0: 'Normal', 1: 'Anemic'},
            'Infection': {0: 'No Infection', 1: 'Bacterial Infection Detected'},
            'Typhoid': {0: 'Negative', 1: 'Positive'}
        }
        
        return interpretations.get(disease, {}).get(prediction, f'Class {prediction}')

# ============================================================================
# COMPLETE ANALYSIS FUNCTION
# ============================================================================

def analyze_medical_report(ocr_text: str, predictor: DiseasePredictor) -> Dict:
    """
    Complete analysis: Extract parameters → Make predictions
    
    Args:
        ocr_text: Extracted text from medical report
        predictor: DiseasePredictor instance with loaded models
    
    Returns:
        Complete analysis results
    """
    print("\n" + "=" * 70)
    print("ANALYZING MEDICAL REPORT")
    print("=" * 70)
    
    # Step 1: Extract parameters
    print("\n📋 Step 1: Extracting parameters from text...")
    extracted_params = extract_parameters_from_text(ocr_text)
    
    if not extracted_params:
        return {
            'status': 'error',
            'message': 'No medical parameters could be extracted from the report'
        }
    
    print(f"✅ Extracted {len(extracted_params)} parameters:")
    for param, value in extracted_params.items():
        print(f"   → {param}: {value}")
    
    # Step 2: Make predictions
    print("\n🔮 Step 2: Making predictions...")
    predictions = predictor.predict_all_relevant_diseases(extracted_params)
    
    if not predictions:
        return {
            'status': 'warning',
            'message': 'Insufficient parameters for disease prediction',
            'extracted_parameters': extracted_params
        }
    
    print(f"✅ Generated {len(predictions)} predictions")
    
    # Step 3: Compile results
    return {
        'status': 'success',
        'extracted_parameters': extracted_params,
        'num_parameters': len(extracted_params),
        'predictions': predictions,
        'num_predictions': len(predictions)
    }

# ============================================================================
# TEST FUNCTION
# ============================================================================

def test_with_sample_report():
    """Test predictor with sample report"""
    
    # Sample OCR text from your Thyrocare report
    sample_text = """
    HEMOGLOBIN SLS-Hemoglobin Method 13.5 g/dL 13.0-17.0
    Hematocrit (PCV) CPH Detection 43.3 % 40.0-50.0
    Total RBC HF & EI 4.74 X 10^6/µL 4.5-5.5
    Mean Corpuscular Volume (MCV) Calculated 91.4 fL 83.0-101.0
    Mean Corpuscular Hemoglobin (MCH) Calculated 28.5 pq 27.0-32.0
    Mean Corp.Hemo. Conc (MCHC) Calculated 31.2 g/dL 31.5-34.5
    Red Cell Distribution Width - SD (RDW-SD) Calculated 45.9 fL 39-46
    TOTAL LEUCOCYTE COUNT (WBC) HF & FC 7.04 X 10³ / µL 4.0 - 10.0
    Neutrophils Percentage Flow Cytometry 65.7 % 40-80
    Lymphocytes Percentage Flow Cytometry 28.1 % 20-40
    Monocytes Percentage Flow Cytometry 3.1 % 2-10
    Eosinophils Percentage Flow Cytometry 2.4 % 1-6
    PLATELET COUNT HF & EI 293 X 10³ / µL 150-410
    """
    
    # Initialize predictor
    print("🔧 Initializing predictor...")
    predictor = DiseasePredictor()
    
    if not predictor.models:
        print("\n❌ No models loaded! Please train models first.")
        print("   Run: python backend/models/train_models.py")
        return
    
    # Analyze report
    results = analyze_medical_report(sample_text, predictor)
    
    # Display results
    print("\n" + "=" * 70)
    print("ANALYSIS RESULTS")
    print("=" * 70)
    
    if results['status'] == 'success':
        print(f"\n✅ Analysis successful!")
        print(f"📊 Extracted {results['num_parameters']} parameters")
        print(f"🏥 Made {results['num_predictions']} predictions")
        
        print("\n🎯 PREDICTIONS:")
        print("-" * 70)
        
        for pred in results['predictions']:
            if pred['status'] == 'success':
                status_icon = "🟢" if pred['prediction'] == 0 else "🔴"
                print(f"\n{status_icon} {pred['disease']}:")
                print(f"   Result: {pred['interpretation']}")
                print(f"   Confidence: {pred['confidence']*100:.1f}%")
                print(f"   Features used: {pred['features_extracted']}/{pred['features_used']}")
                
                if pred['missing_features']:
                    print(f"   ⚠️  Missing: {len(pred['missing_features'])} features (using defaults)")
    else:
        print(f"\n❌ {results.get('message', 'Analysis failed')}")

if __name__ == "__main__":
    test_with_sample_report()