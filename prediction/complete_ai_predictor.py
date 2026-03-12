"""
backend/prediction/complete_ai_predictor.py
============================================
COMPLETE AI-POWERED PREDICTION SYSTEM - FIXED PATHS
No hardcoding - Everything is model-based with AI assistance
"""

import pandas as pd
import numpy as np
import pickle
import json
import os
from typing import Dict, List, Optional

# Import our AI modules
from ai_parameter_extractor import extract_parameters_from_text, get_extraction_report
from ai_summary_generator import generate_medical_summary, format_summary_for_display

# ============================================================================
# PATH RESOLUTION
# ============================================================================

# Get the directory where this script is located
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Go up to backend/ directory
BACKEND_DIR = os.path.dirname(CURRENT_DIR)
# Models are in backend/models/trained_models/
DEFAULT_MODELS_DIR = os.path.join(BACKEND_DIR, 'models', 'trained_models')

print(f"📂 Script location: {CURRENT_DIR}")
print(f"📂 Backend directory: {BACKEND_DIR}")
print(f"📂 Models directory: {DEFAULT_MODELS_DIR}")

# ============================================================================
# DISEASE PREDICTOR (Uses REAL trained models)
# ============================================================================

class AIEnabledPredictor:
    """
    Complete prediction system with AI integration
    - AI extracts parameters
    - Models make predictions  
    - AI generates summary
    """
    
    def __init__(self, models_dir=None):
        """Initialize with trained models"""
        # Use default path if not specified
        if models_dir is None:
            self.models_dir = DEFAULT_MODELS_DIR
        else:
            self.models_dir = models_dir
        
        self.models = {}
        self.metadata = {}
        self.load_models()
    
    def load_models(self):
        """Load all trained models"""
        metadata_path = os.path.join(self.models_dir, 'model_metadata.json')
        
        print(f"\n🔍 Looking for models at: {self.models_dir}")
        print(f"🔍 Looking for metadata at: {metadata_path}")
        
        if not os.path.exists(self.models_dir):
            print(f"❌ Models directory not found: {self.models_dir}")
            print(f"   Please check if the path is correct")
            return
        
        if not os.path.exists(metadata_path):
            print(f"❌ Metadata not found: {metadata_path}")
            print("   Please train models first: python backend/models/train_models.py")
            return
        
        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        print(f"✅ Loaded metadata for {len(self.metadata)} diseases")
        
        # Load models
        for disease in self.metadata.keys():
            model_path = os.path.join(self.models_dir, f'{disease}_model.pkl')
            
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    self.models[disease] = pickle.load(f)
                print(f"✅ Loaded {disease} model")
            else:
                print(f"❌ Model not found: {model_path}")
    
    def can_predict_disease(self, disease: str, extracted_params: Dict[str, float]) -> bool:
        """
        Check if we have enough parameters to predict this disease
        """
        if disease not in self.metadata:
            return False
        
        required_features = self.metadata[disease]['feature_names']
        
        # Count how many required features we have
        available = sum(1 for feat in required_features if feat in extracted_params)
        
        # Need at least 50% of features
        return available >= len(required_features) * 0.5
    
    def predict_disease(self, disease: str, extracted_params: Dict[str, float]) -> Dict:
        """
        Predict specific disease using REAL model
        
        Args:
            disease: Disease name
            extracted_params: Parameters extracted from report
        
        Returns:
            Prediction results from ACTUAL MODEL
        """
        if disease not in self.models:
            return {
                'disease': disease,
                'status': 'error',
                'message': 'Model not loaded'
            }
        
        model = self.models[disease]
        required_features = self.metadata[disease]['feature_names']
        
        # Prepare input data
        input_data = {}
        missing_count = 0
        
        for feature in required_features:
            if feature in extracted_params:
                input_data[feature] = extracted_params[feature]
            else:
                # Use default value for missing features
                input_data[feature] = self._get_default_value(feature)
                missing_count += 1
        
        # Create DataFrame with exact feature order
        X = pd.DataFrame([input_data], columns=required_features)
        
        # Make REAL prediction using ACTUAL model
        try:
            prediction = int(model.predict(X)[0])
            
            # Get confidence if available
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X)[0]
                confidence = float(proba[prediction])
            else:
                confidence = 0.5
            
            # Interpret result
            interpretation = self._interpret_prediction(disease, prediction)
            
            return {
                'disease': disease,
                'prediction': prediction,
                'confidence': confidence,
                'interpretation': interpretation,
                'status': 'success',
                'features_used': len(required_features),
                'features_extracted': len(required_features) - missing_count,
                'missing_features': missing_count
            }
        
        except Exception as e:
            return {
                'disease': disease,
                'status': 'error',
                'message': str(e)
            }
    
    def predict_all_applicable(self, extracted_params: Dict[str, float]) -> List[Dict]:
        """
        Predict all diseases for which we have sufficient parameters
        
        Args:
            extracted_params: Parameters extracted from report
        
        Returns:
            List of predictions from REAL models
        """
        predictions = []
        
        print(f"\n🔍 Checking which diseases can be predicted...")
        
        for disease in self.models.keys():
            if self.can_predict_disease(disease, extracted_params):
                print(f"   → {disease}: Sufficient parameters")
                pred = self.predict_disease(disease, extracted_params)
                predictions.append(pred)
            else:
                print(f"   ✗ {disease}: Insufficient parameters")
        
        return predictions
    
    def _get_default_value(self, feature: str) -> float:
        """Get normal/default value for missing feature"""
        defaults = {
            'Fasting_Glucose_mg_dL': 90.0,
            'Random_Glucose_mg_dL': 110.0,
            'Postprandial_Glucose_mg_dL': 120.0,
            'HbA1c_percent': 5.0,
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
    
    def _interpret_prediction(self, disease: str, prediction: int) -> str:
        """Interpret model prediction"""
        interpretations = {
            'Diabetes': {0: 'Normal - No Diabetes', 1: 'Prediabetic', 2: 'Diabetic'},
            'Dengue': {0: 'Negative', 1: 'Positive'},
            'Malaria': {0: 'Negative', 1: 'Positive'},
            'Anemia': {0: 'Normal', 1: 'Anemic'},
            'Infection': {0: 'No Infection', 1: 'Bacterial Infection Detected'},
            'Typhoid': {0: 'Negative', 1: 'Positive'}
        }
        return interpretations.get(disease, {}).get(prediction, f'Class {prediction}')

# ============================================================================
# COMPLETE ANALYSIS PIPELINE
# ============================================================================

def analyze_medical_report_complete(
    ocr_text: str,
    predictor: AIEnabledPredictor,
    patient_name: str = "Patient",
    use_ai: bool = True
) -> Dict:
    """
    COMPLETE AI-POWERED ANALYSIS PIPELINE
    
    Steps:
    1. AI extracts parameters from text
    2. Models predict diseases (REAL predictions)
    3. AI generates summary
    
    NO HARDCODING - Everything is model/AI based
    
    Args:
        ocr_text: Text extracted from medical report
        predictor: AIEnabledPredictor with loaded models
        patient_name: Patient name
        use_ai: Whether to use Gemini AI
    
    Returns:
        Complete analysis with predictions and AI summary
    """
    
    print("\n" + "=" * 70)
    print("COMPLETE AI-POWERED MEDICAL ANALYSIS")
    print("=" * 70)
    
    # STEP 1: Extract parameters using AI
    print("\n📋 STEP 1: Extracting parameters with AI...")
    extraction_report = get_extraction_report(ocr_text, use_ai=use_ai)
    
    extracted_params = extraction_report['extracted_parameters']
    
    if not extracted_params:
        return {
            'status': 'error',
            'message': 'Could not extract any medical parameters from the report'
        }
    
    print(f"✅ Extracted {len(extracted_params)} parameters")
    for param, value in list(extracted_params.items())[:5]:
        print(f"   → {param}: {value}")
    if len(extracted_params) > 5:
        print(f"   ... and {len(extracted_params)-5} more")
    
    # STEP 2: Make predictions using REAL models
    print("\n🤖 STEP 2: Making predictions with trained ML models...")
    
    if not predictor.models:
        return {
            'status': 'error',
            'message': 'No ML models loaded. Please train models first.'
        }
    
    predictions = predictor.predict_all_applicable(extracted_params)
    
    if not predictions:
        return {
            'status': 'warning',
            'message': 'Insufficient parameters for disease prediction',
            'extracted_parameters': extracted_params
        }
    
    print(f"✅ Generated {len(predictions)} predictions from models:")
    for pred in predictions:
        if pred['status'] == 'success':
            status_icon = "🟢" if pred['prediction'] == 0 else "🔴"
            print(f"   {status_icon} {pred['disease']}: {pred['interpretation']} ({pred['confidence']*100:.1f}%)")
    
    # STEP 3: Generate AI summary
    print("\n📝 STEP 3: Generating AI summary with Gemini...")
    
    ai_summary = generate_medical_summary(
        extracted_params,
        predictions,
        patient_name
    )
    
    print(f"✅ Summary generated by {ai_summary.get('generated_by', 'AI')}")
    
    # Compile complete results
    return {
        'status': 'success',
        'patient_name': patient_name,
        'extracted_parameters': extracted_params,
        'num_parameters': len(extracted_params),
        'predictions': predictions,
        'num_predictions': len(predictions),
        'ai_summary': ai_summary,
        'text_summary': format_summary_for_display(ai_summary)
    }

