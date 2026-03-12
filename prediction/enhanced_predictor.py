"""
backend/prediction/enhanced_predictor.py
========================================
COMPLETE ENHANCED PREDICTOR WITH FIXED INFECTION DETECTION
"""

import pandas as pd
import numpy as np
import pickle
import json
import os
from typing import Dict, List, Optional

# Import the enhanced parameter extractor
from ai_parameter_extractor import extract_parameters_from_text, get_extraction_report
from ai_summary_generator import generate_medical_summary, format_summary_for_display

class EnhancedPredictor:
    """
    Improved enhanced predictor with better confidence calculation and medical rules
    """
    
    def __init__(self, models_dir='backend/models/trained_models'):
        self.models_dir = models_dir
        self.models = {}
        self.metadata = {}
        self.load_models()
    
    def load_models(self):
        """Load models and metadata"""
        metadata_path = os.path.join(self.models_dir, 'model_metadata.json')
        
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            print(f"✅ Loaded metadata for {len(self.metadata)} diseases")
        else:
            print(f"❌ Metadata not found: {metadata_path}")
            return
        
        # Load models
        for disease in self.metadata.keys():
            model_path = os.path.join(self.models_dir, f'{disease}_model.pkl')
            if os.path.exists(model_path):
                with open(model_path, 'rb') as f:
                    self.models[disease] = pickle.load(f)
                print(f"✅ Loaded {disease} model")
    
    def calculate_medical_confidence(self, disease: str, parameters: Dict[str, float], prediction: int) -> float:
        """
        Calculate confidence based on medical parameters and rules
        """
        if disease == 'Malaria':
            platelet = parameters.get('Platelet_Count_per_uL', 250000)
            hemoglobin = parameters.get('Hemoglobin_g_dL', 14.0)
            wbc = parameters.get('WBC_Count_per_uL', 7000)
            
            if prediction == 1:  # Positive for malaria
                confidence = 0.7  # Base confidence
                if platelet < 100000:
                    confidence += 0.15
                if hemoglobin < 11:
                    confidence += 0.10
                if wbc < 5000:
                    confidence += 0.05
                return min(confidence, 0.95)
            else:  # Negative for malaria
                confidence = 0.8  # Base confidence
                if platelet > 150000:
                    confidence += 0.10
                if hemoglobin > 12:
                    confidence += 0.10
                return min(confidence, 0.95)
                
        elif disease == 'Dengue':
            platelet = parameters.get('Platelet_Count_per_uL', 250000)
            wbc = parameters.get('WBC_Count_per_uL', 7000)
            
            if prediction == 1:  # Positive for dengue
                confidence = 0.6
                if platelet < 50000:
                    confidence += 0.25
                if wbc < 4000:
                    confidence += 0.15
                return min(confidence, 0.95)
            else:
                return 0.8
                
        elif disease == 'Anemia':
            hemoglobin = parameters.get('Hemoglobin_g_dL', 14.0)
            hematocrit = parameters.get('Hematocrit_percent', 42.0)
            
            if prediction == 1:  # Anemic
                confidence = 0.7
                if hemoglobin < 10:
                    confidence += 0.20
                if hematocrit < 30:
                    confidence += 0.10
                return min(confidence, 0.95)
            else:
                confidence = 0.8
                if hemoglobin > 12:
                    confidence += 0.10
                return min(confidence, 0.95)
                
        elif disease == 'Infection':
            wbc = parameters.get('WBC_Count_per_uL', 7000)
            neutrophils = parameters.get('Neutrophils_percent', 60.0)
            lymphocytes = parameters.get('Lymphocytes_percent', 30.0)
            
            if prediction == 1:  # Positive for infection
                # STRICTER CONFIDENCE CALCULATION FOR INFECTION
                confidence = 0.5  # Base confidence lower
                
                if wbc > 12000:
                    confidence += 0.25
                elif wbc > 11000:
                    confidence += 0.20
                elif wbc > 10000:
                    confidence += 0.15
                elif wbc > 9000:
                    confidence += 0.10
                else:
                    confidence -= 0.10  # Penalize for normal WBC
                
                if neutrophils > 80:
                    confidence += 0.20
                elif neutrophils > 75:
                    confidence += 0.15
                elif neutrophils > 70:
                    confidence += 0.10
                else:
                    confidence -= 0.10  # Penalize for normal neutrophils
                    
                # Check for viral pattern
                if wbc < 5000 and lymphocytes > 45:
                    confidence += 0.15
                    
                return min(max(confidence, 0.3), 0.95)  # Keep within bounds
                
            else:  # Negative for infection
                confidence = 0.8  # Base confidence for negative
                
                # Higher confidence if parameters are clearly normal
                if 4000 <= wbc <= 10000 and 40 <= neutrophils <= 75:
                    confidence += 0.15
                if wbc < 4000:  # Low WBC - definitely not bacterial infection
                    confidence += 0.10
                    
                return min(confidence, 0.95)
                
        # Default confidence
        return 0.7 if prediction == 1 else 0.8
    
    def apply_medical_rules(self, disease: str, parameters: Dict[str, float], model_prediction: int, model_confidence: float) -> tuple:
        """
        Apply medical rules to validate/correct model predictions with better confidence
        """
        original_prediction = model_prediction
        final_prediction = model_prediction
        rule_applied = False
        rule_confidence = model_confidence

        if disease == 'Malaria':
            platelet = parameters.get('Platelet_Count_per_uL', 250000)
            hemoglobin = parameters.get('Hemoglobin_g_dL', 14.0)
            wbc = parameters.get('WBC_Count_per_uL', 7000)
            
            print(f"   🩸 Malaria analysis - Platelets: {platelet}, Hb: {hemoglobin}, WBC: {wbc}")
            
            # Strong malaria indicators
            strong_malaria = platelet < 80000 and hemoglobin < 11
            moderate_malaria = platelet < 120000 and hemoglobin < 12
            unlikely_malaria = platelet > 180000 and hemoglobin > 13
            
            if strong_malaria and model_prediction == 0:
                print("   ✅ Medical rule: Override to POSITIVE (strong malaria indicators)")
                final_prediction = 1
                rule_applied = True
                rule_confidence = 0.85
            elif moderate_malaria and model_prediction == 0:
                print("   ⚠️ Medical rule: Override to POSITIVE (moderate malaria indicators)")
                final_prediction = 1
                rule_applied = True
                rule_confidence = 0.75
            elif unlikely_malaria and model_prediction == 1:
                print("   ✅ Medical rule: Override to NEGATIVE (unlikely malaria)")
                final_prediction = 0
                rule_applied = True
                rule_confidence = 0.80
                
        elif disease == 'Dengue':
            platelet = parameters.get('Platelet_Count_per_uL', 250000)
            wbc = parameters.get('WBC_Count_per_uL', 7000)
            
            print(f"   🦟 Dengue analysis - Platelets: {platelet}, WBC: {wbc}")
            
            strong_dengue = platelet < 50000 and wbc < 4000
            unlikely_dengue = platelet > 150000
            
            if strong_dengue and model_prediction == 0:
                print("   ✅ Medical rule: Override to POSITIVE (strong dengue indicators)")
                final_prediction = 1
                rule_applied = True
                rule_confidence = 0.80
            elif unlikely_dengue and model_prediction == 1:
                print("   ✅ Medical rule: Override to NEGATIVE (unlikely dengue)")
                final_prediction = 0
                rule_applied = True
                rule_confidence = 0.75
                
        elif disease == 'Anemia':
            hemoglobin = parameters.get('Hemoglobin_g_dL', 14.0)
            hematocrit = parameters.get('Hematocrit_percent', 42.0)
            
            print(f"   🩺 Anemia analysis - Hb: {hemoglobin}, HCT: {hematocrit}")
            
            definite_anemia = hemoglobin < 10
            likely_anemia = hemoglobin < 12
            unlikely_anemia = hemoglobin > 13.5
            
            if definite_anemia and model_prediction == 0:
                print("   ✅ Medical rule: Override to POSITIVE (definite anemia)")
                final_prediction = 1
                rule_applied = True
                rule_confidence = 0.90
            elif likely_anemia and model_prediction == 0:
                print("   ⚠️ Medical rule: Override to POSITIVE (likely anemia)")
                final_prediction = 1
                rule_applied = True
                rule_confidence = 0.75
            elif unlikely_anemia and model_prediction == 1:
                print("   ✅ Medical rule: Override to NEGATIVE (unlikely anemia)")
                final_prediction = 0
                rule_applied = True
                rule_confidence = 0.80
                
        elif disease == 'Infection':
            wbc = parameters.get('WBC_Count_per_uL', 7000)
            neutrophils = parameters.get('Neutrophils_percent', 60.0)
            lymphocytes = parameters.get('Lymphocytes_percent', 30.0)
            monocytes = parameters.get('Monocytes_percent', 6.0)
            
            print(f"   🦠 Infection analysis - WBC: {wbc}, Neutrophils: {neutrophils}%, Lymphocytes: {lymphocytes}%")
            
            # STRICTER INFECTION CRITERIA TO REDUCE FALSE POSITIVES
            definite_infection = wbc > 12000 and neutrophils > 80
            strong_infection = wbc > 11000 and neutrophils > 75
            moderate_infection = wbc > 10000 and neutrophils > 70
            possible_infection = wbc > 9000 and neutrophils > 75
            
            # Viral infection pattern (low WBC + high lymphocytes)
            viral_pattern = wbc < 5000 and lymphocytes > 45
            
            # Healthy/normal pattern (everything normal)
            healthy_pattern = (4000 <= wbc <= 10000) and (40 <= neutrophils <= 75) and (20 <= lymphocytes <= 40)
            
            if definite_infection:
                if model_prediction == 0:
                    print("   ✅ Medical rule: Override to POSITIVE (definite bacterial infection)")
                    final_prediction = 1
                    rule_applied = True
                    rule_confidence = 0.90
                else:
                    # Model was correct, boost confidence
                    rule_confidence = 0.85
                    
            elif strong_infection:
                if model_prediction == 0:
                    print("   ✅ Medical rule: Override to POSITIVE (strong bacterial infection)")
                    final_prediction = 1
                    rule_applied = True
                    rule_confidence = 0.80
                else:
                    rule_confidence = 0.75
                    
            elif moderate_infection:
                if model_prediction == 0:
                    print("   ⚠️ Medical rule: Override to POSITIVE (moderate infection signs)")
                    final_prediction = 1
                    rule_applied = True
                    rule_confidence = 0.70
                else:
                    rule_confidence = 0.65
                    
            elif possible_infection and model_prediction == 1:
                # Keep positive but with lower confidence
                rule_confidence = 0.60
                
            elif viral_pattern:
                if model_prediction == 0:
                    print("   🦠 Medical rule: Override to POSITIVE (viral infection pattern)")
                    final_prediction = 1
                    rule_applied = True
                    rule_confidence = 0.70
                else:
                    rule_confidence = 0.65
                    
            elif healthy_pattern and model_prediction == 1:
                print("   ✅ Medical rule: Override to NEGATIVE (healthy blood parameters)")
                final_prediction = 0
                rule_applied = True
                rule_confidence = 0.85
                
            elif wbc < 4000 and model_prediction == 1:
                print("   ✅ Medical rule: Override to NEGATIVE (low WBC - unlikely bacterial infection)")
                final_prediction = 0
                rule_applied = True
                rule_confidence = 0.80

        # If no rule applied, use medical confidence calculation
        if not rule_applied:
            rule_confidence = self.calculate_medical_confidence(disease, parameters, final_prediction)
        
        return final_prediction, rule_confidence, rule_applied, original_prediction
    
    def predict_disease(self, disease: str, parameters: Dict[str, float]) -> Dict:
        """
        Enhanced prediction with proper confidence calculation
        """
        if disease not in self.models:
            return {
                'disease': disease,
                'status': 'error',
                'message': f'Model not loaded for {disease}'
            }
        
        model = self.models[disease]
        required_features = self.metadata[disease]['feature_names']
        
        # Prepare input data
        input_data = {}
        missing_features = []
        for feature in required_features:
            if feature in parameters:
                input_data[feature] = parameters[feature]
            else:
                input_data[feature] = self._get_default_value(feature)
                missing_features.append(feature)
        
        # Create DataFrame
        X = pd.DataFrame([input_data], columns=required_features)
        
        try:
            # Get model prediction and confidence
            model_prediction = int(model.predict(X)[0])
            
            # Get model probability if available
            if hasattr(model, 'predict_proba'):
                model_proba = model.predict_proba(X)[0]
                model_confidence = float(model_proba[model_prediction])
            else:
                model_confidence = 0.5
            
            # Apply medical rules with confidence calculation
            final_prediction, final_confidence, rule_applied, original_prediction = self.apply_medical_rules(
                disease, parameters, model_prediction, model_confidence
            )
            
            interpretation = self._interpret_prediction(disease, final_prediction)
            
            return {
                'disease': disease,
                'prediction': final_prediction,
                'confidence': final_confidence,
                'interpretation': interpretation,
                'status': 'success',
                'features_used': len(required_features),
                'features_extracted': len(required_features) - len(missing_features),
                'missing_features': missing_features,
                'model_prediction': original_prediction,
                'model_confidence': model_confidence,
                'rule_applied': rule_applied,
                'final_confidence': final_confidence
            }
            
        except Exception as e:
            print(f"❌ Prediction error for {disease}: {str(e)}")
            return {
                'disease': disease,
                'status': 'error',
                'message': str(e)
            }
    
    def predict_all_diseases(self, parameters: Dict[str, float]) -> List[Dict]:
        """
        Predict all diseases with enhanced logic
        """
        results = []
        
        print(f"\n🔍 Checking which diseases can be predicted...")
        
        for disease in self.models.keys():
            # Check if we have minimum parameters for this disease
            if self._has_sufficient_parameters(disease, parameters):
                print(f"   → {disease}: Predicting...")
                result = self.predict_disease(disease, parameters)
                results.append(result)
            else:
                print(f"   ✗ {disease}: Insufficient parameters")
        
        return results
    
    def _has_sufficient_parameters(self, disease: str, parameters: Dict[str, float]) -> bool:
        """Check if we have enough parameters to make a reasonable prediction"""
        disease_requirements = {
            'Malaria': ['Hemoglobin_g_dL', 'Platelet_Count_per_uL'],
            'Dengue': ['Platelet_Count_per_uL', 'WBC_Count_per_uL'],
            'Anemia': ['Hemoglobin_g_dL', 'Hematocrit_percent'],
            'Infection': ['WBC_Count_per_uL', 'Neutrophils_percent'],
            'Typhoid': ['WBC_Count_per_uL'],
            'Diabetes': ['HbA1c_percent', 'Fasting_Glucose_mg_dL']
        }
        
        if disease in disease_requirements:
            required = disease_requirements[disease]
            available = sum(1 for param in required if param in parameters)
            return available >= max(1, len(required) // 2)
        
        return True
    
    def _get_default_value(self, feature: str) -> float:
        """Get default value for missing feature"""
        defaults = {
            'Fasting_Glucose_mg_dL': 90.0,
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
            'Infection': {0: 'No Infection', 1: 'Infection Detected'},
            'Typhoid': {0: 'Negative', 1: 'Positive'}
        }
        
        return interpretations.get(disease, {}).get(prediction, f'Class {prediction}')

# ============================================================================
# COMPLETE ANALYSIS FUNCTION
# ============================================================================

def analyze_medical_report_complete(
    ocr_text: str,
    predictor: EnhancedPredictor,
    patient_name: str = "Patient",
    use_ai: bool = True
) -> Dict:
    """
    COMPLETE AI-POWERED ANALYSIS PIPELINE
    """
    
    print("\n" + "=" * 70)
    print("ENHANCED AI-POWERED MEDICAL ANALYSIS")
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
    for param, value in list(extracted_params.items())[:8]:
        print(f"   → {param}: {value}")
    if len(extracted_params) > 8:
        print(f"   ... and {len(extracted_params)-8} more")
    
    # STEP 2: Make predictions using ENHANCED models
    print("\n🤖 STEP 2: Making predictions with enhanced ML models...")
    
    if not predictor.models:
        return {
            'status': 'error',
            'message': 'No ML models loaded. Please train models first.'
        }
    
    predictions = predictor.predict_all_diseases(extracted_params)
    
    if not predictions:
        return {
            'status': 'warning',
            'message': 'Insufficient parameters for disease prediction',
            'extracted_parameters': extracted_params
        }
    
    print(f"✅ Generated {len(predictions)} predictions:")
    for pred in predictions:
        if pred['status'] == 'success':
            status_icon = "🟢" if pred['prediction'] == 0 else "🔴"
            rule_info = " 📋" if pred.get('rule_applied', False) else ""
            confidence_percent = pred['confidence'] * 100
            print(f"   {status_icon} {pred['disease']}: {pred['interpretation']} ({confidence_percent:.1f}%){rule_info}")
    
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