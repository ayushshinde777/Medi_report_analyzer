"""
backend/prediction/ai_parameter_extractor.py
============================================
FIXED - Enhanced Parameter Extraction with Better Pattern Matching
"""

import re
import json
from typing import Dict, Optional, List
import google.generativeai as genai

# ============================================================================
# GEMINI AI CONFIGURATION
# ============================================================================

GOOGLE_API_KEY = "AIzaSyDXDwdr4Tg6O8bvv96DR1L3utcjWMjCq6g"

try:
    genai.configure(api_key=GOOGLE_API_KEY)
    GEMINI_MODEL = genai.GenerativeModel(
        "gemini-1.5-flash",
        generation_config={
            "temperature": 0.1,
            "top_p": 1,
            "top_k": 1,
        }
    )
    GEMINI_AVAILABLE = True
    print("✅ Gemini AI initialized successfully")
except Exception as e:
    GEMINI_AVAILABLE = False
    print(f"⚠️  Gemini AI not available: {e}")

# ============================================================================
# ENHANCED REGEX PATTERNS - FIXED FOR YOUR REPORT FORMAT
# ============================================================================

EXTRACTION_PATTERNS = {
    # Glucose parameters
    'Fasting_Glucose_mg_dL': [
        r'fasting\s*glucose[:\s]*(\d+\.?\d*)',
        r'fbs[:\s]*(\d+\.?\d*)',
        r'glucose\s*fasting[:\s]*(\d+\.?\d*)',
    ],
    'Random_Glucose_mg_dL': [
        r'random\s*glucose[:\s]*(\d+\.?\d*)',
        r'rbs[:\s]*(\d+\.?\d*)',
    ],
    'Postprandial_Glucose_mg_dL': [
        r'postprandial\s*glucose[:\s]*(\d+\.?\d*)',
        r'pp\s*glucose[:\s]*(\d+\.?\d*)',
        r'ppbs[:\s]*(\d+\.?\d*)',
    ],
    'HbA1c_percent': [
        r'hba1c[:\s]*(\d+\.?\d*)',
        r'glycated\s*hemoglobin[:\s]*(\d+\.?\d*)',
    ],
    
    # Blood count parameters - ENHANCED PATTERNS
    'Hemoglobin_g_dL': [
        r'hemoglobin[^\d]*(\d+\.?\d*)\s*g',
        r'hb[^\d]*(\d+\.?\d*)\s*g',
        r'HEMOGLOBIN\s*(\d+\.?\d*)',
    ],
    'Hematocrit_percent': [
        r'hematocrit[^\d]*(\d+\.?\d*)\s*%',
        r'pcv[^\d]*(\d+\.?\d*)\s*%',
        r'HEMATOCRIT[^\d]*(\d+\.?\d*)',
    ],
    'RBC_Count_million_per_uL': [
        r'total\s*rbc[^\d]*(\d+\.?\d*)\s*x',
        r'red\s*blood\s*cell[^\d]*(\d+\.?\d*)',
        r'TOTAL\s*RBC[^\d]*(\d+\.?\d*)',
        r'RBC[^\d]*(\d+\.?\d*)\s*X10',
    ],
    'WBC_Count_per_uL': [
        r'total\s*leucocyte[^\d]*(\d+\.?\d*)\s*x',
        r'wbc[^\d]*(\d+\.?\d*)\s*x',
        r'TOTAL\s*LEUCOCYTES[^\d]*(\d+\.?\d*)',
        r'WBC[^\d]*(\d+\.?\d*)\s*X10',
    ],
    'Platelet_Count_per_uL': [
        r'platelet[^\d]*(\d+\.?\d*)\s*x',
        r'PLATELET[^\d]*(\d+\.?\d*)\s*X10',
        r'platelets[^\d]*(\d+\.?\d*)',
    ],
    
    # RBC indices - ENHANCED PATTERNS
    'MCV_fL': [
        r'mean\s*corpuscular\s*volume[^\d]*(\d+\.?\d*)\s*fl',
        r'mcv[^\d]*(\d+\.?\d*)\s*fl',
        r'MCV[^\d]*(\d+\.?\d*)',
    ],
    'MCH_pg': [
        r'mean\s*corpuscular\s*hemoglobin[^\d]*(\d+\.?\d*)\s*p',
        r'mch[^\d]*(\d+\.?\d*)\s*p',
        r'MCH[^\d]*(\d+\.?\d*)',
    ],
    'MCHC_g_dL': [
        r'mean\s*corp\.?hemo\.?conc\.?[^\d]*(\d+\.?\d*)\s*g',
        r'mchc[^\d]*(\d+\.?\d*)\s*g',
        r'MCHC[^\d]*(\d+\.?\d*)',
    ],
    'RDW_percent': [
        r'red\s*cell\s*distribution\s*width[^\d]*(\d+\.?\d*)\s*%',
        r'rdw[^\d]*(\d+\.?\d*)\s*%',
        r'RDW[^\d]*(\d+\.?\d*)',
    ],
    
    # Differential count - ENHANCED PATTERNS
    'Neutrophils_percent': [
        r'neutrophils[^\d]*(\d+\.?\d*)\s*%',
        r'NEUTROPHILS[^\d]*(\d+\.?\d*)',
    ],
    'Lymphocytes_percent': [
        r'lymphocyte[^\d]*(\d+\.?\d*)\s*%',
        r'LYMPHOCYTE[^\d]*(\d+\.?\d*)',
    ],
    'Monocytes_percent': [
        r'monocytes[^\d]*(\d+\.?\d*)\s*%',
        r'MONOCYTES[^\d]*(\d+\.?\d*)',
    ],
    'Eosinophils_percent': [
        r'eosinophils[^\d]*(\d+\.?\d*)\s*%',
        r'EOSINOPHILS[^\d]*(\d+\.?\d*)',
    ],
}

# ============================================================================
# IMPROVED REGEX EXTRACTION
# ============================================================================

def extract_value_regex(text: str, patterns: List[str]) -> Optional[float]:
    """Extract value using regex patterns with improved matching"""
    text_lower = text.lower()
    
    for pattern in patterns:
        # Try case-insensitive search first
        matches = re.findall(pattern, text_lower, re.IGNORECASE)
        if matches:
            try:
                value = float(matches[0])
                return value
            except (ValueError, IndexError):
                continue
        
        # Also try with original case for exact matches
        matches = re.findall(pattern, text)
        if matches:
            try:
                value = float(matches[0])
                return value
            except (ValueError, IndexError):
                continue
    
    return None

def extract_parameters_regex(text: str) -> Dict[str, float]:
    """Extract parameters using regex patterns with proper unit conversion"""
    extracted = {}
    
    for param_name, patterns in EXTRACTION_PATTERNS.items():
        value = extract_value_regex(text, patterns)
        if value is not None:
            # Apply proper unit conversions
            if 'WBC_Count' in param_name:
                # Convert from X10⁹/L to per_uL (multiply by 1000)
                if value < 100:  # Likely in X10⁹/L format
                    value = value * 1000
            elif 'Platelet_Count' in param_name:
                # Convert from X10⁹/L to per_uL (multiply by 1000)
                if value < 1000:  # Likely in X10⁹/L format
                    value = value * 1000
            elif 'RBC_Count' in param_name:
                # RBC is already in correct units (X10⁶/µL)
                pass
            
            extracted[param_name] = value
    
    return extracted

# ============================================================================
# ENHANCED GEMINI AI EXTRACTION
# ============================================================================

def extract_parameters_gemini(text: str) -> Dict[str, float]:
    """
    Enhanced Gemini AI extraction with better unit handling
    """
    if not GEMINI_AVAILABLE:
        return {}
    
    prompt = f"""
You are a medical data extraction AI. Extract ALL medical test parameters and their numeric values from this lab report.

CRITICAL UNIT CONVERSIONS:
- WBC Count: If value is in X10⁹/L, multiply by 1000 to get per_uL
- Platelet Count: If value is in X10⁹/L, multiply by 1000 to get per_uL  
- RBC Count: Keep as is in X10⁶/µL

EXTRACT THESE PARAMETERS with EXACT names:
- Fasting_Glucose_mg_dL
- Random_Glucose_mg_dL  
- Postprandial_Glucose_mg_dL
- HbA1c_percent
- Hemoglobin_g_dL
- Hematocrit_percent
- RBC_Count_million_per_uL
- WBC_Count_per_uL
- Platelet_Count_per_uL
- MCV_fL
- MCH_pg
- MCHC_g_dL
- RDW_percent
- Neutrophils_percent
- Lymphocytes_percent
- Monocytes_percent
- Eosinophils_percent

APPLY UNIT CONVERSIONS:
WBC: if value < 100 → multiply by 1000
Platelet: if value < 1000 → multiply by 1000

TEXT TO ANALYZE:
{text}

Return ONLY valid JSON with numbers, no explanations:
{{"Hemoglobin_g_dL": 13.5, "WBC_Count_per_uL": 7500, ...}}
"""
    
    try:
        response = GEMINI_MODEL.generate_content(prompt)
        response_text = response.text.strip()
        
        # Clean response
        if '```' in response_text:
            response_text = response_text.split('```')[1]
            if response_text.startswith('json'):
                response_text = response_text[4:]
        
        # Parse JSON
        extracted = json.loads(response_text)
        
        if isinstance(extracted, dict):
            # Validate and convert values
            validated = {}
            for key, value in extracted.items():
                try:
                    validated[key] = float(value)
                except (ValueError, TypeError):
                    continue
            
            print(f"🤖 Gemini extracted: {len(validated)} parameters")
            return validated
        
        return {}
    
    except Exception as e:
        print(f"⚠️  Gemini extraction error: {e}")
        return {}

# ============================================================================
# COMBINED EXTRACTION (REGEX + AI) - IMPROVED
# ============================================================================

def extract_parameters_from_text(text: str, use_ai: bool = True) -> Dict[str, float]:
    """
    Enhanced parameter extraction with better unit handling
    """
    print("\n🔍 Extracting parameters from text...")
    
    # Step 1: Regex extraction
    regex_params = extract_parameters_regex(text)
    print(f"   Regex: Found {len(regex_params)} parameters")
    
    # Step 2: AI extraction for better accuracy
    ai_params = {}
    if use_ai and GEMINI_AVAILABLE:
        print("   🤖 Using Gemini AI for enhanced extraction...")
        ai_params = extract_parameters_gemini(text)
        print(f"   AI: Found {len(ai_params)} parameters")
    
    # Step 3: Merge results (AI takes priority for conflicts)
    merged = {**regex_params, **ai_params}  # AI overwrites regex conflicts
    
    # Final unit validation
    merged = validate_units(merged)
    
    print(f"✅ Total extracted: {len(merged)} parameters")
    
    return merged

def validate_units(parameters: Dict[str, float]) -> Dict[str, float]:
    """Validate and correct units"""
    validated = parameters.copy()
    
    # WBC validation
    if 'WBC_Count_per_uL' in validated:
        wbc = validated['WBC_Count_per_uL']
        if wbc < 1000:  # Too low for per_uL, probably in X10⁹/L
            validated['WBC_Count_per_uL'] = wbc * 1000
    
    # Platelet validation  
    if 'Platelet_Count_per_uL' in validated:
        platelet = validated['Platelet_Count_per_uL']
        if platelet < 10000:  # Too low for per_uL, probably in X10⁹/L
            validated['Platelet_Count_per_uL'] = platelet * 1000
    
    return validated

# ============================================================================
# VALIDATION
# ============================================================================

def validate_parameter(param_name: str, value: float) -> bool:
    """Validate if parameter value is medically plausible"""
    
    valid_ranges = {
        'Fasting_Glucose_mg_dL': (50, 500),
        'Random_Glucose_mg_dL': (50, 600),
        'Postprandial_Glucose_mg_dL': (50, 550),
        'HbA1c_percent': (3.0, 20.0),
        'Hemoglobin_g_dL': (5, 25),
        'Hematocrit_percent': (15, 60),
        'RBC_Count_million_per_uL': (1.0, 8.0),
        'WBC_Count_per_uL': (1000, 50000),
        'Platelet_Count_per_uL': (10000, 1000000),
        'MCV_fL': (50, 130),
        'MCH_pg': (15, 40),
        'MCHC_g_dL': (20, 38),
        'RDW_percent': (10, 25),
        'Neutrophils_percent': (10, 95),
        'Lymphocytes_percent': (5, 80),
        'Monocytes_percent': (0, 15),
        'Eosinophils_percent': (0, 10),
    }
    
    if param_name in valid_ranges:
        min_val, max_val = valid_ranges[param_name]
        return min_val <= value <= max_val
    
    return True

def get_extraction_report(text: str, use_ai: bool = True) -> Dict:
    """
    Get detailed extraction report with validation
    """
    extracted = extract_parameters_from_text(text, use_ai)
    
    # Validate parameters
    validated = {}
    invalid = {}
    
    for param, value in extracted.items():
        if validate_parameter(param, value):
            validated[param] = value
        else:
            invalid[param] = value
    
    return {
        'extracted_parameters': validated,
        'invalid_parameters': invalid,
        'num_parameters': len(validated),
        'parameter_names': list(validated.keys())
    }