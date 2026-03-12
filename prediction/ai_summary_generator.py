"""
backend/prediction/ai_summary_generator.py
===========================================
Generate medical summaries using Gemini AI
Takes model predictions and creates actionable reports
"""

import google.generativeai as genai
from typing import Dict, List
import json

# ============================================================================
# GEMINI CONFIGURATION
# ============================================================================

GOOGLE_API_KEY = "AIzaSyDXDwdr4Tg6O8bvv96DR1L3utcjWMjCq6g"

try:
    genai.configure(api_key=GOOGLE_API_KEY)
    SUMMARY_MODEL = genai.GenerativeModel(
        "gemini-1.5-flash",
        generation_config={
            "temperature": 0.7,  # Slightly higher for natural language
            "top_p": 0.9,
        }
    )
    GEMINI_AVAILABLE = True
    print("✅ Gemini AI Summary Generator initialized")
except Exception as e:
    GEMINI_AVAILABLE = False
    print(f"⚠️  Gemini AI not available: {e}")

# ============================================================================
# SUMMARY GENERATION
# ============================================================================

def generate_medical_summary(
    extracted_parameters: Dict[str, float],
    predictions: List[Dict],
    patient_name: str = "Patient"
) -> Dict:
    """
    Generate comprehensive medical summary using Gemini AI
    
    Args:
        extracted_parameters: Parameters extracted from report
        predictions: List of disease predictions from models
        patient_name: Patient name (optional)
    
    Returns:
        Dictionary with summary, recommendations, and alerts
    """
    
    if not GEMINI_AVAILABLE:
        return generate_fallback_summary(predictions)
    
    # Prepare data for Gemini
    predictions_text = "\n".join([
        f"- {pred['disease']}: {pred['interpretation']} (Confidence: {pred['confidence']*100:.1f}%)"
        for pred in predictions if pred['status'] == 'success'
    ])
    
    parameters_text = "\n".join([
        f"- {param}: {value}"
        for param, value in extracted_parameters.items()
    ])
    
    prompt = f"""
You are an experienced medical AI assistant analyzing lab test results. Generate a clear, professional medical summary.

PATIENT: {patient_name}

EXTRACTED LAB VALUES:
{parameters_text}

ML MODEL PREDICTIONS:
{predictions_text}

Generate a comprehensive medical report with these sections:

1. **OVERALL ASSESSMENT** (2-3 sentences)
   - Summary of findings
   - Key concerns if any

2. **DETAILED FINDINGS** (bullet points)
   - For each positive finding, explain:
     * What it means
     * Severity level
     * Related parameters

3. **RECOMMENDATIONS** (numbered list)
   - Immediate actions needed
   - Follow-up tests
   - Lifestyle modifications
   - When to consult a doctor

4. **IMPORTANT NOTES**
   - Limitations of ML predictions
   - When to seek emergency care
   - Disclaimer about AI analysis

IMPORTANT:
- Be clear and professional
- Avoid medical jargon where possible
- Include specific parameter values in explanations
- Be honest about uncertainties
- Add appropriate disclaimers
- Format output as JSON with sections

Return format:
{{
    "overall_assessment": "text here",
    "detailed_findings": ["finding 1", "finding 2", ...],
    "recommendations": ["recommendation 1", "recommendation 2", ...],
    "alerts": ["alert 1" if any urgent issues],
    "confidence_note": "text about AI confidence",
    "disclaimer": "standard medical disclaimer"
}}
"""
    
    try:
        print("🤖 Generating AI summary...")
        response = SUMMARY_MODEL.generate_content(prompt)
        response_text = response.text.strip()
        
        # Remove markdown if present
        if '```' in response_text:
            response_text = response_text.split('```')[1]
            if response_text.startswith('json'):
                response_text = response_text[4:]
        
        # Parse JSON
        summary = json.loads(response_text)
        
        # Add metadata
        summary['generated_by'] = 'Gemini AI'
        summary['num_predictions'] = len(predictions)
        summary['num_parameters'] = len(extracted_parameters)
        
        print("✅ AI summary generated successfully")
        return summary
    
    except Exception as e:
        print(f"⚠️  Gemini summary generation failed: {e}")
        return generate_fallback_summary(predictions)

def generate_fallback_summary(predictions: List[Dict]) -> Dict:
    """
    Generate basic summary without AI (fallback)
    """
    positive_findings = [
        pred for pred in predictions 
        if pred['status'] == 'success' and pred['prediction'] != 0
    ]
    
    if not positive_findings:
        overall = "All tested parameters appear to be within normal ranges based on ML model analysis."
        findings = ["No significant abnormalities detected in the analyzed parameters."]
        recommendations = [
            "Continue regular health checkups",
            "Maintain a healthy lifestyle",
            "Consult your doctor for personalized advice"
        ]
        alerts = []
    else:
        overall = f"ML models detected {len(positive_findings)} potential health concerns that require attention."
        
        findings = []
        recommendations = []
        alerts = []
        
        for pred in positive_findings:
            confidence_text = "high" if pred['confidence'] > 0.8 else "moderate"
            findings.append(
                f"{pred['disease']} - {pred['interpretation']} (confidence: {confidence_text})"
            )
            
            if pred['confidence'] > 0.8:
                alerts.append(f"High confidence detection of {pred['disease']} - consult a doctor soon")
            
            recommendations.append(f"Consult a doctor regarding {pred['disease']} findings")
    
    return {
        'overall_assessment': overall,
        'detailed_findings': findings,
        'recommendations': recommendations,
        'alerts': alerts,
        'confidence_note': "These predictions are based on machine learning models trained on medical data.",
        'disclaimer': "This is an AI analysis tool. Always consult qualified healthcare professionals for medical advice.",
        'generated_by': 'Fallback Generator',
        'num_predictions': len(predictions)
    }

def generate_concise_summary(predictions: List[Dict]) -> str:
    """
    Generate a brief one-paragraph summary
    """
    positive = [p for p in predictions if p['status'] == 'success' and p['prediction'] != 0]
    
    if not positive:
        return "Analysis shows all tested parameters are within expected ranges. No significant health concerns detected by the ML models."
    
    diseases = ", ".join([p['disease'] for p in positive])
    return f"ML analysis detected potential concerns for: {diseases}. Detailed review by a healthcare professional is recommended."

# ============================================================================
# FORMATTING HELPERS
# ============================================================================

def format_summary_for_display(summary: Dict) -> str:
    """Format summary as human-readable text"""
    
    output = []
    
    output.append("=" * 70)
    output.append("MEDICAL REPORT SUMMARY")
    output.append("=" * 70)
    
    output.append("\n📋 OVERALL ASSESSMENT:")
    output.append("-" * 70)
    output.append(summary['overall_assessment'])
    
    if summary['alerts']:
        output.append("\n⚠️  IMPORTANT ALERTS:")
        output.append("-" * 70)
        for alert in summary['alerts']:
            output.append(f"  🚨 {alert}")
    
    output.append("\n🔍 DETAILED FINDINGS:")
    output.append("-" * 70)
    for finding in summary['detailed_findings']:
        output.append(f"  • {finding}")
    
    output.append("\n💡 RECOMMENDATIONS:")
    output.append("-" * 70)
    for i, rec in enumerate(summary['recommendations'], 1):
        output.append(f"  {i}. {rec}")
    
    output.append("\n📌 IMPORTANT NOTES:")
    output.append("-" * 70)
    output.append(f"  • {summary['confidence_note']}")
    output.append(f"  • {summary['disclaimer']}")
    
    output.append("\n" + "=" * 70)
    output.append(f"Generated by: {summary.get('generated_by', 'AI System')}")
    output.append(f"Based on {summary.get('num_predictions', 0)} model predictions")
    output.append("=" * 70)
    
    return "\n".join(output)

