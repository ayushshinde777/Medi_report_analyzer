"""
backend/app.py
==============
UPDATED FLASK APP WITH ENHANCED PREDICTOR
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import sys
from werkzeug.utils import secure_filename

# ============================================================================
# PATH SETUP
# ============================================================================

# Get backend directory (where this app.py is located)
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)

# Add paths for imports
sys.path.insert(0, BACKEND_DIR)
sys.path.insert(0, os.path.join(BACKEND_DIR, 'prediction'))

print(f"📂 Backend directory: {BACKEND_DIR}")
print(f"📂 Project root: {PROJECT_ROOT}")

# Import modules
from ocr.text_extractor import extract_text
from prediction.enhanced_predictor import EnhancedPredictor, analyze_medical_report_complete

# ============================================================================
# APP CONFIGURATION
# ============================================================================

# Frontend paths
frontend_path = os.path.join(PROJECT_ROOT, 'frontend')
templates_path = os.path.join(frontend_path, 'templates')
static_path = os.path.join(frontend_path, 'static')

app = Flask(__name__,
            template_folder=templates_path,
            static_folder=static_path)
CORS(app)

# Config
UPLOAD_FOLDER = os.path.join(BACKEND_DIR, 'uploads')
ALLOWED_EXTENSIONS = {'pdf', 'png', 'jpg', 'jpeg', 'tiff', 'bmp'}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ============================================================================
# INITIALIZE ENHANCED PREDICTOR
# ============================================================================

print("=" * 70)
print("🏥 ENHANCED AI-POWERED MEDICAL DISEASE DETECTION API")
print("=" * 70)

# Models directory
models_dir = os.path.join(BACKEND_DIR, 'models', 'trained_models')
print(f"📂 Looking for models at: {models_dir}")

predictor = EnhancedPredictor(models_dir=models_dir)

if predictor.models:
    print(f"✅ Models loaded: {len(predictor.models)}")
    for disease in predictor.models.keys():
        print(f"   → {disease}")
else:
    print("❌ WARNING: No models loaded!")
    print(f"   Expected models at: {models_dir}")
    print("   Action: python backend/models/train_models.py")

print("🚀 Flask server ready...")
print("=" * 70)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    """Serve index.html"""
    try:
        index_path = os.path.join(templates_path, 'index.html')
        if os.path.exists(index_path):
            return send_from_directory(templates_path, 'index.html')
        else:
            return jsonify({
                'error': 'index.html not found',
                'expected_path': index_path,
                'suggestion': 'Create frontend/templates/index.html'
            }), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'ok',
        'models_loaded': len(predictor.models),
        'diseases': list(predictor.models.keys()),
        'ai_enabled': True,
        'enhanced_predictor': True,
        'paths': {
            'backend': BACKEND_DIR,
            'models': models_dir,
            'uploads': UPLOAD_FOLDER,
            'frontend': frontend_path
        }
    })

@app.route('/api/analyze', methods=['POST'])
def analyze_report():
    """
    COMPLETE AI-POWERED ANALYSIS - FILE UPLOAD
    """
    
    # Check if models loaded
    if not predictor.models:
        return jsonify({
            'status': 'error',
            'message': 'Models not loaded. Train models first.',
            'solution': 'Run: python backend/models/train_models.py',
            'models_dir': models_dir
        }), 500
    
    # Validate file upload
    if 'file' not in request.files:
        return jsonify({'status': 'error', 'message': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'status': 'error', 'message': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({
            'status': 'error',
            'message': f'Invalid file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}'
        }), 400
    
    filepath = None
    
    try:
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        print(f"\n{'=' * 70}")
        print(f"📄 Processing: {filename}")
        print(f"{'=' * 70}")
        
        # STEP 1: OCR Extraction
        print("🔍 Step 1: Extracting text with Tesseract OCR...")
        ocr_text = extract_text(filepath, preprocess=True, save_output=False)
        
        if not ocr_text:
            return jsonify({
                'status': 'error',
                'message': 'Failed to extract text from report'
            }), 500
        
        print(f"✅ Extracted {len(ocr_text)} characters")
        
        # Get patient name from form if provided
        patient_name = request.form.get('patient_name', 'Patient')
        
        # STEP 2-4: Complete AI-Powered Analysis
        print("🤖 Steps 2-4: Enhanced AI-Powered Analysis...")
        results = analyze_medical_report_complete(
            ocr_text,
            predictor,
            patient_name=patient_name,
            use_ai=True
        )
        
        if results['status'] != 'success':
            return jsonify(results), 500
        
        print(f"✅ Analysis complete!")
        
        # Format for frontend
        response = {
            'status': 'success',
            'message': 'Report analyzed successfully',
            'patient_name': results['patient_name'],
            'extracted_parameters': results['extracted_parameters'],
            'num_parameters': results['num_parameters'],
            'predictions': [],
            'ai_summary': results['ai_summary']
        }
        
        # Format predictions
        for pred in results['predictions']:
            if pred['status'] == 'success':
                response['predictions'].append({
                    'disease': pred['disease'],
                    'result': pred['interpretation'],
                    'prediction_class': pred['prediction'],
                    'confidence': round(pred['confidence'] * 100, 1),
                    'status': 'NEGATIVE' if pred['prediction'] == 0 else 'POSITIVE',
                    'features_used': pred['features_extracted'],
                    'total_features': pred['features_used'],
                    'model_based': True,
                    'ai_powered': True,
                    'rule_applied': pred.get('rule_applied', False)
                })
        
        return jsonify(response)
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        
        return jsonify({
            'status': 'error',
            'message': f'Server error: {str(e)}'
        }), 500
    
    finally:
        # Clean up file
        if filepath and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except:
                pass

@app.route('/api/analyze-text', methods=['POST'])
def analyze_text():
    """
    COMPLETE AI-POWERED ANALYSIS - DIRECT TEXT INPUT
    """
    
    # Check if models loaded
    if not predictor.models:
        return jsonify({
            'status': 'error',
            'message': 'Models not loaded. Train models first.',
            'solution': 'Run: python backend/models/train_models.py',
            'models_dir': models_dir
        }), 500
    
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({'status': 'error', 'message': 'No JSON data provided'}), 400
        
        text = data.get('text', '').strip()
        patient_name = data.get('patient_name', 'Patient')
        
        if not text:
            return jsonify({'status': 'error', 'message': 'No text provided'}), 400
        
        print(f"\n{'=' * 70}")
        print(f"📝 Processing text input")
        print(f"{'=' * 70}")
        print(f"Text length: {len(text)} characters")
        print(f"Patient: {patient_name}")
        
        # Skip OCR step - use text directly
        ocr_text = text
        
        # Complete AI-Powered Analysis
        print("🤖 Running Enhanced AI-Powered Analysis...")
        results = analyze_medical_report_complete(
            ocr_text,
            predictor,
            patient_name=patient_name,
            use_ai=True
        )
        
        if results['status'] != 'success':
            return jsonify(results), 500
        
        print(f"✅ Text analysis complete!")
        
        # Format for frontend
        response = {
            'status': 'success',
            'message': 'Text analyzed successfully',
            'patient_name': results['patient_name'],
            'extracted_parameters': results['extracted_parameters'],
            'num_parameters': results['num_parameters'],
            'predictions': [],
            'ai_summary': results['ai_summary']
        }
        
        # Format predictions
        for pred in results['predictions']:
            if pred['status'] == 'success':
                response['predictions'].append({
                    'disease': pred['disease'],
                    'result': pred['interpretation'],
                    'prediction_class': pred['prediction'],
                    'confidence': round(pred['confidence'] * 100, 1),
                    'status': 'NEGATIVE' if pred['prediction'] == 0 else 'POSITIVE',
                    'features_used': pred['features_extracted'],
                    'total_features': pred['features_used'],
                    'model_based': True,
                    'ai_powered': True,
                    'rule_applied': pred.get('rule_applied', False)
                })
        
        return jsonify(response)
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        
        return jsonify({
            'status': 'error',
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/api/test', methods=['GET'])
def test_system():
    """
    Test complete system with sample data
    """
    if not predictor.models:
        return jsonify({
            'status': 'error',
            'message': 'No models loaded',
            'models_dir': models_dir,
            'solution': 'Run: python backend/models/train_models.py'
        })
    
    # Sample test text for malaria case
    test_text = """
    HEMOGLOBIN: 9.5 g/dL
    Hematocrit (PCV): 29.0 %
    TOTAL LEUCOCYTES COUNT (WBC): 3.0 X10⁹/L
    PLATELET COUNT: 70 X10⁹/L
    NEUTROPHILS: 60.0 %
    """
    
    try:
        results = analyze_medical_report_complete(
            test_text,
            predictor,
            patient_name="Test Patient",
            use_ai=True
        )
        
        return jsonify({
            'status': 'success',
            'message': 'Enhanced system is working! Medical rules applied.',
            'test_results': results
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Test failed: {str(e)}'
        }), 500

@app.route('/api/diseases', methods=['GET'])
def list_diseases():
    return jsonify({
        'diseases': list(predictor.models.keys()),
        'count': len(predictor.models),
        'enhanced': True
    })

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({
        'status': 'error',
        'message': 'File too large. Maximum: 10MB'
    }), 413

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'status': 'error',
        'message': 'Endpoint not found'
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'status': 'error',
        'message': 'Internal server error'
    }), 500

# ============================================================================
# RUN APP
# ============================================================================

if __name__ == '__main__':
    # Verify paths
    print("\n🔍 Verifying paths...")
    print(f"   Models directory exists: {os.path.exists(models_dir)}")
    print(f"   Frontend directory exists: {os.path.exists(frontend_path)}")
    print(f"   Uploads directory exists: {os.path.exists(UPLOAD_FOLDER)}")
    
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )