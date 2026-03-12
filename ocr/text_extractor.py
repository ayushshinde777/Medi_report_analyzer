"""
backend/ocr/text_extractor.py
==============================
OCR Text Extraction with Manual Testing Support
"""

import pytesseract
from PIL import Image
import cv2
import numpy as np
from pdf2image import convert_from_path
import os
import sys

# Set Tesseract path (adjust if needed)
TESSERACT_PATH = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# ============================================================================
# IMAGE PREPROCESSING
# ============================================================================

def preprocess_image(image):
    """
    Preprocess image for better OCR accuracy
    """
    # Convert PIL Image to numpy array if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Convert to grayscale if color
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Apply thresholding to get binary image
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Denoise
    denoised = cv2.fastNlMeansDenoising(binary, None, 10, 7, 21)
    
    return denoised

# ============================================================================
# TEXT EXTRACTION
# ============================================================================

def extract_text_from_image(image_path, preprocess=True, show_preview=False):
    """
    Extract text from image file
    
    Args:
        image_path: Path to image file
        preprocess: Whether to preprocess image
        show_preview: Show preprocessed image
    
    Returns:
        Extracted text
    """
    print(f"\n{'=' * 70}")
    print(f"EXTRACTING TEXT FROM IMAGE")
    print(f"{'=' * 70}")
    print(f"File: {image_path}")
    
    try:
        # Load image
        image = Image.open(image_path)
        print(f"✅ Image loaded: {image.size[0]}x{image.size[1]} pixels")
        
        if preprocess:
            print("🔧 Preprocessing image...")
            image_array = preprocess_image(image)
            
            if show_preview:
                # Save preprocessed image for review
                preview_path = "preprocessed_preview.png"
                cv2.imwrite(preview_path, image_array)
                print(f"💾 Saved preprocessed preview: {preview_path}")
            
            # Convert back to PIL for OCR
            image = Image.fromarray(image_array)
        
        # Perform OCR
        print("🔍 Running Tesseract OCR...")
        
        # Use custom config for better accuracy
        custom_config = r'--oem 3 --psm 6'
        text = pytesseract.image_to_string(image, config=custom_config)
        
        print(f"✅ Extraction complete!")
        print(f"📊 Extracted {len(text)} characters")
        
        return text
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def extract_text_from_pdf(pdf_path, preprocess=True, show_preview=False):
    """
    Extract text from PDF file
    
    Args:
        pdf_path: Path to PDF file
        preprocess: Whether to preprocess images
        show_preview: Show preprocessed images
    
    Returns:
        Extracted text from all pages
    """
    print(f"\n{'=' * 70}")
    print(f"EXTRACTING TEXT FROM PDF")
    print(f"{'=' * 70}")
    print(f"File: {pdf_path}")
    
    try:
        # Convert PDF to images
        print("📄 Converting PDF to images...")
        images = convert_from_path(pdf_path, dpi=300)
        print(f"✅ Converted to {len(images)} page(s)")
        
        all_text = []
        
        for page_num, image in enumerate(images, 1):
            print(f"\n--- Page {page_num}/{len(images)} ---")
            print(f"   Size: {image.size[0]}x{image.size[1]} pixels")
            
            if preprocess:
                print("   🔧 Preprocessing...")
                image_array = preprocess_image(image)
                
                if show_preview:
                    preview_path = f"preprocessed_page_{page_num}.png"
                    cv2.imwrite(preview_path, image_array)
                    print(f"   💾 Saved preview: {preview_path}")
                
                image = Image.fromarray(image_array)
            
            # Perform OCR
            print("   🔍 Running OCR...")
            custom_config = r'--oem 3 --psm 6'
            text = pytesseract.image_to_string(image, config=custom_config)
            
            print(f"   ✅ Extracted {len(text)} characters")
            all_text.append(text)
        
        # Combine all pages
        combined_text = "\n\n--- PAGE BREAK ---\n\n".join(all_text)
        
        print(f"\n✅ PDF extraction complete!")
        print(f"📊 Total: {len(combined_text)} characters from {len(images)} page(s)")
        
        return combined_text
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def extract_text(file_path, preprocess=True, show_preview=False, save_output=True):
    """
    Extract text from image or PDF file
    
    Args:
        file_path: Path to file
        preprocess: Whether to preprocess
        show_preview: Save preprocessed images
        save_output: Save extracted text to file
    
    Returns:
        Extracted text
    """
    # Check if file exists
    if not os.path.exists(file_path):
        print(f"❌ Error: File not found: {file_path}")
        return None
    
    # Get file extension
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()
    
    # Extract based on file type
    if ext == '.pdf':
        text = extract_text_from_pdf(file_path, preprocess, show_preview)
    elif ext in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
        text = extract_text_from_image(file_path, preprocess, show_preview)
    else:
        print(f"❌ Unsupported file type: {ext}")
        print(f"   Supported: .pdf, .png, .jpg, .jpeg, .tiff, .bmp")
        return None
    
    # Save extracted text
    if text and save_output:
        output_file = f"{os.path.splitext(os.path.basename(file_path))[0]}_extracted.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"\n💾 Saved extracted text to: {output_file}")
    
    return text

# ============================================================================
# DISPLAY EXTRACTED TEXT
# ============================================================================

def display_extracted_text(text, show_full=False, preview_lines=30):
    """
    Display extracted text in a readable format
    
    Args:
        text: Extracted text
        show_full: Show all text or just preview
        preview_lines: Number of lines to show in preview
    """
    if not text:
        print("❌ No text to display")
        return
    
    lines = text.split('\n')
    total_lines = len(lines)
    
    print(f"\n{'=' * 70}")
    print(f"EXTRACTED TEXT")
    print(f"{'=' * 70}")
    print(f"Total characters: {len(text)}")
    print(f"Total lines: {total_lines}")
    print(f"{'=' * 70}\n")
    
    if show_full or total_lines <= preview_lines:
        # Show all text
        print(text)
    else:
        # Show preview
        preview_text = '\n'.join(lines[:preview_lines])
        print(preview_text)
        print(f"\n... ({total_lines - preview_lines} more lines) ...")
        print(f"\n💡 Use --full flag to see complete text")
    
    print(f"\n{'=' * 70}")

# ============================================================================
# MANUAL TESTING INTERFACE
# ============================================================================

def manual_test_interface():
    """
    Interactive interface for manual testing
    """
    print("\n" + "=" * 70)
    print("MANUAL OCR TESTING INTERFACE")
    print("=" * 70)
    
    while True:
        print("\n📁 Enter file path (or 'quit' to exit):")
        print("   You can drag and drop the file here!")
        print("-" * 70)
        
        file_path = input("File: ").strip()
        
        # Remove quotes if present (from drag-and-drop)
        file_path = file_path.strip('"').strip("'")
        
        if file_path.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Exiting...")
            break
        
        if not file_path:
            print("❌ Please provide a file path")
            continue
        
        # Options
        print("\n⚙️  Options:")
        preprocess = input("   Preprocess image? (y/n, default=y): ").strip().lower() != 'n'
        show_preview = input("   Save preprocessed preview? (y/n, default=n): ").strip().lower() == 'y'
        show_full = input("   Show full extracted text? (y/n, default=n): ").strip().lower() == 'y'
        
        # Extract text
        text = extract_text(file_path, preprocess, show_preview)
        
        if text:
            # Display results
            display_extracted_text(text, show_full)
            
            # Analysis
            print("\n📊 QUICK ANALYSIS:")
            print("-" * 70)
            
            # Check for common medical terms
            medical_terms = ['hemoglobin', 'hb', 'wbc', 'platelet', 'glucose', 
                           'hba1c', 'rbc', 'hematocrit', 'neutrophil', 'lymphocyte']
            
            found_terms = []
            text_lower = text.lower()
            
            for term in medical_terms:
                if term in text_lower:
                    found_terms.append(term)
            
            if found_terms:
                print(f"✅ Found {len(found_terms)} medical parameters:")
                for term in found_terms:
                    print(f"   → {term}")
            else:
                print("⚠️  No common medical parameters detected")
                print("   This might not be a medical report, or OCR quality is poor")
        
        # Ask to continue
        print("\n" + "=" * 70)
        continue_test = input("\n🔄 Test another file? (y/n): ").strip().lower()
        if continue_test != 'y':
            print("\n👋 Exiting...")
            break

# ============================================================================
# DIAGNOSTICS
# ============================================================================

def run_diagnostics():
    """Run system diagnostics"""
    print("\n" + "=" * 60)
    print("OCR SYSTEM DIAGNOSTICS")
    print("=" * 60)
    
    # Check Tesseract
    print("\n1. Checking Tesseract OCR...")
    try:
        version = pytesseract.get_tesseract_version()
        print(f"   ✅ Tesseract is installed")
        print(f"   Version: v{version}")
    except:
        print(f"   ❌ Tesseract not found at: {TESSERACT_PATH}")
        print(f"   Please install Tesseract OCR")
        return False
    
    # Check Poppler (for PDF support)
    print("\n2. Checking Poppler (PDF support)...")
    try:
        # Try to import pdf2image
        from pdf2image import convert_from_path
        print(f"   ✅ Poppler is installed")
    except Exception as e:
        print(f"   ⚠️  Poppler might not be installed")
        print(f"   PDF support may not work")
    
    # Check Python libraries
    print("\n3. Python Libraries...")
    libraries = ['pytesseract', 'cv2', 'PIL', 'pdf2image']
    for lib in libraries:
        try:
            __import__(lib if lib != 'cv2' else 'cv2')
            lib_name = 'opencv-python' if lib == 'cv2' else lib
            lib_name = 'Pillow' if lib == 'PIL' else lib_name
            print(f"   ✅ {lib_name}")
        except:
            print(f"   ❌ {lib} not installed")
    
    print("\n" + "=" * 60)
    
    return True

# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main entry point"""
    
    # Check if Tesseract is accessible
    if os.path.exists(TESSERACT_PATH):
        print(f"✅ Found Tesseract at: {TESSERACT_PATH}")
    else:
        print(f"⚠️  Tesseract not found at: {TESSERACT_PATH}")
        print(f"   Trying system PATH...")
    
    # Run diagnostics
    if not run_diagnostics():
        return
    
    # Check command line arguments
    if len(sys.argv) > 1:
        # File path provided as argument
        file_path = sys.argv[1]
        
        # Check for flags
        show_full = '--full' in sys.argv
        show_preview = '--preview' in sys.argv
        no_preprocess = '--no-preprocess' in sys.argv
        
        # Extract text
        text = extract_text(
            file_path, 
            preprocess=not no_preprocess, 
            show_preview=show_preview
        )
        
        if text:
            display_extracted_text(text, show_full)
    else:
        # Interactive mode
        print("\n" + "=" * 60)
        print("🎯 No file provided - Starting interactive mode")
        print("=" * 60)
        
        manual_test_interface()

if __name__ == "__main__":
    main()