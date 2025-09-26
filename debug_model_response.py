#!/usr/bin/env python3
"""
Debug script to test what the model is actually returning.
This will help identify where explanations are coming from.
"""

import sys
import os
from pathlib import Path

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from inference import SpamDetectionPipeline

def debug_model_response():
    """Debug what the model is actually returning."""
    print("🔍 Debugging Model Response")
    print("=" * 40)
    
    # Initialize pipeline
    pipeline = SpamDetectionPipeline()
    
    try:
        # Load model
        print("Loading model...")
        pipeline.load_model()
        
        # Test with a simple email
        test_email_data = {
            'subject': 'URGENT: Your account will be closed',
            'from': 'noreply@suspicious-bank.com',
            'body': 'Click here immediately to verify your account or it will be closed within 24 hours. This is urgent!'
        }
        
        print(f"\nTesting with email:")
        print(f"Subject: {test_email_data['subject']}")
        print(f"From: {test_email_data['from']}")
        print(f"Body: {test_email_data['body']}")
        
        # Test the detection
        print(f"\n🧪 Running spam detection...")
        classification, explanation, confidence = pipeline.detect_spam(test_email_data)
        
        print(f"\n📊 RESULTS:")
        print(f"Classification: {classification}")
        print(f"Explanation: {explanation}")
        print(f"Confidence: {confidence}")
        
        # Check if explanation contains more than just the classification
        if explanation != classification:
            print(f"\n⚠️  WARNING: Explanation contains extra text!")
            print(f"Expected: {classification}")
            print(f"Got: {explanation}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    debug_model_response()
