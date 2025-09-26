import os
import email
import base64
import re
import html
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import requests
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

class SpamDetectionPipeline:
    def __init__(self, model_name: str = "google/gemma-3-270m-it"):
        """
        Initialize the spam detection pipeline using Hugging Face's Gemma 3 270M model.
        
        Args:
            model_name: Hugging Face model identifier
        """
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    def clean_html_content(self, html_content: str) -> str:
        """
        Clean HTML content and extract plain text.
        
        Args:
            html_content: Raw HTML content
            
        Returns:
            Cleaned plain text
        """
        if not html_content:
            return ""
        
        # Decode HTML entities
        text = html.unescape(html_content)
        
        # Remove script and style tags completely
        text = re.sub(r'<(script|style)[^>]*>.*?</\1>', '', text, flags=re.DOTALL | re.IGNORECASE)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Decode common HTML entities manually
        text = text.replace('&nbsp;', ' ')
        text = text.replace('&amp;', '&')
        text = text.replace('&lt;', '<')
        text = text.replace('&gt;', '>')
        text = text.replace('&quot;', '"')
        text = text.replace('&#39;', "'")
        
        # Remove extra whitespace and normalize
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def extract_text_from_payload(self, part) -> str:
        """
        Extract and clean text from email part payload.
        
        Args:
            part: Email part object
            
        Returns:
            Cleaned text content
        """
        try:
            payload = part.get_payload(decode=True)
            if not payload:
                return ""
            
            content = payload.decode('utf-8', errors='ignore')
            content_type = part.get_content_type()
            
            if content_type == "text/html":
                return self.clean_html_content(content)
            elif content_type == "text/plain":
                # Clean plain text
                return re.sub(r'\s+', ' ', content).strip()
            else:
                return ""
                
        except Exception as e:
            print(f"Error extracting payload: {e}")
            return ""
        
    def load_model(self):
        """Load the Gemma model and tokenizer from Hugging Face."""
        print(f"Loading model: {self.model_name}")
        print(f"Using device: {self.device}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None
            )
            
            if self.device == "cpu":
                self.model = self.model.to(self.device)
                
            print("Model loaded successfully!")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def parse_eml_file(self, file_path: str) -> Dict[str, str]:
        """
        Parse an .eml file and extract relevant information for spam detection.
        
        Args:
            file_path: Path to the .eml file
            
        Returns:
            Dictionary containing parsed email information
        """
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                msg = email.message_from_file(f)
            
            # Extract headers
            subject = msg.get('Subject', '')
            from_addr = msg.get('From', '')
            to_addr = msg.get('To', '')
            date = msg.get('Date', '')
            
            # Extract body content with improved HTML handling
            body = ""
            plain_text_parts = []
            html_parts = []
            
            if msg.is_multipart():
                for part in msg.walk():
                    content_type = part.get_content_type()
                    if content_type == "text/plain":
                        text_content = self.extract_text_from_payload(part)
                        if text_content:
                            plain_text_parts.append(text_content)
                    elif content_type == "text/html":
                        html_content = self.extract_text_from_payload(part)
                        if html_content:
                            html_parts.append(html_content)
            else:
                # Single part message
                content_type = msg.get_content_type()
                if content_type in ["text/plain", "text/html"]:
                    text_content = self.extract_text_from_payload(msg)
                    if text_content:
                        if content_type == "text/plain":
                            plain_text_parts.append(text_content)
                        else:
                            html_parts.append(text_content)
            
            # Prefer plain text, fall back to HTML if no plain text
            if plain_text_parts:
                body = " ".join(plain_text_parts)
            elif html_parts:
                body = " ".join(html_parts)
            
            # Final cleanup
            body = re.sub(r'\s+', ' ', body).strip()
            
            print(f'\nExtracted body text ({len(body)} chars): {body[:200]}...')
            
            return {
                'subject': subject,
                'from': from_addr,
                'to': to_addr,
                'date': date,
                'body': body[:2000],  # Limit body length for model input
                'full_content': f"Subject: {subject}\nFrom: {from_addr}\nTo: {to_addr}\n\n{body[:2000]}"
            }
            
        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            return {}
    
    def create_spam_detection_prompt(self, email_data: Dict[str, str]) -> str:
        """
        Create a prompt for spam detection using the email data.
        
        Args:
            email_data: Parsed email information
            
        Returns:
            Formatted prompt for the model
        """
        prompt = f"""Analyze the following email and determine if it's spam. Consider these factors:
- Suspicious sender addresses or domains
- Urgent language or threats
- Requests for personal information
- Suspicious links or attachments
- Poor grammar or spelling
- Unusual formatting

Email to analyze:
Subject: {email_data.get('subject', '')}
From: {email_data.get('from', '')}
Content: {email_data.get('body', '')}

Based on the email content, is this email spam? 

Respond with ONLY the single word: SPAM or LEGITIMATE

Do not include any explanation, reasoning, or additional text. Just respond with one word."""

        return prompt
    
    def detect_spam(self, email_data: Dict[str, str]) -> Tuple[str, str, float]:
        """
        Use the Gemma model to detect if an email is spam.
        
        Args:
            email_data: Parsed email information
            
        Returns:
            Tuple of (classification, explanation, confidence)
        """
        if not self.model or not self.tokenizer:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        prompt = self.create_spam_detection_prompt(email_data)
        
        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode response
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract the model's response (remove the input prompt)
        model_response = response[len(prompt):].strip()
        
        print(f'\n Model response only: "{model_response}"')
        print(f'Model response length: {len(model_response)}')
        
        # Parse the response to extract classification
        classification = "UNKNOWN"
        
        # Clean and normalize the response
        response_upper = model_response.upper().strip()
        
        # Remove common prefixes and clean up
        response_upper = re.sub(r'^(the|this|email|is|classified|as|answer|response|result):?\s*', '', response_upper)
        response_upper = response_upper.strip()
        
        print(f'Cleaned response: "{response_upper}"')
        
        # Look for exact classification words
        # Check for SPAM first (more specific)
        if re.search(r'\bSPAM\b', response_upper):
            classification = "SPAM"
        elif re.search(r'\bLEGITIMATE\b', response_upper):
            classification = "LEGITIMATE"
        # Fallback: check if response starts with classification words
        elif response_upper.startswith("SPAM"):
            classification = "SPAM"
        elif response_upper.startswith("LEGITIMATE"):
            classification = "LEGITIMATE"
        
        # Extract only the classification word for explanation, not the full response
        if classification != "UNKNOWN":
            # Find the exact classification word in the original response
            if classification == "SPAM":
                match = re.search(r'\bSPAM\b', model_response, re.IGNORECASE)
            else:
                match = re.search(r'\bLEGITIMATE\b', model_response, re.IGNORECASE)
            
            if match:
                explanation = match.group(0).upper()
            else:
                explanation = classification
        else:
            explanation = "UNKNOWN"
        
        # Simple confidence scoring based on response clarity
        # come back to these thresholds later
        confidence = 0.9 if classification != "UNKNOWN" else 0.2

        print(f'Final classification: {classification}')
        print(f'Final explanation: {explanation}')
        
        return classification, explanation, confidence
    
    def process_eml_file(self, file_path: str) -> Dict[str, any]:
        """
        Process a single .eml file and return spam detection results.
        
        Args:
            file_path: Path to the .eml file
            
        Returns:
            Dictionary containing detection results
        """
        print(f"Processing: {file_path}")
        
        # Parse the email
        email_data = self.parse_eml_file(file_path)
        if not email_data:
            return {"error": "Failed to parse email"}
        
        # Detect spam
        try:
            classification, explanation, confidence = self.detect_spam(email_data)
            
            return {
                "file_path": file_path,
                "subject": email_data.get('subject', ''),
                "from": email_data.get('from', ''),
                "classification": classification,
                "explanation": explanation,
                "confidence": confidence,
                "body_preview": email_data.get('body', '')[:200]
            }
            
        except Exception as e:
            return {
                "file_path": file_path,
                "error": f"Detection failed: {str(e)}"
            }
    
    def process_directory(self, directory_path: str) -> List[Dict[str, any]]:
        """
        Process all .eml files in a directory.
        
        Args:
            directory_path: Path to directory containing .eml files
            
        Returns:
            List of detection results for each file
        """
        results = []
        eml_files = list(Path(directory_path).glob("*.eml"))
        
        print(f"Found {len(eml_files)} .eml files to process")
        
        for eml_file in eml_files:
            result = self.process_eml_file(str(eml_file))
            results.append(result)
            
            # Print result
            if "error" in result:
                print(f"❌ {eml_file.name}: {result['error']}")
            else:
                status_emoji = "🚨" if result["classification"] in ["SPAM"] else "✅"
                print(f"{status_emoji} {eml_file.name}: {result['classification']} (confidence: {result['confidence']:.2f})")
                print(f"   From: {result['from']}")
                print(f"   Subject: {result['subject']}")
                print(f"   Explanation: {result['explanation'][:100]}...")
                print()
        
        return results

def main():
    """Main function to demonstrate the spam detection pipeline."""
    # Initialize the pipeline
    pipeline = SpamDetectionPipeline()
    
    # Load the model
    print("Setting up spam detection pipeline...")
    pipeline.load_model()
    
    # Process emails in the email directory
    # email_dir = "/Users/amyguan/Documents/phishing_pot/email"
    email_dir = "/Users/amyguan/Documents/phishing_pot/test-emails"
    
    if os.path.exists(email_dir):
        print(f"\nProcessing emails in: {email_dir}")
        results = pipeline.process_directory(email_dir)

        print(f'\nResults: {results}')
        
        # Summary
        spam_count = sum(1 for r in results if r.get("classification") == "SPAM")
        legitimate_count = sum(1 for r in results if r.get("classification") == "LEGITIMATE")
        
        print(f"\n📊 Summary:")
        print(f"   Total files processed: {len(results)}")
        print(f"   Spam detected: {spam_count}")
        print(f"   Legitimate: {legitimate_count}")
        
    else:
        print(f"Email directory not found: {email_dir}")

if __name__ == "__main__":
    main()
