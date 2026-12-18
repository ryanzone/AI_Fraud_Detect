import os
import sys
import json
import torch
from typing import Dict, Any

# Ensure we can import the specialists
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.db.supabase_client import SupabaseDB
from ml_models.text_model.predict import predict_text
from ml_models.vision_model.inference import predict_image

class InvestigatorAgent:
    def __init__(self):
        """
        The Orchestrator Agent for Secure-Pay Sentinel (SPS).
        Acts as the central 'brain' to investigate across Track 1 (UPI) and Track 2 (Deepfake).
        """
        print("Initializing Investigator Agent...")
        self.db = SupabaseDB()
        self.specialists = {
            "text": predict_text,
            "vision": predict_image
        }

    def analyze_upi_case(self, upi_id: str, transaction_remark: str, amount: float) -> Dict[str, Any]:
        """
        Investigates a Track 1 case (UPI Fraud).
        - Analyzes text sentiment / patterns.
        - Checks historical memory in Supabase.
        - Returns a forensic report.
        """
        print(f"Investigating UPI case: {upi_id}")
        
        # 1. Text Analysis (Track 1 / Track 3 overlap)
        text_prob = predict_text(transaction_remark)
        
        # 2. Memory Search (Check past fraud patterns in Supabase)
        # Note: In a real app we'd need to generate an embedding for text_prob
        # For now, we search for historical cases matching this UPI ID
        history = self.db.get_user_risk_history(upi_id)
        
        # 3. Decision Logic & Explainability
        risk_level = "LOW"
        reasoning = []
        
        if text_prob > 0.8:
            risk_level = "HIGH"
            reasoning.append(f"Transaction remark '{transaction_remark}' matches known phishing templates (Confidence: {text_prob:.2f}).")
        elif text_prob > 0.4:
            risk_level = "MEDIUM"
            reasoning.append("Transaction remark shows unusual linguistic patterns.")
            
        if history and any(h['is_fraud'] for h in history):
            risk_level = "CRITICAL"
            reasoning.append("UPI ID has been flagged in previous investigations.")
            
        final_score = text_prob # Should be a fusion of factors
        
        report = {
            "case_type": "UPI_FRAUD_TRACK_1",
            "upi_id": upi_id,
            "risk_score": round(final_score, 4),
            "risk_level": risk_level,
            "forensics": reasoning if reasoning else ["No immediate anomalies detected."],
            "is_fraud": True if risk_level in ["HIGH", "CRITICAL"] else False
        }
        
        # 4. Save to Intelligence Core (Supabase)
        self.db.insert_upi_transaction({
            "upi_id": upi_id,
            "recipient_id": "REDACTED",
            "amount": amount,
            "transaction_remark": transaction_remark,
            "risk_score": final_score,
            "is_fraud": report["is_fraud"]
        })
        
        return report

    def analyze_identity_case(self, media_path: str, related_upi: str = None) -> Dict[str, Any]:
        """
        Investigates a Track 2 case (Deepfake / Identity Forgery).
        - Analyzes visual artifacts using ResNet50.
        - Generates forensic metadata.
        """
        print(f"Investigating Identity case: {media_path}")
        
        # 1. Vision Analysis (Track 2)
        fake_prob = predict_image(media_path)
        
        # 2. Explainability Layer (Objective for Track 2)
        # In a real model, we would look at Grad-CAM or heatmap.
        # Here we mock the artifact identification based on probability.
        artifacts = []
        if fake_prob > 0.8:
            artifacts = ["Frequency artifacts in facial skin textures", "Inconsistent shadow mapping in frames"]
        elif fake_prob > 0.5:
            artifacts = ["Minor edge inconsistencies around facial profile"]
            
        risk_level = "HIGH" if fake_prob > 0.7 else "MEDIUM" if fake_prob > 0.3 else "LOW"
        
        report = {
            "case_type": "DEEPFAKE_TRACK_2",
            "media_id": os.path.basename(media_path),
            "authenticity_score": round(1 - fake_prob, 4), # Probability it is REAL
            "risk_level": risk_level,
            "forensic_markers": artifacts if artifacts else ["Authentic visual characteristics."],
            "summary": f"Detected {risk_level} likelihood of AI-generated manipulation."
        }
        
        # 3. Store Evidence (Supabase)
        self.db.insert_media_metadata({
            "media_url": media_path,
            "media_type": "video" if media_path.endswith((".mp4", ".mkv", ".mov")) else "image",
            "authenticity_score": report["authenticity_score"],
            "forensic_details": report,
            "related_upi_id": related_upi
        })
        
        return report

if __name__ == "__main__":
    # Example Agent Reasoning Loop
    agent = InvestigatorAgent()
    
    # Track 1 Case
    print("\n--- Investigating Track 1 (UPI) ---")
    upi_report = agent.analyze_upi_case("scammer@badbank", "Verify your account urgently to avoid freeze", 15000)
    print(json.dumps(upi_report, indent=2))
    
    # Track 2 Case (Assuming we have a test image)
    # print("\n--- Investigating Track 2 (Identity) ---")
    # identity_report = agent.analyze_identity_case("./test_face.jpg", "scammer@badbank")
    # print(json.dumps(identity_report, indent=2))
