import shutil
import os
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional

# SPS Agent
try:
    from backend.agent.investigator import InvestigatorAgent
except ImportError:
    # Handle path issues if running from backend/ directly
    import sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from agent.investigator import InvestigatorAgent

app = FastAPI(
    title="Secure-Pay Sentinel (SPS) API",
    description="Agentic Multi-Modal Framework for UPI and Deepfake Fraud Detection",
    version="1.0.0"
)

# Setup Templates (assuming we run from d:\programs\AI_Fraud_Detect\backend)
base_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(os.path.dirname(base_dir), "static")
template_dir = os.path.join(os.path.dirname(base_dir), "templates")

if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")
templates = Jinja2Templates(directory=template_dir)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the Investigator Agent
agent = InvestigatorAgent()

class UPICaseRequest(BaseModel):
    upi_id: str
    remark: str
    amount: float
    sender_id: Optional[str] = "REDACTED"

@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    """
    Serves the Secure-Pay Sentinel Dashboard.
    """
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/investigate/upi")
async def investigate_upi(request: UPICaseRequest):
    """
    Track 1: NPCI's UPI Fraud Detection
    """
    try:
        report = agent.analyze_upi_case(
            upi_id=request.upi_id,
            transaction_remark=request.remark,
            amount=request.amount
        )
        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/investigate/identity")
async def investigate_identity(file: UploadFile = File(...), related_upi: Optional[str] = None):
    """
    Track 2: Deep Fake / Identity Forgery Detection
    """
    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    file_path = os.path.join(temp_dir, file.filename)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        report = agent.analyze_identity_case(file_path, related_upi=related_upi)
        return report
    except Exception as e:
        if os.path.exists(file_path): os.remove(file_path)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/intelligence/history/{upi_id}")
async def get_fraud_history(upi_id: str):
    """
    Accesses the Neural Memory (Supabase) for past investigations.
    """
    history = agent.db.get_user_risk_history(upi_id)
    return {"upi_id": upi_id, "cases_found": len(history), "history": history}

if __name__ == "__main__":
    import uvicorn
    # When running locally, use: uvicorn main:app --reload
    uvicorn.run(app, host="0.0.0.0", port=8000)
