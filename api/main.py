"""
Main FastAPI Application for Fraud Detection System
"""
import sys
from pathlib import Path

# Add parent directory to path for imports
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# Load environment variables BEFORE importing settings
from dotenv import load_dotenv
load_dotenv(dotenv_path=project_root / ".env")

from fastapi import FastAPI, HTTPException, Request, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
import logging
from datetime import datetime
from typing import Optional

# Import configuration (will read from .env now)
from config.settings import settings

# Import agents
from agents import BERTClassifier, ReasoningAgent, ReportingAgent

# Import schemas
from core.schemas import (
    ActivityRequest,
    BERTResponse,
    ReasoningResponse,
    FullDetectionResponse,
    BERTClassification,
    ReasoningResult,
    ErrorResponse
)

# Import utilities
from utils.logging import agent_logger
from utils.data_loader import data_loader

# Setup logging
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title=settings.API_TITLE,
    description="Multi-agent fraud detection system with BERT and GPT reasoning",
    version=settings.API_VERSION
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize agents
try:
    bert_classifier = BERTClassifier()
    reasoning_agent = ReasoningAgent()
    reporting_agent = ReportingAgent()
    logger.info("All agents initialized successfully")
except Exception as e:
    logger.error(f"Error initializing agents: {str(e)}")
    raise

# In-memory storage for user reports
user_reports = {}

# In-memory storage for blacklisted users
blacklisted_users = {}

# Setup templates and static files
templates = Jinja2Templates(directory=str(project_root / "api" / "templates"))
app.mount("/static", StaticFiles(directory=str(project_root / "api" / "static")), name="static")

# Session middleware
app.add_middleware(SessionMiddleware, secret_key=settings.SECRET_KEY)

def get_current_admin(request: Request) -> Optional[str]:
    """Get current admin user from session."""
    return request.session.get("admin_user")

def require_admin(request: Request = None):
    """Dependency to require admin authentication."""
    admin_user = get_current_admin(request)
    if not admin_user:
        # Redirect to login for UI routes
        return RedirectResponse(url="/admin/login", status_code=303)
    return admin_user


@app.get("/api")
async def api_root():
    """API root endpoint with information."""
    return {
        "message": settings.API_TITLE,
        "version": settings.API_VERSION,
        "endpoints": {
            "bert_only": "/api/v1/classify/bert",
            "reasoning": "/api/v1/classify/reasoning",
            "full_detection": "/api/v1/classify/full",
            "user_reports": "/api/v1/reports/user/{user_id}",
            "agent_logs": "/api/v1/logs/agent",
            "health": "/health"
        },
        "documentation": {
            "swagger": "/docs",
            "redoc": "/redoc"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "services": {
            "bert_classifier": "initialized",
            "reasoning_agent": "initialized",
            "reporting_agent": "initialized",
            "logger": "active"
        },
        "timestamp": datetime.now().isoformat()
    }


@app.post("/api/v1/classify/bert", response_model=BERTResponse)
async def classify_with_bert(request: ActivityRequest):
    """
    Endpoint 1: BERT-only classification.
    
    Classifies the transaction using the BERT model and returns
    prediction, confidence scores, and bypass decision.
    
    Uses transaction text from dataset for the specified user_id.
    """
    import time
    start_time = time.time()
    
    try:
        # Handle custom transaction without user_id
        if not request.user_id and not request.transaction_text:
            raise HTTPException(
                status_code=400, 
                detail="Please provide either user_id or transaction_text"
            )
        
        # Determine user_id for logging
        user_id = request.user_id or "CUSTOM"
        
        logger.info(f"BERT classification requested for user {user_id}")
        
        # Load transaction text from dataset (or use provided override)
        if request.transaction_text:
            transaction_text = request.transaction_text
            logger.info("Using provided transaction_text (overriding dataset)")
        else:
            transaction_text = data_loader.get_transaction_text(request.user_id)
            logger.info(f"Loaded transaction text from dataset for user {user_id}")
        
        # Classify transaction
        classification_dict = bert_classifier.classify(transaction_text)
        bypass_decision = bert_classifier.should_bypass(classification_dict)
        
        processing_time = (time.time() - start_time) * 1000
        
        # Log the action
        agent_logger.log_agent_action(
            agent_name="BERT",
            user_id=user_id,
            input_data={"transaction_text_length": len(transaction_text)},
            output_data=classification_dict,
            processing_time=processing_time,
            status="success"
        )
        
        # Build response
        classification = BERTClassification(**classification_dict)
        response = BERTResponse(
            user_id=user_id,
            timestamp=datetime.now().isoformat(),
            bert_classification=classification,
            should_bypass=bypass_decision,
            message="Classification completed successfully"
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Error in BERT classification: {str(e)}")
        error_time = (time.time() - start_time) * 1000
        
        agent_logger.log_agent_action(
            agent_name="BERT",
            user_id=request.user_id,
            input_data={"error": str(e)},
            output_data={"error": str(e)},
            processing_time=error_time,
            status="error"
        )
        
        raise HTTPException(status_code=500, detail=f"Classification error: {str(e)}")


@app.post("/api/v1/classify/reasoning", response_model=ReasoningResponse)
async def classify_with_reasoning(request: ActivityRequest):
    """
    Endpoint 2: BERT + GPT Reasoning Agent.
    
    Classifies the transaction with BERT, then analyzes activity history
    with the reasoning agent if not bypassed.
    """
    import time
    start_time = time.time()
    
    try:
        logger.info(f"Reasoning analysis requested for user {request.user_id}")
        
        # Load data from dataset (or use provided overrides)
        if request.transaction_text:
            transaction_text = request.transaction_text
            logger.info("Using provided transaction_text (overriding dataset)")
        else:
            transaction_text = data_loader.get_transaction_text(request.user_id)
            logger.info(f"Loaded transaction text from dataset for user {request.user_id}")
        
        if request.activity_history:
            activity_history = request.activity_history
            logger.info("Using provided activity_history (overriding dataset)")
        else:
            activity_history = data_loader.get_activity_history(request.user_id)
            logger.info(f"Loaded activity history from dataset for user {request.user_id}")
        
        # Step 1: BERT classification
        bert_classification_dict = bert_classifier.classify(transaction_text)
        bypass_decision = bert_classifier.should_bypass(bert_classification_dict)
        
        # Check if should proceed with reasoning
        if bypass_decision:
            logger.info("Transaction bypassed based on BERT, skipping reasoning")
            raise HTTPException(
                status_code=400,
                detail="Transaction bypassed by BERT classifier (NOT_FRAUD or low fraud score)"
            )
        
        # Step 2: Reasoning agent
        reasoning_start = time.time()
        reasoning_output = reasoning_agent.reason_and_tune_threshold(
            activity_text=activity_history,
            initial_score=bert_classification_dict["fraud_score"],
            initial_label=bert_classification_dict["prediction"]
        )
        reasoning_time = (time.time() - reasoning_start) * 1000
        
        total_time = (time.time() - start_time) * 1000
        
        # Log both actions
        agent_logger.log_agent_action(
            agent_name="BERT",
            user_id=request.user_id,
            input_data={"transaction_text_length": len(transaction_text)},
            output_data=bert_classification_dict,
            processing_time=(reasoning_start - start_time) * 1000,
            status="success"
        )
        
        agent_logger.log_agent_action(
            agent_name="REASONING",
            user_id=request.user_id,
            input_data={
                "bert_output": bert_classification_dict,
                "activity_history_length": len(activity_history)
            },
            output_data=reasoning_output,
            processing_time=reasoning_time,
            status="success"
        )
        
        # Build response
        classification = BERTClassification(**bert_classification_dict)
        reasoning_result = ReasoningResult(**reasoning_output)
        
        response = ReasoningResponse(
            user_id=request.user_id,
            timestamp=datetime.now().isoformat(),
            bert_classification=classification,
            reasoning_result=reasoning_result,
            message="Reasoning analysis completed successfully"
        )
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in reasoning analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Reasoning error: {str(e)}")


@app.post("/api/v1/classify/full", response_model=FullDetectionResponse)
async def full_fraud_detection(request: ActivityRequest):
    """
    Endpoint 3: Complete fraud detection pipeline.
    
    Pipeline flow:
    1. BERT classifies the transaction
    2. If not bypassed, reasoning agent analyzes activity history
    3. If malicious, reporting agent generates comprehensive report
    """
    import time
    start_time = time.time()
    pipeline_stage = "initialized"
    
    try:
        # Handle custom transaction without user_id
        if not request.user_id and not request.transaction_text:
            raise HTTPException(
                status_code=400, 
                detail="Please provide either user_id or transaction_text"
            )
        
        logger.info(f"Full fraud detection requested for user {request.user_id or 'custom'}")
        
        # Load data from dataset (or use provided overrides)
        if request.transaction_text:
            transaction_text = request.transaction_text
            logger.info("Using provided transaction_text (overriding dataset)")
            user_id = request.user_id or "CUSTOM_USER"
        else:
            transaction_text = data_loader.get_transaction_text(request.user_id)
            logger.info(f"Loaded transaction text from dataset for user {request.user_id}")
            user_id = request.user_id
        
        if request.activity_history:
            activity_history = request.activity_history
            logger.info("Using provided activity_history (overriding dataset)")
        else:
            if request.user_id:
                activity_history = data_loader.get_activity_history(request.user_id)
                logger.info(f"Loaded activity history from dataset for user {request.user_id}")
            else:
                activity_history = "Normal user activity with no suspicious patterns."
                logger.info("Using default activity history for custom transaction")
        
        # Step 1: BERT classification
        bert_start = time.time()
        bert_classification_dict = bert_classifier.classify(transaction_text)
        bypass_decision = bert_classifier.should_bypass(bert_classification_dict)
        bert_time = (time.time() - bert_start) * 1000
        pipeline_stage = "bert_complete"
        
        agent_logger.log_agent_action(
            agent_name="BERT",
            user_id=request.user_id,
            input_data={"transaction_text_length": len(transaction_text)},
            output_data=bert_classification_dict,
            processing_time=bert_time,
            status="success"
        )
        
        reasoning_output = None
        report_output = None
        
        # Step 2 & 3: Only if not bypassed
        if not bypass_decision:
            # Step 2: Reasoning agent
            reasoning_start = time.time()
            reasoning_output = reasoning_agent.reason_and_tune_threshold(
                activity_text=activity_history,
                initial_score=bert_classification_dict["fraud_score"],
                initial_label=bert_classification_dict["prediction"]
            )
            reasoning_time = (time.time() - reasoning_start) * 1000
            pipeline_stage = "reasoning_complete"
            
            agent_logger.log_agent_action(
                agent_name="REASONING",
                user_id=request.user_id,
                input_data={
                    "bert_output": bert_classification_dict,
                    "activity_history_length": len(activity_history)
                },
                output_data=reasoning_output,
                processing_time=reasoning_time,
                status="success"
            )
            
            # Step 3: Reporting agent (only if malicious)
            if reasoning_output["action"] in ["monitor", "flag", "block"]:
                report_start = time.time()
                report_output = reporting_agent.generate_report(
                    activity_text=activity_history,
                    bert_classification=bert_classification_dict,
                    reasoning_output=reasoning_output,
                    user_id=request.user_id
                )
                report_time = (time.time() - report_start) * 1000
                pipeline_stage = "report_complete"
                
                agent_logger.log_agent_action(
                    agent_name="REPORTING",
                    user_id=request.user_id,
                    input_data={
                        "bert_output": bert_classification_dict,
                        "reasoning_output": reasoning_output
                    },
                    output_data=report_output,
                    processing_time=report_time,
                    status="success"
                )
                
                # Store report
                if request.user_id not in user_reports:
                    user_reports[request.user_id] = []
                user_reports[request.user_id].append(report_output)
        else:
            pipeline_stage = "bypassed"
        
        total_time = (time.time() - start_time) * 1000
        
        # Build response
        classification = BERTClassification(**bert_classification_dict)
        
        response = FullDetectionResponse(
            user_id=request.user_id,
            timestamp=datetime.now().isoformat(),
            pipeline_stage=pipeline_stage,
            bert_classification=classification,
            bypassed=bypass_decision,
            reasoning_result=ReasoningResult(**reasoning_output) if reasoning_output else None,
            report=report_output,
            message=f"Full detection completed in {total_time:.2f}ms"
        )
        
        logger.info(f"Full detection completed in {total_time:.2f}ms")
        return response
        
    except Exception as e:
        logger.error(f"Error in full fraud detection: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Detection error: {str(e)}")


@app.get("/api/v1/reports/user/{user_id}")
async def get_user_reports(user_id: str):
    """
    Get all fraud detection reports for a specific user.
    
    Args:
        user_id: User identifier
        
    Returns:
        Dictionary containing user reports
    """
    if user_id not in user_reports:
        return {
            "user_id": user_id,
            "total_reports": 0,
            "reports": []
        }
    
    return {
        "user_id": user_id,
        "total_reports": len(user_reports[user_id]),
        "reports": user_reports[user_id]
    }


@app.get("/api/v1/logs/agent")
async def get_agent_logs(limit: int = 100):
    """
    Get recent agent action logs.
    
    Args:
        limit: Maximum number of logs to return (default: 100)
        
    Returns:
        Dictionary containing logs
    """
    recent_logs = agent_logger.get_recent_logs(limit=limit)
    return {
        "total_logs": len(agent_logger.agent_logs),
        "returned_logs": len(recent_logs),
        "logs": recent_logs
    }


# ===== Admin UI Routes =====

@app.get("/", response_class=HTMLResponse)
async def root_redirect():
    """Redirect root to admin login."""
    return RedirectResponse(url="/admin/login")


@app.get("/admin/login", response_class=HTMLResponse)
async def admin_login_page(request: Request):
    """Admin login page."""
    # Redirect if already logged in
    if get_current_admin(request):
        return RedirectResponse(url="/admin/dashboard")
    return templates.TemplateResponse("login.html", {"request": request})


@app.post("/admin/login")
async def admin_login(request: Request, username: str = Form(...), password: str = Form(...)):
    """Handle admin login."""
    if username == settings.ADMIN_USERNAME and password == settings.ADMIN_PASSWORD:
        request.session["admin_user"] = username
        return RedirectResponse(url="/admin/dashboard", status_code=303)
    else:
        return templates.TemplateResponse(
            "login.html",
            {"request": request, "error": "Invalid username or password"}
        )


@app.get("/admin/logout")
async def admin_logout(request: Request):
    """Handle admin logout."""
    request.session.clear()
    return RedirectResponse(url="/admin/login")


@app.get("/admin/dashboard", response_class=HTMLResponse)
async def admin_dashboard(request: Request):
    """Admin dashboard."""
    admin_user = get_current_admin(request)
    if not admin_user:
        return RedirectResponse(url="/admin/login")
    
    # Get statistics
    available_users = data_loader.list_users()
    total_users = len(available_users)
    blacklisted_count = len(blacklisted_users)
    total_reports = sum(len(reports) for reports in user_reports.values())
    
    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "admin_user": admin_user,
            "active_page": "dashboard",
            "total_users": total_users,
            "blacklisted_count": blacklisted_count,
            "total_reports": total_reports
        }
    )


@app.get("/admin/classification", response_class=HTMLResponse)
async def classification_portal(request: Request):
    """Classification portal page."""
    admin_user = get_current_admin(request)
    if not admin_user:
        return RedirectResponse(url="/admin/login")
    
    return templates.TemplateResponse(
        "classification.html",
        {
            "request": request,
            "admin_user": admin_user,
            "active_page": "classification"
        }
    )


@app.get("/admin/reports", response_class=HTMLResponse)
async def reports_page(request: Request):
    """Reports page."""
    admin_user = get_current_admin(request)
    if not admin_user:
        return RedirectResponse(url="/admin/login")
    
    available_users = data_loader.list_users()
    return templates.TemplateResponse(
        "reports.html",
        {
            "request": request,
            "admin_user": admin_user,
            "active_page": "reports",
            "available_users": available_users
        }
    )


@app.get("/admin/blacklist", response_class=HTMLResponse)
async def blacklist_page(request: Request):
    """Blacklisted users page."""
    admin_user = get_current_admin(request)
    if not admin_user:
        return RedirectResponse(url="/admin/login")
    
    return templates.TemplateResponse(
        "blacklist.html",
        {
            "request": request,
            "admin_user": admin_user,
            "active_page": "blacklist",
            "blacklisted_users": blacklisted_users
        }
    )


@app.post("/admin/api/block-user/{user_id}")
async def block_user_api(user_id: str, request: Request):
    """API endpoint to block a user."""
    admin_user = get_current_admin(request)
    if not admin_user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    
    # Get user's latest report to get risk score
    risk_score = 0.0
    if user_id in user_reports and user_reports[user_id]:
        latest_report = user_reports[user_id][-1]
        risk_score = latest_report.get("overall_risk_score", 0.0)
    
    blacklisted_users[user_id] = {
        "blocked_date": datetime.now().isoformat(),
        "risk_score": risk_score,
        "blocked_by": admin_user
    }
    
    logger.info(f"User {user_id} blocked by {admin_user}")
    return {"status": "success", "message": f"User {user_id} has been blocked"}


@app.post("/admin/api/unblock-user/{user_id}")
async def unblock_user_api(user_id: str, request: Request):
    """API endpoint to unblock a user."""
    admin_user = get_current_admin(request)
    if not admin_user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    
    if user_id in blacklisted_users:
        del blacklisted_users[user_id]
        logger.info(f"User {user_id} unblocked by {admin_user}")
        return {"status": "success", "message": f"User {user_id} has been unblocked"}
    else:
        raise HTTPException(status_code=404, detail=f"User {user_id} is not blacklisted")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=settings.API_HOST,
        port=settings.API_PORT
    )

