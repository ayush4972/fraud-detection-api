"""
Pydantic schemas for request/response validation
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


# ===== Request Schemas =====

class ActivityRequest(BaseModel):
    """Request schema for fraud detection."""
    user_id: Optional[str] = Field(
        None,
        description="User ID to load transaction and activity history from dataset"
    )
    transaction_text: Optional[str] = Field(
        None,
        description="Optional transaction text (overrides dataset if provided). For BERT classification.",
        max_length=1000
    )
    activity_history: Optional[str] = Field(
        None,
        description="Optional activity history (overrides dataset if provided). For reasoning/reporting agents.",
        max_length=5000
    )

    class Config:
        json_schema_extra = {
            "example": {
                "user_id": "USER_0000",
                "transaction_text": None,
                "activity_history": None
            }
        }


class BatchActivityRequest(BaseModel):
    """Request schema for batch processing."""
    activities: List[ActivityRequest] = Field(
        ...,
        description="List of activities to process",
        min_items=1,
        max_items=100
    )
    batch_id: Optional[str] = Field(
        None,
        description="Optional batch ID for tracking"
    )


# ===== Response Schemas =====

class BERTClassification(BaseModel):
    """BERT classification output."""
    prediction: str
    confidence: float
    fraud_score: float
    not_fraud_score: float


class BERTResponse(BaseModel):
    """Response schema for BERT-only classification."""
    user_id: Optional[str]
    timestamp: str
    bert_classification: BERTClassification
    should_bypass: bool
    message: str

    class Config:
        json_schema_extra = {
            "example": {
                "user_id": "USER_0001",
                "timestamp": "2024-01-01T12:00:00Z",
                "bert_classification": {
                    "prediction": "FRAUD",
                    "confidence": 85.5,
                    "fraud_score": 85.5,
                    "not_fraud_score": 14.5
                },
                "should_bypass": False,
                "message": "Classification completed"
            }
        }


class ReasoningResult(BaseModel):
    """Reasoning agent output."""
    action: str = Field(..., description="Recommended action: monitor, flag, or block")
    threshold: float = Field(..., ge=0.5, le=1.0, description="Adaptive threshold")
    reasoning: str
    risk_factors: List[str]
    detected_patterns: Dict[str, Any]


class ReasoningResponse(BaseModel):
    """Response schema for reasoning analysis."""
    user_id: Optional[str]
    timestamp: str
    bert_classification: BERTClassification
    reasoning_result: ReasoningResult
    message: str


class ReportSummary(BaseModel):
    """Report summary section."""
    executive_summary: str
    key_findings: List[str]
    recommended_action: str


class FraudReport(BaseModel):
    """Complete fraud detection report."""
    report_id: str
    user_id: Optional[str]
    timestamp: str
    status: str
    overall_risk_score: float
    adaptive_threshold: float
    summary: ReportSummary
    detailed_report: str


class FullDetectionResponse(BaseModel):
    """Complete fraud detection response."""
    user_id: Optional[str]
    timestamp: str
    pipeline_stage: str
    bert_classification: BERTClassification
    bypassed: bool
    reasoning_result: Optional[ReasoningResult]
    report: Optional[FraudReport]
    message: str


# ===== Logging Schemas =====

class AgentLog(BaseModel):
    """Agent action log entry."""
    timestamp: str
    agent_name: str
    user_id: Optional[str]
    input: Dict[str, Any]
    output: Dict[str, Any]
    processing_time_ms: float
    status: str


class AgentStatus(BaseModel):
    """Agent processing status."""
    agent_name: str
    status: str
    stage: str
    user_id: Optional[str]
    timestamp: str


# ===== Error Schemas =====

class ErrorResponse(BaseModel):
    """Error response schema."""
    error: str
    detail: str
    timestamp: str
    request_id: Optional[str] = None

