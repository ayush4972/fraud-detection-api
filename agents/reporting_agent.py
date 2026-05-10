"""
Reporting Agent Module
Generates comprehensive fraud reports based on analysis.
"""
import logging
import json
from typing import Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

class ReportingAgent:
    """
    Agent responsible for generating final fraud reports.
    """
    
    def __init__(self):
        """Initialize reporting agent."""
        logger.info("ReportingAgent initialized")

    def generate_report(self, activity_text: str, bert_classification: Dict[str, Any], reasoning_output: Dict[str, Any], user_id: str) -> Dict[str, Any]:
        """
        Generate a detailed fraud report combining all insights.
        
        Args:
            activity_text: Raw activity history text
            bert_classification: Output from BERT classifier
            reasoning_output: Output from Reasoning Agent (LLM)
            user_id: User identifier
            
        Returns:
            Dictionary containing the structured report
        """
        try:
            timestamp = datetime.now().isoformat()
            
            # Extract key metrics
            bert_score = bert_classification.get("fraud_score", 0.0)
            reasoning_score = reasoning_output.get("risk_score", 0.0)
            
            # Calculate combined risk score
            # Weighted average: 40% BERT, 60% Reasoning
            combined_score = (bert_score / 100.0 * 0.4) + (reasoning_score * 0.6)
            
            # Determine final status based on combined score
            if combined_score > 0.85:
                final_status = "BLOCKED"
                severity = "CRITICAL"
            elif combined_score > 0.65:
                final_status = "FLAGGED"
                severity = "HIGH"
            elif combined_score > 0.50:
                final_status = "MONITOR"
                severity = "MEDIUM"
            else:
                final_status = "APPROVED"
                severity = "LOW"
            
            report = {
                "report_id": f"RPT_{user_id}_{int(datetime.now().timestamp())}",
                "timestamp": timestamp,
                "user_id": user_id,
                "status": final_status,
                "overall_risk_score": round(combined_score, 4),
                "adaptive_threshold": 0.75,
                "summary": {
                    "executive_summary": self._generate_summary(user_id, final_status, severity, reasoning_output.get("key_factors", [])),
                    "key_findings": reasoning_output.get("key_factors", [])[:5],
                    "recommended_action": final_status
                },
                "detailed_report": f"Transaction analyzed. BERT score: {bert_score:.2f}%, LLM risk: {reasoning_score:.2f}. Final decision: {final_status}.",
                "final_decision": final_status,
                "severity_level": severity,
                "components": {
                    "bert_analysis": {
                        "score": bert_score,
                        "label": bert_classification.get("prediction", "UNKNOWN")
                    },
                    "reasoning_analysis": {
                        "risk_score": reasoning_score,
                        "key_factors": reasoning_output.get("key_factors", []),
                        "analyst_notes": reasoning_output.get("analysis", "")
                    }
                }
            }
            
            return report

        except Exception as e:
            logger.error(f"Error generating report: {str(e)}")
            return {
                "error": "Failed to generate report",
                "details": str(e)
            }

    def _generate_summary(self, user_id: str, status: str, severity: str, factors: list) -> str:
        """Generate a human-readable summary string."""
        factor_str = ", ".join(factors) if factors else "Unspecified anomalies"
        return (
            f"User {user_id} transaction flagged as {status} (Severity: {severity}). "
            f"Key risk drivers identified: {factor_str}."
        )
