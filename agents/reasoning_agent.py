"""
Reasoning Agent Module
Uses LLM (Groq) to analyze activity history for deeper fraud detection.
"""
import logging
import json
import time
from typing import Dict, Any, List, Optional
from groq import Groq
from config.settings import settings

logger = logging.getLogger(__name__)

class ReasoningAgent:
    """
    Agent responsible for deep analysis of suspicious activities using LLM.
    """
    
    def __init__(self):
        """Initialize the reasoning agent with Groq client."""
        try:
            # Check if API key is set, otherwise initialize client as None
            if not settings.GROQ_API_KEY:
                logger.warning("GROQ_API_KEY not set. Reasoning agent will run in local/mock mode.")
                self.client = None
            else:
                self.client = Groq(api_key=settings.GROQ_API_KEY)
                logger.info("ReasoningAgent initialized with Groq client.")
        except Exception as e:
            logger.error(f"Failed to initialize Groq client: {str(e)}")
            self.client = None

    def reason_and_tune_threshold(self, activity_text: str, initial_score: float, initial_label: str) -> Dict[str, Any]:
        """
        Analyze activity history to confirm fraud and tune risk threshold.
        
        Args:
            activity_text: History of user activities
            initial_score: Fraud score from BERT (0-100)
            initial_label: Prediction from BERT ("FRAUD" or "NOT_FRAUD")
            
        Returns:
            Dictionary containing analysis results and recommended action
        """
        # If no client (or no key), return mock response for safety
        if not self.client:
            return self._get_mock_response(initial_score, initial_label)

        try:
            # Construct prompt for the LLM
            system_prompt = (
                "You are an expert fraud detection analyst. Your task is to analyze a user's activity history "
                "to determine if their recent behavior is fraudulent. "
                "You must output JSON only."
            )
            
            user_prompt = f"""
            Analyze the following user activity history. The initial automated system flagged this user with:
            - Label: {initial_label}
            - Fraud Score: {initial_score:.2f}%
            
            ACTIVITY HISTORY:
            {activity_text}
            
            Task:
            1. Identify suspicious patterns (IP changes, location jumps, large amounts, rapid transactions).
            2. Determine if this looks like a false positive or actual fraud.
            3. Assign a risk score (0.0 to 1.0).
            4. Recommend an action: "block", "flag", "monitor", or "approve".
            
            Output JSON format:
            {{
                "analysis": "Brief explanation of findings...",
                "key_factors": ["Factor 1", "Factor 2"],
                "risk_score": 0.85,
                "action": "block"
            }}
            """
            
            # Call Groq API
            completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model=settings.REASONING_MODEL,
                temperature=0.1,
                response_format={"type": "json_object"}
            )
            
            response_content = completion.choices[0].message.content
            result = json.loads(response_content)
            
            return {
                "analysis": result.get("analysis", "Analysis completed."),
                "key_factors": result.get("key_factors", []),
                "risk_score": float(result.get("risk_score", 0.5)),
                "action": result.get("action", "monitor").lower(),
                "threshold": 0.75,
                "reasoning": result.get("analysis", "Analysis completed."),
                "risk_factors": result.get("key_factors", []),
                "detected_patterns": {"patterns_analyzed": len(result.get("key_factors", [])), "risk_level": result.get("action", "monitor")}
            }
            
        except Exception as e:
            logger.error(f"Error in reasoning agent: {str(e)}")
            # Fallback to safe default based on initial BERT score
            return self._get_fallback_response(initial_score)

    def _get_mock_response(self, score: float, label: str) -> Dict[str, Any]:
        """Return a mock response when API key is missing."""
        logger.info("Generating mock reasoning response")
        is_high_risk = score > 80 or label == "FRAUD"
        action = "flag" if is_high_risk else "monitor"
        return {
            "analysis": "Mock Analysis: System running without Groq API key. Defaulting based on BERT score.",
            "key_factors": ["Missing API Key", "High BERT Score" if is_high_risk else "Low BERT Score"],
            "risk_score": score / 100.0,
            "action": action,
            "threshold": 0.75,
            "reasoning": "Based on BERT score analysis",
            "risk_factors": ["Missing API Key", "High BERT Score" if is_high_risk else "Low BERT Score"],
            "detected_patterns": {"patterns_analyzed": 0, "risk_level": action}
        }

    def _get_fallback_response(self, score: float) -> Dict[str, Any]:
        """Return a fallback response on error."""
        action = "flag" if score > 50 else "monitor"
        return {
            "analysis": "Error during analysis using LLM. Reverting to initial risk assessment.",
            "key_factors": ["System Error during LLM call"],
            "risk_score": score / 100.0,
            "action": action,
            "threshold": 0.75,
            "reasoning": "Fallback to BERT score analysis due to LLM error",
            "risk_factors": ["System Error during LLM call"],
            "detected_patterns": {"error": "LLM call failed", "risk_level": action}
        }
