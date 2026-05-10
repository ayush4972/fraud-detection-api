"""
Prompt templates for the reporting agent (Agent 2)
"""

SYSTEM_PROMPT = """You are a professional security analyst writing fraud detection reports for banking operations.
Your reports are clear, concise, and actionable. You focus on facts, evidence, and specific risk indicators.
Maintain a professional tone while being direct and unambiguous.
Structure your reports with clear sections: executive summary, key findings, recommended action, and justification."""


def construct_report_prompt(
    activity_history: str,
    bert_classification: dict,
    reasoning_output: dict,
    user_id: str
) -> str:
    """
    Construct the report generation prompt.
    
    Args:
        activity_history: Full activity history text
        bert_classification: BERT classification results
        reasoning_output: Reasoning agent output
        user_id: User identifier
        
    Returns:
        Formatted prompt string
    """
    
    prompt = f"""Generate a professional, structured fraud detection report based on the following analysis:

**User ID:** {user_id}

**BERT Classification:**
- Prediction: {bert_classification['prediction']}
- Fraud Score: {bert_classification['fraud_score']:.2f}%
- Confidence: {bert_classification['confidence']:.2f}%

**Agent 1 Analysis:**
- Action Recommended: {reasoning_output['action'].upper()}
- Adaptive Threshold: {reasoning_output['threshold']:.2f}
- Reasoning: {reasoning_output['reasoning']}
- Risk Factors: {', '.join(reasoning_output['risk_factors'])}

**Activity Summary:**
{activity_history[:500]}{'...' if len(activity_history) > 500 else ''}

**Task:** Generate a concise, professional report with the following structure:

1. **Executive Summary** (2-3 sentences summarizing the situation and recommended action)
2. **Key Findings** (bullet points highlighting critical evidence)
3. **Recommended Action** (clear directive based on risk level)
4. **Justification** (brief explanation of why this action is warranted)

**Guidelines:**
- Be factual and evidence-based
- Use professional banking/security terminology
- Highlight specific anomalies (IPs, locations, devices, timing)
- Provide actionable insights
- Keep total report length under 300 words

Write the complete report in natural language suitable for banking security team review."""
    
    return prompt


def get_system_prompt() -> str:
    """Get the system prompt for the reporting agent."""
    return SYSTEM_PROMPT

