"""
Prompt templates for the reasoning agent (Agent 1)
"""

SYSTEM_PROMPT = """You are an expert fraud detection system specializing in banking transaction analysis. 
Your role is to analyze user activity patterns, detect anomalies, and make precise decisions about fraud risk.
You consider factors like IP addresses, geographic location, device changes, transaction velocity, amount patterns, and time anomalies.
Always provide clear, evidence-based reasoning for your decisions."""


def construct_reasoning_prompt(
    activity_text: str,
    bert_score: float,
    bert_label: str,
    patterns: dict
) -> str:
    """
    Construct the reasoning prompt for GPT.
    
    Args:
        activity_text: Full activity history text
        bert_score: Initial BERT fraud score
        bert_label: Initial BERT prediction label
        patterns: Detected activity patterns
        
    Returns:
        Formatted prompt string
    """
    
    prompt = f"""You are a fraud detection specialist analyzing user activity patterns. 

**Initial BERT Classification:**
- Label: {bert_label}
- Fraud Score: {bert_score:.2f}%

**Activity Context:**
{activity_text}

**Detected Patterns:**
- IP Anomalies: {patterns.get('ip_anomalies', []) if patterns.get('ip_anomalies') else 'None'}
- Geo Anomalies: {patterns.get('geo_anomalies', []) if patterns.get('geo_anomalies') else 'None'}
- Device Changes: {patterns.get('device_changes', []) if patterns.get('device_changes') else 'None'}
- Transaction Velocity: {patterns.get('transaction_velocity', []) if patterns.get('transaction_velocity') else 'Normal'}
- Amount Anomalies: {patterns.get('amount_anomalies', []) if patterns.get('amount_anomalies') else 'None'}
- Time Anomalies: {patterns.get('time_anomalies', []) if patterns.get('time_anomalies') else 'None'}

**Task:** Analyze the activity context thoroughly and provide:

1. **Adaptive Threshold**: A threshold between 0.5 and 1.0 that reflects the actual fraud risk
2. **Final Action**: One of: MONITOR, FLAG, or BLOCK
3. **Reasoning**: 2-3 sentences explaining your decision with specific evidence
4. **Risk Factors**: List 3-5 key risk indicators you identified from the patterns

**Decision Criteria:**
- MONITOR: Suspicious but low confidence (threshold 0.5-0.7). User activity shows minor anomalies but no clear fraud indicators.
- FLAG: High suspicion, needs review (threshold 0.7-0.85). Multiple suspicious patterns detected requiring manual review.
- BLOCK: Clear fraud patterns, high confidence (threshold > 0.85). Strong evidence of fraudulent activity requiring immediate action.

**Important Guidelines:**
- Be specific about which patterns led to your decision
- Consider both individual patterns and their combinations
- Geographic, device, and time anomalies are particularly significant
- Transaction velocity and amounts should be evaluated in context

Respond in this EXACT JSON format (no markdown, no code blocks):
{{
    "adaptive_threshold": <float between 0.5-1.0>,
    "action": "MONITOR|FLAG|BLOCK",
    "reasoning": "<your detailed reasoning here>",
    "risk_factors": ["specific factor 1", "specific factor 2", "specific factor 3"]
}}"""
    
    return prompt


def get_system_prompt() -> str:
    """Get the system prompt for the reasoning agent."""
    return SYSTEM_PROMPT

