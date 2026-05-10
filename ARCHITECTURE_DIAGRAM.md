# Multi-Agent Fraud Risk Management System - Architecture Flow Diagram

```mermaid
flowchart TD
    %% Input
    CurrentTx[Current Transaction<br/>Live Transaction Text] --> BERT
    ActivityHistory[(Activity History<br/>Past Activities<br/>Stored Separately)]
    
    %% BERT Classifier - Only processes current transaction
    BERT[BERT Classifier<br/>Fine-tuned DistilBERT<br/>Analyzes: Current Transaction Only<br/>⚡ Fast Real-time Processing] --> BERTDecision{BERT Output}
    
    %% BERT Decision
    BERTDecision -->|Not Fraud<br/>or Score < 50%| Approved1[Transaction Approved<br/>✅ No Further Analysis]
    BERTDecision -->|Fraud<br/>Score ≥ 50%| Reasoning
    
    %% Reasoning Agent - Only triggered if fraud detected
    Reasoning[Reasoning Agent<br/>GPT-based Analysis<br/>Analyzes: Full Activity History<br/>Pattern Detection] --> Threshold
    ActivityHistory -.->|Accessed Only If<br/>Fraud Detected| Reasoning
    
    %% Adaptive Thresholding
    Threshold[Adaptive Thresholding Layer<br/>Risk Assessment<br/>Threshold: 0.5 - 1.0] --> RiskDecision{Risk Level}
    
    %% Risk Decision
    RiskDecision -->|High Risk<br/>Threshold > 0.85| Block[Block Transaction]
    RiskDecision -->|Medium Risk<br/>Threshold 0.7-0.85| Flag[Flag for Review]
    RiskDecision -->|Low Risk<br/>Threshold 0.5-0.7| Monitor[Monitor Activity]
    
    %% Styling - Simple and clean
    classDef processBox fill:#e3f2fd,stroke:#1976d2,stroke-width:2px,color:#000
    classDef decisionBox fill:#fff3e0,stroke:#f57c00,stroke-width:2px,color:#000
    classDef actionBox fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#000
    classDef dataBox fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px,color:#000
    
    class CurrentTx,BERT,Reasoning,Threshold processBox
    class BERTDecision,RiskDecision decisionBox
    class Approved1,Block,Flag,Monitor actionBox
    class ActivityHistory dataBox
```

## Process Flow Explanation

### 1. **Input Separation**
- **Current Transaction**: Live transaction text (analyzed immediately by BERT)
- **Activity History**: Past activities stored separately (only accessed if fraud detected)
- **Design Rationale**: Separating current transaction from history enables fast real-time processing

### 2. **BERT Classifier** ⚡ Fast Path
- **Input**: Current transaction text only (not activity history)
- **Purpose**: Fast initial fraud detection for real-time transactional scenarios
- **Processing**: Fine-tuned DistilBERT model analyzes only the live transaction
- **Output**: Fraud prediction and confidence score (0-100%)
- **Decision**: 
  - If "Not Fraud" OR fraud score < 50% → **Transaction Approved** (no further processing, minimal delay)
  - If "Fraud" AND fraud score ≥ 50% → Proceed to Reasoning Agent (deeper analysis)

### 3. **Reasoning Agent** 🔍 Deep Analysis (Only if Fraud Detected)
- **Trigger**: Only activated when BERT detects fraud (score ≥ 50%)
- **Input**: Full activity history (past activities, IPs, locations, devices, timestamps)
- **Purpose**: GPT-based analysis of activity patterns and context
- **Analysis**: Detects anomalies in:
  - IP address changes
  - Geographic location jumps
  - Device changes
  - Transaction velocity
  - Amount patterns
  - Time anomalies
- **Output**: Provides reasoning and risk assessment for adaptive thresholding

### 4. **Adaptive Thresholding Layer**
- **Purpose**: Dynamically adjusts fraud risk threshold based on activity context
- **Threshold Range**: 0.5 to 1.0 (adaptive based on detected patterns)
- **Risk Assessment**: Evaluates combined evidence from BERT classification and pattern analysis

### 5. **Final Actions**
- **High Risk (Threshold > 0.85)**: Block Transaction - Immediate action required
- **Medium Risk (Threshold 0.7-0.85)**: Flag for Review - Manual review needed
- **Low Risk (Threshold 0.5-0.7)**: Monitor Activity - Continue monitoring
- **Not Fraud**: Transaction Approved - No action needed

## Key Features

- ✅ **Real-Time Performance**: BERT analyzes only current transaction for fast processing (minimal delay for legitimate transactions)
- ✅ **Conditional Deep Analysis**: Activity history is only accessed when fraud is detected, optimizing resource usage
- ✅ **Multi-Agent Architecture**: Specialized agents for fast classification and deep reasoning
- ✅ **Adaptive Thresholding**: Dynamic risk assessment based on context and patterns
- ✅ **Pattern Detection**: Identifies IP, geographic, device, and time anomalies from activity history
- ✅ **Handles Edge Cases**: Catches fraud even when current transaction appears legitimate but previous activities were fraudulent
- ✅ **Efficient Design**: Separates fast-path (BERT) from deep analysis (Reasoning Agent) to minimize latency in real-time scenarios

