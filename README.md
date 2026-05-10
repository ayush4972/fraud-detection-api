# FraudShield

**FraudShield** is a modern, Multi-Agent AI Pipeline designed to detect software and financial fraud in real-time. Unlike traditional rigid, rule-based systems, FraudShield leverages advanced Natural Language Processing (NLP) and Large Language Models (LLMs) to understand the semantic context of transactions, activity history, and unstructured data.

---

## 🚀 Key Features

- **Real-Time Performance**: A fine-tuned DistilBERT model provides lightning-fast initial classification. Legitimate transactions are approved instantly with minimal latency.
- **Deep Contextual Analysis**: When suspicious activity is detected, a secondary Reasoning Agent (powered by Groq/LLMs) analyzes the user's entire activity history for anomalies (e.g., IP jumps, device changes).
- **Adaptive Risk Thresholding**: Dynamically adjusts fraud risk thresholds based on the context and severity of detected patterns.
- **Multi-Agent Architecture**: 
  - **Agent 1 (BERT Classifier)**: Fast, initial fraud detection.
  - **Agent 2 (Reasoning Agent)**: Deep pattern analysis and risk assessment.
  - **Agent 3 (Reporting Agent)**: Generates human-readable, structured fraud reports.
- **Efficient Fine-Tuning**: Uses Parameter-Efficient Fine-Tuning (PEFT) with LoRA to train the BERT model efficiently.

---

## 🧠 Architecture Overview

The system operates in a fast-path / deep-analysis architecture:

1. **Input**: A new transaction or text input arrives.
2. **Fast Path (BERT)**: The text is immediately analyzed by a fine-tuned `distilbert-base-uncased` model. 
   - If the fraud score is `< 50%`, the transaction is **Approved** immediately.
   - If the fraud score is `≥ 50%`, it triggers the deep analysis layer.
3. **Deep Analysis (Reasoning Agent)**: The LLM retrieves the full activity history of the user to detect complex fraud patterns.
4. **Adaptive Thresholding**: Based on the combined analysis, a final risk score determines the action:
   - **Block** (Score > 0.85)
   - **Flag** for manual review (Score 0.65 - 0.85)
   - **Monitor** (Score 0.50 - 0.65)
5. **Reporting**: The Reporting Agent compiles the findings into a clear, actionable summary for admins.

*(See `SYSTEM_ARCHITECTURE.md` and `ARCHITECTURE_DIAGRAM.md` for detailed flowcharts and metrics.)*

---

## 🛠️ Technology Stack

- **Backend Framework**: FastAPI, Uvicorn, Pydantic
- **AI & Machine Learning**: PyTorch, HuggingFace Transformers, PEFT (LoRA)
- **LLM Provider**: Groq API (Llama3 / Qwen3)
- **Frontend / Dashboard**: HTML5, CSS, Jinja2 Templates
- **Data Management**: Pandas, Scikit-learn, JSON/CSV datastores

---

## 📁 Project Structure

```text
FRAUDSHIELD/
├── agents/                    # AI Agent implementations (BERT, Reasoning, Reporting)
├── api/                       # FastAPI application, routes, and Jinja2 templates
├── config/                    # Configuration and environment settings
├── core/                      # Pydantic schemas and core logic
├── Data/                      # Datasets for fine-tuning and testing
├── final_fraud_model/         # Saved LoRA adapter weights and tokenizer
├── logs/                      # Application and agent logs
├── prompts/                   # LLM prompt templates for the Reasoning Agent
├── utils/                     # Helper utilities (data loading, custom logging)
└── requirements.txt           # Python dependencies
```

---

## ⚙️ Getting Started

### 1. Prerequisites
Ensure you have Python 3.9+ installed.

### 2. Installation
Clone the repository and install the required dependencies:

```bash
git clone <repository-url>
cd FRAUDSHIELD
pip install -r requirements.txt
```

### 3. Environment Variables
Create a `.env` file in the root directory and configure your keys:
```env
GROQ_API_KEY=your_groq_api_key_here
# Add other necessary variables
```

### 4. Running the Application
Start the FastAPI server:
```bash
uvicorn api.main:app --reload
```

The application will be available at `http://localhost:8000`. 
- **API Docs**: `http://localhost:8000/docs`
- **Admin Dashboard**: `http://localhost:8000/admin/login`

---

## 📊 Model Training

The DistilBERT model is fine-tuned using LoRA to ensure high efficiency and low memory overhead. The training pipeline involves:
1. Loading and preprocessing data from `Data/finetuning_dataset_FINAL.csv`.
2. Applying LoRA adapters to the base DistilBERT model.
3. Evaluating and saving the adapter weights to `final_fraud_model/`.

*(See `TRAINING_FLOW_DIAGRAM.md` for more details on the training pipeline.)*
