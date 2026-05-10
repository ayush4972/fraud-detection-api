# FraudShield — System Architecture Design

## 1. Problem Statement

Traditional fraud detection systems rely on rigid, rule-based logic (e.g., "block if amount > $10,000"). Modern fraudsters bypass these rules easily. **FraudShield** solves this by using a **Multi-Agent AI Pipeline** that reads and understands the *context* of transactions — like a human analyst, but in real-time.

---

## 2. High-Level Architecture

```mermaid
flowchart LR
    subgraph Client["Client Layer"]
        AdminUI["Admin Dashboard<br/>(HTML/Jinja2)"]
        APIClient["API Consumer<br/>(REST)"]
    end

    subgraph Server["Application Layer (FastAPI)"]
        Gateway["API Gateway<br/>main.py"]
        Auth["Session Auth<br/>Admin Login"]
    end

    subgraph Agents["AI Agent Layer"]
        BERT["Agent 1:<br/>BERT Classifier<br/>(DistilBERT + LoRA)"]
        Reasoning["Agent 2:<br/>Reasoning Agent<br/>(Groq LLM)"]
        Reporting["Agent 3:<br/>Reporting Agent<br/>(Report Generator)"]
    end

    subgraph Data["Data Layer"]
        Dataset[(Test Dataset<br/>JSON)]
        Model[(Fine-tuned Model<br/>LoRA Adapter)]
        Logs[(Agent Logs)]
    end

    AdminUI --> Gateway
    APIClient --> Gateway
    Gateway --> Auth
    Gateway --> BERT
    BERT -->|Fraud Detected| Reasoning
    Reasoning -->|Malicious| Reporting
    BERT --> Dataset
    BERT --> Model
    Reasoning --> Dataset
    Reporting --> Logs
```

---

## 3. Pipeline Flow (Step-by-Step)

```mermaid
flowchart TD
    Input["📥 Transaction Input<br/>(User ID / Raw Text)"] --> LoadData["Load Data<br/>from Dataset"]
    LoadData --> Step1

    Step1["🤖 AGENT 1: BERT Classifier<br/>DistilBERT + LoRA<br/>Accuracy: 95.7%"]
    Step1 --> Decision1{Fraud Score ≥ 50%?}

    Decision1 -->|No — Safe| Approve["✅ APPROVED<br/>No further processing"]
    Decision1 -->|Yes — Suspicious| Step2

    Step2["🧠 AGENT 2: Reasoning Agent<br/>LLM via Groq API<br/>Analyzes Full History"]
    Step2 --> Decision2{Risk Level?}

    Decision2 -->|Score > 0.85| Block["🚫 BLOCK<br/>Transaction Denied"]
    Decision2 -->|Score 0.65–0.85| Flag["⚠️ FLAG<br/>Manual Review"]
    Decision2 -->|Score 0.50–0.65| Monitor["👁️ MONITOR<br/>Watch Activity"]

    Block --> Step3
    Flag --> Step3

    Step3["📋 AGENT 3: Reporting Agent<br/>Generates Fraud Report"]
    Step3 --> Report["📄 Final Report<br/>Stored for Admin"]

    style Step1 fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    style Step2 fill:#fff3e0,stroke:#f57c00,stroke-width:2px
    style Step3 fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    style Approve fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
    style Block fill:#ffebee,stroke:#c62828,stroke-width:2px
    style Flag fill:#fff8e1,stroke:#f9a825,stroke-width:2px
    style Monitor fill:#e0f7fa,stroke:#00838f,stroke-width:2px
```

---

## 4. Component Details

### 4.1 BERT Classifier (Agent 1)
| Property | Value |
|---|---|
| **Base Model** | `distilbert-base-uncased` |
| **Fine-Tuning** | LoRA (r=8, alpha=16) |
| **Trainable Params** | ~739K (1.09% of total) |
| **Training Data** | 5,000 records (4K train / 1K test) |
| **Accuracy** | **95.70%** |
| **MCC Score** | 0.9142 |
| **Input** | Raw transaction text |
| **Output** | Fraud/Not_Fraud + confidence score |
| **Bypass Threshold** | 50% (configurable) |
| **File** | `agents/bert_classifier.py` |

### 4.2 Reasoning Agent (Agent 2)
| Property | Value |
|---|---|
| **LLM Provider** | Groq API |
| **Model** | Llama3-70b / Qwen3-32b |
| **Input** | Activity history + BERT score |
| **Output** | Risk score, key factors, action |
| **Actions** | block / flag / monitor / approve |
| **File** | `agents/reasoning_agent.py` |

### 4.3 Reporting Agent (Agent 3)
| Property | Value |
|---|---|
| **Purpose** | Generate human-readable fraud reports |
| **Input** | BERT output + Reasoning output |
| **Output** | Structured report with severity level |
| **Risk Formula** | 40% BERT + 60% Reasoning |
| **File** | `agents/reporting_agent.py` |

---

## 5. Technology Stack

```mermaid
graph LR
    subgraph Frontend
        HTML["HTML5"]
        Jinja["Jinja2 Templates"]
        CSS["CSS"]
    end

    subgraph Backend
        FastAPI["FastAPI"]
        Uvicorn["Uvicorn Server"]
        Pydantic["Pydantic Schemas"]
    end

    subgraph AI["AI / ML"]
        PyTorch["PyTorch"]
        HF["HuggingFace Transformers"]
        PEFT["PEFT (LoRA)"]
        Groq["Groq API (LLM)"]
    end

    subgraph Storage
        JSON["JSON Dataset"]
        InMemory["In-Memory Store"]
    end

    Frontend --> Backend --> AI
    Backend --> Storage
```

| Layer | Technology |
|---|---|
| **Web Framework** | FastAPI + Uvicorn |
| **Templating** | Jinja2 |
| **Auth** | Session-based (Starlette) |
| **ML Framework** | PyTorch + HuggingFace Transformers |
| **Fine-Tuning** | PEFT (LoRA) with 8-bit Quantization (training only) |
| **LLM API** | Groq (Llama3 / Qwen3) |
| **Data Format** | JSON (test dataset), CSV (training) |
| **Storage** | In-memory (reports, blacklist) |

---

## 6. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/classify/bert` | BERT-only classification |
| `POST` | `/api/v1/classify/reasoning` | BERT + Reasoning Agent |
| `POST` | `/api/v1/classify/full` | Full pipeline (all 3 agents) |
| `GET` | `/api/v1/reports/user/{id}` | Get user fraud reports |
| `GET` | `/api/v1/logs/agent` | View agent action logs |
| `GET` | `/health` | Health check |

### Admin UI Routes
| Method | Route | Description |
|---|---|---|
| `GET` | `/admin/login` | Login page |
| `GET` | `/admin/dashboard` | Dashboard |
| `GET` | `/admin/classification` | Run classifications |
| `GET` | `/admin/reports` | View reports |
| `GET` | `/admin/blacklist` | Manage blocked users |

---

## 7. Directory Structure

```
FRAUDSHIELD/
├── agents/                    # AI Agent implementations
│   ├── __init__.py
│   ├── bert_classifier.py     # Agent 1: BERT
│   ├── reasoning_agent.py     # Agent 2: LLM Reasoning
│   └── reporting_agent.py     # Agent 3: Report Generator
├── api/
│   ├── main.py                # FastAPI app + all routes
│   ├── templates/             # Jinja2 HTML templates
│   │   ├── base.html
│   │   ├── login.html
│   │   ├── dashboard.html
│   │   ├── classification.html
│   │   ├── reports.html
│   │   └── blacklist.html
│   └── static/                # CSS/JS assets
├── config/
│   └── settings.py            # Pydantic settings (env vars)
├── core/
│   └── schemas.py             # API request/response models
├── Data/
│   ├── finetuning_dataset_FINAL.csv
│   ├── fraud_text_dataset.jsonl
│   └── test_dataset.json
├── final_fraud_model/         # Saved LoRA adapter weights
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── tokenizer.json
│   └── vocab.txt
├── prompts/                   # LLM prompt templates
├── utils/
│   ├── data_loader.py         # Dataset loading utility
│   └── logging.py             # Agent action logger
├── .env                       # Environment configuration
└── requirements.txt           # Python dependencies
```

---

## 8. Key Design Decisions

1. **Why Multi-Agent?** — Separating fast classification (BERT) from deep analysis (LLM) optimizes latency. 95%+ of legitimate transactions are approved instantly without touching the LLM.

2. **Why LoRA?** — Fine-tuning the full BERT model requires massive GPU memory. LoRA trains only 1.09% of parameters, making it efficient to train on free Colab GPUs.

3. **Why Groq?** — Groq provides the fastest LLM inference available (sub-second responses), crucial for real-time fraud detection.

4. **Why Text-Based?** — Unlike traditional structured-data fraud systems, our approach can detect fraud in unstructured data (emails, chat logs, transaction descriptions) where patterns are semantic, not numeric.
