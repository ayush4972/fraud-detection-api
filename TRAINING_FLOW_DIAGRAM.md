# Model Training Flow Diagram

```mermaid
flowchart TD
    %% Data Collection
    RawData[📊 Raw Dataset<br/>finetuning_dataset_FINAL.csv<br/>fraud_text_dataset.jsonl] --> Preprocess
    
    %% Data Preprocessing
    Preprocess[🔧 Data Preprocessing<br/>Text Cleaning<br/>Label Encoding<br/>Train/Val Split] --> BaseModel
    
    %% Base Model
    BaseModel[🤖 Base Model<br/>distilbert-base-uncased<br/>Pre-trained BERT Model] --> FineTune
    
    %% Fine-tuning
    FineTune[🎯 Fine-tuning with LoRA<br/>Parameter-Efficient Training<br/>LoRA Adapter Training] --> Evaluate
    
    %% Evaluation
    Evaluate[✅ Model Evaluation<br/>Accuracy Metrics<br/>Validation Check] --> SaveModel
    
    %% Model Saving
    SaveModel[💾 Save Model<br/>LoRA Adapter Weights<br/>Tokenizer<br/>Config Files] --> Deploy
    
    %% Deployment
    Deploy[🚀 Model Deployment<br/>final_fraud_model/<br/>Ready for Inference] --> End[✅ Production Ready]
    
    %% Styling
    classDef dataBox fill:#e3f2fd,stroke:#1976d2,stroke-width:2px,color:#000
    classDef processBox fill:#fff3e0,stroke:#f57c00,stroke-width:2px,color:#000
    classDef modelBox fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#000
    classDef deployBox fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px,color:#000
    
    class RawData,Preprocess dataBox
    class FineTune,Evaluate processBox
    class BaseModel,SaveModel,Deploy,End modelBox
```

## Training Pipeline Steps

### 1. **Raw Dataset** 📊
- **Input**: `finetuning_dataset_FINAL.csv` and `fraud_text_dataset.jsonl`
- Contains: Transaction texts with fraud/not-fraud labels

### 2. **Data Preprocessing** 🔧
- Text cleaning and normalization
- Label encoding (FRAUD: 1, NOT_FRAUD: 0)
- Train/Validation split
- Tokenization preparation

### 3. **Base Model** 🤖
- **Model**: `distilbert-base-uncased`
- Pre-trained BERT model from HuggingFace
- Provides foundation for fine-tuning

### 4. **Fine-tuning with LoRA** 🎯
- **Method**: Parameter-Efficient Fine-Tuning (PEFT)
- **Technique**: LoRA (Low-Rank Adaptation)
- Trains only adapter weights (not full model)
- Efficient and fast training process

### 5. **Model Evaluation** ✅
- Validation on test set
- Accuracy, Precision, Recall metrics
- Performance validation

### 6. **Save Model** 💾
- Saves LoRA adapter weights
- Saves tokenizer and configuration
- Output directory: `final_fraud_model/`

### 7. **Model Deployment** 🚀
- Model ready for inference
- Loaded by BERT Classifier Agent
- Used for real-time fraud detection

## Key Features

- ✅ **Efficient Training**: LoRA reduces training time and memory usage
- ✅ **Pre-trained Base**: Leverages DistilBERT's pre-trained knowledge
- ✅ **Lightweight**: Only adapter weights saved (small file size)
- ✅ **Production Ready**: Model can be loaded and used immediately





