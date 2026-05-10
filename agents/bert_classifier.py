"""
BERT Classifier Agent for Initial Fraud Detection
"""
import sys
from pathlib import Path

# Add parent directory to path for imports
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, AutoConfig
from peft import PeftModel
import logging
from typing import Dict
from config.settings import settings

logger = logging.getLogger(__name__)


class BERTClassifier:
    """
    Fine-tuned BERT model for preliminary fraud classification.
    Uses LoRA adapter loaded on distilbert-base-uncased.
    """
    
    def __init__(self, model_path: str = None):
        """
        Initialize the BERT classifier.
        
        Args:
            model_path: Path to the fine-tuned model directory. 
                       Defaults to config settings.
        """
        # Get absolute path to model directory
        if model_path:
            self.model_path = Path(model_path).resolve()
        else:
            # Resolve relative to project root
            self.model_path = Path(__file__).resolve().parent.parent / settings.BERT_MODEL_PATH
            self.model_path = self.model_path.resolve()
        
        # Convert to string for PEFT
        model_path_str = str(self.model_path)
        
        # Verify path exists
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model directory not found at: {model_path_str}\n"
                f"Current working directory: {Path.cwd()}"
            )
        
        logger.info(f"Loading BERT model from: {model_path_str}")
        
        # Device selection safe for Mac
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            logger.info("Using MPS (Apple Silicon) acceleration")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            logger.info("Using CUDA acceleration")
        else:
            self.device = torch.device("cpu")
            logger.info("Using CPU")
            
        # Load base model configuration
        logger.info(f"Loading base model '{settings.BERT_BASE_MODEL}' (will download if not cached)...")
        config = AutoConfig.from_pretrained(settings.BERT_BASE_MODEL)
        
        # Load the base model (force float32 to avoid bitsandbytes issues on Mac)
        base_model = AutoModelForSequenceClassification.from_pretrained(
            settings.BERT_BASE_MODEL,
            config=config,
            torch_dtype=torch.float32
        )
        logger.info("Base model loaded successfully")
        
        # Load the LoRA adapter
        logger.info(f"Loading LoRA adapter from local directory...")
        try:
            # Use standard PEFT loading which handles the config merging automatically
            # We explicitly pass is_trainable=False to avoid gradient issues
            self.model = PeftModel.from_pretrained(
                base_model, 
                model_path_str, 
                is_trainable=False
            )
            logger.info("Adapter weights loaded successfully via from_pretrained")
            
        except Exception as e:
            logger.warning(f"Standard loading failed: {e}. Attempting manual legacy load...")
            import json
            from peft import LoraConfig
            
            # Load config manually
            config_path = self.model_path / "adapter_config.json"
            with open(config_path, 'r') as f:
                config_dict = json.load(f)
            
            filtered_config = {
                'r': config_dict.get('r', 8),
                'lora_alpha': config_dict.get('lora_alpha', 16),
                'lora_dropout': config_dict.get('lora_dropout', 0.1),
                'target_modules': config_dict.get('target_modules', ['v_lin', 'q_lin']),
                'bias': config_dict.get('bias', 'none'),
                'task_type': config_dict.get('task_type', 'SEQ_CLS'),
                'modules_to_save': config_dict.get('modules_to_save', ['classifier', 'score'])
            }
            peft_config = LoraConfig(**filtered_config)
            self.model = PeftModel(base_model, peft_config)
            
            # Try to load weights
            adapter_path = self.model_path / "adapter_model.bin"
            if not adapter_path.exists():
                adapter_path = self.model_path / "adapter_model.safetensors"
                
            if adapter_path.exists():
                if str(adapter_path).endswith('.safetensors'):
                    from safetensors.torch import load_file
                    state_dict = load_file(str(adapter_path))
                else:
                    state_dict = torch.load(str(adapter_path), map_location=self.device)
                
                # Filter state dict keys if needed (remove base_model prefix)
                new_state_dict = {}
                for k, v in state_dict.items():
                    new_key = k.replace("base_model.model.", "")
                    new_state_dict[new_key] = v
                    
                self.model.load_state_dict(new_state_dict, strict=False)
                logger.info("Adapter weights loaded manually")
            else:
                logger.error("Could not find adapter model file!")

        self.model.to(self.device)
        self.model.eval()
        
        # Load tokenizer from local directory
        logger.info(f"Loading tokenizer from local directory...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path_str, local_files_only=True)
        
        # Label mappings
        self.id2label = {0: "NOT_FRAUD", 1: "FRAUD"}
        self.label2id = {"NOT_FRAUD": 0, "FRAUD": 1}
        
        logger.info("BERT model loaded successfully")
    
    def classify(self, text: str) -> Dict:
        """
        Classify a single text instance.
        
        Args:
            text: Input transaction text to classify
            
        Returns:
            Dictionary containing prediction, score, and confidence
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=settings.MAX_SEQUENCE_LENGTH,
            padding="max_length",
            return_tensors="pt"
        ).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            
        # Get predictions
        predicted_id = torch.argmax(logits, dim=-1).item()
        predicted_label = self.id2label[predicted_id]
        confidence = probabilities[0][predicted_id].item()
        
        # Convert to percentage
        fraud_score = probabilities[0][self.label2id["FRAUD"]].item() * 100
        not_fraud_score = probabilities[0][self.label2id["NOT_FRAUD"]].item() * 100
        
        result = {
            "prediction": predicted_label,
            "confidence": confidence * 100,
            "fraud_score": fraud_score,
            "not_fraud_score": not_fraud_score
        }
        
        logger.debug(f"Classification: {predicted_label} (confidence: {confidence*100:.2f}%)")
        return result
    
    def should_bypass(self, classification: Dict) -> bool:
        """
        Determine if user should be bypassed based on classification.
        
        Args:
            classification: Result from classify() method
            
        Returns:
            True if should bypass (not fraud OR fraud score < threshold)
        """
        is_fraud = classification["prediction"] == "FRAUD"
        fraud_score = classification["fraud_score"]
        
        # Bypass if not fraud OR if fraud score is less than threshold
        should_bypass = not is_fraud or fraud_score < settings.BERT_BYPASS_THRESHOLD
        
        logger.debug(f"Bypass decision: {should_bypass} (is_fraud={is_fraud}, score={fraud_score:.2f})")
        return should_bypass

