"""
Data loader utility for loading user transaction and activity history from dataset.
"""
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
from config.settings import settings

logger = logging.getLogger(__name__)


class DataLoader:
    """Utility class for loading user data from test dataset."""
    
    def __init__(self, dataset_path: Optional[str] = None):
        """
        Initialize data loader.
        
        Args:
            dataset_path: Path to test dataset JSON file. Defaults to config settings.
        """
        if dataset_path:
            self.dataset_path = Path(dataset_path).resolve()
        else:
            project_root = Path(__file__).resolve().parent.parent
            self.dataset_path = project_root / settings.TEST_DATASET_PATH
            self.dataset_path = self.dataset_path.resolve()
        
        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found at: {self.dataset_path}\n"
                f"Current working directory: {Path.cwd()}"
            )
        
        self._dataset_cache: Optional[list] = None
        logger.info(f"DataLoader initialized with dataset: {self.dataset_path}")
    
    def _load_dataset(self) -> list:
        """Load and cache the dataset."""
        if self._dataset_cache is None:
            logger.info(f"Loading dataset from {self.dataset_path}...")
            with open(self.dataset_path, 'r', encoding='utf-8') as f:
                self._dataset_cache = json.load(f)
            logger.info(f"Dataset loaded: {len(self._dataset_cache)} entries")
        return self._dataset_cache
    
    def get_user_data(self, user_id: str) -> Tuple[str, str]:
        """
        Get transaction text and activity history for a user.
        
        Args:
            user_id: User identifier (e.g., "USER_0000")
            
        Returns:
            Tuple of (transaction_text, activity_history)
            
        Raises:
            ValueError: If user_id is not found in dataset
        """
        dataset = self._load_dataset()
        
        # Find user in dataset
        user_entry = None
        for entry in dataset:
            if entry.get("user_id") == user_id:
                user_entry = entry
                break
        
        if user_entry is None:
            raise ValueError(
                f"User '{user_id}' not found in dataset. "
                f"Available users: {[e.get('user_id') for e in dataset[:10]]}..."
            )
        
        # Extract transaction text and activity history
        transaction_text = user_entry.get("transaction", {}).get("text", "")
        activity_history = user_entry.get("activity_history", {}).get("text", "")
        
        if not transaction_text:
            raise ValueError(f"No transaction text found for user '{user_id}'")
        if not activity_history:
            raise ValueError(f"No activity history found for user '{user_id}'")
        
        logger.debug(f"Loaded data for user {user_id}: transaction={len(transaction_text)} chars, history={len(activity_history)} chars")
        
        return transaction_text, activity_history
    
    def get_transaction_text(self, user_id: str) -> str:
        """
        Get only transaction text for a user (for BERT).
        
        Args:
            user_id: User identifier
            
        Returns:
            Transaction text string
        """
        transaction_text, _ = self.get_user_data(user_id)
        return transaction_text
    
    def get_activity_history(self, user_id: str) -> str:
        """
        Get only activity history for a user (for reasoning/reporting agents).
        
        Args:
            user_id: User identifier
            
        Returns:
            Activity history text string
        """
        _, activity_history = self.get_user_data(user_id)
        return activity_history
    
    def list_users(self) -> list:
        """
        Get list of all user IDs in the dataset.
        
        Returns:
            List of user IDs
        """
        dataset = self._load_dataset()
        return [entry.get("user_id") for entry in dataset if entry.get("user_id")]


# Global data loader instance
data_loader = DataLoader()

