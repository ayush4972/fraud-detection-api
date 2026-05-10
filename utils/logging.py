"""
Logging utilities for the fraud detection system
"""
import sys
from pathlib import Path

# Add parent directory to path for imports
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import logging
import json
import os
from datetime import datetime
from typing import Dict, Any, Optional
from config.settings import settings


class AgentLogger:
    """Logger for agent actions and system events."""
    
    def __init__(self):
        """Initialize the logger."""
        self.setup_logging()
        self.agent_logs = []
    
    def setup_logging(self):
        """Setup logging configuration."""
        # Ensure log directory exists
        os.makedirs(settings.LOG_DIR, exist_ok=True)
        
        # Configure root logger
        logging.basicConfig(
            level=getattr(logging, settings.LOG_LEVEL),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(
                    os.path.join(settings.LOG_DIR, settings.LOG_FILE)
                ),
                logging.StreamHandler()
            ]
        )
    
    def log_agent_action(
        self,
        agent_name: str,
        user_id: str,
        input_data: Dict[str, Any],
        output_data: Dict[str, Any],
        processing_time: float,
        status: str = "success"
    ):
        """
        Log an agent action.
        
        Args:
            agent_name: Name of the agent
            user_id: User identifier
            input_data: Input data dictionary
            output_data: Output data dictionary
            processing_time: Processing time in milliseconds
            status: Status of the action (success, error, etc.)
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "agent_name": agent_name,
            "user_id": user_id,
            "input": input_data,
            "output": output_data,
            "processing_time_ms": round(processing_time, 2),
            "status": status
        }
        
        # Store in memory
        self.agent_logs.append(log_entry)
        
        # Write to file
        log_file = os.path.join(
            settings.LOG_DIR,
            f"agent_actions_{datetime.now().strftime('%Y%m%d')}.log"
        )
        
        try:
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(log_entry) + '\n')
        except Exception as e:
            logging.error(f"Failed to write log entry: {str(e)}")
        
        logging.info(f"Agent {agent_name} action logged for user {user_id}")
    
    def get_recent_logs(self, limit: int = 100) -> list:
        """
        Get recent agent logs.
        
        Args:
            limit: Maximum number of logs to return
            
        Returns:
            List of recent log entries
        """
        return self.agent_logs[-limit:] if len(self.agent_logs) > limit else self.agent_logs
    
    def get_logs_by_user(self, user_id: str) -> list:
        """
        Get logs for a specific user.
        
        Args:
            user_id: User identifier
            
        Returns:
            List of log entries for the user
        """
        return [log for log in self.agent_logs if log.get("user_id") == user_id]


# Global logger instance
agent_logger = AgentLogger()

