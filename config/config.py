import os
import yaml
from pathlib import Path

class Config:
    def __init__(self, config_path=None):
        if config_path is None:
            # Default to default_config.yaml in the same directory
            config_path = Path(__file__).parent / "default_config.yaml"
        
        self.config = self._load_config(config_path)

    def _load_config(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")
        
        with open(path, "r") as f:
            return yaml.safe_load(f)

    def get(self, key, default=None):
        keys = key.split(".")
        value = self.config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

# Global instance
config_instance = Config()

def get_config(key, default=None):
    return config_instance.get(key, default)
