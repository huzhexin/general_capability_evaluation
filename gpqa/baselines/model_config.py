"""
Model configuration management system.
Supports custom model URLs, names, and API keys.
"""

import json
import os
from typing import Dict, Optional, List
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class ModelConfig:
    """Configuration for a single model."""
    name: str
    api_type: str  # 'openai', 'anthropic', or 'custom'
    api_key: str
    base_url: Optional[str] = None  # For custom endpoints
    model_id: Optional[str] = None  # The actual model ID to use in API calls

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> 'ModelConfig':
        """Create from dictionary."""
        return cls(**data)


class ModelConfigManager:
    """Manages model configurations."""

    DEFAULT_CONFIG_PATH = "model_configs.json"

    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        """Initialize the configuration manager.

        Args:
            config_path: Path to the configuration file.
        """
        self.config_path = config_path
        self.configs: Dict[str, ModelConfig] = {}
        self._load_configs()

    def _load_configs(self):
        """Load configurations from file."""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r') as f:
                    data = json.load(f)
                    for name, config_data in data.items():
                        self.configs[name] = ModelConfig.from_dict(config_data)
                print(f"Loaded {len(self.configs)} model configurations from {self.config_path}")
            except Exception as e:
                print(f"Error loading configurations: {e}")
                self.configs = {}
        else:
            self.configs = {}

    def _save_configs(self):
        """Save configurations to file."""
        with open(self.config_path, 'w') as f:
            data = {name: config.to_dict() for name, config in self.configs.items()}
            json.dump(data, f, indent=2)
        print(f"Saved configurations to {self.config_path}")

    def add_model(self, name: str, api_type: str, api_key: str,
                  base_url: Optional[str] = None, model_id: Optional[str] = None):
        """Add or update a model configuration.

        Args:
            name: Model name (e.g., 'gpt-4', 'my-custom-model')
            api_type: API type ('openai', 'anthropic', or 'custom')
            api_key: API key for the model
            base_url: Base URL for custom endpoints
            model_id: The actual model ID to use in API calls (if different from name)
        """
        if model_id is None:
            model_id = name

        self.configs[name] = ModelConfig(
            name=name,
            api_type=api_type,
            api_key=api_key,
            base_url=base_url,
            model_id=model_id
        )
        self._save_configs()
        print(f"Added/updated model configuration: {name}")

    def get_model(self, name: str) -> Optional[ModelConfig]:
        """Get a model configuration by name.

        Args:
            name: Model name

        Returns:
            ModelConfig if found, None otherwise
        """
        return self.configs.get(name)

    def list_models(self) -> List[str]:
        """List all configured model names.

        Returns:
            List of model names
        """
        return list(self.configs.keys())

    def remove_model(self, name: str) -> bool:
        """Remove a model configuration.

        Args:
            name: Model name

        Returns:
            True if removed, False if not found
        """
        if name in self.configs:
            del self.configs[name]
            self._save_configs()
            print(f"Removed model configuration: {name}")
            return True
        return False

    def export_config(self, output_path: str):
        """Export current configurations to a file.

        Args:
            output_path: Path to export to
        """
        with open(output_path, 'w') as f:
            data = {name: config.to_dict() for name, config in self.configs.items()}
            json.dump(data, f, indent=2)
        print(f"Exported configurations to {output_path}")

    def import_config(self, input_path: str):
        """Import configurations from a file.

        Args:
            input_path: Path to import from
        """
        try:
            with open(input_path, 'r') as f:
                data = json.load(f)
                for name, config_data in data.items():
                    self.configs[name] = ModelConfig.from_dict(config_data)
            self._save_configs()
            print(f"Imported {len(self.configs)} configurations from {input_path}")
        except Exception as e:
            print(f"Error importing configurations: {e}")


# Global configuration manager instance
_config_manager: Optional[ModelConfigManager] = None


def get_config_manager(config_path: str = ModelConfigManager.DEFAULT_CONFIG_PATH) -> ModelConfigManager:
    """Get or create the global configuration manager.

    Args:
        config_path: Path to the configuration file

    Returns:
        ModelConfigManager instance
    """
    global _config_manager
    if _config_manager is None:
        _config_manager = ModelConfigManager(config_path)
    return _config_manager


def reset_config_manager():
    """Reset the global configuration manager."""
    global _config_manager
    _config_manager = None
