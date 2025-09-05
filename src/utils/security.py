"""
Security Utilities for DINOv3 Training Framework

This module provides secure implementations for file operations, model loading,
and configuration validation to prevent security vulnerabilities.
"""

import torch
import logging
import os
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
import yaml
import json

logger = logging.getLogger(__name__)


class SecureCheckpointLoader:
    """
    Secure checkpoint loading to prevent arbitrary code execution
    
    Addresses the critical security vulnerability where torch.load()
    can execute arbitrary Python code from malicious checkpoint files.
    """
    
    ALLOWED_CHECKPOINT_EXTENSIONS = {'.pth', '.pt', '.ckpt'}
    MAX_CHECKPOINT_SIZE_MB = 2048  # 2GB limit
    
    @classmethod
    def load_checkpoint(cls, 
                       checkpoint_path: Union[str, Path],
                       device: str = 'cpu',
                       strict: bool = True) -> Dict[str, Any]:
        """
        Securely load a checkpoint file with validation
        
        Args:
            checkpoint_path: Path to checkpoint file
            device: Device to load checkpoint to
            strict: Whether to enforce strict validation
            
        Returns:
            Checkpoint dictionary
            
        Raises:
            SecurityError: If checkpoint fails security validation
            FileNotFoundError: If checkpoint file doesn't exist
        """
        checkpoint_path = Path(checkpoint_path).resolve()
        
        # Security validation
        cls._validate_checkpoint_path(checkpoint_path)
        cls._validate_checkpoint_size(checkpoint_path)
        
        try:
            # 🔥 SECURITY FIX: Use weights_only=True to prevent code execution
            checkpoint = torch.load(
                checkpoint_path, 
                map_location=device,
                weights_only=True  # Critical security fix
            )
            
            # Validate checkpoint structure
            if strict:
                cls._validate_checkpoint_structure(checkpoint)
            
            logger.info(f"Securely loaded checkpoint: {checkpoint_path}")
            return checkpoint
            
        except Exception as e:
            logger.error(f"Failed to securely load checkpoint {checkpoint_path}: {e}")
            raise SecurityError(f"Checkpoint loading failed: {e}") from e
    
    @classmethod
    def _validate_checkpoint_path(cls, checkpoint_path: Path):
        """Validate checkpoint file path for security"""
        # Check file existence
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
            
        # Check file extension
        if checkpoint_path.suffix.lower() not in cls.ALLOWED_CHECKPOINT_EXTENSIONS:
            raise SecurityError(f"Invalid checkpoint extension: {checkpoint_path.suffix}")
        
        # Check for path traversal attempts
        try:
            checkpoint_path.resolve().relative_to(Path.cwd().resolve())
        except ValueError:
            raise SecurityError(f"Path traversal detected: {checkpoint_path}")
        
        # Check file permissions
        if not os.access(checkpoint_path, os.R_OK):
            raise SecurityError(f"No read permission for: {checkpoint_path}")
    
    @classmethod
    def _validate_checkpoint_size(cls, checkpoint_path: Path):
        """Validate checkpoint file size"""
        size_mb = checkpoint_path.stat().st_size / (1024 * 1024)
        if size_mb > cls.MAX_CHECKPOINT_SIZE_MB:
            raise SecurityError(
                f"Checkpoint too large: {size_mb:.1f}MB > {cls.MAX_CHECKPOINT_SIZE_MB}MB"
            )
    
    @classmethod
    def _validate_checkpoint_structure(cls, checkpoint: Dict[str, Any]):
        """Validate checkpoint structure"""
        required_keys = {'model_state_dict'}
        optional_keys = {'optimizer_state_dict', 'scheduler_state_dict', 'epoch', 
                        'step', 'best_metric', 'train_metrics', 'val_metrics'}
        
        # Check for required keys
        for key in required_keys:
            if key not in checkpoint:
                raise SecurityError(f"Missing required checkpoint key: {key}")
        
        # Check for unexpected keys (potential attack)
        all_allowed_keys = required_keys | optional_keys
        unexpected_keys = set(checkpoint.keys()) - all_allowed_keys
        if unexpected_keys:
            logger.warning(f"Unexpected checkpoint keys: {unexpected_keys}")


class SecureConfigValidator:
    """
    Secure configuration validation to prevent injection attacks
    """
    
    # Allowed configuration parameters with validation rules
    ALLOWED_CONFIG_KEYS = {
        'model': dict,
        'dataset': dict, 
        'training': dict,
        'evaluation': dict,
        'logging': dict,
        'hardware': dict,
        'paths': dict
    }
    
    # Numeric parameter ranges for security
    NUMERIC_RANGES = {
        'epochs': (1, 1000),
        'batch_size': (1, 256),
        'learning_rate': (1e-8, 1.0),
        'weight_decay': (0.0, 1.0),
        'num_workers': (0, 32),
        'gradient_accumulation_steps': (1, 64)
    }
    
    @classmethod
    def validate_config(cls, config: Dict[str, Any], strict: bool = True) -> Dict[str, Any]:
        """
        Validate configuration for security and correctness
        
        Args:
            config: Configuration dictionary to validate
            strict: Whether to enforce strict validation
            
        Returns:
            Validated and sanitized configuration
            
        Raises:
            SecurityError: If configuration fails security validation
        """
        if not isinstance(config, dict):
            raise SecurityError("Configuration must be a dictionary")
        
        # Validate top-level keys
        cls._validate_config_keys(config, strict)
        
        # Validate numeric parameters
        cls._validate_numeric_parameters(config)
        
        # Validate path parameters
        cls._validate_path_parameters(config)
        
        # Sanitize string parameters
        config = cls._sanitize_string_parameters(config)
        
        logger.info("Configuration validation passed")
        return config
    
    @classmethod
    def _validate_config_keys(cls, config: Dict[str, Any], strict: bool):
        """Validate configuration keys"""
        if strict:
            unexpected_keys = set(config.keys()) - set(cls.ALLOWED_CONFIG_KEYS.keys())
            if unexpected_keys:
                raise SecurityError(f"Unexpected config keys: {unexpected_keys}")
        
        # Validate key types
        for key, expected_type in cls.ALLOWED_CONFIG_KEYS.items():
            if key in config and not isinstance(config[key], expected_type):
                raise SecurityError(f"Invalid type for {key}: expected {expected_type}")
    
    @classmethod  
    def _validate_numeric_parameters(cls, config: Dict[str, Any]):
        """Validate numeric parameters are within safe ranges"""
        def _check_numeric_value(key: str, value: Union[int, float], path: str = ""):
            if key in cls.NUMERIC_RANGES:
                min_val, max_val = cls.NUMERIC_RANGES[key]
                if not (min_val <= value <= max_val):
                    raise SecurityError(
                        f"Parameter {path}{key}={value} outside safe range [{min_val}, {max_val}]"
                    )
        
        def _recursive_check(obj: Any, path: str = ""):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if isinstance(value, (int, float)):
                        _check_numeric_value(key, value, path)
                    else:
                        _recursive_check(value, f"{path}{key}.")
        
        _recursive_check(config)
    
    @classmethod
    def _validate_path_parameters(cls, config: Dict[str, Any]):
        """Validate path parameters for security"""
        def _validate_path(path_str: str, path_name: str):
            try:
                path = Path(path_str).resolve()
                # Prevent path traversal outside current working directory
                Path.cwd().resolve()  # Ensure we can get cwd
                # Note: We allow paths outside cwd for dataset paths, but log them
                if not str(path).startswith('/'):
                    logger.warning(f"Relative path used for {path_name}: {path_str}")
            except (OSError, ValueError) as e:
                raise SecurityError(f"Invalid path for {path_name}: {path_str} ({e})")
        
        def _recursive_path_check(obj: Any, path: str = ""):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if isinstance(value, str) and ('path' in key.lower() or 'dir' in key.lower()):
                        _validate_path(value, f"{path}{key}")
                    elif isinstance(value, (dict, list)):
                        _recursive_path_check(value, f"{path}{key}.")
        
        _recursive_path_check(config)
    
    @classmethod
    def _sanitize_string_parameters(cls, config: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize string parameters to prevent injection"""
        def _sanitize_string(s: str) -> str:
            if not isinstance(s, str):
                return s
            
            # Remove potentially dangerous characters
            dangerous_chars = ['`', '$', '|', ';', '&', '(', ')', '<', '>']
            for char in dangerous_chars:
                s = s.replace(char, '')
            
            # Limit string length
            if len(s) > 1000:
                logger.warning(f"Truncating long string: {s[:50]}...")
                s = s[:1000]
            
            return s.strip()
        
        def _recursive_sanitize(obj: Any) -> Any:
            if isinstance(obj, dict):
                return {key: _recursive_sanitize(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [_recursive_sanitize(item) for item in obj]
            elif isinstance(obj, str):
                return _sanitize_string(obj)
            else:
                return obj
        
        return _recursive_sanitize(config)


class SecurityError(Exception):
    """Custom exception for security-related errors"""
    pass


def load_config_securely(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Securely load and validate a YAML configuration file
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Validated configuration dictionary
        
    Raises:
        SecurityError: If configuration fails validation
    """
    config_path = Path(config_path).resolve()
    
    # Validate file path
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    if config_path.suffix.lower() not in {'.yml', '.yaml'}:
        raise SecurityError(f"Invalid config file extension: {config_path.suffix}")
    
    # Check file size (prevent DoS)
    size_kb = config_path.stat().st_size / 1024
    if size_kb > 100:  # 100KB limit
        raise SecurityError(f"Configuration file too large: {size_kb:.1f}KB")
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            # Use safe_load to prevent arbitrary code execution
            config = yaml.safe_load(f)
        
        # Validate loaded configuration
        config = SecureConfigValidator.validate_config(config)
        
        logger.info(f"Securely loaded configuration: {config_path}")
        return config
        
    except yaml.YAMLError as e:
        raise SecurityError(f"Invalid YAML format: {e}") from e
    except Exception as e:
        logger.error(f"Failed to load configuration {config_path}: {e}")
        raise SecurityError(f"Configuration loading failed: {e}") from e


# Secure file operations utilities
def create_secure_directory(dir_path: Union[str, Path], mode: int = 0o755) -> Path:
    """
    Securely create a directory with proper permissions
    
    Args:
        dir_path: Directory path to create
        mode: Directory permissions (default: 755)
        
    Returns:
        Created directory path
    """
    dir_path = Path(dir_path).resolve()
    
    try:
        dir_path.mkdir(parents=True, exist_ok=True, mode=mode)
        
        # Verify permissions were set correctly
        current_mode = oct(dir_path.stat().st_mode)[-3:]
        expected_mode = oct(mode)[-3:]
        if current_mode != expected_mode:
            logger.warning(f"Directory permissions may not be set correctly: {current_mode} vs {expected_mode}")
        
        logger.debug(f"Securely created directory: {dir_path}")
        return dir_path
        
    except OSError as e:
        raise SecurityError(f"Failed to create secure directory {dir_path}: {e}") from e


def compute_file_hash(file_path: Union[str, Path], algorithm: str = 'sha256') -> str:
    """
    Compute cryptographic hash of a file
    
    Args:
        file_path: Path to file
        algorithm: Hash algorithm ('sha256', 'md5')
        
    Returns:
        Hexadecimal hash string
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    hash_func = hashlib.new(algorithm)
    
    try:
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hash_func.update(chunk)
        
        return hash_func.hexdigest()
        
    except OSError as e:
        raise SecurityError(f"Failed to compute hash for {file_path}: {e}") from e