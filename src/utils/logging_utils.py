"""
Training Logging Utilities

This module provides comprehensive logging utilities for training,
including structured logging, metrics tracking, and visualization
logging for TensorBoard/Weights & Biases integration.

Key Features:
- Structured training logging with timestamps
- Metrics logging for visualization tools
- File and console logging with proper formatting
- Training progress tracking
- Memory usage and performance monitoring
"""

import logging
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from datetime import datetime
import sys
import os
from collections import defaultdict
import warnings

# Optional dependencies for visualization logging
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    SummaryWriter = None

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False
    wandb = None

logger = logging.getLogger(__name__)


class TrainingFormatter(logging.Formatter):
    """Custom formatter for training logs with color support"""
    
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m', # Magenta
        'RESET': '\033[0m'      # Reset
    }
    
    def __init__(self, use_color: bool = True):
        super().__init__()
        self.use_color = use_color and sys.stdout.isatty()
    
    def format(self, record):
        # Create timestamp
        timestamp = datetime.fromtimestamp(record.created).strftime('%Y-%m-%d %H:%M:%S')
        
        # Get color
        color = self.COLORS.get(record.levelname, '') if self.use_color else ''
        reset = self.COLORS['RESET'] if self.use_color else ''
        
        # Format message
        formatted_message = f"{color}[{timestamp}] {record.levelname:8} | {record.name:20} | {record.getMessage()}{reset}"
        
        # Add exception info if present
        if record.exc_info:
            formatted_message += '\n' + self.formatException(record.exc_info)
        
        return formatted_message


class MetricsLogger:
    """
    Comprehensive metrics logging with multiple backend support
    
    Supports logging to multiple visualization backends including
    TensorBoard, Weights & Biases, and JSON files.
    """
    
    def __init__(self, 
                 log_dir: Union[str, Path],
                 experiment_name: Optional[str] = None,
                 use_tensorboard: bool = True,
                 use_wandb: bool = False,
                 wandb_project: Optional[str] = None,
                 save_json: bool = True):
        
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.experiment_name = experiment_name or f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.save_json = save_json
        
        # Initialize backends
        self.tensorboard_writer = None
        self.wandb_run = None
        self.json_logs = defaultdict(list)
        
        # Setup TensorBoard
        if use_tensorboard and HAS_TENSORBOARD:
            try:
                tensorboard_dir = self.log_dir / 'tensorboard' / self.experiment_name
                tensorboard_dir.mkdir(parents=True, exist_ok=True)
                self.tensorboard_writer = SummaryWriter(log_dir=str(tensorboard_dir))
                logger.info(f"TensorBoard logging enabled: {tensorboard_dir}")
            except Exception as e:
                logger.warning(f"Failed to initialize TensorBoard: {str(e)}")
        
        # Setup Weights & Biases
        if use_wandb and HAS_WANDB and wandb_project:
            try:
                self.wandb_run = wandb.init(
                    project=wandb_project,
                    name=self.experiment_name,
                    dir=str(self.log_dir)
                )
                logger.info(f"Weights & Biases logging enabled: {wandb_project}")
            except Exception as e:
                logger.warning(f"Failed to initialize Weights & Biases: {str(e)}")
        
        logger.info(f"Metrics logger initialized: {self.log_dir}")
    
    def log_scalar(self, name: str, value: float, step: int):
        """Log scalar value"""
        # TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_scalar(name, value, step)
        
        # Weights & Biases
        if self.wandb_run:
            self.wandb_run.log({name: value}, step=step)
        
        # JSON logs
        if self.save_json:
            self.json_logs[name].append({
                'step': step,
                'value': float(value),
                'timestamp': datetime.now().isoformat()
            })
    
    def log_scalars(self, scalar_dict: Dict[str, float], step: int):
        """Log multiple scalars at once"""
        for name, value in scalar_dict.items():
            self.log_scalar(name, value, step)
    
    def log_histogram(self, name: str, values, step: int):
        """Log histogram of values"""
        # TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_histogram(name, values, step)
        
        # Weights & Biases
        if self.wandb_run:
            self.wandb_run.log({f"{name}_hist": wandb.Histogram(values)}, step=step)
    
    def log_image(self, name: str, image, step: int):
        """Log image"""
        # TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_image(name, image, step)
        
        # Weights & Biases
        if self.wandb_run:
            self.wandb_run.log({name: wandb.Image(image)}, step=step)
    
    def log_text(self, name: str, text: str, step: int):
        """Log text"""
        # TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_text(name, text, step)
        
        # Weights & Biases
        if self.wandb_run:
            self.wandb_run.log({name: text}, step=step)
    
    def log_hyperparameters(self, hparams: Dict[str, Any], metrics: Optional[Dict[str, float]] = None):
        """Log hyperparameters"""
        # TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.add_hparams(hparams, metrics or {})
        
        # Weights & Biases
        if self.wandb_run:
            self.wandb_run.config.update(hparams)
    
    def save_json_logs(self):
        """Save JSON logs to file"""
        if not self.save_json or not self.json_logs:
            return
        
        json_path = self.log_dir / f'{self.experiment_name}_metrics.json'
        
        try:
            with open(json_path, 'w') as f:
                json.dump(dict(self.json_logs), f, indent=2, default=str)
            
            logger.info(f"JSON logs saved: {json_path}")
            
        except Exception as e:
            logger.error(f"Failed to save JSON logs: {str(e)}")
    
    def close(self):
        """Close all logging backends"""
        # Close TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.close()
            self.tensorboard_writer = None
        
        # Close Weights & Biases
        if self.wandb_run:
            self.wandb_run.finish()
            self.wandb_run = None
        
        # Save JSON logs
        self.save_json_logs()
        
        logger.info("Metrics logger closed")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class TrainingProgressTracker:
    """Track training progress with ETA estimation"""
    
    def __init__(self, total_epochs: int, steps_per_epoch: int):
        self.total_epochs = total_epochs
        self.steps_per_epoch = steps_per_epoch
        self.total_steps = total_epochs * steps_per_epoch
        
        self.start_time = time.time()
        self.epoch_start_time = None
        self.step_times = []
        
        self.current_epoch = 0
        self.current_step = 0
        self.global_step = 0
    
    def start_epoch(self, epoch: int):
        """Start a new epoch"""
        self.current_epoch = epoch
        self.current_step = 0
        self.epoch_start_time = time.time()
    
    def step(self):
        """Record a training step"""
        current_time = time.time()
        
        if self.epoch_start_time:
            step_time = current_time - (self.epoch_start_time + sum(self.step_times[-10:]))
            self.step_times.append(step_time)
        
        self.current_step += 1
        self.global_step += 1
    
    def get_progress_info(self) -> Dict[str, Any]:
        """Get current progress information"""
        current_time = time.time()
        elapsed_time = current_time - self.start_time
        
        # Calculate epoch progress
        epoch_progress = self.current_step / self.steps_per_epoch if self.steps_per_epoch > 0 else 0
        total_progress = self.global_step / self.total_steps if self.total_steps > 0 else 0
        
        # Estimate ETA
        if self.global_step > 0 and total_progress > 0:
            estimated_total_time = elapsed_time / total_progress
            eta_seconds = estimated_total_time - elapsed_time
        else:
            eta_seconds = 0
        
        # Calculate average step time
        avg_step_time = sum(self.step_times[-100:]) / len(self.step_times[-100:]) if self.step_times else 0
        
        return {
            'current_epoch': self.current_epoch,
            'total_epochs': self.total_epochs,
            'current_step': self.current_step,
            'steps_per_epoch': self.steps_per_epoch,
            'global_step': self.global_step,
            'total_steps': self.total_steps,
            'epoch_progress': epoch_progress,
            'total_progress': total_progress,
            'elapsed_time_seconds': elapsed_time,
            'eta_seconds': eta_seconds,
            'avg_step_time': avg_step_time,
            'steps_per_second': 1.0 / avg_step_time if avg_step_time > 0 else 0
        }
    
    def format_time(self, seconds: float) -> str:
        """Format time in human readable format"""
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = int(seconds // 60)
            seconds = int(seconds % 60)
            return f"{minutes}m {seconds}s"
        else:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            return f"{hours}h {minutes}m"
    
    def get_progress_string(self) -> str:
        """Get formatted progress string"""
        info = self.get_progress_info()
        
        elapsed_str = self.format_time(info['elapsed_time_seconds'])
        eta_str = self.format_time(info['eta_seconds'])
        
        return (f"Epoch {info['current_epoch']+1}/{info['total_epochs']} "
                f"({info['total_progress']:.1%}) | "
                f"Step {info['current_step']}/{info['steps_per_epoch']} "
                f"({info['epoch_progress']:.1%}) | "
                f"Elapsed: {elapsed_str} | ETA: {eta_str} | "
                f"Speed: {info['steps_per_second']:.2f} steps/s")


def setup_training_logger(log_dir: Union[str, Path],
                         log_filename: str = 'training.log',
                         console_level: int = logging.INFO,
                         file_level: int = logging.DEBUG,
                         use_color: bool = True,
                         model_type: str = None,
                         create_detailed_log: bool = True) -> logging.Logger:
    """
    Setup comprehensive training logging with dual log files

    Args:
        log_dir: Directory for log files
        log_filename: Name of summary log file (e.g., 'training.log')
        console_level: Console logging level
        file_level: File logging level
        use_color: Use colored output for console
        model_type: Model type for detailed log naming (e.g., 'yolo11', 'eomt')
        create_detailed_log: Whether to create timestamped detailed log

    Returns:
        Configured logger
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Create logger
    training_logger = logging.getLogger('training')
    training_logger.setLevel(logging.DEBUG)

    # Remove existing handlers
    training_logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_formatter = TrainingFormatter(use_color=use_color)
    console_handler.setFormatter(console_formatter)
    training_logger.addHandler(console_handler)

    # Summary file handler (training.log)
    file_handler = logging.FileHandler(log_dir / log_filename)
    file_handler.setLevel(file_level)
    file_formatter = TrainingFormatter(use_color=False)  # No color in file
    file_handler.setFormatter(file_formatter)
    training_logger.addHandler(file_handler)

    # Detailed timestamped log handler (optional)
    if create_detailed_log and model_type:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        detailed_log_filename = f"{model_type}_{timestamp}.log"
        detailed_handler = logging.FileHandler(log_dir / detailed_log_filename)
        detailed_handler.setLevel(logging.DEBUG)  # Always use DEBUG for detailed log
        detailed_formatter = TrainingFormatter(use_color=False)
        detailed_handler.setFormatter(detailed_formatter)
        training_logger.addHandler(detailed_handler)

        training_logger.info(f"Detailed training log: {log_dir / detailed_log_filename}")

    # Prevent propagation to root logger
    training_logger.propagate = False

    training_logger.info(f"Training logger configured: {log_dir / log_filename}")

    return training_logger


if __name__ == "__main__":
    # Test logging utilities
    import tempfile
    
    print("Testing Logging Utilities")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Setup training logger
        training_logger = setup_training_logger(temp_dir)
        
        # Test different log levels
        training_logger.debug("Debug message")
        training_logger.info("Info message")
        training_logger.warning("Warning message")
        training_logger.error("Error message")
        
        # Test metrics logger
        metrics_logger = MetricsLogger(temp_dir, use_wandb=False)
        
        # Log some metrics
        for step in range(10):
            metrics_logger.log_scalar('train/loss', 1.0 - step * 0.1, step)
            metrics_logger.log_scalar('val/accuracy', step * 0.1, step)
        
        metrics_logger.close()
        
        # Test progress tracker
        tracker = TrainingProgressTracker(total_epochs=5, steps_per_epoch=100)
        
        tracker.start_epoch(0)
        for step in range(10):
            time.sleep(0.01)  # Simulate training step
            tracker.step()
        
        progress_info = tracker.get_progress_info()
        progress_string = tracker.get_progress_string()
        
        print(f"Progress: {progress_string}")
        print(f"Progress info: {progress_info}")
    
    print("✅ Logging utilities test completed successfully!")