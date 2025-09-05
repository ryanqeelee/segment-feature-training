"""
Checkpoint Management Utilities

This module provides comprehensive checkpoint management for training,
including saving, loading, and managing multiple checkpoints with
automatic cleanup and best model tracking.

Key Features:
- Automatic checkpoint cleanup (keep last N checkpoints)
- Best model tracking and saving
- Resume training from checkpoints
- Metadata preservation
- Safe atomic saving operations
"""

import torch
import json
import shutil
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from datetime import datetime
import tempfile
import os
from .security import SecureCheckpointLoader, SecurityError

logger = logging.getLogger(__name__)


class CheckpointManager:
    """
    Manages training checkpoints with automatic cleanup and best model tracking
    
    This class handles all checkpoint-related operations including saving,
    loading, cleanup, and best model management.
    """
    
    def __init__(self, 
                 checkpoint_dir: Union[str, Path],
                 keep_last_n: int = 5,
                 best_metric_name: str = 'miou',
                 checkpoint_prefix: str = 'checkpoint',
                 best_model_name: str = 'best_model.pth'):
        
        self.checkpoint_dir = Path(checkpoint_dir)
        self.keep_last_n = keep_last_n
        self.best_metric_name = best_metric_name
        self.checkpoint_prefix = checkpoint_prefix
        self.best_model_name = best_model_name
        
        # Create checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Track best metric
        self.best_metric_value = 0.0
        self.best_epoch = 0
        
        logger.info(f"Checkpoint manager initialized: {self.checkpoint_dir}")
        logger.info(f"Keeping last {self.keep_last_n} checkpoints")
    
    def save_checkpoint(self, 
                       checkpoint: Dict[str, Any], 
                       epoch: int,
                       is_best: bool = False,
                       extra_info: Optional[Dict] = None) -> str:
        """
        Save checkpoint with atomic operation
        
        Args:
            checkpoint: Checkpoint dictionary containing model state, optimizer, etc.
            epoch: Current epoch number
            is_best: Whether this is the best model so far
            extra_info: Additional information to save
            
        Returns:
            Path to saved checkpoint
        """
        # Add metadata to checkpoint
        checkpoint['metadata'] = {
            'epoch': epoch,
            'timestamp': datetime.now().isoformat(),
            'is_best': is_best,
            'extra_info': extra_info or {}
        }
        
        # Generate checkpoint filename
        checkpoint_filename = f"{self.checkpoint_prefix}_epoch_{epoch:04d}.pth"
        checkpoint_path = self.checkpoint_dir / checkpoint_filename
        
        try:
            # Use temporary file for atomic save
            with tempfile.NamedTemporaryFile(
                dir=self.checkpoint_dir, 
                delete=False, 
                suffix='.tmp'
            ) as tmp_file:
                torch.save(checkpoint, tmp_file.name)
                tmp_path = tmp_file.name
            
            # Atomic move
            shutil.move(tmp_path, checkpoint_path)
            
            logger.info(f"Checkpoint saved: {checkpoint_path}")
            
            # Save as best model if requested
            if is_best:
                self._save_best_model(checkpoint_path, epoch, checkpoint)
            
            # Cleanup old checkpoints
            self._cleanup_old_checkpoints()
            
            return str(checkpoint_path)
            
        except Exception as e:
            # Clean up temporary file if it exists
            if 'tmp_path' in locals() and os.path.exists(tmp_path):
                os.unlink(tmp_path)
            
            logger.error(f"Failed to save checkpoint: {str(e)}")
            raise
    
    def load_checkpoint(self, checkpoint_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Load checkpoint from file
        
        Args:
            checkpoint_path: Path to checkpoint file
            
        Returns:
            Loaded checkpoint dictionary
        """
        checkpoint_path = Path(checkpoint_path)
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        try:
            # 🔥 SECURITY FIX: Use secure checkpoint loading
            checkpoint = SecureCheckpointLoader.load_checkpoint(
                checkpoint_path, 
                device='cpu',
                strict=False  # More lenient for loading from utils
            )
            
            logger.info(f"Checkpoint loaded securely: {checkpoint_path}")
            
            # Log metadata if available
            if 'metadata' in checkpoint:
                metadata = checkpoint['metadata']
                logger.info(f"Checkpoint epoch: {metadata.get('epoch', 'unknown')}")
                logger.info(f"Checkpoint timestamp: {metadata.get('timestamp', 'unknown')}")
            
            return checkpoint
            
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {str(e)}")
            raise
    
    def _save_best_model(self, checkpoint_path: Path, epoch: int, checkpoint: Dict[str, Any]):
        """Save current checkpoint as best model"""
        best_model_path = self.checkpoint_dir / self.best_model_name
        
        try:
            # Copy checkpoint to best model location
            shutil.copy2(checkpoint_path, best_model_path)
            
            # Update best model info
            self.best_epoch = epoch
            if 'metrics' in checkpoint:
                self.best_metric_value = checkpoint['metrics'].get(
                    self.best_metric_name, 
                    self.best_metric_value
                )
            
            logger.info(f"Best model updated: {best_model_path}")
            logger.info(f"Best {self.best_metric_name}: {self.best_metric_value:.4f} at epoch {epoch}")
            
        except Exception as e:
            logger.error(f"Failed to save best model: {str(e)}")
    
    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints, keeping only the most recent N"""
        if self.keep_last_n <= 0:
            return
        
        # Get all checkpoint files
        checkpoint_pattern = f"{self.checkpoint_prefix}_epoch_*.pth"
        checkpoint_files = list(self.checkpoint_dir.glob(checkpoint_pattern))
        
        # Sort by modification time (most recent first)
        checkpoint_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        
        # Remove old checkpoints
        files_to_remove = checkpoint_files[self.keep_last_n:]
        
        for checkpoint_file in files_to_remove:
            try:
                checkpoint_file.unlink()
                logger.debug(f"Removed old checkpoint: {checkpoint_file}")
            except Exception as e:
                logger.warning(f"Failed to remove old checkpoint {checkpoint_file}: {str(e)}")
        
        if files_to_remove:
            logger.info(f"Cleaned up {len(files_to_remove)} old checkpoints")
    
    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """
        List all available checkpoints with metadata
        
        Returns:
            List of checkpoint information dictionaries
        """
        checkpoint_pattern = f"{self.checkpoint_prefix}_epoch_*.pth"
        checkpoint_files = list(self.checkpoint_dir.glob(checkpoint_pattern))
        
        checkpoints = []
        
        for checkpoint_file in checkpoint_files:
            try:
                # 🔥 SECURITY FIX: Use secure checkpoint loading for metadata
                checkpoint = SecureCheckpointLoader.load_checkpoint(
                    checkpoint_file, 
                    device='cpu',
                    strict=False  # More lenient for metadata loading
                )
                metadata = checkpoint.get('metadata', {})
                
                checkpoint_info = {
                    'path': str(checkpoint_file),
                    'filename': checkpoint_file.name,
                    'epoch': metadata.get('epoch', -1),
                    'timestamp': metadata.get('timestamp', 'unknown'),
                    'is_best': metadata.get('is_best', False),
                    'file_size': checkpoint_file.stat().st_size,
                    'metrics': checkpoint.get('metrics', {})
                }
                
                checkpoints.append(checkpoint_info)
                
            except Exception as e:
                logger.warning(f"Failed to read checkpoint metadata {checkpoint_file}: {str(e)}")
        
        # Sort by epoch
        checkpoints.sort(key=lambda x: x['epoch'])
        
        return checkpoints
    
    def get_latest_checkpoint(self) -> Optional[str]:
        """
        Get path to the latest checkpoint
        
        Returns:
            Path to latest checkpoint or None if no checkpoints exist
        """
        checkpoints = self.list_checkpoints()
        
        if not checkpoints:
            return None
        
        # Return the latest checkpoint (highest epoch)
        latest_checkpoint = max(checkpoints, key=lambda x: x['epoch'])
        return latest_checkpoint['path']
    
    def get_best_model_path(self) -> Optional[str]:
        """
        Get path to the best model
        
        Returns:
            Path to best model or None if it doesn't exist
        """
        best_model_path = self.checkpoint_dir / self.best_model_name
        
        if best_model_path.exists():
            return str(best_model_path)
        
        return None
    
    def export_checkpoint_info(self) -> Dict[str, Any]:
        """
        Export checkpoint information as dictionary
        
        Returns:
            Dictionary containing checkpoint information
        """
        checkpoints = self.list_checkpoints()
        best_model_path = self.get_best_model_path()
        latest_checkpoint = self.get_latest_checkpoint()
        
        return {
            'checkpoint_dir': str(self.checkpoint_dir),
            'total_checkpoints': len(checkpoints),
            'latest_checkpoint': latest_checkpoint,
            'best_model_path': best_model_path,
            'best_metric_value': self.best_metric_value,
            'best_epoch': self.best_epoch,
            'checkpoints': checkpoints
        }
    
    def save_checkpoint_info(self, filename: str = 'checkpoint_info.json'):
        """Save checkpoint information to JSON file"""
        info = self.export_checkpoint_info()
        info_path = self.checkpoint_dir / filename
        
        try:
            with open(info_path, 'w') as f:
                json.dump(info, f, indent=2, default=str)
            
            logger.info(f"Checkpoint info saved: {info_path}")
            
        except Exception as e:
            logger.error(f"Failed to save checkpoint info: {str(e)}")


def create_checkpoint_manager(checkpoint_dir: Union[str, Path], 
                            **kwargs) -> CheckpointManager:
    """
    Factory function to create checkpoint manager
    
    Args:
        checkpoint_dir: Directory for saving checkpoints
        **kwargs: Additional arguments for CheckpointManager
        
    Returns:
        Configured checkpoint manager
    """
    return CheckpointManager(checkpoint_dir, **kwargs)


if __name__ == "__main__":
    # Test checkpoint manager
    import tempfile
    
    print("Testing Checkpoint Manager")
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create checkpoint manager
        manager = CheckpointManager(temp_dir, keep_last_n=3)
        
        # Create dummy checkpoints
        for epoch in range(5):
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': {'dummy': torch.randn(10, 10)},
                'optimizer_state_dict': {'dummy': 'optimizer_state'},
                'metrics': {'miou': 0.5 + epoch * 0.1, 'loss': 1.0 - epoch * 0.1}
            }
            
            # Save checkpoint
            is_best = epoch >= 3  # Make last two checkpoints "best"
            saved_path = manager.save_checkpoint(checkpoint, epoch, is_best)
            print(f"Saved checkpoint: {saved_path}")
        
        # List checkpoints
        checkpoints = manager.list_checkpoints()
        print(f"\nTotal checkpoints: {len(checkpoints)}")
        
        # Get latest and best
        latest = manager.get_latest_checkpoint()
        best = manager.get_best_model_path()
        print(f"Latest checkpoint: {latest}")
        print(f"Best model: {best}")
        
        # Export info
        info = manager.export_checkpoint_info()
        print(f"\nCheckpoint info: {json.dumps(info, indent=2, default=str)}")
        
    print("✅ Checkpoint manager test completed successfully!")