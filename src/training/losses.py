"""
Loss Functions for Segmentation

Combined loss functions including CrossEntropy, Dice, and Focal losses
for handling class imbalance and boundary optimization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DiceLoss(nn.Module):
    """Dice loss for boundary optimization."""
    
    def __init__(self, smooth: float = 1.0, ignore_index: int = -1):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Calculate Dice loss.
        
        Args:
            predictions: [B, C, H, W] logits
            targets: [B, H, W] class indices
        """
        # Convert predictions to probabilities
        probs = F.softmax(predictions, dim=1)
        
        # Convert targets to one-hot
        num_classes = predictions.size(1)
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
        
        # Ignore background if specified
        if self.ignore_index >= 0:
            mask = (targets != self.ignore_index).float().unsqueeze(1)
            probs = probs * mask
            targets_one_hot = targets_one_hot * mask
        
        # Calculate Dice coefficient
        intersection = torch.sum(probs * targets_one_hot, dim=(2, 3))
        union = torch.sum(probs, dim=(2, 3)) + torch.sum(targets_one_hot, dim=(2, 3))
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice.mean()
        
        return dice_loss


class FocalLoss(nn.Module):
    """Focal loss for addressing class imbalance."""
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, ignore_index: int = -1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Calculate Focal loss.
        
        Args:
            predictions: [B, C, H, W] logits
            targets: [B, H, W] class indices
        """
        ce_loss = F.cross_entropy(predictions, targets, ignore_index=self.ignore_index, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        return focal_loss.mean()


class CombinedLoss(nn.Module):
    """Combined loss function with multiple components."""
    
    def __init__(
        self,
        num_classes: int = 62,
        ce_weight: float = 1.0,
        dice_weight: float = 0.3,
        focal_weight: float = 0.1,
        class_weights: Optional[torch.Tensor] = None,
        ignore_index: int = -1
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight  
        self.focal_weight = focal_weight
        
        # Cross-entropy loss with class weights
        self.ce_loss = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=ignore_index
        )
        
        # Dice loss for boundary optimization
        self.dice_loss = DiceLoss(ignore_index=ignore_index)
        
        # Focal loss for hard examples
        self.focal_loss = FocalLoss(ignore_index=ignore_index)
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Calculate combined loss."""
        # Individual losses
        ce = self.ce_loss(predictions, targets)
        dice = self.dice_loss(predictions, targets)  
        focal = self.focal_loss(predictions, targets)
        
        # Weighted combination
        total_loss = (
            self.ce_weight * ce +
            self.dice_weight * dice +
            self.focal_weight * focal
        )
        
        return total_loss


class LovaszSoftmax(nn.Module):
    """Lovász-Softmax loss for segmentation."""
    
    def __init__(self, ignore_index: int = -1):
        super().__init__()
        self.ignore_index = ignore_index
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Calculate Lovász-Softmax loss."""
        # TODO: Implement Lovász-Softmax loss
        # Advanced loss function for better boundary handling
        pass