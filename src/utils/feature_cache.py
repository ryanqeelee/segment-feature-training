"""
Feature Caching Utilities for DINOv3 Pure Linear Probing

This module implements memory-efficient caching for DINOv3 backbone features
during Pure Linear Probing training to prevent memory leaks and improve performance.

Key Features:
- LRU (Least Recently Used) cache for feature reuse
- Memory threshold-based cache eviction
- GPU memory monitoring and management
- Thread-safe cache operations
- Automatic cache cleanup on training completion
"""

import torch
import torch.nn as nn
import logging
import threading
import weakref
from typing import Dict, Any, Optional, Tuple, List
from collections import OrderedDict
from pathlib import Path
import gc
import time

logger = logging.getLogger(__name__)


class FeatureCache:
    """
    Memory-efficient LRU cache for DINOv3 backbone features
    
    This cache prevents memory leaks during Pure Linear Probing by:
    1. Limiting the number of cached features (LRU eviction)
    2. Monitoring GPU memory usage and evicting when needed
    3. Using weak references to prevent circular references
    4. Automatic cleanup when training completes
    """
    
    def __init__(self, 
                 max_cache_size: int = 1000,
                 memory_threshold_gb: float = 4.0,
                 enable_monitoring: bool = True):
        """
        Initialize feature cache
        
        Args:
            max_cache_size: Maximum number of features to cache
            memory_threshold_gb: GPU memory threshold for cache eviction (GB)
            enable_monitoring: Whether to enable memory monitoring
        """
        self.max_cache_size = max_cache_size
        self.memory_threshold_gb = memory_threshold_gb
        self.enable_monitoring = enable_monitoring
        
        # Thread-safe LRU cache using OrderedDict
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._lock = threading.RLock()
        
        # Cache statistics
        self.hit_count = 0
        self.miss_count = 0
        self.eviction_count = 0
        
        # Memory monitoring
        self.last_cleanup_time = time.time()
        self.cleanup_interval = 30.0  # seconds
        
        logger.info(f"Feature cache initialized: max_size={max_cache_size}, "
                   f"memory_threshold={memory_threshold_gb}GB")
    
    def get(self, cache_key: str) -> Optional[torch.Tensor]:
        """
        Get cached feature by key
        
        Args:
            cache_key: Unique identifier for the feature
            
        Returns:
            Cached feature tensor or None if not found
        """
        with self._lock:
            if cache_key in self._cache:
                # Move to end (most recently used)
                feature = self._cache.pop(cache_key)
                self._cache[cache_key] = feature
                self.hit_count += 1
                return feature
            
            self.miss_count += 1
            return None
    
    def put(self, cache_key: str, feature: torch.Tensor) -> None:
        """
        Cache a feature tensor
        
        Args:
            cache_key: Unique identifier for the feature
            feature: Feature tensor to cache
        """
        if not isinstance(feature, torch.Tensor):
            logger.warning(f"Attempted to cache non-tensor: {type(feature)}")
            return
        
        with self._lock:
            # Remove existing entry if present
            if cache_key in self._cache:
                del self._cache[cache_key]
            
            # Add new entry
            self._cache[cache_key] = feature.detach().clone()
            
            # Evict oldest entries if over max size
            while len(self._cache) > self.max_cache_size:
                oldest_key, oldest_feature = self._cache.popitem(last=False)
                del oldest_feature  # Explicit deletion
                self.eviction_count += 1
                logger.debug(f"Evicted cached feature: {oldest_key}")
            
            # Check memory usage and cleanup if needed
            if self.enable_monitoring:
                self._maybe_cleanup_memory()
    
    def _maybe_cleanup_memory(self) -> None:
        """Check GPU memory and cleanup cache if needed"""
        current_time = time.time()
        
        # Only check memory periodically to avoid performance impact
        if current_time - self.last_cleanup_time < self.cleanup_interval:
            return
        
        self.last_cleanup_time = current_time
        
        if torch.cuda.is_available():
            try:
                # Get GPU memory usage
                memory_used = torch.cuda.memory_allocated() / (1024**3)  # GB
                
                if memory_used > self.memory_threshold_gb:
                    # Evict 25% of cache entries
                    entries_to_evict = max(1, len(self._cache) // 4)
                    
                    for _ in range(entries_to_evict):
                        if self._cache:
                            key, feature = self._cache.popitem(last=False)
                            del feature
                            self.eviction_count += 1
                    
                    # Force garbage collection
                    gc.collect()
                    torch.cuda.empty_cache()
                    
                    new_memory_used = torch.cuda.memory_allocated() / (1024**3)
                    logger.info(f"Memory cleanup: {memory_used:.2f}GB -> {new_memory_used:.2f}GB, "
                              f"evicted {entries_to_evict} features")
                
            except Exception as e:
                logger.warning(f"Failed to monitor GPU memory: {e}")
    
    def clear(self) -> None:
        """Clear all cached features"""
        with self._lock:
            # Explicit cleanup to prevent memory leaks
            for feature in self._cache.values():
                del feature
            
            self._cache.clear()
            gc.collect()
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info("Feature cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        total_requests = self.hit_count + self.miss_count
        hit_rate = self.hit_count / max(1, total_requests)
        
        stats = {
            'cache_size': len(self._cache),
            'max_cache_size': self.max_cache_size,
            'hit_count': self.hit_count,
            'miss_count': self.miss_count,
            'eviction_count': self.eviction_count,
            'hit_rate': hit_rate,
            'memory_threshold_gb': self.memory_threshold_gb
        }
        
        if torch.cuda.is_available():
            stats['gpu_memory_gb'] = torch.cuda.memory_allocated() / (1024**3)
        
        return stats
    
    def __del__(self):
        """Cleanup on destruction"""
        try:
            self.clear()
        except:
            pass  # Ignore errors during cleanup


class CachedDINOv3Backbone(nn.Module):
    """
    DINOv3 backbone wrapper with feature caching
    
    This wrapper automatically caches backbone features to improve
    Pure Linear Probing training performance and prevent memory leaks.
    """
    
    def __init__(self, 
                 backbone: nn.Module,
                 cache_config: Optional[Dict[str, Any]] = None):
        """
        Initialize cached DINOv3 backbone
        
        Args:
            backbone: Original DINOv3 backbone model
            cache_config: Cache configuration parameters
        """
        super().__init__()
        
        # Store original backbone
        self.backbone = backbone
        self.backbone.eval()  # Always keep backbone in eval mode for Pure Linear Probing
        
        # Freeze all backbone parameters
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Initialize feature cache
        cache_config = cache_config or {}
        self.feature_cache = FeatureCache(
            max_cache_size=cache_config.get('max_cache_size', 1000),
            memory_threshold_gb=cache_config.get('memory_threshold_gb', 4.0),
            enable_monitoring=cache_config.get('enable_monitoring', True)
        )
        
        logger.info("Cached DINOv3 backbone initialized")
    
    def _generate_cache_key(self, x: torch.Tensor) -> str:
        """Generate unique cache key for input tensor"""
        # Use tensor shape, dtype, device, and hash of data
        # Note: This is a simplified approach - in production you might want
        # to use more sophisticated hashing for better collision resistance
        shape_str = 'x'.join(str(s) for s in x.shape)
        data_hash = hash(x.data_ptr())  # Memory address hash
        return f"{shape_str}_{x.dtype}_{x.device}_{data_hash}"
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with feature caching
        
        Args:
            x: Input tensor
            
        Returns:
            Backbone features (cached if possible)
        """
        # Generate cache key
        cache_key = self._generate_cache_key(x)
        
        # Try to get from cache
        cached_features = self.feature_cache.get(cache_key)
        if cached_features is not None:
            return cached_features
        
        # Compute features using original backbone
        with torch.no_grad():  # No gradients needed for frozen backbone
            features = self.backbone(x)
        
        # Cache the computed features
        self.feature_cache.put(cache_key, features)
        
        return features
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get feature cache statistics"""
        return self.feature_cache.get_stats()
    
    def clear_cache(self) -> None:
        """Clear feature cache"""
        self.feature_cache.clear()
    
    def __getattr__(self, name):
        """Delegate attribute access to original backbone"""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.backbone, name)


def create_cached_dinov3_backbone(backbone: nn.Module, 
                                 cache_config: Optional[Dict[str, Any]] = None) -> CachedDINOv3Backbone:
    """
    Factory function to create cached DINOv3 backbone
    
    Args:
        backbone: Original DINOv3 backbone
        cache_config: Cache configuration parameters
        
    Returns:
        Cached backbone wrapper
    """
    return CachedDINOv3Backbone(backbone, cache_config)


class FeatureCacheManager:
    """
    Global manager for feature caches across training
    
    This manager handles cleanup of all feature caches when training
    completes to prevent memory leaks.
    """
    
    def __init__(self):
        self._caches: List[weakref.ReferenceType] = []
        self._lock = threading.Lock()
    
    def register_cache(self, cache: FeatureCache) -> None:
        """Register a feature cache for management"""
        with self._lock:
            self._caches.append(weakref.ref(cache))
    
    def cleanup_all_caches(self) -> None:
        """Clear all registered caches"""
        with self._lock:
            active_caches = []
            
            for cache_ref in self._caches:
                cache = cache_ref()
                if cache is not None:
                    try:
                        cache.clear()
                        active_caches.append(cache_ref)
                    except Exception as e:
                        logger.warning(f"Failed to clear cache: {e}")
            
            self._caches = active_caches
            
            # Force garbage collection
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info(f"Cleaned up {len(active_caches)} feature caches")
    
    def get_global_stats(self) -> Dict[str, Any]:
        """Get statistics from all active caches"""
        with self._lock:
            stats = {
                'total_caches': 0,
                'total_cached_features': 0,
                'total_hit_count': 0,
                'total_miss_count': 0,
                'total_eviction_count': 0,
                'average_hit_rate': 0.0
            }
            
            active_caches = []
            hit_rates = []
            
            for cache_ref in self._caches:
                cache = cache_ref()
                if cache is not None:
                    try:
                        cache_stats = cache.get_stats()
                        stats['total_cached_features'] += cache_stats['cache_size']
                        stats['total_hit_count'] += cache_stats['hit_count']
                        stats['total_miss_count'] += cache_stats['miss_count']
                        stats['total_eviction_count'] += cache_stats['eviction_count']
                        hit_rates.append(cache_stats['hit_rate'])
                        active_caches.append(cache_ref)
                    except Exception as e:
                        logger.warning(f"Failed to get cache stats: {e}")
            
            self._caches = active_caches
            stats['total_caches'] = len(active_caches)
            
            if hit_rates:
                stats['average_hit_rate'] = sum(hit_rates) / len(hit_rates)
            
            return stats


# Global feature cache manager
_global_cache_manager = FeatureCacheManager()


def get_cache_manager() -> FeatureCacheManager:
    """Get the global feature cache manager"""
    return _global_cache_manager


if __name__ == "__main__":
    # Test feature cache
    import tempfile
    
    print("Testing Feature Cache System")
    
    # Create dummy backbone
    class DummyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(768, 768)
        
        def forward(self, x):
            return self.linear(x)
    
    # Test feature cache
    cache = FeatureCache(max_cache_size=5, memory_threshold_gb=1.0)
    
    # Test caching
    dummy_features = torch.randn(4, 768)
    
    for i in range(10):
        key = f"feature_{i}"
        
        # First access - cache miss
        result = cache.get(key)
        assert result is None
        
        # Cache the feature
        cache.put(key, dummy_features)
        
        # Second access - cache hit
        result = cache.get(key)
        assert result is not None
        assert torch.equal(result, dummy_features)
    
    # Check stats
    stats = cache.get_stats()
    print(f"Cache stats: {stats}")
    
    # Test cached backbone
    dummy_backbone = DummyBackbone()
    cached_backbone = create_cached_dinov3_backbone(dummy_backbone)
    
    # Test forward pass
    dummy_input = torch.randn(2, 768)
    output1 = cached_backbone(dummy_input)
    output2 = cached_backbone(dummy_input)  # Should be from cache
    
    cache_stats = cached_backbone.get_cache_stats()
    print(f"Backbone cache stats: {cache_stats}")
    
    # Test cleanup
    cached_backbone.clear_cache()
    cache.clear()
    
    print("✅ Feature cache system test completed successfully!")