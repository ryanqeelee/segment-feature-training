"""
实例特征提取使用示例
演示如何使用增强的EOMT模型提取每个分割区域的特征

Usage:
    python examples/extract_instance_features.py --image-path path/to/image.jpg
"""

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import argparse
import sys
import os

# 添加src路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models.instance.eomt_unified import create_eomt_unified
from torchvision import transforms


def load_model(checkpoint_path: str = None):
    """加载训练好的EOMT模型"""
    model = create_eomt_unified(
        num_classes=60,
        num_queries=200
    )
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Loaded model from {checkpoint_path}")
    else:
        print("⚠️ Using untrained model (for demonstration)")
    
    model.eval()
    return model


def preprocess_image(image_path: str, input_size: int = 640):
    """预处理输入图像"""
    # 加载图像
    image = Image.open(image_path).convert('RGB')
    
    # 预处理变换
    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # 应用变换
    image_tensor = transform(image).unsqueeze(0)  # [1, 3, 640, 640]
    
    return image_tensor, image


def extract_and_analyze_features(model, image_tensor, confidence_threshold=0.3):
    """提取并分析实例特征"""
    with torch.no_grad():
        # 1. 模型推理
        print("🔄 Running model inference...")
        outputs = model(image_tensor)
        
        # 2. 提取实例特征
        print("🔄 Extracting instance features...")
        instance_features = model.extract_instance_features(
            image_tensor, 
            outputs, 
            confidence_threshold=confidence_threshold
        )
        
        # 3. 分析预测结果
        class_probs = F.softmax(outputs['class_logits'], dim=-1)  # [1, 200, num_classes+1]
        mask_probs = torch.sigmoid(outputs['mask_logits'])  # [1, 200, 640, 640]
        
        # 找到高置信度实例
        max_probs, predicted_classes = class_probs[0].max(dim=-1)
        valid_instances = (max_probs > confidence_threshold) & (predicted_classes < model.num_classes)
        
        print(f"📊 Analysis Results:")
        print(f"   - Total queries: {model.num_queries}")
        print(f"   - High-confidence instances: {valid_instances.sum().item()}")
        print(f"   - Extracted features: {len(instance_features)}")
        
        if len(instance_features) > 0:
            print(f"   - Feature dimension: {instance_features[0].shape[0]}")
            
            # 分析特征统计
            features_tensor = torch.stack(instance_features)  # [N, 768]
            feature_norms = torch.norm(features_tensor, dim=1)
            
            print(f"   - Feature norm mean: {feature_norms.mean().item():.3f}")
            print(f"   - Feature norm std: {feature_norms.std().item():.3f}")
            
            # 计算特征相似度矩阵
            if len(instance_features) > 1:
                # L2归一化
                features_normalized = F.normalize(features_tensor, p=2, dim=1)
                # 计算余弦相似度
                similarity_matrix = torch.mm(features_normalized, features_normalized.t())
                
                # 排除对角线元素
                mask = ~torch.eye(similarity_matrix.shape[0], dtype=torch.bool)
                off_diagonal_similarities = similarity_matrix[mask]
                
                print(f"   - Inter-instance similarity mean: {off_diagonal_similarities.mean().item():.3f}")
                print(f"   - Inter-instance similarity std: {off_diagonal_similarities.std().item():.3f}")
        
        return instance_features, outputs


def demonstrate_feature_usage(instance_features):
    """演示特征使用方法"""
    if len(instance_features) == 0:
        print("❌ No instances found for feature demonstration")
        return
        
    print("\n🎯 Feature Usage Demonstrations:")
    
    # 1. 特征检索示例
    print("\n1. 特征检索示例:")
    if len(instance_features) >= 2:
        query_feature = instance_features[0]  # 查询特征
        database_features = torch.stack(instance_features[1:])  # 数据库特征
        
        # 计算相似度
        query_norm = F.normalize(query_feature.unsqueeze(0), p=2, dim=1)
        db_norm = F.normalize(database_features, p=2, dim=1)
        similarities = torch.mm(query_norm, db_norm.t()).squeeze(0)
        
        # 排序
        sorted_indices = torch.argsort(similarities, descending=True)
        
        print(f"   查询实例 vs 数据库实例相似度:")
        for i, idx in enumerate(sorted_indices[:3]):  # 显示top-3
            print(f"   - 实例{idx+1}: {similarities[idx].item():.3f}")
    
    # 2. 特征聚类示例 
    print("\n2. 特征聚类潜力:")
    if len(instance_features) >= 3:
        features_tensor = torch.stack(instance_features)
        
        # 简单的特征空间分析
        feature_mean = features_tensor.mean(dim=0)
        feature_distances = torch.norm(features_tensor - feature_mean, dim=1)
        
        print(f"   - 特征分布离散度: {feature_distances.std().item():.3f}")
        print(f"   - 最相似实例距离: {feature_distances.min().item():.3f}")
        print(f"   - 最不同实例距离: {feature_distances.max().item():.3f}")
    
    # 3. 特征降维建议
    print("\n3. 特征降维建议:")
    features_tensor = torch.stack(instance_features)
    
    # SVD分析主要成分
    U, S, V = torch.svd(features_tensor)
    cumulative_variance = torch.cumsum(S**2, dim=0) / torch.sum(S**2)
    
    # 找到保留95%方差所需的维度
    dims_95 = (cumulative_variance >= 0.95).nonzero(as_tuple=True)[0][0].item() + 1
    dims_99 = (cumulative_variance >= 0.99).nonzero(as_tuple=True)[0][0].item() + 1
    
    print(f"   - 保留95%方差需要维度: {dims_95}/768")
    print(f"   - 保留99%方差需要维度: {dims_99}/768")


def main():
    parser = argparse.ArgumentParser(description="Extract instance features using enhanced EOMT")
    parser.add_argument('--image-path', type=str, required=True, help='Path to input image')
    parser.add_argument('--checkpoint-path', type=str, help='Path to model checkpoint')
    parser.add_argument('--confidence-threshold', type=float, default=0.3, help='Confidence threshold')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    
    args = parser.parse_args()
    
    # 检查输入
    if not os.path.exists(args.image_path):
        print(f"❌ Image not found: {args.image_path}")
        return
    
    print(f"🚀 Enhanced EOMT Instance Feature Extraction")
    print(f"   Device: {args.device}")
    print(f"   Image: {args.image_path}")
    print(f"   Confidence threshold: {args.confidence_threshold}")
    
    # 加载模型
    model = load_model(args.checkpoint_path)
    model = model.to(args.device)
    
    # 预处理图像
    image_tensor, original_image = preprocess_image(args.image_path)
    image_tensor = image_tensor.to(args.device)
    
    print(f"   Image shape: {image_tensor.shape}")
    
    # 提取特征
    instance_features, outputs = extract_and_analyze_features(
        model, image_tensor, args.confidence_threshold
    )
    
    # 演示特征使用
    demonstrate_feature_usage(instance_features)
    
    print(f"\n✅ Feature extraction completed!")
    print(f"   Ready for retrieval/clustering applications")


if __name__ == "__main__":
    main()