#!/usr/bin/env python3
"""
项目结构完整性检查脚本
验证DINOv3+UPerNet+FPN训练框架的目录结构是否完整
"""

import os
import sys
from pathlib import Path

def check_project_structure():
    """检查项目结构完整性"""
    
    # 预期的文件结构
    expected_structure = {
        'configs': [
            'dinov3_upernet_62cls.yml',
            'data_mvtec_d2s.yml'
        ],
        'src': ['__init__.py'],
        'src/models': [
            '__init__.py',
            'dinov3_backbone.py',
            'fpn_neck.py', 
            'upernet_head.py',
            'segmentation_model.py'
        ],
        'src/data': [
            '__init__.py',
            'mvtec_d2s_dataset.py',
            'polygon_utils.py',
            'augmentation.py'
        ],
        'src/training': [
            '__init__.py',
            'trainer.py',
            'losses.py',
            'metrics.py'
        ],
        'src/utils': [
            '__init__.py',
            'checkpoint.py',
            'visualization.py'
        ],
        'scripts': [
            'train_segmentation.py',
            'evaluate_model.py',
            'export_to_onnx.py',
            'test_generalization.py'
        ],
        '.': ['requirements_training.txt']
    }
    
    base_path = Path(__file__).parent
    missing_files = []
    existing_files = []
    
    print("🔍 检查DINOv3+UPerNet+FPN训练框架项目结构...")
    print(f"📁 基础路径: {base_path}")
    print()
    
    # 检查每个目录和文件
    for directory, files in expected_structure.items():
        dir_path = base_path / directory if directory != '.' else base_path
        
        print(f"📂 检查目录: {directory}")
        
        if not dir_path.exists() and directory != '.':
            print(f"   ❌ 目录不存在: {directory}")
            missing_files.extend([f"{directory}/{f}" for f in files])
            continue
            
        for file in files:
            file_path = dir_path / file
            if file_path.exists():
                print(f"   ✅ {file}")
                existing_files.append(f"{directory}/{file}" if directory != '.' else file)
            else:
                print(f"   ❌ {file}")
                missing_files.append(f"{directory}/{file}" if directory != '.' else file)
        print()
    
    # 统计结果
    total_expected = sum(len(files) for files in expected_structure.values())
    total_existing = len(existing_files)
    
    print("=" * 60)
    print("📊 项目结构检查结果:")
    print(f"✅ 已存在文件: {total_existing}/{total_expected}")
    print(f"❌ 缺失文件: {len(missing_files)}/{total_expected}")
    print(f"📈 完整度: {total_existing/total_expected*100:.1f}%")
    
    if missing_files:
        print("\n❌ 缺失的文件:")
        for file in missing_files:
            print(f"   - {file}")
        return False
    else:
        print("\n🎉 项目结构完整！")
        return True

if __name__ == "__main__":
    success = check_project_structure()
    sys.exit(0 if success else 1)