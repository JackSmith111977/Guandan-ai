# data_analyzer.py
import numpy as np
import json
import os

def analyze_training_data():
    """分析训练数据结构"""
    print("分析训练数据...")
    
    with open("train_dataset/meta.json", 'r') as f:
        meta_data = json.load(f)
    
    print(f"总数据量: {meta_data['total_data_count']}")
    print(f"数据字段: {meta_data['keys']}")
    print(f"数据文件数: {meta_data['file_counter']}")
    
    # 分析一个样本文件
    if meta_data['data_files']:
        sample_file = meta_data['data_files'][0]
        file_path = os.path.join("train_dataset", sample_file)
        
        if os.path.exists(file_path):
            data = np.load(file_path, allow_pickle=True).item()
            print(f"\n样本文件 {sample_file} 的数据结构:")
            for key in data.keys():
                if hasattr(data[key], 'shape'):
                    print(f"  {key}: shape={data[key].shape}, dtype={data[key].dtype}")
                else:
                    print(f"  {key}: type={type(data[key])}")
                    
            # 查看一些样本数据
            print(f"\n样本数据示例:")
            for key in ['s', 'a', 'r']:
                if key in data and len(data[key]) > 0:
                    sample = data[key][0]
                    print(f"  {key}[0]: {sample} (type: {type(sample)})")

if __name__ == "__main__":
    analyze_training_data()