# evaluate_guandan_model.py
import numpy as np
import torch
import torch.nn as nn
import json
import os
import random
from sklearn.metrics import accuracy_score, mean_squared_error, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

class GuandanDQN(nn.Module):
    """改进的掼蛋深度Q网络"""
    def __init__(self, state_size=256, action_size=100):
        super(GuandanDQN, self).__init__()
        self.state_size = state_size
        self.action_size = action_size
        
        # 使用更深更宽的网络结构
        self.fc1 = nn.Linear(state_size, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, 128)
        self.fc5 = nn.Linear(128, action_size)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.batch_norm1 = nn.BatchNorm1d(512)
        self.batch_norm2 = nn.BatchNorm1d(512)
        self.batch_norm3 = nn.BatchNorm1d(256)
        self.batch_norm4 = nn.BatchNorm1d(128)
        
    def forward(self, x):
        x = self.relu(self.batch_norm1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.batch_norm2(self.fc2(x)))
        x = self.dropout(x)
        x = self.relu(self.batch_norm3(self.fc3(x)))
        x = self.dropout(x)
        x = self.relu(self.batch_norm4(self.fc4(x)))
        x = self.fc5(x)
        return x

def process_state_data(state_data):
    """处理状态数据，确保是固定长度的1维数组"""
    try:
        # 如果是标量，转换为数组
        if np.isscalar(state_data):
            state_data = np.array([state_data])
        
        # 如果是列表，转换为numpy数组
        if isinstance(state_data, list):
            state_data = np.array(state_data)
        
        # 确保是numpy数组
        if not isinstance(state_data, np.ndarray):
            return None
            
        # 展平多维数组
        if state_data.ndim > 1:
            state_data = state_data.flatten()
        
        # 调整到固定长度256
        target_length = 256
        if len(state_data) > target_length:
            # 截取前256个元素
            processed_state = state_data[:target_length]
        elif len(state_data) < target_length:
            # 用0填充到256个元素
            processed_state = np.zeros(target_length)
            processed_state[:len(state_data)] = state_data
        else:
            processed_state = state_data
            
        # 确保数据类型为float32
        processed_state = processed_state.astype(np.float32)
        
        return processed_state
        
    except Exception as e:
        print(f"处理状态数据时出错: {e}")
        return None

def load_test_data(max_files=2):
    """加载测试数据"""
    print("加载测试数据...")
    
    # 修改路径，使用相对路径访问上层目录的 var_dataset
    dataset_path = "../var_dataset"
    meta_path = os.path.join(dataset_path, "meta.json")
    
    # 检查var_dataset目录是否存在
    if not os.path.exists(dataset_path):
        print("var_dataset目录不存在")
        return [], [], [], [], []
    
    if not os.path.exists(meta_path):
        print("meta.json文件不存在")
        return [], [], [], [], []
    
    with open(meta_path, 'r') as f:
        meta_data = json.load(f)
    
    all_states = []
    all_actions = []
    all_rewards = []
    all_next_states = []
    all_dones = []
    
    # 只加载部分文件以避免内存溢出
    if 'data_files' not in meta_data or not meta_data['data_files']:
        print("没有找到数据文件")
        return [], [], [], [], []
    
    files_to_load = meta_data['data_files'][:max_files]
    
    for i, filename in enumerate(files_to_load):
        print(f"加载文件 {i+1}/{len(files_to_load)}: {filename}")
        file_path = os.path.join(dataset_path, filename)  # 使用正确的路径
        
        if os.path.exists(file_path):
            try:
                data = np.load(file_path, allow_pickle=True).item()
                
                # 收集数据
                required_keys = ['s', 'a', 'r', 'q_next', 'done']
                if all(key in data for key in required_keys):
                    states = data['s']
                    actions = data['a']
                    rewards = data['r']
                    next_states = data['q_next']
                    dones = data['done']
                    
                    # 限制每个文件加载的数据量
                    max_samples = min(1000, len(states))  # 减少样本数以避免内存问题
                    if len(states) > 0:
                        indices = random.sample(range(len(states)), min(max_samples, len(states)))
                    else:
                        indices = []
                    
                    for idx in indices:
                        # 确保数据格式正确
                        state = states[idx]
                        action = actions[idx]
                        reward = rewards[idx]
                        next_state = next_states[idx]
                        done = dones[idx]
                        
                        # 处理动作数据（确保是标量）
                        if isinstance(action, (list, np.ndarray)):
                            if len(action) > 0:
                                action = int(action[0]) if not isinstance(action[0], (list, np.ndarray)) else 0
                            else:
                                action = 0
                        elif isinstance(action, (np.integer, int)):
                            action = int(action)
                        else:
                            action = 0
                        
                        # 处理状态数据（确保是固定长度的1维数组）
                        state = process_state_data(state)
                        next_state = process_state_data(next_state)
                        
                        # 只添加维度正确的数据
                        if state is not None and next_state is not None:
                            all_states.append(state)
                            all_actions.append(action)
                            all_rewards.append(float(reward))
                            all_next_states.append(next_state)
                            all_dones.append(bool(done))
                else:
                    print(f"文件 {filename} 缺少必要字段: {required_keys}")
                        
            except Exception as e:
                print(f"加载文件 {filename} 时出错: {e}")
        else:
            print(f"文件 {file_path} 不存在")
    
    print(f"总共加载了 {len(all_states)} 个测试样本")
    return all_states, all_actions, all_rewards, all_next_states, all_dones

def evaluate_model(model_path="best_guandan_ai_model.pth"):
    """评估模型性能"""
    print("开始评估掼蛋AI模型...")
    
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        print(f"模型文件 {model_path} 不存在")
        return
    
    # 加载测试数据
    states, actions, rewards, next_states, dones = load_test_data(max_files=2)
    
    if len(states) == 0:
        print("没有测试数据")
        return
    
    # 确认状态维度
    state_size = len(states[0]) if states else 256
    action_size = 100  # 假设动作空间大小
    
    print(f"状态维度: {state_size}")
    print(f"动作空间: {action_size}")
    print(f"测试样本数: {len(states)}")
    
    # 创建模型并加载权重
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GuandanDQN(state_size=state_size, action_size=action_size).to(device)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print(f"模型加载成功，使用设备: {device}")
    except Exception as e:
        print(f"加载模型时出错: {e}")
        return
    
    # 转换数据为张量
    states_tensor = torch.FloatTensor(np.array(states)).to(device)
    actions_tensor = torch.LongTensor(actions).to(device)
    
    # 预测动作
    with torch.no_grad():
        q_values = model(states_tensor)
        predicted_actions = torch.argmax(q_values, dim=1)
    
    # 计算准确率
    accuracy = accuracy_score(actions_tensor.cpu().numpy(), predicted_actions.cpu().numpy())
    
    # 计算更多评估指标
    precision = precision_score(actions_tensor.cpu().numpy(), predicted_actions.cpu().numpy(), average='weighted', zero_division=0)
    recall = recall_score(actions_tensor.cpu().numpy(), predicted_actions.cpu().numpy(), average='weighted', zero_division=0)
    f1 = f1_score(actions_tensor.cpu().numpy(), predicted_actions.cpu().numpy(), average='weighted', zero_division=0)
    
    # 计算Q值预测误差
    mse = mean_squared_error(q_values.cpu().numpy().flatten(), 
                            np.zeros_like(q_values.cpu().numpy().flatten()))  # 简化的MSE计算
    
    # 分析预测结果
    correct_predictions = (predicted_actions == actions_tensor).sum().item()
    total_predictions = len(actions)
    
    print(f"动作预测准确率: {accuracy:.4f}")
    print(f"精确率: {precision:.4f}")
    print(f"召回率: {recall:.4f}")
    print(f"F1分数: {f1:.4f}")
    print(f"Q值预测MSE: {mse:.4f}")
    print(f"正确预测数: {correct_predictions}/{total_predictions}")
    print(f"预测准确率: {correct_predictions/total_predictions:.4f}")
    
    # 可视化结果
    try:
        plt.figure(figsize=(15, 4))
        
        # 准确率图表
        plt.subplot(1, 3, 1)
        labels = ['正确', '错误']
        sizes = [correct_predictions, total_predictions - correct_predictions]
        colors = ['green', 'red']
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        plt.title('动作预测准确率')
        
        # Q值分布图表
        plt.subplot(1, 3, 2)
        sample_q_values = q_values.cpu().numpy()[:100, :10]  # 取前100个样本的前10个动作的Q值
        plt.imshow(sample_q_values, cmap='viridis', aspect='auto')
        plt.colorbar()
        plt.title('Q值分布 (前100样本×前10动作)')
        plt.xlabel('动作索引')
        plt.ylabel('样本索引')
        
        # 指标对比图表
        plt.subplot(1, 3, 3)
        metrics = ['准确率', '精确率', '召回率', 'F1分数']
        values = [accuracy, precision, recall, f1]
        bars = plt.bar(metrics, values, color=['blue', 'green', 'orange', 'purple'])
        plt.ylim(0, 1)
        plt.title('模型评估指标')
        plt.ylabel('分数')
        
        # 在柱状图上添加数值标签
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('model_evaluation.png')
        print("评估结果已保存为 model_evaluation.png")
    except Exception as e:
        print(f"生成图表时出错: {e}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mse': mse,
        'correct_predictions': correct_predictions,
        'total_predictions': total_predictions
    }

def check_data_structure():
    """检查数据结构"""
    print("检查数据结构...")
    
    # 修改路径，使用相对路径访问上层目录的 var_dataset
    dataset_path = "../var_dataset"
    meta_path = os.path.join(dataset_path, "meta.json")
    
    if not os.path.exists(dataset_path):
        print("var_dataset目录不存在")
        return False
    
    if not os.path.exists(meta_path):
        print("meta.json文件不存在")
        return False
    
    try:
        with open(meta_path, 'r') as f:
            meta_data = json.load(f)
        print(f"meta.json内容: {meta_data}")
        
        if 'data_files' in meta_data and meta_data['data_files']:
            for filename in meta_data['data_files'][:2]:  # 检查前两个文件
                file_path = os.path.join(dataset_path, filename)
                if os.path.exists(file_path):
                    print(f"文件 {filename} 存在")
                else:
                    print(f"文件 {file_path} 不存在")
        else:
            print("meta.json中没有数据文件列表")
            return False
            
    except Exception as e:
        print(f"读取meta.json时出错: {e}")
        return False
    
    return True

if __name__ == "__main__":
    # 检查数据结构
    if not check_data_structure():
        print("数据结构检查失败，请确保训练数据已正确生成")
    else:
        # 评估模型
        results = evaluate_model()
        
        if results:
            print("\n=== 模型评估结果 ===")
            print(f"准确率: {results['accuracy']:.4f}")
            print(f"精确率: {results['precision']:.4f}")
            print(f"召回率: {results['recall']:.4f}")
            print(f"F1分数: {results['f1']:.4f}")
            print(f"均方误差: {results['mse']:.4f}")
            print(f"正确预测: {results['correct_predictions']}/{results['total_predictions']}")
        else:
            print("模型评估失败")