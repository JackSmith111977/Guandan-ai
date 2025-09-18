# train_guandan_ai.py (带优先经验回放功能)
import numpy as np
import torch
import torch.nn as nn
import json
import os
import random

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

class PrioritizedReplayBuffer:
    """优先经验回放缓冲区"""
    def __init__(self, capacity=100000, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = []
        self.position = 0
        self.max_priority = 1.0
        self.beta = 0.4  # 重要性采样权重
        
    def push(self, state, action, reward, next_state, done):
        """添加经验到缓冲区"""
        transition = (state, action, reward, next_state, done)
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
            self.priorities.append(self.max_priority)
        else:
            self.buffer[self.position] = transition
            self.priorities[self.position] = self.max_priority
            
        self.position = (self.position + 1) % self.capacity
        
    def sample(self, batch_size):
        """根据优先级采样一批经验"""
        if len(self.buffer) == 0:
            return None, None, None
            
        # 计算优先级
        priorities = np.array(self.priorities[:len(self.buffer)])
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # 采样
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        
        # 计算重要性采样权重
        weights = (len(self.buffer) * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()
        
        # 获取样本
        samples = [self.buffer[idx] for idx in indices]
        
        return samples, indices, weights
    
    def update_priorities(self, indices, priorities):
        """更新经验的优先级"""
        for idx, priority in zip(indices, priorities):
            if idx < len(self.priorities):
                self.priorities[idx] = priority + 1e-5  # 添加小的正值避免零优先级
                
    def __len__(self):
        return len(self.buffer)

def analyze_sample_data():
    """分析样本数据结构"""
    print("分析样本数据结构...")
    
    # 修改路径，使用相对路径访问上层目录的 train_dataset
    dataset_path = "../train_dataset"
    meta_path = os.path.join(dataset_path, "meta.json")
    
    if not os.path.exists(dataset_path):
        print("train_dataset目录不存在")
        return
    
    if not os.path.exists(meta_path):
        print("meta.json文件不存在")
        return
    
    with open(meta_path, 'r') as f:
        meta_data = json.load(f)
    
    if meta_data['data_files']:
        sample_file = meta_data['data_files'][0]
        file_path = os.path.join(dataset_path, sample_file)
        
        if os.path.exists(file_path):
            data = np.load(file_path, allow_pickle=True).item()
            print(f"数据字段: {list(data.keys())}")
            
            for key in data.keys():
                if hasattr(data[key], 'shape'):
                    print(f"  {key}: shape={data[key].shape}, dtype={data[key].dtype}")
                else:
                    print(f"  {key}: type={type(data[key])}")
                    
                # 显示第一个样本
                if len(data[key]) > 0:
                    sample = data[key][0]
                    print(f"    样本[0]: {sample} (type: {type(sample)})")
                    if isinstance(sample, (list, np.ndarray)):
                        print(f"    样本[0]长度: {len(sample)}")

def load_training_data(max_files=3):
    """加载训练数据"""
    print("加载训练数据...")
    
    # 修改路径，使用相对路径访问上层目录的 train_dataset
    dataset_path = "../train_dataset"
    meta_path = os.path.join(dataset_path, "meta.json")
    
    # 检查train_dataset目录是否存在
    if not os.path.exists(dataset_path):
        print("train_dataset目录不存在")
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
                    max_samples = min(5000, len(states))  # 减少样本数以避免内存问题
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
    
    print(f"总共加载了 {len(all_states)} 个训练样本")
    return all_states, all_actions, all_rewards, all_next_states, all_dones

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

def train_model():
    """训练掼蛋AI模型（使用优先经验回放）"""
    print("开始训练掼蛋AI模型...")
    
    # 先分析数据结构
    analyze_sample_data()
    
    # 加载训练数据
    states, actions, rewards, next_states, dones = load_training_data(max_files=15)  # 使用全部文件
    
    if len(states) == 0:
        print("没有训练数据，创建随机初始化模型...")
        model = GuandanDQN()
        torch.save(model.state_dict(), "guandan_ai_model.pth")
        return
    
    # 确认状态维度
    state_size = len(states[0]) if states else 256
    action_size = 100  # 假设动作空间大小
    
    print(f"状态维度: {state_size}")
    print(f"动作空间: {action_size}")
    print(f"训练样本数: {len(states)}")
    
    # 检查数据维度
    print(f"样本状态维度: {states[0].shape if len(states) > 0 else 'N/A'}")
    
    # 创建模型
    model = GuandanDQN(state_size=state_size, action_size=action_size)
    target_model = GuandanDQN(state_size=state_size, action_size=action_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    criterion = nn.SmoothL1Loss()  # 使用Huber Loss替代MSE Loss
    
    # 复制模型权重到目标网络
    target_model.load_state_dict(model.state_dict())
    
    # 训练参数
    batch_size = 256
    epochs = 100
    update_target_freq = 50
    
    # 转换数据为张量
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    target_model.to(device)
    
    print(f"使用设备: {device}")
    print(f"开始训练 {epochs} 个epoch...")
    
    # 创建优先经验回放缓冲区
    replay_buffer = PrioritizedReplayBuffer(capacity=500000)
    
    # 填充经验回放
    for i in range(len(states)):
        replay_buffer.push(states[i], actions[i], rewards[i], next_states[i], dones[i])
    
    print(f"经验回放缓冲区大小: {len(replay_buffer)}")
    
    # 添加早停机制
    best_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    # 训练循环
    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0
        
        # 从经验回放中采样
        for _ in range(min(1000, len(replay_buffer) // batch_size)):  # 每轮训练1000批
            if len(replay_buffer) < batch_size:
                continue
                
            samples, indices, weights = replay_buffer.sample(batch_size)
            
            if samples is None:
                continue
                
            # 解包样本
            batch_states, batch_actions, batch_rewards, batch_next_states, batch_dones = zip(*samples)
            
            # 转换为张量
            state_tensor = torch.FloatTensor(np.array(batch_states)).to(device)
            action_tensor = torch.LongTensor(batch_actions).to(device)
            reward_tensor = torch.FloatTensor(batch_rewards).to(device)
            next_state_tensor = torch.FloatTensor(np.array(batch_next_states)).to(device)
            done_tensor = torch.BoolTensor(batch_dones).to(device)
            weights_tensor = torch.FloatTensor(weights).to(device)
            
            # 当前Q值
            current_q_values = model(state_tensor)
            current_q_value = current_q_values.gather(1, action_tensor.unsqueeze(1)).squeeze()
            
            # 下一状态的Q值 (Double DQN)
            with torch.no_grad():
                next_q_values = target_model(next_state_tensor)
                next_actions = model(next_state_tensor).argmax(dim=1)
                next_q_value = reward_tensor + (0.99 * next_q_values.gather(1, next_actions.unsqueeze(1)).squeeze() * ~done_tensor)
            
            # 计算损失（带权重）
            td_error = (current_q_value - next_q_value).abs()
            weighted_loss = (weights_tensor * (td_error ** 2)).mean()
            
            # 优化
            optimizer.zero_grad()
            weighted_loss.backward()
            optimizer.step()
            
            # 更新优先级
            priorities = td_error.detach().cpu().numpy()
            replay_buffer.update_priorities(indices, priorities)
            
            total_loss += weighted_loss.item()
            num_batches += 1
            
            # 定期更新目标网络
            if num_batches % update_target_freq == 0:
                target_model.load_state_dict(model.state_dict())
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        scheduler.step(avg_loss)
        
        # 早停机制
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), "best_guandan_ai_model.pth")
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"早停机制触发，停止训练在第 {epoch+1} 轮")
            break
            
        if epoch % 10 == 0:
            for param_group in optimizer.param_groups:
                current_lr = param_group['lr']
                break
            print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.6f}, LR: {current_lr:.6f}")
        else:
            print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.6f}")
    
    # 保存最终模型
    torch.save(model.state_dict(), "guandan_ai_model.pth")
    print("模型已保存为 guandan_ai_model.pth")

if __name__ == "__main__":
    train_model()