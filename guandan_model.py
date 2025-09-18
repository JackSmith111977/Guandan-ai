# guandan_model.py
import torch
import torch.nn as nn
import numpy as np

class GuandanDQN(nn.Module):
    """掼蛋深度Q网络"""
    def __init__(self, state_size=256, action_size=100):
        super(GuandanDQN, self).__init__()
        self.state_size = state_size
        self.action_size = action_size
        
        # 状态编码网络
        self.state_encoder = nn.Sequential(
            nn.Linear(state_size, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        # 动作价值网络
        self.action_value = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )
        
    def forward(self, x):
        encoded_state = self.state_encoder(x)
        action_values = self.action_value(encoded_state)
        return action_values

class GuandanAgent:
    """掼蛋AI代理"""
    def __init__(self, state_size=256, action_size=100, lr=0.001):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GuandanDQN(state_size, action_size).to(self.device)
        self.target_model = GuandanDQN(state_size, action_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        
        # 复制模型权重到目标网络
        self.update_target_model()
        
    def update_target_model(self):
        """更新目标网络"""
        self.target_model.load_state_dict(self.model.state_dict())
        
    def act(self, state, epsilon=0.1):
        """根据状态选择动作"""
        if np.random.rand() <= epsilon:
            return np.random.randint(0, self.model.action_size)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        q_values = self.model(state_tensor)
        return np.argmax(q_values.cpu().data.numpy())
    
    def train(self, state, action, reward, next_state, done):
        """训练模型"""
        state = torch.FloatTensor(state).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        action = torch.LongTensor([action]).to(self.device)
        reward = torch.FloatTensor([reward]).to(self.device)
        done = torch.BoolTensor([done]).to(self.device)
        
        # 当前Q值
        current_q_values = self.model(state.unsqueeze(0))
        current_q_value = current_q_values[0, action]
        
        # 下一状态的Q值
        with torch.no_grad():
            next_q_values = self.target_model(next_state.unsqueeze(0))
            next_q_value = reward + (0.99 * torch.max(next_q_values) * ~done)
        
        # 计算损失
        loss = self.criterion(current_q_value, next_q_value)
        
        # 优化
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()