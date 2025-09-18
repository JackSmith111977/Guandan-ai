# ai_websocket_client.py
import sys
import json
import asyncio
import websockets
import numpy as np
import torch
import torch.nn as nn
import logging

def setup_logger(key):
    """为AI客户端设置日志"""
    logger = logging.getLogger(f'ai_client_{key}')
    if logger.handlers:
        return logger
    
    logger.setLevel(logging.INFO)
    
    file_handler = logging.FileHandler(f'ai_client_{key}.log')
    file_handler.setLevel(logging.INFO)
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

class GuandanDQN(nn.Module):
    """掼蛋深度Q网络"""
    def __init__(self, state_size=256, action_size=100):
        super(GuandanDQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, action_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x

class GuandanAIClient:
    """掼蛋AI WebSocket客户端"""
    def __init__(self, key):
        self.key = key
        self.logger = setup_logger(key)
        self.model = None
        self.state_size = 256
        self.action_size = 100
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 玩家位置映射
        self.position_map = {
            "a1": 0, "b1": 1, "a2": 2, "b2": 3
        }
        self.position = self.position_map.get(key, 0)
        
        # 加载训练好的模型
        self.load_model()
        
    def load_model(self):
        """加载训练好的模型"""
        try:
            self.model = GuandanDQN(self.state_size, self.action_size).to(self.device)
            self.model.load_state_dict(torch.load("best_guandan_ai_model.pth", map_location=self.device))
            self.model.eval()
            self.logger.info("AI模型加载成功")
        except FileNotFoundError:
            self.logger.warning("未找到训练模型文件，将使用随机策略")
            self.model = None
        except Exception as e:
            self.logger.error(f"加载模型时出错: {e}")
            self.model = None
    
    def preprocess_state(self, game_data):
        """预处理游戏状态"""
        # 创建状态向量
        state = np.zeros(self.state_size)
        
        try:
            # 编码手牌信息
            if "cards" in game_data:
                cards = game_data["cards"]
                state[0] = len(cards)  # 手牌数量
            
            # 编码玩家位置
            position = game_data.get("position", self.position)
            if position < self.state_size:
                state[position] = 1.0
            
            # 编码级牌信息
            rank = game_data.get("rank", 2)
            rank_value = self.convert_rank_to_number(rank)
            if rank_value < self.state_size:
                state[rank_value] = 1.0
            
            # 可以添加更多游戏状态信息...
            
        except Exception as e:
            self.logger.error(f"预处理状态时出错: {e}")
        
        return state
    
    def convert_rank_to_number(self, rank):
        """将牌等级转换为数字"""
        if isinstance(rank, int):
            return rank
        elif isinstance(rank, str):
            rank = rank.upper()
            mapping = {'T': 10, 'J': 11, 'Q': 12, 'K': 13, 'A': 14, 'B': 16, 'R': 17}
            return mapping.get(rank, rank) if rank in mapping else 2
        return 2
    
    def select_action(self, state, actions):
        """选择最佳动作"""
        if self.model is None or len(actions) == 0:
            # 使用随机策略
            return 0 if len(actions) == 0 else actions[0]["index"]
        
        try:
            # 使用深度学习模型选择动作
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.model(state_tensor)
            
            # 只考虑可用动作
            action_indices = [action["index"] for action in actions]
            if action_indices and len(q_values[0]) > max(action_indices, default=0):
                selected_q_values = q_values[0, action_indices]
                best_action_idx = torch.argmax(selected_q_values).item()
                return action_indices[best_action_idx]
            else:
                return actions[0]["index"]
                
        except Exception as e:
            self.logger.error(f"选择动作时出错: {e}")
            return actions[0]["index"] if actions else 0
    
    async def handle_message(self, websocket, message):
        """处理WebSocket消息"""
        try:
            data = json.loads(message)
            operation = data.get("operation")
            msg_data = data.get("data", {})
            
            self.logger.info(f"收到操作: {operation}")
            
            if operation == "RequestAction":
                # 处理出牌请求
                actions = msg_data.get("actions", [])
                state = self.preprocess_state(msg_data)
                
                # 选择最佳动作
                action_index = self.select_action(state, actions)
                
                # 发送响应
                response = {
                    "operation": "Action",
                    "actionIndex": action_index
                }
                
                await websocket.send(json.dumps(response))
                self.logger.info(f"执行动作: 索引 {action_index}")
                
            elif operation == "Deal":
                self.logger.info("收到发牌信息")
                
            elif operation == "PlayCard":
                self.logger.info("收到出牌信息")
                
            elif operation == "GameResult":
                self.logger.info("游戏结束")
                
        except json.JSONDecodeError:
            self.logger.error(f"消息解析失败: {message}")
        except Exception as e:
            self.logger.error(f"处理消息时出错: {e}")

async def connect_to_server(key):
    """连接到游戏服务器"""
    ai_client = GuandanAIClient(key)
    uri = f"ws://localhost:23456/{key}"
    
    try:
        async with websockets.connect(uri) as websocket:
            ai_client.logger.info(f"AI玩家 {key} 连接成功")
            
            while True:
                try:
                    message = await websocket.recv()
                    await ai_client.handle_message(websocket, message)
                except websockets.exceptions.ConnectionClosed:
                    ai_client.logger.info("连接已关闭")
                    break
                    
    except Exception as e:
        ai_client.logger.error(f"连接服务器时出错: {e}")

def main():
    if len(sys.argv) > 1:
        key = sys.argv[1].lower()
    else:
        print("使用方法: python ai_websocket_client.py <player_key>")
        print("玩家标识: a1, b1, a2, b2")
        return
    
    valid_keys = ["a1", "b1", "a2", "b2"]
    if key not in valid_keys:
        print(f"无效的玩家标识 '{key}'，有效值为: {valid_keys}")
        return
    
    print(f"启动AI玩家 {key}")
    asyncio.run(connect_to_server(key))

import time
if __name__ == "__main__":
    main()
    time.sleep(50)