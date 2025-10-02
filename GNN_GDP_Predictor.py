from scipy.stats import pearsonr
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import pandas as pd
from tqdm import tqdm
import copy
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

# 设置绘图样式
sns.set(style='whitegrid', palette='muted', font_scale=1.2)
plt.rcParams['figure.figsize'] = (10, 6)

# 忽略特定警告
warnings.filterwarnings("ignore", category=UserWarning) 
warnings.filterwarnings("ignore", category=FutureWarning)

# ================== 配置 ==================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
HIDDEN_DIM = 256
LEARNING_RATE = 0.001  # 降低学习率
BATCH_SIZE = 4         # 减小批次大小
NUM_EPOCHS = 200
PREDICTION_HORIZON = 1
TIMESTEPS_PER_SAMPLE = 10

# 在开始时打印使用的设备
print(f"使用设备: {DEVICE}")

# ================== 数据集类（含规范化） ==================
class DynamicTradeDataset(Dataset):
    def __init__(self, graph_folder, features_to_predict, max_timesteps_per_sample=5):
        self.graph_folder = graph_folder
        self.feature_idx = features_to_predict
        self.max_timesteps = max_timesteps_per_sample
      
        # 加载图索引
        index_file = os.path.join(graph_folder, 'graph_index.csv')
        if not os.path.exists(index_file):
            raise FileNotFoundError(f"图索引文件不存在: {index_file}")
      
        self.index_df = pd.read_csv(index_file)
        self.index_df = self.index_df.sort_values('year')
      
        print(f"图表目录中存在 {len(self.index_df)} 个年份的数据")
      
        # 获取所有年份的图快照
        self.graphs = []
        self.global_node_mapping = {}
        self.global_num_nodes = 0
        self.node_codes = []  # 保存节点国家代码
      
        # 第一遍: 建立全局节点映射
        print("构建全局节点映射...")
        all_years = self.index_df['year'].unique()
      
        self.graph_data_by_year = {}
        for year in all_years:
            graph_file = os.path.join(graph_folder, f"trade_graph_{year}.pt")
          
            if not os.path.exists(graph_file):
                print(f"警告: {year}年的图文件不存在，跳过")
                continue
              
            try:
                graph_data = torch.load(graph_file, map_location='cpu', weights_only=False)
            except Exception as e:
                print(f"加载{year}年图数据失败: {e}")
                continue
          
            # 确保节点映射存在
            if not hasattr(graph_data, 'country_mapping'):
                print(f"警告: {year}年的图缺少'country_mapping'属性")
                continue
              
            for country, local_idx in graph_data.country_mapping.items():
                if country in self.global_node_mapping:
                    continue
                  
                self.global_node_mapping[country] = self.global_num_nodes
                self.global_num_nodes += 1
                self.node_codes.append(country)
          
            self.graph_data_by_year[year] = graph_data
      
        if self.global_num_nodes == 0:
            raise ValueError("未找到任何有效节点")
        print(f"全局节点数量: {self.global_num_nodes}")
      
        # 第二遍: 预处理图数据
        self.years = sorted([yr for yr in all_years if yr in self.graph_data_by_year])
        if len(self.years) == 0:
            raise ValueError("没有可用于建模的有效年份")
          
        self.node_features = torch.zeros((len(self.years), self.global_num_nodes, 6), 
                                        dtype=torch.float)
      
        self.edge_matrices = {}  # 缓存邻接矩阵
      
        print("构建节点特征序列...")
        for idx, year in enumerate(tqdm(self.years)):
            graph_data = self.graph_data_by_year[year]
            adj_matrix = torch.zeros((self.global_num_nodes, self.global_num_nodes), 
                                    dtype=torch.float)
          
            # 更新节点特征
            for country, local_idx in graph_data.country_mapping.items():
                if country in self.global_node_mapping:
                    global_idx = self.global_node_mapping[country]
                    self.node_features[idx, global_idx] = graph_data.x[local_idx]
          
            # 构建邻接矩阵
            if hasattr(graph_data, 'edge_index') and graph_data.edge_index is not None and graph_data.edge_index.numel() > 0:
                edge_index = graph_data.edge_index
              
                if hasattr(graph_data, 'edge_attr') and graph_data.edge_attr is not None and graph_data.edge_attr.numel() > 0:
                    edge_attr = graph_data.edge_attr.mean(dim=1).float()
                else:
                    edge_attr = torch.ones(edge_index.size(1))
              
                for i in range(edge_index.size(1)):
                    src_idx = edge_index[0, i].item()
                    dst_idx = edge_index[1, i].item()
                  
                    key_list = list(graph_data.country_mapping.keys())
                    val_list = list(graph_data.country_mapping.values())
                  
                    try:
                        src_country = key_list[val_list.index(src_idx)]
                        dst_country = key_list[val_list.index(dst_idx)]
                    except ValueError:
                        continue
                  
                    if src_country in self.global_node_mapping and dst_country in self.global_node_mapping:
                        global_src = self.global_node_mapping[src_country]
                        global_dst = self.global_node_mapping[dst_country]
                        adj_matrix[global_src, global_dst] = edge_attr[i].item()
          
            self.edge_matrices[year] = adj_matrix
      
        # 创建有效的时间窗口
        self.valid_start_indices = []
        for i in range(len(self.years) - self.max_timesteps - PREDICTION_HORIZON):
            self.valid_start_indices.append(i)
      
        print(f"有效的训练样本数量: {len(self.valid_start_indices)}")
        print(f"年份范围: {min(self.years)} 到 {max(self.years)}")
      
        # 初始化规范化参数
        self.feature_mean = None
        self.feature_std = None
        self.target_mean = None
        self.target_std = None

    def normalize_dataset(self):
        """
        使用训练集统计量标准化全部数据集
        """
        # 获取训练样本的索引
        train_indices = self.valid_start_indices
          
        # 用于计算特征统计量的特征张量
        feature_tensors = []
        target_tensors = []
      
        for idx in list(train_indices)[:min(100, len(train_indices))]:
            try:
                start_idx = idx
                end_idx = start_idx + self.max_timesteps
                target_idx = start_idx + self.max_timesteps + PREDICTION_HORIZON - 1
              
                feature_t = self.node_features[start_idx:end_idx]
                feature_tensors.append(feature_t)
              
                target_t = self.node_features[target_idx][:, self.feature_idx]
                target_tensors.append(target_t)
            except IndexError:
                continue
      
        # 计算特征均值和标准
        if feature_tensors:
            all_features = torch.cat(feature_tensors, dim=0)
            self.feature_mean = torch.mean(all_features, dim=(0, 1, 2), keepdim=True)
            self.feature_std = torch.std(all_features, dim=(0, 1, 2), keepdim=True)
          
            # 避免除以
            self.feature_std[self.feature_std < 1e-5] = 1.0
            print(f"特征规范化参数 - Mean: {self.feature_mean.squeeze().tolist()}, Std: {self.feature_std.squeeze().tolist()}")
        else:
            print("警告: 无有效特征用于规范化计算")
            self.feature_mean = torch.zeros_like(self.node_features[0][0][0]).unsqueeze(0).unsqueeze(0).unsqueeze(0)
            self.feature_std = torch.ones_like(self.node_features[0][0][0]).unsqueeze(0).unsqueeze(0).unsqueeze(0)
      
        # 应用特征规范化
        self.node_features = (self.node_features - self.feature_mean) / self.feature_std
      
        # 计算目标统计量
        if target_tensors:
            all_targets = torch.cat(target_tensors, dim=0)
            self.target_mean = torch.mean(all_targets)
            self.target_std = torch.std(all_targets)
          
            if self.target_std < 1e-5:
                self.target_std = 1.0
            print(f"目标规范化参数 - Mean: {self.target_mean.item():.4f}, Std: {self.target_std.item():.4f}")
        else:
            self.target_mean = 0.0
            self.target_std = 1.0

        # 标准化邻接矩阵
        for year in self.edge_matrices:
            adj = self.edge_matrices[year]
            max_val = adj.max()
            if max_val > 0:
                self.edge_matrices[year] = adj / max_val

    def __len__(self):
        return len(self.valid_start_indices)

    def __getitem__(self, idx):
        start_idx = self.valid_start_indices[idx]
        end_idx = start_idx + self.max_timesteps
        target_idx = start_idx + self.max_timesteps + PREDICTION_HORIZON - 1
      
        # 节点特征序列
        try:
            node_features = self.node_features[start_idx:end_idx]
          
            # 时间序列邻接矩阵
            years = self.years[start_idx:end_idx]
            adj_matrices = []
          
            for year in years:
                if year in self.edge_matrices:
                    adj_matrices.append(self.edge_matrices[year])
                else:
                    adj_matrices.append(torch.zeros((self.global_num_nodes, self.global_num_nodes)))
          
            # 目标标签
            if target_idx < len(self.node_features):
                target_features = self.node_features[target_idx][:, self.feature_idx]  # [N]
            else:
                target_features = torch.zeros(self.global_num_nodes)
        except IndexError as e:
            print(f"索引错误: 起始idx={start_idx}, 结束idx={end_idx}, 目标idx={target_idx}, 最大索引={len(self.node_features)-1}")
            raise e
          
        # 创建邻接矩阵堆栈
        adj_stack = torch.stack(adj_matrices).unsqueeze(1)  # [T, 1, N, N]
      
        return {
            'node_features': node_features.clone().detach(),
            'adjacency': adj_stack.clone().detach(),
            'target': target_features.clone().detach(),
            'num_nodes': self.global_num_nodes
        }

# ================== 增强的时空图神经网络 ==================
class RobustSTGNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, timesteps, dropout=0.3):
        super().__init__()
        self.timesteps = timesteps
      
        # 特征嵌入层
        self.feature_embed = nn.Linear(input_dim, hidden_dim)
      
        # 添加层标准化
        self.layer_norm = nn.LayerNorm(hidden_dim)
      
        # 时间特征提取
        self.temporal_cnn = nn.Sequential(
            nn.Conv1d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=3, padding=1),
            nn.GELU()
        )
      
        # 图注意力层
        self.gat_conv = nn.ModuleList([
            nn.MultiheadAttention(hidden_dim, num_heads=4, dropout=dropout, batch_first=True)
            for _ in range(timesteps)
        ])
      
        # 特征融合层
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
      
        # 预测模块
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
      
        # 参数初始化
        self.init_weights()
      
        # 初始化规范化参数
        self.feature_mean = None
        self.feature_std = None
        self.target_mean = None
        self.target_std = None

    def set_normalization_params(self, feature_mean, feature_std):
        self.feature_mean = feature_mean
        self.feature_std = feature_std

    def init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name:
                if len(param.shape) > 1:
                    nn.init.xavier_uniform_(param, gain=nn.init.calculate_gain('relu'))
                else:
                    nn.init.uniform_(param, -0.05, 0.05)
            elif 'bias' in name:
                nn.init.constant_(param, 0.01)
              
    def protected_forward(self, x, adj):
        """含异常值保护的模型前向传播"""
        # 1. 检查输入有效性
        if torch.isnan(x).any() or torch.isinf(x).any():
            print("检测到输入中的无效数值!")
            return None
      
        # 2. 限制张量值范围
        x = torch.clamp(x, min=-10, max=10)
      
        # 3. 特征嵌入
        x_embed = self.feature_embed(x)  # [B, T, N, H]
      
        # 4. 应用层标准化防止梯度爆炸
        x_embed = self.layer_norm(x_embed)
      
        # 5. 时间特征提取
        B, T, N, H = x_embed.shape
        temporal_outputs = []
        for node_idx in range(N):
            node_features = x_embed[:, :, node_idx, :]  # [B, T, H]
          
            # 时间特征提取 - 对每个节点单独进行
            temp_features = node_features.permute(0, 2, 1)  # [B, H, T]
            temp_features = self.temporal_cnn(temp_features)  # [B, H, T]
            temp_features = temp_features.permute(0, 2, 1)  # [B, T, H]
          
            temporal_outputs.append(temp_features)
      
        # 组合所有节点的时间特征
        temporal_features = torch.stack(temporal_outputs, dim=2)  # [B, T, N, H]
      
        # 6. 空间特征提取
        spatial_features = []
        for time_idx in range(T):
            time_features = temporal_features[:, time_idx]  # [B, N, H]
            attn_output, _ = self.gat_conv[time_idx](time_features, time_features, time_features)
            spatial_features.append(attn_output)
      
        spatial_features = torch.stack(spatial_features, dim=1)  # [B, T, N, H]
      
        # 7. 特征融合
        temporal_flattened = temporal_features.view(B, T, N, -1)
        spatial_flattened = spatial_features.view(B, T, N, -1)
        fused_features = torch.cat([temporal_flattened, spatial_flattened], dim=-1)
        fused_features = self.fusion_layer(fused_features)  # [B, T, N, H]
      
        # 8. 取最后一个时间步的特征
        last_time = fused_features[:, -1]  # [B, N, H]
      
        # 9. 预测
        predictions = self.predictor(last_time)  # [B, N, output_dim]
        return predictions.squeeze(-1)  # [B, N]

    def forward(self, x, adj):
        return self.protected_forward(x, adj)

# ================== 自定义 Collate 函数 ==================
def dynamic_collate_fn(batch):
    if len(batch) == 0:
        raise ValueError("空批次!")
  
    batch_size = len(batch)
  
    # 节点特征
    node_features_list = [item['node_features'] for item in batch]
  
    # 获取批次中的最大时间步数和节点数
    max_timesteps = max([nf.size(0) for nf in node_features_list])
    num_nodes = batch[0]['num_nodes']  # 所有样本的节点数相同
  
    # 填充节点特征序列
    padded_node_features = torch.zeros(
        (batch_size, max_timesteps, num_nodes, 6), 
        dtype=torch.float
    )
  
    # 填充邻接矩阵
    padded_adjacency = torch.zeros(
        (batch_size, max_timesteps, 1, num_nodes, num_nodes),
        dtype=torch.float
    )
  
    for i, item in enumerate(batch):
        T = item['node_features'].size(0)
        padded_node_features[i, :T] = item['node_features']
        padded_adjacency[i, :T] = item['adjacency']
  
    # 目标
    targets = torch.stack([item['target'] for item in batch])
  
    return {
        'node_features': padded_node_features,
        'adjacency': padded_adjacency,
        'target': targets,
        'num_timesteps': max_timesteps,
        'num_nodes': num_nodes
    }

# ================== 增强的模型训练函数（含梯度监控） ==================
def train_with_protected_forward(model, train_data, val_data, criterion, optimizer, num_epochs=50, plot_period=5):
    model = model.to(DEVICE)
    model.train()
  
    history = {
        'train_loss': [], 
        'val_loss': [], 
        'best_val': float('inf'),
        'best_model_dict': None,
        'gradient_history': []
    }

    # 创建数据加载器
    train_loader = DataLoader(
        train_data, 
        batch_size=min(4, len(train_data)),  # 更小的批次大小
        shuffle=True,
        collate_fn=dynamic_collate_fn,
    )
  
    if val_data:
        val_loader = DataLoader(
            val_data, 
            batch_size=1,
            shuffle=False,
            collate_fn=dynamic_collate_fn,
        )
    else:
        val_loader = None

    print(f"\n训练集大小: {len(train_data)}, 验证集大小: {len(val_data) if val_data else 0}")
    print(f"训练批次: {len(train_loader)}, 验证批次: {len(val_loader) if val_loader else 0}")

    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
  
    # 梯度监控设置
    total_steps = 0
    grad_history = {
        'min': [],
        'mean': [],
        'max': [],
        'nan_count': 0,
        'inf_count': 0,
        'times': []
    }
  
    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        train_samples = 0
        nan_loss_count = 0
      
        # 训练阶段
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}"):
            # 获取批数据
            node_features = batch['node_features'].to(DEVICE)
            adjacency = batch['adjacency'].to(DEVICE)
            targets = batch['target'].to(DEVICE)
            batch_size = targets.size(0)
          
            # 模型前向传播（使用受保护版本）
            predictions = model.protected_forward(node_features, adjacency)
          
            if predictions is None:
                print("跳过无效批次（受保护前向失败）")
                continue
              
            # 确保预测和目标形状一致
            if predictions.shape != targets.shape:
                predictions = predictions.view_as(targets)
          
            # 计算损失
            try:
                loss = criterion(predictions, targets)
            except Exception as e:
                print(f"损失计算失败: {e}")
                nan_loss_count += 1
                continue
              
            # 跳过无效损失
            if torch.isnan(loss) or torch.isinf(loss):
                nan_loss_count += 1
                print(f"训练中检测到无效损失: 跳过批次")
                continue
              
            # 检查损失值范围
            if loss.item() > 1e8:
                nan_loss_count += 1
                print(f"训练中检测到大损失值: {loss.item():.4f}, 跳过批次")
                continue
              
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
          
            # 梯度监控 - 在每个训练步骤后记录
            current_grads = []
            nan_found = False
            inf_found = False
          
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad = param.grad.data
                  
                    # 检测异常梯度
                    if torch.isnan(grad).any():
                        nan_found = True
                    if torch.isinf(grad).any():
                        inf_found = True
                  
                    # 计算梯度的L2范数
                    grad_norm = torch.norm(param.grad.data, p=2).item()
                    current_grads.append(grad_norm)
          
            if nan_found:
                grad_history['nan_count'] += 1
                print("检测到梯度中的NaN值!")
            if inf_found:
                grad_history['inf_count'] += 1
                print("检测到梯度中的Inf值!")
          
            # 仅当有有效梯度时记录
            if current_grads:
                grad_history['min'].append(min(current_grads))
                grad_history['mean'].append(np.mean(current_grads))
                grad_history['max'].append(max(current_grads))
                grad_history['times'].append(total_steps)
          
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)  # 增加梯度裁剪阈值
          
            # 避免使用梯度异常值更新
            if not nan_found and not inf_found:
                optimizer.step()
                total_loss += loss.item() * batch_size
                train_samples += batch_size
              
            total_steps += 1
      
        # 计算平均训练损失
        if train_samples > 0:
            avg_train_loss = total_loss / train_samples
        else:
            avg_train_loss = float('nan')
            print(f"警告: 当前epoch没有有效的训练样本 (NaN损失计数: {nan_loss_count})")
        history['train_loss'].append(avg_train_loss)
      
        # 验证阶段
        avg_val_loss = float('nan')
        if val_loader:
            model.eval()
            val_loss = 0.0
            val_samples = 0
          
            predictions_list = []
            targets_list = []
          
            with torch.no_grad():
                for batch in val_loader:
                    try:
                        node_features = batch['node_features'].to(DEVICE)
                        adjacency = batch['adjacency'].to(DEVICE)
                        targets = batch['target'].to(DEVICE)
                        batch_size = targets.size(0)
                      
                        predictions = model(node_features, adjacency)
                      
                        # 检查并调整形状
                        if predictions.shape != targets.shape:
                            predictions = predictions.view_as(targets)
                      
                        # 计算损失
                        loss = criterion(predictions, targets)
                      
                        # 跳过无效损失
                        if torch.isnan(loss) or torch.isinf(loss) or loss.item() > 1e8:
                            print(f"验证中检测到无效损失: {loss.item():.4f}")
                            continue
                          
                        val_loss += loss.item() * batch_size
                        val_samples += batch_size
                      
                        # 保存预测和目标用于分析
                        predictions_list.append(predictions.cpu())
                        targets_list.append(targets.cpu())
                    except (RuntimeError, ValueError) as e:
                        print(f"验证失败: {type(e).__name__} - {e}")
                        continue
          
            if val_samples > 0:
                avg_val_loss = val_loss / val_samples
            else:
                avg_val_loss = float('nan')
                print(f"警告: 当前epoch没有有效的验证样本")
              
            history['val_loss'].append(avg_val_loss)
          
            # 保存最佳模型
            if not np.isnan(avg_val_loss) and avg_val_loss < history['best_val']:
                history['best_val'] = avg_val_loss
                history['best_model_dict'] = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), 'best_model.pth')
                print(f"⭐ 保存新模型 (验证损失: {avg_val_loss:.6f})")
              
                # 保存预测结果
                if predictions_list:
                    all_preds = torch.cat(predictions_list, dim=0)
                    all_targets = torch.cat(targets_list, dim=0)
                    history['predictions'] = all_preds.numpy()
                    history['targets'] = all_targets.numpy()
          
        else:
            history['val_loss'].append(float('nan'))
      
        # 保存梯度历史
        history['gradient_history'] = copy.deepcopy(grad_history)
      
        # 更新学习率
        if not np.isnan(avg_val_loss):
            scheduler.step(avg_val_loss)
        else:
            scheduler.step(avg_train_loss if not np.isnan(avg_train_loss) else 1.0)
      
        # 输出当前学习率和梯度状态
        current_lr = optimizer.param_groups[0]['lr']
      
        grad_summary = ""
        if grad_history['min']:
            grad_summary = (f"梯度状态 - Min: {min(grad_history['min']):.4f}, "
                         f"Avg: {np.mean(grad_history['mean']):.4f}, "
                         f"Max: {max(grad_history['max']):.4f}, "
                         f"NaN: {grad_history['nan_count']}, Inf: {grad_history['inf_count']}")
      
        print(f"Epoch {epoch}/{num_epochs} - " 
              f"Train Loss: {avg_train_loss:.6f}, " 
              f"Val Loss: {avg_val_loss:.6f}, "
              f"LR: {current_lr:.7f}, "
              f"{grad_summary}")
      
        # 定期绘制训练历史和梯度监控
        if epoch % plot_period == 0 or epoch == num_epochs:
            try:
                plot_training_history(history, epoch)
                plot_gradient_history(history, epoch)
            except Exception as e:
                print(f"绘图失败: {e}, 跳过")

    # 训练结束，加载最佳模型
    if history['best_model_dict'] is not None:
        try:
            model.load_state_dict(torch.load('best_model.pth'))
            print(f"加载最佳模型，验证损失: {history['best_val']:.6f}")
        except:
            print("警告: 加载最佳模型失败，使用最后一个模型")
    return model, history
def plot_training_history(history, epoch=None):
    """Plot training history charts"""
    plt.figure(figsize=(15, 10))
  
    # 1. Training and validation loss curves
    plt.subplot(2, 2, 1)
    if not all(np.isnan(history['train_loss'])):
        plt.plot(history['train_loss'], 'b-', lw=2, label='Train Loss')
  
    if 'val_loss' in history and not all(np.isnan(history['val_loss'])):
        plt.plot(history['val_loss'], 'r--', lw=2, label='Validation Loss')
  
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
  
    # 2. Predictions vs True Values (if available)
    if 'predictions' in history and 'targets' in history:
        plt.subplot(2, 2, 2)
        predictions = history['predictions'].flatten()
        targets = history['targets'].flatten()
      
        if len(predictions) > 2000:
            indices = np.random.choice(len(predictions), 2000, replace=False)
            predictions = predictions[indices]
            targets = targets[indices]
      
        corr = pearsonr(predictions, targets)[0] if len(predictions) > 1 else 0.0
        plt.scatter(targets, predictions, alpha=0.3, c='green')
          
        min_val = min(np.min(targets), np.min(predictions))
        max_val = max(np.max(targets), np.max(predictions))
          
        plt.plot([min_val, max_val], [min_val, max_val], 'r--')
        plt.title(f'Predictions vs True Values (Correlation: {corr:.4f})')
        plt.xlabel('True Values')
        plt.ylabel('Predictions')
        plt.grid(True)
  
    # 3. Error Distribution (if available)
    if 'predictions' in history and 'targets' in history:
        plt.subplot(2, 2, 3)
        errors = predictions - targets
        if len(errors) > 0:
            plt.hist(errors, bins=50, density=True, alpha=0.7, color='purple')
            plt.axvline(x=0, color='r', linestyle='--')
            plt.title(f'Error Distribution (Mean: {np.mean(errors):.4f}, Std: {np.std(errors):.4f})')
            plt.xlabel('Error')
            plt.grid(True)
  
    # 4. Loss curves (log scale)
    plt.subplot(2, 2, 4)
    train_loss = [l for l in history['train_loss'] if not np.isnan(l)]
    if train_loss:
        plt.semilogy(train_loss, 'b-', lw=2, label='Train Loss')
  
    if 'val_loss' in history:
        val_loss = [l for l in history['val_loss'] if not np.isnan(l)]
        if val_loss:
            plt.semilogy(val_loss, 'r--', lw=2, label='Validation Loss')
  
    plt.title('Loss (Log Scale)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss(log)')
    plt.legend()
    plt.grid(True)
  
    title = f"Training History [Up to Epoch {epoch}]" if epoch else "Training History"
    plt.suptitle(title, fontsize=16)
  
    plt.tight_layout(rect=[0, 0, 1, 0.96])
  
    try:
        plot_file = f'training_{epoch}.png' if isinstance(epoch, int) else 'training_history.png'
        plt.savefig(plot_file, dpi=120)
        plt.close()
    except Exception as e:
        print(f"Failed to save plots: {e}")

def plot_gradient_history(history, epoch):
    """Plot gradient variation history"""
    if not history['gradient_history']['min']:
        return
  
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plt.figure(figsize=(12, 8))
      
        # Gradient minimum
        plt.subplot(2, 2, 1)
        plt.plot(history['gradient_history']['times'], history['gradient_history']['min'], 'b-')
        plt.yscale('log')
        plt.title('Gradient Minimum Variation')
        plt.xlabel('Training Steps')
        plt.ylabel('Gradient Norm (Log Scale)')
        plt.grid(True)
      
        # Gradient mean
        plt.subplot(2, 2, 2)
        plt.plot(history['gradient_history']['times'], history['gradient_history']['mean'], 'g-')
        plt.yscale('log')
        plt.title('Gradient Mean Variation')
        plt.xlabel('Training Steps')
        plt.ylabel('Gradient Norm (Log Scale)')
        plt.grid(True)
      
        # Gradient maximum
        plt.subplot(2, 2, 3)
        plt.plot(history['gradient_history']['times'], history['gradient_history']['max'], 'r-')
        plt.yscale('log')
        plt.title('Gradient Maximum Variation')
        plt.xlabel('Training Steps')
        plt.ylabel('Gradient Norm (Log Scale)')
        plt.grid(True)
      
        # Gradient distribution histogram
        plt.subplot(2, 2, 4)
        all_grads = history['gradient_history']['min'] + history['gradient_history']['mean'] + history['gradient_history']['max']
        log_all_grads = np.log10(np.clip(all_grads, 1e-15, None))
        plt.hist(log_all_grads, bins=30, alpha=0.7, color='purple')
        plt.xlabel('Gradient Norm (log10)')
        plt.ylabel('Frequency')
        plt.title(f'Gradient Distribution (Total={len(all_grads)})')
        plt.grid(True)
      
        plt.suptitle(f'Gradient Monitoring (Epoch {epoch})', fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
      
        try:
            plt.savefig(f'gradient_history_epoch_{epoch}.png', dpi=120)
            plt.close()
        except Exception as e:
            print(f"Failed to save gradient history plots: {e}")

# ================== 增强的主函数 ==================
if __name__ == "__main__":
    print("\n====== 开始训练GDP预测模型 ======")
  
    # 设置参数
    torch.manual_seed(42)
    np.random.seed(42)
  
    # 加载数据集
    print("加载和预处理数据集...")
    feature_idx = [3]  # 预测GDP (索引为3)
    graph_folder_path = "/mnt/hubu/graph_snapshots"
  
    try:
        dataset = DynamicTradeDataset(
            graph_folder=graph_folder_path,
            features_to_predict=feature_idx,
            max_timesteps_per_sample=TIMESTEPS_PER_SAMPLE
        )
        print("数据集加载成功!")
        print(f"- 有效的训练样本数: {len(dataset)}")
        print(f"- 覆盖的国家数: {len(dataset.node_codes)}")
        print(f"- 年份范围: {min(dataset.years)} 到 {max(dataset.years)}")
      
        # 规范化数据集
        dataset.normalize_dataset()
      
    except Exception as e:
        print(f"数据集加载失败: {type(e).__name__} - {e}")
        import traceback
        traceback.print_exc()
        exit()
  
    # 划分训练集和验证集 (80-20)
    try:
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
      
        train_dataset, val_dataset = random_split(
            dataset, 
            [train_size, val_size], 
            generator=torch.Generator().manual_seed(42)
        )
        print(f"训练集: {len(train_dataset)} 样本, 验证集: {len(val_dataset)} 样本")
    except:
        # 如果分割失败，只使用训练集
        train_dataset = dataset
        val_dataset = None
        print("警告: 验证集创建失败，只使用训练集")
        print(f"训练集: {len(train_dataset)} 样本, 验证集: 0 样本")
  
    # 调整批次大小为训练集大小（如果太小）
    if len(train_dataset) < BATCH_SIZE:
        BATCH_SIZE = max(1, len(train_dataset))
        print(f"调整批次大小为: {BATCH_SIZE}")

    # 初始化模型
    model = RobustSTGNN(
        input_dim=6,
        hidden_dim=HIDDEN_DIM,
        output_dim=1,
        timesteps=TIMESTEPS_PER_SAMPLE
    )
  
    # 传递规范化参数给模型
    model.set_normalization_params(dataset.feature_mean, dataset.feature_std)
  
    # 打印模型信息
    print("\n模型架构:")
    print(model)
    print(f"可训练参数总数: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
  
    # 移动模型到设备
    model = model.to(DEVICE)
  
    # 鲁棒损失函数
    criterion = torch.nn.HuberLoss(reduction='mean', delta=1.0)
  
    # 优化器 - 带权重衰减和学习率预热
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=LEARNING_RATE, 
        weight_decay=1e-5  # 增加权重衰减
    )
  
    # 学习率预热调度器
    warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, 
        lr_lambda=lambda epoch: min(1.0, (epoch + 1) / 5)
    )
  
    # 训练模型
    print(f"\n开始训练，共 {NUM_EPOCHS} 个epoch...")
    try:
        trained_model, history = train_with_protected_forward(
            model=model,
            train_data=train_dataset,
            val_data=val_dataset,
            criterion=criterion,
            optimizer=optimizer,
            num_epochs=NUM_EPOCHS,
            plot_period=2  # 更频繁地绘图
        )
    except KeyboardInterrupt:
        print("\n训练被中断，保存当前模型...")
        torch.save(model.state_dict(), 'interrupted_model.pth')
        print("模型已保存为 'interrupted_model.pth'")
        exit()
    except Exception as e:
        print(f"训练失败: {type(e).__name__} - {e}")
        traceback.print_exc()
        torch.save(model.state_dict(), 'error_model.pth')
        print("模型已保存为 'error_model.pth'")
        history = None
        trained_model = model
  
    # 最终分析
    if history and 'val_loss' in history:
        if history['best_val'] != float('inf'):
            print(f"训练完成! 最佳验证损失: {history['best_val']:.6f}")
        else:
            print("训练完成! 但未记录到有效验证损失")
          
    # 保存最终模型
    if trained_model is not None:
        torch.save({
            'model_state_dict': trained_model.state_dict(),
            'feature_mean': dataset.feature_mean,
            'feature_std': dataset.feature_std,
            'target_mean': dataset.target_mean,
            'target_std': dataset.target_std
        }, 'final_gdp_predictor.pth')
        print("最终模型已保存为 'final_gdp_predictor.pth'")
  
    # 保存训练历史（如果有）
    if history is not None:
        try:
            with open('training_history.pkl', 'wb') as f:
                pickle.dump(history, f)
            print("训练历史已保存为 'training_history.pkl'")
        except:
            print("无法保存训练历史")
  
    print("====== 训练结束 ======")这个代码可以写markdown格式去展示吗