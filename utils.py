import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os
import numpy as np

class PhysicsLoss(nn.Module):
    def __init__(self, weights=None):
        """
        Args:
            weights (list): 5个浮点数，对应 [基频, 低压倍频, 高压倍频, 组合频, 噪声] 的Loss权重
        """
        super(PhysicsLoss, self).__init__()
        if weights is None:
            # 默认权重均衡，或者你可以加大基频的权重
            weights = [1.0, 1.0, 1.0, 1.0, 1.0]
        
        self.weights = torch.tensor(weights).view(1, -1, 1, 1) # [1, 5, 1, 1]
        self.criterion = nn.MSELoss(reduction='none') # 不做平均，方便手动加权

    def forward(self, output, target):
        # Move weights to device
        if self.weights.device != output.device:
            self.weights = self.weights.to(output.device)
            
        # 计算每个像素的 MSE
        loss = self.criterion(output, target) # [B, 5, H, W]
        
        # 加权
        weighted_loss = loss * self.weights
        
        # 返回平均值
        return weighted_loss.mean()

def save_checkpoint(state, filename="my_checkpoint.pth.tar"):
    print(f"=> Saving checkpoint to {filename}")
    torch.save(state, filename)

def load_checkpoint(checkpoint_file, model, optimizer=None):
    print(f"=> Loading checkpoint from {checkpoint_file}")
    checkpoint = torch.load(checkpoint_file)
    model.load_state_dict(checkpoint["state_dict"])
    if optimizer:
        optimizer.load_state_dict(checkpoint["optimizer"])

def visualize_batch(inputs, targets, outputs, epoch, idx, save_dir='picture'):
    """
    绘制一个 Batch 中的第一个样本进行对比
    Inputs: [B, 5, H, W] (Ch0是混合谱, Ch1-4是Mask)
    Targets: [B, 5, H, W] (Ch0-3是分量, Ch4是噪声)
    Outputs: [B, 5, H, W] (模型预测)
    """
    # 取 Batch 中的第 0 个样本，并转到 CPU numpy
    inp = inputs[0].detach().cpu().numpy()
    tar = targets[0].detach().cpu().numpy()
    out = outputs[0].detach().cpu().numpy()
    
    # 这里的 inp[0] 是混合输入，tar[4] 是噪声标签
    
    fig, axes = plt.subplots(3, 5, figsize=(20, 10))
    plt.suptitle(f'Epoch {epoch} - Batch {idx} Visualization')
    
    titles = ['Base Freq', 'LP Harm', 'HP Harm', 'Comb Freq', 'Noise']
    
    # --- Row 1: Inputs (Masks) ---
    # Col 0: 原始混合输入
    axes[0, 0].imshow(inp[0], aspect='auto', origin='lower', cmap='jet')
    axes[0, 0].set_title("Input: Mixed Spectrogram")
    # Col 1-4: Physics Masks
    for i in range(4):
        axes[0, i+1].imshow(inp[i+1], aspect='auto', origin='lower', cmap='gray')
        axes[0, i+1].set_title(f"Input: Mask {titles[i]}")
        
    # --- Row 2: Targets (Ground Truth) ---
    for i in range(5):
        axes[1, i].imshow(tar[i], aspect='auto', origin='lower', cmap='jet')
        axes[1, i].set_title(f"Target: {titles[i]}")
        
    # --- Row 3: Model Outputs (Predictions) ---
    for i in range(5):
        axes[2, i].imshow(out[i], aspect='auto', origin='lower', cmap='jet', vmin=0, vmax=1)
        axes[2, i].set_title(f"Pred: {titles[i]}")

    plt.tight_layout()
    
    # 确保目录存在
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    plt.savefig(os.path.join(save_dir, f'epoch_{epoch}_batch_{idx}.png'))
    plt.close()