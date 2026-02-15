import os
import yaml
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# 引入你的自定义模块
from dataset import AeroVibDataset
from model import ConfigurableModel
from utils import PhysicsLoss, save_checkpoint, visualize_batch

def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def main():
    # 1. 加载配置
    config_path = 'config/config.yaml'
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"未找到配置文件: {config_path}")
    cfg = load_config(config_path)
    
    print(f"=== 实验名称: {cfg['experiment_name']} ===")
    print(f"=== 模型架构: {cfg['model']['type']} ===")
    
    # 设置设备
    device = torch.device(cfg['device'] if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 2. 准备数据
    train_dataset = AeroVibDataset(
        mat_path=cfg['data']['train_path'], 
        mode='train', 
        noise_std=cfg['data']['noise_std']
    )
    val_dataset = AeroVibDataset(
        mat_path=cfg['data']['val_path'], 
        mode='val', 
        noise_std=0.0 # 验证集通常不加噪
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=cfg['data']['batch_size'], 
        shuffle=True, 
        num_workers=cfg['data']['num_workers'],
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=cfg['data']['batch_size'], 
        shuffle=False, 
        num_workers=cfg['data']['num_workers'],
        pin_memory=True
    )
    
    # 3. 初始化模型
    model = ConfigurableModel(cfg).to(device)
    
    # 4. 定义 Loss 和 优化器
    # 从 config 读取 loss 权重
    loss_weights = cfg['loss']['weights']
    criterion = PhysicsLoss(weights=loss_weights).to(device)
    
    optimizer = optim.Adam(
        model.parameters(), 
        lr=cfg['train']['learning_rate'], 
        weight_decay=cfg['train']['weight_decay']
    )
    
    # 5. 训练循环
    num_epochs = cfg['train']['epochs']
    best_loss = float('inf')
    
    save_dir = os.path.join('models', cfg['experiment_name'])
    os.makedirs(save_dir, exist_ok=True)
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        
        for batch_idx, (inputs, targets) in enumerate(loop):
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # Forward
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
            # 可视化 (每个 epoch 的第一个 batch)
            if batch_idx == 0:
                visualize_batch(inputs, targets, outputs, epoch+1, batch_idx, 
                                save_dir=os.path.join('picture', cfg['experiment_name']))
        
        avg_train_loss = train_loss / len(train_loader)
        
        # --- Validation ---
        if (epoch + 1) % cfg['train']['val_interval'] == 0:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs = inputs.to(device)
                    targets = targets.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item()
            
            avg_val_loss = val_loss / len(val_loader)
            print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.6f}, Val Loss={avg_val_loss:.6f}")
            
            # 保存最优模型
            if avg_val_loss < best_loss:
                best_loss = avg_val_loss
                save_path = os.path.join(save_dir, 'best_model.pth')
                save_checkpoint({
                    'epoch': epoch + 1,
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'config': cfg # 把配置也存进去，方便复现
                }, filename=save_path)
                print(f"--> Best Model Saved (Val Loss: {best_loss:.6f})")

        # 定期保存 Checkpoint
        if (epoch + 1) % cfg['train']['save_interval'] == 0:
            save_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pth')
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
            }, filename=save_path)

if __name__ == '__main__':
    main()