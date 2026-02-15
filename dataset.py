import torch
import h5py
import numpy as np
from torch.utils.data import Dataset

class AeroVibDataset(Dataset):
    def __init__(self, mat_path, mode='train', noise_std=0.0):
        """
        Args:
            mat_path (str): .mat 文件路径
            mode (str): 'train' 或 'val' (目前主要用于区分是否打印信息)
            noise_std (float): 训练时动态添加的高斯噪声标准差 (仅对信号通道生效)
        """
        super(AeroVibDataset, self).__init__()
        self.mode = mode
        self.noise_std = noise_std
        
        print(f"[{mode.upper()}] Loading data from {mat_path} ...")
        
        # 使用 h5py 读取 -v7.3 格式的 .mat 文件
        try:
            with h5py.File(mat_path, 'r') as f:
                # 读取 Input 和 Target
                # 注意：MATLAB [H, W, C, N] -> h5py 读取后变为 [N, C, W, H]
                # 我们需要将其转换为 PyTorch 的标准格式 [N, C, H, W]
                
                # 1. 读取原始数据 (利用 np.array 读取到内存)
                # 如果内存不足，可以改用 lazy loading (不加 np.array)，但在 getitem 里读取会慢
                raw_inputs = np.array(f['TrainInputs'])   # Shape: [N, 5, W, H]
                raw_targets = np.array(f['TrainTargets']) # Shape: [N, 4, W, H]
                
                # 2. 维度校正: [N, C, W, H] -> [N, C, H, W]
                # 交换最后两维 (W 和 H)
                self.inputs = raw_inputs.transpose(0, 1, 3, 2)
                self.targets = raw_targets.transpose(0, 1, 3, 2)
                
        except OSError:
            raise OSError(f"无法读取 {mat_path}。请确保文件存在且是 MATLAB v7.3 格式。")

        # 转换为 PyTorch Tensor (float32)
        self.inputs = torch.FloatTensor(self.inputs)
        self.targets = torch.FloatTensor(self.targets)

        # 数据集统计信息
        self.n_samples = self.inputs.shape[0]
        self.h = self.inputs.shape[2]
        self.w = self.inputs.shape[3]
        
        print(f"[{mode.upper()}] Dataset loaded.")
        print(f"   - Inputs Shape:  {self.inputs.shape} (Batch, 5_Channels, H, W)")
        print(f"   - Targets Shape: {self.targets.shape} (Batch, 4_Channels, H, W)")
        print(f"   - Noise Level:   std={self.noise_std}")

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        """
        返回:
            input_tensor: [5, H, W]
                - Ch0: 混合信号 (Clean_Sum + Noise)
                - Ch1~4: 物理 Masks
            target_tensor: [5, H, W]  <--- 注意这里变成了 5 通道
                - Ch0~3: 纯净标签 (Labels)
                - Ch4:   噪声标签 (Residual)
        """
        # 1. 获取基础数据
        # self.inputs 中 Ch0 是 sum(labels) + 预存微量噪声
        # 但为了训练灵活性，我们通常希望在这里从纯净 Labels 重新构建 Input
        
        # 获取 4 个纯净 Label
        clean_labels = self.targets[idx].clone() # [4, H, W]
        clean_sum = torch.sum(clean_labels, dim=0) # [H, W]
        
        # 获取 4 个 Mask (从 inputs 里拿，因为 inputs Ch1-4 是 Mask)
        masks = self.inputs[idx, 1:, :, :].clone() # [4, H, W]
        
        # 2. 动态生成噪声 (仅在 Train 模式下强度大，Val 模式下强度小或无)
        if self.mode == 'train' and self.noise_std > 0:
            # 生成随机噪声
            noise = torch.randn_like(clean_sum) * self.noise_std
        else:
            # 验证集也可以加少量噪声，或者不加
            noise = torch.zeros_like(clean_sum)
            
        # 3. 构造 Input (Spectrogram Channel)
        # 混合信号 = 纯净信号和 + 噪声
        mixed_input = clean_sum + noise
        
        # (可选) 归一化 Input 到 [0, 1] 防止梯度爆炸
        # 注意：如果 Input 归一化了，Target 也必须对应缩放，否则 Loss 无法下降
        # 这里建议做简单的 Max Scaling
        max_val = mixed_input.max() + 1e-6
        mixed_input = mixed_input / max_val
        
        # === 关键步骤：构造 Targets ===
        # 现在的 Target 应该是归一化后的分量
        # Label_i_new = Label_i_old / max_val
        target_labels = clean_labels / max_val
        
        # 构造噪声标签 (Residual)
        # Noise_Label = Input - Sum(Clean_Labels_Normalized)
        # 这样保证了 sum(targets) == input
        target_noise = mixed_input - torch.sum(target_labels, dim=0)
        
        # 扩维以便拼接: [H, W] -> [1, H, W]
        target_noise = target_noise.unsqueeze(0)
        
        # 拼接最终 Target: [4, H, W] + [1, H, W] -> [5, H, W]
        final_targets = torch.cat([target_labels, target_noise], dim=0)
        
        # 4. 构造最终 Input
        # Ch0: Mixed Spectrogram, Ch1~4: Masks
        # Masks 不需要归一化，因为它们本来就是 0/1 (或者 close to 0/1)
        mixed_input = mixed_input.unsqueeze(0) # [1, H, W]
        final_input = torch.cat([mixed_input, masks], dim=0)

        return final_input, final_targets

if __name__ == '__main__':
    # ================= 测试代码 =================
    # 在命令行直接运行 `python dataset.py` 可以测试数据读取是否正常
    import os
    
    # 假设数据在这个路径 (请根据实际情况修改)
    data_path = './data/Synthetic_TrainData_DAE.mat'
    
    if os.path.exists(data_path):
        # 实例化
        dataset = AeroVibDataset(data_path, mode='train', noise_std=0.05)
        
        # 取出一个样本
        inp, tar = dataset[0]
        
        print("\n=== Sample Check ===")
        print(f"Input Tensor Range: min={inp.min():.4f}, max={inp.max():.4f}")
        print(f"Input Channels: {inp.shape[0]} (Expected 5: Data + 4 Masks)")
        print(f"Target Channels: {tar.shape[0]} (Expected 4: Labels)")
        
        # 检查 Mask 是否还是二值 (0或1)
        mask_slice = inp[1, :, :]
        print(f"Mask Channel Check (Ch1): Unique values = {torch.unique(mask_slice)}")
        
        print("Dataset test passed!")
    else:
        print(f"文件 {data_path} 不存在，跳过测试。")