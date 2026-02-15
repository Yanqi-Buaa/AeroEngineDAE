import torch
import torch.nn as nn
import torch.nn.functional as F

class RectConvBlock(nn.Module):
    """
    非对称卷积块：
    Layer 1: 自定义大矩形核 (提取长条带物理特征)
    Layer 2: 1x1 或 3x3 小核 (特征融合与修正，减少参数量)
    """
    def __init__(self, in_ch, out_ch, k_size, padding):
        super().__init__()
        
        # 第一层：大核，负责“看形状”
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
        
        # 第二层：小核(3x3)，负责“理特征”
        # padding=1 保证尺寸不变
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class Down(nn.Module):
    def __init__(self, in_ch, out_ch, k_size, padding):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            RectConvBlock(in_ch, out_ch, k_size, padding)
        )

    def forward(self, x):
        return self.pool_conv(x)

class Up(nn.Module):
    def __init__(self, in_ch, out_ch, k_size, padding, use_skip=True):
        super().__init__()
        self.use_skip = use_skip
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        conv_in_ch = in_ch if use_skip else in_ch // 2
        self.conv = RectConvBlock(conv_in_ch, out_ch, k_size, padding)

    def forward(self, x1, x2=None):
        x1 = self.up(x1)
        if self.use_skip and x2 is not None:
            diffY = x2.size()[2] - x1.size()[2]
            diffX = x2.size()[3] - x1.size()[3]
            x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                            diffY // 2, diffY - diffY // 2])
            x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class ConfigurableModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        conf = config['model']
        self.model_type = conf['type']
        use_skip = (self.model_type == 'UNet')
        
        n_in = conf['in_channels']
        n_out = conf['out_channels']
        base = conf['base_channels']
        
        # === 新增：通道数上限控制 ===
        # 防止到了 Bottleneck 变成 512 或 1024，对于频谱任务完全没必要
        max_ch = conf.get('max_channels', 128) 
        
        # 计算各层通道数
        c1 = min(base, max_ch)
        c2 = min(base * 2, max_ch)
        c3 = min(base * 4, max_ch)
        c4 = min(base * 8, max_ch) # Bottleneck
        
        ks = conf['kernels'] 
        
        # Encoder
        # Inc: Layer 1
        self.inc = RectConvBlock(n_in, c1, k_size=ks[0][0], padding=ks[0][1])
        # Down1: Layer 2
        self.down1 = Down(c1, c2, k_size=ks[1][0], padding=ks[1][1])
        # Down2: Layer 3
        self.down2 = Down(c2, c3, k_size=ks[2][0], padding=ks[2][1])
        
        # Bottleneck: Layer 4
        # 改进：瓶颈层我们强制使用 1x1 卷积或者非常小的核，以极大减少参数
        # 这里为了兼容你的 config 列表，我们还是读取 ks[3]，
        # 但建议在 config 里把 ks[3] 设为 [1, 1] 或 [3, 3]
        self.down3 = Down(c3, c4, k_size=ks[3][0], padding=ks[3][1])
        
        # Decoder
        self.up1 = Up(c4 + c3 if use_skip else c4, c2, k_size=ks[2][0], padding=ks[2][1], use_skip=use_skip)
        self.up2 = Up(c2 + c2 if use_skip else c2, c1, k_size=ks[1][0], padding=ks[1][1], use_skip=use_skip)
        self.up3 = Up(c1 + c1 if use_skip else c1, c1, k_size=ks[0][0], padding=ks[0][1], use_skip=use_skip)
        
        self.outc = nn.Conv2d(c1, n_out, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3) # Bottleneck
        
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        
        return torch.sigmoid(self.outc(x))

# 测试代码
if __name__ == "__main__":
    # 模拟一个 Config 字典
    mock_config = {
        'model': {
            'type': 'UNet', # 试着改成 'AE' 看看会不会报错
            'in_channels': 5,
            'out_channels': 5,
            'base_channels': 32,
            'kernels': [
                [[41, 5], [20, 2]],
                [[25, 3], [12, 1]],
                [[17, 3], [8, 1]],
                [[3, 3],  [1, 1]]
            ]
        }
    }
    model = ConfigurableModel(mock_config)
    dummy_input = torch.randn(2, 5, 256, 150) # Batch, Ch, H, W
    output = model(dummy_input)
    print(f"Model Type: {mock_config['model']['type']}")
    print(f"Input: {dummy_input.shape} -> Output: {output.shape}")