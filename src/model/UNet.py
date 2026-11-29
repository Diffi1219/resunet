import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        
        # 卷积和下采样 (Encoder)
        self.inc = DoubleConv(in_channels, 64) # 512x512
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128)) # 256x256
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256)) # 128x128
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512)) # 64x64
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024)) # 32x32
        
        # 上采样 (Decoder)
        # 使用转置卷积放大图像
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(1024, 512) #双卷积，照片尺寸不变通道数减半
        
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(512, 256)
        
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(256, 128)
        
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up4 = DoubleConv(128, 64)
        
        self.outc = nn.Conv2d(64, out_channels, kernel_size=1) #输出一个1通道的图

    def forward(self, x):
        # 保留了不同的层次信息
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # 解码过程 - 跳跃连接
        x = self.up1(x5)
        x = torch.cat([x4, x], dim=1) # 跳跃连接(按照通道拼接)
        x = self.conv_up1(x)
        
        x = self.up2(x)
        x = torch.cat([x3, x], dim=1)
        x = self.conv_up2(x)
        
        x = self.up3(x)
        x = torch.cat([x2, x], dim=1)
        x = self.conv_up3(x)
        
        x = self.up4(x)
        x = torch.cat([x1, x], dim=1)
        x = self.conv_up4(x)
        
        logits = self.outc(x)
        return logits

# === 测试你的模型 ===
if __name__ == '__main__':
    # 注意：PyTorch 的输入形状必须是 (Batch_Size, Channels, Height, Width)
    # 假设你最后确定使用 4 通道，就把 in_channels 设为 4
    model = UNet(in_channels=4, out_channels=1) 
    
    # 模拟一张 4波段, 512x512 的切片 (Batch Size 设为 2 测试)
    dummy_input = torch.randn(2, 4, 512, 512) 
    
    output = model(dummy_input)
    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}") 
    # 预期输出形状: [2, 1, 512, 512]