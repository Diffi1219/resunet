import torch
import torch.nn as nn
import torchvision.models as models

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

class ResNet34UNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=1, *, pretrained=True):
        super().__init__()
        
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet34(weights=weights)

        if in_channels != 3:
            old_conv = resnet.conv1
            new_conv = nn.Conv2d(
                in_channels, 
                old_conv.out_channels, 
                kernel_size=old_conv.kernel_size, 
                stride=old_conv.stride, 
                padding=old_conv.padding, 
                bias=old_conv.bias is not None
            )
            
            with torch.no_grad():
                new_conv.weight[:, :3, :, :] = old_conv.weight[:, : , :, :]
                new_conv.weight[:, 3:4, :, :] = old_conv.weight[:, 0:1, :, :]

            resnet.conv1 = new_conv #把改好的conv1卷积层替换掉原来的卷积层

        self.base_layers = list(resnet.children())
        
        # Encoder 阶段
        self.layer0 = nn.Sequential(*self.base_layers[:3])   #尺寸减半，通道数升为64，后面跳跃连接使用
        self.layer0_pool = self.base_layers[3]               # 尺寸再减半，通道数不变
        self.layer1 = self.base_layers[4]                    # Stage 1 (通道 64, 尺寸不变)
        self.layer2 = self.base_layers[5]                    # Stage 2 (通道 128, 尺寸减半)
        self.layer3 = self.base_layers[6]                    # Stage 3 (通道 256, 尺寸减半)
        self.layer4 = self.base_layers[7]                    # Stage 4 (通道 512, 尺寸减半)                
        
        # Decoder 阶段（逻辑保持不变）
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(256 + 256, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(128 + 128, 128)
        
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(64 + 64, 64)
        
        self.up4 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.conv_up4 = DoubleConv(64 + 64, 64)
        
        self.up5 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv_up5 = DoubleConv(32, 32)
        
        self.outc = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        x0 = self.layer0(x)         
        x1 = self.layer1(self.layer0_pool(x0)) 
        x2 = self.layer2(x1)         
        x3 = self.layer3(x2)         
        x4 = self.layer4(x3)         
        
        x = self.up1(x4)
        x = torch.cat([x, x3], dim=1) 
        x = self.conv_up1(x)
        
        x = self.up2(x)
        x = torch.cat([x, x2], dim=1) 
        x = self.conv_up2(x)
        
        x = self.up3(x)
        x = torch.cat([x, x1], dim=1) 
        x = self.conv_up3(x)
        
        x = self.up4(x)
        x = torch.cat([x, x0], dim=1) 
        x = self.conv_up4(x)
        
        x = self.up5(x)               
        x = self.conv_up5(x)
        
        return self.outc(x)

if __name__ == '__main__':
    model = ResNet34UNet(out_channels=1)
    dummy_input = torch.randn(1, 4, 512, 512) # 当前使用 3 通道测试
    output = model(dummy_input)
    print(f"输出形状: {output.shape}") # [1, 1, 512, 512]
