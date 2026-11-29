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
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class ResNet50UNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=1, *, pretrained=True, encoder_weights=None):
        super().__init__()

        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained and not encoder_weights else None
        resnet = models.resnet50(weights=weights)
        if pretrained and encoder_weights:
            resnet.load_state_dict(torch.load(encoder_weights, map_location="cpu", weights_only=True))

        if in_channels != 3:
            old_conv = resnet.conv1
            new_conv = nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None,
            )

            with torch.no_grad():
                if in_channels < 3:
                    new_conv.weight[:, :in_channels, :, :] = old_conv.weight[:, :in_channels, :, :]
                else:
                    new_conv.weight[:, :3, :, :] = old_conv.weight[:, :, :, :]
                    for idx in range(3, in_channels):
                        src_idx = idx % 3
                        new_conv.weight[:, idx : idx + 1, :, :] = old_conv.weight[:, src_idx : src_idx + 1, :, :]

            resnet.conv1 = new_conv

        self.base_layers = list(resnet.children())

        # Encoder
        self.layer0 = nn.Sequential(*self.base_layers[:3])
        self.layer0_pool = self.base_layers[3]
        self.layer1 = self.base_layers[4]  # 256
        self.layer2 = self.base_layers[5]  # 512
        self.layer3 = self.base_layers[6]  # 1024
        self.layer4 = self.base_layers[7]  # 2048

        # Decoder
        self.up1 = nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(1024 + 1024, 1024)

        self.up2 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(512 + 512, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(256 + 256, 256)

        self.up4 = nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2)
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


if __name__ == "__main__":
    model = ResNet50UNet(in_channels=4, out_channels=1)
    dummy_input = torch.randn(1, 4, 512, 512)
    output = model(dummy_input)
    print(f"输出形状: {output.shape}")
