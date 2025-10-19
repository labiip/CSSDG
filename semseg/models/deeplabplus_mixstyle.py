import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch
import torch.nn as nn
import torch.nn.functional as F
from aspp import build_aspp
from decoder import build_decoder
from semseg.models.backbones import build_backbone

# * DeepLapV3 —— MobileV2 网络重构搭建
# * 2023.9.12

class DeepLab(nn.Module):

    def __init__(
        self,
        backbone='resnet',
        output_stride=16,
        num_classes=5,
        sync_bn=False,
        mixstyle_layers=[1, 2],
        random_type=None,
    ):
        super(DeepLab, self).__init__()
        self.mixstyle_layers = mixstyle_layers
        self.random = random_type
        if backbone == 'drn':
            output_stride = 8


        BatchNorm = nn.BatchNorm2d

        self.backbone = build_backbone(backbone, output_stride, BatchNorm, self.mixstyle_layers, random_type=self.random)
        self.aspp = build_aspp(backbone, output_stride, BatchNorm)
        self.decoder = build_decoder(num_classes, backbone, BatchNorm)

    def forward(self, input, extract_feature=False):
        #-----------------------------------------#
        #   获得两个特征层
        #   low_level_features: 浅层特征-进行卷积处理
        #   x : 主干部分-利用ASPP结构进行加强特征提取
        #-----------------------------------------#
        x, low_level_feat, x_raw, x_raw_low = self.backbone(input)
        # x, low_level_feat = self.backbone(input)

        x_aspp, x_raw_aspp = self.aspp(x, x_raw)  #这里的x才是baseline想要的特征1,256,16,16
        # x = self.aspp(x)  #这里的x才是baseline想要的特征1,256,16,16

        x, x_raw = self.decoder(x_aspp, low_level_feat, x_raw_aspp, x_raw_low)
        # x = self.decoder(x, low_level_feat)

        x = F.interpolate(x,
                          size=input.size()[2:],
                          mode='bilinear',
                          align_corners=True)

        x_raw = F.interpolate(x_raw,
                              size=input.size()[2:],
                              mode='bilinear',
                              align_corners=True)
        if self.training:
            return x, None, x_aspp  #B,1,256,256
        return x

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def freeze_para(self):
        for param in self.backbone.parameters():
            param.requires_grad = False


if __name__ == "__main__":
    model = DeepLab(backbone='mobilenet',
                    output_stride=16,
                    mixstyle_layers=[1, 2],
                    random_type='MixStyleWithCA',
                    num_classes=8)
    model.eval()
    input = torch.rand(1, 3, 256, 256)
    output = model(input)
    print(output[0].shape)  #1, 1, 256, 256
    # print(output[1].shape)  #1, 1, 256, 256
    from semseg.utils.utils import count_parameters
    print(f'model params cnt: {count_parameters(model)}MB')