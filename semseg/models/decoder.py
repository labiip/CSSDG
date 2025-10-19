import torch
import torch.nn as nn
import torch.nn.functional as F



class Decoder(nn.Module):

    def __init__(self, num_classes, backbone, BatchNorm):
        super(Decoder, self).__init__()
        if backbone == 'resnet' or backbone == 'drn':
            low_level_inplanes = 256
        elif backbone == 'xception':
            low_level_inplanes = 128
        elif backbone == 'mobilenet':
            low_level_inplanes = 24
        else:
            raise NotImplementedError

        self.conv1 = nn.Conv2d(low_level_inplanes, 48, 1, bias=False)
        self.bn = BatchNorm(304)
        self.relu = nn.ReLU()
        self.last_conv = nn.Sequential(
            nn.Conv2d(304, 256, kernel_size=3, stride=1, padding=1,
                      bias=False), BatchNorm(256), nn.ReLU(), nn.Dropout(0.5),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1,
                      bias=False), BatchNorm(256), nn.ReLU(), nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, kernel_size=1, stride=1))
        self._init_weight()

    def forward(self, x, low_level_feat, x_raw, x_raw_low):
        low_level_feat = self.conv1(low_level_feat)  # ([1, 48, 64, 64])
        x = F.interpolate(x,
                          size=low_level_feat.size()[2:],
                          mode='bilinear',
                          align_corners=True)  #([1, 256, 64, 64])
        x = torch.cat((x, low_level_feat), dim=1)  # 1,304,128,128
        x = self.last_conv(x)

        x_raw_low = self.conv1(x_raw_low)  # ([1, 48, 64, 64])
        x_raw = F.interpolate(x_raw,
                              size=low_level_feat.size()[2:],
                              mode='bilinear',
                              align_corners=True)  #([1, 256, 64, 64])
        x_raw = torch.cat((x_raw, x_raw_low), dim=1)  # 1,304,128,128
        x_raw = self.last_conv(x_raw)

        return x, x_raw

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


def build_decoder(num_classes, backbone, BatchNorm):
    return Decoder(num_classes, backbone, BatchNorm)
