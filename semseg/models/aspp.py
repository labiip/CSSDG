import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
sys.path.append('semseg/models')
from MSA import MSA
from MWFC import MWFC


class _ASPPModule(nn.Module):

    def __init__(self, inplanes, planes, kernel_size, padding, dilation,
                 BatchNorm):
        super(_ASPPModule, self).__init__()
        self.atrous_conv = nn.Conv2d(inplanes,
                                     planes,
                                     kernel_size=kernel_size,
                                     stride=1,
                                     padding=padding,
                                     dilation=dilation,
                                     bias=False)

        self.bn = BatchNorm(planes)
        self.relu = nn.ReLU()

        self._init_weight()

    def forward(self, x):
        x = self.atrous_conv(x)
        x = self.bn(x)

        return self.relu(x)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


class _ASPPModule_msa(nn.Module):

    def __init__(self, inplanes, planes, kernel_size, padding, dilation,
                 BatchNorm):
        super(_ASPPModule_msa, self).__init__()
        self.atrous_conv = nn.Conv2d(inplanes,
                                     planes,
                                     kernel_size=kernel_size,
                                     stride=1,
                                     padding=padding,
                                     dilation=dilation,
                                     bias=False)
        self.msa = MSA(planes)
        self.bn = BatchNorm(planes)
        self.relu = nn.ReLU()

        self._init_weight()

    def forward(self, x):
        # print(x.shape)  # 1,320,32,32
        x = self.atrous_conv(x)
        # print(x.shape)    # 1,256,32,32
        x = self.msa(x)
        print(x.shape)
        x = self.bn(x)

        return self.relu(x)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


class _ASPPModule_mwfc(nn.Module):

    def __init__(self, inplanes, planes, kernel_size, padding, dilation,
                 BatchNorm):
        super(_ASPPModule_mwfc, self).__init__()
        self.atrous_conv = nn.Conv2d(inplanes,
                                     planes,
                                     kernel_size=kernel_size,
                                     stride=1,
                                     padding=padding,
                                     dilation=dilation,
                                     bias=False)
        self.mwfc = MWFC(planes, planes, stride=1)
        self.bn = BatchNorm(planes)
        self.relu = nn.ReLU()

        self._init_weight()

    def forward(self, x):

        x = self.atrous_conv(x)
        x = self.mwfc(x)
        x = self.bn(x)

        return self.relu(x)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


class ASPP(nn.Module):

    def __init__(self, backbone, output_stride, BatchNorm):
        super(ASPP, self).__init__()
        if backbone == 'drn':
            inplanes = 512
        elif backbone == 'mobilenet':
            inplanes = 320
        else:
            inplanes = 2048
        if output_stride == 16:
            dilations = [1, 6, 12, 18]
        elif output_stride == 8:
            dilations = [1, 12, 24, 36]
        else:
            raise NotImplementedError

        self.aspp1 = _ASPPModule(inplanes,
                                 256,
                                 1,
                                 padding=0,
                                 dilation=dilations[0],
                                 BatchNorm=BatchNorm)
        self.aspp2 = _ASPPModule(inplanes,
                                  256,
                                  3,
                                  padding=dilations[1],
                                  dilation=dilations[1],
                                  BatchNorm=BatchNorm)
        self.aspp3 = _ASPPModule(inplanes,
                                 256,
                                 3,
                                 padding=dilations[2],
                                 dilation=dilations[2],
                                 BatchNorm=BatchNorm)
        self.aspp4 = _ASPPModule(inplanes,
                                  256,
                                  3,
                                  padding=dilations[3],
                                  dilation=dilations[3],
                                  BatchNorm=BatchNorm)

        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(inplanes, 256, 1, stride=1, bias=False), BatchNorm(256),
            nn.ReLU())
        # ! 1x1卷积进行通道数的降维
        self.conv1 = nn.Conv2d(1280, 256, 1, bias=False)
        self.bn1 = BatchNorm(256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self._init_weight()

    def forward(self, x, x_raw):

        x1 = self.aspp1(x)  # ([16, 256, 16, 16])
        x1_r = self.aspp1(x_raw)  # ([16, 256, 16, 16])

        x2 = self.aspp2(x)
        x2_r = self.aspp2(x_raw)

        x3 = self.aspp3(x)
        x3_r = self.aspp3(x_raw)

        x4 = self.aspp4(x)
        x4_r = self.aspp4(x_raw)

        x5 = self.global_avg_pool(x)
        x5_r = self.global_avg_pool(x_raw)

        # 上采样到和其他特征图大小一致，便于拼接concat
        x5 = F.interpolate(x5,
                           size=x4.size()[2:],
                           mode='bilinear',
                           align_corners=True)
        x = torch.cat((x1, x2, x3, x4, x5), dim=1)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x5_r = F.interpolate(x5_r,
                             size=x4_r.size()[2:],
                             mode='bilinear',
                             align_corners=True)
        x_r = torch.cat((x1_r, x2_r, x3_r, x4_r, x5_r), dim=1)

        x_r = self.conv1(x_r)
        x_r = self.bn1(x_r)
        x_r = self.relu(x_r)
        x_r = self.dropout(x_r)
        return x, x_r

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                # m.weight.data.normal_(0, math.sqrt(2. / n))
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


class ASPP_dcam(nn.Module):

    def __init__(self, backbone, output_stride, BatchNorm):
        super(ASPP_dcam, self).__init__()
        if backbone == 'drn':
            inplanes = 512
        elif backbone == 'mobilenet':
            inplanes = 320
        else:
            inplanes = 2048
        if output_stride == 16:
            dilations = [1, 6, 12, 18]
        elif output_stride == 8:
            dilations = [1, 12, 24, 36]
        else:
            raise NotImplementedError

        # self.aspp1 = _ASPPModule_msa(inplanes,
        #                          256,
        #                          1,
        #                          padding=0,
        #                          dilation=dilations[0],
        #                          BatchNorm=BatchNorm)
        self.aspp1 = _ASPPModule(inplanes,
                                 256,
                                 1,
                                 padding=0,
                                 dilation=dilations[0],
                                 BatchNorm=BatchNorm)
        self.aspp2 = _ASPPModule_mwfc(inplanes,
                                  256,
                                  3,
                                  padding=dilations[1],
                                  dilation=dilations[1],
                                  BatchNorm=BatchNorm)
        self.aspp3 = _ASPPModule_mwfc(inplanes,
                                 256,
                                 3,
                                 padding=dilations[2],
                                 dilation=dilations[2],
                                 BatchNorm=BatchNorm)
        self.aspp4 = _ASPPModule_mwfc(inplanes,
                                  256,
                                  3,
                                  padding=dilations[3],
                                  dilation=dilations[3],
                                  BatchNorm=BatchNorm)

        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(inplanes, 256, 1, stride=1, bias=False), BatchNorm(256),
            nn.ReLU())
        # ! 1x1卷积进行通道数的降维
        self.conv1 = nn.Conv2d(1280, 256, 1, bias=False)
        self.bn1 = BatchNorm(256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self._init_weight()

    def forward(self, x, x_raw):
        x1 = self.aspp1(x)  # ([16, 256, 16, 16])
        x1_r = self.aspp1(x_raw)  # ([16, 256, 16, 16])

        x2 = self.aspp2(x)
        x2_r = self.aspp2(x_raw)

        x3 = self.aspp3(x)
        x3_r = self.aspp3(x_raw)

        x4 = self.aspp4(x)
        x4_r = self.aspp4(x_raw)

        x5 = self.global_avg_pool(x)
        x5_r = self.global_avg_pool(x_raw)

        # 上采样到和其他特征图大小一致，便于拼接concat
        x5 = F.interpolate(x5,
                           size=x4.size()[2:],
                           mode='bilinear',
                           align_corners=True)
        x = torch.cat((x1, x2, x3, x4, x5), dim=1)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x5_r = F.interpolate(x5_r,
                             size=x4_r.size()[2:],
                             mode='bilinear',
                             align_corners=True)
        x_r = torch.cat((x1_r, x2_r, x3_r, x4_r, x5_r), dim=1)

        x_r = self.conv1(x_r)
        x_r = self.bn1(x_r)
        x_r = self.relu(x_r)
        x_r = self.dropout(x_r)
        return x, x_r

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                # m.weight.data.normal_(0, math.sqrt(2. / n))
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()



def build_aspp(backbone, output_stride, BatchNorm):
    return ASPP(backbone, output_stride, BatchNorm)

def build_aspp_dcam(backbone, output_stride, BatchNorm):
    return ASPP_dcam(backbone, output_stride, BatchNorm)

