"""
@Project : semantic-segmentation
@File    : deeplabv3plus.py
@IDE     : PyCharm
@Author  : Wang Liu
@Date    : 2022/5/17 下午8:39
@e-mail  : 1183862787@qq.com
"""
import torch
import torch.nn as nn
import torch.utils.model_zoo as modelzoo
import torch.nn.functional as F
import torchvision
from semseg.models.base import BaseModel
from semseg.models.heads import UPerHead
from torch.nn import BatchNorm2d
from semseg.DSA import DepthSimilarityAssessment


def gram_matrix(features):
    # 假设features的形状是[batch_size, channels, height, width]
    b, c, h, w = features.size()
    # 展平height和width维度
    features = features.view(b, c, -1)  # 现在形状是[batch_size, channels, features]
    gram = torch.bmm(features, features.transpose(1, 2))
    return gram

def normalize_gram(gram):
    # 如果gram是3维的，我们需要3个变量来解包
    b, c, f = gram.size()  # 这里的f是features的总数
    # 计算范数
    norm = torch.sqrt(torch.sum(gram ** 2, dim=2, keepdim=True) + 1e-6)  # 避免除零
    # 调整norm的形状以匹配gram的形状
    norm = norm.view(b, c, 1)  # 现在norm的形状是[batch_size, channels, 1]
    return gram / norm  # 执行归一化操作

def style_loss(gram_ref, gram_test):
    b, c, _ = gram_ref.shape
    loss = torch.mean((gram_ref - gram_test) ** 2)
    return loss

def get_covariance_matrix(f_map, eye=None):
    eps = 1e-5
    B, C, H, W = f_map.shape  # i-th feature size (B X C X H X W)
    HW = H * W
    if eye is None:
        eye = torch.eye(C).cuda()
    f_map = f_map.contiguous().view(B, C, -1)  # B X C X H X W > B X C X (H X W)
    f_cor = torch.bmm(f_map, f_map.transpose(1, 2)).div(HW-1) + (eps * eye)  # C X C / HW

    return f_cor, B

def get_cross_covariance_matrix(f_map1, f_map2, eye=None):
    eps = 1e-5
    assert f_map1.shape == f_map2.shape

    B, C, H, W = f_map1.shape
    HW = H * W

    if eye is None:
        eye = torch.eye(C).cuda()

    # feature map shape : (B,C,H,W) -> (B,C,HW)
    f_map1 = f_map1.contiguous().view(B, C, -1)
    f_map2 = f_map2.contiguous().view(B, C, -1)

    # f_cor shape : (B, C, C)
    f_cor = torch.bmm(f_map1, f_map2.transpose(1, 2)).div(HW - 1) + (eps * eye)

    return f_cor, B

def cross_whitening_loss(k_feat, q_feat):
    assert k_feat.shape == q_feat.shape

    f_cor, B = get_cross_covariance_matrix(k_feat, q_feat)
    diag_loss = torch.FloatTensor([0]).cuda()

    # get diagonal values of covariance matrix
    for cor in f_cor:
        diag = torch.diagonal(cor.squeeze(dim=0), 0)
        eye = torch.ones_like(diag).cuda()
        diag_loss = diag_loss + F.mse_loss(diag, eye)
    diag_loss = diag_loss / B

    return diag_loss

def zca_whitening(features, epsilon=1e-6):
    # 计算特征的均值，并保持维度以便进行广播
    mean = features.mean(dim=(1, 2, 3), keepdim=True)
    features_centered = features - mean

    # 将四维特征张量转换为二维形式，每一行代表一个样本点，每一列代表一个特征
    batch_size, channels, height, width = features.size()
    features_reshaped = features_centered.permute(0, 3, 1, 2).reshape(batch_size * channels, -1)

    # 计算协方差矩阵
    cov = features_reshaped.t() @ features_reshaped / (batch_size * height * width - 1)

    # 计算协方差矩阵的特征值和特征向量
    eigvals, eigvecs = torch.linalg.eigh(cov, UPLO='L')

    # 计算协方差矩阵的逆平方根
    inv_sqrt_eigvals = 1.0 / torch.sqrt(eigvals + epsilon)
    inv_sqrt_cov = eigvecs @ torch.diag(inv_sqrt_eigvals) @ eigvecs.t()

    # 应用ZCA白化变换
    features_whitened_reshaped = features_reshaped @ inv_sqrt_cov

    # 将白化后的特征恢复到原始形状
    features_whitened = features_whitened_reshaped.view(batch_size, channels, height, width)

    # 将均值加回到白化的特征上，注意均值张量的形状要匹配
    mean_to_add = mean.permute(0, 3, 1, 2)  # 保持 mean 的形状为 [batch_size, channels, 1, 1]
    features_zca = features_whitened + mean_to_add.expand_as(features_whitened)

    return features_zca

class ConvBNReLU(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1, dilation=1):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(in_chan,
                              out_chan,
                              kernel_size=ks,
                              stride=stride,
                              padding=padding,
                              dilation=dilation,
                              bias=True)
        self.bn = BatchNorm2d(out_chan)
        self.init_weight()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

class ConvBNReLU_MSA(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1, dilation=1):
        super(ConvBNReLU_MSA, self).__init__()
        self.conv = nn.Conv2d(in_chan, out_chan,
                              kernel_size=ks,
                              stride=stride,
                              padding=padding,
                              dilation=dilation,
                              bias=True)
        self.msa = MSA(out_chan)
        self.bn = BatchNorm2d(out_chan)
        self.init_weight()

    def forward(self, x):
        x = self.conv(x)
        print(x.shape)
        x = self.msa(x)
        x = self.bn(x)
        return x

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

class ConvBNReLU_MWFC(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1, dilation=1):
        super(ConvBNReLU_MWFC, self).__init__()
        # self.conv = nn.Conv2d(in_chan,
        #                       out_chan,
        #                       kernel_size=ks,
        #                       stride=stride,
        #                       padding=padding,
        #                       dilation=dilation,
        #                       bias=True)
        self.mwfc = MWFC(out_chan, out_chan, stride=1)
        self.bn = BatchNorm2d(out_chan)
        self.init_weight()

    def forward(self, x):
        # x = self.conv(x)
        x = self.mwfc(x)
        x = self.bn(x)
        return x

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

class ASPP(nn.Module):
    def __init__(self, in_chan=2048, out_chan=256, with_gp=True):
        super(ASPP, self).__init__()
        self.with_gp = with_gp
        self.conv1 = ConvBNReLU(in_chan, out_chan, ks=1, dilation=1, padding=0)
        self.conv2 = ConvBNReLU(in_chan, out_chan, ks=3, dilation=6, padding=6)
        self.conv3 = ConvBNReLU(in_chan, out_chan, ks=3, dilation=12, padding=12)
        self.conv4 = ConvBNReLU(in_chan, out_chan, ks=3, dilation=18, padding=18)
        if self.with_gp:
            self.avg = nn.AdaptiveAvgPool2d((1, 1))
            self.conv1x1 = ConvBNReLU(in_chan, out_chan, ks=1)
            self.conv_out = ConvBNReLU(out_chan * 5, out_chan, ks=1)
        else:
            self.conv_out = ConvBNReLU(out_chan * 4, out_chan, ks=1)

        self.init_weight()

    def forward(self, x):
        H, W = x.size()[2:]
        feat1 = self.conv1(x)
        feat2 = self.conv2(x)
        feat3 = self.conv3(x)
        feat4 = self.conv4(x)
        if self.with_gp:
            avg = self.avg(x)
            feat5 = self.conv1x1(avg)
            feat5 = F.interpolate(feat5, (H, W), mode='bilinear', align_corners=True)
            feat = torch.cat([feat1, feat2, feat3, feat4, feat5], 1)
        else:
            feat = torch.cat([feat1, feat2, feat3, feat4], 1)
        feat = self.conv_out(feat)
        return feat

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

class ASPP_dcam(nn.Module):
    def __init__(self, in_chan=2048, out_chan=256, with_gp=True):
        super(ASPP_dcam, self).__init__()
        self.with_gp = with_gp
        self.conv1 = ConvBNReLU_MSA(in_chan, out_chan, ks=1, dilation=1, padding=0)
        self.conv2 = ConvBNReLU_MWFC(in_chan, out_chan, ks=3, dilation=6, padding=6)
        self.conv3 = ConvBNReLU_MWFC(in_chan, out_chan, ks=3, dilation=12, padding=12)
        self.conv4 = ConvBNReLU_MWFC(in_chan, out_chan, ks=3, dilation=18, padding=18)
        if self.with_gp:
            self.avg = nn.AdaptiveAvgPool2d((1, 1))
            self.conv1x1 = ConvBNReLU(in_chan, out_chan, ks=1)
            self.conv_out = ConvBNReLU(out_chan * 5, out_chan, ks=1)
        else:
            self.conv_out = ConvBNReLU(out_chan * 4, out_chan, ks=1)

        self.init_weight()

    def forward(self, x):
        H, W = x.size()[2:]
        feat1 = self.conv1(x)
        feat2 = self.conv2(x)
        feat3 = self.conv3(x)
        feat4 = self.conv4(x)
        if self.with_gp:
            avg = self.avg(x)
            feat5 = self.conv1x1(avg)
            feat5 = F.interpolate(feat5, (H, W), mode='bilinear', align_corners=True)
            feat = torch.cat([feat1, feat2, feat3, feat4, feat5], 1)
        else:
            feat = torch.cat([feat1, feat2, feat3, feat4], 1)
        feat = self.conv_out(feat)
        return feat

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

class Decoder(nn.Module):
    def __init__(self, n_classes, low_chan=256):
        super(Decoder, self).__init__()
        self.conv_low = ConvBNReLU(low_chan, 48, ks=1, padding=0)
        self.conv_cat = nn.Sequential(
            ConvBNReLU(304, 256, ks=3, padding=1),
            ConvBNReLU(256, 256, ks=3, padding=1),
        )
        self.conv_out = nn.Conv2d(256, n_classes, kernel_size=1, bias=False)

        self.init_weight()

    def forward(self, feat_low, feat_aspp):
        H, W = feat_low.size()[2:]
        feat_low = self.conv_low(feat_low)
        feat_aspp_up = F.interpolate(feat_aspp, (H, W), mode='bilinear',
                                     align_corners=True)
        feat_cat = torch.cat([feat_low, feat_aspp_up], dim=1)
        feat_out = self.conv_cat(feat_cat)
        return self.conv_out(feat_out)

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

class DeeplabV3Plus0(BaseModel):
    def __init__(self, backbone='ResNet-50', class_num=19):
        super(DeeplabV3Plus0, self).__init__(backbone=backbone)

        # self.aspp = ASPP(in_chan=2048, out_chan=256, with_gp=True)
        self.aspp = ASPP(in_chan=self.backbone.channels[-1], out_chan=256, with_gp=True)
        self.decoder = Decoder(class_num, low_chan=self.backbone.channels[0])
        self.init_weight()

    def forward(self, x):
        H, W = x.size()[2:]
        feat4, _, _, feat32 = self.backbone(x)
        feat_aspp = self.aspp(feat32)
        logits = self.decoder(feat4, feat_aspp)
        logits = F.interpolate(logits, (H, W), mode='bilinear', align_corners=True)

        return logits

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        back_bn_params, back_no_bn_params = self.backbone.get_params()
        tune_wd_params = list(self.aspp.parameters()) + list(self.decoder.parameters()) + back_no_bn_params
        no_tune_wd_params = back_bn_params
        return tune_wd_params, no_tune_wd_params

class DeeplabV3Plus(BaseModel):
    def __init__(self, backbone='ResNet-50', class_num=19):
        super(DeeplabV3Plus, self).__init__(backbone=backbone)

        self.aspp = ASPP(in_chan=self.backbone.channels[-1], out_chan=256, with_gp=True)
        self.decoder = Decoder(class_num, low_chan=self.backbone.channels[0])
        self.head_top = UPerHead(in_channels=self.backbone.channels,
                                 channel=32,
                                 num_classes=2,
                                 scales=(1, 2, 3, 6))
        self.init_weight()

    def forward(self, x):
        H, W = x.size()[2:]
        feat4, feat8, feat16, feat32 = self.backbone(x)
        feat_aspp = self.aspp(feat32)
        logits_bottom = self.decoder(feat4, feat_aspp)
        logits_bottom = F.interpolate(logits_bottom, (H, W), mode='bilinear', align_corners=True)

        if self.training:
            logits_top = self.head_top([feat4, feat8, feat16, feat32])
            logits_top = F.interpolate(logits_top, x.shape[-2:], mode='bilinear', align_corners=True)
            # return torch.cat([logits_seg, logits_so], dim=1), logits_edge
            return logits_bottom, logits_top, feat_aspp
            # return logits_bottom, logits_top, None
            # return logits_bottom, logits_top, feat32, None
        return logits_bottom

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        back_bn_params, back_no_bn_params = self.backbone.get_params()
        tune_wd_params = list(self.aspp.parameters()) + list(self.decoder.parameters()) + back_no_bn_params
        no_tune_wd_params = back_bn_params
        return tune_wd_params, no_tune_wd_params



class DeeplabV3Plus_ccsdg(BaseModel):
    def __init__(self, backbone='ResNet-50', class_num=19):
        super(DeeplabV3Plus_ccsdg, self).__init__(backbone=backbone)

        self.aspp = ASPP(in_chan=self.backbone.channels[-1], out_chan=256, with_gp=True)
        self.decoder = Decoder(class_num, low_chan=self.backbone.channels[1])
        self.head_top = UPerHead(in_channels=self.backbone.channels,
                                 channel=32,
                                 num_classes=2,
                                 scales=(1, 2, 3, 6))

        self.channel_prompt = nn.Parameter(torch.randn(2, 32, 1, 1))

        self.init_weight()

    def forward_frist_layer(self, x, tau=0.1):
        """
        分离输入特征为内容特征和风格特征。
        """
        x = self.backbone.features[0](x)
        channel_prompt_onehot = torch.softmax(self.channel_prompt / tau, dim=0)
        f_content = x * channel_prompt_onehot[0].view(1, *channel_prompt_onehot[0].shape)
        f_style = x * channel_prompt_onehot[1].view(1, *channel_prompt_onehot[1].shape)
        return f_content, f_style

    def forward(self, x, tau=0.1):
        # # 使用 forward_first_layer 分离特征
        f_content, f_style = self.forward_frist_layer(x, tau)

        # 将 f_content 传递给 backbone 的后续层
        # 注意：f_content 的通道数为 32，与 backbone 的第一层输出通道数一致
        f_content_original = f_content
        outs = [f_content]  # 初始化输出列表
        for i in range(1, len(self.backbone.features)):
            f_content = self.backbone.features[i](f_content)
            if i in self.backbone.out_indices:
                outs.append(f_content)

        # 获取低层和高层特征
        feat_low, feat_high = outs[0], outs[-1]

        H, W = x.size()[2:]
        feat_aspp = self.aspp(feat_high)
        logits_bottom = self.decoder(feat_low, feat_aspp)
        logits_bottom = F.interpolate(logits_bottom, (H, W), mode='bilinear', align_corners=True)

        if self.training:
            return logits_bottom, f_content_original, f_style, None
        return logits_bottom



    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        back_bn_params, back_no_bn_params = self.backbone.get_params()
        tune_wd_params = list(self.aspp.parameters()) + list(self.decoder.parameters()) + back_no_bn_params
        no_tune_wd_params = back_bn_params
        return tune_wd_params, no_tune_wd_params



class Projector(nn.Module):
    def __init__(self, output_size=1024):
        super(Projector, self).__init__()
        self.conv = nn.Conv2d(32, 8, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc = nn.Linear(131072, output_size)

    def forward(self, x_in):
        x = self.conv(x_in)
        x = self.bn(x)
        x = F.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = F.normalize(x, dim=1)
        return x



class DeeplabV3Plus1(BaseModel):
    def __init__(self, backbone='ResNet-50', class_num=19):
        super(DeeplabV3Plus1, self).__init__(backbone=backbone)

        self.aspp = ASPP(in_chan=self.backbone.channels[-1], out_chan=256, with_gp=True)
        self.decoder = Decoder(class_num, low_chan=self.backbone.channels[0])
        self.head_top = UPerHead(in_channels=self.backbone.channels,
                                 channel=32,
                                 num_classes=2,
                                 scales=(1, 2, 3, 6))
        self.init_weight()

    def forward(self, x):
        H, W = x.size()[2:]
        feat4, feat8, feat16, feat32 = self.backbone(x)
        feat_aspp = self.aspp(feat32)
        logits_bottom = self.decoder(feat4, feat_aspp)
        logits_bottom = F.interpolate(logits_bottom, (H, W), mode='bilinear', align_corners=True)

        if self.training:
            logits_top = self.head_top([feat4, feat8, feat16, feat32])
            logits_top = F.interpolate(logits_top, x.shape[-2:], mode='bilinear', align_corners=True)
            # return torch.cat([logits_seg, logits_so], dim=1), logits_edge
            return logits_bottom, logits_top, feat32, None
        return logits_bottom

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        back_bn_params, back_no_bn_params = self.backbone.get_params()
        tune_wd_params = list(self.aspp.parameters()) + list(self.decoder.parameters()) + back_no_bn_params
        no_tune_wd_params = back_bn_params
        return tune_wd_params, no_tune_wd_params



class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class DeeplabV3Plus_se(BaseModel):
    def __init__(self, backbone='ResNet-50', class_num=19):
        super(DeeplabV3Plus_se, self).__init__(backbone=backbone)

        self.aspp = ASPP(in_chan=self.backbone.channels[-1], out_chan=256, with_gp=True)
        self.decoder = Decoder(class_num, low_chan=self.backbone.channels[0])
        self.head_top = UPerHead(in_channels=self.backbone.channels,
                                 channel=32,
                                 num_classes=2,
                                 scales=(1, 2, 3, 6))
        self.se_block = SEBlock(self.backbone.channels[-1])  # SE-Net模块
        self.init_weight()

    def forward(self, x, x_glce=None):
        H, W = x.size()[2:]
        feat4, feat8, feat16, feat32 = self.backbone(x)
        if x_glce is not None:
            glce_feat4, glce_feat8, glce_feat16, glce_feat32 = self.backbone(x_glce)
            # 使用SE-Net模块校正glce_feat32
            se_feat32 = self.se_block(glce_feat32)  # 使用SE-Net模块
            # 将校正后的特征图与原始特征图融合
            dsa_feat32 = feat32 + se_feat32  # 这里可以尝试不同的融合方式，例如加权求和
            feat_aspp = self.aspp(dsa_feat32)
        else:
            feat_aspp = self.aspp(feat32)
        logits_bottom = self.decoder(feat4, feat_aspp)
        logits_bottom = F.interpolate(logits_bottom, (H, W), mode='bilinear', align_corners=True)

        if self.training:
            logits_top = self.head_top([feat4, feat8, feat16, feat32])
            logits_top = F.interpolate(logits_top, x.shape[-2:], mode='bilinear', align_corners=True)
            return logits_bottom, logits_top, feat32, None
        return logits_bottom

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        back_bn_params, back_no_bn_params = self.backbone.get_params()
        tune_wd_params = list(self.aspp.parameters()) + list(self.decoder.parameters()) + back_no_bn_params
        no_tune_wd_params = back_bn_params
        return tune_wd_params, no_tune_wd_params
        
        

class ChannelAttention(nn.Module):
    def __init__(self, num_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(num_channels, num_channels // reduction_ratio, 1, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv2d(num_channels // reduction_ratio, num_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size % 2 == 1, "Kernel size must be odd."
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class CBAMBlock(nn.Module):
    def __init__(self, num_channels, reduction_ratio=16, kernel_size=7):
        super(CBAMBlock, self).__init__()
        self.ca = ChannelAttention(num_channels, reduction_ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x
        
        
class DeeplabV3Plus_cbam(BaseModel):
    def __init__(self, backbone='ResNet-50', class_num=19):
        super(DeeplabV3Plus_cbam, self).__init__(backbone=backbone)

        self.aspp = ASPP(in_chan=self.backbone.channels[-1], out_chan=256, with_gp=True)
        self.decoder = Decoder(class_num, low_chan=self.backbone.channels[0])
        self.head_top = UPerHead(in_channels=self.backbone.channels,
                                 channel=32,
                                 num_classes=2,
                                 scales=(1, 2, 3, 6))
        self.cbam_block = CBAMBlock(self.backbone.channels[-1])  # 使用CBAM模块
        self.init_weight()

    def forward(self, x, x_glce=None):
        H, W = x.size()[2:]
        feat4, feat8, feat16, feat32 = self.backbone(x)
        if x_glce is not None:
            glce_feat4, glce_feat8, glce_feat16, glce_feat32 = self.backbone(x_glce)
            # 使用CBAM模块校正glce_feat32
            cbam_feat32 = self.cbam_block(glce_feat32)  # 使用CBAM模块
            # 将校正后的特征图与原始特征图融合
            dsa_feat32 = feat32 + cbam_feat32  # 这里可以尝试不同的融合方式，例如加权求和
            feat_aspp = self.aspp(dsa_feat32)
        else:
            feat_aspp = self.aspp(feat32)
        logits_bottom = self.decoder(feat4, feat_aspp)
        logits_bottom = F.interpolate(logits_bottom, (H, W), mode='bilinear', align_corners=True)

        if self.training:
            logits_top = self.head_top([feat4, feat8, feat16, feat32])
            logits_top = F.interpolate(logits_top, x.shape[-2:], mode='bilinear', align_corners=True)
            return logits_bottom, logits_top, feat32, None
        return logits_bottom

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        back_bn_params, back_no_bn_params = self.backbone.get_params()
        tune_wd_params = list(self.aspp.parameters()) + list(self.decoder.parameters()) + back_no_bn_params
        no_tune_wd_params = back_bn_params
        return tune_wd_params, no_tune_wd_params


class DeeplabV3Plus_dsa(BaseModel):
    def __init__(self, backbone='ResNet-50', class_num=19):
        super(DeeplabV3Plus_dsa, self).__init__(backbone=backbone)

        self.aspp = ASPP(in_chan=self.backbone.channels[-1], out_chan=256, with_gp=True)
        self.decoder = Decoder(class_num, low_chan=self.backbone.channels[0])
        self.head_top = UPerHead(in_channels=self.backbone.channels,
                                 channel=32,
                                 num_classes=2,
                                 scales=(1, 2, 3, 6))
        self.dsa = DepthSimilarityAssessment(320)
        self.init_weight()


    def forward(self, x, x_glce=None):
        H, W = x.size()[2:]
        feat4, feat8, feat16, feat32 = self.backbone(x)
        if x_glce is not None:
            glce_feat4, glce_feat8, glce_feat16, glce_feat32 = self.backbone(x_glce)
            # 使用DSA模块校正glce_feat32
            dsa_feat32 = self.dsa(feat32, glce_feat32) #将校正后的特征图与原始特征图融合?
            feat_aspp = self.aspp(dsa_feat32)
        else:
            feat_aspp = self.aspp(feat32)
        logits_bottom = self.decoder(feat4, feat_aspp)
        logits_bottom = F.interpolate(logits_bottom, (H, W), mode='bilinear', align_corners=True)

        if self.training:
            logits_top = self.head_top([feat4, feat8, feat16, feat32])
            logits_top = F.interpolate(logits_top, x.shape[-2:], mode='bilinear', align_corners=True)
            # return torch.cat([logits_seg, logits_so], dim=1), logits_edge
            return logits_bottom, logits_top, feat32, None
        return logits_bottom

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        back_bn_params, back_no_bn_params = self.backbone.get_params()
        tune_wd_params = list(self.aspp.parameters()) + list(self.decoder.parameters()) + back_no_bn_params
        no_tune_wd_params = back_bn_params
        return tune_wd_params, no_tune_wd_params


if __name__ == "__main__":
    from tqdm import tqdm
    # from thop import profile
    from torchinfo import summary
    from torch.cuda import Event

    net = DeeplabV3Plus_se(backbone="MobileNetV2-l", class_num=8)
    # net = DeeplabV3Plus(backbone="MobileNetV2-l", class_num=8)
    net.init_pretrained('/home_nfs/jiaoli.liu/sosnet/checkpoints/backbones/mobilenet/mobilenet_v2.pth')
    net.cuda()
    net.train()
    # net = nn.DataParallel(net)
    from semseg.utils.utils import count_parameters
    print(f'model params cnt: {count_parameters(net)}MB')
    in_ten = torch.randn((2, 3, 512, 512)).cuda()
    _logits = net(in_ten)
    if net.training:
        print(_logits[0].shape, _logits[1].shape, _logits[2].shape)
    else:
        print(_logits.shape)

    # net = DeeplabV3Plus_ccsdg(backbone="MobileNetV2-l", class_num=5)
    # net.init_pretrained('/home_nfs/jiaoli.liu/sosnet/checkpoints/backbones/mobilenet/mobilenet_v2.pth')
    # net = net.eval().cuda()
    # in_ten = torch.randn((1, 3, 512, 512)).cuda()
    # # flops, params = profile(net, inputs=(in_ten, ))
    # # 使用 torchinfo 计算 FLOPs 和参数数量
    # # 注意：torchinfo 的 summary 方法需要指定输入数据的形状
    # # summary(net, input_size=(1, 3, 512, 512), device="cuda")
    #
    # start_event = Event(enable_timing=True)
    # end_event = Event(enable_timing=True)
    # inference_times = []
    #
    # with torch.no_grad():
    #     for _ in range(10):
    #         net(in_ten)
    # # start_event.record()
    # for _ in range(400):
    #     start_event.record()
    #     with torch.no_grad():
    #         output = net(in_ten)
    #     end_event.record()
    #
    #     torch.cuda.synchronize()
    #     inference_times.append(start_event.elapsed_time(end_event))
    #
    # # 打印结果
    # print(f"Inference Time: {sum(inference_times) / len(inference_times):.2f} s")
    # # print(f"FLOPs: {flops / 1e9:.2f} GFLOPs")  # 转换为GFLOPs
    # # print(f"Params: {params / 1e6:.2f} M")    # 转换为百万（M）

