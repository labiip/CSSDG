import torch
import torch.nn as nn
import torch.nn.functional as F

class DepthSimilarityAssessment(nn.Module):
    def __init__(self, input_dim):
        super(DepthSimilarityAssessment, self).__init__()
        # 定义两个1x1卷积层，用于将RGB和深度特征映射到1维空间
        self.rgb_input = nn.Conv2d(input_dim, 1, kernel_size=1)
        self.depth_input = nn.Conv2d(input_dim, 1, kernel_size=1)
        # 定义局部空间调整模块
        self.lsr = nn.Sequential(
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1),  # 3x3卷积，保持特征图尺寸不变
            nn.BatchNorm2d(input_dim),
            nn.ReLU(),
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1),  # 3x3卷积，保持特征图尺寸不变
            nn.BatchNorm2d(input_dim),
            nn.ReLU()
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        # 初始化1x1卷积层的权重
        for m in [self.rgb_input, self.depth_input]:
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, rgb_feat, depth_feat):
        # 应用局部空间校正（LSR）
        rgb_feat_lsr = self.lsr(rgb_feat)
        depth_feat_lsr = self.lsr(depth_feat)

        rgb_feat_vec = self.rgb_input(rgb_feat_lsr).view(rgb_feat_lsr.size(0), -1)
        depth_feat_vec = self.depth_input(depth_feat_lsr).view(depth_feat_lsr.size(0), -1)
        # 计算余弦相似度
        cosine_sim = F.cosine_similarity(rgb_feat_vec, depth_feat_vec, dim=1, eps=1e-6)
        # 将余弦相似度转换为调整因子，用于调整深度特征
        adjustment_factor = (1 + cosine_sim) / 2  #  转换为[0, 1]范围
        adjustment_factor = adjustment_factor.view(-1, 1, 1, 1)  # 调整形状以匹配特征图的形状
        # 调整深度特征
        adjusted_depth_feat = adjustment_factor * depth_feat_lsr
        # # 将调整后的depth特征与RGB特征相加，得到滤波后的depth特征
        # adjusted_depth_feat = adjusted_depth_feat + depth_feat_lsr
        return adjusted_depth_feat



class CFRM(nn.Module):
    def __init__(self, input_dim):
        super(CFRM, self).__init__()
        self.input_dim = input_dim

        # COS-Denoise: 1x1卷积层，用于将RGB和Thermal特征映射到1维空间
        self.rgb_input = nn.Conv2d(input_dim, 1, kernel_size=1)
        self.thermal_input = nn.Conv2d(input_dim, 1, kernel_size=1)

        # Global Channel Adjustment: 使用全局平均池化和全局最大池化
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.global_max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim * 2, 128),  # 输入特征维度为2倍的input_dim
            nn.ReLU(),
            nn.Linear(128, input_dim)  # 输出特征维度与输入维度相同
        )

        # Local Spatial Rectification: 局部空间调整模块
        self.lsr = nn.Sequential(
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(input_dim),
            nn.ReLU(),
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(input_dim),
            nn.ReLU()
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        for m in [self.rgb_input, self.thermal_input, self.lsr]:
            for param in m.parameters():
                if len(param.shape) >= 2:
                    nn.init.kaiming_normal_(param, mode='fan_out', nonlinearity='relu')
                else:
                    nn.init.constant_(param, 0)

    def forward(self, rgb_feat, thermal_feat):
        # Local Spatial Rectification (LSR)
        rgb_feat_lsr = self.lsr(rgb_feat)
        thermal_feat_lsr = self.lsr(thermal_feat)

        # COS-Denoise
        rgb_feat_vec = self.rgb_input(rgb_feat_lsr).view(rgb_feat_lsr.size(0), -1)
        thermal_feat_vec = self.thermal_input(thermal_feat_lsr).view(thermal_feat_lsr.size(0), -1)
        cosine_sim = F.cosine_similarity(rgb_feat_vec, thermal_feat_vec, dim=1, eps=1e-6)
        adjustment_factor = (1 + cosine_sim) / 2  # 转换为[0, 1]范围
        adjustment_factor = adjustment_factor.view(-1, 1, 1, 1)  # 调整形状以匹配特征图的形状
        adjusted_thermal_feat = adjustment_factor * thermal_feat_lsr

        # 合并RGB和调整后的热成像特征
        global_img = torch.cat((rgb_feat_lsr, adjusted_thermal_feat), dim=1)

        # Global Channel Adjustment
        global_features = torch.cat((self.global_avg_pool(global_img), self.global_max_pool(global_img)), dim=1).view(-1, self.input_dim * 2)
        channel_weights = self.mlp(global_features).view(-1, self.input_dim, 1, 1)  # 使用合并的全局特征来计算权重

        # 应用通道权重
        rgb_feat_adj = rgb_feat_lsr * channel_weights
        thermal_feat_adj = adjusted_thermal_feat * channel_weights
        # 再次进行局部空间校正（LSR）
        rgb_feat_adj = self.lsr(rgb_feat_adj)
        thermal_feat_adj = self.lsr(thermal_feat_adj)
        return rgb_feat_adj, thermal_feat_adj


class SpatialAttention(nn.Module):
    def __init__(self, input_dim, conv_dim):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.feat_conv = nn.Sequential(
            nn.Conv2d(input_dim, conv_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(conv_dim),
            nn.ReLU(),
        )
        self.attn_conv = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=7, stride=1, padding=3)

        for modules in [self.feat_conv]:
            for l in modules.modules():
                if isinstance(l, nn.Conv2d):
                    nn.init.kaiming_normal_(l.weight)
                    if l.bias is not None:
                        nn.init.constant_(l.bias, 0)
        nn.init.kaiming_normal_(self.attn_conv.weight)
        if self.attn_conv.bias is not None:
            nn.init.constant_(self.attn_conv.bias, 0)

    def forward(self, feat):
        feat = self.feat_conv(feat)
        avgout = torch.mean(feat, dim=1, keepdim=True)
        maxout, _ = torch.max(feat, dim=1, keepdim=True)
        attn = torch.cat([avgout, maxout], dim=1)
        attn = self.sigmoid(self.attn_conv(attn))
        return feat, attn


class FeatureAdjustModule(nn.Module):
    def __init__(self, input_dim, conv_dim):
        super(FeatureAdjustModule, self).__init__()
        # 定义两个1x1卷积层，用于将RGB和深度特征映射到1维空间
        self.rgb_input = nn.Conv2d(input_dim, 1, kernel_size=1)
        self.depth_input = nn.Conv2d(input_dim, 1, kernel_size=1)
        # 定义局部空间调整模块
        self.lsr = nn.Sequential(
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1),  # 3x3卷积，保持特征图尺寸不变
            nn.BatchNorm2d(input_dim),
            nn.ReLU(),
            nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1),  # 3x3卷积，保持特征图尺寸不变
            nn.BatchNorm2d(input_dim),
            nn.ReLU()
        )

        self.spatial_attn_rgb = SpatialAttention(input_dim, conv_dim)
        self.spatial_attn_depth = SpatialAttention(input_dim, conv_dim)

        # 定义权重MLP
        self.rgb_weight_mlp = nn.Sequential(
            nn.Conv2d(1, 1, 1), nn.ReLU()
        )
        self.depth_weight_mlp = nn.Sequential(
            nn.Conv2d(1, 1, 1), nn.ReLU()
        )
        self.g1 = nn.Parameter(torch.ones(1))
        self.g2 = nn.Parameter(torch.ones(1))
        self.softmax = nn.Softmax(dim=-1)
        # 初始化权重
        self._init_weights()


    def _init_weights(self):
        for modules in [self.rgb_input, self.depth_input, self.rgb_weight_mlp, self.depth_weight_mlp]:
            for l in modules.modules():
                if isinstance(l, nn.Conv2d):
                    nn.init.kaiming_normal_(l.weight)
                    if l.bias is not None:
                        nn.init.constant_(l.bias, 0)


    def forward(self, rgb_feat, depth_feat):
        # 应用局部空间校正（LSR）
        rgb_feat_lsr = self.lsr(rgb_feat)
        depth_feat_lsr = self.lsr(depth_feat)

        rgb_feat_vec = self.rgb_input(rgb_feat_lsr).view(rgb_feat_lsr.size(0), -1)
        depth_feat_vec = self.depth_input(depth_feat_lsr).view(depth_feat_lsr.size(0), -1)
        # 计算余弦相似度
        cosine_sim = F.cosine_similarity(rgb_feat_vec, depth_feat_vec, dim=1, eps=1e-6)
        # 将余弦相似度转换为调整因子，用于调整深度特征
        adjustment_factor = (1 + cosine_sim) / 2  #  转换为[0, 1]范围
        adjustment_factor = adjustment_factor.view(-1, 1, 1, 1)  # 调整形状以匹配特征图的形状
        # 调整深度特征
        adjusted_depth_feat = adjustment_factor * depth_feat_lsr
        # 将调整后的depth特征与RGB特征相加，得到滤波后的Thermal特征
        filtered_depth_feat = adjusted_depth_feat + depth_feat_lsr

        # get feat and attention map
        rgb_feat, rgb_weight = self.spatial_attn_rgb(rgb_feat)  # weight:[bs,1,h,w]
        filtered_depth_feat, filtered_depth_weight = self.spatial_attn_depth(filtered_depth_feat)

        # compute affinity
        bs, c, h, w = rgb_feat.size()
        rgb_weight = rgb_weight.squeeze(1)
        filtered_depth_weight = filtered_depth_weight.squeeze(1)
        # affinity = torch.bmm(rgb_weight, filtered_depth_weight.permute(0, 2, 1))
        affinity = torch.matmul(rgb_weight.view(bs, h, w), filtered_depth_weight.view(bs, w, h))
        affinity_rgb = self.rgb_weight_mlp(affinity.view(bs, 1, h, w))
        # affinity_rgb = self.rgb_weight_mlp(affinity.view(bs, 1, h, h))
        affinity_depth = self.depth_weight_mlp(affinity.view(bs, 1, h, w))
        # affinity_depth = self.depth_weight_mlp(affinity.view(bs, 1, h, h))
        # affinity_rgb = self.softmax(affinity_rgb.view(bs, -1)).view(bs, h, h)
        # affinity_depth = self.softmax(affinity_depth.view(bs, -1)).view(bs, h, h)
        affinity_rgb = self.softmax(affinity_rgb.view(bs, h * w)).view(bs, h, w)
        affinity_depth = self.softmax(affinity_depth.view(bs, h * w)).view(bs, h, w)

        # rgb_weight = (rgb_weight + self.g1 * torch.bmm(affinity_rgb, rgb_weight)).view(bs, 1, h, w)
        # filtered_depth_weight = (filtered_depth_weight + self.g2 * torch.bmm(affinity_depth, filtered_depth_weight)).view(bs, 1, h, w)
        rgb_weight = (rgb_weight + self.g1 * affinity_rgb).view(bs, 1, h, w)
        filtered_depth_weight = (filtered_depth_weight + self.g2 * affinity_depth).view(bs, 1, h, w)
        # spatial attention
        rgb_feat = rgb_feat * torch.sigmoid(rgb_weight)
        filtered_depth_feat = filtered_depth_feat * torch.sigmoid(filtered_depth_weight)
        return rgb_feat, filtered_depth_feat

