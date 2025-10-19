import torch
import random

class glcolorerasingAugmentation(object):
    def global_color_erasing(self, img):
        """Erases the entire image to gray."""
        img = torch.from_numpy(img)
        r, g, b = img.unbind(dim=1)
        gray_img = (0.2989 * r + 0.5870 * g + 0.1140 * b).to(img.dtype)
        gray_img = gray_img.unsqueeze(dim=1)
        img[:, 0, :, :] = gray_img[:, 0, :, :]
        img[:, 1, :, :] = gray_img[:, 0, :, :]
        img[:, 2, :, :] = gray_img[:, 0, :, :]
        return img


    def local_color_erasing(self, img, mask):
        """Erases all non-zero regions defined by the mask to their own gray scale."""
        # 将 img 和 mask 转换为 PyTorch 张量
        img_tensor = torch.from_numpy(img)
        mask_tensor = torch.from_numpy(mask)

        # 获取批次大小、通道数、高度和宽度
        b, c, h, w = img_tensor.shape  # b 是批次大小，c 是通道数，h 是高度，w 是宽度

        # 遍历每个批次
        for i in range(b):
            # 遍历每个类别
            for class_idx in torch.unique(mask_tensor[i]):
                # if class_idx == 0:
                #     continue  # 跳过背景类别

                # 获取当前类别的掩码
                class_mask = (mask_tensor[i] == class_idx)

                # 计算当前类别区域的灰度值
                masked_r = img_tensor[i, 0, class_mask]
                masked_g = img_tensor[i, 1, class_mask]
                masked_b = img_tensor[i, 2, class_mask]
                gray = (0.2989 * masked_r + 0.5870 * masked_g + 0.1140 * masked_b)

                # 应用灰度值到当前类别区域
                img_tensor[i, 0, class_mask] = gray
                img_tensor[i, 1, class_mask] = gray
                img_tensor[i, 2, class_mask] = gray

        return img_tensor

    def global_local_color_erasing(self, img, mask):
        alpha = random.randint(1, 10) / 10  # Generate alpha between 0.1 and 1.0
        global_erased = self.global_color_erasing(img).detach()
        local_erased = self.local_color_erasing(img, mask).detach()
        mixed_img = alpha * global_erased + (1 - alpha) * local_erased
        return mixed_img



    # def local_color_erasing(self, img, mask):
    #     """Erases a random region defined by the mask to gray."""
    #     # 将 img 和 mask 转换为 PyTorch 张量
    #     img_tensor = torch.from_numpy(img)
    #     mask_tensor = torch.from_numpy(mask)
    #
    #     # 获取批次大小、通道数、高度和宽度
    #     b, c, h, w = img_tensor.shape  # b 是批次大小，c 是通道数，h 是高度，w 是宽度
    #
    #     # 获取所有非背景类别的索引
    #     non_background_indices = torch.where(mask_tensor.view(b, -1) != 0)
    #
    #     # 如果没有找到非背景类别的区域，则不进行擦除
    #     if len(non_background_indices[0]) == 0:
    #         return img_tensor
    #
    #     # 随机选择一个非背景类别的索引
    #     rand_idx = torch.randint(0, len(non_background_indices[0]), (1,))conda
    #     idx = non_background_indices[0][rand_idx].item()
    #     y, x = idx // w, idx % w  # 计算出随机选中的类别的 y 和 x 坐标
    #
    #     # 获取该类别的所有像素点
    #     current_class = mask_tensor[0, y, x].item()  # 获取类别值
    #     class_mask = (mask_tensor == current_class)  # 形状为 [b, h, w]
    #
    #     # 计算被擦除区域的灰度图像
    #     for i in range(b):
    #         # 计算每个批次中被擦除区域的灰度值
    #         masked_r = img_tensor[i, 0][class_mask[i]]  # 使用布尔掩码选择红色通道的像素
    #         masked_g = img_tensor[i, 1][class_mask[i]]  # 使用布尔掩码选择绿色通道的像素
    #         masked_b = img_tensor[i, 2][class_mask[i]]  # 使用布尔掩码选择蓝色通道的像素
    #
    #         # 计算灰度值
    #         gray = (0.2989 * masked_r + 0.5870 * masked_g + 0.1140 * masked_b).mean()
    #
    #         # 应用灰度值到整个被擦除区域
    #         img_tensor[i, 0][class_mask[i]] = gray  # 红色通道
    #         img_tensor[i, 1][class_mask[i]] = gray  # 绿色通道
    #         img_tensor[i, 2][class_mask[i]] = gray  # 蓝色通道
    #
    #     return img_tensor

    # def local_color_erasing(self, img, mask):
    #     """Erases a random region defined by the mask to gray."""
    #     # 将 img 和 mask 转换为 PyTorch 张量
    #     img_tensor = torch.from_numpy(img)
    #     mask_tensor = torch.from_numpy(mask)
    #
    #     # 获取批次大小、高度和宽度
    #     b, h, w = mask_tensor.shape  # b 是批次大小，h 是高度，w 是宽度
    #
    #     # 获取所有背景类别的索引（类别为0）
    #     background_indices = torch.where(mask_tensor.view(b, -1) == 0)
    #
    #     # 如果没有找到背景类别的区域，则不进行擦除
    #     if len(background_indices[0]) == 0:
    #         return img_tensor
    #
    #     # 随机选择一个背景类别的索引
    #     rand_idx = torch.randint(0, len(background_indices[0]), (1,))
    #     idx = background_indices[0][rand_idx].item()
    #     y, x = idx // w, idx % w  # 计算出随机选中的背景的 y 和 x 坐标
    #
    #     # 获取该背景区域的所有像素点
    #     background_mask = (mask_tensor == 0).unsqueeze(1)  # 二维掩膜，形状为 [b, 1, h, w]
    #
    #     # 计算灰度图像
    #     gray_img = torch.mean(img_tensor, dim=1, keepdim=True)  # 计算灰度图像，形状变为 [b, 1, h, w]
    #
    #     # 应用局部颜色擦除
    #     for i in range(b):
    #         img_tensor[i] = torch.where(background_mask[i], gray_img[i], img_tensor[i])  # 应用局部颜色擦除
    #
    #     return img_tensor







