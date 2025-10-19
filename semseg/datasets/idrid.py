"""
@Project : semantic-segmentation 
@File    : uavid2020.py
@IDE     : PyCharm 
@Author  : Wang Liu
@Date    : 2022/4/30 下午8:02
@e-mail  : 1183862787@qq.com
"""
import copy
import os
import os.path as osp
import torch
import logging
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import io
from pathlib import Path
from typing import Tuple
from glob import glob
import numpy as np
import matplotlib.colors as mcolors

class IDRiD(Dataset):
    """IDRiD dataset.

    In segmentation map annotation for IDRiD, 0 stands for background, which is
    included in 8 categories. ``reduce_zero_label`` is fixed to False. The
    ``img_suffix`` is fixed to '.png' and ``seg_map_suffix`` is fixed to '.png', too.
    In UAVid2020, 200 images for training, 70 images for validating, and 150 images for testing.
    The 8 classes and corresponding label color (R,G,B) are as follows:
        'label name'        'R,G,B'         'label id'
        Background clutter  (0,0,0)         0
        EX                  (128,0,0)       1
        HE                  (0,128,0)       2
        SE                  (128,128,0)     3
        MA                  (0,0,128)       4

    """

    CLASSES = ('Background', 'EX', 'HE', 'SE', 'MA')

    PALETTE = torch.tensor([[0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128]])

    SMALL_OBJECT = [4]

    def __init__(self, root: str, split: str = 'train', transform=None, preload=False, **kwargs) -> None:
        super().__init__()
        # assert split in ['train', 'val', 'val']
        self.split = split
        self.transform = transform
        self.n_classes = len(self.CLASSES)
        self.ignore_label = 255
        self.preload = preload
        self.pairs = []

        imgs = glob(osp.join(root, 'image', self.split) + '/*.jpg')
        for img_path in imgs:
            lbl_path = img_path.replace('image', 'label').replace('.jpg', '.png')
            data_pair = [
                io.read_image(img_path) if self.preload else img_path,
                io.read_image(lbl_path)[-1:] if self.preload else lbl_path,
            ]
            self.pairs.append(data_pair)

        assert len(self.pairs) > 0, f"No images found in {root}"
        logging.info(f"Found {len(self.pairs)} {split} images.")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        image, label = self.pairs[index]
        if not self.preload:
            image = io.read_image(image)
            label = io.read_image(label)[-1:]

        # if self.split == 'train':
        # #     image = self.RCT(image)
        #     image = self.cutout(image)

        if self.transform:
            image, label = self.transform(image, label)

        # if self.split == 'train':
        #     image = self.global_color_erasing(image)
        #     image = self.local_color_erasing(image, label)

        return image, torch.squeeze(label.long())

    def cutout(self, img: Tensor) -> Tensor:
        """Apply Cutout data augmentation to the image."""
        n_holes = 1
        length = 128

        h = img.size(1)
        w = img.size(2)

        mask = np.ones((h, w), np.float32)

        for n in range(n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)

            y1 = np.clip(y - length // 2, 0, h)
            y2 = np.clip(y + length // 2, 0, h)
            x1 = np.clip(x - length // 2, 0, w)
            x2 = np.clip(x + length // 2, 0, w)

            mask[y1: y2, x1: x2] = 0.

        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img = img * mask

        return img

    def global_color_erasing(self, img):
        """Erases the entire image to gray."""
        r, g, b = img.unbind(dim=-3)
        gray_img = (0.2989 * r + 0.587 * g + 0.114 * b).to(img.dtype)
        gray_img = gray_img.unsqueeze(dim=-3)
        img[0, :, :] = gray_img[0, :, :]
        img[1, :, :] = gray_img[0, :, :]
        img[2, :, :] = gray_img[0, :, :]
        return img

    def local_color_erasing(self, img: Tensor, mask: Tensor) -> Tensor:
        """Erases a random region defined by the mask to gray."""
        # 确保mask是单通道的
        mask = mask.squeeze(0)  # 移除批次维度，形状变为[H, W]

        # 获取所有非背景类别的索引
        non_background_indices = torch.where(mask != 0)

        # 如果没有找到非背景类别的区域，则不进行擦除
        if len(non_background_indices[0]) == 0:
            return img

        # 随机选择一个非背景类别的索引
        rand_idx = torch.randint(0, len(non_background_indices[0]), (1,))
        y, x = non_background_indices[0][rand_idx].item(), non_background_indices[1][rand_idx].item()

        # 获取该类别的所有像素点
        current_class = mask[y, x]
        class_mask = (mask == current_class)  # 二维掩膜，形状为[H, W]

        # 计算灰度图像
        r, g, b = img.unbind(dim=0)
        gray_img = (0.2989 * r + 0.587 * g + 0.114 * b).to(img.dtype)
        gray_img = gray_img.unsqueeze(0)  # 增加通道维度，形状变为[1, H, W]

        # 应用局部颜色擦除
        # 扩展class_mask和gray_img的形状以匹配img的形状
        class_mask = class_mask.unsqueeze(0)  # 增加通道维度，形状变为[1, H, W]
        class_mask = class_mask.repeat(3, 1, 1)  # 扩展到3个通道，形状变为[3, H, W]
        gray_img = gray_img.repeat(3, 1, 1)  # 扩展到3个通道，形状变为[3, H, W]

        # 使用广播机制应用局部颜色擦除
        img[class_mask.bool()] = gray_img[class_mask.bool()]

        return img

if __name__ == '__main__':
    from semseg.augmentations import RandomHorizontalFlip, RandomVerticalFlip, RandomResizedCrop, Compose, Resize
    from torch.utils import data
    import torchvision
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import ListedColormap
    from semseg.transform import collate_fn_tr_styleaug, collate_fn_ts
    from torchvision.utils import save_image

    save_dir = '/home_nfs/jiaoli.liu/sosnet/Image_aug/IDRiD/gce'
    os.makedirs(save_dir, exist_ok=True)

    transform = Compose([
        RandomResizedCrop((1024, 1024), scale=(0.5, 2.0), seg_fill=0),
        # Resize((512, 512)),
        RandomHorizontalFlip(p=0.5),
        RandomVerticalFlip(p=0.5),
    ])
    _dataset = IDRiD('/home_nfs/jiaoli.liu/sosnet/data/IDRID', 'train', transform=transform, preload=False)

    palette = IDRiD.PALETTE
    palette = palette / 255.0
    #
    # # 为每个颜色添加 alpha 值 1.0
    # PALETTE = torch.cat((palette, torch.ones(palette.shape[0], 1)), dim=1)
    camp = ListedColormap(palette.numpy())

    bs = 6
    trainloader = data.DataLoader(_dataset, batch_size=bs, num_workers=0)
    # trainloader = data.DataLoader(_dataset, batch_size=bs, num_workers=0, collate_fn=collate_fn_tr_styleaug)
    # for i, data_dict in enumerate(trainloader):
    for i, (image, label) in enumerate(trainloader):
    # for i, (image, new_image, label) in enumerate(trainloader):
    #     image = torch.from_numpy(data_dict['img'])
    #     label = torch.from_numpy(data_dict['mask'])
    #     saba = torch.from_numpy(data_dict['SABA'])
    #     print(image.size(), label.size(), saba.size())
        print(image.size(), label.size())
        #
        # # 可视化图像
        # fig, axs = plt.subplots(bs, 2, figsize=(10, 5))
        #
        # for j in range(bs):
        #     # 显示原始图像
        #     img_show = image[j].permute(1, 2, 0).numpy()  # 转换为HWC格式
        #     # if img_show.dtype == np.float32:  # 如果是浮点数
        #     #     img_show = (img_show - img_show.min()) / (img_show.max() - img_show.min())  # 归一化到 [0, 1]
        #     # elif img_show.dtype == np.uint8:  # 如果是整数
        #     #     img_show = img_show  # 已经是 [0, 255] 范围，不需要转换
        #     # else:
        #     #     img_show = img_show.astype(np.uint8)  # 转换为整数类型
        #
        #     axs[j, 0].imshow(img_show)
        #     axs[j, 0].set_title(f'Image {j + 1}')
        #     axs[j, 0].axis('off')
        #
        #     # # 显示new图像
        #     # new_img_show = saba[j].permute(1, 2, 0).numpy()  # 转换为HWC格式
        #     # # if new_img_show.dtype == np.float32:  # 如果是浮点数
        #     # #     new_img_show = (new_img_show - new_img_show.min()) / (new_img_show.max() - new_img_show.min())  # 归一化到 [0, 1]
        #     # # elif new_img_show.dtype == np.uint8:  # 如果是整数
        #     # #     new_img_show = new_img_show  # 已经是 [0, 255] 范围，不需要转换
        #     # # else:
        #     # #     new_img_show = new_img_show.astype(np.uint8)  # 转换为整数类型
        #     #
        #     # axs[j, 1].imshow(new_img_show)
        #     # axs[j, 1].set_title(f'New Image {j + 1}')
        #     # axs[j, 1].axis('off')
        #
        #     # 显示标签
        #     lbl_show = label[j].numpy()
        #     lbl_show = lbl_show.squeeze() if lbl_show.ndim > 2 else lbl_show
        #
        #     # print("Label values:", np.unique(lbl_show))
        #
        #     axs[j, 1].imshow(lbl_show, cmap=camp, vmin=0, vmax=len(IDRiD.CLASSES) - 1)
        #     axs[j, 1].set_title(f'Label {j + 1}')
        #     axs[j, 1].axis('off')
        #
        # for j in range(bs):
        #
        #     # 获取原始图像的文件名
        #     original_image_path = _dataset.pairs[i * bs + j][0]  # 假设 pairs 存储了图像路径
        #     filename, file_extension = os.path.splitext(os.path.basename(original_image_path))
        #
        #     # 保存图像
        #     save_image_path = os.path.join(save_dir, f"{filename}_aug{file_extension}")
        #     # 归一化到 [0, 1] 范围并保存
        #     img_to_save = image[j].unsqueeze(0)  # 增加批次维度
        #     if img_to_save.max() > 1:  # 如果值大于1，则归一化
        #         img_to_save = img_to_save / 255.0
        #     save_image(img_to_save, save_image_path)
        #
        # plt.show()
        # if i == 0:  # 只显示第一批图像
        #     break

        # images = data_dict['img']
        # labels = data_dict['mask']
        # SABA = data_dict['SABA']
        #
        # # 计算当前批次的起始和结束索引
        # start_idx = i * bs
        # end_idx = min((i + 1) * bs, len(_dataset.pairs))
        #
        # # 从pairs中获取图像路径
        # img_paths = [pair[0] for pair in _dataset.pairs[start_idx:end_idx]]
        #
        # for j in range(bs):
        #     # 确保SABA是PyTorch张量
        #     if isinstance(SABA[j], np.ndarray):
        #         # 从HWC转换为CHW
        #         saba_image = torch.from_numpy(SABA[j])
        #     else:
        #         # 已经是PyTorch张量，从CHW转换为HWC再转换为CHW
        #         saba_image = SABA[j]
        #
        #     # 确保数据类型是uint8或float32
        #     if saba_image.dtype == torch.uint8:
        #         saba_image = saba_image.float() / 255.0
        #     elif saba_image.dtype != torch.float32:
        #         saba_image = saba_image.float()
        #     # 将张量转换为numpy数组，形状为(H, W, C)
        #     saba_image = saba_image.permute(1, 2, 0).numpy()
        #
        #     # 获取原始图像的文件名
        #     original_img_path = img_paths[j]
        #     original_filename = os.path.basename(original_img_path)
        #     save_filename = original_filename  # 使用原始文件名
        #
        #     # 保存图像
        #     save_path = os.path.join(save_dir, save_filename)
        #     plt.imsave(save_path, saba_image)
