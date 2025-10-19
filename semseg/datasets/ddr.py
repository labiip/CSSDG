"""
@Project : semantic-segmentation 
@File    : uavid2020.py
@IDE     : PyCharm 
@Author  : Wang Liu
@Date    : 2022/4/30 下午8:02
@e-mail  : 1183862787@qq.com
"""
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

class DDR(Dataset):
    """UAVid2020 dataset.

    In segmentation map annotation for UAVid2020, 0 stands for background, which is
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
            # data_pair = [
            #     io.read_image(img_path) if self.preload else img_path,
            #     io.read_image(lbl_path)[-1:] if self.preload else lbl_path,
            # ]
            # self.pairs.append(data_pair)
            self.pairs.append((img_path, lbl_path))

        assert len(self.pairs) > 0, f"No images found in {root}"
        logging.info(f"Found {len(self.pairs)} {split} images.")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        # image, label = self.pairs[index]
        # if not self.preload:
        #     image = io.read_image(image)
        #     label = io.read_image(label)[-1:]
        img_path, lbl_path = self.pairs[index]
        image = io.read_image(img_path)
        label = io.read_image(lbl_path)

        # if self.split == 'train':
        #     image = self.RCT(image)
        #     image = self.cutout(image)

        if self.transform:
            image, label = self.transform(image, label)

        return image, torch.squeeze(label.long())

    # def cutout(self, img: Tensor) -> Tensor:
    #     """Apply Cutout data augmentation to the image."""
    #     n_holes = 1
    #     length = 128
    #
    #     h = img.size(1)
    #     w = img.size(2)
    #
    #     mask = np.ones((h, w), np.float32)
    #
    #     for n in range(n_holes):
    #         y = np.random.randint(h)
    #         x = np.random.randint(w)
    #
    #         y1 = np.clip(y - length // 2, 0, h)
    #         y2 = np.clip(y + length // 2, 0, h)
    #         x1 = np.clip(x - length // 2, 0, w)
    #         x2 = np.clip(x + length // 2, 0, w)
    #
    #         mask[y1: y2, x1: x2] = 0.
    #
    #     mask = torch.from_numpy(mask)
    #     mask = mask.expand_as(img)
    #     img = img * mask
    #
    #     return img


    def RCT(self, image):
        a, b = 0.4, 1.2  # 0.4-1.6
        aug_scale1 = a + b * torch.rand(1).item()
        aug_scale2 = a + b * torch.rand(1).item()
        aug_scale3 = a + b * torch.rand(1).item()
        add_scale1 = -255 + 510 * torch.rand(1).item()
        add_scale2 = -255 + 510 * torch.rand(1).item()
        add_scale3 = -255 + 510 * torch.rand(1).item()
        image[:,:,0] = image[:,:,0]*aug_scale1 + add_scale1
        image[:,:,1] = image[:,:,1]*aug_scale2 + add_scale2
        image[:,:,2] = image[:,:,2]*aug_scale3 + add_scale3
        return image


if __name__ == '__main__':
    _dataset = DDR('../../data/DDR', 'train', preload=False)
    for _i, _l in _dataset:
        print(_i.size(), _l.size())
