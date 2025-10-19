import numpy as np
import random
from scipy.special import comb
import matplotlib.colors as mcolors

class Structure_Aware_Brightness_Augmentation(object):
    def __init__(self, pixel_range=(0., 1.)):
        self.pixel_range = pixel_range
        self.nPoints = 4
        self.nTimes = 100000
        self.slide_limit = 20
        self._get_polynomial_array()

    def _get_polynomial_array(self):
        def bernstein_poly(i, n, t):
            return comb(n, i) * (t ** (n - i)) * (1 - t) ** i

        t = np.linspace(0.0, 1.0, self.nTimes)
        self.polynomial_array = np.array(
            [bernstein_poly(i, self.nPoints - 1, t) for i in range(0, self.nPoints)]).astype(np.float32)

    def get_bezier_curve(self, points):
        xPoints = np.array([p[0] for p in points])
        yPoints = np.array([p[1] for p in points])
        xvals = np.dot(xPoints, self.polynomial_array)
        yvals = np.dot(yPoints, self.polynomial_array)
        return xvals, yvals

    def alpha_non_linear_transformation(self, image_brightness_inputs):
        target_min = 0.5    # 目标是把alpha映射到0.5~1.5

        start_point, end_point = image_brightness_inputs.min(), image_brightness_inputs.max()
        xPoints = [start_point, end_point]
        yPoints = [start_point, end_point]
        for _ in range(self.nPoints - 2):
            xPoints.insert(1, random.uniform(xPoints[0], xPoints[-1]))
            yPoints.insert(1, random.uniform(yPoints[0], yPoints[-1]))
        xvals, yvals = self.get_bezier_curve([[x, y] for x, y in zip(xPoints, yPoints)])
        xvals, yvals = np.sort(xvals), np.sort(yvals)
        return (np.interp(image_brightness_inputs, xvals, yvals)) + target_min        # 0~255线性映射到0.5~1.5，这个返回值就是alpha_brightness

    def brightness_transformation(self, inputs, alpha_brightness):
        beta_contrast = np.array(random.gauss(0, 0.1), dtype=np.float32)

        return np.clip(np.abs(inputs * alpha_brightness + beta_contrast), self.pixel_range[0], self.pixel_range[1])

    # def saturation_transformation(self, inputs, alpha_saturation):
    #     beta_contrast = np.array(random.gauss(0, 0.1), dtype=np.float32)
    #     return np.clip(np.abs(inputs * alpha_saturation + beta_contrast), self.pixel_range[0], self.pixel_range[1])
    #
    # # def Global_Color_Augmentation(self, img_npy):
    # #     img_npy = img_npy.transpose((0, 2, 3, 1))
    # #     # 将图像从RGB转换到HSV色彩空间
    # #     hsv_image = mcolors.rgb_to_hsv(img_npy)
    # #     h, s, v = hsv_image[:, :, :, 0], hsv_image[:, :, :, 1], hsv_image[:, :, :, 2]
    # #
    # #     # 找到黑色像素的位置
    # #     black_pixels_mask = (img_npy[:, :, 0] == 0) & (img_npy[:, :, 1] == 0) & (img_npy[:, :, 2] == 0)
    # #     # 将 black_pixels_mask 扩展到与 s 和 adjusted_s 相同的形状
    # #     # 由于 black_pixels_mask 的形状是 (6, 2848, 3)，我们需要将其扩展到 (6, 2848, 4288)
    # #     # 我们可以通过在第三个维度上重复 black_pixels_mask 来实现这一点
    # #     # 但是，我们需要确保重复的次数正好使得最后一个维度变为 4288
    # #     repeat_times = (4288 // 3) + (4288 % 3 > 0)  # 计算需要重复的次数，确保结果为 4288
    # #     black_pixels_mask_expanded = np.repeat(black_pixels_mask, repeats=repeat_times, axis=2)
    # #
    # #     # 将扩展后的 black_pixels_mask 裁剪到与 s 相同的宽度
    # #     black_pixels_mask_expanded = black_pixels_mask_expanded[:, :, :4288]
    # #
    # #     # Calculate the adjusted saturation
    # #     alpha_saturation = self.alpha_non_linear_transformation(s)
    # #     adjusted_s = self.saturation_transformation(s, alpha_saturation)
    # #
    # #     # Calculate the adjusted brightness
    # #     alpha_brightness = self.alpha_non_linear_transformation(v)
    # #     adjusted_v = self.brightness_transformation(v, alpha_brightness)
    # #
    # #     # 仅更新非黑色像素的饱和度和亮度
    # #     s = np.where(~black_pixels_mask_expanded, adjusted_s, s)
    # #     v = np.where(~black_pixels_mask_expanded, adjusted_v, v)
    # #
    # #     # Convert the image back from HSV to RGB color space
    # #     enhanced_img = mcolors.hsv_to_rgb(np.stack([h, s, v], axis=-1))
    # #     enhanced_img = np.clip(enhanced_img, 0, 1)
    # #     enhanced_img = enhanced_img.transpose((0, 3, 1, 2))
    # #
    # #     return enhanced_img
    #
    # def Global_Color_Augmentation(self, img_npy):
    #     img_npy = img_npy.transpose((0, 2, 3, 1))
    #     # 将图像从RGB转换到HSV色彩空间
    #     hsv_image = mcolors.rgb_to_hsv(img_npy)
    #     _, s, v = hsv_image[:, :, :, 0], hsv_image[:, :, :, 1], hsv_image[:, :, :, 2]
    #
    #     # Calculate the adjusted saturation
    #     alpha_saturation = self.alpha_non_linear_transformation(s)
    #     adjusted_s = self.saturation_transformation(s, alpha_saturation)
    #     # Update the saturation in the HSV image
    #     hsv_image[:, :, :, 1] = adjusted_s
    #
    #     # # Calculate the adjusted brightness
    #     # alpha_brightness = self.alpha_non_linear_transformation(v)
    #     # adjusted_v = self.brightness_transformation(v, alpha_brightness)
    #     # # Update the saturation in the HSV image
    #     # hsv_image[:, :, :, 2] = adjusted_v
    #
    #     # Convert the image back from HSV to RGB color space
    #     enhanced_img = mcolors.hsv_to_rgb(hsv_image)
    #     enhanced_img = np.clip(enhanced_img, 0, 1)
    #     enhanced_img = enhanced_img.transpose((0, 3, 1, 2))
    #
    #     return enhanced_img
    #
    #
    # def Local_Color_Augmentation(self, img_npy, mask):
    #     batch_size, channels, height, width = img_npy.shape
    #     target_classes = np.array([0, 1, 2, 3, 4])
    #
    #     # 初始化增强后的图像数组
    #     enhanced_img = img_npy.copy()
    #
    #     # 遍历目标类别
    #     for c in target_classes:
    #         # 创建一个布尔掩码，标识类别c的区域
    #         mask_class = (mask == c)
    #
    #         # 获取类别c的所有像素的线性索引
    #         class_indices = np.where(mask_class.reshape(-1))
    #
    #         # 如果没有找到该类别的像素，则跳过
    #         if class_indices[0].size == 0:
    #             continue
    #
    #         # 提取当前类别区域的RGB值
    #         img_class_rgb = img_npy.reshape(batch_size, -1, channels)[mask_class.reshape(batch_size, -1)]
    #
    #         # 将提取的RGB值转换到HSV色彩空间
    #         img_class_hsv = mcolors.rgb_to_hsv(img_class_rgb.reshape(-1, 3))
    #
    #         # 对HSV值进行增强处理
    #         # saturation_mean = np.mean(img_class_hsv[:, 1])
    #         brightness_mean = np.mean(img_class_hsv[:, 2])
    #         # alpha_saturation = self.alpha_non_linear_transformation(saturation_mean)
    #         alpha_brightness = self.alpha_non_linear_transformation(brightness_mean)
    #         # enhanced_saturation = self.saturation_transformation(img_class_hsv[:, 1], alpha_saturation)
    #         enhanced_brightness = self.brightness_transformation(img_class_hsv[:, 2], alpha_brightness)
    #
    #         # 更新HSV值
    #         # img_class_hsv[:, 1] = enhanced_saturation
    #         img_class_hsv[:, 2] = enhanced_brightness
    #         #
    #         # 将增强后的HSV值转换回RGB色彩空间
    #         img_class_rgb_enhanced = mcolors.hsv_to_rgb(img_class_hsv).reshape(-1, 3)
    #
    #         # 将增强后的RGB值放回原图像对应的位置
    #         flat_indices = class_indices[0]
    #         enhanced_img.reshape(batch_size, -1, channels).flat[flat_indices] = img_class_rgb_enhanced.reshape(-1)
    #
    #     # 返回增强后的图像
    #     return enhanced_img
    #
    #
    # def Global_Local_Color_Augmentation(self, img_npy, mask):
    #     target_classes = np.array([0, 1, 2, 3, 4])
    #
    #     # gbsa enhance
    #     img_npy_g = img_npy.transpose((0, 2, 3, 1))
    #     hsv_image = mcolors.rgb_to_hsv(img_npy_g)
    #     _, s, v = hsv_image[:, :, :, 0], hsv_image[:, :, :, 1], hsv_image[:, :, :, 2]
    #
    #     alpha_saturation = self.alpha_non_linear_transformation(s)
    #     adjusted_s = self.saturation_transformation(s, alpha_saturation)
    #     hsv_image[:, :, :, 1] = adjusted_s
    #
    #     alpha_brightness = self.alpha_non_linear_transformation(v)
    #     adjusted_v = self.brightness_transformation(v, alpha_brightness)
    #     hsv_image[:, :, :, 2] = adjusted_v
    #
    #     global_img = mcolors.hsv_to_rgb(hsv_image)
    #     global_img = np.clip(global_img, 0, 1)
    #     global_img = global_img.transpose((0, 3, 1, 2))
    #
    #     # local enhance
    #     local_img = img_npy.copy()
    #
    #     for c in target_classes:
    #         mask_class = (mask == c)
    #
    #         class_indices = np.where(mask_class)
    #
    #         if class_indices[0].size == 0:
    #             continue
    #
    #         img_class_rgb = img_npy[class_indices[0], :, class_indices[1], class_indices[2]]
    #         img_class_hsv = mcolors.rgb_to_hsv(img_class_rgb.reshape(-1, 3))
    #
    #         # 对HSV值进行增强处理
    #         saturation_mean = np.mean(img_class_hsv[:, 1])
    #         brightness_mean = np.mean(img_class_hsv[:, 2])
    #         alpha_saturation = self.alpha_non_linear_transformation(saturation_mean)
    #         alpha_brightness = self.alpha_non_linear_transformation(brightness_mean)
    #         enhanced_saturation = self.saturation_transformation(img_class_hsv[:, 1], alpha_saturation)
    #         enhanced_brightness = self.brightness_transformation(img_class_hsv[:, 2], alpha_brightness)
    #
    #         # 更新HSV值
    #         img_class_hsv[:, 1] = enhanced_saturation
    #         img_class_hsv[:, 2] = enhanced_brightness
    #
    #         img_class_rgb_enhanced = mcolors.hsv_to_rgb(img_class_hsv).reshape(-1, 3)
    #
    #         local_img[class_indices[0], :, class_indices[1], class_indices[2]] = img_class_rgb_enhanced.reshape(-1, 3)
    #
    #     ratio = random.randint(1, 10) / 10
    #     enhanced_img = global_img * ratio + local_img * (1 - ratio)
    #
    #     return enhanced_img
    #
    #
    # def Global_Saturation_Augmentation(self, img_npy):
    #     img_npy = img_npy.transpose((0, 2, 3, 1))
    #     # 将图像从RGB转换到HSV色彩空间
    #     hsv_image = mcolors.rgb_to_hsv(img_npy)
    #     s, _, _ = hsv_image[:, :, :, 1], hsv_image[:, :, :, 0], hsv_image[:, :, :, 2]
    #
    #     # Calculate the adjusted saturation
    #     alpha_saturation = self.alpha_non_linear_transformation(s)
    #     adjusted_s = self.saturation_transformation(s, alpha_saturation)
    #
    #     # Update the saturation in the HSV image
    #     hsv_image[:, :, :, 1] = adjusted_s
    #
    #     # Convert the image back from HSV to RGB color space
    #     enhanced_img = mcolors.hsv_to_rgb(hsv_image)
    #     enhanced_img = np.clip(enhanced_img, 0, 1)
    #     enhanced_img = enhanced_img.transpose((0, 3, 1, 2))
    #
    #     return enhanced_img


    def Local_Brightness_Augmentation(self, img_npy, mask):
        batch_size, channels, height, width = img_npy.shape
        target_classes = [1, 2, 3, 4]  # 指定要增强的类别

        for i in range(batch_size):
            for c in target_classes:
                mask_class = (mask[i] == c).astype(np.bool_)  # 创建一个布尔掩码，标识类别c的区域
                if np.any(mask_class):  # 如果掩码中存在指定类别
                    # 提取当前类别区域的像素值
                    class_pixels = img_npy[i, :, mask_class]

                    # 计算亮度值
                    brightness = (0.299 * class_pixels[:, 0] + 0.587 * class_pixels[:, 1] + 0.114 * class_pixels[:, 2]).mean(axis=0)
                    # 非线性亮度转换
                    alpha_brightness = self.alpha_non_linear_transformation(brightness)
                    # 计算亮度增强后的像素值
                    enhanced_pixels = self.brightness_transformation(class_pixels, alpha_brightness)
                    # 将增强后的像素值放回原图像对应的位置
                    img_npy[i, :, mask_class] = enhanced_pixels
        return img_npy



