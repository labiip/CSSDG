import numpy as np
from scipy.special import comb
import torch

class BezierBrightnessContrastAdjuster:
    def __init__(self, n_points=4, n_samples=1000):
        self.n_points = n_points  # Bezier曲线的控制点数量
        self.n_samples = n_samples  # 用于评估Bezier曲线的样本数量
        self.polynomial_array = self._generate_bernstein_polynomials(n_samples)

    def _generate_bernstein_polynomials(self, n_samples):
        t = np.linspace(0, 1, n_samples)
        polynomials = [comb(self.n_points - 1, i) * (t ** (self.n_points - 1 - i)) * ((1 - t) ** i) for i in range(self.n_points)]
        return np.array(polynomials).T

    def _evaluate_bezier_curve(self, points):
        n_points = len(points)
        x_points = np.array([p[0] for p in points])
        y_points = np.array([p[1] for p in points])

        x_vals = np.zeros(self.n_samples)
        y_vals = np.zeros(self.n_samples)

        for i in range(n_points):
            x_vals += x_points[i] * self.polynomial_array[:, i]
            y_vals += y_points[i] * self.polynomial_array[:, i]

        return x_vals, y_vals

    def adjust_image(self, image, control_points):
        # 确保图像是浮点类型
        img_float = image.float().numpy()

        # 对每个颜色通道进行调整
        for i in range(3):  # 对于每个颜色通道（红色、绿色、蓝色）
            ch = img_float[:, :, i]
            xvals, yvals = self._evaluate_bezier_curve(control_points)
            channel_adjusted = np.interp(ch, xvals, yvals)
            img_float[:, :, i] = channel_adjusted

        # 转换回uint8类型
        adjusted_img = np.clip(img_float, 0, 255).astype(np.uint8)

        # 将numpy数组转换回torch Tensor
        adjusted_img = torch.from_numpy(adjusted_img).float()
        # adjusted_img = torch.from_numpy(adjusted_img).permute(2, 0, 1).float()
        return adjusted_img

    def generate_control_points(self):
        # 生成随机控制点
        start_point, end_point = 0, 255
        points = [(start_point, start_point), (end_point, end_point)]
        for _ in range(self.n_points - 2):
            x = np.random.uniform(start_point, end_point)
            y = np.random.uniform(start_point, end_point)
            points.append((x, y))
        return points
