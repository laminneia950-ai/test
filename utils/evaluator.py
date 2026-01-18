import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

class ImageEvaluator:
    def __init__(self):
        pass

    def calculate_referenced(self, target, reference):
        """有参考指标：当你手里有标准原图时使用"""
        p = psnr(reference, target, data_range=255)
        s = ssim(reference, target, data_range=255)
        return {"PSNR": p, "SSIM": s}

    def calculate_no_reference(self, img):
        """无参考指标：当你只有模糊图时，衡量图像的清晰度(梯度法)"""
        # 使用拉普拉斯方差评价清晰度，值越高通常代表边缘越锐利
        score = cv2.Laplacian(img, cv2.CV_64F).var()
        return {"Sharpness_Score": score}