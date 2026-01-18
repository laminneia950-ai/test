import cv2
import numpy as np
import os

class MTFAnalyzer:
    def __init__(self):
        self.current_path = os.path.dirname(os.path.abspath(__file__))
        self.data_path = os.path.join(self.current_path, "..", "data")

    def load_image(self, file_name):
        full_path = os.path.join(self.data_path, file_name)
        # 读取原始图像数据
        img = cv2.imread(full_path, -1)
        return img

    def get_roi(self, img, x, y, size):
        # 裁剪感兴趣区域
        return img[y:y+size, x:x+size]

    def compute_esf(self, roi):
        """
        第一步：ESF (边缘扩散函数)
        作用：把二维的“斜边”压扁成一维的“台阶”。
        """
        # 1. 如果是彩色图，转灰度
        if len(roi.shape) == 3:
            roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # 2. 沿行求平均 (轴向投影)
        # 这一步非常重要，它可以利用平均值抵消一部分你看到的白色噪点
        esf = np.mean(roi, axis=1)
        
        # 3. 归一化：让数据落在 0.0 到 1.0 之间
        esf_min = np.min(esf)
        esf_max = np.max(esf)
        # 防止除以0的报错
        if esf_max - esf_min != 0:
            esf = (esf - esf_min) / (esf_max - esf_min)
            
        return esf

    def compute_lsf(self, esf):
        """
        第二步：LSF (线扩散函数)
        作用：对“台阶”求导，看边缘的变化速率，形成“山峰”。
        """
        # np.diff 计算相邻元素的差值（离散求导）
        # np.abs 取绝对值，确保山峰是向上的
        lsf = np.abs(np.diff(esf))
        
        # 归一化：让山峰的顶点等于 1.0
        if np.max(lsf) != 0:
            lsf = lsf / np.max(lsf)
            
        return lsf