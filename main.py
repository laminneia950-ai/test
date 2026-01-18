import matplotlib.pyplot as plt
from modules.assessment import MTFAnalyzer

def start():
    analyzer = MTFAnalyzer()
    img_data = analyzer.load_image("origin_in1.tif")
    
    if img_data is not None:
        # 1. 获取你之前调好的 ROI
        roi = analyzer.get_roi(img_data, 0, 80, 50) # 这里的坐标用你调好的
        
        # 2. 计算曲线
        esf_data = analyzer.compute_esf(roi)
        lsf_data = analyzer.compute_lsf(esf_data)
        
        # 3. 创建画板 (1行3列)
        plt.figure(figsize=(15, 5))
        
        # 子图1：ROI实物图
        plt.subplot(1, 3, 1)
        plt.imshow(roi, cmap='gray')
        plt.title("1. Selected Edge (ROI)")

        # 子图2：ESF 台阶图
        plt.subplot(1, 3, 2)
        plt.plot(esf_data, 'b.-')
        plt.ylim(-0.1, 1.1) # 修正你之前遇到的坐标轴倒置/缩放问题
        plt.title("2. ESF (The Slope)")
        plt.grid(True)

        # 子图3：LSF 山峰图
        plt.subplot(1, 3, 3)
        plt.plot(lsf_data, 'r.-')
        plt.ylim(-0.1, 1.1)
        plt.title("3. LSF (The Peak)")
        plt.grid(True)

        plt.tight_layout() # 自动调整布局，防止标题重叠
        plt.show()

if __name__ == "__main__":
    start()