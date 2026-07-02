import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

def process_road_grabcut_optimized(img_rgb):
    """
    優化後的 GrabCut：加入形態學填補斷層與動態種子區域
    """
    h_orig, w_orig = img_rgb.shape[:2]
    # 縮小圖片至寬 640 以平衡運算速度與精確度
    scale = 640.0 / w_orig
    new_w, new_h = 640, int(h_orig * scale)
    img_resized = cv2.resize(img_rgb, (new_w, new_h))
    
    # 1. 初始化 Mask
    mask = np.zeros((new_h, new_w), np.uint8)
    mask[:] = cv2.GC_PR_BGD # 預設全部為背景
    
    # 2. 定義動態種子區域 (改良：擴大種子區域以涵蓋各種路面鋪面)
    # 設定底部 40% 為潛在路面，提高對紅/綠鋪面的容忍度
    pts_road = np.array([
        [0, int(new_h * 0.6)],
        [new_w, int(new_h * 0.6)],
        [new_w, new_h],
        [0, new_h]
    ], np.int32)
    cv2.fillPoly(mask, [pts_road], cv2.GC_PR_FGD)
    
    # 強制背景：畫面最上方 20% 絕對視為背景
    mask[:int(new_h * 0.2), :] = cv2.GC_BGD
    
    # 3. 執行 GrabCut
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_resized, mask, None, bgdModel, fgdModel, 7, cv2.GC_INIT_WITH_MASK)
    
    # 4. 萃取路面遮罩
    road_mask = np.where((mask == 1) | (mask == 3), 1, 0).astype('uint8')
    
    # 【核心優化】形態學填補：解決道路斷裂與雜訊問題
    # 使用閉運算 (Closing) 填補馬路內部的孔洞與顏色差異
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel)
    
    # 放大回原圖尺寸
    road_mask_resized = cv2.resize(road_mask, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
    
    # 5. 視覺化
    red_layer = np.zeros_like(img_rgb)
    red_layer[:, :] = [255, 0, 0]
    
    # 疊加效果
    overlay = img_rgb.copy()
    overlay[road_mask_resized == 1] = cv2.addWeighted(img_rgb[road_mask_resized == 1], 0.5, 
                                                      red_layer[road_mask_resized == 1], 0.5, 0)
    
    seg_visual = np.zeros_like(img_rgb)
    seg_visual[road_mask_resized == 1] = [255, 0, 0]
    
    return img_rgb, seg_visual, overlay

# ==========================================
# 執行區塊
# ==========================================
print("請上傳測試圖片：")
uploaded = files.upload()

if len(uploaded) > 0:
    fig, axes = plt.subplots(len(uploaded), 3, figsize=(18, 5 * len(uploaded)))
    if len(uploaded) == 1: axes = [axes]
        
    for idx, filename in enumerate(uploaded.keys()):
        img_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(uploaded[filename], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        
        orig, mask, overlay = process_road_grabcut_optimized(img_rgb)
        
        axes[idx][0].imshow(orig)
        axes[idx][0].set_title("Original")
        axes[idx][0].axis('off')
        
        axes[idx][1].imshow(mask)
        axes[idx][1].set_title("Optimized GrabCut Mask")
        axes[idx][1].axis('off')
        
        axes[idx][2].imshow(overlay)
        axes[idx][2].set_title("Overlay")
        axes[idx][2].axis('off')

    plt.tight_layout()
    plt.show()