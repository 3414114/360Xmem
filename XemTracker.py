import torch
import torch.nn.functional as F
from torchvision import transforms
from model.network import XMem
from inference.inference_core import InferenceCore
from inference.data.mask_mapper import MaskMapper
import numpy as np
from PIL import Image


class XMemTracker:
    def __init__(self, model_path='./saves/XMem.pth', device='cuda'):
        self.device = device

        # 1. 配置参数 (来源于 eval.py 的默认参数)
        # 这些参数决定了记忆库的大小和更新频率
        self.config = {
            'num_prototypes': 128,
            'top_k': 100,
            'mem_every': 5,
            'deep_update_every': -1,
            'enable_long_term': True,
            'enable_long_term_count_usage': True,
            'max_mid_term_frames': 10,
            'min_mid_term_frames': 5,
            'max_long_term_elements': 10000,
        }

        # 2. 加载网络
        print(f"Loading model from {model_path}...")
        self.network = XMem(self.config, model_path).to(self.device).eval()
        self.network.load_weights(torch.load(model_path))
        print("Model loaded.")

        # 图像预处理 (标准化)
        self.im_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # 内部状态
        self.mapper = MaskMapper()
        self.processor = None

    @torch.no_grad()
    def track_first_frame(self, image_numpy, mask_numpy):
        """
        处理第一帧，初始化记忆。
        image_numpy: (H, W, 3) uint8, RGB
        mask_numpy: (H, W) uint8, 索引图 (0是背景, 1是物体1, 2是物体2...)
        """
        # 重置 Processor (清空之前的记忆)
        self.processor = InferenceCore(self.network, config=self.config)
        self.mapper = MaskMapper()

        # 准备数据
        image_tensor = self._preprocess_image(image_numpy)

        # 处理 Mask (将不连续的 ID 映射为连续 ID，例如 [0, 1, 5] -> [0, 1, 2])
        mask, labels = self.mapper.convert_mask(mask_numpy)
        mask_tensor = torch.Tensor(mask).to(self.device)

        # 告诉 Processor 当前有哪些物体 ID
        self.processor.set_all_labels(list(self.mapper.remappings.values()))

        # 执行推理 (第一帧)
        # 这里的 step 主要是为了把第一帧的特征存入 Memory
        prob = self.processor.step(image_tensor, mask_tensor, labels)

        # 返回第一帧的预测 (其实就是输入的 mask，但为了接口统一)
        return self._postprocess_prob(prob)

    @torch.no_grad()
    def track_next_frame(self, image_numpy):
        """
        处理后续帧。
        image_numpy: (H, W, 3) uint8, RGB
        返回: mask_numpy (H, W) uint8
        """
        if self.processor is None:
            raise ValueError("Please call track_first_frame before tracking next frames.")

        image_tensor = self._preprocess_image(image_numpy)

        # 执行推理 (仅输入图像，无 Mask)
        prob = self.processor.step(image_tensor, None, None)

        # 后处理并返回
        return self._postprocess_prob_v1(prob)

    def _preprocess_image(self, image_numpy):
        # numpy (H, W, C) -> tensor (1, C, H, W)
        img = Image.fromarray(image_numpy)
        img_tensor = self.im_transform(img).to(self.device)
        return img_tensor  # Add batch dim

    def _postprocess_prob(self, prob):
        # Probability (K, H, W) -> Mask Index (H, W)
        out_mask = torch.max(prob, dim=0).indices
        out_mask = out_mask.detach().cpu().numpy().astype(np.uint8)

        # 将内部 ID 映射回原始 ID (例如 2 -> 5)
        out_mask = self.mapper.remap_index_mask(out_mask)
        return out_mask

    def _postprocess_prob_v1(self, prob):
        """
        修改后的后处理：强行输出目标，哪怕置信度很低。
        prob shape: (K+1, H, W), 其中 index 0 是背景
        """
        # 1. 提取目标概率 (除去背景层)
        # prob[0] 是背景, prob[1:] 是各个物体
        obj_probs = prob[1:]

        # 2. 如果你只有一个目标，我们可以直接看 obj_probs[0]
        # 如果有多个，取它们的最大值
        max_obj_prob = torch.max(obj_probs, dim=0).values

        # 策略：如果最大目标概率太低（比如全图都小于 0.05），
        # 说明 XMem 彻底跟丢了。此时我们可以不做任何操作，
        # 让 torch.max(prob) 顺其自然，或者进行下面的“强行激活”。

        # 强行激活：降低背景的权重。
        # 我们可以给背景概率乘以一个衰减系数（例如 0.2），让它没那么容易抢占第一名。
        biased_prob = prob.clone()
        biased_prob[0] *= 0.1  # 大幅压低背景置信度，强迫模型从物体中选一个最像的

        out_mask = torch.max(biased_prob, dim=0).indices
        out_mask = out_mask.detach().cpu().numpy().astype(np.uint8)

        # 映射回原始 ID
        out_mask = self.mapper.remap_index_mask(out_mask)
        return out_mask
"""
import cv2
import numpy as np
import os

# 1. 初始化 Tracker
tracker = XMemTracker(model_path='./saves/XMem.pth')

# 假设你有一组图片路径
frame_names = sorted(os.listdir('bear'))
first_frame_path = f'bear/{frame_names[0]}'
first_mask_path = '00000.png'  # 你的第一帧初始 Mask

# 2. 读取第一帧和 Mask
frame1 = cv2.imread(first_frame_path)
frame1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)  # 注意：XMem 需要 RGB


mask_src = cv2.imread(first_mask_path)

# 2. 创建一个空的单通道 Mask (全黑)
h, w = mask_src.shape[:2]
mask1 = np.zeros((h, w), dtype=np.uint8)

# 3. 提取物体
# 方法：只要像素点不是纯黑 (RGB > 0)，就认为是物体，赋值为 ID 1
# np.max(mask_src, axis=2) 会检查每个像素的 B,G,R 最大值
# 如果最大值 > 0，说明这个点有颜色
mask1[np.max(mask_src, axis=2) > 0] = 1

print(f"Mask 处理完毕。唯一值 ID: {np.unique(mask1)}")
# 3. 初始化追踪
print("Initializing tracking...")
pred_mask = tracker.track_first_frame(frame1, mask1)

# 4. 循环处理后续帧
for frame_name in frame_names[1:]:
    # 读取图片
    frame_path = f'bear/{frame_name}'
    frame = cv2.imread(frame_path)
    if frame is None: break
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --- 核心：追踪 ---
    pred_mask = tracker.track_next_frame(rgb_frame)
    # ----------------

    # 可视化结果 (简单的将 Mask 覆盖在原图上)
    colored_mask = np.zeros_like(frame)
    colored_mask[pred_mask == 1] = [0, 255, 0]  # 假设 ID 1 是绿色
    vis = cv2.addWeighted(frame, 0.6, colored_mask, 0.4, 0)

    cv2.imshow('Tracking', vis)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
"""