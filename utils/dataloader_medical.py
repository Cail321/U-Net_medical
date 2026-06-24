import os

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data.dataset import Dataset

from utils.utils import cvtColor, preprocess_input


class UnetDataset(Dataset):
    def __init__(self, data_path, input_shape, num_classes, augmentation=True, txt_name: str = "train.txt",
                 dataset_type: str = "voc"):
        super(UnetDataset, self).__init__()

        self.dataset_type = dataset_type  # "voc" 或 "kvasir"

        if dataset_type == "kvasir":
            # Kvasir-SEG: images/Kvasir-SEG/images/ 和 masks/Kvasir-SEG/masks/
            img_dir = os.path.join(data_path, "Kvasir-SEG", "images")
            all_files = sorted([
                os.path.splitext(f)[0]
                for f in os.listdir(img_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ])

            # 按 txt_name 筛选：train.txt → 前70%, val.txt → 15%, test.txt → 15%
            n = len(all_files)
            if txt_name == "train.txt":
                subset = all_files[:int(n * 0.7)]
            elif txt_name == "val.txt":
                subset = all_files[int(n * 0.7):int(n * 0.85)]
            elif txt_name == "test.txt":
                subset = all_files[int(n * 0.85):]
            else:
                subset = all_files  # 如果传了其他名字，就用全部
            self.annotation_lines = [name + "\n" for name in subset]
        else:
            # 原 VOC 逻辑：读取train.txt和val.txt,test.txt文件，获取训练和验证集的图像ID
            with open(os.path.join(data_path, "VOC2012/ImageSets/Segmentation", txt_name), "r") as f:
                self.annotation_lines = f.readlines()

        # 初始化其他参数
        self.length = len(self.annotation_lines)  # 数据集的长度
        self.input_shape = input_shape  # 输入图像的形状（宽和高）
        self.num_classes = num_classes  # 类别数目
        self.augmentation = augmentation  # 是否在训练阶段，用来控制是否使用数据增强
        self.data_path = data_path  # 数据集路径

    def __len__(self):
        # 返回数据集的大小
        return self.length

    def __getitem__(self, index):
        # 读取单个样本
        annotation_line = self.annotation_lines[index]  # 获取对应的annotation
        name = annotation_line.split()[0]  # 获取文件名，通常是图像文件的名称

        if self.dataset_type == "kvasir":
            # Kvasir-SEG: images/ 和 masks/ 分开，jpg 格式
            ext = ".jpg"
            img_path = os.path.join(self.data_path, "Kvasir-SEG", "images", name + ext)
            mask_path = os.path.join(self.data_path, "Kvasir-SEG", "masks", name + ext)
            # 如果 .jpg 不存在就试 .png
            if not os.path.exists(img_path):
                ext = ".png"
                img_path = os.path.join(self.data_path, "Kvasir-SEG", "images", name + ext)
                mask_path = os.path.join(self.data_path, "Kvasir-SEG", "masks", name + ext)
        else:
            # 原 VOC 格式
            img_path = os.path.join(self.data_path, "VOC2012", "JPEGImages", name + ".png")
            mask_path = os.path.join(self.data_path, "VOC2012", "SegmentationClass", name + ".png")

        #   从文件中读取图像
        jpg = Image.open(img_path)
        png = Image.open(mask_path)

        # Kvasir mask 是 JPG 三通道，转成单通道灰度图
        if self.dataset_type == "kvasir":
            png = png.convert('L')

        # 如果是训练阶段，进行随机数据增强
        jpg, png = self.get_random_data(jpg, png, self.input_shape, random=self.augmentation)

        # 图像预处理
        jpg = np.transpose(preprocess_input(np.array(jpg, np.float64)), [2, 0, 1])
        # 标签转换成numpy数组
        png = np.array(png)

        # -------------------------------------------------------#
        #   这里的标签处理方式和普通voc的处理方式不同
        #   将大于127.5的像素点设置为目标像素点。
        # -------------------------------------------------------#
        modify_png = np.zeros_like(png)
        modify_png[png >= 127.5] = 1
        seg_labels = modify_png
        seg_labels = np.eye(self.num_classes + 1)[seg_labels.reshape([-1])]
        seg_labels = seg_labels.reshape((int(self.input_shape[0]), int(self.input_shape[1]), self.num_classes + 1))

        return jpg, modify_png, seg_labels

    # 生成随机数的函数
    def rand(self, a=0, b=1):
        return np.random.rand() * (b - a) + a

    # 弹性形变（仅 NumPy + OpenCV，无需额外依赖）
    def _elastic_transform(self, img, mask, alpha=200, sigma=20):
        """对 image (H,W,3) 和 mask (H,W) 同步施加弹性形变"""
        h, w = img.shape[:2]
        dx = np.random.randn(h, w).astype(np.float32) * sigma
        dy = np.random.randn(h, w).astype(np.float32) * sigma
        dx = cv2.GaussianBlur(dx, (0, 0), sigmaX=sigma, sigmaY=sigma) * alpha
        dy = cv2.GaussianBlur(dy, (0, 0), sigmaX=sigma, sigmaY=sigma) * alpha
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)
        img_t = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask_t = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
        return img_t, mask_t

    # 对图像和标签进行随机数据增强的函数
    def get_random_data(self, image, label, input_shape, jitter=.3, hue=.1, sat=0.7, val=0.3, random=True):
        # 将图像转为RGB格式
        image = cvtColor(image)
        label = Image.fromarray(np.array(label))

        iw, ih = image.size  # 获取图像的宽和高
        h, w = input_shape  # 获取目标图像的高和宽

        if not random:
            # 如果不进行随机增强（例如在验证阶段）
            scale = min(w / iw, h / ih)  # 计算缩放比例
            nw = int(iw * scale)  # 根据比例计算缩放后的宽
            nh = int(ih * scale)  # 根据比例计算缩放后的高

            # 缩放图像并进行中心裁剪
            image = image.resize((nw, nh), Image.BICUBIC)
            new_image = Image.new('RGB', [w, h], (128, 128, 128))
            new_image.paste(image, ((w - nw) // 2, (h - nh) // 2))

            # 缩放标签图像并进行中心裁剪
            label = label.resize((nw, nh), Image.NEAREST)
            new_label = Image.new('L', [w, h], (0))
            new_label.paste(label, ((w - nw) // 2, (h - nh) // 2))
            return new_image, new_label

        # ====================  step1: PIL resize & pad ====================
        new_ar = iw / ih * self.rand(1 - jitter, 1 + jitter) / self.rand(1 - jitter, 1 + jitter)
        scale = self.rand(0.5, 1.5)  # 缩小缩放范围，避免丢失小息肉
        if new_ar < 1:
            nh = int(scale * h)
            nw = int(nh * new_ar)
        else:
            nw = int(scale * w)
            nh = int(nw / new_ar)
        image = image.resize((nw, nh), Image.BICUBIC)
        label = label.resize((nw, nh), Image.NEAREST)

        dx = int(self.rand(0, w - nw))
        dy = int(self.rand(0, h - nh))
        new_image = Image.new('RGB', (w, h), (128, 128, 128))
        new_label = Image.new('L', (w, h), (0))
        new_image.paste(image, (dx, dy))
        new_label.paste(label, (dx, dy))

        # ====================  step2: numpy 增强管线 ====================
        image_data = np.array(new_image, np.uint8)
        label_data = np.array(new_label)

        # --- 旋转 90° 倍数 (50%) ---
        if self.rand() < 0.5:
            k = np.random.randint(0, 4)
            image_data = np.rot90(image_data, k)
            label_data = np.rot90(label_data, k)

        # --- 小角度旋转 ±20° (30%) ---
        if self.rand() < 0.3:
            angle = self.rand(-20, 20)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            image_data = cv2.warpAffine(image_data, M, (w, h), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
            label_data = cv2.warpAffine(label_data, M, (w, h), flags=cv2.INTER_NEAREST,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # --- 水平翻转 (50%) ---
        if self.rand() < 0.5:
            image_data = cv2.flip(image_data, 1)
            label_data = cv2.flip(label_data, 1)

        # --- 垂直翻转 (50%) ---
        if self.rand() < 0.5:
            image_data = cv2.flip(image_data, 0)
            label_data = cv2.flip(label_data, 0)

        # --- 高斯模糊 (30%) ---
        if self.rand() < 0.3:
            ksize = np.random.choice([3, 5, 7])
            image_data = cv2.GaussianBlur(image_data, (ksize, ksize), 0)

        # --- 高斯噪声 (30%) ---
        if self.rand() < 0.3:
            std = self.rand(0, 15)
            noise = np.random.normal(0, std, image_data.shape).astype(np.int16)
            image_data = np.clip(image_data.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # --- 亮度/对比度 (50%) ---
        if self.rand() < 0.5:
            alpha = self.rand(0.7, 1.3)
            beta = self.rand(-40, 40)
            image_data = cv2.convertScaleAbs(image_data, alpha=alpha, beta=beta)

        # --- 弹性形变 (30%) ---
        if self.rand() < 0.3:
            alpha_ela = w * self.rand(0.5, 2.0)
            sigma_ela = w * self.rand(0.04, 0.10)
            image_data, label_data = self._elastic_transform(image_data, label_data, alpha=alpha_ela, sigma=sigma_ela)

        # --- HSV 色相/饱和度/亮度抖动 (保留原有逻辑) ---
        r = np.random.uniform(-1, 1, 3) * [hue, sat, val] + 1
        hsv = cv2.cvtColor(image_data, cv2.COLOR_RGB2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        dtype = image_data.dtype
        x = np.arange(0, 256, dtype=r.dtype)
        lut_h = ((x * r[0]) % 180).astype(dtype)
        lut_s = np.clip(x * r[1], 0, 255).astype(dtype)
        lut_v = np.clip(x * r[2], 0, 255).astype(dtype)
        hsv = cv2.merge((cv2.LUT(h_ch, lut_h), cv2.LUT(s_ch, lut_s), cv2.LUT(v_ch, lut_v)))
        image_data = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

        label_data = label_data.astype(np.uint8)
        return image_data, label_data


# DataLoader中collate_fn使用
def unet_dataset_collate(batch):
    # 初始化三个列表，用于存储每个批次中的图像、标签和one-hot编码标签
    images = []  # 用来存储图像数据
    pngs = []  # 用来存储原始标签（通常是类别标签）
    seg_labels = []  # 用来存储one-hot编码的标签

    # 遍历当前批次中的每个样本（img, png, labels）
    for img, png, labels in batch:
        images.append(img)    # 将图像添加到images列表中
        pngs.append(png)       # 将原始标签添加到pngs列表中
        seg_labels.append(labels)   # 将one-hot标签添加到seg_labels列表中

    # 将列表转换为NumPy数组，然后转换为torch张量
    # images的张量需要是float类型，通常用于输入图像
    images = torch.from_numpy(np.array(images)).type(torch.FloatTensor)
    # pngs的张量需要是long类型，通常用于标签索引
    pngs = torch.from_numpy(np.array(pngs)).long()
    # seg_labels的张量需要是float类型，通常用于标签的one-hot编码
    seg_labels = torch.from_numpy(np.array(seg_labels)).type(torch.FloatTensor)

    # 返回三个张量，分别对应图像、原始标签和one-hot标签
    return images, pngs, seg_labels