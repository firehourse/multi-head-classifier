import random
import torch
from torchvision import transforms
import numpy as np


class RandomWarmOverlay:
    """
    以一定機率加一層暖色半透明遮罩
    """

    def __init__(self, p=0.25, alpha_range=(0.03, 0.12)):
        self.p = p
        self.alpha_range = alpha_range

    def __call__(self, img_tensor: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img_tensor
        alpha = random.uniform(*self.alpha_range)
        warm = torch.tensor([1.0, 0.85, 0.65], dtype=img_tensor.dtype,
                            device=img_tensor.device).view(3, 1, 1)
        out = img_tensor * (1.0 - alpha) + warm * alpha
        return out.clamp(0.0, 1.0)


class SaltAndPepperNoise:
    """
    增加椒鹽雜訊
    """

    def __init__(self, p=0.05, amount=0.02):
        self.p = p
        self.amount = amount

    def __call__(self, img_tensor: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img_tensor

        c, h, w = img_tensor.shape
        num_salt = np.ceil(self.amount * img_tensor.numel() * 0.5)
        num_pepper = np.ceil(self.amount * img_tensor.numel() * 0.5)

        # Salt
        coords = [np.random.randint(0, i - 1, int(num_salt))
                  for i in img_tensor.shape]
        img_tensor[tuple(coords)] = 1.0

        # Pepper
        coords = [np.random.randint(0, i - 1, int(num_pepper))
                  for i in img_tensor.shape]
        img_tensor[tuple(coords)] = 0.0

        return img_tensor


# ResNet18 的正規化
IMAGENET_NORM = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)


def get_train_transform():
    """
    實施強力的 Data Augmentation 增加收斂穩定性
    """
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomResizedCrop(
            224, scale=(0.8, 1.0), ratio=(0.9, 1.1)
        ),
        # 加入旋轉 (degrees=+/- 15) 與 些微平移
        transforms.RandomAffine(
            degrees=15,
            translate=(0.05, 0.05),
            scale=(0.9, 1.1),
            shear=5
        ),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10,
            hue=0.02,
        ),
        transforms.ToTensor(),
        SaltAndPepperNoise(p=0.2, amount=0.01),  # 加入椒鹽雜訊
        RandomWarmOverlay(p=0.25, alpha_range=(0.03, 0.12)),
        IMAGENET_NORM,
    ])


def get_val_transform():
    """
    驗證集保持原始 Resize
    """
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        IMAGENET_NORM,
    ])


def get_basic_transform():
    return get_val_transform()
