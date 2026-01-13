import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


class MultiHeadResNet18(nn.Module):
    def __init__(self, tasks=["task_a", "task_b"], pretrained=True):
        super().__init__()
        # 儲存目前的任務列表，確保 forward 順序一致
        self.tasks = tasks

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.resnet = models.resnet18(weights=weights)

        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()  # Remove original fc

        # 只定義目前指定的 heads
        self.heads = nn.ModuleDict({
            task: nn.Linear(in_features, 2) for task in tasks
        })

    def forward(self, x, task_name=None, task_index=None):
        # Extract features
        features = self.resnet(x)

        # 適合 ONNX 部署：使用 task_index (int)
        if task_index is not None:
            # 取得目前的 task list (保持與初始化順序一致)
            # 將所有 head 的結果堆疊起來: [batch, num_tasks, 2]
            all_logits = torch.stack([self.heads[t](features)
                                     for t in self.tasks], dim=1)

            # 使用 gather 根據 task_index 選取對應的 logits
            # task_index shape: [B] -> [B, 1, 1] -> [B, 1, 2]
            idx = task_index.long().view(-1, 1, 1).expand(-1, 1, 2)
            selected = torch.gather(all_logits, 1, idx).squeeze(1)
            return selected

        # 如果指定 task_name (通常用於訓練)
        if task_name is not None:
            if task_name not in self.heads:
                raise ValueError(
                    f"Task '{task_name}' not found in current model. Available: {self.tasks}")
            return self.heads[task_name](features)

        # 預設行為：使用列表中的第一個 head
        return self.heads[self.tasks[0]](features)

    def get_head(self, task_name):
        return self.heads[task_name]
