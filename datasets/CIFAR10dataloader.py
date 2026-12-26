import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, random_split


# 固定样本归属，训练时的 --seed 仍控制初始化、打乱和数据增强。
SPLIT_SEED = 127

# 训练集的数据增强
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (1, 1, 1)),
])

# 验证集和测试集不做随机增强。
val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (1, 1, 1)),
])


class DatasetWrapper(Dataset):
    """为共享同一份原始数据的训练集和验证集分别应用变换。"""

    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.subset)


def CIFAR10_get_dataloader(batch_size=128, num_workers=16):
    """按固定的 45k/5k 划分加载训练集、验证集和官方 10k 测试集。"""
    full_train_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True
    )
    train_subset, val_subset = random_split(
        full_train_dataset, [45000, 5000],
        generator=torch.Generator().manual_seed(SPLIT_SEED),
    )
    train_dataset = DatasetWrapper(train_subset, transform=train_transform)
    val_dataset = DatasetWrapper(val_subset, transform=val_transform)
    test_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=val_transform
    )

    options = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    if num_workers > 0:
        options.update(prefetch_factor=4, persistent_workers=True)

    return (
        DataLoader(train_dataset, shuffle=True, **options),
        DataLoader(val_dataset, shuffle=False, **options),
        DataLoader(test_dataset, shuffle=False, **options),
    )


if __name__ == "__main__":
    train_loader, val_loader, test_loader = CIFAR10_get_dataloader()
    print(f"训练集数量: {len(train_loader.dataset)}")
    print(f"验证集数量: {len(val_loader.dataset)}")
    print(f"测试集数量: {len(test_loader.dataset)}")
