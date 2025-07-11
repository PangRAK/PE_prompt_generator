import argparse
import os
import time
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torchvision.models as tv_models
from tqdm import tqdm


class BaseModel(nn.Module):
    """
    EfficientNetV2-L을 백본으로 사용하고,
    분류 헤드를 추가한 모델 클래스
    """
    def __init__(self, num_classes):
        super(BaseModel, self).__init__()
        self.backbone = tv_models.resnet50(pretrained=True)
        self.feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        # 새로운 헤드 구성
        self.head = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, self.feature_dim // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(self.feature_dim // 2, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.head(x)
        return x


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    for inputs, labels in tqdm(dataloader, desc="train", leave=False):
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)
        total_samples += inputs.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects.double() / total_samples
    return epoch_loss, epoch_acc.item()


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="val  ", leave=False):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            total_samples += inputs.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects.double() / total_samples
    return epoch_loss, epoch_acc.item()


def main():
    parser = argparse.ArgumentParser(description='ImageNet1k EfficientNetV2-L baseline training')
    parser.add_argument('--data-dir', type=str, required=True,
                        help='ImageNet 데이터셋 루트 디렉토리 (train/ val/)')
    parser.add_argument('--epochs', type=int, default=90, help='학습 epoch 수')
    parser.add_argument('--batch-size', type=int, default=256, help='배치 크기')
    parser.add_argument('--lr', type=float, default=0.1, help='초기 학습률')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='가중치 감쇠')
    parser.add_argument('--output-dir', type=str, default='./checkpoints', help='체크포인트 저장 디렉토리')
    args = parser.parse_args()

    # 데이터 전처리 및 증강 설정
    input_size = 224
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(input_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(os.path.join(args.data_dir, 'train_16'), train_transforms)
    val_dataset = datasets.ImageFolder(os.path.join(args.data_dir, 'val_16'), val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=8, pin_memory=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 모델 정의
    model = BaseModel(num_classes=1000)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr,
                          momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

    os.makedirs(args.output_dir, exist_ok=True)
    best_acc = 0.0

    for epoch in range(args.epochs):
        start_time = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - start_time
        print(f'Epoch {epoch+1}/{args.epochs} - '
              f'time: {elapsed:.0f}s '
              f'train_loss: {train_loss:.4f} train_acc: {train_acc:.4f} '
              f'val_loss: {val_loss:.4f} val_acc: {val_acc:.4f}')

        # 최상의 모델 저장
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(best_model_wts, os.path.join(args.output_dir, 'best_efficientnetv2_l.pth'))

    print(f'best val acc: {best_acc:.4f}')

if __name__ == '__main__':
    main()
