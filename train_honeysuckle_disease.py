import os
import sys
import yaml
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
import random
import argparse
import shutil
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ImageClassificationDataset(Dataset):
    def __init__(self, data_dir, class_names, img_size=640, augment=True):
        self.data_dir = Path(data_dir)
        self.class_names = class_names
        self.img_size = img_size
        self.augment = augment

        self.samples = []
        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}

        for class_name in class_names:
            class_dir = self.data_dir / class_name
            if class_dir.exists():
                for img_file in class_dir.glob('*'):
                    if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.webp']:
                        self.samples.append((img_file, self.class_to_idx[class_name]))

        if augment:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        image_tensor = self.transform(image)
        return image_tensor, label


class TwoStepClassifier:
    def __init__(self, num_classes, model_type='mobilenetv2', device=None):
        self.num_classes = num_classes
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._build_model(model_type)

    def _build_model(self, model_type='mobilenetv2'):
        if model_type == 'mobilenetv2':
            from torchvision import models
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
            model.classifier[1] = torch.nn.Sequential(
                torch.nn.Dropout(0.4),
                torch.nn.Linear(model.classifier[1].in_features, 256),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.3),
                torch.nn.Linear(256, self.num_classes)
            )
        elif model_type == 'resnet18':
            from torchvision import models
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            model.fc = torch.nn.Sequential(
                torch.nn.Dropout(0.4),
                torch.nn.Linear(model.fc.in_features, 256),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.3),
                torch.nn.Linear(256, self.num_classes)
            )
        elif model_type == 'efficientnet':
            from torchvision import models
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            model.classifier[1] = torch.nn.Sequential(
                torch.nn.Dropout(0.4),
                torch.nn.Linear(model.classifier[1].in_features, 256),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.3),
                torch.nn.Linear(256, self.num_classes)
            )
        else:
            from torchvision import models
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
            model.classifier[1] = torch.nn.Sequential(
                torch.nn.Dropout(0.4),
                torch.nn.Linear(model.classifier[1].in_features, 256),
                torch.nn.ReLU(),
                torch.nn.Dropout(0.3),
                torch.nn.Linear(256, self.num_classes)
            )

        return model.to(self.device)

    def freeze_backbone(self):
        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.classifier.parameters():
            param.requires_grad = True

    def unfreeze_all(self):
        for param in self.model.parameters():
            param.requires_grad = True

    def load_pretrained(self, weight_path):
        checkpoint = torch.load(weight_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        print(f"Loaded pretrained weights from {weight_path}")

    def train_epoch(self, train_loader, criterion, optimizer):
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc='Training')
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })

        return total_loss / len(train_loader), 100. * correct / total

    def validate(self, val_loader, criterion):
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc='Validation'):
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = criterion(outputs, labels)

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        return total_loss / len(val_loader), 100. * correct / total

    def train(self, train_loader, val_loader, epochs=50, lr=0.001, weight_decay=0.0005, output_dir='outputs'):
        os.makedirs(output_dir, exist_ok=True)

        criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_acc = 0
        patience = 10
        patience_counter = 0
        best_val_loss = float('inf')

        for epoch in range(1, epochs + 1):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{epochs}")
            print(f"{'='*60}")

            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer)
            val_loss, val_acc = self.validate(val_loader, criterion)

            scheduler.step()

            print(f"\nTrain Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

            if val_acc > best_acc:
                best_acc = val_acc
                self.save_model(os.path.join(output_dir, 'best_model.pth'))
                print(f"New best model saved! Acc: {val_acc:.2f}%")
                patience_counter = 0
            else:
                patience_counter += 1
                print(f"No improvement for {patience_counter} epochs (patience={patience})")

            if val_loss < best_val_loss:
                best_val_loss = val_loss

            if patience_counter >= patience:
                print(f"\nEarly stopping triggered! No improvement for {patience} epochs.")
                break

            if epoch % 10 == 0:
                self.save_model(os.path.join(output_dir, f'epoch_{epoch}.pth'))

        self.save_model(os.path.join(output_dir, 'final_model.pth'))
        print(f"\nTraining complete! Best accuracy: {best_acc:.2f}%")
        return best_acc

    def save_model(self, path):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'num_classes': self.num_classes
        }, path)


def run_step2_training(pretrained_path=None):
    print("\n" + "=" * 60)
    print("📦 Step 2: 金银花病害多分类识别训练")
    print("=" * 60)

    data_dir = "data"
    if not os.path.exists(data_dir):
        print(f"❌ 数据目录不存在: {data_dir}")
        return None

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    class_names = [
        "0_healthy", "1_powdery_mildew", "2_leaf_spot", "3_rust",
        "4_bacterial_spot", "5_blight", "6_rot"
    ]

    train_dataset = ImageClassificationDataset(train_dir, class_names, img_size=640, augment=True)
    val_dataset = ImageClassificationDataset(val_dir, class_names, img_size=640, augment=False)

    print(f"\n📊 训练数据: {len(train_dataset)} 张")
    print(f"📊 验证数据: {len(val_dataset)} 张")
    print(f"📋 类别数量: {len(class_names)}")

    if len(train_dataset) < 10:
        print("\n⚠️  警告: 训练数据太少，可能影响模型效果!")
        print("💡 建议: 补充更多金银花病害图片")

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)

    output_dir = "outputs/honeysuckle_disease"
    os.makedirs(output_dir, exist_ok=True)

    classifier = TwoStepClassifier(num_classes=7, model_type='mobilenetv2')

    print("\n" + "=" * 60)
    print("📦 阶段 1: 冻结 backbone，仅训练分类头")
    print("=" * 60)
    classifier.freeze_backbone()
    best_acc = classifier.train(train_loader, val_loader, epochs=20, lr=0.001, weight_decay=0.01, output_dir=output_dir + "/phase1")

    print("\n" + "=" * 60)
    print("📦 阶段 2: 解冻全部层，微调整个模型")
    print("=" * 60)
    classifier.unfreeze_all()
    best_acc = classifier.train(train_loader, val_loader, epochs=30, lr=0.00005, weight_decay=0.005, output_dir=output_dir)

    print(f"\n✅ Step 2 训练完成! 最佳准确率: {best_acc:.2f}%")
    return os.path.join(output_dir, "best_model.pth")


def main():
    parser = argparse.ArgumentParser(description='金银花病害识别训练脚本')
    parser.add_argument('--step', '-s', type=int, choices=[2, 3],
                       help='训练步骤: 2=Step2, 3=运行完整训练流程')

    args = parser.parse_args()

    set_seed(42)

    if args.step == 2:
        step2_path = run_step2_training(args.step1_weights)
        if step2_path:
            print(f"\n✅ Step2 模型保存位置: {step2_path}")

    elif args.step == 3:
        print("\n" + "🎯 " + "="*56 + " 🎯")
        print("🚀 开始训练流程")
        print("🎯 " + "="*56 + " 🎯")

        step2_path = run_step2_training()
        if step2_path:
            print(f"\n✅ 训练完成! 权重: {step2_path}")

        print("\n" + "=" * 60)
        print("🎉 训练完成!")
        print("=" * 60)
        print(f"\n📁 模型: outputs/honeysuckle_disease/best_model.pth")

    else:
        print("\n用法:")
        print("  python train_honeysuckle_disease.py --step 2    # 训练Step2")
        print("  python train_honeysuckle_disease.py --step 3    # 运行完整训练")


if __name__ == '__main__':
    main()
