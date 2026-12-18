# ==========================================================
# davit_optimal_B_fixed.py  — Deep Learning Only + EMA
# Full integrated version with correct train/val split fix
# ==========================================================

import os, shutil, random, time, gc
import numpy as np
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--target_dir", type=str, default="chest_xray")
parser.add_argument("--device", type=str, default="cuda")
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--test_eval", action="store_true",
                    help="Run test evaluation after training")

args = parser.parse_args()

# ----------------------------------------------------------
# CONFIG
# ----------------------------------------------------------
IMG_SIZE = 224
BATCH = 24
EPOCHS = 30
FREEZE_EPOCHS = 5
LR_HEAD = 3e-5
LR_DINO = 1e-6
SEED = 42
OUT_DIR = "outputs_c"
EPOCHS = args.epochs
DEVICE = torch.device(args.device)

os.makedirs(OUT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# ----------------------------------------------------------
# FIXED: Train/Val split auto-repair
# ----------------------------------------------------------
def ensure_split(base_dir="chest_xray/train",
                 train_split="chest_xray/train_split",
                 val_split="chest_xray/val_split",
                 val_ratio=0.10):
    base_dir = Path(base_dir)
    train_split = Path(train_split)
    val_split = Path(val_split)

    if train_split.exists() and val_split.exists():
        # check val size
        val_count = sum(len(list((val_split/c).glob("*"))) for c in ["NORMAL","PNEUMONIA"])
        if val_count > 100:
            print("train/val/test exist — using them.")
            return
        else:
            print("Val size too small — rebuilding split...")
            shutil.rmtree(train_split, ignore_errors=True)
            shutil.rmtree(val_split, ignore_errors=True)

    print("Creating new 90/10 split...")
    for cls in ["NORMAL", "PNEUMONIA"]:
        src = base_dir / cls
        imgs = list(src.glob("*"))
        random.shuffle(imgs)

        n_val = int(len(imgs) * val_ratio)
        val_imgs = imgs[:n_val]
        train_imgs = imgs[n_val:]

        (train_split / cls).mkdir(parents=True, exist_ok=True)
        (val_split / cls).mkdir(parents=True, exist_ok=True)

        for im in train_imgs:
            shutil.copy(im, train_split / cls / im.name)

        for im in val_imgs:
            shutil.copy(im, val_split / cls / im.name)

    print("Split created.")


# ----------------------------------------------------------
# Transform
# ----------------------------------------------------------
train_tf = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.RandomResizedCrop((IMG_SIZE,IMG_SIZE), scale=(0.8,1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(12),
    transforms.ColorJitter(0.15, 0.15),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])


# ----------------------------------------------------------
# Dataloaders
# ----------------------------------------------------------
def get_loaders():
    ensure_split()

    train_ds = datasets.ImageFolder("chest_xray/train_split", transform=train_tf)
    val_ds   = datasets.ImageFolder("chest_xray/val_split",  transform=val_tf)
    test_ds  = datasets.ImageFolder("chest_xray/test",       transform=val_tf)

    labels = [y for _, y in train_ds.samples]
    class_counts = np.bincount(labels)
    class_weights = 1 / (class_counts + 1e-8)
    sample_weights = [class_weights[y] for y in labels]

    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=4, pin_memory=True)

    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}")
    print("Class counts (train):", dict(enumerate(class_counts)))

    return train_loader, val_loader, test_loader


# ----------------------------------------------------------
# Model definition (CNN + DINOv2)
# ----------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ic, oc, 3, padding=1),
            nn.BatchNorm2d(oc), nn.ReLU(),
            nn.Conv2d(oc, oc, 3, padding=1),
            nn.BatchNorm2d(oc), nn.ReLU()
        )
    def forward(self, x): return self.net(x)


# DINO feature extractor
class DINOExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        print("Loading DINOv2 dinov2_vits14 (this may download weights)...")
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        self.model.eval()

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, (tuple,list)):
            out = out[0]
        if out.ndim > 2:
            out = out.mean(dim=1)
        return out


# Full DL model
class DAViT_DL(nn.Module):
    def __init__(self, vit_dim=384, cnn_dim=256, fused_dim=512):
        super().__init__()
        self.dino = DINOExtractor()

        self.cnn = nn.Sequential(
            ConvBlock(3,32), nn.MaxPool2d(2),
            ConvBlock(32,64), nn.MaxPool2d(2),
            ConvBlock(64,128), nn.AdaptiveAvgPool2d((1,1))
        )
        self.cnn_fc = nn.Linear(128, cnn_dim)

        self.fuse = nn.Sequential(
            nn.Linear(vit_dim + cnn_dim, fused_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.classifier = nn.Linear(fused_dim, 2)

    def forward(self, x):
        vit = self.dino(x)
        c = self.cnn(x).flatten(1)
        c = self.cnn_fc(c)
        fused = self.fuse(torch.cat([vit, c], dim=1))
        return self.classifier(fused)


# ----------------------------------------------------------
# EMA module
# ----------------------------------------------------------
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {}
        self.original = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = \
                    self.decay*self.shadow[name] + (1-self.decay)*param.data

    def apply_shadow(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.original[name] = param.data.clone()
                param.data = self.shadow[name].clone()

    def restore(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data = self.original[name].clone()


# ----------------------------------------------------------
# Metrics
# ----------------------------------------------------------
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

# ----------------------------------------------------------
# Training loop
# ----------------------------------------------------------
def train():
    train_loader, val_loader, test_loader = get_loaders()

    model = DAViT_DL().to(DEVICE)
    ema = EMA(model, decay=0.999)

    # Freeze DINO first
    print(f"Frozen DINO parameters for first {FREEZE_EPOCHS} epochs.")
    for p in model.dino.parameters(): p.requires_grad = False

    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_HEAD)
    scaler = torch.amp.GradScaler()

    best_auc = -1
    best_path = f"{OUT_DIR}/best_model.pt"
    best_ema_path = f"{OUT_DIR}/best_model_ema.pt"

    print("Starting training...")

    for epoch in range(1, EPOCHS+1):
        model.train()
        epoch_loss = 0

        # unfreeze DINO
        if epoch == FREEZE_EPOCHS + 1:
            print("Unfreezing DINO...")
            for p in model.dino.parameters(): p.requires_grad = True
            opt = torch.optim.AdamW([
                {"params": model.dino.parameters(), "lr": LR_DINO},
                {"params": list(model.cnn.parameters()) +
                           list(model.cnn_fc.parameters()) +
                           list(model.fuse.parameters()) +
                           list(model.classifier.parameters()),
                 "lr": LR_HEAD}
            ])

        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False)
        for imgs, labs in loop:
            imgs = imgs.to(DEVICE)
            labs = labs.to(DEVICE)

            opt.zero_grad()
            with torch.amp.autocast(device_type="cuda"):
                logits = model(imgs)
                loss = F.cross_entropy(logits, labs)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            ema.update(model)

            epoch_loss += loss.item()

        # ===== Validation =====
        model.eval()
        all_y = []
        all_p = []

        with torch.no_grad():
            for imgs, labs in val_loader:
                imgs = imgs.to(DEVICE)
                logits = model(imgs)
                probs = torch.softmax(logits, 1)[:,1].cpu().numpy()
                all_y.extend(labs.numpy())
                all_p.extend(probs)

        all_y = np.array(all_y)
        all_p = np.array(all_p)
        y_pred = (all_p>=0.5).astype(int)

        val_acc = accuracy_score(all_y, y_pred)
        val_auc = roc_auc_score(all_y, all_p)
        val_f1  = f1_score(all_y, y_pred)

        print(f"Epoch {epoch}/{EPOCHS}  loss={epoch_loss/len(train_loader):.5f}  "
              f"val_acc={val_acc:.4f}  val_auc={val_auc:.4f}  val_f1={val_f1:.4f}  "
              f"time={time.time():.1f}")

        # Save best
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), best_path)
            ema.apply_shadow(model)
            torch.save(model.state_dict(), best_ema_path)
            ema.restore(model)
            print(f"Saved best model (AUC={val_auc:.4f}) -> {best_path} and EMA -> {best_ema_path}")

    print("\nTraining complete.")
    print("Best AUC:", best_auc)

from sklearn.metrics import confusion_matrix, classification_report

def test_eval(model_path, test_loader):
    print("\n===== Running TEST EVALUATION =====")
    model = DAViT_DL().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    all_y = []
    all_p = []

    with torch.no_grad():
        for imgs, labs in test_loader:
            imgs = imgs.to(DEVICE)
            logits = model(imgs)
            probs = torch.softmax(logits, 1)[:,1].cpu().numpy()

            all_y.extend(labs.numpy())
            all_p.extend(probs)

    y_true = np.array(all_y)
    y_pred = (np.array(all_p) >= 0.5).astype(int)

    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, all_p)
    f1  = f1_score(y_true, y_pred)

    print("\nTEST ACC:", acc)
    print("TEST AUC:", auc)
    print("TEST F1 :", f1)
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("Classification Report:\n", classification_report(y_true, y_pred))


if __name__ == "__main__":
    train()


    if args.test_eval:
        _, _, test_loader = get_loaders()
        test_eval(f"{OUT_DIR}/best_model_ema.pt", test_loader)
