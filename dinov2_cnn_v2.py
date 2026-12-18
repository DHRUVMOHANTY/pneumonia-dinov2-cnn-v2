# ==========================================================
# dinov2_cnn_v2.py - extension of davit_optimal_B.py
#
#   variant "v1"        : last year's model + recipe, re-trained here as baseline
#   variant "full"      : v2 with everything below
#   variant "no_<part>" : v2 with one part removed (ablation)
#
# New in v2
#   clahe   : CLAHE contrast enhancement (clip 2.0)
#   lora    : LoRA adapters on the last 6 DINOv2 blocks instead of unfreezing 21M weights
#   cross   : CNN tokens query DINOv2 patch tokens (cross-attention) + gated fusion
#   distill : EMA weights act as a teacher (consistency loss), not only as a checkpoint
# ==========================================================
import argparse, copy, json, math, os, random, time, urllib.request
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)

PARTS = ["clahe", "lora", "cross", "distill"]
parser = argparse.ArgumentParser()
parser.add_argument("--variant", default="full",
                    choices=["v1", "full"] + [f"no_{p}" for p in PARTS])
parser.add_argument("--epochs", type=int, default=8)
parser.add_argument("--batch", type=int, default=24)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out_dir", default="outputs_v2")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_URL = "https://zenodo.org/records/10519652/files/pneumoniamnist_224.npz?download=1"
DATA_PATH = "data/pneumoniamnist_224.npz"


# ---------------- Data ----------------
def load_data(clahe):
    """PneumoniaMNIST-224: the Kermany paediatric X-rays (5,856 images;
    its test split is the original 624-image test folder), centre-cropped and resized to 224x224."""
    if not os.path.exists(DATA_PATH):
        os.makedirs("data", exist_ok=True)
        print("Downloading PneumoniaMNIST-224 (~214 MB)...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    d = np.load(DATA_PATH)
    op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    out = {}
    for split in ["train", "val", "test"]:
        x, y = d[f"{split}_images"], d[f"{split}_labels"].ravel().astype(np.int64)
        if clahe:
            x = np.stack([op.apply(im) for im in x])
        out[split] = (torch.from_numpy(x), torch.from_numpy(y))
    return out


MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def to_input(x_uint8):
    x = x_uint8.to(DEVICE).float().div(255).unsqueeze(1)
    return (x.expand(-1, 3, -1, -1) - MEAN) / STD


def augment(x_uint8, jitter=0.15):
    """Same augmentations as v1 (crop 0.8-1.0, flip, +-12 deg, jitter), on the GPU."""
    x = x_uint8.to(DEVICE).float().div(255).unsqueeze(1)
    n = x.size(0)
    u = lambda lo, hi: torch.empty(n, device=DEVICE).uniform_(lo, hi)
    s = u(0.8, 1.0).sqrt()
    ang = u(-12, 12) * math.pi / 180
    flip = (torch.rand(n, device=DEVICE) < 0.5).float() * -2 + 1
    tx, ty = u(-1, 1) * (1 - s), u(-1, 1) * (1 - s)
    cos, sin = torch.cos(ang) * s, torch.sin(ang) * s
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1),
                         torch.stack([sin * flip, cos, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False),
                      align_corners=False)
    b, c = u(1 - jitter, 1 + jitter), u(1 - jitter, 1 + jitter)
    x = x * b.view(-1, 1, 1, 1)
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * c.view(-1, 1, 1, 1) + m).clamp(0, 1)
    return (x.expand(-1, 3, -1, -1) - MEAN) / STD


def balanced_batches(y, batch):
    """Equivalent of v1's WeightedRandomSampler."""
    w = 1.0 / torch.bincount(y).float()
    idx = torch.multinomial(w[y], len(y), replacement=True)
    return idx.split(batch)


# ---------------- Shared blocks ----------------
class ConvBlock(nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ic, oc, 3, padding=1), nn.BatchNorm2d(oc), nn.ReLU(),
            nn.Conv2d(oc, oc, 3, padding=1), nn.BatchNorm2d(oc), nn.ReLU())

    def forward(self, x):
        return self.net(x)


def load_dino():
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                          trust_repo=True, verbose=False)


# ---------------- v1 (unchanged architecture) ----------------
class DAViT_DL(nn.Module):
    def __init__(self, vit_dim=384, cnn_dim=256, fused_dim=512):
        super().__init__()
        self.dino = load_dino()
        self.cnn = nn.Sequential(
            ConvBlock(3, 32), nn.MaxPool2d(2),
            ConvBlock(32, 64), nn.MaxPool2d(2),
            ConvBlock(64, 128), nn.AdaptiveAvgPool2d((1, 1)))
        self.cnn_fc = nn.Linear(128, cnn_dim)
        self.fuse = nn.Sequential(nn.Linear(vit_dim + cnn_dim, fused_dim),
                                  nn.ReLU(), nn.Dropout(0.3))
        self.classifier = nn.Linear(fused_dim, 2)

    def forward(self, x):
        c = self.cnn_fc(self.cnn(x).flatten(1))
        return self.classifier(self.fuse(torch.cat([self.dino(x), c], 1)))


# ---------------- v2 ----------------
class LoRALinear(nn.Module):
    """Frozen linear layer + trainable low-rank update."""
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


class DINOv2CNNv2(nn.Module):
    def __init__(self, lora=True, cross=True, dim=192, p=0.3):
        super().__init__()
        self.cross = cross
        self.dino = load_dino()
        for q in self.dino.parameters():
            q.requires_grad = False
        if lora:
            for blk in self.dino.blocks[-6:]:
                blk.attn.qkv = LoRALinear(blk.attn.qkv)
                blk.attn.proj = LoRALinear(blk.attn.proj)

        # local branch, kept as a 16x16 map so it lines up with the ViT patches
        self.cnn = nn.Sequential(
            ConvBlock(3, 32), nn.MaxPool2d(2),
            ConvBlock(32, 64), nn.MaxPool2d(2),
            ConvBlock(64, 128), nn.AdaptiveAvgPool2d((16, 16)))
        self.cnn_proj = nn.Linear(128, dim)
        self.vit_proj = nn.Linear(384, dim)
        # depthwise + pointwise refinement of the patch map (Sec. III-D of the paper)
        self.refine = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim), nn.ReLU(),
            nn.Conv2d(dim, dim, 1))
        self.norm_q, self.norm_kv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, 4, batch_first=True) if cross else None
        self.gate = nn.Linear(2 * dim, dim)
        self.pool = nn.Linear(dim, 1)
        self.head = nn.Sequential(nn.LayerNorm(dim + 384), nn.Dropout(p),
                                  nn.Linear(dim + 384, 256), nn.ReLU(),
                                  nn.Dropout(p), nn.Linear(256, 2))

    def forward(self, x, return_map=False):
        f = self.dino.forward_features(x)
        vit = self.vit_proj(f["x_norm_patchtokens"])                    # B,256,dim
        b, n, d = vit.shape
        vit = vit + self.refine(vit.transpose(1, 2).reshape(b, d, 16, 16)).flatten(2).transpose(1, 2)
        loc = self.cnn_proj(self.cnn(x).flatten(2).transpose(1, 2))     # B,256,dim
        if self.cross:
            kv = self.norm_kv(vit)
            loc = loc + self.attn(self.norm_q(loc), kv, kv, need_weights=False)[0]
        g = torch.sigmoid(self.gate(torch.cat([vit, loc], -1)))
        tok = g * vit + (1 - g) * loc
        w = self.pool(tok).softmax(1)
        out = self.head(torch.cat([(w * tok).sum(1), f["x_norm_clstoken"]], 1))
        return (out, w.reshape(b, 16, 16)) if return_map else out


# ---------------- Evaluation helpers ----------------
@torch.no_grad()
def predict(model, x, batch=64, tta=False):
    model.eval()
    out = []
    for xb in x.split(batch):
        xb = to_input(xb)
        with torch.amp.autocast(DEVICE.type):
            z = model(xb)
            if tta:
                z = (z + model(xb.flip(-1))) / 2
        out.append(z.float().cpu())
    return torch.cat(out)


def mc_dropout(model, x, passes=20):
    """Keep dropout on at test time; spread of the predictions = uncertainty."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    ps = []
    with torch.no_grad():
        for _ in range(passes):
            p = []
            for xb in x.split(64):
                with torch.amp.autocast(DEVICE.type):
                    z = model(to_input(xb))
                p.append(z.float().softmax(1)[:, 1].cpu())
            ps.append(torch.cat(p))
    model.eval()
    ps = torch.stack(ps)
    return ps.mean(0).numpy(), ps.std(0).numpy()


def fit_temperature(logits, y):
    t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], max_iter=100)
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / t.exp(), y)
        loss.backward()
        return loss
    opt.step(closure)
    return t.exp().item()


def ece(y, p, bins=10):
    conf, correct = np.maximum(p, 1 - p), (p >= 0.5) == y
    ids = np.clip(((conf - 0.5) * 2 * bins).astype(int), 0, bins - 1)
    return float(sum(abs(correct[ids == b].mean() - conf[ids == b].mean()) * (ids == b).mean()
                     for b in range(bins) if (ids == b).any()))


def best_threshold(y, p):
    """Balanced-accuracy threshold, chosen on validation data only."""
    ts = np.linspace(0.05, 0.95, 91)
    score = [((p[y == 1] >= t).mean() + (p[y == 0] < t).mean()) / 2 for t in ts]
    return float(np.median(ts[np.isclose(score, max(score))]))


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    (tn, fp), (fn, tp) = confusion_matrix(y, pred)
    return dict(acc=accuracy_score(y, pred), auc=roc_auc_score(y, p), f1=f1_score(y, pred),
                sens=tp / (tp + fn), spec=tn / (tn + fp), ece=ece(y, p),
                brier=float(np.mean((p - y) ** 2)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


# ---------------- Training ----------------
def build(variant):
    if variant == "v1":
        return DAViT_DL()
    off = variant[3:] if variant.startswith("no_") else None
    return DINOv2CNNv2(lora=off != "lora", cross=off != "cross")


def ema_update(ema, model, decay):
    with torch.no_grad():
        for (_, e), (_, m) in zip(ema.named_parameters(), model.named_parameters()):
            if m.requires_grad:
                e.lerp_(m, 1 - decay)
        for e, m in zip(ema.buffers(), model.buffers()):
            e.copy_(m)


def main():
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    v1 = args.variant == "v1"
    use_clahe = not v1 and args.variant != "no_clahe"
    distill = not v1 and args.variant != "no_distill"
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"{args.out_dir}/{args.variant}_s{args.seed}"

    data = load_data(use_clahe)
    (xtr, ytr), (xva, yva), (xte, yte) = data["train"], data["val"], data["test"]
    print(f"[{args.variant} | seed {args.seed}] device={DEVICE}  "
          f"train={len(ytr)} val={len(yva)} test={len(yte)}")

    model = build(args.variant).to(DEVICE)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad = False

    steps = math.ceil(len(ytr) / args.batch)
    if v1:   # v1 recipe: frozen DINO first, then everything at lr 1e-6 / 3e-5
        freeze_epochs = max(1, round(args.epochs * 5 / 30))
        for p in model.dino.parameters():
            p.requires_grad = False
        heads = [p for n, p in model.named_parameters() if not n.startswith("dino.")]
        opt, sched = torch.optim.AdamW(heads, lr=3e-5), None
    else:    # v2: LoRA 1e-4, new layers 3e-4, warm-up + cosine
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        opt = torch.optim.AdamW([
            {"params": [p for n, p in named if n.startswith("dino.")], "lr": 1e-4},
            {"params": [p for n, p in named if not n.startswith("dino.")], "lr": 3e-4}],
            weight_decay=0.01, fused=DEVICE.type == "cuda")
        total, warm = steps * args.epochs, steps
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) *
                 0.5 * (1 + math.cos(math.pi * max(0, s - warm) / max(1, total - warm))))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if v1:
        n_train = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {n_train/1e6:.2f}M of {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    scaler = torch.amp.GradScaler(DEVICE.type)
    best, history, step, t0 = -1, [], 0, time.time()
    for epoch in range(1, args.epochs + 1):
        if v1 and epoch == freeze_epochs + 1:
            for p in model.dino.parameters():
                p.requires_grad = True
            opt = torch.optim.AdamW([{"params": model.dino.parameters(), "lr": 1e-6},
                                     {"params": heads, "lr": 3e-5}])
        model.train()
        running = 0.0
        for idx in balanced_batches(ytr, args.batch):
            xb, yb = xtr[idx], ytr[idx].to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(DEVICE.type):
                z = model(augment(xb))
                loss = F.cross_entropy(z, yb, label_smoothing=0.0 if v1 else 0.05)
                if distill:
                    with torch.no_grad():
                        teacher = ema(to_input(xb)).float().softmax(1)
                    ramp = min(1.0, step / (3 * steps))
                    loss = loss + ramp * F.mse_loss(z.float().softmax(1), teacher)
            scaler.scale(loss).backward()
            if not v1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update()
            if sched:
                sched.step()
            step += 1
            ema_update(ema, model, min(0.999, (1 + step) / (10 + step)))
            running += loss.item()

        p = predict(ema, xva).softmax(1)[:, 1].numpy()
        m = metrics(yva.numpy(), p)
        history.append(dict(epoch=epoch, loss=running / steps, val_acc=m["acc"], val_auc=m["auc"]))
        star = ""
        if m["auc"] > best:
            best, star = m["auc"], "  *saved"
            torch.save(ema.state_dict(), f"{tag}.pt")
        print(f"Epoch {epoch:2d}/{args.epochs}  loss={running/steps:.4f}  val_acc={m['acc']:.4f}  "
              f"val_auc={m['auc']:.4f}  t={time.time()-t0:.0f}s{star}", flush=True)

    # ---- test: temperature and threshold come from validation only ----
    ema.load_state_dict(torch.load(f"{tag}.pt", map_location=DEVICE))
    zva, zte = predict(ema, xva, tta=not v1), predict(ema, xte, tta=not v1)
    T = 1.0 if v1 else fit_temperature(zva, yva)
    pva, pte = (zva / T).softmax(1)[:, 1].numpy(), (zte / T).softmax(1)[:, 1].numpy()
    thr = best_threshold(yva.numpy(), pva)
    res = dict(variant=args.variant, seed=args.seed, epochs=args.epochs, trainable=n_train,
               temperature=T, threshold=thr, minutes=(time.time() - t0) / 60, history=history,
               test=metrics(yte.numpy(), pte), test_val_thr=metrics(yte.numpy(), pte, thr))
    json.dump(res, open(f"{tag}.json", "w"), indent=1)
    np.savez(f"{tag}.npz", y=yte.numpy(), p=pte, p_raw=zte.softmax(1)[:, 1].numpy())
    t = res["test"]
    print(f"TEST  acc={t['acc']:.4f}  auc={t['auc']:.4f}  f1={t['f1']:.4f}  sens={t['sens']:.4f}  "
          f"spec={t['spec']:.4f}  ece={t['ece']:.4f}  [TN {t['tn']} FP {t['fp']} FN {t['fn']} TP {t['tp']}]")


if __name__ == "__main__":
    main()
