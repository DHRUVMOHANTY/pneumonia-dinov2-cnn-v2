"""Standard CNN baselines (ImageNet-pretrained), trained on the same data, augmentation,
balanced sampling, epochs and model-selection rule as v1/v2."""
import json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import dinov2_cnn_v2 as M

EPOCHS, BATCH, SEED = 8, 24, 42

def build(name):
    from torchvision import models
    if name == "resnet50":
        m = models.resnet50(weights="IMAGENET1K_V2"); m.fc = nn.Linear(m.fc.in_features, 2)
    else:
        m = models.densenet121(weights="IMAGENET1K_V1"); m.classifier = nn.Linear(m.classifier.in_features, 2)
    return m.to(M.DEVICE)

for name in ("resnet50", "densenet121"):
    tag = f"outputs_v2/{name}_s{SEED}"
    if os.path.exists(tag + ".json"):
        print("(saved run)", open(tag + ".log").read()); continue
    lines = []
    def log(s): lines.append(s); print(s, flush=True)
    np.random.seed(SEED); torch.manual_seed(SEED)
    d = M.load_data(clahe=False); (xtr, ytr), (xva, yva), (xte, yte) = d["train"], d["val"], d["test"]
    model = build(name); opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    steps = math.ceil(len(ytr) / BATCH); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps * EPOCHS)
    scaler = torch.amp.GradScaler(M.DEVICE.type); best, hist, t0 = -1, [], time.time()
    log(f"[{name} | seed {SEED}] parameters {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    for ep in range(1, EPOCHS + 1):
        model.train(); run = 0
        for idx in M.balanced_batches(ytr, BATCH):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(M.DEVICE.type):
                loss = F.cross_entropy(model(M.augment(xtr[idx])), ytr[idx].to(M.DEVICE))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); run += loss.item()
        m = M.metrics(yva.numpy(), M.predict(model, xva).softmax(1)[:, 1].numpy())
        hist.append(dict(epoch=ep, loss=run / steps, val_acc=m["acc"], val_auc=m["auc"]))
        if m["auc"] > best: best = m["auc"]; torch.save(model.state_dict(), tag + ".pt")
        log(f"Epoch {ep}/{EPOCHS}  loss={run/steps:.4f}  val_acc={m['acc']:.4f}  val_auc={m['auc']:.4f}  t={time.time()-t0:.0f}s")
    model.load_state_dict(torch.load(tag + ".pt", map_location=M.DEVICE))
    p = M.predict(model, xte).softmax(1)[:, 1].numpy(); t = M.metrics(yte.numpy(), p)
    log(f"TEST  acc={t['acc']:.4f}  auc={t['auc']:.4f}  f1={t['f1']:.4f}  sens={t['sens']:.4f}  spec={t['spec']:.4f}")
    np.savez(tag + ".npz", y=yte.numpy(), p=p); open(tag + ".log", "w").write("\n".join(lines) + "\n")
    json.dump(dict(variant=name, seed=SEED, epochs=EPOCHS, history=hist, test=t), open(tag + ".json", "w"), indent=1)
