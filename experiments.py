"""[العضو 4] تجارب الحروف:
   1) مقارنة 5 Activations x 5 Optimizers (من شرائح الدكتور)
   2) Transfer Learning (MobileNetV2) مقابل CNN من الصفر

   python experiments.py grid        # المقارنة (بتاخد دقايق)
   python experiments.py transfer    # Transfer Learning
   python experiments.py             # الاتنين
النتائج: reports/*.csv و reports/*.png و models/letters_mobilenet.pt"""
import sys, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from config import MODELS, REPORTS
from letters_data import load_letters, split, augment
from model import LetterCNN

dev = "cuda" if torch.cuda.is_available() else "cpu"
GRID_N, GRID_EPOCHS = 8000, 5          # حجم العينة وعدد الـ epochs لكل تجربة في المقارنة
FREEZE_EP, FINETUNE_EP = 3, 5          # مراحل Transfer Learning
ACTS = {"relu": nn.ReLU, "leaky_relu": lambda: nn.LeakyReLU(0.01), "elu": nn.ELU, "tanh": nn.Tanh, "swish": nn.SiLU}

def make_opt(name, params):
    return {"sgd": lambda: torch.optim.SGD(params, 1e-2), "momentum": lambda: torch.optim.SGD(params, 1e-2, momentum=.9),
            "adagrad": lambda: torch.optim.Adagrad(params, 1e-2), "rmsprop": lambda: torch.optim.RMSprop(params, 1e-3),
            "adam": lambda: torch.optim.Adam(params, 1e-3)}[name]()

class FlexCNN(nn.Module):               # نفس LetterCNN لكن بـ Activation قابل للتغيير
    def __init__(self, n, act):
        super().__init__(); A, ch, L = ACTS[act], [1, 16, 32, 64, 64], []
        for i in range(4): L += [nn.Conv2d(ch[i], ch[i+1], 3, padding=1), A(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*L)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(.3), nn.Linear(1024, 128), A(), nn.Linear(128, n))
    def forward(self, x): return self.head(self.features(x))

def get_data():
    cache = MODELS / "letters_cache.npz"                # أول مرة بيقرا الصور، بعد كده أسرع بكتير
    if cache.exists(): d = np.load(cache); X, y, classes = torch.tensor(d["X"]), torch.tensor(d["y"]), d["classes"].tolist()
    else: X, y, classes = load_letters(); np.savez(cache, X=X.numpy(), y=y.numpy(), classes=np.array(classes))
    return split(X, y), classes

def evaluate(m, X, y, prep=lambda x: x):
    m.eval(); ok = 0
    with torch.no_grad():
        for i in range(0, len(X), 256): ok += (m(prep(X[i:i+256].to(dev).float() / 255)).argmax(1).cpu() == y[i:i+256]).sum().item()
    return ok / len(X)

def fit(m, opt, tr, va, epochs, bs=128, prep=lambda x: x, aug=False):
    (Xtr, ytr), (Xva, yva), hist = tr, va, []
    for ep in range(epochs):
        m.train(); p = torch.randperm(len(Xtr))
        for i in range(0, len(p), bs):
            b = p[i:i+bs]; xb = Xtr[b].to(dev).float() / 255
            if aug: xb = augment(xb)
            opt.zero_grad(); F.cross_entropy(m(prep(xb)), ytr[b].to(dev)).backward(); opt.step()
        hist.append(evaluate(m, Xva, yva, prep))
    return hist

# ---------------- 1) Activations x Optimizers ----------------
def grid(data, classes):
    (Xtr, ytr), (Xva, yva), _ = data; tr, va = (Xtr[:GRID_N], ytr[:GRID_N]), (Xva[:2000], yva[:2000]); rows, curves = [], {}
    for act in ACTS:
        for opt in ["sgd", "momentum", "adagrad", "rmsprop", "adam"]:
            torch.manual_seed(0); m = FlexCNN(len(classes), act).to(dev); t = time.time()
            h = fit(m, make_opt(opt, m.parameters()), tr, va, GRID_EPOCHS); curves[(act, opt)] = h
            rows.append(dict(activation=act, optimizer=opt, final_val_acc=round(h[-1], 4), seconds=round(time.time() - t, 1)))
            print(rows[-1])
    df = pd.DataFrame(rows); df.to_csv(REPORTS / "act_opt_grid.csv", index=False)
    pv = df.pivot(index="activation", columns="optimizer", values="final_val_acc"); print(pv)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5)); im = ax[0].imshow(pv.values, cmap="viridis")
    ax[0].set_xticks(range(len(pv.columns)), pv.columns); ax[0].set_yticks(range(len(pv.index)), pv.index)
    for (i, j), v in np.ndenumerate(pv.values): ax[0].text(j, i, f"{v:.2f}", ha="center", va="center", color="w")
    ax[0].set_title("Val accuracy (Activation x Optimizer)"); fig.colorbar(im, ax=ax[0])
    for opt in pv.columns: ax[1].plot(range(1, GRID_EPOCHS + 1), curves[("relu", opt)], label=opt)
    ax[1].set_title("ReLU: Optimizers"); ax[1].set_xlabel("epoch"); ax[1].legend()
    for act in pv.index: ax[2].plot(range(1, GRID_EPOCHS + 1), curves[(act, "adam")], label=act)
    ax[2].set_title("Adam: Activations"); ax[2].set_xlabel("epoch"); ax[2].legend()
    plt.tight_layout(); plt.savefig(REPORTS / "act_opt_results.png", dpi=130); print("saved reports/act_opt_results.png")

# ---------------- 2) Transfer Learning ----------------
MEAN = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)
def prep_mn(x):                          # رمادي 64x64 -> 3 قنوات 96x96 + ImageNet normalization
    return (F.interpolate(x.repeat(1, 3, 1, 1), size=96, mode="bilinear", align_corners=False) - MEAN) / STD

def mobilenet(n):
    from torchvision import models
    try: m, tag = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1), "pretrained"
    except Exception as e: print("تعذّر تحميل الأوزان (محتاج إنترنت):", e); m, tag = models.mobilenet_v2(weights=None), "random-init"
    m.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(m.last_channel, n)); return m.to(dev), tag

def latency_ms(m, prep=lambda x: x):
    x = prep(torch.rand(1, 1, 64, 64, device=dev)); m.eval()
    with torch.no_grad():
        for _ in range(5): m(x)
        if dev == "cuda": torch.cuda.synchronize()
        t = time.time()
        for _ in range(30): m(x)
        if dev == "cuda": torch.cuda.synchronize()
    return (time.time() - t) / 30 * 1000

def transfer(data, classes):
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data; torch.manual_seed(0); m, tag = mobilenet(len(classes)); print("MobileNetV2:", tag)
    for p in m.features.parameters(): p.requires_grad = False
    h1 = fit(m, torch.optim.Adam(m.classifier.parameters(), 1e-3), (Xtr, ytr), (Xva, yva), FREEZE_EP, prep=prep_mn, aug=True)
    print("المرحلة 1 (الـ backbone مجمّد):", [round(v, 3) for v in h1])
    for p in m.parameters(): p.requires_grad = True
    h2 = fit(m, torch.optim.Adam(m.parameters(), 1e-4), (Xtr, ytr), (Xva, yva), FINETUNE_EP, prep=prep_mn, aug=True)
    print("المرحلة 2 (Fine-tuning):", [round(v, 3) for v in h2])
    torch.save({"state": m.state_dict(), "classes": classes, "tag": tag}, MODELS / "letters_mobilenet.pt")
    rows = [dict(model=f"MobileNetV2 ({tag})", test_acc=round(evaluate(m, Xte, yte, prep_mn), 4),
                 params=sum(p.numel() for p in m.parameters()), size_mb=round(sum(p.numel() for p in m.parameters()) * 4 / 1e6, 1),
                 ms_per_image=round(latency_ms(m, prep_mn), 2))]
    if (MODELS / "letters.pt").exists():                  # CNN اللي دربه العضو 3 على نفس الـ test set
        s = LetterCNN(len(classes)).to(dev); s.load_state_dict(torch.load(MODELS / "letters.pt", map_location=dev)["state"])
        rows.append(dict(model="CNN from scratch", test_acc=round(evaluate(s, Xte, yte), 4), params=sum(p.numel() for p in s.parameters()),
                         size_mb=round(sum(p.numel() for p in s.parameters()) * 4 / 1e6, 1), ms_per_image=round(latency_ms(s), 2)))
    df = pd.DataFrame(rows); df.to_csv(REPORTS / "scratch_vs_transfer.csv", index=False); print(df.to_string(index=False))
    plt.figure(figsize=(6, 4)); plt.plot(range(1, len(h1 + h2) + 1), h1 + h2, marker="o"); plt.axvline(FREEZE_EP + .5, ls="--", c="gray")
    plt.title("MobileNetV2: frozen (left) -> fine-tune (right)"); plt.xlabel("epoch"); plt.ylabel("val acc"); plt.tight_layout()
    plt.savefig(REPORTS / "transfer_curve.png", dpi=130)

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"; print("device:", dev); data, classes = get_data()
    if what in ("grid", "all"): grid(data, classes)
    if what in ("transfer", "all"): transfer(data, classes)
