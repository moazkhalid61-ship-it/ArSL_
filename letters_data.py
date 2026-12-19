"""[العضو 2] تحميل داتا الحروف + التقسيم + الـ Augmentation"""
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from config import LETTERS_DIR, IMG

def load_letters():
    classes = sorted(p.name for p in LETTERS_DIR.iterdir() if p.is_dir()); X, y = [], []
    for i, c in enumerate(classes):
        for f in (LETTERS_DIR / c).iterdir():
            if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                X.append(np.asarray(Image.open(f).convert("L").resize((IMG, IMG)), np.uint8)); y.append(i)
        print(f"{c}: {y.count(i)}")
    return torch.tensor(np.stack(X))[:, None], torch.tensor(y), classes

def split(X, y, seed=0):                      # 80% train / 10% val / 10% test
    p = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed)); a, b = int(.8*len(X)), int(.9*len(X))
    return [(X[p[s]], y[p[s]]) for s in (slice(0, a), slice(a, b), slice(b, None))]

def augment(x):                               # x: float 0..1 على الـ GPU. دوران/تكبير/إزاحة/سطوع (بدون قلب)
    B, d = x.size(0), x.device; r = lambda: torch.rand(B, device=d) - .5
    a, s, tx, ty = r() * .35, 1 + r() * .3, r() * .2, r() * .2
    th = torch.stack([torch.stack([s*a.cos(), -s*a.sin(), tx], 1), torch.stack([s*a.sin(), s*a.cos(), ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    return (x * (1 + r()[:, None, None, None] * .4) + r()[:, None, None, None] * .2).clamp(0, 1)
