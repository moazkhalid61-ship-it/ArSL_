"""[العضو 6] تدريب BiLSTM للكلمات.   python train_words.py"""
import numpy as np, torch, torch.nn as nn
from config import MODELS, REPORTS
from model import WordLSTM

dev = "cuda" if torch.cuda.is_available() else "cpu"; D = np.load(MODELS / "words_data.npz")
X, y = torch.tensor(D["Xtrain"]), torch.tensor(D["ytrain"]); Xte, yte = torch.tensor(D["Xtest"]), torch.tensor(D["ytest"])
p = torch.randperm(len(X), generator=torch.Generator().manual_seed(0)); k = int(.85 * len(X))
Xtr, ytr, Xva, yva = X[p[:k]], y[p[:k]], X[p[k:]], y[p[k:]]; n = len(D["wids"])
m, lossf = WordLSTM(n).to(dev), nn.CrossEntropyLoss(); opt = torch.optim.Adam(m.parameters(), 2e-3); best = 0

def pred(X):
    m.eval()
    with torch.no_grad(): return m(X.to(dev)).argmax(1).cpu()

for ep in range(80):
    m.train(); q = torch.randperm(len(Xtr))
    for i in range(0, len(q), 32):
        b = q[i:i+32]; xb = Xtr[b].to(dev); xb = xb + torch.randn_like(xb) * .01     # ضوضاء خفيفة كـ Augmentation
        opt.zero_grad(); l = lossf(m(xb), ytr[b].to(dev)); l.backward(); opt.step()
    va = (pred(Xva) == yva).float().mean().item()
    if va >= best: best = va; torch.save({"state": m.state_dict(), "wids": D["wids"].tolist()}, MODELS / "words.pt")
    if ep % 5 == 4: print(f"epoch {ep+1} loss={l.item():.3f} val_acc={va:.3f}")
m.load_state_dict(torch.load(MODELS / "words.pt")["state"]); pt = pred(Xte)
print("TEST accuracy:", (pt == yte).float().mean().item())
conf = np.zeros((n, n), int)
for t, q in zip(yte.numpy(), pt.numpy()): conf[t, q] += 1
np.savetxt(REPORTS / "words_confusion.csv", conf, fmt="%d", delimiter=",")
