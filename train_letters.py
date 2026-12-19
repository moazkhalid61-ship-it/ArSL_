"""[العضو 3] تدريب CNN للحروف.   python train_letters.py"""
import numpy as np, torch, torch.nn as nn
from config import MODELS, REPORTS
from letters_data import load_letters, split, augment
from model import LetterCNN

dev = "cuda" if torch.cuda.is_available() else "cpu"; print("device:", dev)
X, y, classes = load_letters(); (Xtr, ytr), (Xva, yva), (Xte, yte) = split(X, y)
m, lossf = LetterCNN(len(classes)).to(dev), nn.CrossEntropyLoss()
opt = torch.optim.Adam(m.parameters(), 1e-3); EP, BS, best = 15, 128, 0

def acc(X, y):
    m.eval(); ok = 0
    with torch.no_grad():
        for i in range(0, len(X), 512): ok += (m(X[i:i+512].to(dev).float()/255).argmax(1).cpu() == y[i:i+512]).sum().item()
    return ok / len(X)

for ep in range(EP):
    m.train(); p = torch.randperm(len(Xtr))
    for i in range(0, len(p), BS):
        b = p[i:i+BS]; xb = augment(Xtr[b].to(dev).float()/255)
        opt.zero_grad(); l = lossf(m(xb), ytr[b].to(dev)); l.backward(); opt.step()
    va = acc(Xva, yva); print(f"epoch {ep+1}/{EP} loss={l.item():.3f} val_acc={va:.4f}")
    if va > best: best = va; torch.save({"state": m.state_dict(), "classes": classes}, MODELS / "letters.pt")

m.load_state_dict(torch.load(MODELS / "letters.pt")["state"]); print("TEST accuracy:", acc(Xte, yte))
conf = np.zeros((len(classes),) * 2, int); m.eval()
with torch.no_grad():
    for i in range(0, len(Xte), 512):
        pr = m(Xte[i:i+512].to(dev).float()/255).argmax(1).cpu().numpy()
        for t, q in zip(yte[i:i+512].numpy(), pr): conf[t, q] += 1
np.savetxt(REPORTS / "letters_confusion.csv", conf, fmt="%d", delimiter=",", header=",".join(classes))
