"""[العضو 7 + القائد] يحوّل الموديلين لملف web/models.js.   python export_web.py"""
import json, torch
from config import MODELS, LETTERS, IMG, SEQ, FEAT

r = lambda t: [round(float(v), 4) for v in t.flatten()]
a = torch.load(MODELS / "letters.pt"); sd = a["state"]
letters = {"img": IMG, "classes": [dict(id=c, ar=LETTERS[c][0], en=LETTERS[c][1]) for c in a["classes"]],
  "convs": [dict(w=r(sd[f"features.{i}.weight"]), b=r(sd[f"features.{i}.bias"]), cin=sd[f"features.{i}.weight"].shape[1],
                 cout=sd[f"features.{i}.weight"].shape[0]) for i in (0, 3, 6, 9)],
  "fcs": [dict(w=r(sd[f"head.{i}.weight"]), b=r(sd[f"head.{i}.bias"]), nin=sd[f"head.{i}.weight"].shape[1],
               nout=sd[f"head.{i}.weight"].shape[0]) for i in (2, 4)]}
b = torch.load(MODELS / "words.pt"); sd = b["state"]; H = sd["lstm.weight_hh_l0"].shape[1]
meta = json.load(open(MODELS / "words_meta.json", encoding="utf-8"))
d = lambda s: dict(wih=r(sd[f"lstm.weight_ih_l0{s}"]), whh=r(sd[f"lstm.weight_hh_l0{s}"]),
                   b=r(sd[f"lstm.bias_ih_l0{s}"] + sd[f"lstm.bias_hh_l0{s}"]))
words = {"seq": SEQ, "feat": FEAT, "H": H, "fwd": d(""), "bwd": d("_reverse"),
  "fc": dict(w=r(sd["fc.weight"]), b=r(sd["fc.bias"]), nin=2 * H, nout=sd["fc.weight"].shape[0]),
  "classes": [dict(id=w, ar=meta[w]["ar"], en=meta[w]["en"]) for w in b["wids"]]}
open("web/models.js", "w", encoding="utf-8").write("const LETTERS=" + json.dumps(letters, ensure_ascii=False, separators=(",", ":")) +
  ";\nconst WORDS=" + json.dumps(words, ensure_ascii=False, separators=(",", ":")) + ";\n")
print("web/models.js written")
