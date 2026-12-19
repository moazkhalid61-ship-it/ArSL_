"""[العضو 5] فريمات الكلمات -> نقاط MediaPipe -> words_data.npz.   python extract_keypoints.py"""
import json, urllib.request, numpy as np, cv2, mediapipe as mp, pandas as pd
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
from config import WORDS_DIR, MODELS, LABELS_XLSX, SEQ
from features import frame_features

G = "https://storage.googleapis.com/mediapipe-models/"
TASKS = {"hand_landmarker.task": G + "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
         "pose_landmarker_lite.task": G + "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"}
def arr(lm): return np.array([[l.x, l.y, l.z] for l in lm], np.float32)

if __name__ == "__main__":
    for n, u in TASKS.items():
        if not (MODELS / n).exists(): print("downloading", n); urllib.request.urlretrieve(u, MODELS / n)
    hd = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(MODELS / "hand_landmarker.task")), num_hands=2))
    ps = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(MODELS / "pose_landmarker_lite.task"))))
    wids = sorted(d.name for d in (WORDS_DIR / "train").iterdir() if d.is_dir()); out = {}
    for split in ("train", "test"):
        X, y = [], []
        for ci, w in enumerate(wids):
            vids = sorted(d for d in (WORDS_DIR / split / w).iterdir() if d.is_dir())
            for v in vids:
                fr = sorted(v.glob("*.jpg")); idx = np.linspace(0, len(fr) - 1, SEQ).round().astype(int); seq = []
                for i in idx:
                    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(cv2.imread(str(fr[i])), cv2.COLOR_BGR2RGB))
                    h, p = hd.detect(img).hand_landmarks, ps.detect(img).pose_landmarks
                    seq.append(frame_features([arr(x) for x in h], arr(p[0]) if p else None))
                X.append(np.stack(seq)); y.append(ci)
            print(split, w, len(vids), "videos")
        out[f"X{split}"], out[f"y{split}"] = np.stack(X), np.array(y)
    np.savez_compressed(MODELS / "words_data.npz", wids=np.array(wids), **out)
    meta = {w: {"ar": w, "en": w} for w in wids}
    if LABELS_XLSX.exists():
        df = pd.read_excel(LABELS_XLSX)
        for _, r in df.iterrows():
            k = str(int(r["SignID"])).zfill(4)
            if k in meta: meta[k] = {"ar": r["Sign-Arabic"], "en": r["Sign-English"]}
    json.dump(meta, open(MODELS / "words_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(meta)
