"""استخراج الـ features من نقاط MediaPipe (نفس منطق frameFeatures في web/infer.js)"""
import numpy as np
from config import FEAT

POSE_IDS = [0, 11, 12, 13, 14, 15, 16]        # أنف، كتفين، كوعين، رسغين

def frame_features(hands, pose):
    """153 رقم: جسم(21) + إيد1(63) + إيد2(63) + موضع الرسغين من الأنف(6).  لازم تطابق frameFeatures في infer.js"""
    f, nose, sw = np.zeros(FEAT, np.float32), None, 1.0
    if pose is not None:
        p = pose[POSE_IDS]; nose = p[0]; sw = np.linalg.norm(p[1, :2] - p[2, :2]) + 1e-6
        f[:21] = ((p - nose) / sw).flatten()
    for k, h in enumerate(sorted(hands, key=lambda h: h[0, 0])[:2]):
        f[21 + 63*k: 84 + 63*k] = ((h - h[0]) / sw).flatten()
        if nose is not None: f[147 + 3*k: 150 + 3*k] = (h[0] - nose) / sw
    return f
