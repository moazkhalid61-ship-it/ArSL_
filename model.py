import torch, torch.nn as nn
from config import IMG, FEAT

class LetterCNN(nn.Module):
    """4 x [Conv2D(same) -> ReLU -> MaxPool 2x2] -> Flatten -> Dense -> Dense"""
    def __init__(self, n):
        super().__init__(); ch, L = [1, 16, 32, 64, 64], []
        for i in range(4): L += [nn.Conv2d(ch[i], ch[i+1], 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*L)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(.3), nn.Linear(64 * (IMG // 16) ** 2, 128), nn.ReLU(), nn.Linear(128, n))
    def forward(self, x): return self.head(self.features(x))

class WordLSTM(nn.Module):
    """BiLSTM على تسلسل نقاط اليد والجسم -> Dense"""
    def __init__(self, n, H=64):
        super().__init__(); self.lstm = nn.LSTM(FEAT, H, batch_first=True, bidirectional=True)
        self.drop, self.fc = nn.Dropout(.3), nn.Linear(2 * H, n)
    def forward(self, x):
        _, (h, _) = self.lstm(x); return self.fc(self.drop(torch.cat([h[0], h[1]], 1)))
