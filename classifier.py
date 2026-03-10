"""
模块4：完整分类模型
职责：把前三个模块组装成一个完整的端到端模型。

数据流：
  (帧序列, 梅尔频谱, 文本token)
       ↓  ↓  ↓
  [视觉编码器] [音频编码器] [文本编码器]
       ↓  ↓  ↓
    (512) (512) (512)
       ↓ [注意力融合] ↓
          (512)
           ↓
      [分类网络]
           ↓
       (num_classes)  各类别概率
"""

"""
模块4：完整分类模型
职责：把前三个模块组装成一个完整的端到端模型。
"""

import torch
import torch.nn as nn
from modules.feature_extractor import VisualEncoder, AudioEncoder, TextEncoder
from modules.fusion import AttentionFusion

CATEGORIES = [
    "ApplyEyeMakeup", "ApplyLipstick", "Archery", "BabyCrawling", "BalanceBeam",
    "BandMarching", "BaseballPitch", "Basketball", "BasketballDunk", "BenchPress",
    "Biking", "Billiards", "BlowDryHair", "BlowingCandles", "BodyWeightSquats",
    "Bowling", "BoxingPunchingBag", "BoxingSpeedBag", "BreastStroke", "BrushingTeeth",
    "CleanAndJerk", "CliffDiving", "CricketBowling", "CricketShot", "CuttingInKitchen",
    "Diving", "Drumming", "Fencing", "FieldHockeyPenalty", "FloorGymnastics",
    "FrisbeeCatch", "FrontCrawl", "GolfSwing", "Haircut", "HammerThrow",
    "Hammering", "HandstandPushups", "HandstandWalking", "HeadMassage", "HighJump",
    "HorseRace", "HorseRiding", "HulaHoop", "IceDancing", "JavelinThrow",
    "JugglingBalls", "JumpRope", "JumpingJack", "Kayaking", "Knitting",
    "LongJump", "Lunges", "MilitaryParade", "Mixing", "MoppingFloor",
    "Nunchucks", "ParallelBars", "PizzaTossing", "PlayingCello", "PlayingDaf",
    "PlayingDhol", "PlayingFlute", "PlayingGuitar", "PlayingPiano", "PlayingSitar",
    "PlayingTabla", "PlayingViolin", "PoleVault", "PommelHorse", "PullUps",
    "Punch", "PushUps", "Rafting", "RockClimbingIndoor", "RopeClimbing",
    "Rowing", "SalsaSpin", "ShavingBeard", "Shotput", "SkateBoarding",
    "Skiing", "Skijet", "SkyDiving", "SoccerJuggling", "SoccerPenalty",
    "StillRings", "SumoWrestling", "Surfing", "Swing", "TableTennisShot",
    "TaiChi", "TennisSwing", "ThrowDiscus", "TrampolineJumping", "Typing",
    "UnevenBars", "VolleyballSpiking", "WalkingWithDog", "WallPushups", "WritingOnBoard",
    "YoYo"
]

NUM_CLASSES = len(CATEGORIES)   # 101


class MultiModalClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, feat_dim=512, freeze_backbone=True):
        super().__init__()
        self.num_classes    = num_classes
        self.visual_encoder = VisualEncoder(output_dim=feat_dim, freeze_backbone=freeze_backbone)
        self.audio_encoder  = AudioEncoder(output_dim=feat_dim)
        self.text_encoder   = TextEncoder(output_dim=feat_dim, freeze_bert=freeze_backbone)
        self.fusion         = AttentionFusion(feat_dim=feat_dim)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, frames, waveforms, input_ids, attention_mask):
        device = frames.device
        v_feat = self.visual_encoder(frames)
        a_feat = self.audio_encoder(waveforms, device)
        t_feat = self.text_encoder(input_ids, attention_mask)
        fused, weights = self.fusion(v_feat, a_feat, t_feat)
        logits = self.classifier(fused)
        return logits, weights

    def predict(self, frames, waveform, input_ids, attention_mask):
        self.eval()
        with torch.no_grad():
            logits, weights = self.forward(frames, [waveform], input_ids, attention_mask)
            probs = torch.softmax(logits, dim=-1)
            confidence, pred_class = probs.max(dim=-1)
        return {
            "pred_class":   pred_class.item(),
            "pred_label":   CATEGORIES[pred_class.item()],
            "confidence":   round(confidence.item() * 100, 2),
            "probs":        probs.squeeze(0).tolist(),
            "attn_weights": {
                "Visual": round(weights[0, 0].item(), 4),
                "Audio":  round(weights[0, 1].item(), 4),
                "Text":   round(weights[0, 2].item(), 4),
            }
        }


def build_model(num_classes=NUM_CLASSES, device="cpu", checkpoint_path=None):
    model = MultiModalClassifier(num_classes=num_classes).to(device)
    if checkpoint_path:
        print(f"[Model] Loading weights: {checkpoint_path}")
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state)
        print("[Model] Weights loaded successfully")
    return model
