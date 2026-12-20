"""TİD v2 ortak 53-eklem şeması, sınıf tanımları ve veri yapıları.

Bu modül hiçbir MediaPipe veya derin öğrenme kütüphanesine bağımlı değildir;
yalnızca saf Python ve NumPy kullanarak PC ile T3 Gemstone O1 NPU hattı
arasındaki ortak eklem sözleşmesini tanımlar.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

SCHEMA_VERSION: str = "v2.0"

PILOT_CLASSES: tuple[str, ...] = (
    "merhaba",
    "tesekkur",
    "ac",
    "kapat",
    "acil",
    "evet",
    "hayir",
    "bos_bekleme",
)

EXTENDED_NEW_CLASSES: tuple[str, ...] = (
    "lutfen",
    "ozur_dilerim",
    "gunaydin",
    "hos_geldiniz",
    "su",
    "yemek",
    "yardim",
    "doktor",
    "nasilsin",
    "iyi",
    "anladim",
    "bekle",
)

CORE_20_CLASSES: tuple[str, ...] = PILOT_CLASSES + EXTENDED_NEW_CLASSES

DISPLAY_NAMES: dict[str, str] = {
    "merhaba": "Merhaba",
    "tesekkur": "Teşekkür",
    "ac": "Aç",
    "kapat": "Kapat",
    "acil": "Acil",
    "evet": "Evet",
    "hayir": "Hayır",
    "bos_bekleme": "Boş Bekleme",
    "lutfen": "Lütfen",
    "ozur_dilerim": "Özür Dilerim",
    "gunaydin": "Günaydın",
    "hos_geldiniz": "Hoş Geldiniz",
    "su": "Su",
    "yemek": "Yemek",
    "yardim": "Yardım",
    "doktor": "Doktor",
    "nasilsin": "Nasılsın",
    "iyi": "İyi",
    "anladim": "Anladım",
    "bekle": "Bekle",
}


def load_vocab_display_names(vocab_path: Path | None = None) -> dict[str, str]:
    """Merkezi vocab.json dosyasındaki Türkçe görünen adları DISPLAY_NAMES ile birleştirir."""
    merged = dict(DISPLAY_NAMES)
    path = vocab_path or (Path(__file__).resolve().parents[1] / "vocab.json")
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data.get("display_names"), dict):
                for k, v in data["display_names"].items():
                    merged[str(k)] = str(v)
        except Exception:
            pass
    return merged


def get_display_name(
    label: str, display_names: dict[str, str] | None = None
) -> str:
    """Sınıf kodundan kullanıcıya gösterilecek Türkçe etiketi döndürür."""
    if display_names and label in display_names:
        return display_names[label]
    if label in DISPLAY_NAMES:
        return DISPLAY_NAMES[label]
    return label.replace("_", " ").title()


# ---------------------------------------------------------------------------
# 11 Üst Gövde & Baş Eklemi (COCO-17 0..10 ile birebir uyumlu sıra)
# ---------------------------------------------------------------------------
POSE_LANDMARK_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)

# MediaPipe Pose (33 nokta) -> 11 ortak üst gövde/baş slotuna eşleme
MP_POSE_INDICES: tuple[int, ...] = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16)
# YOLOX-S-Pose (COCO-17) -> 11 ortak üst gövde/baş slotuna eşleme
COCO_POSE_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)

POSE_NOSE: int = 0
POSE_LEFT_EYE: int = 1
POSE_RIGHT_EYE: int = 2
POSE_LEFT_EAR: int = 3
POSE_RIGHT_EAR: int = 4
POSE_LEFT_SHOULDER: int = 5
POSE_RIGHT_SHOULDER: int = 6
POSE_LEFT_ELBOW: int = 7
POSE_RIGHT_ELBOW: int = 8
POSE_LEFT_WRIST: int = 9
POSE_RIGHT_WRIST: int = 10

HEAD_SLOTS: tuple[int, ...] = (
    POSE_NOSE,
    POSE_LEFT_EYE,
    POSE_RIGHT_EYE,
    POSE_LEFT_EAR,
    POSE_RIGHT_EAR,
)
ARM_SLOTS: tuple[int, ...] = (
    POSE_LEFT_SHOULDER,
    POSE_RIGHT_SHOULDER,
    POSE_LEFT_ELBOW,
    POSE_RIGHT_ELBOW,
    POSE_LEFT_WRIST,
    POSE_RIGHT_WRIST,
)

HEAD_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (POSE_NOSE, POSE_LEFT_EYE),
    (POSE_NOSE, POSE_RIGHT_EYE),
    (POSE_LEFT_EYE, POSE_LEFT_EAR),
    (POSE_RIGHT_EYE, POSE_RIGHT_EAR),
)

UPPER_BODY_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER),
    (POSE_NOSE, POSE_LEFT_SHOULDER),
    (POSE_NOSE, POSE_RIGHT_SHOULDER),
    (POSE_LEFT_SHOULDER, POSE_LEFT_ELBOW),
    (POSE_LEFT_ELBOW, POSE_LEFT_WRIST),
    (POSE_RIGHT_SHOULDER, POSE_RIGHT_ELBOW),
    (POSE_RIGHT_ELBOW, POSE_RIGHT_WRIST),
)

# ---------------------------------------------------------------------------
# El & Toplam Eklem Sabitleri
# ---------------------------------------------------------------------------
NUM_POSE_LANDMARKS: int = len(POSE_LANDMARK_NAMES)  # 11
NUM_HAND_LANDMARKS: int = 21
NUM_TOTAL_LANDMARKS: int = NUM_POSE_LANDMARKS + 2 * NUM_HAND_LANDMARKS  # 53

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    # Başparmak
    (0, 1), (1, 2), (2, 3), (3, 4),
    # İşaret parmağı
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Orta parmak
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Yüzük parmağı
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Serçe parmak
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Avuç içi bağlantıları
    (5, 9), (9, 13), (13, 17),
)

HAND_KEYPOINT_INDICES: tuple[int, ...] = (0, 4, 8, 12, 16, 20)

# ---------------------------------------------------------------------------
# Zaman-Tabanlı Dizi ve Hareket Kapısı Sözleşme Sabitleri
# ---------------------------------------------------------------------------
TARGET_SEQ_LEN: int = 32
MIN_GESTURE_SEC: float = 0.45
MAX_GESTURE_SEC: float = 2.20
DEFAULT_SLIDING_WINDOW_SEC: float = 1.60
PRE_ROLL_SEC: float = 0.20
SETTLE_SEC: float = 0.25

# ---------------------------------------------------------------------------
# 244-Boyutlu Hareket Özellik Vektörü Dilim Sabitleri
# ---------------------------------------------------------------------------
GLOBAL_XY_DIM: int = NUM_TOTAL_LANDMARKS * 2  # 106
LOCAL_HAND_DIM: int = 2 * (NUM_HAND_LANDMARKS - 1) * 2  # 80
VELOCITY_DIM: int = (NUM_POSE_LANDMARKS + 2 * len(HAND_KEYPOINT_INDICES)) * 2  # 46
RELATIONAL_DIM: int = 12
FEATURE_DIM: int = GLOBAL_XY_DIM + LOCAL_HAND_DIM + VELOCITY_DIM + RELATIONAL_DIM  # 244

FEATURE_SLICES: dict[str, tuple[int, int]] = {
    "global_xy": (0, GLOBAL_XY_DIM),
    "local_hands": (GLOBAL_XY_DIM, GLOBAL_XY_DIM + LOCAL_HAND_DIM),
    "velocity": (
        GLOBAL_XY_DIM + LOCAL_HAND_DIM,
        GLOBAL_XY_DIM + LOCAL_HAND_DIM + VELOCITY_DIM,
    ),
    "relational": (
        GLOBAL_XY_DIM + LOCAL_HAND_DIM + VELOCITY_DIM,
        FEATURE_DIM,
    ),
}


@dataclass
class HandCandidate:
    """Tek bir algılanmış el adayını temsil eder."""

    xyc: np.ndarray  # (21, 3) float32: (x, y, conf)
    handedness_hint: str | None = None  # Kanonik anatomik etiket: "Right" | "Left" | None
    handedness_score: float = 0.0
    det_score: float = 1.0

    def __post_init__(self) -> None:
        arr = np.asarray(self.xyc, dtype=np.float32)
        if arr.shape != (NUM_HAND_LANDMARKS, 3):
            raise ValueError(
                f"HandCandidate.xyc şekli ({NUM_HAND_LANDMARKS}, 3) olmalı, gelen: {arr.shape}"
            )
        self.xyc = arr


@dataclass
class FrameLandmarks:
    """Tek karedeki 53 eklemin standart (aynasız) çıktısı."""

    timestamp_sec: float
    pose_xyc: np.ndarray  # (11, 3) float32
    right_hand_xyc: np.ndarray  # (21, 3) float32
    left_hand_xyc: np.ndarray  # (21, 3) float32
    right_hand_present: bool
    left_hand_present: bool
    right_hand_source: str = "none"
    left_hand_source: str = "none"

    def __post_init__(self) -> None:
        self.pose_xyc = np.asarray(self.pose_xyc, dtype=np.float32)
        self.right_hand_xyc = np.asarray(self.right_hand_xyc, dtype=np.float32)
        self.left_hand_xyc = np.asarray(self.left_hand_xyc, dtype=np.float32)
        if self.pose_xyc.shape != (NUM_POSE_LANDMARKS, 3):
            raise ValueError(
                f"pose_xyc şekli ({NUM_POSE_LANDMARKS}, 3) olmalı, gelen: {self.pose_xyc.shape}"
            )
        if self.right_hand_xyc.shape != (NUM_HAND_LANDMARKS, 3):
            raise ValueError(
                f"right_hand_xyc şekli ({NUM_HAND_LANDMARKS}, 3) olmalı, gelen: {self.right_hand_xyc.shape}"
            )
        if self.left_hand_xyc.shape != (NUM_HAND_LANDMARKS, 3):
            raise ValueError(
                f"left_hand_xyc şekli ({NUM_HAND_LANDMARKS}, 3) olmalı, gelen: {self.left_hand_xyc.shape}"
            )

    def to_53_xyc(self) -> np.ndarray:
        """[pose(11), right_hand(21), left_hand(21)] -> (53, 3) float32 birleşik dizi."""
        return np.concatenate(
            [self.pose_xyc, self.right_hand_xyc, self.left_hand_xyc], axis=0
        ).astype(np.float32)

    def valid_pose_counts(self, conf_thresh: float = 0.15) -> tuple[int, int]:
        """Geçerli (baş_eklem_sayısı, kol_bilek_eklem_sayısı) ikilisini döndürür."""
        head_count = int(
            sum(1 for idx in HEAD_SLOTS if float(self.pose_xyc[idx, 2]) >= conf_thresh)
        )
        arm_count = int(
            sum(1 for idx in ARM_SLOTS if float(self.pose_xyc[idx, 2]) >= conf_thresh)
        )
        return head_count, arm_count
