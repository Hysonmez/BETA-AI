#!/usr/bin/env python3
"""DecoyGuard-Edge 3. Aşama: 2-Kare Homografi / Paralaks Doğrulama Modülü.

Bulutlu/gölgesiz havalarda piste boyalı 2B uçak silüetlerini (z = 0) gerçek 3B
hedeflerden ayırt etmek için ardışık iki karede arka plan zemin düzlemini
ORB/AKAZE + RANSAC homografi ile hizalar ve hedef kutusu içindeki paralaks
kaymasını ölçer.

Çıktı bayrakları:
  - 2D_FLAT_DECOY_SUSPECT   : Arka plan hareketi yeterli, ancak hedef kutusu zeminle
                              neredeyse sıfır paralaks üretiyor (2B boyama şüphesi).
  - 3D_STRUCTURE_CONFIRMED  : Hedef kutusu zemin homografisine göre anlamlı perspektif
                              kayması üretiyor (3B yapı onayı).
  - INSUFFICIENT_MOTION     : İki kare arasında yeterli kamera hareketi veya zemin
                              eşleşmesi yok (yanlış alarmı önlemek için nötr sonuç).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ParallaxResult:
    flag: str
    parallax_px: float
    bg_motion_px: float
    bg_inliers: int
    roi_matches: int
    edge_residual: float


class ParallaxChecker:
    """Ardışık iki kare üzerinden 2B boyama vs 3B gerçek yapı paralaks kontrolü."""

    def __init__(
        self,
        detector_type: str = "ORB",
        max_features: int = 800,
        min_bg_inliers: int = 12,
        min_bg_motion_px: float = 2.5,
        parallax_px_threshold: float = 2.2,
        edge_residual_threshold: float = 0.24,
    ) -> None:
        self.detector_type = detector_type.upper()
        self.min_bg_inliers = min_bg_inliers
        self.min_bg_motion_px = min_bg_motion_px
        self.parallax_px_threshold = parallax_px_threshold
        self.edge_residual_threshold = edge_residual_threshold

        if self.detector_type == "AKAZE":
            self.detector = cv2.AKAZE_create()
        else:
            self.detector = cv2.ORB_create(nfeatures=max_features)

        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def _match_descriptors(self, des1: np.ndarray | None, des2: np.ndarray | None) -> list[cv2.DMatch]:
        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            return []
        raw_matches = self.matcher.knnMatch(des1, des2, k=2)
        good: list[cv2.DMatch] = []
        for pair in raw_matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.78 * n.distance:
                    good.append(m)
        return good

    def check(
        self,
        frame_prev: np.ndarray,
        frame_curr: np.ndarray,
        bbox_xyxy: tuple[float, float, float, float],
    ) -> ParallaxResult:
        """İki ardışık kare ve hedef kutusu için paralaks skorunu ve bayrağını hesaplar."""
        h, w = frame_curr.shape[:2]
        x1 = int(np.clip(bbox_xyxy[0], 0, w - 1))
        y1 = int(np.clip(bbox_xyxy[1], 0, h - 1))
        x2 = int(np.clip(bbox_xyxy[2], x1 + 1, w))
        y2 = int(np.clip(bbox_xyxy[3], y1 + 1, h))

        gray_prev = cv2.cvtColor(frame_prev, cv2.COLOR_BGR2GRAY) if frame_prev.ndim == 3 else frame_prev
        gray_curr = cv2.cvtColor(frame_curr, cv2.COLOR_BGR2GRAY) if frame_curr.ndim == 3 else frame_curr

        # 1. Yalnızca arka plan (zemin) maskesi: hedef kutusu dışındaki alan
        bg_mask = np.full((h, w), 255, dtype=np.uint8)
        pad_x = int((x2 - x1) * 0.15)
        pad_y = int((y2 - y1) * 0.15)
        mx1, my1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        mx2, my2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        bg_mask[my1:my2, mx1:mx2] = 0

        kp_prev_bg, des_prev_bg = self.detector.detectAndCompute(gray_prev, bg_mask)
        kp_curr_bg, des_curr_bg = self.detector.detectAndCompute(gray_curr, bg_mask)
        bg_matches = self._match_descriptors(des_prev_bg, des_curr_bg)

        if len(bg_matches) < self.min_bg_inliers:
            return ParallaxResult(
                flag="INSUFFICIENT_MOTION",
                parallax_px=0.0,
                bg_motion_px=0.0,
                bg_inliers=len(bg_matches),
                roi_matches=0,
                edge_residual=0.0,
            )

        pts_prev = np.float32([kp_prev_bg[m.queryIdx].pt for m in bg_matches]).reshape(-1, 1, 2)
        pts_curr = np.float32([kp_curr_bg[m.trainIdx].pt for m in bg_matches]).reshape(-1, 1, 2)

        H, inlier_mask = cv2.findHomography(pts_prev, pts_curr, cv2.RANSAC, 4.0)
        if H is None or inlier_mask is None:
            return ParallaxResult(
                flag="INSUFFICIENT_MOTION",
                parallax_px=0.0,
                bg_motion_px=0.0,
                bg_inliers=0,
                roi_matches=0,
                edge_residual=0.0,
            )

        inliers = inlier_mask.ravel().astype(bool)
        n_inliers = int(inliers.sum())
        if n_inliers < self.min_bg_inliers:
            return ParallaxResult(
                flag="INSUFFICIENT_MOTION",
                parallax_px=0.0,
                bg_motion_px=0.0,
                bg_inliers=n_inliers,
                roi_matches=0,
                edge_residual=0.0,
            )

        # Arka plandaki kamera hareket büyüklüğü (medyan piksel kayması)
        bg_disp = np.linalg.norm(pts_curr[inliers] - pts_prev[inliers], axis=2).ravel()
        bg_motion_px = float(np.median(bg_disp))
        if bg_motion_px < self.min_bg_motion_px:
            return ParallaxResult(
                flag="INSUFFICIENT_MOTION",
                parallax_px=0.0,
                bg_motion_px=round(bg_motion_px, 3),
                bg_inliers=n_inliers,
                roi_matches=0,
                edge_residual=0.0,
            )

        # 2. Hedef kutusu içinde zemin homografisine göre paralaks ölçümü
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        roi_mask[y1:y2, x1:x2] = 255
        kp_prev_roi, des_prev_roi = self.detector.detectAndCompute(gray_prev, roi_mask)
        kp_curr_roi, des_curr_roi = self.detector.detectAndCompute(gray_curr, roi_mask)
        roi_matches = self._match_descriptors(des_prev_roi, des_curr_roi)

        parallax_px = 0.0
        if len(roi_matches) >= 5:
            r_prev = np.float32([kp_prev_roi[m.queryIdx].pt for m in roi_matches]).reshape(-1, 1, 2)
            r_curr = np.float32([kp_curr_roi[m.trainIdx].pt for m in roi_matches]).reshape(-1, 1, 2)
            projected = cv2.perspectiveTransform(r_prev, H)
            errors = np.linalg.norm(r_curr - projected, axis=2).ravel()
            parallax_px = float(np.median(errors))

        # 3. Kenar-temelli hizalanmış ROI artık skoru (düşük dokulu hedeflerde yedek doğrulama)
        warped_prev = cv2.warpPerspective(gray_prev, H, (w, h))
        roi_w = warped_prev[y1:y2, x1:x2]
        roi_c = gray_curr[y1:y2, x1:x2]
        edges_w = cv2.Canny(roi_w, 60, 150) > 0
        edges_c = cv2.Canny(roi_c, 60, 150) > 0
        union = int(np.logical_or(edges_w, edges_c).sum())
        if union > 10:
            inter = int(np.logical_and(edges_w, edges_c).sum())
            edge_residual = float(1.0 - (inter / union))
        else:
            edge_residual = 0.0

        # Karar: yeterli ROI eşleşmesi varsa doğrudan paralaks pikseline, yoksa kenar artığına bak
        if len(roi_matches) >= 5:
            is_3d = parallax_px >= self.parallax_px_threshold
        else:
            is_3d = edge_residual >= self.edge_residual_threshold

        flag = "3D_STRUCTURE_CONFIRMED" if is_3d else "2D_FLAT_DECOY_SUSPECT"
        return ParallaxResult(
            flag=flag,
            parallax_px=round(parallax_px, 3),
            bg_motion_px=round(bg_motion_px, 3),
            bg_inliers=n_inliers,
            roi_matches=len(roi_matches),
            edge_residual=round(edge_residual, 4),
        )
