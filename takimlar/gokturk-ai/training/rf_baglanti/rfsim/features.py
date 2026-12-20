"""Alıcı tarafı akışkan (streaming) öznitelik çıkarıcı.

Eğitimde ve O1 üzerinde AYNI sınıf kullanılmalıdır. Yalnızca alıcının karar anına
kadar gözlemleyebildiği bilgileri kullanır: alınan paketlerin seq numarası, paketin
içindeki gönderici zaman damgası (tx_ts) ve alıcının kendi alım zamanı (rx_time).

Kullanım:
    fx = LinkFeatureExtractor(packet_period_s=0.1)
    fx.on_packet(seq, tx_ts, rx_time)     # her alınan pakette, rx_time sırasıyla
    x = fx.features(t_now)                # her karar anında (paket gelmese de)
"""
from collections import deque
import numpy as np

FEATURE_NAMES = [
    "aoi_s",              # 0
    "since_last_rx_s",    # 1
    "loss_rate_w",        # 2
    "loss_rate_short",    # 3
    "lat_mean_w_s",       # 4
    "lat_p95_w_s",        # 5
    "lat_mean_short_s",   # 6
    "jitter_w_s",         # 7
    "max_seq_gap_w",      # 8
]

FEATURE_DOC = {
    "aoi_s": ("s", "t_now - max(tx_ts) (alınmış paketler). Son geçerli paketin yaşı. SAAT SENKRONU GEREKİR."),
    "since_last_rx_s": ("s", "t_now - son alım zamanı. Yalnızca alıcı saati; senkron gerekmez."),
    "loss_rate_w": ("oran [0,1]", "1 - (pencerede alınan paket sayısı)/(pencere/paket periyodu). Nominal periyot bilinir varsayılır."),
    "loss_rate_short": ("oran [0,1]", "Aynısı, kısa pencere için."),
    "lat_mean_w_s": ("s", "Pencerede alınan paketlerin ortalama tek yönlü gecikmesi rx_time - tx_ts. SENKRON GEREKİR. Paket yoksa lat_fill_s."),
    "lat_p95_w_s": ("s", "Aynı gecikmelerin %95 yüzdeliği (numpy lineer interpolasyon). Paket yoksa lat_fill_s."),
    "lat_mean_short_s": ("s", "Kısa penceredeki ortalama gecikme. Paket yoksa lat_fill_s."),
    "jitter_w_s": ("s", "Alım sırasıyla ardışık paket gecikme farklarının mutlak ortalaması (RFC3550 benzeri). <2 paket: jitter_fill_s."),
    "max_seq_gap_w": ("paket", "Pencerede alınan sıralı seq'ler arasındaki en büyük boşluk - 1. <2 paket: beklenen paket sayısı."),
}


class LinkFeatureExtractor:
    def __init__(self, packet_period_s, window_s=5.0, short_window_s=1.0,
                 lat_fill_s=2.0, jitter_fill_s=0.5, age_clip_s=30.0, t_start=0.0):
        self.T, self.W, self.Ws = packet_period_s, window_s, short_window_s
        self.lat_fill, self.jit_fill, self.clip = lat_fill_s, jitter_fill_s, age_clip_s
        self.t_start = t_start
        self.buf = deque()          # (rx_time, seq, latency)
        self.last_rx = None
        self.max_tx = None

    def on_packet(self, seq, tx_ts, rx_time):
        self.buf.append((rx_time, int(seq), rx_time - tx_ts))
        self.last_rx = rx_time if self.last_rx is None else max(self.last_rx, rx_time)
        self.max_tx = tx_ts if self.max_tx is None else max(self.max_tx, tx_ts)

    def _loss(self, n, span, t_now):
        elapsed = max(min(span, t_now - self.t_start), self.T)
        return float(np.clip(1.0 - n / (elapsed / self.T), 0.0, 1.0)), elapsed / self.T

    def features(self, t_now):
        while self.buf and self.buf[0][0] <= t_now - self.W:
            self.buf.popleft()
        win = [p for p in self.buf if p[0] <= t_now]
        short = [p for p in win if p[0] > t_now - self.Ws]

        ref_age = t_now - self.t_start
        aoi = t_now - self.max_tx if self.max_tx is not None else ref_age
        since = t_now - self.last_rx if self.last_rx is not None else ref_age

        loss_w, exp_w = self._loss(len(win), self.W, t_now)
        loss_s, _ = self._loss(len(short), self.Ws, t_now)

        lats = np.array([p[2] for p in win])
        lats_s = np.array([p[2] for p in short])
        lat_mean = float(lats.mean()) if lats.size else self.lat_fill
        lat_p95 = float(np.percentile(lats, 95)) if lats.size else self.lat_fill
        lat_mean_s = float(lats_s.mean()) if lats_s.size else self.lat_fill
        jitter = float(np.mean(np.abs(np.diff(lats)))) if lats.size >= 2 else self.jit_fill
        if len(win) >= 2:
            seqs = np.unique([p[1] for p in win])
            gap = float(np.max(np.diff(seqs)) - 1) if seqs.size >= 2 else exp_w
        else:
            gap = float(exp_w)

        return np.array([min(aoi, self.clip), min(since, self.clip), loss_w, loss_s,
                         lat_mean, lat_p95, lat_mean_s, jitter, gap], dtype=np.float64)
