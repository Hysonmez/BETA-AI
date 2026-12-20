"""Tüm ayarlanabilir parametreler. Görev sınırları GEÇİCİ değerlerdir (raporda belirtilir)."""

SIM = dict(
    packet_period_s=0.1,        # 10 Hz telemetri
    run_duration_s=60.0,
    clock_offset_std_s=0.002,   # alıcı-verici saat ofseti (GNSS/PTP senkron varsayımı)
    runs_per_scenario=40,
    master_seed=2026,
)

FEAT = dict(
    window_s=5.0,               # geçmişe bakan ana pencere
    short_window_s=1.0,         # kısa pencere
    decision_period_s=0.5,      # paket gelmese de bu periyotta karar verilir
    first_decision_s=5.0,       # ilk karar: pencere dolduktan sonra
    lat_fill_s=2.0,             # pencerede paket yoksa gecikme özniteliklerine yazılan değer
    jitter_fill_s=0.5,          # <2 paket varsa jitter'a yazılan değer
    age_clip_s=30.0,            # AoI ve son-alım süresi üst sınırı
)

LABEL = dict(
    horizon_s=1.0,              # etiket ufku: (t-H, t] aralığında üretilen paketler
    fresh_latency_s=0.2,        # "taze" paket gecikme sınırı (GEÇİCİ)
    usable_latency_s=0.5,       # "kullanılabilir" paket gecikme sınırı (GEÇİCİ)
    healthy_min_fresh_ratio=0.9,
    unusable_max_usable_ratio=0.5,
)

CLASSES = {0: "saglikli", 1: "bozulmus", 2: "kullanilamaz"}

SCENARIOS = ["normal", "gecikme_artisi", "tekil_kayip",
             "ardisik_kayip", "tam_kesinti", "kesinti_toparlanma"]
