"""Haberleşme katmanı simülasyonu (v2) parametreleri.

Tüm değerler GEÇİCİDİR. RF: genel bir 433 MHz İHA telemetri radyosu varsayımı (demo ölçeği
için düşük güç). OPTİK: masaüstü ölçümleri gelene kadar yer tutucu model.
"""

GEOM = dict(
    duration_s=120.0,
    dt_s=0.1,                      # telemetri periyodu (10 Hz)
    leader_speed_mps=15.0,
    altitude_m=100.0,
    # takipçilerin lidere göre ofsetleri (x, y) [m]
    offsets_m={"F1": (-40.0, -40.0), "F2": (-40.0, 40.0), "F3": (-80.0, 0.0)},
)

RF = dict(
    freq_mhz=433.0,
    tx_power_dbm=10.0,             # demo ölçeği: 10 mW
    path_loss_exp=3.0,             # log-distance üssü
    noise_floor_dbm=-118.0,        # ~100 kHz bant + 6 dB gürültü figürü
    shadow_std_db=3.0, shadow_rho=0.95,   # zamanda ilişkili gölgelenme (AR(1), tick başına)
    per_snr50_db=5.0, per_slope_per_db=1.0,   # PER = 1 / (1 + exp(slope * (SNR - SNR50)))
    base_latency_s=0.035, jitter_s=0.010,
    low_snr_extra_latency_s=0.25, low_snr_ref_db=10.0,  # düşük SNR'da yeniden deneme / hız düşürme gecikmesi
    crc_fail_frac=0.2,             # ulaşan paketlerde CRC hatası olasılığı = crc_fail_frac * PER
    clock_offset_std_s=0.002,
)

OPT = dict(
    snr_at_10m_db=35.0,            # YER TUTUCU: masaüstü ölçümüyle değiştirilecek
    lambert_order=20.0,            # ~15° yarı açılı dar huzme
    lux_ref=5000.0,                # ortam ışığı cezası: 10*log10(1 + lux/lux_ref)
    per_snr50_db=6.0, per_slope_per_db=1.2,
    pointing_std_deg=2.0,
    base_latency_s=0.005, jitter_s=0.002,
    beacon_period_s=0.2,           # optik kanal sürekli 5 Hz beacon yayınlar (kullanılabilirlik ölçümü için)
    bh1750_noise_frac=0.05,
)

SEL = dict(
    decision_period_s=0.5,
    first_decision_s=5.0,
    opt_window_s=2.0,              # optik beacon PDR penceresi
    opt_usable_min_pdr=0.8,
    degraded_switch_n=3,           # RF "bozulmuş" art arda bu kadar karar -> optiğe geç (optik uygunsa)
    return_rf_healthy_n=8,         # RF "sağlıklı" art arda bu kadar karar (4 s) -> RF'e dön (histerezis; 4 ile flapping görüldü)
    safe_enter_n=2,                # RF kullanılamaz + optik yok art arda bu kadar -> GÜVENLİ
    # RF "kullanılamaz" sinyali = model "kullanılamaz" VEYA kısa pencere (1 s) kaybı >= bu değer.
    # 0.6, adım 2'de sabit eşik yönteminin doğrulama kümesinde seçtiği loss_short_unu değeridir
    # (results/metrics_full.json). None -> koruma kapalı.
    rf_unusable_loss_short=0.6,
    safe_exit_n=6,                 # RF art arda bu kadar "kullanılamaz değil" ya da optik uygun -> güvenliden çık
)

MSG = dict(
    verify_timeout_s=1.0,          # bu sürede doğrulanmayan paket "geç_ulaştı" sayılır
    verify_proc_s=0.002,
    alert_retry_s=0.5, alert_max_attempts=3,
)

RUNS_PER_SCENARIO = 15
MASTER_SEED = 1203

SCENARIOS = ["normal", "rf_karistirma", "rf_karistirma_optik_yok",
             "uzaklasma", "engel", "hizalama_bozulmasi"]
