"""Simülasyon verisinin özeti, tutarlılık kontrolleri ve zaman ekseni grafiği."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
D, R = ROOT / "data" / "comms_v2", ROOT / "results" / "comms_v2"
R.mkdir(parents=True, exist_ok=True)
meta = pd.read_csv(D / "runs_meta.csv")
dec = pd.read_csv(D / "decisions.csv.gz")
ev = pd.read_csv(D / "packet_events.csv.gz")
tr = pd.read_csv(D / "link_truth.csv.gz")
sc_of = meta.set_index("run_id").scenario
dec["scenario"] = dec.run_id.map(sc_of); ev["scenario"] = ev.run_id.map(sc_of)
pd.set_option("display.width", 200)
out = {}

# 1) Durum süreleri ve geçişler
frac = dec.groupby("scenario").link_state.value_counts(normalize=True).unstack(fill_value=0).round(3)
dec["prev"] = dec.groupby(["run_id", "link"]).link_state.shift()
trans = dec[dec.prev.notna() & (dec.prev != dec.link_state)]
n_tr = trans.groupby("scenario").size().reindex(frac.index, fill_value=0)
frac["gecis_sayisi/bağlantı"] = (n_tr / dec.groupby("scenario")[["run_id", "link"]].apply(lambda g: g.drop_duplicates().shape[0])).round(2)
# Flapping: 3 s içinde geri dönen geçiş
tt = trans.sort_values(["run_id", "link", "t_decision_s"]).copy()
tt["dt_prev"] = tt.groupby(["run_id", "link"]).t_decision_s.diff()
tt["back"] = tt.link_state == tt.groupby(["run_id", "link"]).prev.shift()
frac["flapping(<3s geri)"] = tt[(tt.dt_prev < 3) & tt.back].groupby("scenario").size().reindex(frac.index, fill_value=0)
print("Durum oranları (karar bazlı) ve geçişler\n", frac)

# 2) Görev telemetrisi doğrulama oranı (duruma göre)
tlm = ev[ev.msg_type == "telemetri"]
v = tlm.groupby(["scenario", "link_state"]).verify_status.apply(lambda s: (s == "dogrulandi").mean()).unstack().round(3)
print("\nTelemetri doğrulanma oranı (gönderim anındaki duruma göre)\n", v)
print("\nDoğrulama durumu dağılımı\n", tlm.verify_status.value_counts())

# 3) Uyarı paketi
al = ev[ev.msg_type == "uyari_ekip_disi_iha"]
last = al.sort_values("attempt").groupby("packet_id").tail(1)
last = last.assign(e2e_s=last.t_verified_s - last.t_created_s)
alert_tab = last.groupby("scenario").agg(uyari=("packet_id", "size"),
                                         dogrulanan=("verify_status", lambda s: int((s == "dogrulandi").sum())),
                                         ort_deneme=("attempt", "mean"), medyan_uctan_uca_s=("e2e_s", "median")).round(3)
print("\nEkip dışı İHA uyarısı\n", alert_tab)

# 4) Model ve seçim tutarlılığı (referansa göre)
cm = pd.crosstab(dec._ref_rf_label, dec.rf_health_pred, rownames=["ref"], colnames=["tahmin"])
print("\nRF sağlık modeli (konuma bağlı yeni veride, yeniden eğitimsiz) karışıklık matrisi\n", cm)
acc = float((dec._ref_rf_label == dec.rf_health_pred).mean())
both = dec._ref_both_down
safe = dec.link_state == "GUVENLI"
print(f"\nRF model doğruluğu (dağılım dışı): {acc:.3f}")
print(f"İki kanal gerçekte kapalı karar sayısı: {both.sum()}, bunların GÜVENLİ'de olanı: {(both & safe).sum()}")
print(f"GÜVENLİ kararların gerçekten iki kanal kapalı olanı: {(both & safe).sum()} / {safe.sum()}")
opt_acc = float((dec.opt_usable == dec._ref_opt_usable).mean())
print(f"Optik kullanılabilirlik kararı - referans uyumu: {opt_acc:.3f}")

frac.to_csv(R / "state_fractions.csv"); v.to_csv(R / "telemetry_verified_by_state.csv")
alert_tab.to_csv(R / "alert_summary.csv"); cm.to_csv(R / "rf_model_confusion_on_v2.csv")
json.dump(dict(rf_model_acc=acc, opt_usable_agreement=opt_acc, both_down=int(both.sum()),
               both_down_in_safe=int((both & safe).sum()), safe_total=int(safe.sum())),
          open(R / "checks.json", "w"), indent=1)

# 5) Zaman ekseni grafiği: karıştırma + optik yok koşusu, en çok durum değiştiren bağlantı
cand = dec[dec.scenario == "rf_karistirma_optik_yok"]
pick = cand.groupby(["run_id", "link"]).link_state.apply(lambda s: s.isin(["GUVENLI"]).sum()).idxmax()
g = cand[(cand.run_id == pick[0]) & (cand.link == pick[1])]
h = tr[(tr.run_id == pick[0]) & (tr.link == pick[1])]
e = tlm[(tlm.run_id == pick[0]) & (tlm.src_uav == pick[1][:2])]
p = json.loads(meta.set_index("run_id").params[pick[0]])
INK, MUTED, GRID, BLUE, ORANGE = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#257de0", "#f47230"
fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1.3, 1, 1]))
for a in ax:
    if p["jam"]: a.axvspan(p["jam"]["t0"], p["jam"]["t1"], color="#9c9c9c", alpha=0.15, lw=0)
    if p["glare"]: a.axvspan(p["glare"]["t0"], p["glare"]["t1"], color="#f2a600", alpha=0.10, lw=0)
    for s in ["top", "right"]: a.spines[s].set_visible(False)
    a.spines["left"].set_color(MUTED); a.spines["bottom"].set_color(MUTED)
    a.tick_params(colors=MUTED); a.grid(axis="y", color=GRID, lw=0.8)
ax[0].plot(h.t_s, h.rf_snr_db, color=BLUE, lw=1.5, label="RF SNR (gerçek)")
ax[0].plot(h.t_s, h.opt_snr_db, color=ORANGE, lw=1.5, label="Optik SNR (gerçek)")
ax[0].set_ylabel("SNR [dB]", color=INK); ax[0].legend(frameon=False, fontsize=9, loc="lower left")
ax[0].set_title(f"{pick[0]} / {pick[1]} — gri: RF karıştırma, sarı: güneş parlaması", loc="left", color=INK, fontsize=11)
smap = {"RF": 2, "OPTIK": 1, "GUVENLI": 0}
ax[1].step(g.t_decision_s, g.link_state.map(smap), where="post", color=INK, lw=2, label="Seçilen durum")
ax[1].step(g.t_decision_s, 2 - g.rf_health_pred, where="post", color=BLUE, lw=1.2, ls="--", label="RF sağlık (2=sağlıklı, 0=kullanılamaz)")
ax[1].set_yticks([0, 1, 2]); ax[1].set_yticklabels(["GÜVENLİ / kullanılamaz", "OPTİK / bozulmuş", "RF / sağlıklı"], color=INK)
ax[1].legend(frameon=False, fontsize=9, loc="lower left")
ax[2].plot(g.t_decision_s, g.opt_beacon_pdr_2s, color=ORANGE, lw=1.5, label="Optik beacon PDR (2 s)")
ax[2].axhline(0.8, color=MUTED, lw=1, ls=":"); ax[2].set_ylim(-0.05, 1.05)
ax[2].legend(frameon=False, fontsize=9, loc="lower left")
roll = (e.verify_status == "dogrulandi").rolling(10, min_periods=1).mean()
ax[3].plot(e.t_created_s, roll, color=INK, lw=1.5, label="Görev telemetrisi doğrulanma oranı (1 s)")
ax[3].plot(g.t_decision_s, g.aoi_s.clip(upper=3) / 3, color=BLUE, lw=1, alpha=0.7, label="RF AoI / 3 s")
ax[3].set_ylim(-0.05, 1.05); ax[3].set_xlabel("Zaman [s]", color=INK); ax[3].legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout(); fig.savefig(R / "timeline_jam_glare.png", dpi=130)
print("grafik:", pick)
