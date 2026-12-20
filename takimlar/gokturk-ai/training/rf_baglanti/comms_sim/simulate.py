"""GEM SWARM haberleşme katmanı simülasyonu (v2, Gazebo'suz).

Topoloji: 3 takipçi (F1, F2, F3) -> lider (L). Alıcı ve doğrulayıcı düğüm = lider.
Her takipçi-lider bağlantısı için:
  * RF izleme akışı: 10 Hz, her zaman açık (telemetri). Alıcı öznitelikleri buradan.
  * Optik beacon: 5 Hz, her zaman açık. Optik kullanılabilirlik buradan.
  * Görev mesajları (telemetri + uyarı): seçilen kanaldan; paket kimliğiyle olay logu.
"""
import json
import math
import numpy as np
import pandas as pd

from .config import GEOM, RF, OPT, SEL, MSG, SCENARIOS, RUNS_PER_SCENARIO, MASTER_SEED

FOLLOWERS = ["F1", "F2", "F3"]
STATE_RF, STATE_OPT, STATE_SAFE = "RF", "OPTIK", "GUVENLI"


def logistic_per(snr_db, snr50, slope):
    return 1.0 / (1.0 + np.exp(np.clip(slope * (snr_db - snr50), -50, 50)))


# ---------------------------------------------------------------- senaryo parametreleri
def sample_scenario(sc, rng):
    T = GEOM["duration_s"]
    p = dict(scenario=sc, lux_base=float(rng.uniform(50, 20000)),
             jam=None, opt_block=None, glare=None, obstacle=None, drift=None, misalign=None,
             target=str(rng.choice(FOLLOWERS)), t_alert=float(rng.uniform(15, T - 15)))
    a = float(rng.uniform(30, 60)); d = float(rng.uniform(15, 35))
    if sc == "rf_karistirma":
        p["jam"] = dict(t0=a, t1=a + d, db=float(rng.uniform(35, 55)))     # tüm bağlantılar
        p["lux_base"] = float(rng.uniform(50, 8000))
    elif sc == "rf_karistirma_optik_yok":
        p["jam"] = dict(t0=a, t1=a + d, db=float(rng.uniform(35, 55)))
        g0 = a - float(rng.uniform(0, 5))
        p["glare"] = dict(t0=g0, t1=a + d * float(rng.uniform(0.5, 0.9)), lux=float(rng.uniform(150000, 300000)))
    elif sc == "uzaklasma":
        p["target"] = "F3"
        p["drift"] = dict(t0=float(rng.uniform(15, 25)), t_out=float(rng.uniform(35, 45)),
                          v=float(rng.uniform(40, 55)), hold=float(rng.uniform(5, 15)))
    elif sc == "engel":
        p["obstacle"] = dict(t0=a, t1=a + d, rf_db=float(rng.uniform(15, 30)))
    elif sc == "hizalama_bozulmasi":
        p["misalign"] = dict(t0=a, t1=a + d, deg=float(rng.uniform(18, 40)))
    # Olay mesajı (5. İHA uyarısı) F2'nin kamerasından; bozulmalı senaryolarda yarı yarıya bozulma anına denk gelir
    p["alert_src"] = "F2"
    win = p["jam"] or p["obstacle"] or p["misalign"]
    if p["drift"]:
        dr = p["drift"]; win = dict(t0=dr["t0"] + 10, t1=dr["t0"] + dr["t_out"] + dr["hold"])
    if win and rng.random() < 0.5:
        p["t_alert"] = float(rng.uniform(win["t0"] + 2, win["t1"] - 2))
        p["alert_in_disturbance"] = True
    else:
        p["alert_in_disturbance"] = False
    return p


def in_win(t, w):
    return (t >= w["t0"]) & (t < w["t1"]) if w else np.zeros_like(t, bool)


# ---------------------------------------------------------------- geometri
def trajectories(p, t, rng):
    lx = GEOM["leader_speed_mps"] * t
    ly = 120.0 * np.sin(t / 20.0)
    alt = GEOM["altitude_m"]
    pos = {"L": np.c_[lx, ly, np.full_like(t, alt)]}
    for f, (ox, oy) in GEOM["offsets_m"].items():
        x = lx + ox + rng.normal(0, 1.0, t.size); y = ly + oy + rng.normal(0, 1.0, t.size)
        z = alt + rng.normal(0, 0.5, t.size)
        if p["drift"] and f == p["target"]:
            dr = p["drift"]
            t_back = dr["t0"] + dr["t_out"] + dr["hold"]
            out = np.clip(t - dr["t0"], 0, dr["t_out"])
            back = np.clip(t - t_back, 0, dr["t_out"])
            dist = dr["v"] * (out - back)
            x = x - dist * 0.8; y = y + dist * 0.6
        pos[f] = np.c_[x, y, z]
    return pos


# ---------------------------------------------------------------- kanal durumu (gerçek)
def channel_truth(p, t, pos, f, rng):
    d = np.linalg.norm(pos[f] - pos["L"], axis=1)
    lam = 3e8 / (RF["freq_mhz"] * 1e6)
    pl0 = 20 * math.log10(4 * math.pi / lam)
    shadow = np.zeros(t.size); s = rng.normal(0, RF["shadow_std_db"])
    k = math.sqrt(1 - RF["shadow_rho"] ** 2)
    for i in range(t.size):
        s = RF["shadow_rho"] * s + k * rng.normal(0, RF["shadow_std_db"]); shadow[i] = s
    obst = np.where(in_win(t, p["obstacle"]) & (f == p["target"]), p["obstacle"]["rf_db"] if p["obstacle"] else 0, 0.0)
    pr = RF["tx_power_dbm"] - (pl0 + 10 * RF["path_loss_exp"] * np.log10(np.maximum(d, 1))) + shadow - obst
    jam = np.where(in_win(t, p["jam"]), p["jam"]["db"] if p["jam"] else 0, 0.0)
    noise = 10 * np.log10(10 ** (RF["noise_floor_dbm"] / 10) * (1 + np.where(jam > 0, 10 ** (jam / 10), 0)))
    rf_snr = pr - noise
    rf_per = logistic_per(rf_snr, RF["per_snr50_db"], RF["per_slope_per_db"])
    rf_lat = RF["base_latency_s"] + RF["low_snr_extra_latency_s"] / (1 + np.exp((rf_snr - RF["low_snr_ref_db"]) / 2))

    ang = np.abs(rng.normal(0, OPT["pointing_std_deg"], t.size))
    if p["misalign"] and f == p["target"]:
        w = in_win(t, p["misalign"]); ang = ang + w * p["misalign"]["deg"] * (0.7 + 0.3 * np.sin(t * 1.3)) ** 2
    lux = np.full(t.size, p["lux_base"]) * (1 + 0.05 * np.sin(t / 7))
    if p["glare"]:
        lux = np.where(in_win(t, p["glare"]), p["glare"]["lux"], lux)
    cosang = np.cos(np.radians(np.minimum(ang, 89.9)))
    blocked = in_win(t, p["obstacle"]) & (f == p["target"])
    opt_snr = (OPT["snr_at_10m_db"] - 20 * np.log10(np.maximum(d, 1) / 10.0)
               + OPT["lambert_order"] * 10 * np.log10(cosang) - 10 * np.log10(1 + lux / OPT["lux_ref"]))
    opt_snr = np.where(blocked, -40.0, opt_snr)
    opt_per = logistic_per(opt_snr, OPT["per_snr50_db"], OPT["per_slope_per_db"])
    return pd.DataFrame(dict(t_s=t, link=f"{f}->L", dist_m=d, rf_snr_db=rf_snr, rf_per=rf_per,
                             rf_latency_mean_s=rf_lat, jam_db=jam, rf_obstacle_db=obst,
                             opt_snr_db=opt_snr, opt_per=opt_per, opt_angle_deg=ang,
                             ambient_lux=lux, opt_blocked=blocked))


def draw_packets(t, per, lat_mean, jitter, crc_frac, offset, rng):
    arrive = rng.random(t.size) >= per
    crc_fail = arrive & (rng.random(t.size) < crc_frac * per)
    lat = lat_mean + rng.exponential(jitter, t.size)
    rx = np.where(arrive, t + lat + offset, np.nan)
    return arrive, crc_fail, lat, rx


# ---------------------------------------------------------------- kanal seçimi durum makinesi
def select_channels(rf_pred, opt_usable, loss_short=None, loss_guard=None):
    """Alıcı tarafı kararlarından kanal durumu. Döner: durum listesi ve geçiş nedeni.

    loss_guard: kısa pencere kaybı (alıcı özniteliği loss_rate_short) bu değere ulaşırsa RF,
    model ne derse desin "kullanılamaz" sayılır. None -> koruma kapalı (eski davranış).
    """
    st, out, why = STATE_RF, [], []
    c_deg = c_h = c_o = c_safe = c_nu = 0
    if loss_short is None:
        loss_short = [0.0] * len(rf_pred)
    for rf, ou, ls in zip(rf_pred, opt_usable, loss_short):
        reason = ""
        guard = loss_guard is not None and rf != 2 and ls >= loss_guard - 1e-9
        if guard:
            rf = 2
        c_deg = c_deg + 1 if rf >= 1 else 0
        c_h = c_h + 1 if rf == 0 else 0
        c_o = c_o + 1 if ou else 0
        c_safe = c_safe + 1 if (rf == 2 and not ou) else 0
        c_nu = c_nu + 1 if rf != 2 else 0
        new = st
        if st == STATE_RF:
            if ou and (rf == 2 or (rf == 1 and c_deg >= SEL["degraded_switch_n"])):
                new, reason = STATE_OPT, "RF yetersiz, optik uygun"
            elif c_safe >= SEL["safe_enter_n"]:
                new, reason = STATE_SAFE, "RF kullanılamaz, optik yok"
        elif st == STATE_OPT:
            if c_h >= SEL["return_rf_healthy_n"]:
                new, reason = STATE_RF, "RF yeniden sağlıklı"
            elif not ou and rf != 2:
                new, reason = STATE_RF, "optik kayboldu, RF kullanılabilir"
            elif c_safe >= SEL["safe_enter_n"]:
                new, reason = STATE_SAFE, "RF kullanılamaz, optik yok"
        else:  # GUVENLI
            if c_o >= SEL["safe_exit_n"] and c_h < SEL["safe_exit_n"]:
                new, reason = STATE_OPT, "optik geri geldi"
            elif c_nu >= SEL["safe_exit_n"]:
                new, reason = STATE_RF, "RF geri geldi"
        if new != st:
            c_deg = c_h = c_o = c_safe = c_nu = 0
            if guard:
                reason += " (kayıp koruması)"
        st = new
        out.append(st); why.append(reason)
    return out, why


def verify_status(arrive, crc_fail, lat):
    if not arrive:
        return "ulasmadi"
    if crc_fail:
        return "crc_hatasi"
    if lat > MSG["verify_timeout_s"]:
        return "gec_ulasti"
    return "dogrulandi"


# ---------------------------------------------------------------- bir koşu
def simulate_run(run_id, sc, seed, model, feat_cfg, label_cfg, FeatureExtractor):
    rng = np.random.default_rng(seed)
    p = sample_scenario(sc, rng)
    dt, T = GEOM["dt_s"], GEOM["duration_s"]
    t = np.round(np.arange(0, T, dt), 6)
    pos = trajectories(p, t, rng)
    td = np.arange(SEL["first_decision_s"], T + 1e-9, SEL["decision_period_s"])

    states_rows = []
    for u, xyz in pos.items():
        states_rows.append(pd.DataFrame(dict(run_id=run_id, t_s=t, uav_id=u, x_m=xyz[:, 0], y_m=xyz[:, 1], z_m=xyz[:, 2])))

    truth_l, rfref_l, rfrx_l, beacon_l, dec_l, ev_l = [], [], [], [], [], []
    for f in FOLLOWERS:
        link = f"{f}->L"
        tr = channel_truth(p, t, pos, f, rng); tr.insert(0, "run_id", run_id)
        truth_l.append(tr)
        offset = float(rng.normal(0, RF["clock_offset_std_s"]))

        # RF izleme akışı (= RF üzerindeki telemetri)
        arr, crc, lat, rx = draw_packets(t, tr.rf_per.values, tr.rf_latency_mean_s.values,
                                         RF["jitter_s"], RF["crc_fail_frac"], offset, rng)
        valid = arr & ~crc
        seq = np.arange(t.size)
        rfref_l.append(pd.DataFrame(dict(run_id=run_id, link=link, seq=seq, tx_time_s=t, arrived=arr,
                                         crc_ok=~crc, valid=valid, true_latency_s=np.where(arr, lat, np.nan),
                                         rx_time_s=rx)))
        rxd = pd.DataFrame(dict(run_id=run_id, link=link, seq=seq[valid], tx_ts_s=t[valid], rx_time_s=rx[valid])) \
                .sort_values("rx_time_s")
        rfrx_l.append(rxd)

        # Optik beacon
        bi = np.arange(0, t.size, int(round(OPT["beacon_period_s"] / dt)))
        b_arr, b_crc, b_lat, b_rx = draw_packets(t[bi], tr.opt_per.values[bi],
                                                 np.full(bi.size, OPT["base_latency_s"]), OPT["jitter_s"],
                                                 RF["crc_fail_frac"], offset, rng)
        b_valid = b_arr & ~b_crc
        lux_meas = tr.ambient_lux.values[bi] * (1 + rng.normal(0, OPT["bh1750_noise_frac"], bi.size))
        beacon_l.append(pd.DataFrame(dict(run_id=run_id, link=link, seq=np.arange(bi.size), tx_time_s=t[bi],
                                          valid=b_valid, rx_time_s=np.where(b_valid, b_rx, np.nan),
                                          bh1750_lux=lux_meas)))

        # Karar anları: alıcı öznitelikleri + RF sağlık modeli + optik PDR
        fx = FeatureExtractor(dt, feat_cfg["window_s"], feat_cfg["short_window_s"], feat_cfg["lat_fill_s"],
                              feat_cfg["jitter_fill_s"], feat_cfg["age_clip_s"])
        s_, tx_, rt_ = rxd.seq.values, rxd.tx_ts_s.values, rxd.rx_time_s.values
        i, F = 0, []
        for tk in td:
            while i < len(rt_) and rt_[i] <= tk:
                fx.on_packet(s_[i], tx_[i], rt_[i]); i += 1
            F.append(fx.features(tk))
        F = np.vstack(F)
        rf_pred = model.predict(F)
        b_rx_ok = np.where(b_valid, b_rx, np.inf)
        W = SEL["opt_window_s"]
        opt_pdr = np.array([((b_rx_ok > tk - W) & (b_rx_ok <= tk)).sum() / (W / OPT["beacon_period_s"]) for tk in td])
        opt_pdr = np.minimum(opt_pdr, 1.0)
        opt_usable = opt_pdr >= SEL["opt_usable_min_pdr"]
        lux_at = np.interp(td, t[bi], lux_meas)

        # Referans (gerçek) etiketler — yalnızca değerlendirme
        fresh = valid & (lat <= label_cfg["fresh_latency_s"])
        usable = valid & (lat <= label_cfg["usable_latency_s"])
        ref_rf, ref_opt = [], []
        for tk in td - offset:
            m = (t > tk - label_cfg["horizon_s"]) & (t <= tk)
            fr, ur = fresh[m].mean(), usable[m].mean()
            ref_rf.append(2 if ur < label_cfg["unusable_max_usable_ratio"] else (0 if fr >= label_cfg["healthy_min_fresh_ratio"] else 1))
            mo = (t > tk - W) & (t <= tk)
            ref_opt.append(bool(tr.opt_per.values[mo].mean() <= 0.2))
        ref_rf, ref_opt = np.array(ref_rf), np.array(ref_opt)

        state, why = select_channels(rf_pred, opt_usable,
                                     loss_short=F[:, feat_cfg["names"].index("loss_rate_short")],
                                     loss_guard=SEL["rf_unusable_loss_short"])
        dec = pd.DataFrame(F, columns=feat_cfg["names"])
        dec.insert(0, "t_decision_s", td); dec.insert(0, "link", link); dec.insert(0, "run_id", run_id)
        dec["rf_health_pred"] = rf_pred
        dec["opt_beacon_pdr_2s"] = opt_pdr
        dec["opt_usable"] = opt_usable
        dec["bh1750_lux"] = lux_at
        dec["link_state"] = state
        dec["transition_reason"] = why
        dec["_ref_rf_label"] = ref_rf
        dec["_ref_opt_usable"] = ref_opt
        dec["_ref_both_down"] = (ref_rf == 2) & ~ref_opt
        dec_l.append(dec)

        # Görev telemetrisi: seçim, bir karar periyodu gecikmeyle göndericiye ulaşır
        k_idx = np.searchsorted(td, t, side="left") - 1          # t'den önceki son karar
        st_at = np.array([STATE_RF if k < 0 else state[k] for k in k_idx])
        o_arr, o_crc, o_lat, o_rx = draw_packets(t, tr.opt_per.values,
                                                 np.full(t.size, OPT["base_latency_s"]), OPT["jitter_s"],
                                                 RF["crc_fail_frac"], offset, rng)
        use_opt = st_at == STATE_OPT
        c_arr = np.where(use_opt, o_arr, arr); c_crc = np.where(use_opt, o_crc, crc)
        c_lat = np.where(use_opt, o_lat, lat); c_rx = np.where(use_opt, o_rx, rx)
        status = [verify_status(a, c, l) for a, c, l in zip(c_arr, c_crc, c_lat)]
        ver = np.array(status) == "dogrulandi"
        ev_l.append(pd.DataFrame(dict(
            packet_id=[f"{run_id}|{f}|TLM|{s:05d}" for s in seq], run_id=run_id, src_uav=f, dst="L",
            msg_type="telemetri", attempt=1, t_created_s=t, t_sent_s=t + 0.001,
            channel=np.where(use_opt, "OPTIK", "RF"), link_state=st_at,
            t_received_s=np.where(c_arr & ~c_crc, c_rx, np.nan), verify_status=status,
            t_verified_s=np.where(ver, c_rx + MSG["verify_proc_s"], np.nan))))

        # Olay mesajı: "Ekip dışı İHA görüldü" (örnek uyarı paketi), ideal ACK ile yeniden deneme
        if f == p["alert_src"]:
            pid = f"{run_id}|{f}|ALERT|00001"
            for a in range(MSG["alert_max_attempts"]):
                ts = p["t_alert"] + a * MSG["alert_retry_s"]
                j = min(int(ts / dt), t.size - 1)
                k = np.searchsorted(td, ts, side="left") - 1
                st = STATE_RF if k < 0 else state[k]
                ch = "OPTIK" if st == STATE_OPT else "RF"
                per = tr.opt_per.values[j] if ch == "OPTIK" else tr.rf_per.values[j]
                lm = OPT["base_latency_s"] if ch == "OPTIK" else tr.rf_latency_mean_s.values[j]
                jt = OPT["jitter_s"] if ch == "OPTIK" else RF["jitter_s"]
                aa, cc, ll, rr = draw_packets(np.array([ts]), np.array([per]), np.array([lm]), jt,
                                              RF["crc_fail_frac"], offset, rng)
                stt = verify_status(aa[0], cc[0], ll[0])
                ev_l.append(pd.DataFrame([dict(
                    packet_id=pid, run_id=run_id, src_uav=f, dst="L", msg_type="uyari_ekip_disi_iha",
                    attempt=a + 1, t_created_s=p["t_alert"], t_sent_s=ts + 0.001, channel=ch, link_state=st,
                    t_received_s=rr[0] if (aa[0] and not cc[0]) else np.nan, verify_status=stt,
                    t_verified_s=rr[0] + MSG["verify_proc_s"] if stt == "dogrulandi" else np.nan)]))
                if stt == "dogrulandi":
                    break

    meta = dict(run_id=run_id, scenario=sc, seed=int(seed), params=json.dumps(p))
    return dict(meta=meta, states=pd.concat(states_rows), truth=pd.concat(truth_l), rf_ref=pd.concat(rfref_l),
                rf_rx=pd.concat(rfrx_l), beacons=pd.concat(beacon_l), decisions=pd.concat(dec_l),
                events=pd.concat(ev_l))


def generate_all(model, feat_cfg, label_cfg, FeatureExtractor):
    seeds = np.random.SeedSequence(MASTER_SEED).generate_state(len(SCENARIOS) * RUNS_PER_SCENARIO)
    acc = {k: [] for k in ["meta", "states", "truth", "rf_ref", "rf_rx", "beacons", "decisions", "events"]}
    i = 0
    for sc in SCENARIOS:
        for r in range(RUNS_PER_SCENARIO):
            out = simulate_run(f"{sc}_{r:02d}", sc, int(seeds[i]), model, feat_cfg, label_cfg, FeatureExtractor)
            i += 1
            for k in acc:
                acc[k].append(out[k] if k != "meta" else pd.DataFrame([out[k]]))
    return {k: pd.concat(v, ignore_index=True) for k, v in acc.items()}
