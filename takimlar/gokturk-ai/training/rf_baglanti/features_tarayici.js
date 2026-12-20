// 3B dünyada (engine.js) kullanılan JavaScript karşılığı. features.py ile aynı tanım; k.rfBuf: {rx, seq, tx, lat} paketleri.
/* RF bağlantı modelinin 9 özniteliği — training/rf_baglanti/features.py ile birebir aynı tanım
   (5 s pencere, 1 s kısa pencere, 0,1 s paket periyodu, boşlukta gecikme 2 s, jitter 0,5 s, yaş sınırı 30 s) */
E.RF9 = ['aoi_s', 'since_last_rx_s', 'loss_rate_w', 'loss_rate_short', 'lat_mean_w_s', 'lat_p95_w_s', 'lat_mean_short_s', 'jitter_w_s', 'max_seq_gap_w'];
E.rfFeat9 = function (k, t) {
  const W5 = 5, WS = 1, T = 0.1, LF = 2.0, JF = 0.5, CL = 30, T0 = 0;
  const win = k.rfBuf.filter((p) => p.rx > t - W5 && p.rx <= t).sort((a, b) => a.rx - b.rx);
  const sh = win.filter((p) => p.rx > t - WS);
  for (const p of win) {
    if (k.mx9 === undefined || p.tx > k.mx9) k.mx9 = p.tx;
    if (k.lr9 === undefined || p.rx > k.lr9) k.lr9 = p.rx;
  }
  const ref = t - T0, aoi = k.mx9 === undefined ? ref : t - k.mx9, since = k.lr9 === undefined ? ref : t - k.lr9;
  const loss = (n, span) => { const el = Math.max(Math.min(span, t - T0), T); return [W.clamp(1 - n / (el / T), 0, 1), el / T]; };
  const [lw, expW] = loss(win.length, W5), [ls] = loss(sh.length, WS);
  const lat = win.map((p) => p.lat), latS = sh.map((p) => p.lat);
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const p95 = (a) => { const b = a.slice().sort((x, y) => x - y), i = (b.length - 1) * 0.95, lo = Math.floor(i), hi = Math.ceil(i); return b[lo] + (b[hi] - b[lo]) * (i - lo); };
  let jit = JF;
  if (lat.length >= 2) { let q = 0; for (let i = 1; i < lat.length; i++) q += Math.abs(lat[i] - lat[i - 1]); jit = q / (lat.length - 1); }
  let gap = expW;
  if (win.length >= 2) {
    const sq = [...new Set(win.map((p) => p.seq))].sort((a, b) => a - b);
    if (sq.length >= 2) { let m = 0; for (let i = 1; i < sq.length; i++) m = Math.max(m, sq[i] - sq[i - 1]); gap = m - 1; }
  }
  return [Math.min(aoi, CL), Math.min(since, CL), lw, ls, lat.length ? mean(lat) : LF, lat.length ? p95(lat) : LF, latS.length ? mean(latS) : LF, jit, gap];
};
