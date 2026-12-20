"""T3-GEM-O1 Sıfır-Bağımlılıklı Canlı Web Paneli (Ses V2 + IMU Çift Aşamalı Doğrulama).

Tamamen Python standart kütüphanesi (`http.server.ThreadingHTTPServer`) + `EszamanliMotor`
ile çalışır; hiçbir CDN veya harici web paketine ihtiyaç duymaz (tam internetsiz kullanım).

Kullanım:
  sudo python3 src/web_panel.py --port 8080
  python3 src/web_panel.py --audio-backend simulate --imu-backend simulate --demo-motor --port 8080
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.donanim import SIM_SENARYOLAR
from src.es_zamanli_motor import EszamanliMotor

INDEX_HTML = r"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>T3-GEM-O1 Çift Aşamalı Doğrulama Paneli</title>
<style>
@layer reset, base, components, utilities;

@layer base {
  :root {
    color-scheme: dark;
    --bg: #0b1018;
    --surface: #121a26;
    --surface-elev: #182233;
    --border: #25334a;
    --border-strong: #354969;
    --text: #edf2f8;
    --text-muted: #98abc4;
    --accent-audio: #38bdf8;
    --accent-voice: #c084fc;
    --accent-imu: #f59e0b;
    --ok: #22c55e;
    --warn: #eab308;
    --crit: #ef4444;
    --info: #06b6d4;
    --font-sans: system-ui, -apple-system, "Segoe UI", Roboto, Ubuntu, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --radius: 12px;
    --radius-sm: 8px;
  }

  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    line-height: 1.45;
  }

  h1, h2, h3, p {
    margin: 0;
  }

  :where(button, a):focus-visible {
    outline: 3px solid var(--accent-audio);
    outline-offset: 2px;
  }
}

@layer components {
  .skip-link {
    position: absolute;
    inset-inline-start: -9999px;
    inset-block-start: 0.5rem;
    background: var(--accent-audio);
    color: #06101b;
    padding: 0.5rem 0.9rem;
    border-radius: var(--radius-sm);
    font-weight: 700;
    z-index: 100;
  }
  .skip-link:focus-visible {
    inset-inline-start: 0.75rem;
  }

  .visually-hidden {
    position: absolute;
    inline-size: 1px;
    block-size: 1px;
    overflow: hidden;
    clip-path: inset(50%);
    white-space: nowrap;
  }

  .topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem 1.25rem;
    padding: 0.9rem 1.25rem;
    background: var(--surface);
    border-block-end: 1px solid var(--border);
  }

  .brand {
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
  }
  .brand h1 {
    font-size: clamp(1.05rem, 1.8vw, 1.35rem);
    letter-spacing: 0.01em;
  }
  .brand-sub {
    color: var(--text-muted);
    font-size: 0.82rem;
  }

  .telemetry {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
  }

  .pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.3rem 0.65rem;
    border-radius: 999px;
    background: var(--surface-elev);
    border: 1px solid var(--border);
    font-family: var(--font-mono);
    font-size: 0.76rem;
    color: var(--text);
    white-space: nowrap;
  }
  .pill.live {
    border-color: var(--ok);
    color: #bbf7d0;
  }
  .pill.warn {
    border-color: var(--warn);
    color: #fef08a;
  }

  .actions {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
  }

  button.btn {
    min-block-size: 36px;
    padding: 0.4rem 0.8rem;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border-strong);
    background: var(--surface-elev);
    color: var(--text);
    font: inherit;
    font-size: 0.84rem;
    font-weight: 600;
    cursor: pointer;
  }
  button.btn:hover:not(:disabled) {
    background: #223047;
    border-color: var(--accent-audio);
  }
  button.btn[aria-pressed="true"] {
    background: #0c4a6e;
    border-color: var(--accent-audio);
    color: #e0f2fe;
  }
  button.btn-rec[aria-pressed="true"] {
    background: #7f1d1d;
    border-color: var(--crit);
    color: #fee2e2;
  }

  main {
    max-inline-size: 1360px;
    margin-inline: auto;
    padding: 1rem 1.25rem 2rem;
    display: flex;
    flex-direction: column;
    gap: 1rem;
  }

  .notice {
    padding: 0.55rem 0.85rem;
    border-radius: var(--radius-sm);
    border: 1px solid #854d0e;
    background: rgba(161, 98, 7, 0.16);
    color: #fde68a;
    font-size: 0.84rem;
  }

  /* Çift Aşamalı Doğrulama Akışı */
  .pipeline {
    display: grid;
    grid-template-columns: minmax(250px, 1fr) auto minmax(250px, 1fr) auto minmax(300px, 1.25fr);
    gap: 0.65rem;
    align-items: stretch;
  }

  .connector {
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--text-muted);
    font-family: var(--font-mono);
    font-size: 1.25rem;
    font-weight: 700;
    user-select: none;
  }
  .connector.active {
    color: var(--ok);
  }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.95rem 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.65rem;
  }
  .card.state-ok {
    border-color: var(--ok);
    box-shadow: 0 0 0 1px rgba(34, 197, 94, 0.25);
  }
  .card.state-warn {
    border-color: var(--warn);
    box-shadow: 0 0 0 1px rgba(234, 179, 8, 0.25);
  }
  .card.state-crit {
    border-color: var(--crit);
    background: linear-gradient(180deg, rgba(127, 29, 29, 0.35), var(--surface));
    box-shadow: 0 0 0 2px rgba(239, 68, 68, 0.35);
  }
  .card.state-block {
    border-color: var(--info);
    background: linear-gradient(180deg, rgba(8, 145, 178, 0.2), var(--surface));
  }

  .card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
  }
  .card-head h2 {
    font-size: 0.96rem;
    font-weight: 700;
  }

  .badge {
    display: inline-flex;
    align-items: center;
    padding: 0.2rem 0.55rem;
    border-radius: 6px;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    background: var(--surface-elev);
    border: 1px solid var(--border-strong);
    color: var(--text-muted);
  }
  .badge.ok { background: rgba(34, 197, 94, 0.18); border-color: var(--ok); color: #86efac; }
  .badge.warn { background: rgba(234, 179, 8, 0.18); border-color: var(--warn); color: #fde047; }
  .badge.crit { background: rgba(239, 68, 68, 0.28); border-color: var(--crit); color: #fecaca; }
  .badge.info { background: rgba(6, 182, 212, 0.2); border-color: var(--info); color: #67e8f9; }

  .big-metric {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.5rem;
  }
  .big-value {
    font-family: var(--font-mono);
    font-size: 1.75rem;
    font-weight: 800;
    line-height: 1.1;
  }
  .big-label {
    color: var(--text-muted);
    font-size: 0.82rem;
  }

  .meter {
    inline-size: 100%;
    block-size: 10px;
    background: #090e15;
    border: 1px solid var(--border);
    border-radius: 999px;
    overflow: hidden;
  }
  .meter > span {
    display: block;
    block-size: 100%;
    background: var(--accent-audio);
    transition: inline-size 160ms linear;
  }
  .meter.voice > span { background: var(--accent-voice); }
  .meter.imu > span { background: var(--accent-imu); }
  .meter.crit > span { background: linear-gradient(90deg, #f97316, #ef4444); }
  .meter.ok > span { background: var(--ok); }
  .meter.slim { block-size: 6px; }

  .kv-row {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.45rem;
  }
  .kv {
    padding: 0.45rem 0.6rem;
    background: rgba(9, 14, 21, 0.55);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    font-size: 0.78rem;
  }
  .kv-k {
    color: var(--text-muted);
    display: block;
    font-size: 0.7rem;
  }
  .kv-v {
    font-family: var(--font-mono);
    font-weight: 700;
    font-size: 0.84rem;
  }

  .verdict-title {
    font-size: clamp(1.1rem, 2vw, 1.4rem);
    font-weight: 800;
    letter-spacing: 0.01em;
  }
  .verdict-desc {
    color: var(--text-muted);
    font-size: 0.86rem;
  }

  .grid-2 {
    display: grid;
    grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
    gap: 1rem;
  }

  canvas#sync-canvas {
    inline-size: 100%;
    block-size: 190px;
    display: block;
    background: #080d14;
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
  }

  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 0.85rem;
    font-size: 0.76rem;
    color: var(--text-muted);
  }
  .legend i {
    display: inline-block;
    inline-size: 10px;
    block-size: 10px;
    border-radius: 3px;
    margin-inline-end: 0.35rem;
    vertical-align: middle;
  }

  .cls-grid {
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
  }
  .cls-group-label {
    font-size: 0.74rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-block-start: 0.25rem;
  }
  .cls-row {
    display: grid;
    grid-template-columns: 155px 1fr 56px;
    align-items: center;
    gap: 0.55rem;
    font-size: 0.82rem;
  }
  .cls-name {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .cls-pct {
    font-family: var(--font-mono);
    text-align: end;
    font-size: 0.78rem;
    color: var(--text-muted);
  }

  .scenario-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
  }

  .table-wrap {
    overflow-x: auto;
  }
  table {
    inline-size: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
  }
  caption {
    text-align: start;
    color: var(--text-muted);
    font-size: 0.8rem;
    margin-block-end: 0.45rem;
  }
  th, td {
    padding: 0.45rem 0.6rem;
    border-block-end: 1px solid var(--border);
    text-align: start;
    white-space: nowrap;
  }
  th {
    color: var(--text-muted);
    font-weight: 600;
    font-size: 0.76rem;
  }
  td.mono {
    font-family: var(--font-mono);
  }

  footer {
    max-inline-size: 1360px;
    margin-inline: auto;
    padding: 0 1.25rem 1.5rem;
    color: var(--text-muted);
    font-size: 0.78rem;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.5rem;
  }

  @media (max-width: 1060px) {
    .pipeline {
      grid-template-columns: 1fr;
    }
    .connector {
      transform: rotate(90deg);
      min-block-size: 18px;
    }
    .grid-2 {
      grid-template-columns: 1fr;
    }
  }

  @media (prefers-reduced-motion: reduce) {
    .meter > span {
      transition: none;
    }
  }
}
</style>
</head>
<body>
<a href="#main-content" class="skip-link">Ana içeriğe atla</a>

<header class="topbar">
  <div class="brand">
    <h1>T3-GEM-O1 · Ses V2 + IMU Çift Aşamalı Doğrulama Paneli</h1>
    <p class="brand-sub">8 sınıflı V2 akustik analiz (16 kHz / 3 sn) + ICM-20948 sismik darbe analizi (225 Hz / 2 sn) eşzamanlı yürütme</p>
  </div>
  <div class="telemetry">
    <span class="pill live" id="pill-conn">BAĞLANIYOR</span>
    <span class="pill" id="pill-sync">Δt: -- ms</span>
    <span class="pill" id="pill-par">Paralel: -- ms</span>
    <span class="pill" id="pill-prov">SES: -- · IMU: --</span>
  </div>
  <div class="actions">
    <button type="button" class="btn" id="btn-calib">Ortam Kalibre (3sn)</button>
    <button type="button" class="btn btn-rec" id="btn-rec" aria-pressed="false">Kayıt: Kapalı</button>
    <button type="button" class="btn" id="btn-reset">Sıfırla</button>
  </div>
</header>

<main id="main-content">
  <div id="aria-polite" class="visually-hidden" aria-live="polite" aria-atomic="true"></div>
  <div id="aria-alert" class="visually-hidden" role="alert" aria-atomic="true"></div>
  <p class="notice" id="notice-bar" hidden></p>

  <section aria-labelledby="pipeline-heading">
    <h2 id="pipeline-heading" class="visually-hidden">Çift Aşamalı Doğrulama Akışı</h2>
    <div class="pipeline">
      <!-- Aşama 1A -->
      <article class="card" id="card-ses">
        <div class="card-head">
          <h2>Aşama 1A · Ses V2 (8 Sınıf)</h2>
          <span class="badge" id="badge-ses">BEKLİYOR</span>
        </div>
        <div class="big-metric">
          <span class="big-value" id="val-ses-score">%0.0</span>
          <span class="big-label" id="val-ses-cls">Çevresel Gürültü</span>
        </div>
        <div class="meter voice" role="progressbar" aria-label="Ses V2 insan sesi skoru" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" id="bar-ses-wrap">
          <span id="bar-ses" style="inline-size: 0%"></span>
        </div>
        <div class="kv-row">
          <div class="kv"><span class="kv-k">Sessizlik Kapısı</span><span class="kv-v" id="kv-ses-gate">--</span></div>
          <div class="kv"><span class="kv-k">Ardışık İsabet</span><span class="kv-v" id="kv-ses-hits">0</span></div>
          <div class="kv"><span class="kv-k">Gecikme</span><span class="kv-v" id="kv-ses-ms">-- ms</span></div>
          <div class="kv"><span class="kv-k">Korelasyon Tutma</span><span class="kv-v" id="kv-ses-hold">0.0 sn</span></div>
        </div>
        <div class="meter slim voice"><span id="bar-ses-hold" style="inline-size: 0%"></span></div>
      </article>

      <div class="connector" id="conn-1" aria-hidden="true">+</div>

      <!-- Aşama 1B -->
      <article class="card" id="card-imu">
        <div class="card-head">
          <h2>Aşama 1B · IMU Sismik (225 Hz)</h2>
          <span class="badge" id="badge-imu">BEKLİYOR</span>
        </div>
        <div class="big-metric">
          <span class="big-value" id="val-imu-score">%0.0</span>
          <span class="big-label" id="val-imu-rhythm">Ritim: Hayır</span>
        </div>
        <div class="meter imu" role="progressbar" aria-label="IMU darbe olasılığı" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" id="bar-imu-wrap">
          <span id="bar-imu" style="inline-size: 0%"></span>
        </div>
        <div class="kv-row">
          <div class="kv"><span class="kv-k">Hareket Kapısı</span><span class="kv-v" id="kv-imu-gate">--</span></div>
          <div class="kv"><span class="kv-k">Ritim Frekansı</span><span class="kv-v" id="kv-imu-hz">0.00 Hz</span></div>
          <div class="kv"><span class="kv-k">Ritim Skoru / Tepe</span><span class="kv-v" id="kv-imu-rscore">0.00 / 0</span></div>
          <div class="kv"><span class="kv-k">Korelasyon Tutma</span><span class="kv-v" id="kv-imu-hold">0.0 sn</span></div>
        </div>
        <div class="meter slim imu"><span id="bar-imu-hold" style="inline-size: 0%"></span></div>
      </article>

      <div class="connector" id="conn-2" aria-hidden="true">⇒</div>

      <!-- Aşama 2 -->
      <article class="card" id="card-stage2">
        <div class="card-head">
          <h2>Aşama 2 · Birleşik Doğrulama Kararı</h2>
          <span class="badge" id="badge-stage2">AŞAMA 0</span>
        </div>
        <p class="verdict-title" id="verdict-title">ARKA_PLAN</p>
        <div class="big-metric">
          <span class="big-value" id="val-fused">%0.0</span>
          <span class="big-label" id="val-corr">Bayesyen Güven · YOK</span>
        </div>
        <div class="meter ok" role="progressbar" aria-label="Birleşik Bayesyen güven" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" id="bar-fused-wrap">
          <span id="bar-fused" style="inline-size: 0%"></span>
        </div>
        <p class="verdict-desc" id="verdict-desc">Sensör verileri bekleniyor...</p>
        <div class="kv-row">
          <div class="kv"><span class="kv-k">Öncelik</span><span class="kv-v" id="kv-prio">YOK</span></div>
          <div class="kv"><span class="kv-k">Korelasyon Farkı</span><span class="kv-v" id="kv-kdiff">0.0 sn</span></div>
        </div>
      </article>
    </div>
  </section>

  <!-- Simülasyon Senaryoları (yalnız simulate modunda görünür) -->
  <section class="card" id="scenario-card" hidden>
    <div class="card-head">
      <h2>Simülasyon Test Senaryoları</h2>
      <span class="badge info">CANLI BENZETİM</span>
    </div>
    <div class="scenario-bar" id="scenario-buttons"></div>
  </section>

  <!-- Eşzamanlı Dalga + V2 8 Sınıf Matrisi -->
  <section class="grid-2">
    <article class="card">
      <div class="card-head">
        <h2>Eşzamanlı Ses RMS &amp; IMU Titreşim Grafiği</h2>
        <span class="badge" id="badge-sync-chart">Canlı</span>
      </div>
      <canvas id="sync-canvas" width="760" height="190" aria-label="Eşzamanlı Ses RMS ve IMU titreşim zaman grafiği"></canvas>
      <div class="legend">
        <span><i style="background: var(--accent-audio)"></i>Ses V2 RMS</span>
        <span><i style="background: var(--accent-imu)"></i>IMU 5 Hz HPF Enerji</span>
        <span><i style="background: rgba(239, 68, 68, 0.55)"></i>Aşama 2 Onay Bölgesi</span>
        <span><i style="background: rgba(234, 179, 8, 0.45)"></i>Aşama 1 Ön Tespit</span>
      </div>
    </article>

    <article class="card">
      <div class="card-head">
        <h2>Ses V2 · 8 Sınıf Olasılık Dağılımı</h2>
        <span class="badge" id="badge-bg-filter">V2 Saf</span>
      </div>
      <div class="cls-grid" id="cls-grid"></div>
    </article>
  </section>

  <!-- Son Olaylar Tablosu -->
  <section class="card">
    <div class="card-head">
      <h2>Son Doğrulama Olayları</h2>
      <span class="badge" id="badge-ev-count">0 kayıt</span>
    </div>
    <div class="table-wrap">
      <table>
        <caption>Ses V2 ve IMU eşzamanlı değerlendirme geçmişi</caption>
        <thead>
          <tr>
            <th scope="col">Saat</th>
            <th scope="col">Aşama</th>
            <th scope="col">Olay</th>
            <th scope="col">Öncelik</th>
            <th scope="col">Mod</th>
            <th scope="col">Δt (ms)</th>
            <th scope="col">Güven</th>
          </tr>
        </thead>
        <tbody id="events-tbody">
          <tr><td colspan="7" style="color: var(--text-muted)">Henüz alarm olayı yok.</td></tr>
        </tbody>
      </table>
    </div>
  </section>
</main>

<footer>
  <span>T3 Gemstone O1 · Offline Yerel İzleme Arayüzü (Zero External Dependencies)</span>
  <span id="footer-uptime">Çalışma süresi: 0.0 sn</span>
</footer>

<script>
(() => {
  "use strict";

  const SCENARIO_LABELS = {
    otomatik_dongu: "Otomatik Döngü",
    cift_dogrulama: "Eşzamanlı Çift Doğrulama",
    sadece_ses: "Sadece Ses V2",
    sadece_imu: "Sadece IMU Darbe",
    gurultu: "Ortam Gürültüsü",
    hareketli: "Cihaz Hareketli",
  };

  const CLS_ORDER = [
    { idx: 0, label: "Yardım Çağrısı", group: "human", color: "#c084fc" },
    { idx: 1, label: "Zayıf Ses", group: "human", color: "#a855f7" },
    { idx: 2, label: "İnilti", group: "human", color: "#eab308" },
    { idx: 3, label: "Çığlık", group: "human", color: "#ef4444" },
    { idx: 4, label: "Ağlama", group: "human", color: "#f59e0b" },
    { idx: 5, label: "Nefes", group: "human", color: "#38bdf8" },
    { idx: 6, label: "Yardım Dışı Konuşma", group: "bg", color: "#64748b" },
    { idx: 7, label: "Çevresel Gürültü", group: "bg", color: "#22c55e" },
  ];

  const clsGrid = document.getElementById("cls-grid");
  const clsBarEls = [];
  const clsPctEls = [];

  function buildClassRows() {
    const hLab = document.createElement("div");
    hLab.className = "cls-group-label";
    hLab.textContent = "İnsan / Kazazede Sınıfları (6)";
    clsGrid.appendChild(hLab);

    CLS_ORDER.forEach((item, pos) => {
      if (pos === 6) {
        const bLab = document.createElement("div");
        bLab.className = "cls-group-label";
        bLab.textContent = "Arka Plan / Eleme Sınıfları (2)";
        clsGrid.appendChild(bLab);
      }
      const row = document.createElement("div");
      row.className = "cls-row";
      const name = document.createElement("span");
      name.className = "cls-name";
      name.textContent = item.label;
      const meter = document.createElement("div");
      meter.className = "meter slim";
      const fill = document.createElement("span");
      fill.style.background = item.color;
      fill.style.inlineSize = "0%";
      meter.appendChild(fill);
      const pct = document.createElement("span");
      pct.className = "cls-pct";
      pct.textContent = "%0.0";
      row.append(name, meter, pct);
      clsGrid.appendChild(row);
      clsBarEls[item.idx] = fill;
      clsPctEls[item.idx] = pct;
    });
  }
  buildClassRows();

  let lastVerdict = "";
  let scenariosBuilt = false;

  function setBadge(el, text, cls) {
    el.textContent = text;
    el.className = "badge" + (cls ? " " + cls : "");
  }

  function setMeter(wrapId, fillId, pct) {
    const v = Math.max(0, Math.min(100, pct));
    document.getElementById(fillId).style.inlineSize = v.toFixed(1) + "%";
    const w = document.getElementById(wrapId);
    if (w) w.setAttribute("aria-valuenow", String(Math.round(v)));
  }

  function buildScenarios(list, active) {
    const card = document.getElementById("scenario-card");
    const box = document.getElementById("scenario-buttons");
    card.hidden = false;
    if (!scenariosBuilt) {
      box.innerHTML = "";
      list.forEach((sc) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "btn";
        b.dataset.sc = sc;
        b.textContent = SCENARIO_LABELS[sc] || sc;
        b.addEventListener("click", () => sendAction("scenario", sc));
        box.appendChild(b);
      });
      scenariosBuilt = true;
    }
    box.querySelectorAll("button").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.sc === active));
    });
  }

  function drawChart(sesSeri, imuSeri, stageSeri) {
    const canvas = document.getElementById("sync-canvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    ctx.fillStyle = "#080d14";
    ctx.fillRect(0, 0, W, H);

    // Arka plan aşama bantları
    const n = Math.max(sesSeri.length, imuSeri.length, 2);
    const stepX = W / Math.max(1, n - 1);
    for (let i = 0; i < stageSeri.length; i++) {
      const st = stageSeri[i];
      if (st === 2) {
        ctx.fillStyle = "rgba(239, 68, 68, 0.20)";
        ctx.fillRect(i * stepX - stepX * 0.5, 0, stepX + 1, H);
      } else if (st === 1) {
        ctx.fillStyle = "rgba(234, 179, 8, 0.11)";
        ctx.fillRect(i * stepX - stepX * 0.5, 0, stepX + 1, H);
      }
    }

    // Izgara
    ctx.strokeStyle = "rgba(53, 73, 105, 0.35)";
    ctx.lineWidth = 1;
    for (let g = 1; g < 4; g++) {
      const y = (H / 4) * g;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }

    const drawLine = (arr, maxFloor, color, baseY, ampH) => {
      if (!arr || arr.length < 2) return;
      const maxV = Math.max(maxFloor, ...arr);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      arr.forEach((val, idx) => {
        const x = (idx / (arr.length - 1)) * W;
        const y = baseY - (Math.max(0, val) / maxV) * ampH;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };

    drawLine(sesSeri, 0.04, "#38bdf8", H * 0.46, H * 0.38);
    drawLine(imuSeri, 0.02, "#f59e0b", H * 0.94, H * 0.38);
  }

  function render(d) {
    if (!d || !d.fuzyon) return;
    const f = d.fuzyon;
    const a1s = f.asama1_ses || {};
    const a1i = f.asama1_imu || {};
    const kapi = d.kapi || {};
    const ritim = d.ritim || {};
    const pencere = Math.max(1, Number(d.korelasyon_pencere_sn || 6));

    // Top telemetry
    const connPill = document.getElementById("pill-conn");
    if (d.kalib_kalan_sn > 0) {
      connPill.textContent = "KALİBRE " + d.kalib_kalan_sn.toFixed(1) + "s";
      connPill.className = "pill warn";
    } else {
      connPill.textContent = "CANLI · EŞZAMANLI";
      connPill.className = "pill live";
    }
    document.getElementById("pill-sync").textContent = "Δt: " + Number(d.senkron_fark_ms || 0).toFixed(1) + " ms";
    document.getElementById("pill-par").textContent = "Paralel: " + Number(d.paralel_dongu_ms || 0).toFixed(1) + " ms";
    const provKisa = (p) => String(p || "").includes("TIDL") ? "C7x" : (String(p || "").includes("DEMO") ? "DEMO" : "CPU");
    document.getElementById("pill-prov").textContent = "SES: " + provKisa(d.ses_provider) + " · IMU: " + provKisa(d.imu_provider);

    const recBtn = document.getElementById("btn-rec");
    recBtn.setAttribute("aria-pressed", String(Boolean(d.kayit_acik)));
    recBtn.textContent = d.kayit_acik ? "Kayıt: Açık" : "Kayıt: Kapalı";

    const notice = document.getElementById("notice-bar");
    if (d.uyari_satiri) {
      notice.hidden = false;
      notice.textContent = d.uyari_satiri;
    } else {
      notice.hidden = true;
    }

    // Aşama 1A: Ses V2
    const sesPct = Number(d.ses_insan_skoru || 0) * 100;
    document.getElementById("val-ses-score").textContent = "%" + sesPct.toFixed(1);
    document.getElementById("val-ses-cls").textContent = d.ses_arkaplan_baskin ? "Arka Plan Baskın" : (d.ses_en_yuksek_insan_tr || "-");
    setMeter("bar-ses-wrap", "bar-ses", sesPct);
    const sBadgeCls = a1s.durum === "ONAYLANDI" ? "ok" : (a1s.durum === "ADAY" ? "warn" : (a1s.durum === "GURULTU_ELENDI" ? "info" : ""));
    setBadge(document.getElementById("badge-ses"), a1s.durum || "YOK", sBadgeCls);
    document.getElementById("card-ses").className = "card" + (a1s.onay ? " state-ok" : (a1s.durum === "ADAY" ? " state-warn" : ""));
    document.getElementById("kv-ses-gate").textContent = kapi.ses_aktif ? "AÇIK" : "SESSİZ";
    document.getElementById("kv-ses-hits").textContent = String(a1s.ardisik_isabet || 0);
    document.getElementById("kv-ses-ms").textContent = Number(d.ses_toplam_ms || 0).toFixed(1) + " ms";
    const sHold = Number(a1s.tutma_kalan_sn || 0);
    document.getElementById("kv-ses-hold").textContent = sHold.toFixed(1) + " sn";
    document.getElementById("bar-ses-hold").style.inlineSize = Math.min(100, (sHold / pencere) * 100).toFixed(1) + "%";

    // Aşama 1B: IMU
    const imuPct = Number(d.imu_ema_prob || 0) * 100;
    document.getElementById("val-imu-score").textContent = "%" + imuPct.toFixed(1);
    document.getElementById("val-imu-rhythm").textContent = ritim.is_rhythmic ? "Ritim: EVET" : "Ritim: Hayır";
    setMeter("bar-imu-wrap", "bar-imu", imuPct);
    const iBadgeCls = a1i.durum === "ONAYLANDI" ? "ok" : (a1i.durum === "HAREKET_BLOK" ? "crit" : (a1i.durum === "ADAY" ? "warn" : ""));
    setBadge(document.getElementById("badge-imu"), a1i.durum || "YOK", iBadgeCls);
    document.getElementById("card-imu").className = "card" + (a1i.durum === "HAREKET_BLOK" ? " state-block" : (a1i.onay ? " state-ok" : (a1i.durum === "ADAY" ? " state-warn" : "")));
    document.getElementById("kv-imu-gate").textContent = d.cihaz_hareketli ? "HAREKETLİ" : "SABİT";
    document.getElementById("kv-imu-hz").textContent = Number(ritim.estimated_hz || 0).toFixed(2) + " Hz";
    document.getElementById("kv-imu-rscore").textContent = Number(ritim.rhythm_score || 0).toFixed(2) + " / " + String(ritim.num_peaks || 0);
    const iHold = Number(a1i.tutma_kalan_sn || 0);
    document.getElementById("kv-imu-hold").textContent = iHold.toFixed(1) + " sn";
    document.getElementById("bar-imu-hold").style.inlineSize = Math.min(100, (iHold / pencere) * 100).toFixed(1) + "%";

    // Bağlayıcılar
    document.getElementById("conn-1").className = "connector" + (a1s.onay && a1i.onay ? " active" : "");
    document.getElementById("conn-2").className = "connector" + (f.asama2_onay ? " active" : "");

    // Aşama 2: Birleşik Sonuç
    const c2 = document.getElementById("card-stage2");
    const fusedPct = Number(f.guven || 0) * 100;
    const fWrap = document.getElementById("bar-fused-wrap");
    if (f.oncelik === "KRITIK") {
      c2.className = "card state-crit";
      setBadge(document.getElementById("badge-stage2"), "AŞAMA 2 · ONAYLANDI", "crit");
      fWrap.className = "meter crit";
    } else if (f.oncelik === "YUKSEK" || f.oncelik === "ORTA") {
      c2.className = "card state-warn";
      setBadge(document.getElementById("badge-stage2"), "AŞAMA " + f.asama + " · BEKLEMEDE", "warn");
      fWrap.className = "meter imu";
    } else if (f.olay === "CIHAZ_HAREKETLI") {
      c2.className = "card state-block";
      setBadge(document.getElementById("badge-stage2"), "HAREKET BLOK", "info");
      fWrap.className = "meter";
    } else {
      c2.className = "card";
      setBadge(document.getElementById("badge-stage2"), "TEMİZ", "ok");
      fWrap.className = "meter ok";
    }
    document.getElementById("verdict-title").textContent = f.olay;
    document.getElementById("val-fused").textContent = "%" + fusedPct.toFixed(1);
    document.getElementById("val-corr").textContent = "Bayesyen Güven · " + (f.korelasyon_modu || "YOK");
    setMeter("bar-fused-wrap", "bar-fused", fusedPct);
    document.getElementById("verdict-desc").textContent = f.aciklama || "";
    document.getElementById("kv-prio").textContent = f.oncelik || "YOK";
    document.getElementById("kv-kdiff").textContent = Number(f.korelasyon_farki_sn || 0).toFixed(1) + " sn";

    // Yalnız durum değişimlerinde ekran okuyucu bildirimi
    if (f.olay !== lastVerdict) {
      if (f.oncelik === "KRITIK") {
        document.getElementById("aria-alert").textContent = "Kritik çift aşamalı doğrulama: " + f.aciklama;
      } else if (f.olay !== "ARKA_PLAN") {
        document.getElementById("aria-polite").textContent = f.olay + ": " + f.aciklama;
      }
      lastVerdict = f.olay;
    }

    // 8 Sınıf V2 Çubukları
    const probs = d.ses_ema_probs || [];
    for (let i = 0; i < 8; i++) {
      const p = Math.max(0, Math.min(100, Number(probs[i] || 0) * 100));
      if (clsBarEls[i]) clsBarEls[i].style.inlineSize = p.toFixed(1) + "%";
      if (clsPctEls[i]) clsPctEls[i].textContent = "%" + p.toFixed(1);
    }
    setBadge(
      document.getElementById("badge-bg-filter"),
      d.ses_arkaplan_baskin ? "Gürültü Bastırıldı" : "V2 Aktif",
      d.ses_arkaplan_baskin ? "info" : "ok"
    );

    // Eşzamanlı grafik
    drawChart(d.ses_rms_seri || [], d.imu_enerji_seri || [], d.asama_gecmisi || []);

    // Olaylar tablosu
    const evs = d.son_olaylar || [];
    setBadge(document.getElementById("badge-ev-count"), evs.length + " kayıt", "");
    const tbody = document.getElementById("events-tbody");
    if (evs.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" style="color: var(--text-muted)">Henüz alarm olayı yok.</td></tr>';
    } else {
      tbody.innerHTML = "";
      evs.slice(0, 10).forEach((ev) => {
        const tr = document.createElement("tr");
        const cells = [
          [ev.zaman, "mono"],
          ["A" + ev.asama, "mono"],
          [ev.olay, ""],
          [ev.oncelik, "mono"],
          [ev.korelasyon_modu, "mono"],
          [Number(ev.senkron_fark_ms || 0).toFixed(1), "mono"],
          ["%" + (Number(ev.guven || 0) * 100).toFixed(1), "mono"],
        ];
        cells.forEach(([txt, cls]) => {
          const td = document.createElement("td");
          if (cls) td.className = cls;
          td.textContent = String(txt);
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      });
    }

    if (d.sim_aktif && Array.isArray(d.senaryolar)) {
      buildScenarios(d.senaryolar, d.senaryo);
    }

    document.getElementById("footer-uptime").textContent = "Çalışma süresi: " + Number(d.calisma_sn || 0).toFixed(1) + " sn";
  }

  async function sendAction(action, value) {
    try {
      const res = await fetch("/api/action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, value: value || "" }),
      });
      if (res.ok) {
        const data = await res.json();
        if (data && data.state) render(data.state);
      }
    } catch (_err) {
      // Bağlantı bir sonraki poll döngüsünde tazelenir
    }
  }

  document.getElementById("btn-calib").addEventListener("click", () => sendAction("calibrate", ""));
  document.getElementById("btn-rec").addEventListener("click", () => sendAction("toggle_record", ""));
  document.getElementById("btn-reset").addEventListener("click", () => sendAction("reset", ""));

  async function poll() {
    try {
      const res = await fetch("/api/state", { cache: "no-store" });
      if (res.ok) {
        const data = await res.json();
        render(data);
      }
    } catch (_err) {
      const connPill = document.getElementById("pill-conn");
      connPill.textContent = "BAĞLANTI KOPTU";
      connPill.className = "pill warn";
    } finally {
      window.setTimeout(poll, 100);
    }
  }
  poll();
})();
</script>
</body>
</html>
"""


class WebPanelSunucu:
    """`EszamanliMotor` arka plan döngüsünü ve `ThreadingHTTPServer` örneğini yönetir."""

    def __init__(
        self,
        motor: EszamanliMotor,
        host: str = "0.0.0.0",
        port: int = 8080,
        adim_sn: float = 0.10,
    ) -> None:
        self.motor = motor
        self.host = host
        self.port = int(port)
        self.adim_sn = max(0.05, float(adim_sn))
        self._stop = threading.Event()
        self._loop_thread: threading.Thread | None = None
        self._httpd: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None

    def _motor_dongusu(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                self.motor.adim_calistir()
            except Exception as exc:
                print(f"[UYARI] Eşzamanlı motor adımı hatası: {exc}", flush=True)
            kalan = self.adim_sn - (time.perf_counter() - t0)
            if kalan > 0:
                self._stop.wait(kalan)

    def _handler_sinifi(self):
        motor = self.motor

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _json_yaz(self, code: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                yol = self.path.split("?", 1)[0]
                if yol in ("/", "/index.html"):
                    body = INDEX_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if yol == "/api/state":
                    self._json_yaz(HTTPStatus.OK, motor.son_durum())
                    return
                self._json_yaz(HTTPStatus.NOT_FOUND, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                yol = self.path.split("?", 1)[0]
                if yol != "/api/action":
                    self._json_yaz(HTTPStatus.NOT_FOUND, {"error": "not_found"})
                    return
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(max(0, min(n, 4096)))
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                except Exception:
                    self._json_yaz(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
                    return

                action = str(req.get("action", "")).strip()
                value = str(req.get("value", "")).strip()
                if action == "calibrate":
                    motor.kalibrasyon_baslat(3.0)
                elif action == "reset":
                    motor.sifirla()
                elif action == "toggle_record":
                    motor.kayit_degistir()
                elif action == "scenario":
                    motor.senaryo_ayarla(value)
                else:
                    self._json_yaz(HTTPStatus.BAD_REQUEST, {"error": "unknown_action"})
                    return

                self._json_yaz(HTTPStatus.OK, {"ok": True, "state": motor.son_durum()})

        return _Handler

    def baslat(self) -> Tuple[str, int]:
        self.motor.baslat()
        # İlk durumu hemen hazırla ki ilk GET /api/state boş dönmesin
        self.motor.adim_calistir()

        self._stop.clear()
        self._loop_thread = threading.Thread(target=self._motor_dongusu, daemon=True)
        self._loop_thread.start()

        self._httpd = ThreadingHTTPServer((self.host, self.port), self._handler_sinifi())
        gercek_host, gercek_port = self._httpd.server_address[:2]
        self._http_thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._http_thread.start()
        return str(gercek_host), int(gercek_port)

    def durdur(self) -> None:
        self._stop.set()
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._loop_thread is not None and self._loop_thread.is_alive():
            self._loop_thread.join(timeout=1.5)
        if self._http_thread is not None and self._http_thread.is_alive():
            self._http_thread.join(timeout=1.5)
        self.motor.durdur()


def main() -> None:
    parser = argparse.ArgumentParser(description="T3-GEM-O1 Canlı Web Paneli (Ses V2 + IMU Çift Aşamalı Doğrulama)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--audio-backend", choices=["auto", "gstreamer", "simulate"], default="auto")
    parser.add_argument("--imu-backend", choices=["auto", "iio", "spi", "i2c", "simulate"], default="auto")
    parser.add_argument("--alsa-device", default="hw:1,0")
    parser.add_argument("--spi-dev", default="")
    parser.add_argument("--i2c-bus", type=int, default=-1)
    parser.add_argument("--model-dizini", default=str(PROJECT_ROOT / "model"))
    parser.add_argument("--kayit", action="store_true")
    parser.add_argument("--kayit-dizini", default="kayitlar")
    parser.add_argument("--adim-sn", type=float, default=0.10)
    parser.add_argument("--kalibrasyon-sn", type=float, default=3.0)
    parser.add_argument("--senaryo", choices=list(SIM_SENARYOLAR), default="otomatik_dongu")
    parser.add_argument("--demo-motor", action="store_true", help="onnxruntime olmadan hafif demo tahmincilerini kullan")
    args = parser.parse_args()

    motor = EszamanliMotor(
        audio_backend=args.audio_backend,
        imu_backend=args.imu_backend,
        alsa_device=args.alsa_device,
        spi_dev=args.spi_dev,
        i2c_bus=args.i2c_bus,
        model_dizini=args.model_dizini,
        kalibrasyon_sn=args.kalibrasyon_sn,
        kayit_acik=args.kayit,
        kayit_dizini=args.kayit_dizini,
        senaryo=args.senaryo,
        demo_motor=args.demo_motor,
    )
    sunucu = WebPanelSunucu(motor=motor, host=args.host, port=args.port, adim_sn=args.adim_sn)
    h, p = sunucu.baslat()
    goster_host = "127.0.0.1" if h in ("0.0.0.0", "") else h
    print(f"[WEB PANEL] Çift Aşamalı Doğrulama arayüzü hazır -> http://{goster_host}:{p}", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        sunucu.durdur()


if __name__ == "__main__":
    main()
