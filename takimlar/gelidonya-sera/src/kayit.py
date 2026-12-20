"""Ölçüm ve olay kaydı: kartın içindeki SQLite (veri/kayit.db). Sunucu gerekmez."""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

YOL = Path(__file__).resolve().parent.parent / "veri" / "kayit.db"


class Kayit:
    def __init__(self, yol: Path = YOL):
        yol.parent.mkdir(parents=True, exist_ok=True)
        self.c = sqlite3.connect(yol, check_same_thread=False)
        self.kilit = threading.Lock()
        with self.kilit:
            self.c.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS olcum(zaman TEXT PRIMARY KEY, sicaklik_c REAL, nem_yuzde REAL,
                toprak_yuzde REAL, isitici INTEGER, seviye TEXT);
            CREATE TABLE IF NOT EXISTS olay(zaman TEXT, tur TEXT, mesaj TEXT);
            CREATE INDEX IF NOT EXISTS olay_zaman ON olay(zaman);
            """)

    def olcum_ekle(self, zaman: datetime, o, isitici: bool, seviye: str):
        with self.kilit:
            self.c.execute("INSERT OR REPLACE INTO olcum VALUES(?,?,?,?,?,?)",
                           (zaman.isoformat(timespec="seconds"), o.sicaklik_c, o.nem_yuzde, o.toprak_yuzde,
                            int(isitici), seviye))
            self.c.commit()

    def olay_ekle(self, tur: str, mesaj: str, zaman: datetime | None = None):
        with self.kilit:
            self.c.execute("INSERT INTO olay VALUES(?,?,?)",
                           ((zaman or datetime.now()).isoformat(timespec="seconds"), tur, mesaj))
            self.c.commit()

    def son_saatler(self, saat: int = 30):
        bas = (datetime.now() - timedelta(hours=saat)).isoformat(timespec="seconds")
        with self.kilit:
            return self.c.execute("SELECT zaman, sicaklik_c, nem_yuzde, toprak_yuzde, isitici FROM olcum "
                                  "WHERE zaman >= ? ORDER BY zaman", (bas,)).fetchall()

    def son_olaylar(self, n: int = 20):
        with self.kilit:
            return self.c.execute("SELECT zaman, tur, mesaj FROM olay ORDER BY zaman DESC LIMIT ?", (n,)).fetchall()

    def temizle(self, gun: int = 400):
        """Eski ham ölçümleri sil (eMMC dolmasın); olaylar kalır."""
        sinir = (datetime.now() - timedelta(days=gun)).isoformat(timespec="seconds")
        with self.kilit:
            self.c.execute("DELETE FROM olcum WHERE zaman < ?", (sinir,))
            self.c.commit()
