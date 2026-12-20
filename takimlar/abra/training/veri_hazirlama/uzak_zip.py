"""HTTP Range ile uzak bir zip dosyasının içinden tek tek dosya okur
(zip'in tamamını indirmeden)."""
import io
import time
import urllib.request
import zipfile


class UzakDosya:
    def __init__(self, url, blok=1 << 20):
        self.url, self.pos, self.blok = url, 0, blok
        req = urllib.request.Request(url, method="HEAD")
        self.size = int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])
        self._cache = {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _range(self, a, b):
        for i in range(6):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"})
                return urllib.request.urlopen(req, timeout=120).read()
            except Exception:
                if i == 5:
                    raise
                time.sleep(3 * (i + 1))

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > self.blok:  # büyük okuma: doğrudan
            data = self._range(self.pos, self.pos + n - 1)
        else:  # küçük okuma: blok önbelleği (merkez dizin için)
            bi = self.pos // self.blok
            out = b""
            while len(out) < n:
                if bi not in self._cache:
                    a = bi * self.blok
                    self._cache[bi] = self._range(a, min(a + self.blok, self.size) - 1)
                    if len(self._cache) > 64:
                        self._cache.pop(next(iter(self._cache)))
                blk = self._cache[bi]
                start = self.pos + len(out) - bi * self.blok
                out += blk[start:start + n - len(out)]
                bi += 1
            data = out
        self.pos += len(data)
        return data


def uzak_zip(url):
    return zipfile.ZipFile(UzakDosya(url))


class UzakDosyaHafif(UzakDosya):
    """HEAD isteği atmadan, boyutu bilinen dosya için."""

    def __init__(self, url, size):
        self.url, self.pos, self.blok, self.size, self._cache = url, 0, 1 << 20, size, {}


def dosya_oku(url, zinfo):
    """Yerel başlığı okuyup veriyi tek Range isteğiyle çeker ve açar."""
    import struct
    import zlib
    f = UzakDosyaHafif(url, 1 << 62)
    hdr = f._range(zinfo.header_offset, zinfo.header_offset + 29)
    nlen, elen = struct.unpack("<HH", hdr[26:30])
    start = zinfo.header_offset + 30 + nlen + elen
    data = f._range(start, start + zinfo.compress_size - 1) if zinfo.compress_size else b""
    if zinfo.compress_type == zipfile.ZIP_STORED:
        return data
    if zinfo.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(data, -15)
    raise ValueError(f"desteklenmeyen sıkıştırma {zinfo.compress_type}")
