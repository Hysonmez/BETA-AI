"""Canlı yayında bekleyen kareyi yenile, ölçümde tüm kareleri sırayla işle."""
from queue import Empty, Full, Queue, SimpleQueue
from threading import Event, Lock, Thread

from ortak import Tampon


def akis(uygulama, kaynak, esik, dur=None, ardisik=False, sayac=None):
    """Kaynak (kare, zaman) verir. Tampon bir sonraki adıma kadar tüketicinindir."""
    if ardisik:
        for kare, zaman in kaynak:
            if kare is None:
                yield None, zaman, None, None
            else:
                kutu, _, boyut, _ = uygulama.calistir(kare, esik)
                yield uygulama.tampon, zaman, boyut, kutu
        return

    canli = dur is not None
    dur = dur or Event()
    n = len(uygulama.tespitler)
    # Canlıda boşalan şerit sıradaki kareyi alır. Ölçümde her şeridin sırası sabit.
    ilk = [Queue(1)] * n if canli else [Queue(1) for _ in range(n)]
    son = [Queue(n)] * n if canli else [Queue(1) for _ in range(n)]
    kalan = n
    son_kilit = Lock()
    sayac_kilit = Lock()
    hatalar = []
    bos = SimpleQueue()
    # Hazırlık, tüketici, girişler, işçiler ve çıkışlar.
    for _ in range(2 + (1 if canli else n) + 2*n):
        bos.put(Tampon())

    def at(veri, asama):
        if veri[0] is not None:
            bos.put(veri[0])
        if sayac is not None:
            with sayac_kilit:
                sayac[asama] += 1

    def koy(kuyruk, veri):
        yenile = canli and isinstance(veri, tuple)
        while not dur.is_set():
            try:
                kuyruk.put(veri, timeout=0 if yenile else .1)
                return
            except Full:
                if yenile:
                    try:
                        eski = kuyruk.get_nowait()
                    except Empty:
                        continue
                    asama = "ilk" if kuyruk is ilk[0] else "son"
                    if eski[1] > veri[1]:
                        kuyruk.put_nowait(eski)
                        at(veri, asama)
                        return
                    at(eski, asama)

    def al_bir(kuyruk):
        while not dur.is_set():
            try:
                veri = kuyruk.get(timeout=.1)
            except Empty:
                continue
            return veri
        return None

    def al(kuyruk):
        while (veri := al_bir(kuyruk)) is not None:
            yield veri

    def hazirla():
        for no, (kare, zaman) in enumerate(kaynak):
            if dur.is_set():
                break
            if kare is None:
                koy(ilk[no % n], (None, zaman, None))
            else:
                tampon = None
                while tampon is None and not dur.is_set():
                    try:
                        tampon = bos.get(timeout=.1)
                    except Empty:
                        pass
                if tampon is None:
                    break
                koy(ilk[no % n], (tampon, zaman, uygulama.hazirla(kare, tampon)))

        for kuyruk in ilk:
            koy(kuyruk, None)

    def tespit(i):
        nonlocal kalan
        for tampon, zaman, boyut in al(ilk[i]):
            p = None if tampon is None else uygulama.tespit_et(tampon, ot=uygulama.tespitler[i])
            veri = (tampon, zaman, boyut, p)
            if canli:
                with son_kilit:
                    koy(son[i], veri)
            else:
                koy(son[i], veri)
        if canli:
            # Ortak kuyruğa yalnız son işçi bitiş işareti koyar.
            with son_kilit:
                kalan -= 1
                if kalan:
                    return
        koy(son[i], None)

    def calistir(gorev, *args):
        try:
            gorev(*args)
        except Exception as hata:
            hatalar.append(hata)
            dur.set()

    isciler = [Thread(target=calistir, args=(hazirla,))]
    isciler += [Thread(target=calistir, args=(tespit, i)) for i in range(n)]
    baslayan = []
    try:
        for isci in isciler:
            isci.start()
            baslayan.append(isci)
        no, en_son = 0, None
        while not dur.is_set():
            veri = al_bir(son[no % n])
            if veri is None:
                break
            no += 1
            tampon, zaman, boyut, p = veri
            if canli:
                if en_son is not None and zaman < en_son:
                    at(veri, "son")
                    continue
                en_son = zaman
            kutu = None if tampon is None else uygulama.coz(p, boyut, esik)
            yield tampon, zaman, boyut, kutu
            if tampon is not None:
                bos.put(tampon)
        if hatalar:
            raise hatalar[0]
    finally:
        dur.set()
        for isci in baslayan:
            isci.join()
