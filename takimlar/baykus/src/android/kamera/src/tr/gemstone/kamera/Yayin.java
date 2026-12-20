package tr.gemstone.kamera;

import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.util.concurrent.ArrayBlockingQueue;

/**
 * Ham H.264 (Annex-B) akışını tek bir TCP istemcisine yollar.
 *
 * Yalnız telefonun kendi iç adresini (127.0.0.1) dinler: akışa ağdan erişilemez,
 * yalnız USB kablosu üzerinden `adb forward tcp:8765 tcp:8765` ile ulaşılır.
 * Kuyruk dolarsa (alıcı yavaşsa) birikmiş kareler atılır ve yeni bir anahtar kare
 * istenir; böylece gecikme büyümez.
 */
final class Yayin {
    interface AnahtarKareIstegi { void iste(); }

    private static final int KUYRUK = 30;

    private final int port;
    private final AnahtarKareIstegi istek;
    private final ArrayBlockingQueue<byte[]> kuyruk = new ArrayBlockingQueue<>(KUYRUK);
    private volatile boolean calisiyor = true;
    private volatile Socket istemci;
    private volatile boolean anahtarBekle = true;
    private volatile byte[] ayar; // SPS + PPS
    private ServerSocket sunucu;

    volatile long gonderilenBayt;
    volatile long atilanKare;

    Yayin(int port, AnahtarKareIstegi istek) {
        this.port = port;
        this.istek = istek;
    }

    void baslat() {
        Thread kabul = new Thread(this::kabulDongusu, "yayin-kabul");
        kabul.setDaemon(true);
        kabul.start();
        Thread yazici = new Thread(this::yazDongusu, "yayin-yaz");
        yazici.setDaemon(true);
        yazici.start();
    }

    boolean bagli() {
        return istemci != null;
    }

    /** Kodlayıcının ürettiği her parça buraya gelir. */
    void gonder(byte[] veri, boolean ayarMi, boolean anahtarMi) {
        if (ayarMi) {
            ayar = veri;
            return;
        }
        if (istemci == null) {
            return;
        }
        if (anahtarBekle) {
            if (!anahtarMi) {
                return;
            }
            anahtarBekle = false;
            byte[] a = ayar;
            if (a != null) {
                kuyruk.offer(a);
            }
        }
        if (!kuyruk.offer(veri)) {
            // Alıcı yetişemiyor: birikeni at, temiz bir anahtar kareden yeniden başla.
            atilanKare += kuyruk.size() + 1;
            kuyruk.clear();
            anahtarBekle = true;
            istek.iste();
        }
    }

    private void kabulDongusu() {
        try {
            sunucu = new ServerSocket(port, 1, InetAddress.getByAddress(new byte[] {127, 0, 0, 1}));
            while (calisiyor) {
                Socket s = sunucu.accept();
                s.setTcpNoDelay(true);
                s.setSendBufferSize(64 * 1024);
                kapat(istemci);
                kuyruk.clear();
                anahtarBekle = true;
                istemci = s;
                istek.iste();
            }
        } catch (Exception e) {
            // Sunucu kapatıldıysa beklenen durum.
        }
    }

    private void yazDongusu() {
        while (calisiyor) {
            try {
                byte[] veri = kuyruk.take();
                Socket s = istemci;
                if (s == null) {
                    continue;
                }
                try {
                    OutputStream cikis = s.getOutputStream();
                    cikis.write(veri);
                    cikis.flush();
                    gonderilenBayt += veri.length;
                } catch (Exception e) {
                    if (istemci == s) {
                        istemci = null;
                    }
                    kapat(s);
                    kuyruk.clear();
                }
            } catch (InterruptedException e) {
                return;
            }
        }
    }

    void durdur() {
        calisiyor = false;
        kapat(istemci);
        istemci = null;
        try {
            if (sunucu != null) {
                sunucu.close();
            }
        } catch (Exception e) {
            // yok sayılır
        }
    }

    private static void kapat(Socket s) {
        try {
            if (s != null) {
                s.close();
            }
        } catch (Exception e) {
            // yok sayılır
        }
    }
}
