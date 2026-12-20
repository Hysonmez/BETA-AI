package tr.gemstone.kamera;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraConstrainedHighSpeedCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Looper;
import android.util.DisplayMetrics;
import android.util.Log;
import android.util.Range;
import android.view.Gravity;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.TextView;

import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * Arka kamerayı (varsayılan 1280x720) 30 kare/sn H.264 olarak kodlar ve Yayin üzerinden yollar.
 * Reklam, hesap, ağ erişimi yok; görüntü yalnız USB kablosu üzerinden alınır.
 *
 * Başlatma seçenekleri (adb shell am start -n tr.gemstone.kamera/.MainActivity ...):
 *   --ei bit 6000000      bit hızı (bit/sn)
 *   --ei hizli 0          düşük gecikme ayarlarını kapat (varsayılan açık)
 *   --ei pozlama_us 2000  sabit pozlama süresi (mikro saniye); verilmezse otomatik
 *   --ei iso 400          sabit pozlamada duyarlılık
 *   --ei en 1920 --ei boy 1080   çözünürlük (varsayılan 1280x720)
 *   --ei fps 120          kare hızı (varsayılan 30). 30'un üstü Android'in yüksek hız oturumuyla açılır
 *                         (CONSTRAINED_HIGH_SPEED_VIDEO; bu telefonda 1280x720 ve 1920x1080 @120, 1080p @240).
 *                         Bu kipte gürültü/kenar/sabitleme ayarları ve sabit pozlama uygulanmaz (telefon izin vermez).
 *   --ef zoom 2.6         yakınlaştırma (Android 11+, CONTROL_ZOOM_RATIO). Xiaomi 14T Pro'da başka uygulamalara
 *                         yalnız ana + geniş açı açık (telefoto değil); 50 MP ana sensörden kesme olduğu için
 *                         2–2,6x'te 1080p kayıpsız (25.11.2026)
 */
public class MainActivity extends Activity implements SurfaceHolder.Callback {
    private static final String ETIKET = "GemstoneKamera";
    private int EN = 1280;
    private int BOY = 720;
    private int FPS = 30;
    private static final int PORT = 8765;

    private SurfaceView onizleme;
    private TextView durum;
    private final Handler anaIs = new Handler(Looper.getMainLooper());

    private HandlerThread isParcasi;
    private Handler is;
    private CameraDevice kamera;
    private CameraCaptureSession oturum;
    private MediaCodec kodlayici;
    private Surface kodYuzeyi;
    private Yayin yayin;
    private boolean yuzeyHazir;
    private boolean calisiyor;

    private volatile long kareSayisi;
    private long oncekiKare;
    private long oncekiBayt;
    private String hata = "";

    @Override
    protected void onCreate(Bundle kayit) {
        super.onCreate(kayit);
        EN = getIntent().getIntExtra("en", 1280);
        BOY = getIntent().getIntExtra("boy", 720);
        FPS = getIntent().getIntExtra("fps", 30);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        DisplayMetrics olcu = getResources().getDisplayMetrics();
        int boy = Math.min(olcu.widthPixels, olcu.heightPixels);
        int en = boy * EN / BOY;

        FrameLayout kok = new FrameLayout(this);
        kok.setBackgroundColor(Color.BLACK);
        onizleme = new SurfaceView(this);
        kok.addView(onizleme, new FrameLayout.LayoutParams(en, boy, Gravity.CENTER));
        durum = new TextView(this);
        durum.setTextColor(Color.WHITE);
        durum.setBackgroundColor(0x80000000);
        durum.setTextSize(13);
        durum.setPadding(16, 8, 16, 8);
        kok.addView(durum, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP | Gravity.START));
        setContentView(kok);

        onizleme.getHolder().setFixedSize(EN, BOY);
        onizleme.getHolder().addCallback(this);

        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] {Manifest.permission.CAMERA}, 1);
        }
    }

    @Override
    public void onRequestPermissionsResult(int kod, String[] izinler, int[] sonuc) {
        dene();
    }

    @Override
    public void surfaceCreated(SurfaceHolder h) {
        yuzeyHazir = true;
        dene();
    }

    @Override
    public void surfaceChanged(SurfaceHolder h, int bicim, int en, int boy) { }

    @Override
    public void surfaceDestroyed(SurfaceHolder h) {
        yuzeyHazir = false;
        durdur();
    }

    @Override
    protected void onResume() {
        super.onResume();
        anaIs.post(durumDongusu);
    }

    @Override
    protected void onPause() {
        anaIs.removeCallbacks(durumDongusu);
        super.onPause();
    }

    private void dene() {
        if (calisiyor || !yuzeyHazir) {
            return;
        }
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            hata = "Kamera izni yok";
            return;
        }
        try {
            baslat();
            hata = "";
        } catch (Exception e) {
            Log.e(ETIKET, "baslatilamadi", e);
            hata = "Hata: " + e;
            durdur();
        }
    }

    private void baslat() throws Exception {
        calisiyor = true;
        isParcasi = new HandlerThread("kamera");
        isParcasi.start();
        is = new Handler(isParcasi.getLooper());

        // Yüksek kare hızında kare başına bit düşmesin diye varsayılan artar (120'de 16 Mbps).
        int bit = getIntent().getIntExtra("bit", FPS > 30 ? 16_000_000 : 6_000_000);

        MediaFormat bicim = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, EN, BOY);
        bicim.setInteger(MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
        bicim.setInteger(MediaFormat.KEY_BIT_RATE, bit);
        bicim.setInteger(MediaFormat.KEY_FRAME_RATE, FPS);
        if (FPS > 30) {
            bicim.setInteger(MediaFormat.KEY_OPERATING_RATE, FPS);
        }
        bicim.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
        bicim.setInteger(MediaFormat.KEY_PREPEND_HEADER_TO_SYNC_FRAMES, 1);
        bicim.setInteger(MediaFormat.KEY_PRIORITY, 0);
        if (getIntent().getIntExtra("hizli", 1) == 1) {
            // Düşük gecikme: sıralama gerektirmeyen yalın profil, kodlayıcıda bekletme yok.
            bicim.setInteger(MediaFormat.KEY_PROFILE,
                    MediaCodecInfo.CodecProfileLevel.AVCProfileBaseline);
            // 3.1 yalnız 720p30'u kaldırır; yüksek kare hızında 4.2 (720p ~145) ya da 5.1 (1080p ~120).
            int seviye = FPS <= 30 ? MediaCodecInfo.CodecProfileLevel.AVCLevel31
                    : (EN * BOY <= 1280 * 720 ? MediaCodecInfo.CodecProfileLevel.AVCLevel42
                    : MediaCodecInfo.CodecProfileLevel.AVCLevel51);
            bicim.setInteger(MediaFormat.KEY_LEVEL, seviye);
            bicim.setInteger(MediaFormat.KEY_LATENCY, 0);
            bicim.setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0);
        }

        kodlayici = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC);
        final MediaCodec kod = kodlayici;
        yayin = new Yayin(PORT, () -> {
            try {
                Bundle b = new Bundle();
                b.putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0);
                kod.setParameters(b);
            } catch (Exception e) {
                // Kodlayıcı kapanmış olabilir.
            }
        });
        final Yayin y = yayin;
        kod.setCallback(new MediaCodec.Callback() {
            @Override
            public void onInputBufferAvailable(MediaCodec c, int i) { }

            @Override
            public void onOutputBufferAvailable(MediaCodec c, int i, MediaCodec.BufferInfo bilgi) {
                try {
                    ByteBuffer tampon = c.getOutputBuffer(i);
                    if (tampon != null && bilgi.size > 0) {
                        byte[] veri = new byte[bilgi.size];
                        tampon.position(bilgi.offset);
                        tampon.get(veri);
                        boolean ayarMi = (bilgi.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0;
                        boolean anahtarMi = (bilgi.flags & MediaCodec.BUFFER_FLAG_KEY_FRAME) != 0;
                        if (!ayarMi) {
                            kareSayisi++;
                        }
                        y.gonder(veri, ayarMi, anahtarMi);
                    }
                    c.releaseOutputBuffer(i, false);
                } catch (Exception e) {
                    // Kapanış sırasında beklenen durum.
                }
            }

            @Override
            public void onError(MediaCodec c, MediaCodec.CodecException e) {
                Log.e(ETIKET, "kodlayici", e);
                hata = "Kodlayıcı hatası: " + e.getDiagnosticInfo();
            }

            @Override
            public void onOutputFormatChanged(MediaCodec c, MediaFormat f) { }
        }, is);
        kod.configure(bicim, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
        kodYuzeyi = kod.createInputSurface();
        kod.start();
        yayin.baslat();

        kameraAc();
    }

    private void kameraAc() throws Exception {
        CameraManager yonetici = (CameraManager) getSystemService(CAMERA_SERVICE);
        String secilen = null;
        for (String kimlik : yonetici.getCameraIdList()) {
            Integer yon = yonetici.getCameraCharacteristics(kimlik).get(CameraCharacteristics.LENS_FACING);
            if (yon != null && yon == CameraCharacteristics.LENS_FACING_BACK) {
                secilen = kimlik;
                break;
            }
        }
        if (secilen == null) {
            throw new IllegalStateException("Arka kamera bulunamadı");
        }
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            throw new SecurityException("Kamera izni yok");
        }
        yonetici.openCamera(secilen, new CameraDevice.StateCallback() {
            @Override
            public void onOpened(CameraDevice c) {
                kamera = c;
                oturumAc();
            }

            @Override
            public void onDisconnected(CameraDevice c) {
                hata = "Kamera başka bir uygulamaya geçti";
                c.close();
                kamera = null;
            }

            @Override
            public void onError(CameraDevice c, int kod) {
                hata = "Kamera hatası: " + kod;
                c.close();
                kamera = null;
            }
        }, is);
    }

    @SuppressWarnings("deprecation")
    private void oturumAc() {
        try {
            final Surface onYuzey = onizleme.getHolder().getSurface();
            final boolean yuksekHiz = FPS > 30;
            final boolean hizli = getIntent().getIntExtra("hizli", 1) == 1 && !yuksekHiz;
            final CaptureRequest.Builder istek = kamera.createCaptureRequest(
                    hizli ? CameraDevice.TEMPLATE_PREVIEW : CameraDevice.TEMPLATE_RECORD);
            istek.addTarget(onYuzey);
            istek.addTarget(kodYuzeyi);
            istek.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, new Range<>(FPS, FPS));
            if (yuksekHiz) {
                yuksekHizOturumu(onYuzey, istek);
                return;
            }
            istek.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
                    CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
            istek.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);
            float zoom = getIntent().getFloatExtra("zoom", 1.0f);
            if (zoom != 1.0f && android.os.Build.VERSION.SDK_INT >= 30) {
                istek.set(CaptureRequest.CONTROL_ZOOM_RATIO, zoom);
            }
            if (hizli) {
                // Görüntü işleme hattındaki bekletmeleri azalt.
                istek.set(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_FAST);
                istek.set(CaptureRequest.EDGE_MODE, CaptureRequest.EDGE_MODE_FAST);
            }

            int pozlamaUs = getIntent().getIntExtra("pozlama_us", 0);
            if (pozlamaUs > 0) {
                istek.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
                istek.set(CaptureRequest.SENSOR_EXPOSURE_TIME, pozlamaUs * 1000L);
                istek.set(CaptureRequest.SENSOR_SENSITIVITY, getIntent().getIntExtra("iso", 400));
                istek.set(CaptureRequest.SENSOR_FRAME_DURATION, 1_000_000_000L / FPS);
            }

            kamera.createCaptureSession(Arrays.asList(onYuzey, kodYuzeyi),
                    new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(CameraCaptureSession o) {
                            oturum = o;
                            try {
                                o.setRepeatingRequest(istek.build(), null, is);
                            } catch (Exception e) {
                                hata = "Çekim başlatılamadı: " + e;
                            }
                        }

                        @Override
                        public void onConfigureFailed(CameraCaptureSession o) {
                            hata = "Kamera oturumu kurulamadı";
                        }
                    }, is);
        } catch (Exception e) {
            Log.e(ETIKET, "oturum", e);
            hata = "Hata: " + e;
        }
    }

    /** 30 kare/sn üstü: yüksek hız oturumu; istek telefonun istediği toplu (burst) listeye çevrilip yinelenir. */
    @SuppressWarnings("deprecation")
    private void yuksekHizOturumu(Surface onYuzey, CaptureRequest.Builder istek) throws Exception {
        istek.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);
        float zoom = getIntent().getFloatExtra("zoom", 1.0f);
        if (zoom != 1.0f && android.os.Build.VERSION.SDK_INT >= 30) {
            istek.set(CaptureRequest.CONTROL_ZOOM_RATIO, zoom);
        }
        kamera.createConstrainedHighSpeedCaptureSession(Arrays.asList(onYuzey, kodYuzeyi),
                new CameraCaptureSession.StateCallback() {
                    @Override
                    public void onConfigured(CameraCaptureSession o) {
                        oturum = o;
                        try {
                            CameraConstrainedHighSpeedCaptureSession h = (CameraConstrainedHighSpeedCaptureSession) o;
                            List<CaptureRequest> liste = h.createHighSpeedRequestList(istek.build());
                            h.setRepeatingBurst(liste, null, is);
                            Log.i(ETIKET, "yuksek hiz oturumu: " + EN + "x" + BOY + " @" + FPS
                                    + ", toplu istek " + liste.size());
                        } catch (Exception e) {
                            Log.e(ETIKET, "yuksek hiz", e);
                            hata = "Yüksek hız başlatılamadı: " + e;
                        }
                    }

                    @Override
                    public void onConfigureFailed(CameraCaptureSession o) {
                        hata = "Yüksek hız oturumu kurulamadı (" + EN + "x" + BOY + " @" + FPS + ")";
                        Log.e(ETIKET, hata);
                    }
                }, is);
    }

    private void durdur() {
        calisiyor = false;
        try {
            if (oturum != null) {
                oturum.close();
            }
        } catch (Exception e) {
            // yok sayılır
        }
        oturum = null;
        try {
            if (kamera != null) {
                kamera.close();
            }
        } catch (Exception e) {
            // yok sayılır
        }
        kamera = null;
        if (yayin != null) {
            yayin.durdur();
            yayin = null;
        }
        try {
            if (kodlayici != null) {
                kodlayici.stop();
                kodlayici.release();
            }
        } catch (Exception e) {
            // yok sayılır
        }
        kodlayici = null;
        if (kodYuzeyi != null) {
            kodYuzeyi.release();
            kodYuzeyi = null;
        }
        if (isParcasi != null) {
            isParcasi.quitSafely();
            isParcasi = null;
        }
    }

    private final Runnable durumDongusu = new Runnable() {
        @Override
        public void run() {
            Yayin y = yayin;
            long kare = kareSayisi;
            long bayt = y == null ? 0 : y.gonderilenBayt;
            String metin = String.format(Locale.ROOT,
                    "%dx%d  %d kare/sn  %s  %d kbit/sn%s",
                    EN, BOY, kare - oncekiKare,
                    y != null && y.bagli() ? "BAĞLI" : "bekliyor (USB, port " + PORT + ")",
                    (bayt - oncekiBayt) * 8 / 1000,
                    y != null && y.atilanKare > 0 ? "  atılan " + y.atilanKare : "");
            if (!hata.isEmpty()) {
                metin += "\n" + hata;
            }
            durum.setText(metin);
            Log.i(ETIKET, "durum: " + metin.replace('\n', ' '));
            oncekiKare = kare;
            oncekiBayt = bayt;
            anaIs.postDelayed(this, 1000);
        }
    };
}
