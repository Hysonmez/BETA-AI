//! GStreamer'ı çalışma anında açan ince katman (libgstreamer-1.0 / libgstapp-1.0, `dlopen`).
//! Kartın video donanımı (Wave5 H.264/HEVC çözücü-kodlayıcı), görüntü ölçekleyicisi (VPAC, tiovx eklentileri)
//! ve V4L2 kameraları GStreamer üzerinden kullanılır. Derleme anında GStreamer'a bağlanmaz: kart için
//! çapraz derleme zinciri (cargo-zigbuild) değişmez; kütüphane yalnız `drone canli` çalışınca yüklenir.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;

use anyhow::{bail, Context, Result};
use libloading::os::unix::{Library, Symbol, RTLD_GLOBAL, RTLD_NOW};

type Ptr = *mut c_void;

#[repr(C)]
struct GError {
    domain: u32,
    code: c_int,
    message: *mut c_char,
}

/// GstMapInfo (GStreamer 1.x, 64 bit): memory, flags, data, size, maxsize, user_data[4], _gst_reserved[4].
#[repr(C)]
struct MapInfo {
    memory: Ptr,
    flags: c_int,
    data: *mut u8,
    size: usize,
    maxsize: usize,
    user_data: [Ptr; 4],
    reserved: [Ptr; 4],
}

const GST_STATE_NULL: c_int = 1;
const GST_STATE_PLAYING: c_int = 4;
const GST_MAP_READ: c_int = 1;
const GST_SECOND: u64 = 1_000_000_000;

struct Islevler {
    parse_launch: unsafe extern "C" fn(*const c_char, *mut *mut GError) -> Ptr,
    set_state: unsafe extern "C" fn(Ptr, c_int) -> c_int,
    get_by_name: unsafe extern "C" fn(Ptr, *const c_char) -> Ptr,
    object_unref: unsafe extern "C" fn(Ptr),
    mini_unref: unsafe extern "C" fn(Ptr),
    sample_buffer: unsafe extern "C" fn(Ptr) -> Ptr,
    sample_caps: unsafe extern "C" fn(Ptr) -> Ptr,
    caps_structure: unsafe extern "C" fn(Ptr, c_uint) -> Ptr,
    structure_int: unsafe extern "C" fn(Ptr, *const c_char, *mut c_int) -> c_int,
    buffer_map: unsafe extern "C" fn(Ptr, *mut MapInfo, c_int) -> c_int,
    buffer_unmap: unsafe extern "C" fn(Ptr, *mut MapInfo),
    buffer_new_allocate: unsafe extern "C" fn(Ptr, usize, Ptr) -> Ptr,
    buffer_fill: unsafe extern "C" fn(Ptr, usize, *const c_void, usize) -> usize,
    pull_sample: unsafe extern "C" fn(Ptr, u64) -> Ptr,
    push_buffer: unsafe extern "C" fn(Ptr, Ptr) -> c_int,
    end_of_stream: unsafe extern "C" fn(Ptr) -> c_int,
    send_event: unsafe extern "C" fn(Ptr, Ptr) -> c_int,
    event_new_eos: unsafe extern "C" fn() -> Ptr,
    sink_is_eos: unsafe extern "C" fn(Ptr) -> c_int,
}

/// Yüklenmiş GStreamer. Kütüphaneler süreç boyunca açık kalır.
pub struct Gst {
    f: Islevler,
    _cekirdek: Library,
    _app: Library,
}

// Fonksiyon göstericileri ve kütüphane tutamaçları iş parçacıkları arasında paylaşılabilir; GStreamer
// nesneleri kendi kilitleriyle korunur.
unsafe impl Send for Gst {}
unsafe impl Sync for Gst {}

fn ac(ad: &str) -> Result<Library> {
    unsafe { Library::open(Some(ad), RTLD_NOW | RTLD_GLOBAL) }.with_context(|| format!("{ad} açılamadı"))
}

impl Gst {
    pub fn yukle() -> Result<Self> {
        let cekirdek = ac("libgstreamer-1.0.so.0")?;
        let app = ac("libgstapp-1.0.so.0")?;
        unsafe {
            macro_rules! al {
                ($k:expr, $ad:literal) => {{
                    let s: Symbol<*const c_void> =
                        $k.get(concat!($ad, "\0").as_bytes()).with_context(|| concat!($ad, " bulunamadı"))?;
                    std::mem::transmute(*s)
                }};
            }
            let init: unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char) = al!(cekirdek, "gst_init");
            init(ptr::null_mut(), ptr::null_mut());
            let f = Islevler {
                parse_launch: al!(cekirdek, "gst_parse_launch"),
                set_state: al!(cekirdek, "gst_element_set_state"),
                get_by_name: al!(cekirdek, "gst_bin_get_by_name"),
                object_unref: al!(cekirdek, "gst_object_unref"),
                mini_unref: al!(cekirdek, "gst_mini_object_unref"),
                sample_buffer: al!(cekirdek, "gst_sample_get_buffer"),
                sample_caps: al!(cekirdek, "gst_sample_get_caps"),
                caps_structure: al!(cekirdek, "gst_caps_get_structure"),
                structure_int: al!(cekirdek, "gst_structure_get_int"),
                buffer_map: al!(cekirdek, "gst_buffer_map"),
                buffer_unmap: al!(cekirdek, "gst_buffer_unmap"),
                buffer_new_allocate: al!(cekirdek, "gst_buffer_new_allocate"),
                buffer_fill: al!(cekirdek, "gst_buffer_fill"),
                pull_sample: al!(app, "gst_app_sink_try_pull_sample"),
                push_buffer: al!(app, "gst_app_src_push_buffer"),
                end_of_stream: al!(app, "gst_app_src_end_of_stream"),
                send_event: al!(cekirdek, "gst_element_send_event"),
                event_new_eos: al!(cekirdek, "gst_event_new_eos"),
                sink_is_eos: al!(app, "gst_app_sink_is_eos"),
            };
            Ok(Self { f, _cekirdek: cekirdek, _app: app })
        }
    }

    /// Girişli boru hattı: sonunda `appsink name=al` olmalı.
    pub fn giris<'g>(&'g self, tanim: &str) -> Result<BoruHatti<'g>> {
        self.boru_hatti(tanim, "al", false)
    }

    /// Çıkışlı boru hattı: başında `appsrc name=ver` olmalı.
    pub fn cikis<'g>(&'g self, tanim: &str) -> Result<BoruHatti<'g>> {
        self.boru_hatti(tanim, "ver", true)
    }

    /// `gst-launch` sözdizimiyle bir boru hattı kurar ve başlatır. `ad` öğesi (appsink/appsrc) döndürülür.
    fn boru_hatti<'g>(&'g self, tanim: &str, ad: &str, appsrc: bool) -> Result<BoruHatti<'g>> {
        let t = CString::new(tanim)?;
        let mut hata: *mut GError = ptr::null_mut();
        let hat = unsafe { (self.f.parse_launch)(t.as_ptr(), &mut hata) };
        if hat.is_null() {
            let ileti = if hata.is_null() {
                "bilinmeyen hata".to_string()
            } else {
                unsafe { CStr::from_ptr((*hata).message) }.to_string_lossy().into_owned()
            };
            bail!("GStreamer boru hattı kurulamadı: {ileti}\n  {tanim}");
        }
        let a = CString::new(ad)?;
        let oge = unsafe { (self.f.get_by_name)(hat, a.as_ptr()) };
        if oge.is_null() {
            unsafe { (self.f.object_unref)(hat) };
            bail!("boru hattında '{ad}' adlı öğe yok");
        }
        if unsafe { (self.f.set_state)(hat, GST_STATE_PLAYING) } == 0 {
            unsafe {
                (self.f.object_unref)(oge);
                (self.f.object_unref)(hat);
            }
            bail!("boru hattı başlatılamadı (GST_STATE_CHANGE_FAILURE)\n  {tanim}");
        }
        Ok(BoruHatti { g: self, hat, oge, appsrc })
    }
}

/// Çalışan bir boru hattı ve uygulama tarafındaki öğesi (appsink ya da appsrc).
pub struct BoruHatti<'g> {
    g: &'g Gst,
    hat: Ptr,
    oge: Ptr,
    appsrc: bool,
}

unsafe impl Send for BoruHatti<'_> {}
// appsink/appsrc çağrıları GStreamer'da iş parçacığı güvenli (kendi kilitleri var).
unsafe impl Sync for BoruHatti<'_> {}

/// appsink'ten çekilen bir kare: genişlik, yükseklik ve baytları (kopya).
pub struct Kare {
    pub en: usize,
    pub boy: usize,
    pub veri: Vec<u8>,
}

impl BoruHatti<'_> {
    /// appsink'ten bir kare çeker (en çok `zaman_asimi_sn` bekler). Akış bittiyse ya da kare yoksa None.
    pub fn cek(&self, zaman_asimi_sn: f64) -> Option<Kare> {
        let f = &self.g.f;
        unsafe {
            let ornek = (f.pull_sample)(self.oge, (zaman_asimi_sn * GST_SECOND as f64) as u64);
            if ornek.is_null() {
                return None;
            }
            let (mut en, mut boy) = (0, 0);
            let caps = (f.sample_caps)(ornek);
            if !caps.is_null() {
                let st = (f.caps_structure)(caps, 0);
                if !st.is_null() {
                    (f.structure_int)(st, c"width".as_ptr(), &mut en);
                    (f.structure_int)(st, c"height".as_ptr(), &mut boy);
                }
            }
            let tampon = (f.sample_buffer)(ornek);
            let mut bilgi: MapInfo = std::mem::zeroed();
            let mut veri = Vec::new();
            if !tampon.is_null() && (f.buffer_map)(tampon, &mut bilgi, GST_MAP_READ) != 0 {
                veri.extend_from_slice(std::slice::from_raw_parts(bilgi.data, bilgi.size));
                (f.buffer_unmap)(tampon, &mut bilgi);
            }
            (f.mini_unref)(ornek);
            Some(Kare { en: en.max(0) as usize, boy: boy.max(0) as usize, veri })
        }
    }

    /// appsrc'ye bir kare iter (kopyalar; zaman damgasını appsrc `do-timestamp=true` ile kendisi koyar).
    pub fn it(&self, veri: &[u8]) -> Result<()> {
        let f = &self.g.f;
        unsafe {
            let tampon = (f.buffer_new_allocate)(ptr::null_mut(), veri.len(), ptr::null_mut());
            if tampon.is_null() {
                bail!("GStreamer tampon ayrılamadı");
            }
            (f.buffer_fill)(tampon, 0, veri.as_ptr() as *const c_void, veri.len());
            let r = (f.push_buffer)(self.oge, tampon); // tampon sahipliği appsrc'ye geçer
            if r != 0 {
                bail!("appsrc kareyi almadı (GstFlowReturn {r})");
            }
        }
        Ok(())
    }
}

impl BoruHatti<'_> {
    /// Boru hattını "akış bitti" (EOS) gönderip kapatır; kapanış `sinir` içinde bitmezse beklemeden döner
    /// (false). Kartın ölçekleyici eklentisi (tiovxmultiscaler) EOS'suz NULL geçişinde takılabiliyor (25.11.2026);
    /// gst-launch -e gibi önce EOS gönderilir, kapanış ayrı iş parçacığında yapılır ki program asılı kalmasın.
    pub fn kapat(self, sinir: std::time::Duration) -> bool {
        let f = &self.g.f;
        if !self.appsrc && tcp_soketlerini_kes() > 0 {
            // Telefon kaynağı (tcpclientsrc): bağlantıyı biz kestik, kaynak kendi EOS'unu üretir. Kod çözücü
            // (wave5) elindeki kareleri bitirsin diye EOS gelene kadar kalan kareler çekilip atılır. Yarım işle
            // kapatılan kod çözücü çekirdekte v4l2_m2m_cancel_job'da sonsuza dek bekliyor, süreç öldürülemiyor
            // ve kart ancak güç kesilince düzeliyordu (01.12.2026). Kamera uygulaması durunca olan da budur.
            let son = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while std::time::Instant::now() < son {
                unsafe {
                    let o = (f.pull_sample)(self.oge, GST_SECOND / 5);
                    if !o.is_null() {
                        (f.mini_unref)(o);
                    } else if (f.sink_is_eos)(self.oge) != 0 {
                        break;
                    }
                }
            }
        }
        unsafe {
            if self.appsrc {
                (f.end_of_stream)(self.oge);
            } else {
                (f.send_event)(self.hat, (f.event_new_eos)());
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(150));
        let (hat, oge) = (self.hat as usize, self.oge as usize);
        let (set_state, unref) = (f.set_state, f.object_unref);
        std::mem::forget(self);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            unsafe {
                set_state(hat as Ptr, GST_STATE_NULL);
                unref(oge as Ptr);
                unref(hat as Ptr);
            }
            let _ = tx.send(());
        });
        rx.recv_timeout(sinir).is_ok()
    }
}

/// Sürecin açık TCP soketlerini (yalnız AF_INET/AF_INET6, SOCK_STREAM) iki yönde kapatır; kaç tane bulduğunu
/// döndürür (önceden kapatılmışlar dahil). Süreçte TCP yalnız telefon kaynağının tcpclientsrc'si kullanır (yayın UDP, hızlandırıcı karakter
/// aygıtları). Kapatılan soketi okuyan tcpclientsrc 0 bayt alır ve akışı EOS ile bitirir.
#[cfg(target_os = "linux")]
pub fn tcp_soketlerini_kes() -> usize {
    extern "C" {
        fn getsockopt(fd: c_int, seviye: c_int, ad: c_int, deger: *mut c_void, uzunluk: *mut u32) -> c_int;
        fn getsockname(fd: c_int, adres: *mut c_void, uzunluk: *mut u32) -> c_int;
        fn shutdown(fd: c_int, nasil: c_int) -> c_int;
    }
    const SOL_SOCKET: c_int = 1;
    const SO_TYPE: c_int = 3;
    const SOCK_STREAM: c_int = 1;
    const AF_INET: u16 = 2;
    const AF_INET6: u16 = 10;
    const SHUT_RDWR: c_int = 2;
    let mut n = 0;
    for fd in 3..1024 {
        let mut tip: c_int = 0;
        let mut l = std::mem::size_of::<c_int>() as u32;
        if unsafe { getsockopt(fd, SOL_SOCKET, SO_TYPE, &mut tip as *mut c_int as *mut c_void, &mut l) } != 0
            || tip != SOCK_STREAM
        {
            continue;
        }
        let mut adres = [0u8; 128];
        let mut al = adres.len() as u32;
        if unsafe { getsockname(fd, adres.as_mut_ptr() as *mut c_void, &mut al) } != 0 {
            continue;
        }
        let aile = u16::from_ne_bytes([adres[0], adres[1]]);
        if aile == AF_INET || aile == AF_INET6 {
            // Daha önce kapatılmış soket için hata dönebilir; önemli olan kaynağın TCP kullandığını bilmek.
            unsafe { shutdown(fd, SHUT_RDWR) };
            n += 1;
        }
    }
    n
}

#[cfg(not(target_os = "linux"))]
pub fn tcp_soketlerini_kes() -> usize {
    0
}

impl Drop for BoruHatti<'_> {
    fn drop(&mut self) {
        let f = &self.g.f;
        unsafe {
            if self.appsrc {
                (f.end_of_stream)(self.oge); // kodlayıcıyı boşalt
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
            (f.set_state)(self.hat, GST_STATE_NULL);
            (f.object_unref)(self.oge);
            (f.object_unref)(self.hat);
        }
    }
}
