//! libjpeg-turbo (TurboJPEG API, `libturbojpeg.so.0`) ile JPEG çözme; çalışma anında açılır.
//! Kartta JPEG çözen donanım yok (Wave5 yalnız H.264/HEVC). TurboJPEG, DCT aşamasında 1/2 ölçekte
//! çözebildiği için 1080p MJPEG kare doğrudan 960×540 elde edilir: hem çözme hızlanır hem küçültme kısalır.
//! Kartta: `sudo apt install libturbojpeg` (Ubuntu 22.04 deposu, ~170 KB).

use std::ffi::{c_int, c_ulong, c_void};

use anyhow::{bail, Context, Result};
use libloading::os::unix::{Library, Symbol, RTLD_NOW};

const TJPF_RGB: c_int = 0;
const TJFLAG_FASTDCT: c_int = 2048;

type Baslik = unsafe extern "C" fn(*mut c_void, *const u8, c_ulong, *mut c_int, *mut c_int, *mut c_int, *mut c_int) -> c_int;
type Coz = unsafe extern "C" fn(*mut c_void, *const u8, c_ulong, *mut u8, c_int, c_int, c_int, c_int, c_int) -> c_int;

pub struct Cozucu {
    tutamac: *mut c_void,
    baslik: Baslik,
    coz: Coz,
    yok_et: unsafe extern "C" fn(*mut c_void) -> c_int,
    _kutuphane: Library,
}

unsafe impl Send for Cozucu {}

impl Cozucu {
    pub fn ac() -> Result<Self> {
        let k = unsafe { Library::open(Some("libturbojpeg.so.0"), RTLD_NOW) }
            .context("libturbojpeg.so.0 açılamadı (kartta: sudo apt install libturbojpeg)")?;
        unsafe {
            let init: Symbol<unsafe extern "C" fn() -> *mut c_void> = k.get(b"tjInitDecompress\0")?;
            let baslik: Symbol<Baslik> = k.get(b"tjDecompressHeader3\0")?;
            let coz: Symbol<Coz> = k.get(b"tjDecompress2\0")?;
            let yok_et: Symbol<unsafe extern "C" fn(*mut c_void) -> c_int> = k.get(b"tjDestroy\0")?;
            let tutamac = init();
            if tutamac.is_null() {
                bail!("tjInitDecompress başarısız");
            }
            Ok(Self { tutamac, baslik: *baslik, coz: *coz, yok_et: *yok_et, _kutuphane: k })
        }
    }

    /// JPEG'i RGB olarak çözer; `bolen` 1, 2, 4 ya da 8 (DCT ölçekleme). Dönüş: (en, boy).
    pub fn coz(&mut self, jpeg: &[u8], bolen: usize, cikti: &mut Vec<u8>) -> Result<(usize, usize)> {
        let (mut en, mut boy, mut alt, mut renk) = (0, 0, 0, 0);
        if unsafe { (self.baslik)(self.tutamac, jpeg.as_ptr(), jpeg.len() as c_ulong, &mut en, &mut boy, &mut alt, &mut renk) } != 0 {
            bail!("JPEG başlığı okunamadı");
        }
        let b = bolen.max(1) as c_int;
        // TurboJPEG ölçekli boyutu yukarı yuvarlar: TJSCALED(d, 1/b) = (d + b - 1) / b
        let (e, h) = ((en + b - 1) / b, (boy + b - 1) / b);
        cikti.resize(e as usize * h as usize * 3, 0);
        let r = unsafe {
            (self.coz)(self.tutamac, jpeg.as_ptr(), jpeg.len() as c_ulong, cikti.as_mut_ptr(), e, 0, h, TJPF_RGB, TJFLAG_FASTDCT)
        };
        if r != 0 {
            bail!("JPEG çözülemedi");
        }
        Ok((e as usize, h as usize))
    }
}

impl Drop for Cozucu {
    fn drop(&mut self) {
        unsafe { (self.yok_et)(self.tutamac) };
    }
}

/// NV12 (Y düzlemi + iç içe UV) → RGB, BT.601 sınırlı aralık (OpenCV `COLOR_YUV2RGB_NV12` ile aynı katsayılar).
/// `adim`: satır başına bayt (çözücü hizalama yapmış olabilir).
pub fn nv12_rgb(nv12: &[u8], en: usize, boy: usize, adim: usize, cikti: &mut Vec<u8>) {
    cikti.resize(en * boy * 3, 0);
    let uv0 = adim * boy;
    let doygun = |v: i32| v.clamp(0, 255) as u8;
    for y in 0..boy {
        let ys = &nv12[y * adim..y * adim + en];
        let uvs = &nv12[uv0 + (y / 2) * adim..uv0 + (y / 2) * adim + en];
        let o = &mut cikti[y * en * 3..(y + 1) * en * 3];
        for x in 0..en {
            let yy = (ys[x] as i32 - 16).max(0) * 1192; // 1.164·1024
            let u = uvs[x & !1] as i32 - 128;
            let v = uvs[(x & !1) + 1] as i32 - 128;
            o[x * 3] = doygun((yy + 1634 * v + 512) >> 10); // R = 1.164Y + 1.596V
            o[x * 3 + 1] = doygun((yy - 833 * v - 401 * u + 512) >> 10); // G = 1.164Y − 0.813V − 0.391U
            o[x * 3 + 2] = doygun((yy + 2066 * u + 512) >> 10); // B = 1.164Y + 2.018U
        }
    }
}
