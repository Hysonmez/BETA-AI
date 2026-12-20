//! TIDL-RT arka ucu: derlenmiş modeli (artifacts/subgraph_0_tidl_net.bin + subgraph_0_tidl_io_1.bin)
//! kartın C7x/MMA hızlandırıcısında çalıştırır. Kütüphane (`libvx_tidl_rt.so`, t3-gem-o1-edgeai paketi)
//! çalışma anında yüklenir; TI'nin ONNX Runtime eklentisinin yaptığı çağrı sırası aynen izlenir
//! (arm-tidl REL.PSDK.ANALYTICS.11.00.00.06, common/tidl_runtimes_infer_common.cpp ve
//! tidl_onnxrt_common.cpp). Yapı tanımları itidl_rt.h ile aynı yerleşimde elle yazıldı (başlık dosyası
//! TI lisanslı olduğu için repoya kopyalanmadı); boyut ve alan konumları derleme anında denetlenir.

use std::ffi::{c_char, c_int, c_void};
use std::mem::{offset_of, size_of, MaybeUninit};
use std::path::Path;

use anyhow::{bail, Context, Result};
use libloading::os::unix::{Library as UnixLibrary, RTLD_GLOBAL, RTLD_NOW};
use libloading::{Library, Symbol};

use super::{cikis_duzeni, Cikarici};

const STRING_SIZE: usize = 512;
const DIM_MAX: usize = 6;
const PAD_DIM_MAX: usize = 4;
pub const TIDLRT_UINT8: i32 = 0;
pub const TIDLRT_FLOAT32: i32 = 6;
pub const TIDLRT_LT_NCHW: u32 = 0;

#[repr(C)]
pub struct Tensor {
    pub name: [c_char; STRING_SIZE],
    pub element_type: i32,
    pub num_dim: i32,
    pub dim_values: [i32; DIM_MAX],
    pub pitch: [i32; DIM_MAX - 1],
    pub pad_values: [i32; PAD_DIM_MAX],
    pub ptr: *mut c_void,
    pub data_offset: i32,
    pub layout: u32,
    pub zero_point: i32,
    pub scale: f32,
    pub mem_type: u32,
    pub buffer_size: i32,
}

#[repr(C)]
pub struct PerfStats {
    pub cp_in_time_start: u64,
    pub cp_in_time_end: u64,
    pub proc_time_start: u64,
    pub proc_time_end: u64,
    pub cp_out_time_start: u64,
    pub cp_out_time_end: u64,
}

type OkuFn = unsafe extern "C" fn(*const c_char, *mut c_void, i32, i32) -> i32;

#[repr(C)]
pub struct Params {
    pub net_ptr: *mut c_void,
    pub io_buf_desc_ptr: *mut c_void,
    pub net_capacity: i32,
    pub io_capacity: i32,
    pub flow_ctrl: u32,
    pub trace_log_level: i32,
    pub trace_write_level: i32,
    pub dump_net_init_backup_data: i32,
    pub trace_base_name: [c_char; STRING_SIZE],
    pub quant_range_expansion_factor: f32,
    pub quant_range_update_factor: f32,
    pub max_pre_empt_delay: f32,
    pub tidl_vprintf: *mut c_void,
    pub tidl_write_bin_to_file: *mut c_void,
    pub tidl_read_bin_from_file: Option<OkuFn>,
    pub stats: *mut PerfStats,
    pub target_priority: c_int,
    pub core_num: u32,
    pub core_start_idx: i32,
    pub release_io_tensors_at_create: i32,
    pub trace_subgraph_name: [c_char; STRING_SIZE],
    pub force_negative_test: u32,
    pub temp_buffer_dir: [c_char; STRING_SIZE],
}

// itidl_rt.h ile aynı yerleşim (LP64: aarch64 Linux). Değerler başlıktan clang ile ölçüldü.
const _: () = assert!(size_of::<Tensor>() == 616);
const _: () = assert!(offset_of!(Tensor, ptr) == 584);
const _: () = assert!(offset_of!(Tensor, data_offset) == 592);
const _: () = assert!(offset_of!(Tensor, buffer_size) == 612);
const _: () = assert!(size_of::<Params>() == 1648);
const _: () = assert!(offset_of!(Params, trace_base_name) == 40);
const _: () = assert!(offset_of!(Params, quant_range_expansion_factor) == 552);
const _: () = assert!(offset_of!(Params, tidl_vprintf) == 568);
const _: () = assert!(offset_of!(Params, stats) == 592);
const _: () = assert!(offset_of!(Params, target_priority) == 600);
const _: () = assert!(offset_of!(Params, release_io_tensors_at_create) == 612);
const _: () = assert!(offset_of!(Params, trace_subgraph_name) == 616);
const _: () = assert!(offset_of!(Params, force_negative_test) == 1128);
const _: () = assert!(offset_of!(Params, temp_buffer_dir) == 1132);

/// TI'nin TIDL_readBinFromFile karşılığı: dosyayı verilen arabelleğe oku.
unsafe extern "C" fn dosya_oku(ad: *const c_char, adres: *mut c_void, boyut: i32, adet: i32) -> i32 {
    let ad = std::ffi::CStr::from_ptr(ad).to_string_lossy().into_owned();
    match std::fs::read(&ad) {
        Ok(v) => {
            let n = (boyut as usize * adet as usize).min(v.len());
            std::ptr::copy_nonoverlapping(v.as_ptr(), adres as *mut u8, n);
            0
        }
        Err(_) => -1,
    }
}

fn ad_yaz(hedef: &mut [c_char; STRING_SIZE], ad: &str) {
    hedef.fill(0);
    for (h, b) in hedef.iter_mut().zip(ad.bytes().take(STRING_SIZE - 1)) {
        *h = b as c_char;
    }
}

pub struct TidlCikarici {
    _lib: Library,
    invoke: unsafe extern "C" fn(*mut c_void, *mut *mut Tensor, *mut *mut Tensor) -> i32,
    tensor_default: unsafe extern "C" fn(*mut Tensor) -> i32,
    delete: unsafe extern "C" fn(*mut c_void) -> i32,
    tutamac: *mut c_void,
    _io_desc: Vec<u8>,
    _stats: Box<PerfStats>,
    duzen: Vec<(&'static str, usize, [usize; 4])>,
    giris_adi: &'static str,
    cikislar: Vec<Vec<f32>>,
    giris_kopya: Vec<f32>,
    /// uint8 girişli derleme (artifacts/giris_uint8 işareti, araclar/onnx_uint8_giris.py): arabellek 4 kat küçük,
    /// float32→sabit nokta çevirisi ana işlemcide yapılmaz. Yoksa None (float32 giriş, eski derlemeler).
    giris_u8: Option<Vec<u8>>,
    klasor: String,
}

/// Kütüphaneyi TI'nin ONNX Runtime eklentisi gibi RTLD_NOW | RTLD_GLOBAL ile açar (kütüphanenin
/// kendi bağımlılıkları sembolleri birbirinden görebilsin). Sırayla denenir: DRONE_TIDL_LIB ortam
/// değişkeni, sistemin arama yolu, /usr/lib. Hepsi başarısızsa her denemenin hatası yazılır.
fn kutuphane_ac() -> Result<Library> {
    let mut adaylar: Vec<String> = Vec::new();
    if let Ok(y) = std::env::var("DRONE_TIDL_LIB") {
        adaylar.push(y);
    }
    adaylar.extend(["libvx_tidl_rt.so", "/usr/lib/libvx_tidl_rt.so", "/usr/lib/libvx_tidl_rt.so.1.0"].map(String::from));
    let mut hatalar = Vec::new();
    for ad in &adaylar {
        match unsafe { UnixLibrary::open(Some(ad), RTLD_NOW | RTLD_GLOBAL) } {
            Ok(l) => {
                eprintln!("TIDL kütüphanesi: {ad}");
                return Ok(l.into());
            }
            Err(h) => hatalar.push(format!("  {ad}: {h}")),
        }
    }
    bail!(
        "libvx_tidl_rt.so açılamadı. Denenenler:\n{}\nOlası nedenler: yapay zekâ paketi (t3-gem-o1-edgeai) \
         kurulu değil; kurulumdan sonra yeniden başlatılmadı; kütüphane başka bir klasörde \
         (DRONE_TIDL_LIB=/tam/yol ile göster).",
        hatalar.join("\n")
    )
}

/// Derlenmiş modelin giriş/çıkış tanımında beklenen adlar geçiyor mu? (Ad dizileri sıfırla bitirilmiş
/// metin olarak durur.) Tutmazsa model yanlış derlenmiş ya da başka bir modelin dosyası olabilir;
/// çıkarım yine denenir ama sonuçlar anlamsız çıkabilir, bu yüzden açıkça uyarılır.
fn io_adlarini_denetle(io: &[u8], beklenen: &[&str]) {
    let eksik: Vec<&str> = beklenen
        .iter()
        .copied()
        .filter(|ad| {
            // Ad ya tek başına (sıfırla biter) ya da TIDL'in eki ile ("kutu8_multicore_…") geçer. uint8 girişli
            // derlemede TIDL girişe modelin içindeki Cast çıkışının adını verir ("images_float").
            let var = |a: &[u8]| io.windows(a.len()).any(|w| w == a);
            let ad = ad.as_bytes();
            !(var(&[ad, b"\0"].concat()) || var(&[ad, b"_"].concat()))
        })
        .collect();
    if !eksik.is_empty() {
        eprintln!(
            "UYARI: derlenmiş modelin giriş/çıkış tanımında şu adlar bulunamadı: {}. \
             Model başka adlarla derlenmiş olabilir (beklenen: images, kutu8 … sinif32).",
            eksik.join(", ")
        );
    }
}

impl TidlCikarici {
    pub fn yukle(artifacts: &Path, boyut: usize) -> Result<Self> {
        Self::yukle_genel(artifacts, "images", 3 * boyut * boyut, cikis_duzeni(boyut))
    }

    /// Tek girişli herhangi bir derlenmiş model (29.11.2026: ikinci aşama sınıflayıcı, giriş "kirpma" 3×48×48,
    /// çıkış "logit" 3). Tespit modeli de bunun özel hâli.
    pub fn yukle_genel(artifacts: &Path, giris_adi: &'static str, giris_n: usize,
                       duzen: Vec<(&'static str, usize, [usize; 4])>) -> Result<Self> {
        let lib = kutuphane_ac()?;
        unsafe {
            let set_params: Symbol<unsafe extern "C" fn(*mut Params) -> i32> = lib.get(b"TIDLRT_setParamsDefault")?;
            let create: Symbol<unsafe extern "C" fn(*mut Params, *mut *mut c_void) -> i32> = lib.get(b"TIDLRT_create")?;
            let invoke: Symbol<unsafe extern "C" fn(*mut c_void, *mut *mut Tensor, *mut *mut Tensor) -> i32> =
                lib.get(b"TIDLRT_invoke")?;
            let tensor_default: Symbol<unsafe extern "C" fn(*mut Tensor) -> i32> = lib.get(b"TIDLRT_setTensorDefault")?;
            let delete: Symbol<unsafe extern "C" fn(*mut c_void) -> i32> = lib.get(b"TIDLRT_delete")?;

            let ag_yolu = artifacts.join("subgraph_0_tidl_net.bin");
            let io_yolu = artifacts.join("subgraph_0_tidl_io_1.bin");
            let mut ag = std::fs::read(&ag_yolu).with_context(|| format!("{} okunamadı", ag_yolu.display()))?;
            let mut io = std::fs::read(&io_yolu).with_context(|| format!("{} okunamadı", io_yolu.display()))?;

            let mut p = MaybeUninit::<Params>::zeroed().assume_init();
            if set_params(&mut p) != 0 {
                bail!("TIDLRT_setParamsDefault başarısız");
            }
            let mut stats = Box::new(MaybeUninit::<PerfStats>::zeroed().assume_init());
            p.stats = &mut *stats;
            p.net_capacity = ag.len() as i32;
            p.net_ptr = ag.as_mut_ptr() as *mut c_void;
            p.io_capacity = io.len() as i32;
            p.io_buf_desc_ptr = io.as_mut_ptr() as *mut c_void;
            p.tidl_read_bin_from_file = Some(dosya_oku);
            // DRONE_TIDL_IZ=1..3: TI'nin kendi iz çıktısı (hata ayıklama). Varsayılan sessiz.
            let iz: i32 = std::env::var("DRONE_TIDL_IZ").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            p.trace_log_level = iz;
            p.trace_write_level = 0;
            ad_yaz(&mut p.trace_subgraph_name, "subgraph_0");
            // temp_buffer_dir: TIDLRT_setParamsDefault'un değeri korunur (TI'nin kendi akışı gibi).
            let mut beklenen: Vec<&str> = vec![giris_adi];
            beklenen.extend(duzen.iter().map(|(ad, _, _)| *ad));
            io_adlarini_denetle(&io, &beklenen);
            eprintln!("TIDLRT_create çağrılıyor (model hızlandırıcıya yükleniyor)…");
            let mut tutamac: *mut c_void = std::ptr::null_mut();
            let durum = create(&mut p, &mut tutamac);
            if durum != 0 || tutamac.is_null() {
                bail!(
                    "TIDLRT_create başarısız (durum {durum}). Olası nedenler: hızlandırıcı çekirdekleri çalışmıyor \
                     (ls /sys/class/remoteproc ile bak), yetki yok (sudo ile dene), model bu paket sürümüyle \
                     derlenmemiş. Ayrıntı için DRONE_TIDL_IZ=2 ile yeniden çalıştır ve dmesg'e bak."
                );
            }
            drop(ag); // TI de create'ten sonra ağ arabelleğini bırakıyor; io tanımı yaşamalı
            let cikislar = duzen.iter().map(|(_, n, _)| vec![0f32; *n]).collect();
            Ok(Self {
                invoke: *invoke,
                tensor_default: *tensor_default,
                delete: *delete,
                _lib: lib,
                tutamac,
                _io_desc: io,
                _stats: stats,
                duzen,
                giris_adi,
                cikislar,
                giris_kopya: vec![0f32; giris_n],
                giris_u8: artifacts.join("giris_uint8").exists().then(|| vec![0u8; giris_n]),
                klasor: artifacts.display().to_string(),
            })
        }
    }

    fn tensor(&self, ad: &str, ptr: *mut c_void, boyut: i32, tip: i32) -> Result<Box<Tensor>> {
        let mut t = Box::new(unsafe { MaybeUninit::<Tensor>::zeroed().assume_init() });
        if unsafe { (self.tensor_default)(&mut *t) } != 0 {
            bail!("TIDLRT_setTensorDefault başarısız");
        }
        t.layout = TIDLRT_LT_NCHW;
        t.buffer_size = boyut;
        ad_yaz(&mut t.name, ad);
        t.element_type = tip;
        t.ptr = ptr;
        Ok(t)
    }
}

impl Cikarici for TidlCikarici {
    fn calistir(&mut self, giris: &[f32]) -> Result<Vec<Vec<f32>>> {
        let (gptr, n, tip) = if let Some(b) = self.giris_u8.as_mut() {
            // Ön işleme 0–255 tam sayı değerli f32 üretir; doğrudan bayta çevrilir (kayıp yok).
            // 30.11.2026: `as u8` doyurmalı çevirme vektörlenmiyordu (~2,7 ms). Ada'daki 2**23 hilesi (0 ≤ x < 2**23
            // tam sayısı için x + 2**23'ün bit deseninin alt baytı x'tir) + 4 çekirdeğe bölme.
            let parca = b.len().div_ceil(4);
            std::thread::scope(|s| {
                for (hb, kb) in b.chunks_mut(parca).zip(giris.chunks(parca)) {
                    s.spawn(move || {
                        for (h, k) in hb.iter_mut().zip(kb) {
                            *h = (*k + 8_388_608.0).to_bits() as u8;
                        }
                    });
                }
            });
            (b.as_mut_ptr() as *mut c_void, b.len() as i32, TIDLRT_UINT8)
        } else {
            self.giris_kopya.copy_from_slice(giris);
            (self.giris_kopya.as_mut_ptr() as *mut c_void, self.giris_kopya.len() as i32, TIDLRT_FLOAT32)
        };
        let mut giris_t = self.tensor(self.giris_adi, gptr, n, tip)?;
        let mut cikis_t: Vec<Box<Tensor>> = Vec::with_capacity(9);
        for i in 0..self.duzen.len() {
            let ptr = self.cikislar[i].as_mut_ptr() as *mut c_void;
            cikis_t.push(self.tensor(self.duzen[i].0, ptr, -1, TIDLRT_FLOAT32)?);
        }
        let mut gir: [*mut Tensor; 1] = [&mut *giris_t];
        let mut cik: Vec<*mut Tensor> = cikis_t.iter_mut().map(|t| &mut **t as *mut Tensor).collect();
        let durum = unsafe { (self.invoke)(self.tutamac, gir.as_mut_ptr(), cik.as_mut_ptr()) };
        if durum != 0 {
            bail!("TIDLRT_invoke başarısız (durum {durum})");
        }
        Ok(self.cikislar.clone())
    }
    fn ad(&self) -> String {
        let g = if self.giris_u8.is_some() { "uint8" } else { "float32" };
        format!("TIDL-RT (C7x/MMA, giriş {g}): {}", self.klasor)
    }
}

impl Drop for TidlCikarici {
    fn drop(&mut self) {
        unsafe {
            (self.delete)(self.tutamac);
        }
    }
}
