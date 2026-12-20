//! Kartta (ve jüri düzeninde) takılmaya karşı iki sigorta:
//!
//! - **Sinyal:** Ctrl-C (SIGINT), jürinin süre aşımında gönderdiği SIGTERM ve SIGHUP yakalanır; döngüler
//!   `durdurulsun()` ile bunu görüp temiz çıkar, böylece hızlandırıcı `TIDLRT_delete` ile serbest kalır
//!   (zorla öldürülen süreç hızlandırıcıyı asılı bırakabilir; jüri takımları aynı kartta art arda çalıştırır).
//!   İkinci sinyalde beklemeden çıkılır.
//! - **Bekçi:** ayrı bir iş parçacığı son ilerleme anını izler; `sinir` saniye ilerleme olmazsa (ör. bir
//!   çıkarım çağrısı dönmüyorsa) açık bir iletiyle 124 koduyla çıkar. Böylece degerlendir.sh 1800 sn'lik
//!   jüri sınırını beklemeden bir sonraki (yedek) kademeye geçebilir.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

static DUR: AtomicBool = AtomicBool::new(false);

extern "C" {
    fn signal(sig: i32, isleyici: extern "C" fn(i32)) -> usize;
    fn _exit(kod: i32) -> !;
}

extern "C" fn yakala(sig: i32) {
    if DUR.swap(true, Ordering::SeqCst) {
        // İkinci sinyal: kullanıcı ya da jüri gerçekten bekleyemiyor.
        unsafe { _exit(128 + sig) }
    }
}

/// SIGHUP (1), SIGINT (2), SIGTERM (15) — Linux ve macOS'ta aynı numaralar.
pub fn sinyalleri_yakala() {
    for s in [1, 2, 15] {
        unsafe {
            signal(s, yakala);
        }
    }
}

pub fn durdurulsun() -> bool {
    DUR.load(Ordering::SeqCst)
}

/// Programın kendisi durdurmak istediğinde (ör. kare sınırı doldu): iş parçacıkları da görsün.
pub fn dur() {
    DUR.store(true, Ordering::SeqCst);
}

#[derive(Clone)]
pub struct Bekci {
    son_ms: Arc<AtomicU64>,
    t0: Instant,
}

impl Bekci {
    /// `sinir_sn <= 0` ise bekçi kapalıdır (dokun() yine çağrılabilir).
    pub fn baslat(sinir_sn: f64, is_adi: &'static str) -> Self {
        let b = Bekci { son_ms: Arc::new(AtomicU64::new(0)), t0: Instant::now() };
        if sinir_sn > 0.0 {
            let k = b.clone();
            std::thread::spawn(move || loop {
                std::thread::sleep(Duration::from_millis(500));
                let simdi = k.t0.elapsed().as_millis() as u64;
                let bekleme = (simdi - k.son_ms.load(Ordering::SeqCst)) as f64 / 1000.0;
                if bekleme > sinir_sn {
                    eprintln!(
                        "BEKÇİ: {is_adi} {bekleme:.0} sn'dir ilerlemiyor (sınır {sinir_sn:.0} sn); hızlandırıcı ya da \
                         kütüphane takılmış olabilir. Çıkılıyor (kod 124)."
                    );
                    unsafe { _exit(124) }
                }
            });
        }
        b
    }

    pub fn dokun(&self) {
        self.son_ms.store(self.t0.elapsed().as_millis() as u64, Ordering::SeqCst);
    }
}
