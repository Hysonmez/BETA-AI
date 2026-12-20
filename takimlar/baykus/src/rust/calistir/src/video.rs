//! Video okuma/yazma: ffmpeg alt süreci ile ham RGB kareler (boru üzerinden). Mac'te Homebrew ffmpeg,
//! kartta Ubuntu'nun ffmpeg paketi. Kamera için aynı okuyucu `v4l2` girişiyle çalışır.

use std::io::{Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use anyhow::{bail, Context, Result};

pub struct Bilgi {
    pub en: usize,
    pub boy: usize,
    pub fps: f64,
}

pub fn bilgi(yol: &str) -> Result<Bilgi> {
    let o = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate",
               "-of", "csv=p=0", yol])
        .output()
        .context("ffprobe çalıştırılamadı (ffmpeg kurulu mu?)")?;
    let s = String::from_utf8_lossy(&o.stdout);
    let p: Vec<&str> = s.trim().split(',').collect();
    if p.len() < 3 {
        bail!("{yol}: video bilgisi okunamadı ({})", String::from_utf8_lossy(&o.stderr).trim());
    }
    let fps = match p[2].split_once('/') {
        Some((a, b)) => a.parse::<f64>()? / b.parse::<f64>()?.max(1e-9),
        None => p[2].parse()?,
    };
    Ok(Bilgi { en: p[0].parse()?, boy: p[1].parse()?, fps })
}

pub struct Okuyucu {
    cocuk: Child,
    cikis: ChildStdout,
    pub bilgi: Bilgi,
}

impl Okuyucu {
    /// `sinir`: en çok bu kadar kare oku.
    pub fn ac(yol: &str, sinir: Option<usize>) -> Result<Self> {
        let bilgi = bilgi(yol)?;
        let mut k = Command::new("ffmpeg");
        k.args(["-v", "error", "-nostdin", "-i", yol]);
        if let Some(n) = sinir {
            k.args(["-frames:v", &n.to_string()]);
        }
        k.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout(Stdio::piped()).stderr(Stdio::inherit());
        let mut cocuk = k.spawn().context("ffmpeg başlatılamadı")?;
        let cikis = cocuk.stdout.take().unwrap();
        Ok(Self { cocuk, cikis, bilgi })
    }

    /// Sonraki kareyi `tampon`a oku (RGB, en×boy×3). Video bittiyse false.
    pub fn oku(&mut self, tampon: &mut Vec<u8>) -> Result<bool> {
        tampon.resize(self.bilgi.en * self.bilgi.boy * 3, 0);
        let mut dolu = 0;
        while dolu < tampon.len() {
            let n = self.cikis.read(&mut tampon[dolu..])?;
            if n == 0 {
                return Ok(false);
            }
            dolu += n;
        }
        Ok(true)
    }
}

impl Drop for Okuyucu {
    fn drop(&mut self) {
        let _ = self.cocuk.kill();
        let _ = self.cocuk.wait();
    }
}

pub struct Yazici {
    cocuk: Child,
    giris: Option<ChildStdin>,
}

impl Yazici {
    pub fn ac(yol: &str, en: usize, boy: usize, fps: f64) -> Result<Self> {
        let mut cocuk = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{en}x{boy}"),
                   "-r", &format!("{fps}"), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                   "-pix_fmt", "yuv420p", yol])
            .stdin(Stdio::piped())
            .spawn()
            .context("ffmpeg (yazıcı) başlatılamadı")?;
        let giris = cocuk.stdin.take();
        Ok(Self { cocuk, giris })
    }

    pub fn yaz(&mut self, kare: &[u8]) -> Result<()> {
        self.giris.as_mut().unwrap().write_all(kare)?;
        Ok(())
    }

    pub fn bitir(mut self) -> Result<()> {
        drop(self.giris.take());
        let d = self.cocuk.wait()?;
        if !d.success() {
            bail!("ffmpeg yazıcı hata ile bitti");
        }
        Ok(())
    }
}
