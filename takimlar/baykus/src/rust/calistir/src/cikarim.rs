//! Model çıkarımı arka uçları. Hepsi aynı girişi alır (CHW f32, 640×640, BGR, 0–255) ve modelin 9 ham
//! çıkışını (kutu8, guven8, sinif8, kutu16, ..., sinif32) düz diziler olarak verir.

use anyhow::Result;

pub trait Cikarici {
    fn calistir(&mut self, giris: &[f32]) -> Result<Vec<Vec<f32>>>;
    fn ad(&self) -> String;
}

/// 640 giriş için çıkış adları ve uzunlukları (ONNX çıkış sırası).
pub fn cikis_duzeni(boyut: usize) -> Vec<(&'static str, usize, [usize; 4])> {
    let mut v = Vec::new();
    for (adim, adlar) in [(8, ["kutu8", "guven8", "sinif8"]), (16, ["kutu16", "guven16", "sinif16"]),
                          (32, ["kutu32", "guven32", "sinif32"])] {
        let n = boyut / adim;
        for (ad, c) in adlar.iter().zip([4usize, 1, 1]) {
            v.push((*ad, c * n * n, [1, c, n, n]));
        }
    }
    v
}

// ------------------------------------------------------------------ tract (saf Rust, CPU)
#[cfg(feature = "tract")]
pub mod tract_ {
    use super::*;
    use tract_onnx::prelude::*;

    pub struct TractCikarici {
        model: TypedRunnableModel<TypedModel>,
        boyut: usize,
        yol: String,
    }

    impl TractCikarici {
        pub fn yukle(yol: &str, boyut: usize) -> Result<Self> {
            let model = tract_onnx::onnx()
                .model_for_path(yol)?
                .with_input_fact(0, f32::fact([1, 3, boyut, boyut]).into())?
                .into_optimized()?
                .into_runnable()?;
            Ok(Self { model, boyut, yol: yol.to_string() })
        }
    }

    impl Cikarici for TractCikarici {
        fn calistir(&mut self, giris: &[f32]) -> Result<Vec<Vec<f32>>> {
            let b = self.boyut;
            let t = tract_ndarray::Array4::from_shape_vec((1, 3, b, b), giris.to_vec())?;
            let out = self.model.run(tvec!(Tensor::from(t).into()))?;
            out.iter().map(|o| Ok(o.as_slice::<f32>()?.to_vec())).collect()
        }
        fn ad(&self) -> String {
            format!("tract (CPU, saf Rust): {}", self.yol)
        }
    }
}

// ------------------------------------------------------------------ TIDL-RT (kart, C7x/MMA)
#[cfg(feature = "tidl")]
pub mod tidl;
