"""YOLOX-s-lite eğitimi, Windows'ta GPU ile (mevcut torch CUDA 12.8 + mmengine + mmcv-lite).

TI'ın eğitim ortamı torch 2.4'e sabit ve o sürümde Blackwell (sm_120) çekirdeği yok. Burada aynı TI
kaynak ağacı (edgeai-mmdetection r11) ve aynı yapılandırma (yolox_s_lite_iha.py) kullanılır;
farklar:
  - mmcv.ops yerine mmcv_ops_yedek.py (NMS torchvision ile; YOLOX eğitimi başka mmcv işlemi kullanmaz);
    edgeai_torchmodelopt da orada boş pakete bağlanır (eğitimde kullanılmaz, torch 2.11 ile yüklenmiyor)
  - TI'ın train.py'si yerine mmengine Runner. TI'ın "lite" dönüşümü (model_surgery=1) bu modelde
    yalnız etkinleştirmeleri ReLU yapar; yapılandırma bunu zaten açıkça istiyor (act_cfg=ReLU),
    yani eğitilen ağ kartta derlenen ağla aynıdır. Dışa aktarma TI'ın torch2onnx'iyle yapılır.
  - karma duyarlıklı eğitim (AMP)

Kullanım:
  set TENSORLAB=<edgeai-tensorlab>  (edgeai-mmdetection'ı içeren klasör)
  python egit_win.py --veri <json klasoru> --goruntu <karo kok klasoru> --cikis <calisma klasoru>
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")   # mmengine kontrol noktaları numpy içerir
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")  # TI mmdet eski protobuf kodu
BURASI = Path(__file__).resolve().parent
sys.path.insert(0, str(BURASI))
import mmcv_ops_yedek  # noqa: E402,F401  (mmdet'ten önce; veri yükleyici işçilerinde de çalışır)
import setuptools  # noqa: E402,F401  (Python 3.12+'da distutils yok; mmengine ortam bilgisi için istiyor)

TENSORLAB = Path(os.environ.get("TENSORLAB", BURASI.parents[3] / "tensorlab"))
sys.path.insert(0, str(TENSORLAB / "edgeai-mmdetection"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yapi", default=str(BURASI / "yolox_s_lite_iha.py"))
    ap.add_argument("--veri", required=True, help="train.json ve val.json'ın klasörü")
    ap.add_argument("--goruntu", required=True, help="json'daki 'train/...' yollarının kökü")
    ap.add_argument("--onegitim", required=True, help="başlangıç ağırlığının klasörü")
    ap.add_argument("--cikis", required=True)
    ap.add_argument("--isci", type=int, default=4)
    ap.add_argument("--tur", type=int, default=0, help="0: yapılandırmadaki tur sayısı")
    ap.add_argument("--devam", action="store_true", help="son kontrol noktasından sürdür")
    a = ap.parse_args()

    os.environ["TENSORLAB"] = TENSORLAB.as_posix()
    os.environ["IHA_VERI"] = Path(a.veri).as_posix()
    os.environ["IHA_ONEGITIM"] = Path(a.onegitim).as_posix()
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmdet.utils import register_all_modules
    register_all_modules()

    cfg = Config.fromfile(a.yapi)
    goruntu = Path(a.goruntu).as_posix() + "/"
    cfg.train_dataloader.dataset.dataset.data_prefix = dict(img=goruntu)
    cfg.val_dataloader.dataset.data_prefix = dict(img=goruntu)
    cfg.test_dataloader.dataset.data_prefix = dict(img=goruntu)
    # Windows'ta her veri işçisi torch'u yeniden yükler (~1,9 GB bellek taahhüdü); doğrulama işçileri
    # her doğrulamada yeniden doğduğu için ana süreçte yüklenir (sayfa dosyası büyümesin)
    cfg.train_dataloader.num_workers = a.isci
    cfg.val_dataloader.num_workers = 0
    cfg.val_dataloader.persistent_workers = False
    cfg.test_dataloader.num_workers = 0
    cfg.test_dataloader.persistent_workers = False
    cfg.pop("convert_to_lite_model", None)
    cfg.optim_wrapper.type = "AmpOptimWrapper"
    cfg.optim_wrapper.loss_scale = "dynamic"
    if a.tur:
        cfg.max_epochs = a.tur
        cfg.train_cfg.max_epochs = a.tur
    cfg.work_dir = str(Path(a.cikis))
    if a.devam:
        cfg.resume = True
    Runner.from_cfg(cfg).train()


if __name__ == "__main__":
    main()
