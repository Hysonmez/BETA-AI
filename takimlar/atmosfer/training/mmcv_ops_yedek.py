"""Derlenmiş mmcv işlemleri olmadan TI edgeai-mmdetection ile eğitim için mmcv.ops yerine geçen modül.

Windows'ta GPU eğitimi mevcut torch (CUDA 12.8) ortamında, mmcv-lite ile yapılır; mmcv-lite derlenmiş
C++/CUDA işlemlerini (mmcv.ops) içermez. mmdet ise modüller yüklenirken mmcv.ops'tan onlarca ad alır.
YOLOX eğitimi bunlardan yalnız NMS'i (doğrulamada) kullanır: nms ve batched_nms burada torchvision ile
gerçeklenir (mmcv'deki tanımla aynı: offset=0, sınıflar kutu kaydırmayla ayrılır). Diğer adlar yalnız
içe aktarılabilsin diye boş sınıf/işlevdir; kullanılırsa açık bir hata verir.

mmdet'ten önce içe aktarılmalıdır (egit_win.py yapar).
"""
import importlib.abc
import importlib.machinery
import sys
import types

import torch
import torchvision


class _Yok:
    def __init__(self, *a, **k):
        raise NotImplementedError(f"{type(self).__name__}: bu ortamda derlenmiş mmcv işlemi yok")


def _yok_islev(ad):
    def islev(*a, **k):
        raise NotImplementedError(f"{ad}: bu ortamda derlenmiş mmcv işlemi yok")
    islev.__name__ = ad
    return islev


def nms(boxes, scores, iou_threshold, offset=0, score_threshold=0, max_num=-1):
    assert offset == 0, "yalnız offset=0 destekleniyor"
    numpy_mi = not isinstance(boxes, torch.Tensor)
    if numpy_mi:
        boxes, scores = torch.from_numpy(boxes), torch.from_numpy(scores)
    idx = torch.arange(len(scores), device=scores.device)
    if score_threshold > 0:
        gec = scores > score_threshold
        boxes, scores, idx = boxes[gec], scores[gec], idx[gec]
    keep = torchvision.ops.nms(boxes.float(), scores.float(), float(iou_threshold))
    if max_num > 0:
        keep = keep[:max_num]
    dets = torch.cat((boxes[keep], scores[keep].reshape(-1, 1)), dim=1)
    keep = idx[keep]
    if numpy_mi:
        return dets.numpy(), keep.numpy()
    return dets, keep


def batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic=False):
    """mmcv.ops.batched_nms ile aynı arayüz (döner kutular için değil)."""
    if nms_cfg is None:
        scores, inds = scores.sort(descending=True)
        return torch.cat([boxes[inds], scores[:, None]], -1), inds
    cfg = dict(nms_cfg)
    class_agnostic = cfg.pop("class_agnostic", class_agnostic)
    cfg.pop("type", None)
    cfg.pop("split_thr", None)
    if class_agnostic or len(boxes) == 0:
        kutular = boxes
    else:
        kaydir = idxs.to(boxes) * (boxes.max() + torch.tensor(1).to(boxes))
        kutular = boxes + kaydir[:, None]
    dets, keep = nms(kutular, scores, **cfg)
    return torch.cat([boxes[keep], dets[:, -1:]], -1), keep


GERCEK = {"nms": nms, "batched_nms": batched_nms}


class _Modul(types.ModuleType):
    def __getattr__(self, ad):
        if ad.startswith("__"):
            raise AttributeError(ad)
        if ad in GERCEK:
            return GERCEK[ad]
        nesne = type(ad, (_Yok,), {}) if ad[:1].isupper() else _yok_islev(ad)
        object.__setattr__(self, ad, nesne)
        return nesne

    def __setattr__(self, ad, deger):
        # alt modül yüklenince içe aktarma düzeni üst modüle aynı adla atar (ör. mmcv.ops.nms);
        # gerçek işlevin üzerine modül yazılmasın
        if ad in GERCEK and isinstance(deger, types.ModuleType):
            return
        object.__setattr__(self, ad, deger)


class _Paket(types.ModuleType):
    """edgeai_torchmodelopt yerine: küçük harfli ad alt paket, büyük harfli ad boş sınıf."""

    def __getattr__(self, ad):
        if ad.startswith("__"):
            raise AttributeError(ad)
        if ad[:1].isupper():
            nesne = type(ad, (_Yok,), {})
        else:
            nesne = _Paket(f"{self.__name__}.{ad}")
            nesne.__path__ = []
            sys.modules[nesne.__name__] = nesne
        object.__setattr__(self, ad, nesne)
        return nesne


# TI edgeai_torchmodelopt (model cerrahisi/nicemleme) mmdet yüklenirken içe aktarılıyor; torch 2.11'de
# kaldırılan torch.onnx._internal.jit_utils'e bağlı. Eğitimde kullanılmadığı için yerine boş paket konur.
YEDEKLER = {"mmcv.ops": _Modul, "edgeai_torchmodelopt": _Paket}


class _Bulucu(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, ad, yol, hedef=None):
        for kok in YEDEKLER:
            if ad == kok or ad.startswith(kok + "."):
                return importlib.machinery.ModuleSpec(ad, self, is_package=True)
        return None

    def create_module(self, spec):
        sinif = next(s for k, s in YEDEKLER.items() if spec.name == k or spec.name.startswith(k + "."))
        m = sinif(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, modul):
        pass


if not any(isinstance(b, _Bulucu) for b in sys.meta_path):
    sys.meta_path.insert(0, _Bulucu())
    for _ad in [k for k in sys.modules if any(k == y or k.startswith(y + ".") for y in YEDEKLER)]:
        del sys.modules[_ad]


# TI edgeai_torchmodelopt modül yüklenirken onnxsim'i de içe aktarıyor (yalnız ONNX dışa aktarmada
# kullanılır; eğitimde gerekmez, Python 3.13 için Windows paketi de yok)
try:
    import onnxsim  # noqa: F401
except ImportError:
    _onnxsim = types.ModuleType("onnxsim")
    _onnxsim.simplify = _yok_islev("onnxsim.simplify")
    sys.modules["onnxsim"] = _onnxsim
