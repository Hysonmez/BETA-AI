"""GPU egitim ortami icin yama (yalniz yolox_s_lite_iha.py yukler).

mmcv derlenmis islemleri olmadan (ya da yalniz CPU islemleriyle) kurulan ortamlarda
Dogrulamadaki NMS GPU tensoru alinca "cuda icin gerceklenmemis" hatasi verir.
nms burada torchvision'in NMS'ine yonlendiriliyor; offset=0 ile tanim ayni
(kutu genisligine +1 eklenmez), donus bicimi de mmcv'ninkiyle ayni: (dets, keep).
"""
import torch
import torchvision
import mmcv.ops.nms as _mmcv_nms


def nms(boxes, scores, iou_threshold, offset=0, score_threshold=0, max_num=-1):
    assert offset == 0, "yalniz offset=0 destekleniyor"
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


# batched_nms, nms islemini kendi modulunun icinden eval ile ariyor
_mmcv_nms.nms = nms
