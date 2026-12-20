"""TI edgeai-yolox Nano Lite fine-tuning experiment (three original classes).

Use with TI edgeai-yolox commit cbdd9d85def4e55e3fbbf38c155e183e90ed5cc6.
MM_DATA and MM_OUTPUT point to the prepared COCO data and training output.
The existing best_ckpt.pth is a warm start, not a --resume checkpoint.
"""
import os
from pathlib import Path

from exps.default.yolox_nano_ti_lite import Exp as BaseExp


class Exp(BaseExp):
    def __init__(self):
        super().__init__()
        self.num_classes = 3
        self.data_dir = os.environ['MM_DATA']
        self.output_dir = os.environ.get('MM_OUTPUT', './YOLOX_outputs')
        self.train_ann = 'instances_train2017.json'
        self.val_ann = 'instances_val2017.json'
        self.input_size = self.test_size = (416, 416)
        self.random_size = (13, 13)
        self.max_epoch = 12
        self.warmup_epochs = 1
        self.no_aug_epochs = 4
        self.eval_interval = 2
        self.basic_lr_per_img = 0.00025 / 64
        self.data_num_workers = 4
        self.seed = 42
        self.mosaic_prob = 0.3
        self.enable_mixup = False
        self.test_conf = 0.001
        self.nmsthre = 0.65
        self.exp_name = 'medimotion_kasis_v2'

    def get_evaluator(self, *args, **kwargs):
        # Persist per-class AP as well as the normal COCO model-selection metric.
        import json
        import types
        import numpy as np
        from pycocotools.cocoeval import COCOeval

        evaluator = super().get_evaluator(*args, **kwargs)
        original = evaluator.evaluate_prediction

        def audited(instance, predictions, statistics):
            result = original(predictions, statistics)
            if predictions:
                gt = instance.dataloader.dataset.coco
                ev = COCOeval(gt, gt.loadRes(predictions), 'bbox')
                ev.evaluate()
                ev.accumulate()
                per_class = {}
                for i, cat in enumerate(ev.params.catIds):
                    precision = ev.eval['precision'][0, :, i, 0, -1]
                    valid = precision[precision >= 0]
                    per_class[gt.cats[cat]['name']] = float(np.mean(valid)) if len(valid) else 0.0
                output = Path(self.output_dir) / self.exp_name
                output.mkdir(parents=True, exist_ok=True)
                record = {'COCO_AP': float(result[0]), 'COCO_AP50': float(result[1]),
                          'AP50_per_class': per_class,
                          'road_AP50': float(np.mean([per_class['cukur'], per_class['kasis']]))}
                with (output / 'development-metrics.jsonl').open('a') as f:
                    f.write(json.dumps(record) + '\n')
                print('MEDIMOTION_DEVELOPMENT', json.dumps(record), flush=True)
            return result

        evaluator.evaluate_prediction = types.MethodType(audited, evaluator)
        return evaluator
