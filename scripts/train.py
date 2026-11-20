"""Train A (no augmentation) or B (pixel augmentation); keep only best.pt."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(WANDB_DISABLED="true", NO_ALBUMENTATIONS_UPDATE="1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs/.ultralytics"))

import albumentations as A
from ultralytics import YOLO, settings
from ultralytics.models.yolo.detect import DetectionTrainer


class Trainer(DetectionTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.best_map = float("-inf")
        self.last = self.best 

    def save_metrics(self, metrics):
        values = " | ".join(f"{key}={value:.4f}" for key, value in metrics.items() if not key.startswith("lr/"))
        print(f"Epoch {self.epoch + 1}/{self.epochs} | {values}", flush=True)

    def save_model(self):
        score = self.metrics["metrics/mAP50-95(B)"]
        if score > self.best_map:
            self.best_map = score
            return super().save_model()


def pixel_augmentation():
    with (ROOT / "configs/aug.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    transforms = {
        "blur": A.Blur, "motion_blur": A.MotionBlur, "gauss_noise": A.GaussNoise,
        "iso_noise": A.ISONoise, "random_brightness_contrast": A.RandomBrightnessContrast,
        "jpeg_compression": A.ImageCompression,
    }
    return [A.Compose([cls(**config[key]) for key, cls in transforms.items()], p=config["p"])]


def train(run, data, **overrides):
    """Train one version. A/B share settings; B adds train-only pixel noise.

    Example: train("A", "data.yaml", epochs=50, batch=16, project="runs/detect")
    The checkpoint improves only when clean validation mAP50-95 increases.
    """
    if run not in ("A", "B"):
        raise ValueError("run must be 'A' or 'B'")
    with (ROOT / "configs/train.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["device"] = "0,1"  
    config.update(overrides)
    model = config.pop("model")
    config.update(dict.fromkeys(("degrees", "translate", "scale", "shear", "perspective",
                                "flipud", "fliplr", "mosaic", "mixup", "cutmix", "copy_paste",
                                "multi_scale", "hsv_h", "hsv_s", "hsv_v", "bgr"), 0.0))
    config.update(data=str(data), name=f"{Path(model).stem}_{run}", close_mosaic=0,
                  save=True, save_period=-1, plots=False, val=True, deterministic=True)
    settings.update({key: False for key in ("wandb", "mlflow", "comet", "clearml") if key in settings})
    model = YOLO(model)
    model.train(trainer=Trainer, augmentations=[] if run == "A" else pixel_augmentation(), **config)
    return model.trainer.best
