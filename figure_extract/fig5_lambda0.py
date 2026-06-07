# -*- coding: utf-8 -*-
"""Fig5 — λ=0 baseline 의 ExDark 100-subset mAP@0.5 측정.

λ sweep(lambda_sweep.py)의 λ>0 행들은 quick_exdark_eval 로 측정되었다
(ExDark Test split=3 에서 seed=42 로 100장 샘플, conf=0.25, image_size=256).
동일 함수/동일 seed 로 λ=0 baseline(=detection loss 미적용 LoLI-30K)을 측정해
sweep 표와 같은 기준의 baseline 행을 만든다.

LOL eval15 PSNR/SSIM(20.95/0.8365)은 Fig1 에서 동일 metric 으로 이미 측정됨 →
여기서는 100-subset mAP 만 추가 측정한다.
"""
from __future__ import annotations
import sys, json
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch
from deploy.benchmark import load_pytorch_generator      # conv_config 인식 로더 재사용
from train_detection_loss import setup_frozen_yolo, quick_exdark_eval

EXDARK = Path(r"c:/대학교/LUNA_paperWORKS/SmallSizePM_GAN_model/DataSet/ExDark")
CKPT   = _ROOT / "checkpoints" / "loli_street_30000_stage2_best.pth"  # LoLI-30K, det-loss 미적용 = λ=0
IMAGE_SIZE = 256
CONF = 0.25
SEED = 42
N = 100


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # λ=0 baseline = LoLI-30K 최종 G (detection-aware loss 적용 전)
    G = load_pytorch_generator(CKPT, device=device)
    # sweep 과 동일한 frozen YOLOv8n predict 모델 준비
    _, _, yolo_predict_model = setup_frozen_yolo(weights="yolov8n.pt", device=device)
    ex = quick_exdark_eval(
        G=G, exdark_root=EXDARK, yolo_predict_model=yolo_predict_model,
        image_size=IMAGE_SIZE, device=device, num_samples=N, conf=CONF, seed=SEED,
    )
    out = {
        "lambda": 0.0,
        "map50_100subset": round(float(ex["map50"]), 6) if ex else None,
        "map_100subset":   round(float(ex["map"]),   6) if ex else None,
        "p": round(float(ex["p"]), 4) if ex else None,
        "r": round(float(ex["r"]), 4) if ex else None,
        "n_images": ex["n_images"] if ex else None,
        "ckpt": "checkpoints/loli_street_30000_stage2_best.pth",
        "note": "Test split=3, seed=42, conf=0.25, image_size=256 (sweep λ>0 와 동일 기준)",
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open(_ROOT / "figure_extract" / "fig5_lambda0_out.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
