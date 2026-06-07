# -*- coding: utf-8 -*-
"""Fig1 — 학습 단계별 LOL eval15 PSNR/SSIM 추출.

각 학습 단계의 체크포인트 Generator 를 로드하여 LOL eval15(15쌍, 256x256)에서
PSNR/SSIM 을 측정한다. 아키텍처(conv_config/base_filters/use_attention)는
체크포인트 내부 메타데이터로 자동 복원하기 위해 deploy/benchmark.py 의
load_pytorch_generator 를 그대로 재사용한다 — 이미 LoLI-30K=20.95 측정에 쓴 로더와 동일.
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

# 프로젝트 루트(CODES/)를 import 경로에 등록
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch
from data import get_eval_loader
from utils import psnr_metric, ssim_metric
from deploy.benchmark import load_pytorch_generator

# LOL eval15 데이터 경로 (입력 256x256)
DATA_ROOT = r"c:/대학교/LUNA_paperWORKS/SmallSizePM_GAN_model/DataSet/LOLdataset"
IMAGE_SIZE = 256

# 학습 단계 -> 체크포인트 매핑 (프로젝트 진행 순서)
STAGES = {
    "GAN":      "checkpoints/best.pth",                         # 1-stage GAN (legacy, train.py)
    "2-stage":  "checkpoints/stage2_best.pth",                  # 2-stage 최종 (legacy base 모델)
    "Hybrid":   "checkpoints/hybrid_v1_stage2_best.pth",        # hybrid_v1 최종 (LOL 학습)
    "LOL-v2":   "checkpoints/ext_lol_v2_real_stage2_best.pth",  # LOL-v2 real 확장 학습
    "LoLI-30K": "checkpoints/loli_street_30000_stage2_best.pth",# LoLI-Street 30K 최종
}


@torch.no_grad()
def eval_ckpt(ckpt_path: Path, loader, device: str):
    """체크포인트 1개를 LOL eval15 전체에서 PSNR/SSIM 평균 측정."""
    G = load_pytorch_generator(ckpt_path, device=device)
    psnr_sum = ssim_sum = 0.0
    n = 0
    for low, high in loader:
        low = low.to(device, non_blocking=True)
        high = high.to(device, non_blocking=True)
        fake = G(low).clamp(-1.0, 1.0)
        bs = low.size(0)
        psnr_sum += psnr_metric(fake, high) * bs
        ssim_sum += ssim_metric(fake, high) * bs
        n += bs
    return psnr_sum / max(n, 1), ssim_sum / max(n, 1), n


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader = get_eval_loader(DATA_ROOT, batch_size=1, num_workers=2, image_size=IMAGE_SIZE)
    n_pairs = len(loader.dataset)
    print(f"[fig1] device={device}  eval15 pairs={n_pairs}  image_size={IMAGE_SIZE}")
    print("-" * 70)

    out = {}
    for stage, rel in STAGES.items():
        ckpt = (_ROOT / rel).resolve()
        if not ckpt.is_file():
            print(f"  [skip] {stage:9s}  파일 없음 -> {ckpt}")
            out[stage] = None
            continue
        try:
            psnr, ssim, n = eval_ckpt(ckpt, loader, device)
            out[stage] = {"psnr": round(float(psnr), 4), "ssim": round(float(ssim), 4),
                          "ckpt": rel, "n": n}
            print(f"  [ok]   {stage:9s}  PSNR={psnr:6.4f}  SSIM={ssim:6.4f}  ({rel})")
        except Exception as e:
            print(f"  [fail] {stage:9s}  {type(e).__name__}: {e}")
            out[stage] = {"error": f"{type(e).__name__}: {e}", "ckpt": rel}

    print("-" * 70)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    # 중간 산출물 저장
    (_ROOT / "figure_extract").mkdir(exist_ok=True)
    with open(_ROOT / "figure_extract" / "fig1_out.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
