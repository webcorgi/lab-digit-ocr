# 1단계: 로컬 PC / Google Colab 학습 및 ONNX 변환 (`training/`)

> **핵심 원칙:** 이 폴더(`training/`)는 학습과 ONNX 변환 전용입니다. `backend/` Docker 이미지(Cloud Run)에는 절대 복사되지 않습니다.

## 1. 모델 구성 (LLM/VLM 미사용, 초경량 전용 모델)
1. **영역 탐지 (`detector.onnx`)**: `YOLO11n` 단일 클래스(`number_cell`) 탐지기 (~10 MB)
2. **숫자열 인식 (`recognizer.onnx`)**: 아래 2가지 중 선택 가능 (둘 다 `backend/`에서 자동 호환)
   - **옵션 A — `DigitCRNN` (`train_recognizer.py`)**: `blank + 0123456789.,-` 14클래스 고정 초경량 CRNN (~3 MB FP32 / ~0.9 MB INT8)
   - **옵션 B — `PARSeq-Tiny` (`export_parseq_onnx.py`)**: 사전학습 PARSeq 그래프 내부에 `-1e4` 로짓 마스크를 내장하여 `<eos>`와 `0123456789.,-` 외 문자 출력을 원천 차단 (~7 MB INT8)

## 2. 빠른 실행 순서
```bash
cd training
pip install -r requirements-train.txt

# 1) 초기 테스트용 합성 연구실 표/숫자 데이터셋 생성
python synthetic_data.py --task all --out-dir data/synthetic

# 2) YOLO11n 영역 탐지 학습 + ONNX 변환
python train_detector.py --data data/synthetic/detector/dataset.yaml --epochs 40 --export-dir ../backend/models

# 3) 숫자열 인식기 학습 + ONNX 변환 (택 1)
python train_recognizer.py --data-dir data/synthetic/recognizer --epochs 25 --quantize-int8 --export-dir ../backend/models
# 또는 사전학습 PARSeq-Tiny 마스킹 변환:
# python export_parseq_onnx.py --variant parseq_tiny --quantize-int8 --export-dir ../backend/models

# 4) PyTorch 없이 CPU onnxruntime 단독 검증
python verify_onnx.py --models-dir ../backend/models
```

## 3. Active Learning 재학습 루프 (오답 100~200장 누적 시)
웹 UI에서 신뢰도 95% 미만 셀을 수정·저장한 피드백 JSON/JSONL을 병합해 재학습하고 `.onnx` 파일만 교체합니다.
```bash
python active_learning_merge.py --input ../backend/active_learning_data/feedback.jsonl --out-dir data/active_learning
python train_recognizer.py \
  --data-dir data/synthetic/recognizer \
  --active-learning-dir data/active_learning \
  --al-weight 3 \
  --resume checkpoints/recognizer/best_digit_crnn.pt \
  --quantize-int8 \
  --export-dir ../backend/models
python verify_onnx.py --models-dir ../backend/models
```
