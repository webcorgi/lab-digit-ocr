# 1단계: 로컬 학습 및 ONNX 변환 가이드

## 1. 환경 준비 (로컬 PC 또는 Google Colab)
> **주의:** `training/requirements-train.txt`는 학습 전용 환경(로컬 GPU 또는 Colab 무료 T4)에만 설치합니다. 배포 환경(`backend/`)에는 절대 설치하지 않습니다.

```bash
cd training
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements-train.txt
```

Google Colab을 사용할 경우 `training/notebooks/colab_train_pipeline.ipynb`를 그대로 열어 순서대로 실행하면 됩니다.

## 2. 데이터셋 준비
### 2-1. 초기 부트스트랩 (합성 연구실 표/숫자 데이터)
실제 연구실 필기체 데이터를 수집하기 전에 파이프라인을 즉시 검증할 수 있습니다.
```bash
python synthetic_data.py --task all --out-dir data/synthetic \
  --rec-train 6000 --rec-val 600 \
  --det-train 400 --det-val 80
```

### 2-2. 실제 연구실 데이터 형식
- **영역 탐지 (YOLO11n)**: 단일 클래스 `0: number_cell` 라벨 (`images/{train,val}`, `labels/{train,val}`, `dataset.yaml`)
- **숫자열 인식**: `images/*.png` + `train.csv` / `val.csv` (`filename,label`, 단 `label`은 반드시 `0123456789.,-`만 포함)

## 3. 영역 탐지 모델(YOLO11n) 학습 및 ONNX 변환
```bash
python train_detector.py \
  --data data/synthetic/detector/dataset.yaml \
  --epochs 40 \
  --imgsz 640 \
  --export-dir ../backend/models
```
- 결과물: `backend/models/detector.onnx` (~10 MB)
- 숫자는 좌우/상하 반전 시 의미가 깨지므로 `fliplr=0.0`, `flipud=0.0`, `mosaic=0.0`이 기본 고정되어 있습니다.

## 4. 숫자열 인식 모델 학습 및 ONNX 변환 (택 1)

### 옵션 A: 자체 초경량 `DigitCRNN` (~0.9 MB INT8 / ~3 MB FP32, 권장)
출력층 자체가 `blank + 0123456789.,-` 14개 클래스로 물리적 고정되어 오인식을 원천 차단합니다.
```bash
python train_recognizer.py \
  --data-dir data/synthetic/recognizer \
  --epochs 25 \
  --batch-size 64 \
  --quantize-int8 \
  --export-dir ../backend/models
```

### 옵션 B: 사전학습 `PARSeq-Tiny` 숫자 전용 마스킹 변환 (~7 MB INT8)
사전학습 PARSeq 모델의 ONNX 그래프 내부에 `-1e4` 로짓 마스크를 삽입해 `<eos>`와 `0123456789.,-` 외 문자(알파벳 등) 출력을 원천 차단합니다.
```bash
python export_parseq_onnx.py \
  --variant parseq_tiny \
  --quantize-int8 \
  --export-dir ../backend/models
```

## 5. PyTorch 없이 CPU 전용 ONNX 검증
```bash
python verify_onnx.py --models-dir ../backend/models
```
- `torch`가 import되지 않은 상태에서 `onnxruntime` (`CPUExecutionProvider`)만으로 텐서 규격, 문자집합 위반 여부, CPU 지연 시간, 파일 용량을 검증합니다.
