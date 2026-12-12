# ONNX Model Artifacts (`backend/models/`)

1단계(`training/`)에서 학습 및 변환한 아래 파일을 이 폴더에 배치한 뒤 Cloud Run에 배포합니다.

- `detector.onnx` *(선택/권장)*: YOLO11n 숫자 셀 영역 탐지 모델 (~10 MB). 미배치 시 규칙적인 격자 표에 한해 내장 순수 NumPy 격자 검출기가 폴백으로 동작합니다.
- `recognizer.onnx` *(필수)*: 숫자열 인식 모델 (`DigitCRNN` ~1~3 MB 또는 `PARSeq-Tiny` ~7 MB INT8). 출력 문자집합은 `0123456789.,-`로 강제됩니다.
- `model_meta.json`: 아키텍처(`crnn_ctc` 또는 `parseq`), 입력 크기, 신뢰도 기준치(`0.95`) 메타데이터.

## Active Learning 재배포 방법
오답 100~200장을 반영해 재학습한 뒤 이 폴더의 `recognizer.onnx`(및 `model_meta.json`)만 교체하고 `deploy/cloud-run-deploy.ps1` 또는 `deploy/cloud-run-deploy.sh`를 실행하면 됩니다.
