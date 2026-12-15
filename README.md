# 실험지 사진 → 엑셀 변환기 (`lab-digit-ocr`)

종이 실험지·측정표 사진을 올리면 AI가 손글씨 숫자를 읽어 **엑셀(`.xlsx`)**로 바꿔주는 무료 웹서비스입니다.  
틀린 숫자만 고쳐 쓰면 매일 새벽 3시에 AI가 스스로 학습해 점점 더 정확해집니다.

👉 **바로 사용하기:** https://lab.corg.app · `made by 김규일` *(최초 1회 연구실 비밀번호 입력)*

## 사용 방법

1. **사진 올리기**: 실험지 사진 1장 또는 여러 장을 화면에 끌어다 놓습니다. (돌아간 사진 자동 보정)
2. **노란 칸 확인**: AI가 헷갈린 숫자만 노란색으로 표시합니다.
3. **클릭해 수정**: 위 원본 사진을 보며 틀린 칸만 고치거나, 맞으면 `✓ 맞음 확인`(`Ctrl+Enter`)을 누릅니다.
4. **엑셀 저장**: `엑셀 다운로드` 또는 `표 복사` 클릭 (여러 장은 시트별로 한 파일에 저장).

## 한눈에 보는 작동 원리

```mermaid
flowchart LR
  A["1. 사진 업로드"] --> B["2. AI 숫자 판독"]
  B --> C["3. 노란 칸 확인·수정"]
  C --> D["4. 엑셀 저장 (.xlsx)"]
  C -. "수정 내역 자동 저장" .-> E["5. 새벽 3시 자동 재학습"]
  E -. "더 똑똑해진 AI 반영" .-> B
```

| 단계 | 하는 일 | 특징 |
|---|---|---|
| **사진 올리기** | 종이 표 사진 업로드 (다중 지원) | 90° 회전·기울기 자동 보정 |
| **AI 판독** | 칸별 숫자·날짜·제목 추출 | 확신 낮은 칸만 노란색 강조 |
| **수정 · 저장** | 원본 보며 즉시 수정 후 엑셀 저장 | 사진 장수만큼 시트 자동 생성 |
| **자동 학습** | 수정분 자동 누적 → 새벽 3시 재학습 | 수정 없는 날은 자동 휴식 (월 0원) |

---

## 개발자용 기술 문서

### 연구실 필기체 숫자 인식 & 엑셀(`.xlsx`) 변환 웹서비스 (`lab-digit-ocr`)

대학 연구실 측정표·실험노트의 **손글씨 숫자 이미지**를 업로드하면 초경량 CPU 전용 ONNX AI 모델로 숫자를 인식해 **엑셀(`.xlsx`)**로 변환해 주는 **월 유지비 0원(무료 구간 내)** 서버리스 웹서비스입니다.

---

## 라이브 프로덕션 주소 (월 유지비 0원)

* **웹서비스 (Cloudflare Pages)**: https://lab.corg.app (보조 주소: https://lab-digit-ocr.pages.dev)
* **ONNX 추론 API (Google Cloud Run, `asia-east1` Tier 1)**: https://lab-digit-ocr-api-5f4ry3kloq-de.a.run.app (`/health`)

---

## 핵심 아키텍처 원칙 (월 유지비 0원)

| 구분 | 구성 요소 | 무료 유지 제약 준수 |
|---|---|---|
| **1단계: 학습 (완전 분리)** | 로컬 PC / Google Colab (`training/`) | PyTorch, YOLO11, PARSeq/DigitCRNN 학습 후 `.onnx`만 추출 |
| **2단계: 추론 백엔드** | Google Cloud Run (`backend/`, CPU 전용) | `python:3.11-slim`, PyTorch/TF/CUDA 미포함, 도커 이미지 `< 0.5 GB`, `min-instances=0`, `1 vCPU / 1 GiB` |
| **저장소 관리** | Artifact Registry (`deploy/artifact-cleanup-policy.json`) | 최신 버전 **1개만 유지**하여 0.5 GB 무료 한도 초과 방지 |
| **3단계: 정적 프론트엔드** | Cloudflare Pages (`frontend/`) | React + Vite 정적 배포 (무료 무제한 대역폭), 저신뢰도(`<95%`) 셀 강조·수정·엑셀 다운로드 |
| **출력 문자집합 강제** | `0123456789.,-` (13자 고정) | 모델 출력층/로짓 마스크 + 런타임 디코더 2중 강제 차단 |
| **Active Learning** | 신뢰도 `< 95%` 크롭 자동 표시 & 오답 수집 | 오답 100~200장 누적 → 로컬/Colab 재학습 → `recognizer.onnx` 교체 후 재배포 |

---

## 폴더 구조

```text
lab-digit-ocr/
├── training/                 # [1단계] 학습 및 ONNX 변환 (배포 이미지에 절대 미포함)
│   ├── charset.py            # 허용 문자집합 0123456789.,- 상수 & CTC/PARSeq 마스크
│   ├── models/digit_crnn.py  # 초경량 숫자열 CRNN (~3 MB FP32 / ~0.9 MB INT8)
│   ├── synthetic_data.py     # 합성 연구실 표/숫자 데이터셋 생성기
│   ├── train_detector.py     # YOLO11n 표 내 숫자 셀 탐지 학습 + detector.onnx 추출
│   ├── train_recognizer.py   # DigitCRNN 학습 + Active Learning 병합 + recognizer.onnx 추출
│   ├── export_parseq_onnx.py # 사전학습 PARSeq-Tiny 숫자 마스킹 ONNX 변환기
│   ├── verify_onnx.py        # PyTorch 없이 CPU onnxruntime 단독 검증
│   ├── active_learning_merge.py # 오답 100~200장 병합 도구
│   └── notebooks/colab_train_pipeline.ipynb
│
├── backend/                  # [2단계] Google Cloud Run CPU 전용 추론 API
│   ├── Dockerfile            # python:3.11-slim (< 0.5 GB)
│   ├── requirements.txt      # FastAPI + uvicorn + onnxruntime(CPU) + openpyxl + Pillow + NumPy
│   ├── models/               # detector.onnx, recognizer.onnx, model_meta.json 배치 위치
│   ├── app/
│   │   ├── main.py           # /health, /api/v1/recognize, /api/v1/export-xlsx, /api/v1/feedback
│   │   ├── inference.py      # CPU ONNXRuntime 추론 (YOLO11 + PARSeq/DigitCRNN + 격자 폴백)
│   │   ├── preprocessing.py  # 순수 Pillow+NumPy 전처리 및 행·열 클러스터링
│   │   ├── charset.py        # 출력 문자집합 0123456789.,- 강제 디코더
│   │   ├── excel_exporter.py # openpyxl .xlsx 생성 (저신뢰도 강조 + 검수필요목록 시트)
│   │   └── active_learning.py
│   ├── deploy/
│   │   ├── artifact-cleanup-policy.json  # Artifact Registry 최신 1개 버전 유지 정책
│   │   ├── setup-gcp-free-tier.sh        # GCP 무료 구간 1회 초기 설정
│   │   ├── cloud-run-deploy.ps1          # Windows PowerShell 배포 + 0.5GB 자동 게이트
│   │   └── cloud-run-deploy.sh           # Linux/macOS 배포 + 0.5GB 자동 게이트
│   └── tests/                # Pytest 단위/통합 테스트 (실제 CPU ONNXRuntime 실행 검증)
│
├── frontend/                 # [3단계] Cloudflare Pages 정적 웹 UI
│   ├── wrangler.toml
│   ├── public/_headers
│   └── src/                  # 드래그 업로드, 바운딩박스 오버레이, 저신뢰도 셀 편집, 엑셀 다운로드, 오답 수집
│
└── docs/
    ├── STAGE1_TRAINING.md    # 1단계 상세 가이드
    ├── STAGE2_CLOUD_RUN.md   # 2단계 상세 가이드 (Cleanup Policy 포함)
    └── STAGE3_FRONTEND.md    # 3단계 Cloudflare Pages 연동 & Active Learning 운영 가이드
```

---

## 단계별 빠른 시작

0. **로컬 즉시 실행 (사전 변환된 `PARSeq-Tiny` ONNX 9.40 MB 포함)**
   ```powershell
   .\scripts\run-local.ps1
   # 백엔드: http://127.0.0.1:8088  |  프론트엔드: http://127.0.0.1:5173
   ```
1. **[1단계: 로컬/Colab 학습 및 ONNX 변환](docs/STAGE1_TRAINING.md)**
   - 기본 `backend/models/recognizer.onnx`(사전학습 `PARSeq-Tiny` 숫자 마스킹 INT8, 9.40 MB)가 포함되어 바로 실행 가능하며, 연구실 맞춤 재학습·`YOLO11n` 추가는 `training/notebooks/colab_train_pipeline.ipynb` 또는 `training/Dockerfile.train`으로 수행합니다.
2. **[2단계: FastAPI CPU 백엔드 및 Cloud Run 무료 배포](docs/STAGE2_CLOUD_RUN.md)**
   - 로컬에서 `setup-gcp-free-tier.sh` + `cloud-run-deploy.ps1` 실행, 또는 GitHub Secrets(`GCP_PROJECT_ID`, `GCP_SA_KEY`) 등록 후 Actions **Deploy Backend to Google Cloud Run** 워크플로우 1클릭 실행
3. **[3단계: Cloudflare Pages 정적 프론트엔드 연동](docs/STAGE3_FRONTEND.md)**
   - Cloudflare Pages에서 `webcorgi/lab-digit-ocr` (`frontend` / `npm run build` / `dist`) GitHub 연동, 또는 GitHub Secrets(`CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`) 등록 후 Actions **Deploy Frontend to Cloudflare Pages** 워크플로우 1클릭 실행
