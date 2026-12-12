# 2단계: FastAPI + 경량 Dockerfile 구성 및 Cloud Run 무료 배포 가이드

## 1. 월 유지비 0원 필수 제약 체크리스트
- [x] 베이스 이미지: `python:3.11-slim` (`backend/Dockerfile`)
- [x] PyTorch / TensorFlow / CUDA / OpenCV 미포함 (`backend/requirements.txt`)
- [x] 도커 이미지 크기: **0.5 GB(500 MB) 미만** (배포 스크립트가 500 MB 이상 시 자동 중단)
- [x] Cloud Run 설정: `--min-instances=0`, `--cpu=1`, `--memory=1Gi`, GPU 미사용
- [x] Artifact Registry 정리 정책: **최신 이미지 1개만 유지** (`backend/deploy/artifact-cleanup-policy.json`)하여 0.5 GB 무료 저장소 한도 내 유지

## 2. 로컬 실행 및 테스트
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```
- 상태 확인: `GET http://localhost:8080/health`
- API 문서: `http://localhost:8080/docs`

## 3. GCP 무료 구간 초기 설정 (최초 1회)
Artifact Registry 저장소 생성과 **최신 1개 버전만 유지하는 Cleanup Policy**를 반드시 적용합니다.

```bash
cd backend/deploy
chmod +x setup-gcp-free-tier.sh cloud-run-deploy.sh
./setup-gcp-free-tier.sh <GCP_PROJECT_ID> asia-northeast3 lab-digit-ocr
```

### Windows에서 Cleanup Policy 수동 적용 시
```powershell
gcloud artifacts repositories create lab-digit-ocr `
  --repository-format=docker `
  --location=asia-northeast3

gcloud artifacts repositories set-cleanup-policies lab-digit-ocr `
  --location=asia-northeast3 `
  --policy=backend/deploy/artifact-cleanup-policy.json
```

> **왜 필수인가요?** Artifact Registry 무료 한도는 월 **0.5 GB**입니다. 재배포할 때마다 구버전 이미지가 쌓이면 2~3회 배포만으로 0.5 GB를 초과해 과금될 수 있으므로, `keepCount: 1` Cleanup Policy를 적용해 항상 최신 1개 버전만 유지합니다.

## 4. Cloud Run 배포 (1 vCPU, 1 GiB, `min-instances=0`)
1단계에서 추출한 `recognizer.onnx`(및 선택적으로 `detector.onnx`, `model_meta.json`)를 `backend/models/`에 넣은 뒤 배포합니다.

### Windows PowerShell
```powershell
.\backend\deploy\cloud-run-deploy.ps1 `
  -ProjectId "<GCP_PROJECT_ID>" `
  -Region "asia-northeast3" `
  -AllowedOrigins "https://<YOUR_SITE>.pages.dev,http://localhost:5173"
```

### Linux / macOS
```bash
./backend/deploy/cloud-run-deploy.sh \
  <GCP_PROJECT_ID> asia-northeast3 lab-digit-ocr lab-digit-ocr-api \
  "https://<YOUR_SITE>.pages.dev,http://localhost:5173"
```

배포 완료 후 출력되는 Cloud Run URL(`https://lab-digit-ocr-api-xxxx-du.a.run.app`)을 3단계 프론트엔드 환경변수에 입력합니다.
