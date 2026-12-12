# 3단계: Cloudflare Pages 정적 프론트엔드 연동 및 Active Learning 운영 가이드

## 1. 로컬 개발 및 검증
```bash
cd frontend
cp .env.example .env.local
# .env.local 파일의 VITE_API_BASE_URL을 로컬(http://localhost:8080) 또는 Cloud Run URL로 설정
npm install
npm run dev
```

## 2. Cloudflare Pages 무료 정적 배포 (월 0원)
### 방법 A: GitHub 연동 (권장)
1. Cloudflare Dashboard → **Workers & Pages** → **Create** → **Pages** → **Connect to Git**
2. Private 저장소 `webcorgi/lab-digit-ocr` 선택
3. 빌드 설정 입력:
   - **Root directory**: `frontend`
   - **Build command**: `npm run build`
   - **Build output directory**: `dist`
4. **Environment variables** 추가:
   - `VITE_API_BASE_URL` = `https://lab-digit-ocr-api-xxxx-du.a.run.app` (2단계 Cloud Run URL)
5. 배포 완료 후 발급된 `https://<project>.pages.dev` 주소를 Cloud Run `ALLOWED_ORIGINS`에 등록합니다.

### 방법 B: Wrangler CLI 직접 배포
```bash
cd frontend
VITE_API_BASE_URL="https://lab-digit-ocr-api-xxxx-du.a.run.app" npm run build
npx wrangler pages deploy dist --project-name lab-digit-ocr
```

## 3. 정확도 지속 개선 (Active Learning 100~200장 재배포 루프)
1. 웹 UI에서 손글씨 표를 인식하면 **신뢰도 95% 미만 셀이 노란색/주황색으로 자동 강조**됩니다.
2. 연구원이 오인식 셀을 표에서 바로 수정하고 **엑셀(`.xlsx`) 다운로드**를 받습니다.
3. 하단 **Active Learning 패널**에서 수정된 크롭 이미지를 **오답 번들(`.json`) 로컬 저장** 또는 **서버 원장에 저장**합니다.
   - Cloud Run은 `min-instances=0` 특성상 유휴 시 컨테이너 디스크가 초기화될 수 있으므로, 무료 구간에서는 **오답 번들(`.json`) 로컬 저장**을 병행하면 별도 유료 스토리지 없이 오답 데이터를 안전하게 모을 수 있습니다.
4. 오답 데이터가 **100~200장** 모이면 로컬/Colab에서 병합 후 재학습합니다:
   ```bash
   cd training
   python active_learning_merge.py --input ./collected_feedback_dir --out-dir data/active_learning
   python train_recognizer.py \
     --data-dir data/synthetic/recognizer \
     --active-learning-dir data/active_learning \
     --al-weight 3 \
     --resume checkpoints/recognizer/best_digit_crnn.pt \
     --quantize-int8 \
     --export-dir ../backend/models
   python verify_onnx.py --models-dir ../backend/models
   ```
5. 새로 교체된 `backend/models/recognizer.onnx`만 포함해 2단계 배포 스크립트(`cloud-run-deploy.ps1` / `.sh`)를 다시 실행하면 즉시 정확도가 개선됩니다.
