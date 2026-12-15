/**
 * Lab Digit OCR — Active Learning Feedback & Nightly Retrain Coordinator (Cloudflare Worker + D1).
 *
 * Security & Reliability Guarantees:
 *   - Strict numeric whitelist `^[0-9.,-]{1,12}$` (matches backend PARSeq charset)
 *   - UPSERT deduplication on `(source_filename, cell_id, crop_fingerprint)` so repeated edits
 *     or repeated Excel downloads NEVER create duplicates or trigger spurious retrains
 *   - Constant-time Web Crypto Bearer secret check (`AL_ADMIN_SECRET`) on export & mark-trained endpoints
 *   - Parameterized D1 SQL queries only; structured JSON logs for Workers Observability
 */

const NUMERIC_RE = /^[0-9.,-]{1,12}$/;
const MAX_BODY_BYTES = 1_500_000; // 1.5 MB max batch payload
const MAX_SAMPLES_PER_REQ = 200;
const MAX_CROP_CHARS = 65_000;
const SESSION_TTL_SEC = 365 * 86400; // 1-year persistent browser login
const MAX_SESSION_TTL_SEC = 400 * 86400;
const LOGIN_RATE_WINDOW_SEC = 600;
const LOGIN_MAX_FAILS = 15;

function isOriginAllowed(origin, env) {
  if (!origin) return false;
  const list = String(env.ALLOWED_ORIGINS || "https://lab.corg.app,https://lab-digit-ocr.pages.dev")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (list.includes(origin)) return true;
  if (/^https:\/\/[a-z0-9-]+\.lab-digit-ocr\.pages\.dev$/i.test(origin)) return true;
  return false;
}

function corsHeaders(request, env) {
  const origin = request.headers.get("Origin") || "";
  const allowed = isOriginAllowed(origin, env);
  return {
    "Access-Control-Allow-Origin": allowed ? origin : "https://lab.corg.app",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
    "Access-Control-Max-Age": "86400",
    Vary: "Origin",
  };
}

function jsonResponse(request, env, data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      "X-Frame-Options": "DENY",
      "Referrer-Policy": "strict-origin-when-cross-origin",
      ...corsHeaders(request, env),
      ...extraHeaders,
    },
  });
}

async function constantTimeEqualStr(aStr, bStr) {
  const enc = new TextEncoder();
  const [aHash, bHash] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(String(aStr))),
    crypto.subtle.digest("SHA-256", enc.encode(String(bStr))),
  ]);
  return crypto.subtle.timingSafeEqual(new Uint8Array(aHash), new Uint8Array(bHash));
}

async function verifyAdminBearer(request, env) {
  const expected = String(env.AL_ADMIN_SECRET || "");
  if (!expected || expected.length < 16) return false;
  const auth = request.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return false;
  return await constantTimeEqualStr(auth.slice(7).trim(), expected);
}

async function hmacSha256B64Url(secret, message) {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    enc.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("HMAC", key, enc.encode(message));
  return base64UrlEncode(sig);
}

async function issueUserSessionToken(secret) {
  const exp = Math.floor(Date.now() / 1000) + SESSION_TTL_SEC;
  const rand = new Uint8Array(8);
  crypto.getRandomValues(rand);
  const nonce = Array.from(rand)
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
  const payload = `v1.${exp}.${nonce}`;
  const sig = await hmacSha256B64Url(secret, payload);
  return { token: `${payload}.${sig}`, exp };
}

async function verifyUserSessionToken(request, env) {
  const secret = String(env.APP_SESSION_SECRET || "");
  if (!secret || secret.length < 16) return null;
  const auth = request.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return null;
  const token = auth.slice(7).trim();
  const parts = token.split(".");
  if (parts.length !== 4 || parts[0] !== "v1") return null;
  const [, expStr, nonce, providedSig] = parts;
  if (!/^\d+$/.test(expStr) || nonce.length < 8 || nonce.length > 64) return null;
  const nowSec = Math.floor(Date.now() / 1000);
  const exp = Number(expStr);
  if (!Number.isFinite(exp) || exp <= nowSec || exp > nowSec + MAX_SESSION_TTL_SEC) return null;
  const expectedSig = await hmacSha256B64Url(secret, `v1.${expStr}.${nonce}`);
  const ok = await constantTimeEqualStr(providedSig, expectedSig);
  return ok ? exp : null;
}

async function handleAuthLogin(request, env) {
  const sessionSecret = String(env.APP_SESSION_SECRET || "");
  const expectedPasscode = String(env.APP_ACCESS_PASSCODE || "");
  if (!sessionSecret || !expectedPasscode) {
    return jsonResponse(request, env, { error: "auth_not_configured" }, 503);
  }

  let body;
  try {
    body = await request.json();
  } catch {
    return jsonResponse(request, env, { error: "invalid_json", detail: "잘못된 요청입니다." }, 400);
  }

  const passcode = String(body?.passcode || "").trim();
  if (!passcode || passcode.length > 64) {
    return jsonResponse(request, env, { error: "invalid_passcode", detail: "비밀번호를 입력해 주세요." }, 400);
  }

  const clientIp = request.headers.get("CF-Connecting-IP") || "unknown";
  const ipHash = (await sha256Hex(`${clientIp}|${sessionSecret}`)).slice(0, 32);
  const nowSec = Math.floor(Date.now() / 1000);

  const rlRow = await env.DB.prepare(
    `SELECT fail_count, window_start FROM auth_rate_limits WHERE ip_hash = ?`
  )
    .bind(ipHash)
    .first();

  if (rlRow && nowSec - Number(rlRow.window_start) < LOGIN_RATE_WINDOW_SEC) {
    if (Number(rlRow.fail_count) >= LOGIN_MAX_FAILS) {
      const retry = Math.max(1, LOGIN_RATE_WINDOW_SEC - (nowSec - Number(rlRow.window_start)));
      return jsonResponse(
        request,
        env,
        { error: "rate_limited", detail: `로그인 시도가 너무 많습니다. ${retry}초 후 다시 시도해 주세요.` },
        429,
        { "Retry-After": String(retry) }
      );
    }
  }

  const matched = await constantTimeEqualStr(passcode, expectedPasscode);
  if (!matched) {
    const withinWindow = rlRow && nowSec - Number(rlRow.window_start) < LOGIN_RATE_WINDOW_SEC;
    const nextFails = withinWindow ? Number(rlRow.fail_count) + 1 : 1;
    const winStart = withinWindow ? Number(rlRow.window_start) : nowSec;
    await env.DB.prepare(
      `INSERT INTO auth_rate_limits (ip_hash, fail_count, window_start) VALUES (?, ?, ?)
       ON CONFLICT(ip_hash) DO UPDATE SET fail_count = excluded.fail_count, window_start = excluded.window_start`
    )
      .bind(ipHash, nextFails, winStart)
      .run();
    console.log(JSON.stringify({ event: "auth_login_failed", ip_hash: ipHash.slice(0, 8), fails: nextFails }));
    return jsonResponse(request, env, { error: "invalid_passcode", detail: "비밀번호가 올바르지 않습니다." }, 401);
  }

  await env.DB.prepare(`DELETE FROM auth_rate_limits WHERE ip_hash = ?`).bind(ipHash).run();
  const { token, exp } = await issueUserSessionToken(sessionSecret);
  console.log(JSON.stringify({ event: "auth_login_ok", ip_hash: ipHash.slice(0, 8) }));
  return jsonResponse(request, env, {
    ok: true,
    token,
    expires_at: new Date(exp * 1000).toISOString(),
  });
}

async function sha256Hex(input) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(input));
  return Array.from(new Uint8Array(buf))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

async function getStats(env) {
  const counts = await env.DB.prepare(
    `SELECT
       COUNT(*) AS total_count,
       SUM(CASE WHEN trained_at IS NULL THEN 1 ELSE 0 END) AS pending_count,
       SUM(CASE WHEN trained_at IS NOT NULL THEN 1 ELSE 0 END) AS trained_count,
       MAX(updated_at) AS last_feedback_at
     FROM feedback_samples`
  ).first();

  const lastRun = await env.DB.prepare(
    `SELECT id, triggered_at, pending_count, status, details
     FROM training_runs
     ORDER BY id DESC
     LIMIT 1`
  ).first();

  return {
    total_count: Number(counts?.total_count || 0),
    pending_count: Number(counts?.pending_count || 0),
    trained_count: Number(counts?.trained_count || 0),
    last_feedback_at: counts?.last_feedback_at || null,
    last_run: lastRun || null,
    schedule_kst: "매일 03:00 (신규 1건 이상 시 자동 실행)",
  };
}

async function handlePostFeedback(request, env) {
  const contentLen = Number(request.headers.get("Content-Length") || 0);
  if (contentLen > MAX_BODY_BYTES) {
    return jsonResponse(request, env, { error: "payload_too_large" }, 413);
  }
  const rawText = await request.text();
  if (rawText.length > MAX_BODY_BYTES) {
    return jsonResponse(request, env, { error: "payload_too_large" }, 413);
  }

  let body;
  try {
    body = JSON.parse(rawText);
  } catch {
    return jsonResponse(request, env, { error: "invalid_json" }, 400);
  }

  const sourceFilename = String(body?.source_filename || "unknown.jpg").slice(0, 140);
  const samples = Array.isArray(body?.samples) ? body.samples.slice(0, MAX_SAMPLES_PER_REQ) : [];
  if (samples.length === 0) {
    const stats = await getStats(env);
    return jsonResponse(request, env, { saved_count: 0, rejected_count: 0, ...stats });
  }

  const nowIso = new Date().toISOString();
  const stmts = [];
  let rejected = 0;

  // Batch-level ditto-column poison guard: if >=3 cells in the same column have original '1'/'↓'
  // (high conf >= 0.88) all edited to the same non-'1' value, treat as vertical ditto arrow edits.
  const colDittoGroups = new Map();
  for (const s of samples) {
    const cid = String(s?.cell_id || "");
    const m = cid.match(/r(\d+)_c(\d+)/);
    const orig0 = String(s?.original_text ?? "").trim();
    const corr0 = String(s?.corrected_text ?? "").trim();
    const conf0 = Number(s?.confidence || 0);
    if (m && (orig0 === "1" || orig0 === "↓" || orig0 === "|") && corr0 && corr0 !== "1" && (orig0 !== "1" || conf0 >= 0.88)) {
      const gk = `${m[2]}|${corr0}`;
      colDittoGroups.set(gk, (colDittoGroups.get(gk) || 0) + 1);
    }
  }

  for (const s of samples) {
    const cellId = String(s?.cell_id || "").trim().slice(0, 64);
    const orig = String(s?.original_text ?? "").trim().slice(0, 32);
    const corr = String(s?.corrected_text ?? "").trim();
    const conf = Number.isFinite(Number(s?.confidence)) ? Math.max(0, Math.min(1, Number(s.confidence))) : 0;
    const actionType = s?.action_type === "confirmed" ? "confirmed" : "edited";
    const crop = String(s?.crop_base64 || "");
    const mCol = cellId.match(/r(\d+)_c(\d+)/);
    const isDittoGroupPoison = Boolean(
      mCol &&
      (orig === "1" || orig === "↓" || orig === "|") &&
      corr !== "1" &&
      (orig !== "1" || conf >= 0.88) &&
      (colDittoGroups.get(`${mCol[2]}|${corr}`) || 0) >= 3
    );

    if (
      !cellId ||
      s?.exclude_from_training === true ||
      s?.trainable === false ||
      s?.is_ditto === true ||
      orig === "↓" ||
      orig === "|" ||
      isDittoGroupPoison ||
      !NUMERIC_RE.test(corr) ||
      !crop.startsWith("data:image/") ||
      crop.length > MAX_CROP_CHARS
    ) {
      rejected++;
      continue;
    }

    // Fingerprint includes filename + cell_id + crop hash prefix so identical photo/cell overwrites cleanly
    const cropFp = (await sha256Hex(crop.slice(0, 2048))).slice(0, 16);
    const sampleKey = (await sha256Hex(`${sourceFilename}|${cellId}|${cropFp}`)).slice(0, 40);

    // Preserve trained_at if the exact same corrected_text was already trained (no spurious retrains!)
    stmts.push(
      env.DB.prepare(
        `INSERT INTO feedback_samples (
           sample_key, source_filename, cell_id, original_text, corrected_text,
           confidence, action_type, crop_base64, created_at, updated_at, trained_at
         ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
         ON CONFLICT(sample_key) DO UPDATE SET
           original_text = excluded.original_text,
           corrected_text = excluded.corrected_text,
           confidence = excluded.confidence,
           action_type = excluded.action_type,
           crop_base64 = excluded.crop_base64,
           updated_at = excluded.updated_at,
           trained_at = CASE
             WHEN feedback_samples.corrected_text != excluded.corrected_text THEN NULL
             ELSE feedback_samples.trained_at
           END`
      ).bind(sampleKey, sourceFilename, cellId, orig, corr, conf, actionType, crop, nowIso, nowIso)
    );
  }

  if (stmts.length > 0) {
    // D1 batch executes atomically in a single round-trip
    await env.DB.batch(stmts);
  }

  const stats = await getStats(env);
  console.log(
    JSON.stringify({
      event: "feedback_saved",
      source_filename: sourceFilename,
      saved_count: stmts.length,
      rejected_count: rejected,
      pending_count: stats.pending_count,
      total_count: stats.total_count,
    })
  );

  return jsonResponse(request, env, {
    saved_count: stmts.length,
    rejected_count: rejected,
    ...stats,
  });
}

async function handleExportDataset(request, env) {
  if (!(await verifyAdminBearer(request, env))) {
    return jsonResponse(request, env, { error: "unauthorized" }, 401);
  }
  const url = new URL(request.url);
  const limit = Math.min(5000, Math.max(1, Number(url.searchParams.get("limit") || 2000)));
  const rows = await env.DB.prepare(
    `SELECT sample_key, source_filename, cell_id, original_text, corrected_text,
            confidence, action_type, crop_base64, created_at, updated_at, trained_at
     FROM feedback_samples
     ORDER BY updated_at DESC
     LIMIT ?`
  )
    .bind(limit)
    .all();

  const items = rows.results || [];
  const pendingCount = items.filter((r) => r.trained_at === null).length;
  return jsonResponse(request, env, {
    exported_at: new Date().toISOString(),
    total_count: items.length,
    pending_count: pendingCount,
    samples: items,
  });
}

async function handleMarkTrained(request, env) {
  if (!(await verifyAdminBearer(request, env))) {
    return jsonResponse(request, env, { error: "unauthorized" }, 401);
  }
  let body;
  try {
    body = await request.json();
  } catch {
    return jsonResponse(request, env, { error: "invalid_json" }, 400);
  }

  const nowIso = new Date().toISOString();
  const keys = Array.isArray(body?.sample_keys) ? body.sample_keys.map(String).slice(0, 5000) : [];
  const status = String(body?.status || "succeeded").slice(0, 32);
  const details = String(body?.details || "").slice(0, 1000);
  const pendingCount = Number(body?.pending_count ?? keys.length);

  if (status === "succeeded" && keys.length > 0) {
    // Chunk updates in batches of 50 to stay well within SQLite bind parameter limits
    for (let i = 0; i < keys.length; i += 50) {
      const chunk = keys.slice(i, i + 50);
      const placeholders = chunk.map(() => "?").join(",");
      await env.DB.prepare(
        `UPDATE feedback_samples SET trained_at = ? WHERE sample_key IN (${placeholders})`
      )
        .bind(nowIso, ...chunk)
        .run();
    }
  }

  await env.DB.prepare(
    `INSERT INTO training_runs (triggered_at, pending_count, status, details) VALUES (?, ?, ?, ?)`
  )
    .bind(nowIso, pendingCount, status, details)
    .run();

  const stats = await getStats(env);
  console.log(
    JSON.stringify({
      event: "training_run_recorded",
      status,
      marked_keys: status === "succeeded" ? keys.length : 0,
      remaining_pending: stats.pending_count,
    })
  );
  return jsonResponse(request, env, { ok: true, marked: status === "succeeded" ? keys.length : 0, ...stats });
}

function base64UrlEncode(bytes) {
  let bin = "";
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  for (let i = 0; i < arr.length; i++) bin += String.fromCharCode(arr[i]);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

function pemToDerBytes(pem) {
  const b64 = pem
    .replace(/-----BEGIN [A-Z ]+-----/g, "")
    .replace(/-----END [A-Z ]+-----/g, "")
    .replace(/\s+/g, "");
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out.buffer;
}

async function mintGcpAccessToken(saEmail, privateKeyPem) {
  const nowSec = Math.floor(Date.now() / 1000);
  const enc = new TextEncoder();
  const headerB64 = base64UrlEncode(enc.encode(JSON.stringify({ alg: "RS256", typ: "JWT" })));
  const claimB64 = base64UrlEncode(
    enc.encode(
      JSON.stringify({
        iss: saEmail,
        scope: "https://www.googleapis.com/auth/cloud-platform",
        aud: "https://oauth2.googleapis.com/token",
        iat: nowSec,
        exp: nowSec + 3600,
      })
    )
  );
  const signingInput = `${headerB64}.${claimB64}`;
  const key = await crypto.subtle.importKey(
    "pkcs8",
    pemToDerBytes(privateKeyPem),
    { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("RSASSA-PKCS1-v1_5", key, enc.encode(signingInput));
  const assertion = `${signingInput}.${base64UrlEncode(sig)}`;

  const res = await fetch("https://oauth2.googleapis.com/token", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({
      grant_type: "urn:ietf:params:oauth:grant-type:jwt-bearer",
      assertion,
    }),
  });
  if (!res.ok) {
    throw new Error(`GCP token exchange failed (HTTP ${res.status}): ${(await res.text()).slice(0, 200)}`);
  }
  const data = await res.json();
  return data.access_token;
}

function buildCloudBuildPayload(env, opts = {}) {
  const projectId = env.GCP_PROJECT_ID || "lab-digit-ocr-corg";
  const projectNum = env.GCP_PROJECT_NUMBER || "612684318117";
  const bucket = env.GCS_ASSETS_BUCKET || "lab-digit-ocr-corg-al-assets";
  const workerUrl = env.SELF_WORKER_URL || "https://lab-digit-ocr-al-worker.corg-lab-ocr.workers.dev";
  const saEmail = env.GCP_SA_EMAIL || `lab-ocr-deployer@${projectId}.iam.gserviceaccount.com`;
  const skipDeploy = opts.skipDeploy ? "true" : "false";
  const forceFlag = opts.force ? "--force" : "";

  const trainScript = [
    "set -euo pipefail",
    "pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu torchvision==0.20.1+cpu",
    "pip install --no-cache-dir timm 'pytorch-lightning>=2.2,<2.6' nltk einops pyyaml tqdm onnx onnxruntime pillow numpy pytest httpx fastapi uvicorn openpyxl pydantic python-multipart",
    `python -u /workspace/training/nightly_retrain_pipeline.py --worker-url "${workerUrl}" --replay-tar /workspace/replay_pack.tar.gz --base-ckpt /workspace/base_parseq.pt --out-ckpt /workspace/updated_parseq.pt --export-dir /workspace/backend/models --summary-json /workspace/retrain_summary.json --epochs 2 --lr 3e-5 --freeze-blocks 4 ${forceFlag}`,
    "cat /workspace/retrain_summary.json",
    'PASSED=$(python3 -c "import json; print(str(json.load(open(\'/workspace/retrain_summary.json\')).get(\'gate_passed\', False)).lower())")',
    'if [ "$$PASSED" = "true" ]; then',
    "  PYTHONPATH=/workspace/backend pytest -v /workspace/backend/tests",
    "  touch /workspace/.gate_passed",
    "fi",
  ].join("\n");

  const dockerScript = [
    "set -euo pipefail",
    `if [ ! -f /workspace/.gate_passed ] || [ "${skipDeploy}" = "true" ]; then echo "Skipping Docker build/push (gate_passed=$(test -f /workspace/.gate_passed && echo yes || echo no), skip_deploy=${skipDeploy})"; exit 0; fi`,
    `IMAGE="asia-east1-docker.pkg.dev/${projectId}/lab-digit-ocr/lab-digit-ocr-api:latest"`,
    'docker build -t "$$IMAGE" /workspace/backend',
    'SIZE_MB=$(( $(docker image inspect "$$IMAGE" --format "{{.Size}}") / 1048576 ))',
    'echo "Built Docker image size: $${SIZE_MB} MB (Constraint: < 500 MB)"',
    'if [ "$$SIZE_MB" -ge 500 ]; then echo "ERROR: exceeds 500 MB free-tier limit"; exit 1; fi',
    'docker push "$$IMAGE"',
  ].join("\n");

  const deployScript = [
    "set -euo pipefail",
    `if [ ! -f /workspace/.gate_passed ] || [ "${skipDeploy}" = "true" ]; then echo "Skipping Cloud Run deploy (skip_deploy=${skipDeploy})"; exit 0; fi`,
    `IMAGE="asia-east1-docker.pkg.dev/${projectId}/lab-digit-ocr/lab-digit-ocr-api:latest"`,
    `gcloud run deploy lab-digit-ocr-api --project="${projectId}" --region="asia-east1" --image="$$IMAGE" --platform=managed --allow-unauthenticated --min-instances=0 --max-instances=3 --cpu=1 --memory=1Gi --cpu-boost --concurrency=2 --timeout=180 --set-env-vars="^@^APP_ENV=production@CONFIDENCE_THRESHOLD=0.95@MAX_UPLOAD_MB=10@MAX_CELLS_PER_IMAGE=800@ALLOWED_ORIGINS=https://lab.corg.app,https://lab-digit-ocr.pages.dev,https://*.lab-digit-ocr.pages.dev,http://localhost:5173,http://127.0.0.1:5173" --set-secrets="APP_SESSION_SECRET=app-session-secret:latest,APP_ACCESS_PASSCODE=app-access-passcode:latest"`,
    `DIGESTS=$(gcloud artifacts docker images list "asia-east1-docker.pkg.dev/${projectId}/lab-digit-ocr/lab-digit-ocr-api" --include-tags --filter="-tags:latest" --format="value(version)")`,
    'for D in $$DIGESTS; do echo "Purging old untagged digest: $$D"; gcloud artifacts docker images delete "asia-east1-docker.pkg.dev/' + projectId + '/lab-digit-ocr/lab-digit-ocr-api@$${D}" --quiet || true; done',
    `gcloud storage cp /workspace/updated_parseq.pt "gs://${bucket}/base_parseq.pt" --quiet`,
    "tar --exclude='__pycache__' --exclude='.pytest_cache' --exclude='*.pyc' -czf /workspace/workspace_bundle_new.tar.gz -C /workspace backend training",
    `gcloud storage cp /workspace/workspace_bundle_new.tar.gz "gs://${bucket}/workspace_bundle.tar.gz" --quiet`,
    `python3 -c "import json, os, urllib.request; s=json.load(open('/workspace/retrain_summary.json')); req=urllib.request.Request('${workerUrl}/api/mark-trained', data=json.dumps({'sample_keys':s.get('pending_keys',[]),'pending_count':s.get('pending_count',0),'status':'succeeded','details':s.get('details','')}).encode(), method='POST', headers={'Authorization':'Bearer '+os.environ['AL_ADMIN_SECRET'],'User-Agent':'lab-digit-ocr-retrainer/1.0','Content-Type':'application/json'}); print(urllib.request.urlopen(req, timeout=30).read().decode())"`,
  ].join("\n");

  return {
    serviceAccount: `projects/${projectId}/serviceAccounts/${saEmail}`,
    options: { logging: "CLOUD_LOGGING_ONLY" },
    timeout: "2100s",
    availableSecrets: {
      secretManager: [
        {
          versionName: `projects/${projectNum}/secrets/al-admin-secret/versions/latest`,
          env: "AL_ADMIN_SECRET",
        },
      ],
    },
    steps: [
      {
        id: "fetch-assets",
        name: "gcr.io/google.com/cloudsdktool/cloud-sdk:slim",
        entrypoint: "bash",
        args: [
          "-c",
          `set -euo pipefail; gcloud storage cp "gs://${bucket}/workspace_bundle.tar.gz" "gs://${bucket}/replay_pack.tar.gz" "gs://${bucket}/base_parseq.pt" /workspace/ --quiet; tar -xzf /workspace/workspace_bundle.tar.gz -C /workspace/`,
        ],
      },
      {
        id: "finetune-and-test",
        name: "python:3.11-slim",
        entrypoint: "bash",
        args: ["-c", trainScript],
        secretEnv: ["AL_ADMIN_SECRET"],
      },
      {
        id: "build-and-push",
        name: "gcr.io/cloud-builders/docker",
        entrypoint: "bash",
        args: ["-c", dockerScript],
      },
      {
        id: "deploy-and-purge",
        name: "gcr.io/google.com/cloudsdktool/cloud-sdk:slim",
        entrypoint: "bash",
        args: ["-c", deployScript],
        secretEnv: ["AL_ADMIN_SECRET"],
      },
    ],
  };
}

async function dispatchNightlyRetrain(env, reason, opts = {}) {
  const stats = await getStats(env);
  if (stats.pending_count < 1 && !opts.force) {
    console.log(JSON.stringify({ event: "cron_skipped_no_pending", reason }));
    return { dispatched: false, reason: "no_pending_samples", stats };
  }

  // Enforce 20-hour cooldown on automatic cron runs (never spam Cloud Build!)
  if (!opts.bypassCooldown && stats.last_run?.triggered_at) {
    const ageMs = Date.now() - Date.parse(stats.last_run.triggered_at);
    if (Number.isFinite(ageMs) && ageMs < 20 * 3600 * 1000 && stats.last_run.status === "dispatched") {
      console.log(JSON.stringify({ event: "cron_skipped_cooldown", reason, age_ms: ageMs }));
      return { dispatched: false, reason: "cooldown_active", stats };
    }
  }

  const saEmail = String(env.GCP_SA_EMAIL || "");
  const saKey = String(env.GCP_SA_PRIVATE_KEY || "");
  if (!saEmail || !saKey) {
    console.error(JSON.stringify({ event: "gcp_sa_missing", reason }));
    return { dispatched: false, reason: "gcp_sa_not_configured", stats };
  }

  const projectId = env.GCP_PROJECT_ID || "lab-digit-ocr-corg";
  const token = await mintGcpAccessToken(saEmail, saKey);
  const buildSpec = buildCloudBuildPayload(env, opts);

  const res = await fetch(`https://cloudbuild.googleapis.com/v1/projects/${projectId}/builds`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(buildSpec),
  });

  if (!res.ok) {
    const errText = await res.text();
    console.error(
      JSON.stringify({ event: "cloudbuild_dispatch_failed", status: res.status, errText: errText.slice(0, 300) })
    );
    return { dispatched: false, reason: `cloudbuild_http_${res.status}`, detail: errText.slice(0, 300), stats };
  }

  const op = await res.json();
  const buildId = op?.metadata?.build?.id || op?.name || "unknown";

  if (!opts.skipDeploy) {
    await env.DB.prepare(
      `INSERT INTO training_runs (triggered_at, pending_count, status, details) VALUES (?, ?, 'dispatched', ?)`
    )
      .bind(new Date().toISOString(), stats.pending_count, `Cloud Build ${buildId} (${reason})`)
      .run();
  }

  console.log(
    JSON.stringify({
      event: "cloudbuild_dispatched",
      build_id: buildId,
      reason,
      pending_count: stats.pending_count,
      skip_deploy: Boolean(opts.skipDeploy),
    })
  );

  return { dispatched: true, build_id: buildId, reason, stats };
}

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeaders(request, env) });
    }

    const url = new URL(request.url);
    try {
      if (url.pathname === "/health" && request.method === "GET") {
        return jsonResponse(request, env, { status: "ok" });
      }
      if (url.pathname === "/api/auth/login" && request.method === "POST") {
        return await handleAuthLogin(request, env);
      }
      if (url.pathname === "/api/auth/verify" && request.method === "GET") {
        const exp = await verifyUserSessionToken(request, env);
        if (!exp) return jsonResponse(request, env, { authenticated: false, error: "unauthorized" }, 401);
        return jsonResponse(request, env, { authenticated: true, expires_at: new Date(exp * 1000).toISOString() });
      }
      if (url.pathname === "/api/stats" && request.method === "GET") {
        const hasSession = Boolean(await verifyUserSessionToken(request, env));
        const hasAdmin = hasSession ? false : await verifyAdminBearer(request, env);
        if (!hasSession && !hasAdmin) {
          return jsonResponse(request, env, { error: "unauthorized" }, 401);
        }
        return jsonResponse(request, env, await getStats(env));
      }
      if (url.pathname === "/api/feedback" && request.method === "POST") {
        const hasSession = Boolean(await verifyUserSessionToken(request, env));
        if (!hasSession) {
          return jsonResponse(request, env, { error: "unauthorized" }, 401);
        }
        return await handlePostFeedback(request, env);
      }
      if (url.pathname === "/api/export-dataset" && request.method === "GET") {
        return await handleExportDataset(request, env);
      }
      if (url.pathname === "/api/mark-trained" && request.method === "POST") {
        return await handleMarkTrained(request, env);
      }
      if (url.pathname === "/api/trigger-now" && request.method === "POST") {
        if (!(await verifyAdminBearer(request, env))) {
          return jsonResponse(request, env, { error: "unauthorized" }, 401);
        }
        let body = {};
        try {
          body = await request.json();
        } catch {
          // optional JSON body
        }
        return jsonResponse(
          request,
          env,
          await dispatchNightlyRetrain(env, "manual_api", {
            force: Boolean(body?.force),
            skipDeploy: Boolean(body?.skip_deploy),
            bypassCooldown: true,
          })
        );
      }
      return jsonResponse(request, env, { error: "not_found" }, 404);
    } catch (err) {
      console.error(JSON.stringify({ event: "worker_error", path: url.pathname, message: String(err) }));
      return jsonResponse(request, env, { error: "internal_error" }, 500);
    }
  },

  async scheduled(controller, env, ctx) {
    ctx.waitUntil(dispatchNightlyRetrain(env, `cron_${controller.cron}`));
  },
};
