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

function isOriginAllowed(origin, env) {
  if (!origin) return false;
  const list = String(env.ALLOWED_ORIGINS || "https://lab-digit-ocr.pages.dev")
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
    "Access-Control-Allow-Origin": allowed ? origin : "https://lab-digit-ocr.pages.dev",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
    "Access-Control-Max-Age": "86400",
    Vary: "Origin",
  };
}

function jsonResponse(request, env, data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      ...corsHeaders(request, env),
    },
  });
}

async function verifyAdminBearer(request, env) {
  const expected = String(env.AL_ADMIN_SECRET || "");
  if (!expected || expected.length < 16) return false;
  const auth = request.headers.get("Authorization") || "";
  if (!auth.startsWith("Bearer ")) return false;
  const provided = auth.slice(7);
  const enc = new TextEncoder();
  const [aHash, bHash] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(provided)),
    crypto.subtle.digest("SHA-256", enc.encode(expected)),
  ]);
  const a = new Uint8Array(aHash);
  const b = new Uint8Array(bHash);
  return crypto.subtle.timingSafeEqual(a, b);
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

  for (const s of samples) {
    const cellId = String(s?.cell_id || "").trim().slice(0, 64);
    const orig = String(s?.original_text ?? "").trim().slice(0, 32);
    const corr = String(s?.corrected_text ?? "").trim();
    const conf = Number.isFinite(Number(s?.confidence)) ? Math.max(0, Math.min(1, Number(s.confidence))) : 0;
    const actionType = s?.action_type === "confirmed" ? "confirmed" : "edited";
    const crop = String(s?.crop_base64 || "");

    if (
      !cellId ||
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

async function dispatchGitHubRetrain(env, reason) {
  const stats = await getStats(env);
  if (stats.pending_count < 1) {
    console.log(JSON.stringify({ event: "cron_skipped_no_pending", reason }));
    return { dispatched: false, reason: "no_pending_samples", stats };
  }

  const ghToken = String(env.GITHUB_DISPATCH_TOKEN || "");
  if (!ghToken) {
    // GitHub Actions own daily cron checks /api/stats when no PAT is stored in Cloudflare
    console.log(
      JSON.stringify({
        event: "cron_pending_ready_for_gha",
        reason,
        pending_count: stats.pending_count,
      })
    );
    return { dispatched: false, reason: "gha_self_polling_mode", stats };
  }

  const repo = env.GITHUB_REPO || "webcorgi/lab-digit-ocr";
  const wf = env.GITHUB_WORKFLOW || "nightly-retrain.yml";
  const res = await fetch(`https://api.github.com/repos/${repo}/actions/workflows/${wf}/dispatches`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${ghToken}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "lab-digit-ocr-al-worker",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ ref: "main", inputs: { trigger_source: reason } }),
  });

  if (!res.ok) {
    const errText = await res.text();
    console.error(JSON.stringify({ event: "gh_dispatch_failed", status: res.status, errText: errText.slice(0, 300) }));
    return { dispatched: false, reason: `gh_http_${res.status}`, stats };
  }

  await env.DB.prepare(
    `INSERT INTO training_runs (triggered_at, pending_count, status, details) VALUES (?, ?, 'dispatched', ?)`
  )
    .bind(new Date().toISOString(), stats.pending_count, `Triggered via ${reason}`)
    .run();

  return { dispatched: true, reason, stats };
}

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeaders(request, env) });
    }

    const url = new URL(request.url);
    try {
      if (url.pathname === "/health" && request.method === "GET") {
        const stats = await getStats(env);
        return jsonResponse(request, env, { status: "ok", ...stats });
      }
      if (url.pathname === "/api/stats" && request.method === "GET") {
        return jsonResponse(request, env, await getStats(env));
      }
      if (url.pathname === "/api/feedback" && request.method === "POST") {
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
        return jsonResponse(request, env, await dispatchGitHubRetrain(env, "manual_api"));
      }
      return jsonResponse(request, env, { error: "not_found" }, 404);
    } catch (err) {
      console.error(JSON.stringify({ event: "worker_error", path: url.pathname, message: String(err) }));
      return jsonResponse(request, env, { error: "internal_error" }, 500);
    }
  },

  async scheduled(controller, env, ctx) {
    ctx.waitUntil(dispatchGitHubRetrain(env, `cron_${controller.cron}`));
  },
};
