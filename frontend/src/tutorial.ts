/**
 * Game-style interactive onboarding tutorial with spotlight cutout,
 * original floating Lab-Scan Bot mascot, and speech-bubble card.
 */

const TUTORIAL_DISMISSED_KEY = "lab_ocr_tutorial_dismissed_v1";

export interface TutorialStep {
  id: string;
  title: string;
  body: string;
  badgeHtml?: string;
  /** CSS selectors tried in order; first visible match gets spotlighted */
  selectors: string[];
  ensureLayout?: "header" | "left" | "right";
}

const TUTORIAL_STEPS: TutorialStep[] = [
  {
    id: "upload",
    title: "1. 실험지 사진 올리기!",
    body: "여기에 종이 실험지 사진을 끌어다 놓거나 눌러서 올려주세요. 여러 장을 한 번에 올릴 수 있고, 돌아간 사진도 알아서 똑바로 세워줘요!",
    selectors: ["#dropzone", "#btn-add-more", "#btn-pick-file"],
  },
  {
    id: "mode",
    title: "2. 인식 모드 고르기",
    body: "실험지 표 전체는 기본 <strong>표 (글자·숫자)</strong> 그대로 쓰시면 돼요. 숫자만 적힌 사진은 <strong>숫자만</strong> 모드로 바꿀 수 있어요!",
    selectors: [".segmented"],
    ensureLayout: "header",
  },
  {
    id: "edit",
    title: "3. 노란 칸만 확인·수정!",
    body: "AI가 헷갈린 숫자만 <strong>노란색</strong>으로 표시해요. 위 원본 사진을 보며 틀린 칸만 클릭해 고치세요! 숫자가 맞다면 <strong>✓ 맞음 확인 (Ctrl+Enter)</strong>만 누르면 돼요.",
    badgeHtml: `
      <div class="tut-mini-flow">
        <span class="tut-chip tut-chip-warn">노란 칸 325.</span>
        <span class="tut-arrow">→</span>
        <span class="tut-chip tut-chip-edit">수정 325.9</span>
        <span class="tut-sep">/</span>
        <span class="tut-chip tut-chip-ok">✓ 맞음 확인</span>
      </div>
    `,
    selectors: ["#bottom-table-pane", "#dropzone", ".center-column"],
  },
  {
    id: "export-excel",
    title: "4. 수정 후 엑셀 저장 · 표 복사",
    body: "수정이 끝나면 왼쪽 <strong>엑셀(.xlsx) 다운로드</strong>나 <strong>표 복사</strong>로 결과를 가져가세요. 여러 장을 올리면 장수만큼 시트가 나뉜 엑셀 파일로 한 번에 저장돼요!",
    selectors: ["#btn-export-single", "#btn-export-batch", "#btn-copy-tsv", "#left-sidebar"],
    ensureLayout: "left",
  },
  {
    id: "save-learning",
    title: "5. 수정 후 학습 저장 → 새벽 3시 AI 성장!",
    body: "엑셀을 안 받아도 학습돼요! 숫자를 고치면 <strong>10초 뒤 자동 저장</strong>되며, 바로 끝내려면 아래 파란색 <strong>지금 저장</strong> 버튼을 눌러주세요. 1건이라도 쌓인 날엔 <strong>매일 새벽 3시</strong>에 AI가 스스로 재학습해요!",
    badgeHtml: `
      <div class="tut-mini-flow">
        <span class="tut-chip tut-chip-edit">수정 · ✓ 맞음</span>
        <span class="tut-arrow">→</span>
        <span class="tut-chip tut-chip-ai">지금 저장 (또는 10초 자동)</span>
        <span class="tut-arrow">→</span>
        <span class="tut-chip tut-chip-ok">새벽 3시 AI 반영</span>
      </div>
    `,
    selectors: ["#btn-save-learning", ".al-cloud-card", "#left-sidebar"],
    ensureLayout: "left",
  },
  {
    id: "workspace-tips",
    title: "6. 화면 넓게 보기 & 다시 보기",
    body: "양옆 화살표로 메뉴를 접고, 사진과 표 사이 경계선을 드래그해 높이를 조절할 수 있어요. 사용법이 헷갈리면 언제든 위 <strong>?</strong> 버튼으로 다시 열어보세요!",
    selectors: ["#btn-help-tutorial", ".header-right"],
    ensureLayout: "header",
  },
];

/** Original floating Lab-Scan Bot character inside a glossy translucent sky-cobalt orb */
const MASCOT_SVG = `
<svg viewBox="0 0 96 96" class="tut-mascot-svg" aria-hidden="true">
  <defs>
    <radialGradient id="tutOrbBg" cx="35%" cy="28%" r="72%">
      <stop offset="0%" stop-color="#e0f2fe" stop-opacity="0.96"/>
      <stop offset="52%" stop-color="#38bdf8" stop-opacity="0.78"/>
      <stop offset="100%" stop-color="#1d4ed8" stop-opacity="0.88"/>
    </radialGradient>
    <linearGradient id="tutVisor" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#1e3a8a"/>
    </linearGradient>
    <linearGradient id="tutAntenna" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#34d399"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
  </defs>
  <!-- Outer glossy orb -->
  <circle cx="48" cy="48" r="44" fill="url(#tutOrbBg)" stroke="rgba(255,255,255,0.65)" stroke-width="2"/>
  <ellipse cx="34" cy="24" rx="16" ry="8" fill="rgba(255,255,255,0.34)" transform="rotate(-18 34 24)"/>
  <!-- Tiny sparkle grid badge -->
  <g opacity="0.85" stroke="#ffffff" stroke-width="1.3" fill="none">
    <rect x="65" y="17" width="11" height="11" rx="2.5"/>
    <line x1="65" y1="22.5" x2="76" y2="22.5"/>
    <line x1="70.5" y1="17" x2="70.5" y2="28"/>
  </g>
  <!-- Antenna with glowing emerald tip -->
  <line x1="48" y1="26" x2="48" y2="16" stroke="#ffffff" stroke-width="2.6" stroke-linecap="round"/>
  <circle cx="48" cy="14" r="4.2" fill="url(#tutAntenna)" stroke="#ffffff" stroke-width="1.4"/>
  <!-- Cute rounded bot head -->
  <rect x="23" y="27" width="50" height="40" rx="16" fill="#ffffff" opacity="0.96"/>
  <!-- Side ear caps -->
  <rect x="18" y="40" width="6" height="14" rx="3" fill="#bae6fd"/>
  <rect x="72" y="40" width="6" height="14" rx="3" fill="#bae6fd"/>
  <!-- Digital scanner visor -->
  <rect x="29" y="34" width="38" height="24" rx="10" fill="url(#tutVisor)"/>
  <!-- Glowing animated eyes -->
  <g class="tut-bot-eyes">
    <circle cx="40" cy="45" r="3.8" fill="#38bdf8"/>
    <circle cx="56" cy="45" r="3.8" fill="#38bdf8"/>
    <circle cx="41.2" cy="43.8" r="1.3" fill="#ffffff"/>
    <circle cx="57.2" cy="43.8" r="1.3" fill="#ffffff"/>
  </g>
  <!-- Friendly smile -->
  <path d="M43 52 Q48 56 53 52" fill="none" stroke="#34d399" stroke-width="2.2" stroke-linecap="round"/>
  <!-- Little rosy cheeks -->
  <circle cx="33.5" cy="50.5" r="2.2" fill="#f472b6" opacity="0.55"/>
  <circle cx="62.5" cy="50.5" r="2.2" fill="#f472b6" opacity="0.55"/>
</svg>
`;

export function isTutorialDismissed(): boolean {
  try {
    return localStorage.getItem(TUTORIAL_DISMISSED_KEY) === "1";
  } catch {
    return false;
  }
}

export function setTutorialDismissed(dismissed: boolean): void {
  try {
    if (dismissed) localStorage.setItem(TUTORIAL_DISMISSED_KEY, "1");
    else localStorage.removeItem(TUTORIAL_DISMISSED_KEY);
  } catch {
    // ignore
  }
}

export interface TutorialCallbacks {
  ensurePanelOpen: (panel: "header" | "left" | "right") => void;
  onClose?: () => void;
}

class OnboardingTutorial {
  private active = false;
  private stepIdx = 0;
  private rootEl: HTMLElement | null = null;
  private callbacks: TutorialCallbacks | null = null;
  private resizeBound: () => void;
  private keyBound: (e: KeyboardEvent) => void;

  constructor() {
    this.resizeBound = () => {
      if (this.active) this.positionSpotlight();
    };
    this.keyBound = (e: KeyboardEvent) => {
      if (!this.active) return;
      if (e.key === "Escape") {
        e.preventDefault();
        this.close(false);
      } else if (e.key === "ArrowRight" || e.key === "Enter") {
        e.preventDefault();
        this.next();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        this.prev();
      }
    };
  }

  public isOpen(): boolean {
    return this.active;
  }

  public start(callbacks: TutorialCallbacks, startIndex = 0): void {
    this.callbacks = callbacks;
    this.stepIdx = Math.max(0, Math.min(TUTORIAL_STEPS.length - 1, startIndex));
    this.active = true;
    window.addEventListener("resize", this.resizeBound);
    window.addEventListener("keydown", this.keyBound);
    this.renderStep();
  }

  public close(markDismissed: boolean): void {
    this.active = false;
    if (markDismissed) setTutorialDismissed(true);
    window.removeEventListener("resize", this.resizeBound);
    window.removeEventListener("keydown", this.keyBound);
    this.rootEl?.remove();
    this.rootEl = null;
    this.callbacks?.onClose?.();
  }

  private next(): void {
    if (this.stepIdx >= TUTORIAL_STEPS.length - 1) {
      this.close(true);
    } else {
      this.stepIdx += 1;
      this.renderStep();
    }
  }

  private prev(): void {
    if (this.stepIdx > 0) {
      this.stepIdx -= 1;
      this.renderStep();
    }
  }

  private findTargetElement(step: TutorialStep): HTMLElement | null {
    for (const sel of step.selectors) {
      const el = document.querySelector<HTMLElement>(sel);
      if (!el) continue;
      const r = el.getBoundingClientRect();
      if (r.width > 8 && r.height > 8) return el;
    }
    return null;
  }

  private renderStep(): void {
    const step = TUTORIAL_STEPS[this.stepIdx];
    if (step.ensureLayout && this.callbacks) {
      this.callbacks.ensurePanelOpen(step.ensureLayout);
    }

    if (!this.rootEl) {
      const el = document.createElement("div");
      el.id = "onboarding-tutorial-root";
      el.className = "tut-overlay";
      el.setAttribute("role", "dialog");
      el.setAttribute("aria-modal", "true");
      el.setAttribute("aria-label", "사용 방법 안내");
      document.body.appendChild(el);
      this.rootEl = el;
    }

    const isFirst = this.stepIdx === 0;
    const isLast = this.stepIdx === TUTORIAL_STEPS.length - 1;
    const dotsHtml = TUTORIAL_STEPS.map(
      (s, i) =>
        `<button type="button" class="tut-dot ${i === this.stepIdx ? "is-active" : ""}" data-tut-step="${i}" aria-label="${i + 1}단계: ${s.title}"></button>`
    ).join("");

    this.rootEl.innerHTML = `
      <div class="tut-backdrop-click" id="tut-backdrop"></div>
      <div class="tut-spotlight" id="tut-spotlight">
        <span class="tut-corner tut-c-tl"></span>
        <span class="tut-corner tut-c-tr"></span>
        <span class="tut-corner tut-c-bl"></span>
        <span class="tut-corner tut-c-br"></span>
      </div>
      <div class="tut-stage" id="tut-stage">
        <div class="tut-mascot-wrap">${MASCOT_SVG}</div>
        <div class="tut-bubble">
          <div class="tut-bubble-arrow" aria-hidden="true"></div>
          <div class="tut-title-row">
            <span class="tut-title-sparkle" aria-hidden="true">✦</span>
            <h2 class="tut-title">${step.title}</h2>
          </div>
          <p class="tut-body">${step.body}</p>
          ${step.badgeHtml || ""}
          <div class="tut-actions">
            <button type="button" class="tut-btn-prev" id="tut-prev" ${isFirst ? "disabled" : ""} aria-label="이전 단계">‹</button>
            <button type="button" class="tut-btn-next" id="tut-next">
              ${isLast ? "시작하기 ✓" : "다음으로 ›"}
            </button>
          </div>
          <div class="tut-links">
            <button type="button" class="tut-link" id="tut-never">다시 보지 않기</button>
            <button type="button" class="tut-link" id="tut-skip">건너뛰기</button>
          </div>
          <div class="tut-dots">${dotsHtml}</div>
        </div>
      </div>
    `;

    this.rootEl.querySelector("#tut-prev")?.addEventListener("click", () => this.prev());
    this.rootEl.querySelector("#tut-next")?.addEventListener("click", () => this.next());
    this.rootEl.querySelector("#tut-never")?.addEventListener("click", () => this.close(true));
    this.rootEl.querySelector("#tut-skip")?.addEventListener("click", () => this.close(false));
    this.rootEl.querySelectorAll<HTMLButtonElement>("[data-tut-step]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.tutStep);
        if (Number.isFinite(idx)) {
          this.stepIdx = idx;
          this.renderStep();
        }
      });
    });

    // Wait a frame after ensurePanelOpen CSS transitions start so geometry is accurate
    requestAnimationFrame(() => this.positionSpotlight());
    window.setTimeout(() => {
      if (this.active) this.positionSpotlight();
    }, 190);
  }

  private positionSpotlight(): void {
    if (!this.rootEl) return;
    const step = TUTORIAL_STEPS[this.stepIdx];
    const spot = this.rootEl.querySelector<HTMLElement>("#tut-spotlight");
    const stage = this.rootEl.querySelector<HTMLElement>("#tut-stage");
    if (!spot || !stage) return;

    const target = this.findTargetElement(step);
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    if (target) {
      target.scrollIntoView({ block: "nearest", inline: "nearest" });
      const r = target.getBoundingClientRect();
      const pad = 7;
      const left = Math.max(4, r.left - pad);
      const top = Math.max(4, r.top - pad);
      const width = Math.min(vw - left - 4, r.width + pad * 2);
      const height = Math.min(vh - top - 4, r.height + pad * 2);
      spot.style.display = "block";
      spot.style.left = `${left}px`;
      spot.style.top = `${top}px`;
      spot.style.width = `${width}px`;
      spot.style.height = `${height}px`;

      // Smartly place the mascot+bubble so it doesn't cover the highlighted target when possible
      const cardW = Math.min(392, vw - 24);
      const cardH = stage.offsetHeight || 335;
      let cx = vw / 2;
      let cy = vh / 2;

      // If target is near top (e.g. header), place stage nicely below center
      if (r.bottom < vh * 0.25) {
        cy = Math.max(r.bottom + 24 + cardH / 2, vh * 0.52);
        cx = Math.max(cardW / 2 + 12, Math.min(vw - cardW / 2 - 12, r.left + r.width / 2));
      } else if (r.right < vw * 0.34 && vw >= 720) {
        // Left sidebar target -> float card comfortably to the right of sidebar
        cx = Math.min(vw - cardW / 2 - 20, Math.max(r.right + 28 + cardW / 2, vw * 0.55));
        cy = vh * 0.5;
      } else {
        cx = vw / 2;
        cy = vh * 0.52;
      }
      cy = Math.max(cardH / 2 + 16, Math.min(vh - cardH / 2 - 16, cy));
      stage.style.left = `${cx}px`;
      stage.style.top = `${cy}px`;
    } else {
      spot.style.display = "none";
      stage.style.left = `${vw / 2}px`;
      stage.style.top = `${vh / 2}px`;
    }
  }
}

export const tutorial = new OnboardingTutorial();
