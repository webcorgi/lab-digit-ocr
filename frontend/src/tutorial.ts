/**
 * Game-style interactive onboarding tutorial with spotlight cutout,
 * pure HTML/CSS cute Apple mascot whose eyes follow the mouse cursor,
 * and a centered speech-bubble card.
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
    ensureLayout: "left",
  },
  {
    id: "mode",
    title: "2. 인식 모드 고르기",
    body: "실험지 표 전체는 기본 <strong>표 (글자·숫자)</strong> 그대로 쓰시면 돼요. 숫자만 적힌 사진은 <strong>숫자만</strong> 모드로 바꿀 수 있어요!",
    selectors: [".header-seg-desktop", ".mobile-seg", ".segmented", "#app-header"],
    ensureLayout: "header",
  },
  {
    id: "edit",
    title: "3. 노란 칸 확인·수정 & 빈 칸 추가!",
    body: "AI가 헷갈린 숫자만 <strong>노란색</strong>으로 표시해요. 위 원본 사진을 보며 틀린 칸만 클릭해 고치세요! 인식 안 된 빈 칸은 <strong>+ 클릭</strong>으로 바로 만들고, 합쳐진 칸은 <strong>칸 나누기</strong>로 쪼갤 수 있어요.",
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
    body: "엑셀을 안 받아도 학습돼요! 숫자를 고치면 <strong>3초 뒤 자동 저장</strong>되며, 바로 끝내려면 아래 파란색 <strong>지금 저장</strong> 버튼을 눌러주세요. 1건이라도 쌓인 날엔 <strong>매일 새벽 3시</strong>에 AI가 스스로 재학습해요!",
    badgeHtml: `
      <div class="tut-mini-flow">
        <span class="tut-chip tut-chip-edit">수정 · ✓ 맞음</span>
        <span class="tut-arrow">→</span>
        <span class="tut-chip tut-chip-ai">지금 저장 (또는 3초 자동)</span>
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

/** Pure HTML + CSS cute Apple mascot with mouse-tracking pupils */
const APPLE_MASCOT_HTML = `
  <div class="apple-mascot" aria-hidden="true">
    <div class="apple-aura"></div>
    <div class="apple-stem"></div>
    <div class="apple-leaf"></div>
    <div class="apple-body">
      <div class="apple-lobe apple-lobe-l"></div>
      <div class="apple-lobe apple-lobe-r"></div>
      <div class="apple-shine"></div>
      <div class="apple-face">
        <div class="apple-eyes">
          <div class="apple-eye" data-apple-eye>
            <div class="apple-pupil" data-apple-pupil></div>
          </div>
          <div class="apple-eye" data-apple-eye>
            <div class="apple-pupil" data-apple-pupil></div>
          </div>
        </div>
        <div class="apple-cheek apple-cheek-l"></div>
        <div class="apple-cheek apple-cheek-r"></div>
        <div class="apple-mouth"></div>
      </div>
    </div>
  </div>
`;

let lastPointerPos: { x: number; y: number } | null = null;

export function updateAppleEyesToPointer(clientX: number, clientY: number): void {
  const eyes = document.querySelectorAll<HTMLElement>("[data-apple-eye]");
  eyes.forEach((eye) => {
    const pupil = eye.querySelector<HTMLElement>("[data-apple-pupil]");
    if (!pupil) return;
    const rect = eye.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const dx = clientX - cx;
    const dy = clientY - cy;
    const dist = Math.hypot(dx, dy);
    const localEyeWidth = eye.offsetWidth || rect.width;
    const maxOffset = Math.max(2.5, localEyeWidth * 0.23);
    const ratio = dist > 0.001 ? Math.min(maxOffset, dist / 22) / dist : 0;
    const tx = dx * ratio;
    const ty = dy * ratio;
    pupil.style.transform = `translate(calc(-50% + ${tx.toFixed(2)}px), calc(-50% + ${ty.toFixed(2)}px))`;
  });
}

// Keep apple mascot eyes responsive everywhere (both login badge and tutorial)
window.addEventListener(
  "pointermove",
  (e) => {
    lastPointerPos = { x: e.clientX, y: e.clientY };
    updateAppleEyesToPointer(e.clientX, e.clientY);
  },
  { passive: true }
);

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
        <div class="tut-mascot-wrap">${APPLE_MASCOT_HTML}</div>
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

    requestAnimationFrame(() => {
      this.positionSpotlight();
      if (lastPointerPos) {
        updateAppleEyesToPointer(lastPointerPos.x, lastPointerPos.y);
      }
    });
    window.setTimeout(() => {
      if (this.active) this.positionSpotlight();
    }, 190);
  }

  private positionSpotlight(): void {
    if (!this.rootEl) return;
    const step = TUTORIAL_STEPS[this.stepIdx];
    const spot = this.rootEl.querySelector<HTMLElement>("#tut-spotlight");
    if (!spot) return;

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
    } else {
      spot.style.display = "none";
    }
  }
}

export const tutorial = new OnboardingTutorial();
