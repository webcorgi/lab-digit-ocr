/**
 * Privacy-safe Google Analytics 4 (GA4) + Microsoft Clarity loader.
 * Loaded dynamically from bundled JS so Content-Security-Policy stays strict
 * (no 'unsafe-inline' in script-src) and only activates on https://lab.corg.app.
 */

const GA4_MEASUREMENT_ID = (
  import.meta.env.VITE_GA4_MEASUREMENT_ID || "G-YS8Q157CSY"
).trim();

const CLARITY_PROJECT_ID = (
  import.meta.env.VITE_CLARITY_PROJECT_ID || "ztoxb6vaki"
).trim();

type ClarityFn = ((...args: unknown[]) => void) & { q?: unknown[] };

declare global {
  interface Window {
    dataLayer?: unknown[];
    gtag?: (...args: unknown[]) => void;
    clarity?: ClarityFn;
  }
}

let initialized = false;

function isProductionTrackingHost(): boolean {
  return (
    window.location.protocol === "https:" &&
    window.location.hostname === "lab.corg.app"
  );
}

export function initAnalytics(): void {
  if (initialized || !isProductionTrackingHost()) return;
  initialized = true;

  if (/^G-[A-Z0-9]{6,20}$/.test(GA4_MEASUREMENT_ID)) {
    window.dataLayer = window.dataLayer || [];
    // GA4 gtag.js requires pushing the native Arguments object into dataLayer
    window.gtag = function gtag() {
      // eslint-disable-next-line prefer-rest-params
      window.dataLayer?.push(arguments);
    };
    window.gtag("js", new Date());
    window.gtag("config", GA4_MEASUREMENT_ID, {
      anonymize_ip: true,
    });

    const gaScript = document.createElement("script");
    gaScript.async = true;
    gaScript.src = `https://www.googletagmanager.com/gtag/js?id=${encodeURIComponent(GA4_MEASUREMENT_ID)}`;
    document.head.appendChild(gaScript);
  }

  if (/^[a-z0-9]{6,20}$/i.test(CLARITY_PROJECT_ID)) {
    window.clarity =
      window.clarity ||
      function clarityStub() {
        // eslint-disable-next-line prefer-rest-params
        (window.clarity!.q = window.clarity!.q || []).push(arguments);
      };

    const clarityScript = document.createElement("script");
    clarityScript.async = true;
    clarityScript.src = `https://www.clarity.ms/tag/${encodeURIComponent(CLARITY_PROJECT_ID)}`;
    document.head.appendChild(clarityScript);
  }
}

export function trackEvent(
  eventName: string,
  params?: Record<string, string | number | boolean>
): void {
  if (!initialized) return;
  try {
    if (typeof window.gtag === "function") {
      window.gtag("event", eventName, params ?? {});
    }
    if (typeof window.clarity === "function") {
      window.clarity("event", eventName);
    }
  } catch {
    // Analytics failure must never interrupt core OCR workflow
  }
}
