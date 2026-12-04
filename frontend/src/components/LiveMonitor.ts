export type SourceMode = "webcam" | "youtube";

export type PillTone = "neutral" | "connected" | "warning" | "error";

export interface HealthResponse {
  status: string;
  camera_running?: boolean;
  inference_fps?: number | null;
  source_mode?: SourceMode;
  source_title?: string;
  source_status?: string | null;
  classifier_mode?: string | null;
  classifier_warning?: string | null;
}

export interface TelemetryMessage {
  kind: "telemetry";
  persons?: number;
  fall_score?: number;
  aggression_score?: number;
  classifier_mode?: string | null;
  classifier_warning?: string | null;
  inference_fps?: number | null;
  source_status?: string | null;
}

export interface EventRecord {
  id: string;
  camera_id: string;
  event_type: "FALL" | "AGGRESSION";
  timestamp: number;
  confidence: number;
  status: "pending" | "confirmed" | "false_positive";
}

type ThresholdKey = "jev_fall_threshold" | "jev_aggression_threshold";
type SourceFeedbackKind = "loading" | "error" | "success" | "info" | "none";

const THRESHOLD_DEBOUNCE_MS = 200;
const RECONNECT_DELAY_MS = 3000;

function formatDateTime(tsSeconds: number): string {
  return new Date(tsSeconds * 1000).toLocaleString();
}

function toFiniteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function truncateText(text: string, maxLen: number): string {
  if (text.length <= maxLen) return text;
  return `${text.slice(0, maxLen - 1)}…`;
}

function formatClassifierMode(mode: string): { label: string; tone: PillTone } {
  const normalized = mode.trim().toLowerCase();
  switch (normalized) {
    case "jev":
      return { label: "Jev", tone: "connected" };
    case "local_gpu":
      return { label: "Local GPU RTX", tone: "connected" };
    case "kinematic":
      return { label: "Cinemático", tone: "neutral" };
    case "jev_fallback_local":
      return { label: "Local GPU RTX (respaldo)", tone: "warning" };
    case "jev_fallback_kinematic":
      return { label: "Cinemático (respaldo)", tone: "warning" };
    default: {
      if (normalized.includes("fallback") && normalized.includes("local")) {
        return { label: "Local GPU RTX (respaldo)", tone: "warning" };
      }
      if (normalized.includes("fallback") && normalized.includes("kinematic")) {
        return { label: "Cinemático (respaldo)", tone: "warning" };
      }
      if (normalized.includes("local")) {
        return { label: "Local GPU RTX", tone: "connected" };
      }
      if (normalized.includes("kinematic")) {
        return { label: "Cinemático", tone: "neutral" };
      }
      if (normalized.includes("jev")) {
        return { label: "Jev", tone: "connected" };
      }
      return { label: mode.trim(), tone: "neutral" };
    }
  }
}

function formatSourceStatusSuffix(
  status: string | null,
): { suffix: string; tone: PillTone | null } {
  if (!status) return { suffix: "", tone: null };
  const normalized = status.trim().toLowerCase();
  switch (normalized) {
    case "running":
      return { suffix: "", tone: "connected" };
    case "eof":
      return { suffix: " · Video finalizado", tone: "warning" };
    case "retrying":
      return { suffix: " · Reconectando...", tone: "warning" };
    case "starting":
      return { suffix: " · Iniciando...", tone: "neutral" };
    case "idle":
      return { suffix: " · En espera", tone: "neutral" };
    case "stopped":
      return { suffix: " · Detenida", tone: "neutral" };
    case "unavailable":
      return { suffix: " · Sin señal", tone: "error" };
    case "error":
      return { suffix: " · Error", tone: "error" };
    default:
      return { suffix: ` · ${status.trim()}`, tone: "neutral" };
  }
}

export function initLiveMonitor(backendUrl: string): void {
  const videoEl = document.getElementById("live-video") as HTMLVideoElement | null;
  const classifierStatusEl = document.getElementById("classifier-status");
  const classifierWarningEl = document.getElementById("classifier-warning") as HTMLElement | null;
  const classifierWarningTextEl = document.getElementById("classifier-warning-text");
  const webrtcPill = document.getElementById("webrtc-status");
  const wsPill = document.getElementById("ws-status");
  const activeBarEl = document.getElementById("active-bar");
  const badgeEl = document.getElementById("event-badge");
  const metaEl = document.getElementById("event-meta");
  const confirmBtn = document.getElementById("btn-confirm") as HTMLButtonElement | null;
  const fpBtn = document.getElementById("btn-false-positive") as HTMLButtonElement | null;
  const recentListEl = document.getElementById("recent-list");
  const telemetryEl = document.getElementById("telemetry-readout");
  const fallSlider = document.getElementById("fall-th-slider") as HTMLInputElement | null;
  const aggSlider = document.getElementById("agg-th-slider") as HTMLInputElement | null;
  const fallValEl = document.getElementById("fall-th-val");
  const aggValEl = document.getElementById("agg-th-val");
  const sourceStatusEl = document.getElementById("source-status");
  const modeWebcamBtn = document.getElementById("mode-webcam") as HTMLButtonElement | null;
  const modeYoutubeBtn = document.getElementById("mode-youtube") as HTMLButtonElement | null;
  const ytControlsEl = document.getElementById("youtube-controls") as HTMLElement | null;
  const ytInput = document.getElementById("youtube-url") as HTMLInputElement | null;
  const ytBtn = document.getElementById("btn-youtube") as HTMLButtonElement | null;
  const sourceFeedbackEl = document.getElementById("source-feedback") as HTMLElement | null;

  let activeEvent: EventRecord | null = null;
  let recentEvents: EventRecord[] = [];
  let isSwitchingSource = false;

  let currentSourceMode: SourceMode = "webcam";
  let currentSourceTitle = "Webcam";
  let currentSourceStatus: string | null = null;
  let currentCameraRunning = false;

  let currentClassifierMode: string | null = null;
  let currentClassifierWarning: string | null = null;
  let currentInferenceFps: number | null = null;

  let pendingThresholds: Partial<Record<ThresholdKey, number>> = {};
  let thresholdSaveTimer: number | null = null;

  let currentPc: RTCPeerConnection | null = null;
  let webrtcReconnectTimer: number | null = null;

  let currentWs: WebSocket | null = null;
  let wsReconnectTimer: number | null = null;
  let hasWsOpenedOnce = false;
  let initialLoadFailed = false;

  function setStatusPill(
    el: HTMLElement | null,
    label: string,
    tone: PillTone | boolean,
    tooltip?: string,
  ): void {
    if (!el) return;
    el.textContent = label;
    if (tooltip !== undefined) {
      el.title = tooltip;
    } else {
      el.removeAttribute("title");
    }
    const resolved: PillTone =
      typeof tone === "boolean" ? (tone ? "connected" : "neutral") : tone;
    el.className = resolved === "neutral" ? "pill" : `pill ${resolved}`;
  }

  function renderClassifierStatus(): void {
    const fpsText =
      currentInferenceFps !== null ? ` · ${currentInferenceFps.toFixed(1)} FPS` : "";

    if (currentClassifierMode) {
      const { label, tone } = formatClassifierMode(currentClassifierMode);
      const effectiveTone: PillTone = currentClassifierWarning ? "warning" : tone;
      setStatusPill(classifierStatusEl, `Detector: ${label}${fpsText}`, effectiveTone);
    } else if (currentInferenceFps !== null) {
      const tone: PillTone = currentClassifierWarning ? "warning" : "neutral";
      setStatusPill(classifierStatusEl, `Detector: Activo${fpsText}`, tone);
    } else {
      const tone: PillTone = currentClassifierWarning ? "warning" : "neutral";
      setStatusPill(classifierStatusEl, "Detector: —", tone);
    }

    if (classifierWarningEl && classifierWarningTextEl) {
      if (currentClassifierWarning) {
        classifierWarningTextEl.textContent = currentClassifierWarning;
        classifierWarningEl.hidden = false;
      } else {
        classifierWarningTextEl.textContent = "";
        classifierWarningEl.hidden = true;
      }
    }
  }

  function renderRecentList(): void {
    if (!recentListEl) return;
    recentListEl.innerHTML = "";
    for (const ev of recentEvents) {
      const tr = document.createElement("tr");
      if (activeEvent && ev.id === activeEvent.id) {
        tr.classList.add("selected");
      }

      const tdType = document.createElement("td");
      const badge = document.createElement("span");
      const isFall = ev.event_type === "FALL";
      badge.className = `badge ${isFall ? "fall" : "aggression"}`;
      badge.textContent = isFall ? "CAÍDA" : "AGRESIÓN";
      tdType.appendChild(badge);

      const tdTime = document.createElement("td");
      tdTime.textContent = formatDateTime(ev.timestamp);

      const tdConf = document.createElement("td");
      tdConf.textContent = `${Math.round(ev.confidence * 100)}%`;

      const tdStatus = document.createElement("td");
      tdStatus.textContent = ev.status;

      tr.appendChild(tdType);
      tr.appendChild(tdTime);
      tr.appendChild(tdConf);
      tr.appendChild(tdStatus);
      tr.addEventListener("click", () => renderActiveEvent(ev, false));
      recentListEl.appendChild(tr);
    }
  }

  function renderActiveEvent(ev: EventRecord | null, highlight = false): void {
    activeEvent = ev;
    if (!ev) {
      if (badgeEl) {
        badgeEl.textContent = "Sin eventos activos";
        badgeEl.className = "badge idle";
      }
      if (metaEl) metaEl.textContent = "Esperando detecciones confirmadas...";
      if (confirmBtn) confirmBtn.disabled = true;
      if (fpBtn) fpBtn.disabled = true;
      renderRecentList();
      return;
    }

    const isFall = ev.event_type === "FALL";
    if (badgeEl) {
      badgeEl.textContent = isFall ? "CAÍDA" : "AGRESIÓN";
      badgeEl.className = `badge ${isFall ? "fall" : "aggression"}`;
    }
    if (metaEl) {
      const pct = Math.round(ev.confidence * 100);
      metaEl.textContent = `${formatDateTime(ev.timestamp)} · Confianza ${pct}% · Estado: ${ev.status}`;
    }
    if (confirmBtn) confirmBtn.disabled = false;
    if (fpBtn) fpBtn.disabled = false;

    if (highlight && activeBarEl) {
      activeBarEl.classList.remove("alert-pulse");
      void activeBarEl.offsetWidth;
      activeBarEl.classList.add("alert-pulse");
    }

    renderRecentList();
  }

  async function updateStatus(status: "confirmed" | "false_positive"): Promise<void> {
    if (!activeEvent) return;
    try {
      const res = await fetch(`${backendUrl}/api/events/${activeEvent.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status }),
      });
      if (!res.ok) return;
      const updated: EventRecord = await res.json();
      recentEvents = recentEvents.map((e) => (e.id === updated.id ? updated : e));
      renderActiveEvent(updated, false);
    } catch {
      // Ignore transient network errors
    }
  }

  confirmBtn?.addEventListener("click", () => void updateStatus("confirmed"));
  fpBtn?.addEventListener("click", () => void updateStatus("false_positive"));

  function setActiveModeUI(mode: SourceMode): void {
    const isYoutube = mode === "youtube";
    modeWebcamBtn?.classList.toggle("active", !isYoutube);
    modeWebcamBtn?.setAttribute("aria-selected", String(!isYoutube));
    modeYoutubeBtn?.classList.toggle("active", isYoutube);
    modeYoutubeBtn?.setAttribute("aria-selected", String(isYoutube));
    if (ytControlsEl) {
      ytControlsEl.hidden = !isYoutube;
    }
  }

  function setSourceFeedback(kind: SourceFeedbackKind, message = ""): void {
    if (!sourceFeedbackEl) return;
    if (kind === "none") {
      sourceFeedbackEl.hidden = true;
      sourceFeedbackEl.className = "source-feedback";
      sourceFeedbackEl.textContent = "";
      return;
    }
    sourceFeedbackEl.hidden = false;
    sourceFeedbackEl.className = `source-feedback ${kind}`;
    sourceFeedbackEl.textContent = message;
  }

  function updateSourceStatusPill(force = false): void {
    if (isSwitchingSource && !force) return;
    const fullBase =
      currentSourceMode === "youtube"
        ? `Fuente: YouTube (${currentSourceTitle || "Video"})`
        : currentSourceTitle && currentSourceTitle !== "Webcam"
          ? `Fuente: ${currentSourceTitle}`
          : "Fuente: Cámara en vivo";
    const shortBase =
      currentSourceMode === "youtube"
        ? `Fuente: YouTube (${truncateText(currentSourceTitle || "Video", 36)})`
        : currentSourceTitle && currentSourceTitle !== "Webcam"
          ? `Fuente: ${truncateText(currentSourceTitle, 36)}`
          : "Fuente: Cámara en vivo";

    const { suffix, tone } = formatSourceStatusSuffix(currentSourceStatus);
    const resolvedTone: PillTone = tone ?? (currentCameraRunning ? "connected" : "neutral");
    setStatusPill(sourceStatusEl, `${shortBase}${suffix}`, resolvedTone, `${fullBase}${suffix}`);
  }

  function applySourceStatus(rawStatus: unknown): void {
    if (typeof rawStatus !== "string" || rawStatus.trim() === "") return;
    const nextStatus = rawStatus.trim().toLowerCase();
    const prevStatus = currentSourceStatus;
    currentSourceStatus = nextStatus;

    if (nextStatus === "running") {
      currentCameraRunning = true;
    } else if (
      nextStatus === "eof" ||
      nextStatus === "stopped" ||
      nextStatus === "error" ||
      nextStatus === "unavailable"
    ) {
      currentCameraRunning = false;
    }

    updateSourceStatusPill();

    if (!isSwitchingSource) {
      if (nextStatus === "eof" && prevStatus !== "eof") {
        const msg =
          currentSourceMode === "youtube"
            ? "Video de YouTube finalizado (EOF). Puedes cargar otro enlace o volver a la cámara."
            : "La fuente de video ha finalizado (EOF).";
        setSourceFeedback("info", msg);
      } else if (prevStatus === "eof" && nextStatus === "running") {
        if (sourceFeedbackEl?.classList.contains("info")) {
          setSourceFeedback("none");
        }
      }
    }
  }

  function applyHealthPayload(health: HealthResponse, syncModeTab: boolean): void {
    const mode: SourceMode = health.source_mode === "youtube" ? "youtube" : "webcam";
    currentSourceMode = mode;
    currentSourceTitle = health.source_title || (mode === "youtube" ? "Video" : "Webcam");
    currentCameraRunning = Boolean(health.camera_running);

    if (syncModeTab) {
      setActiveModeUI(mode);
    }

    if (typeof health.source_status === "string" && health.source_status.trim() !== "") {
      applySourceStatus(health.source_status);
    } else {
      currentSourceStatus = null;
      updateSourceStatusPill();
    }

    const fps = toFiniteNumber(health.inference_fps);
    if (fps !== null && fps >= 0) {
      currentInferenceFps = fps;
    }

    if ("classifier_mode" in health) {
      currentClassifierMode =
        typeof health.classifier_mode === "string" && health.classifier_mode.trim() !== ""
          ? health.classifier_mode.trim()
          : null;
    }

    if ("classifier_warning" in health) {
      currentClassifierWarning =
        typeof health.classifier_warning === "string" && health.classifier_warning.trim() !== ""
          ? health.classifier_warning.trim()
          : null;
    }

    renderClassifierStatus();
  }

  function applyFetchedEvents(fetched: EventRecord[], isReconnect: boolean): void {
    const prevIds = new Set(recentEvents.map((e) => e.id));
    recentEvents = fetched;

    if (isReconnect) {
      const missedEvent =
        recentEvents.find((e) => !prevIds.has(e.id) && e.status === "pending") ??
        recentEvents.find((e) => !prevIds.has(e.id));
      if (missedEvent) {
        renderActiveEvent(missedEvent, true);
        return;
      }
      if (activeEvent) {
        const refreshed = recentEvents.find((e) => e.id === activeEvent?.id);
        if (refreshed) {
          renderActiveEvent(refreshed, false);
          return;
        }
      }
    }

    if (!activeEvent) {
      const pending = recentEvents.find((e) => e.status === "pending");
      if (pending) {
        renderActiveEvent(pending, false);
        return;
      }
    }

    renderRecentList();
  }

  async function loadInitialEvents(isReconnect = false): Promise<void> {
    try {
      const [evRes, cfgRes, healthRes] = await Promise.all([
        fetch(`${backendUrl}/api/events?limit=50`),
        fetch(`${backendUrl}/api/settings`),
        fetch(`${backendUrl}/api/health`),
      ]);
      if (healthRes.ok) {
        const health: HealthResponse = await healthRes.json();
        applyHealthPayload(health, !isReconnect);
      }
      if (cfgRes.ok) {
        const cfg = (await cfgRes.json()) as Record<string, unknown>;
        const fallTh = toFiniteNumber(cfg.jev_fall_threshold);
        const aggTh = toFiniteNumber(cfg.jev_aggression_threshold);
        if (fallSlider && fallValEl && fallTh !== null) {
          fallSlider.value = String(fallTh);
          fallValEl.textContent = fallTh.toFixed(2);
        }
        if (aggSlider && aggValEl && aggTh !== null) {
          aggSlider.value = String(aggTh);
          aggValEl.textContent = aggTh.toFixed(2);
        }
      }
      if (evRes.ok) {
        const fetched: EventRecord[] = await evRes.json();
        applyFetchedEvents(fetched, isReconnect);
      }
      initialLoadFailed = !(evRes.ok && cfgRes.ok && healthRes.ok);
    } catch {
      initialLoadFailed = true;
      // Backend may still be starting
    }
  }

  async function flushThresholdUpdates(): Promise<void> {
    const payload = pendingThresholds;
    pendingThresholds = {};
    if (Object.keys(payload).length === 0) return;
    try {
      await fetch(`${backendUrl}/api/settings`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } catch {
      // Ignore transient network errors while backend restarts
    }
  }

  function scheduleThresholdSave(key: ThresholdKey, val: number): void {
    pendingThresholds[key] = val;
    if (thresholdSaveTimer !== null) {
      window.clearTimeout(thresholdSaveTimer);
    }
    thresholdSaveTimer = window.setTimeout(() => {
      thresholdSaveTimer = null;
      void flushThresholdUpdates();
    }, THRESHOLD_DEBOUNCE_MS);
  }

  fallSlider?.addEventListener("input", () => {
    const val = Number(fallSlider.value);
    if (fallValEl) fallValEl.textContent = val.toFixed(2);
    scheduleThresholdSave("jev_fall_threshold", val);
  });

  aggSlider?.addEventListener("input", () => {
    const val = Number(aggSlider.value);
    if (aggValEl) aggValEl.textContent = val.toFixed(2);
    scheduleThresholdSave("jev_aggression_threshold", val);
  });

  function setSourceControlsDisabled(disabled: boolean): void {
    if (modeWebcamBtn) modeWebcamBtn.disabled = disabled;
    if (modeYoutubeBtn) modeYoutubeBtn.disabled = disabled;
    if (ytBtn) ytBtn.disabled = disabled;
    if (ytInput) ytInput.disabled = disabled;
  }

  async function switchSource(mode: SourceMode): Promise<void> {
    if (isSwitchingSource) return;
    const url = ytInput?.value.trim() || "";
    if (mode === "youtube" && !(url.startsWith("http://") || url.startsWith("https://"))) {
      setSourceFeedback("error", "Ingresa una URL válida de YouTube (https://...).");
      ytInput?.focus();
      return;
    }

    isSwitchingSource = true;
    setSourceControlsDisabled(true);
    setStatusPill(sourceStatusEl, "Fuente: Cambiando...", "neutral");
    setSourceFeedback(
      "loading",
      mode === "youtube"
        ? "Resolviendo enlace de YouTube con yt-dlp e iniciando detección..."
        : "Cambiando a cámara en vivo...",
    );

    try {
      const res = await fetch(`${backendUrl}/api/source`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(mode === "youtube" ? { mode, url } : { mode }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "" }));
        const detail =
          typeof err.detail === "string" && err.detail ? err.detail : `HTTP ${res.status}`;
        currentSourceStatus = "error";
        currentCameraRunning = false;
        setStatusPill(sourceStatusEl, "Fuente: Error", "error");
        setSourceFeedback("error", `No se pudo iniciar la fuente: ${detail}`);
        return;
      }
      const data: { mode: SourceMode; title?: string } = await res.json();
      currentSourceMode = data.mode;
      currentSourceTitle = data.title || (data.mode === "youtube" ? "Video" : "Webcam");
      currentSourceStatus = "running";
      currentCameraRunning = true;
      setActiveModeUI(data.mode);
      updateSourceStatusPill(true);
      setSourceFeedback(
        "success",
        data.mode === "youtube"
          ? `Video de YouTube activo: ${data.title || "Video"}`
          : "Cámara en vivo activa.",
      );
    } catch {
      currentSourceStatus = "error";
      currentCameraRunning = false;
      setStatusPill(sourceStatusEl, "Fuente: Error", "error");
      setSourceFeedback("error", "Error de conexión con el backend al cambiar la fuente.");
    } finally {
      isSwitchingSource = false;
      setSourceControlsDisabled(false);
    }
  }

  modeWebcamBtn?.addEventListener("click", () => {
    setActiveModeUI("webcam");
    void switchSource("webcam");
  });

  modeYoutubeBtn?.addEventListener("click", () => {
    setActiveModeUI("youtube");
    if (!isSwitchingSource) {
      setSourceFeedback("none");
    }
    ytInput?.focus();
  });

  ytBtn?.addEventListener("click", () => void switchSource("youtube"));
  ytInput?.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      void switchSource("youtube");
    }
  });

  function closePeerConnection(pc: RTCPeerConnection | null): void {
    if (!pc) return;
    pc.onconnectionstatechange = null;
    pc.ontrack = null;
    try {
      pc.close();
    } catch {
      // Ignore already-closed peer connection errors
    }
  }

  function scheduleWebRTCReconnect(delayMs = RECONNECT_DELAY_MS): void {
    if (webrtcReconnectTimer !== null) return;
    webrtcReconnectTimer = window.setTimeout(() => {
      webrtcReconnectTimer = null;
      void connectWebRTC();
    }, delayMs);
  }

  async function connectWebRTC(): Promise<void> {
    if (!videoEl) return;
    if (webrtcReconnectTimer !== null) {
      window.clearTimeout(webrtcReconnectTimer);
      webrtcReconnectTimer = null;
    }

    if (currentPc) {
      closePeerConnection(currentPc);
      currentPc = null;
    }

    const pc = new RTCPeerConnection();
    currentPc = pc;
    pc.addTransceiver("video", { direction: "recvonly" });

    pc.ontrack = (event) => {
      if (currentPc !== pc) return;
      if (videoEl.srcObject !== event.streams[0]) {
        videoEl.srcObject = event.streams[0];
      }
    };

    pc.onconnectionstatechange = () => {
      if (currentPc !== pc) return;
      const state = pc.connectionState;
      const ok = state === "connected";
      setStatusPill(webrtcPill, `WebRTC: ${state}`, ok);
      if (state === "disconnected" || state === "failed" || state === "closed") {
        closePeerConnection(pc);
        currentPc = null;
        setStatusPill(webrtcPill, "WebRTC: Reintentando...", false);
        scheduleWebRTCReconnect(RECONNECT_DELAY_MS);
      }
    };

    try {
      const offer = await pc.createOffer();
      if (currentPc !== pc) {
        closePeerConnection(pc);
        return;
      }
      await pc.setLocalDescription(offer);
      const res = await fetch(`${backendUrl}/api/webrtc/offer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sdp: offer.sdp, type: offer.type }),
      });
      if (!res.ok) throw new Error("SDP offer failed");
      const answer = await res.json();
      if (currentPc !== pc) {
        closePeerConnection(pc);
        return;
      }
      await pc.setRemoteDescription(new RTCSessionDescription(answer));
    } catch {
      if (currentPc === pc) {
        closePeerConnection(pc);
        currentPc = null;
        setStatusPill(webrtcPill, "WebRTC: Reintentando...", false);
        scheduleWebRTCReconnect(RECONNECT_DELAY_MS);
      } else {
        closePeerConnection(pc);
      }
    }
  }

  function handleTelemetry(data: TelemetryMessage): void {
    const persons = toFiniteNumber(data.persons) ?? 0;
    const fallScore = toFiniteNumber(data.fall_score) ?? 0;
    const aggScore = toFiniteNumber(data.aggression_score) ?? 0;

    if (telemetryEl) {
      telemetryEl.textContent = `Scores en vivo — Personas: ${persons} · Caída: ${fallScore.toFixed(2)} · Agresión: ${aggScore.toFixed(2)}`;
    }

    let classifierChanged = false;
    const fps = toFiniteNumber(data.inference_fps);
    if (fps !== null && fps >= 0) {
      currentInferenceFps = fps;
      classifierChanged = true;
    }

    if ("classifier_mode" in data) {
      currentClassifierMode =
        typeof data.classifier_mode === "string" && data.classifier_mode.trim() !== ""
          ? data.classifier_mode.trim()
          : null;
      classifierChanged = true;
    }

    if ("classifier_warning" in data) {
      currentClassifierWarning =
        typeof data.classifier_warning === "string" && data.classifier_warning.trim() !== ""
          ? data.classifier_warning.trim()
          : null;
      classifierChanged = true;
    }

    if (classifierChanged) {
      renderClassifierStatus();
    }

    if ("source_status" in data && typeof data.source_status === "string") {
      applySourceStatus(data.source_status);
    }
  }

  function scheduleWsReconnect(delayMs = RECONNECT_DELAY_MS): void {
    if (wsReconnectTimer !== null) return;
    wsReconnectTimer = window.setTimeout(() => {
      wsReconnectTimer = null;
      connectEventSocket();
    }, delayMs);
  }

  async function syncAfterReconnect(): Promise<void> {
    if (initialLoadFailed) {
      await loadInitialEvents(true);
      return;
    }
    try {
      const [evRes, healthRes] = await Promise.all([
        fetch(`${backendUrl}/api/events?limit=50`),
        fetch(`${backendUrl}/api/health`),
      ]);
      if (healthRes.ok) {
        const health: HealthResponse = await healthRes.json();
        applyHealthPayload(health, false);
      }
      if (evRes.ok) {
        const fetched: EventRecord[] = await evRes.json();
        applyFetchedEvents(fetched, true);
      }
    } catch {
      // Backend may still be recovering
    }
  }

  function connectEventSocket(): void {
    if (wsReconnectTimer !== null) {
      window.clearTimeout(wsReconnectTimer);
      wsReconnectTimer = null;
    }
    if (currentWs) {
      currentWs.onopen = null;
      currentWs.onclose = null;
      currentWs.onmessage = null;
      currentWs.onerror = null;
      if (
        currentWs.readyState === WebSocket.OPEN ||
        currentWs.readyState === WebSocket.CONNECTING
      ) {
        currentWs.close();
      }
      currentWs = null;
    }

    const wsUrl = backendUrl.replace(/^http/, "ws") + "/ws/events";
    const ws = new WebSocket(wsUrl);
    currentWs = ws;

    ws.onopen = () => {
      if (currentWs !== ws) return;
      setStatusPill(wsPill, "Eventos WS: Conectado", true);
      const isReconnect = hasWsOpenedOnce;
      hasWsOpenedOnce = true;
      if (isReconnect || initialLoadFailed) {
        void syncAfterReconnect();
      }
    };

    ws.onclose = () => {
      if (currentWs !== ws) return;
      currentWs = null;
      setStatusPill(wsPill, "Eventos WS: Reintentando...", false);
      scheduleWsReconnect(RECONNECT_DELAY_MS);
    };

    ws.onmessage = (msg) => {
      if (currentWs !== ws) return;
      let parsed: unknown;
      try {
        parsed = JSON.parse(String(msg.data));
      } catch {
        return;
      }
      if (!parsed || typeof parsed !== "object") return;
      const data = parsed as Record<string, unknown>;

      if (data.kind === "telemetry") {
        handleTelemetry(data as unknown as TelemetryMessage);
        return;
      }

      const isEventPayload =
        data.kind === "event" ||
        (typeof data.id === "string" &&
          (data.event_type === "FALL" || data.event_type === "AGGRESSION"));
      if (!isEventPayload) return;

      const ev: EventRecord = {
        id: String(data.id),
        camera_id: typeof data.camera_id === "string" ? data.camera_id : "cam-1",
        event_type: data.event_type === "FALL" ? "FALL" : "AGGRESSION",
        timestamp: toFiniteNumber(data.timestamp) ?? Date.now() / 1000,
        confidence: toFiniteNumber(data.confidence) ?? 0,
        status:
          data.status === "confirmed" || data.status === "false_positive"
            ? data.status
            : "pending",
      };
      recentEvents = [ev, ...recentEvents.filter((e) => e.id !== ev.id)].slice(0, 50);
      renderActiveEvent(ev, true);
    };
  }

  window.addEventListener("beforeunload", () => {
    closePeerConnection(currentPc);
    currentPc = null;
  });

  void loadInitialEvents();
  void connectWebRTC();
  connectEventSocket();
}
