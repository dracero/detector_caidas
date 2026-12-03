export type SourceMode = "webcam" | "youtube";

export interface HealthResponse {
  status: string;
  camera_running?: boolean;
  inference_fps?: number;
  source_mode?: SourceMode;
  source_title?: string;
}

export interface EventRecord {
  id: string;
  camera_id: string;
  event_type: "FALL" | "AGGRESSION";
  timestamp: number;
  confidence: number;
  status: "pending" | "confirmed" | "false_positive";
}

function formatDateTime(tsSeconds: number): string {
  return new Date(tsSeconds * 1000).toLocaleString();
}

export function initLiveMonitor(backendUrl: string): void {
  const videoEl = document.getElementById("live-video") as HTMLVideoElement | null;
  const webrtcPill = document.getElementById("webrtc-status");
  const wsPill = document.getElementById("ws-status");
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

  function setStatusPill(el: HTMLElement | null, label: string, connected: boolean): void {
    if (!el) return;
    el.textContent = label;
    el.classList.toggle("connected", connected);
  }

  function renderActiveEvent(ev: EventRecord | null): void {
    activeEvent = ev;
    if (!ev) {
      if (badgeEl) {
        badgeEl.textContent = "Sin eventos activos";
        badgeEl.className = "badge idle";
      }
      if (metaEl) metaEl.textContent = "Esperando detecciones confirmadas...";
      if (confirmBtn) confirmBtn.disabled = true;
      if (fpBtn) fpBtn.disabled = true;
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
  }

  function renderRecentList(): void {
    if (!recentListEl) return;
    recentListEl.innerHTML = "";
    for (const ev of recentEvents) {
      const tr = document.createElement("tr");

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
      tr.addEventListener("click", () => renderActiveEvent(ev));
      recentListEl.appendChild(tr);
    }
  }

  async function updateStatus(status: "confirmed" | "false_positive"): Promise<void> {
    if (!activeEvent) return;
    const res = await fetch(`${backendUrl}/api/events/${activeEvent.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status }),
    });
    if (!res.ok) return;
    const updated: EventRecord = await res.json();
    recentEvents = recentEvents.map((e) => (e.id === updated.id ? updated : e));
    renderActiveEvent(updated);
    renderRecentList();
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

  function setSourceFeedback(
    kind: "loading" | "error" | "success" | "none",
    message = "",
  ): void {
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

  function updateSourcePill(mode: SourceMode, title?: string, active = true): void {
    const label =
      mode === "youtube"
        ? `Fuente: YouTube (${title || "Video"})`
        : title && title !== "Webcam"
          ? `Fuente: ${title}`
          : "Fuente: Cámara en vivo";
    setStatusPill(sourceStatusEl, label, active);
  }

  async function loadInitialEvents(): Promise<void> {
    try {
      const [evRes, cfgRes, healthRes] = await Promise.all([
        fetch(`${backendUrl}/api/events?limit=50`),
        fetch(`${backendUrl}/api/settings`),
        fetch(`${backendUrl}/api/health`),
      ]);
      if (healthRes.ok) {
        const health: HealthResponse = await healthRes.json();
        const mode: SourceMode = health.source_mode === "youtube" ? "youtube" : "webcam";
        setActiveModeUI(mode);
        updateSourcePill(mode, health.source_title, Boolean(health.camera_running));
      }
      if (cfgRes.ok) {
        const cfg = await cfgRes.json();
        if (fallSlider && fallValEl) {
          fallSlider.value = String(cfg.jev_fall_threshold);
          fallValEl.textContent = Number(cfg.jev_fall_threshold).toFixed(2);
        }
        if (aggSlider && aggValEl) {
          aggSlider.value = String(cfg.jev_aggression_threshold);
          aggValEl.textContent = Number(cfg.jev_aggression_threshold).toFixed(2);
        }
      }
      if (!evRes.ok) return;
      recentEvents = await evRes.json();
      renderRecentList();
      const pending = recentEvents.find((e) => e.status === "pending");
      if (pending) renderActiveEvent(pending);
    } catch {
      // Backend may still be starting
    }
  }

  async function saveThreshold(key: "jev_fall_threshold" | "jev_aggression_threshold", val: number) {
    await fetch(`${backendUrl}/api/settings`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ [key]: val }),
    });
  }

  fallSlider?.addEventListener("input", () => {
    const val = Number(fallSlider.value);
    if (fallValEl) fallValEl.textContent = val.toFixed(2);
    void saveThreshold("jev_fall_threshold", val);
  });

  aggSlider?.addEventListener("input", () => {
    const val = Number(aggSlider.value);
    if (aggValEl) aggValEl.textContent = val.toFixed(2);
    void saveThreshold("jev_aggression_threshold", val);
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
    setStatusPill(sourceStatusEl, "Fuente: Cambiando...", false);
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
        const detail = typeof err.detail === "string" && err.detail ? err.detail : `HTTP ${res.status}`;
        setStatusPill(sourceStatusEl, "Fuente: Error", false);
        setSourceFeedback("error", `No se pudo iniciar la fuente: ${detail}`);
        return;
      }
      const data: { mode: SourceMode; title?: string } = await res.json();
      setActiveModeUI(data.mode);
      updateSourcePill(data.mode, data.title, true);
      setSourceFeedback(
        "success",
        data.mode === "youtube"
          ? `Video de YouTube activo: ${data.title || "Video"}`
          : "Cámara en vivo activa.",
      );
    } catch {
      setStatusPill(sourceStatusEl, "Fuente: Error", false);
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

  async function connectWebRTC(): Promise<void> {
    if (!videoEl) return;
    const pc = new RTCPeerConnection();
    pc.addTransceiver("video", { direction: "recvonly" });

    pc.ontrack = (event) => {
      if (videoEl.srcObject !== event.streams[0]) {
        videoEl.srcObject = event.streams[0];
      }
    };

    pc.onconnectionstatechange = () => {
      const ok = pc.connectionState === "connected";
      setStatusPill(webrtcPill, `WebRTC: ${pc.connectionState}`, ok);
      if (pc.connectionState === "failed" || pc.connectionState === "closed") {
        setTimeout(() => void connectWebRTC(), 3000);
      }
    };

    try {
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      const res = await fetch(`${backendUrl}/api/webrtc/offer`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sdp: offer.sdp, type: offer.type }),
      });
      if (!res.ok) throw new Error("SDP offer failed");
      const answer = await res.json();
      await pc.setRemoteDescription(new RTCSessionDescription(answer));
    } catch {
      setStatusPill(webrtcPill, "WebRTC: Reintentando...", false);
      pc.close();
      setTimeout(() => void connectWebRTC(), 3000);
    }
  }

  function connectEventSocket(): void {
    const wsUrl = backendUrl.replace(/^http/, "ws") + "/ws/events";
    const ws = new WebSocket(wsUrl);
    ws.onopen = () => setStatusPill(wsPill, "Eventos WS: Conectado", true);
    ws.onclose = () => {
      setStatusPill(wsPill, "Eventos WS: Reintentando...", false);
      setTimeout(connectEventSocket, 3000);
    };
    ws.onmessage = (msg) => {
      const data = JSON.parse(msg.data);
      if (data.kind === "telemetry") {
        if (telemetryEl) {
          telemetryEl.textContent = `Scores en vivo — Personas: ${data.persons} · Caída: ${Number(data.fall_score).toFixed(2)} · Agresión: ${Number(data.aggression_score).toFixed(2)}`;
        }
        return;
      }
      const ev: EventRecord = data;
      recentEvents = [ev, ...recentEvents.filter((e) => e.id !== ev.id)].slice(0, 50);
      renderRecentList();
      if (!activeEvent || activeEvent.status !== "pending") {
        renderActiveEvent(ev);
      }
    };
  }

  void loadInitialEvents();
  void connectWebRTC();
  connectEventSocket();
}
