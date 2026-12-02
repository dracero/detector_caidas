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
  const ytInput = document.getElementById("youtube-url") as HTMLInputElement | null;
  const ytBtn = document.getElementById("btn-youtube") as HTMLButtonElement | null;
  const webcamBtn = document.getElementById("btn-webcam") as HTMLButtonElement | null;

  let activeEvent: EventRecord | null = null;
  let recentEvents: EventRecord[] = [];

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

  async function loadInitialEvents(): Promise<void> {
    try {
      const [evRes, cfgRes] = await Promise.all([
        fetch(`${backendUrl}/api/events?limit=50`),
        fetch(`${backendUrl}/api/settings`),
      ]);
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

  async function switchSource(mode: "webcam" | "youtube"): Promise<void> {
    const url = ytInput?.value.trim() || "";
    if (mode === "youtube" && !url) return;
    if (ytBtn) ytBtn.disabled = true;
    if (webcamBtn) webcamBtn.disabled = true;
    if (sourceStatusEl) sourceStatusEl.textContent = "Fuente: Cargando...";
    try {
      const res = await fetch(`${backendUrl}/api/source`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(mode === "youtube" ? { mode, url } : { mode }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Error" }));
        if (sourceStatusEl) sourceStatusEl.textContent = `Fuente: Error (${err.detail || res.status})`;
        return;
      }
      const data = await res.json();
      if (sourceStatusEl) {
        sourceStatusEl.textContent =
          data.mode === "youtube" ? `Fuente: YouTube (${data.title})` : "Fuente: Webcam";
      }
    } finally {
      if (ytBtn) ytBtn.disabled = false;
      if (webcamBtn) webcamBtn.disabled = false;
    }
  }

  ytBtn?.addEventListener("click", () => void switchSource("youtube"));
  webcamBtn?.addEventListener("click", () => void switchSource("webcam"));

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
