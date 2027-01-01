"""Serverless wake-on-demand gate for the SRE Incident Triage Compute Engine VM.

Keeps the portfolio URL always online at $0 idle cost:
- GET /       : Redirects (302) straight to the live dashboard if healthy; otherwise serves a wake-up page.
                Never wakes the VM automatically on GET so bots/crawlers don't incur compute cost.
- GET /status : Returns {vm_status, ready, url} from the Compute Engine API + health probe.
- POST /wake  : Starts the stopped VM via Compute Engine REST API using Cloud Run's service account.
"""

from __future__ import annotations

import os
from typing import Any

import google.auth
import google.auth.transport.requests
import httpx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

PROJECT = os.getenv("GCP_PROJECT", "sre-triad-agent")
ZONE = os.getenv("GCP_ZONE", "asia-south1-b")
INSTANCE = os.getenv("GCP_INSTANCE", "sre-triage")
COMPUTE_BASE = f"https://compute.googleapis.com/compute/v1/projects/{PROJECT}/zones/{ZONE}/instances/{INSTANCE}"

app = FastAPI(title="SRE Triage Wake Gate")

_credentials = None


def _token() -> str:
    global _credentials
    if _credentials is None:
        _credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/compute"])
    _credentials.refresh(google.auth.transport.requests.Request())
    return _credentials.token


def _vm_info() -> tuple[str, str | None]:
    resp = httpx.get(COMPUTE_BASE, headers={"Authorization": f"Bearer {_token()}"}, timeout=10.0)
    resp.raise_for_status()
    data: dict[str, Any] = resp.json()
    status = str(data.get("status", "UNKNOWN"))
    nat_ip = None
    for iface in data.get("networkInterfaces") or []:
        for cfg in iface.get("accessConfigs") or []:
            if cfg.get("natIP"):
                nat_ip = str(cfg["natIP"])
                break
        if nat_ip:
            break
    return status, nat_ip


def _dashboard_url(ip: str | None) -> str | None:
    return f"https://sre-triage.{ip.replace('.', '-')}.sslip.io" if ip else None


def _is_healthy(url: str | None) -> bool:
    if not url:
        return False
    try:
        resp = httpx.get(f"{url}/_stcore/health", timeout=3.0)
        return resp.status_code == 200 and resp.text.strip() == "ok"
    except httpx.HTTPError:
        return False


def _state() -> dict[str, Any]:
    vm_status, nat_ip = _vm_info()
    url = _dashboard_url(nat_ip)
    ready = vm_status == "RUNNING" and _is_healthy(url)
    return {"vm_status": vm_status, "ready": ready, "url": url}


WAKE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SRE Incident Triage — Wake Environment</title>
  <style>
    :root { color-scheme: dark; }
    * { box-sizing: border-box; }
    body {
      margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top, #1b2434 0%, #0d1117 70%); color: #e6edf3; padding: 24px;
    }
    .card {
      width: 100%; max-width: 480px; background: #161b22; border: 1px solid #30363d;
      border-radius: 16px; padding: 32px; box-shadow: 0 20px 50px rgba(0,0,0,0.45);
    }
    h1 { margin: 0 0 8px; font-size: 1.5rem; display: flex; align-items: center; gap: 10px; }
    p { margin: 0 0 20px; color: #9da7b3; line-height: 1.5; font-size: 0.95rem; }
    .status {
      display: flex; align-items: center; gap: 10px; padding: 12px 14px; border-radius: 10px;
      background: #0d1117; border: 1px solid #30363d; margin-bottom: 20px; font-size: 0.9rem;
    }
    .dot { width: 10px; height: 10px; border-radius: 50%; background: #8b949e; flex-shrink: 0; }
    .dot.starting { background: #d29922; animation: pulse 1.2s infinite ease-in-out; }
    .dot.ready { background: #3fb950; }
    .dot.error { background: #f85149; }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }
    button {
      width: 100%; padding: 12px 16px; border: 0; border-radius: 10px; cursor: pointer;
      background: #238636; color: #fff; font-weight: 600; font-size: 0.95rem; transition: background 0.15s;
    }
    button:hover:not(:disabled) { background: #2ea043; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .meta { margin-top: 16px; font-size: 0.8rem; color: #7d8590; line-height: 1.45; }
  </style>
</head>
<body>
  <div class="card">
    <h1><span>🚨</span> SRE Incident Triage</h1>
    <p>Multi-agent incident triage running live on GCP with the OpenTelemetry Demo shop (25+ containers).
       To keep cloud costs near zero, the VM sleeps after 30 minutes of inactivity.</p>
    <div class="status">
      <span id="dot" class="dot"></span>
      <span id="statusText">Checking environment status…</span>
    </div>
    <button id="wakeBtn" disabled>Wake Up Environment (~3 min)</button>
    <div class="meta">
      Powered by a scale-to-zero Cloud Run gate. Once ready, you will be redirected automatically to the dashboard login.
    </div>
  </div>
  <script>
    const dot = document.getElementById("dot");
    const statusText = document.getElementById("statusText");
    const wakeBtn = document.getElementById("wakeBtn");
    let pollTimer = null;

    function setUI(stateClass, text, btnDisabled, btnLabel) {
      dot.className = "dot " + stateClass;
      statusText.textContent = text;
      wakeBtn.disabled = btnDisabled;
      if (btnLabel) wakeBtn.textContent = btnLabel;
    }

    async function checkStatus() {
      try {
        const res = await fetch("/status", { cache: "no-store" });
        const data = await res.json();
        if (data.ready && data.url) {
          setUI("ready", "Environment is live! Redirecting…", true, "Redirecting…");
          window.location.href = data.url;
          return;
        }
        const s = data.vm_status || "UNKNOWN";
        if (s === "TERMINATED" || s === "STOPPED") {
          setUI("", "Asleep (VM stopped to save cost).", false, "Wake Up Environment (~3 min)");
        } else if (s === "STAGING" || s === "PROVISIONING" || s === "RUNNING") {
          setUI("starting", `Starting (${s}) — waiting for dashboard health check…`, true, "Waking up…");
          schedulePoll();
        } else {
          setUI("starting", `VM status: ${s}`, true, "Please wait…");
          schedulePoll();
        }
      } catch (err) {
        setUI("error", "Could not reach status endpoint. Retrying…", false, "Wake Up Environment (~3 min)");
      }
    }

    function schedulePoll() {
      if (pollTimer) clearTimeout(pollTimer);
      pollTimer = setTimeout(checkStatus, 4000);
    }

    wakeBtn.addEventListener("click", async () => {
      setUI("starting", "Sending start signal to GCP VM…", true, "Waking up…");
      try {
        const res = await fetch("/wake", { method: "POST" });
        if (!res.ok) throw new Error("HTTP " + res.status);
        schedulePoll();
      } catch (err) {
        setUI("error", "Failed to start VM. Please try again.", false, "Wake Up Environment (~3 min)");
      }
    });

    checkStatus();
  </script>
</body>
</html>
"""


@app.get("/status")
def status() -> JSONResponse:
    return JSONResponse(_state())


@app.post("/wake")
def wake() -> JSONResponse:
    vm_status, nat_ip = _vm_info()
    started = False
    if vm_status in ("TERMINATED", "STOPPED"):
        resp = httpx.post(
            f"{COMPUTE_BASE}/start",
            headers={"Authorization": f"Bearer {_token()}"},
            timeout=15.0,
        )
        resp.raise_for_status()
        started = True
        vm_status = "STAGING"
    return JSONResponse({"vm_status": vm_status, "started": started, "url": _dashboard_url(nat_ip)})


@app.get("/")
def root():
    info = _state()
    if info["ready"] and info["url"]:
        return RedirectResponse(info["url"], status_code=302)
    return HTMLResponse(WAKE_HTML)
