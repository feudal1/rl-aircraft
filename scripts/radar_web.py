"""Web sticks for the radar-avoidance teacher. No radio, no gamepad.

Open http://127.0.0.1:8876
Start and goal heights are stored separately.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rl_aircraft.radar_avoid import RadarAvoidEnv

PORT = int(__import__("os").environ.get("RADAR_WEB_PORT", "8876"))
RECORD = ROOT / "runs" / "teach_radar.json"

PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>雷达避让示教</title>
<style>
  :root { color-scheme: light; --ink:#1c2430; --muted:#5c6b7a; --line:#d5dde6; --paper:#f4f7fa; --accent:#0f6e6e; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 15px/1.45 "Microsoft YaHei", sans-serif; color: var(--ink); background: var(--paper); }
  header { display: flex; justify-content: space-between; gap: 16px; align-items: end; padding: 16px 20px 8px; }
  h1 { font-size: 20px; margin: 0 0 4px; font-weight: 650; }
  p { margin: 0; color: var(--muted); }
  .delta { font-variant-numeric: tabular-nums; text-align: right; }
  .delta b { display: block; font-size: 28px; color: var(--accent); }
  main { display: grid; grid-template-columns: 1fr 280px; gap: 14px; padding: 8px 20px 20px; }
  canvas { width: 100%; background: white; border: 1px solid var(--line); border-radius: 8px; }
  .views { display: grid; gap: 10px; }
  .panel { background: white; border: 1px solid var(--line); border-radius: 8px; padding: 12px; display: grid; gap: 10px; align-content: start; }
  .stick { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  button, input { font: inherit; }
  button { border: 1px solid var(--line); background: #fff; border-radius: 6px; padding: 8px 6px; cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); color: white; border-color: var(--accent); }
  button.held { background: #d7efef; }
  label { display: grid; gap: 3px; font-size: 12px; color: var(--muted); }
  input { padding: 6px 8px; border: 1px solid var(--line); border-radius: 6px; color: var(--ink); }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .status { min-height: 2.8em; color: var(--muted); font-size: 13px; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>雷达避让示教</h1>
    <p>网页上的方向键就是操纵。不接遥控器。起点和终点各记各的高度。</p>
  </div>
  <div class="delta">高度差<b id="delta">—</b></div>
</header>
<main>
  <div class="views">
    <canvas id="top" width="760" height="420"></canvas>
    <canvas id="side" width="760" height="240"></canvas>
  </div>
  <section class="panel">
    <div class="stick" id="stick">
      <span></span><button data-v="0,1,0,0">前</button><span></span>
      <button data-v="-1,0,0,0">左</button><button data-v="0,0,0,0">停</button><button data-v="1,0,0,0">右</button>
      <span></span><button data-v="0,-1,0,0">后</button><span></span>
      <button data-v="0,0,1,0">上升</button><button data-v="0,0,-1,0">下降</button><button data-v="0,0,0,1">左转</button>
    </div>
    <div class="row">
      <button id="auto" class="primary">自动飞向终点</button>
      <button id="stopauto">停止自动</button>
    </div>
    <div class="row">
      <button id="mark-start">记当前为起点</button>
      <button id="mark-goal">记当前为终点</button>
    </div>
    <div class="row">
      <label>起点高度 m<input id="sz" type="number" step="0.05" /></label>
      <label>终点高度 m<input id="gz" type="number" step="0.05" /></label>
    </div>
    <div class="row">
      <label>起点 x<input id="sx" type="number" step="0.1" /></label>
      <label>终点 x<input id="gx" type="number" step="0.1" /></label>
    </div>
    <div class="row">
      <label>起点 y<input id="sy" type="number" step="0.1" /></label>
      <label>终点 y<input id="gy" type="number" step="0.1" /></label>
    </div>
    <button id="apply">采用填写的起终点</button>
    <div class="row">
      <button id="to-start">放回起点</button>
      <button id="save" class="primary">保存示教</button>
    </div>
    <div class="status" id="status"></div>
  </section>
</main>
<script>
const stick = {vx:0, vy:0, vz:0, yaw:0};
let state = null;
let auto = false;
const SPEED = 0.9;

function bindHold(btn) {
  const parts = btn.dataset.v.split(",").map(Number);
  const set = (down) => {
    stick.vx = down ? parts[0] * SPEED : 0;
    stick.vy = down ? parts[1] * SPEED : 0;
    stick.vz = down ? parts[2] * SPEED : 0;
    stick.yaw = down ? parts[3] * 0.8 : 0;
    btn.classList.toggle("held", down && btn.dataset.v !== "0,0,0,0");
  };
  btn.addEventListener("pointerdown", (e) => { e.preventDefault(); btn.setPointerCapture(e.pointerId); set(true); });
  btn.addEventListener("pointerup", () => set(false));
  btn.addEventListener("pointercancel", () => set(false));
}
document.querySelectorAll("#stick button").forEach(bindHold);

async function post(url, body) {
  const res = await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body || {})});
  const data = await res.json();
  if (!res.ok) throw new Error(data.message || "请求失败");
  return data;
}
function fillPoints(s) {
  for (const [id, v] of [["sx", s.start[0]], ["sy", s.start[1]], ["sz", s.start[2]], ["gx", s.goal[0]], ["gy", s.goal[1]], ["gz", s.goal[2]]]) {
    const el = document.getElementById(id);
    if (document.activeElement !== el) el.value = v;
  }
}
function say(text) { document.getElementById("status").textContent = text; }

document.getElementById("mark-start").onclick = async () => { const s = await post("/api/mark", {which:"start"}); say("起点已记下，高度 " + s.start_z.toFixed(2) + " m"); };
document.getElementById("mark-goal").onclick = async () => { const s = await post("/api/mark", {which:"goal"}); say("终点已记下，高度 " + s.goal_z.toFixed(2) + " m，高差 " + s.height_delta.toFixed(2) + " m"); };
document.getElementById("apply").onclick = async () => {
  const num = (id) => Number(document.getElementById(id).value);
  const s = await post("/api/points", {start:[num("sx"), num("sy"), num("sz")], goal:[num("gx"), num("gy"), num("gz")]});
  say(Math.abs(s.height_delta) < 0.05 ? "起终点高度几乎相同" : "已采用。高度差 " + s.height_delta.toFixed(2) + " m");
};
document.getElementById("to-start").onclick = async () => { auto = false; await post("/api/reset"); say("已放回起点"); };
document.getElementById("auto").onclick = async () => { auto = true; await post("/api/auto", {on:true}); say("雷达避让飞向终点"); };
document.getElementById("stopauto").onclick = async () => { auto = false; await post("/api/auto", {on:false}); stick.vx = stick.vy = stick.vz = stick.yaw = 0; say("已交回网页方向键"); };
document.getElementById("save").onclick = async () => {
  const s = await post("/api/save");
  say("已保存。起点 " + s.start_z.toFixed(2) + " m，终点 " + s.goal_z.toFixed(2) + " m，高差 " + s.height_delta.toFixed(2) + " m");
};

setInterval(() => { fetch("/api/stick", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(stick)}); }, 80);
setInterval(async () => {
  const res = await fetch("/api/state");
  state = await res.json();
  auto = state.auto;
  fillPoints(state);
  const d = state.height_delta;
  document.getElementById("delta").textContent = (d >= 0 ? "+" : "") + d.toFixed(2) + " m";
  draw();
}, 80);

function mapX(x, w) { return (x + 0.7) / 4.2 * w; }
function mapY(y, h) { return h - (y + 1.7) / 3.4 * h; }
function mapZ(z, h) { return h - (z / 2.5) * h; }

function draw() {
  if (!state) return;
  const top = document.getElementById("top");
  const side = document.getElementById("side");
  const a = top.getContext("2d");
  const b = side.getContext("2d");
  a.clearRect(0, 0, top.width, top.height);
  b.clearRect(0, 0, side.width, side.height);
  a.strokeStyle = "#e6edf3";
  for (let x = 0; x <= 3; x++) { a.beginPath(); a.moveTo(mapX(x, top.width), 0); a.lineTo(mapX(x, top.width), top.height); a.stroke(); }
  for (let y = -1; y <= 1; y++) { a.beginPath(); a.moveTo(0, mapY(y, top.height)); a.lineTo(top.width, mapY(y, top.height)); a.stroke(); }
  b.strokeStyle = "#e6edf3";
  for (let z = 0; z <= 2; z += 0.5) { b.beginPath(); b.moveTo(0, mapZ(z, side.height)); b.lineTo(side.width, mapZ(z, side.height)); b.stroke(); }

  for (const o of state.obstacles) {
    a.fillStyle = "rgba(80,96,112,0.18)";
    a.beginPath();
    a.arc(mapX(o.x, top.width), mapY(o.y, top.height), o.r / 4.2 * top.width, 0, 7);
    a.fill();
    b.fillStyle = "rgba(80,96,112,0.22)";
    const x0 = mapX(o.x - o.r, side.width), x1 = mapX(o.x + o.r, side.width);
    b.fillRect(x0, mapZ(o.z1, side.height), x1 - x0, mapZ(o.z0, side.height) - mapZ(o.z1, side.height));
  }
  const p = state.position;
  a.strokeStyle = "rgba(15,110,110,0.45)";
  for (const beam of state.radar) {
    const ang = state.yaw + beam.bearing;
    const reach = beam.dist;
    a.beginPath();
    a.moveTo(mapX(p[0], top.width), mapY(p[1], top.height));
    a.lineTo(mapX(p[0] + Math.cos(ang) * reach, top.width), mapY(p[1] + Math.sin(ang) * reach, top.height));
    a.stroke();
  }
  if (state.trace.length > 1) {
    a.beginPath(); b.beginPath();
    state.trace.forEach((q, i) => {
      const tx = mapX(q[0], top.width), ty = mapY(q[1], top.height);
      const sx = mapX(q[0], side.width), sz = mapZ(q[2], side.height);
      if (i === 0) { a.moveTo(tx, ty); b.moveTo(sx, sz); } else { a.lineTo(tx, ty); b.lineTo(sx, sz); }
    });
    a.strokeStyle = "#d4762c"; a.stroke();
    b.strokeStyle = "#d4762c"; b.stroke();
  }
  mark(a, state.start, "#1f8a4c", top.width, top.height, true);
  mark(a, state.goal, "#b8860b", top.width, top.height, true);
  mark(b, state.start, "#1f8a4c", side.width, side.height, false);
  mark(b, state.goal, "#b8860b", side.width, side.height, false);
  craft(a, p, state.yaw, top.width, top.height);
  b.fillStyle = state.crashed ? "#b42318" : "#143044";
  b.beginPath();
  b.arc(mapX(p[0], side.width), mapZ(p[2], side.height), 5, 0, 7);
  b.fill();
  a.fillStyle = "#5c6b7a"; a.font = "13px Microsoft YaHei"; a.fillText("俯视  雷达线是测距", 12, 20);
  b.fillText("侧视  横轴 x，纵轴高度", 12, 20);
  b.fillText("起点 " + state.start_z.toFixed(2) + " m    终点 " + state.goal_z.toFixed(2) + " m", 12, side.height - 12);
}
function mark(ctx, q, color, w, h, topView) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(mapX(q[0], w), topView ? mapY(q[1], h) : mapZ(q[2], h), 6, 0, 7);
  ctx.fill();
}
function craft(ctx, p, yaw, w, h) {
  const x = mapX(p[0], w), y = mapY(p[1], h);
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(-yaw);
  ctx.fillStyle = state.crashed ? "#b42318" : "#143044";
  ctx.beginPath();
  ctx.moveTo(11, 0); ctx.lineTo(-8, 6); ctx.lineTo(-8, -6); ctx.closePath();
  ctx.fill();
  ctx.restore();
}
</script>
</body>
</html>
"""


class Session:
    def __init__(self):
        self.env = RadarAvoidEnv()
        self.env.reset_to_start()
        self.stick = np.zeros(4)
        self.auto = False
        self.lock = threading.Lock()
        self.alive = True

    def loop(self):
        while self.alive:
            with self.lock:
                if self.auto and not self.env.crashed:
                    velocity, yaw_rate = self.env.avoidance_velocity()
                else:
                    velocity = np.array([self.stick[0], self.stick[1], self.stick[2]])
                    yaw_rate = float(self.stick[3])
                action = self.env.action_for_velocity(velocity, yaw_rate)
                self.env.step(action)
            time.sleep(self.env.dt)

    def public(self):
        data = self.env.snapshot()
        data["auto"] = self.auto
        return data


SESSION = Session()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            body = PAGE.encode("utf-8")
            self._send(200, "text/html; charset=utf-8", body)
            return
        if path == "/api/state":
            with SESSION.lock:
                payload = SESSION.public()
            self._send(200, "application/json", json.dumps(payload).encode("utf-8"))
            return
        self._send(404, "application/json", b'{"message":"not found"}')

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0") or 0))
            body = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send(400, "application/json", b'{"message":"invalid json"}')
            return
        with SESSION.lock:
            env = SESSION.env
            if path == "/api/stick":
                SESSION.stick[:] = [
                    float(np.clip(float(body.get("vx", 0)), -1.5, 1.5)),
                    float(np.clip(float(body.get("vy", 0)), -1.5, 1.5)),
                    float(np.clip(float(body.get("vz", 0)), -1.5, 1.5)),
                    float(np.clip(float(body.get("yaw", 0)), -1.5, 1.5)),
                ]
            elif path == "/api/auto":
                SESSION.auto = bool(body.get("on"))
                if SESSION.auto:
                    SESSION.stick[:] = 0
            elif path == "/api/mark":
                which = body.get("which")
                if which == "start":
                    env.mark_start()
                elif which == "goal":
                    env.mark_goal()
                else:
                    self._send(400, "application/json", b'{"message":"which"}')
                    return
            elif path == "/api/points":
                start = body.get("start")
                goal = body.get("goal")
                if not _vec(start) or not _vec(goal):
                    self._send(400, "application/json", b'{"message":"start and goal need 3 numbers"}')
                    return
                env.set_points(start, goal)
            elif path == "/api/reset":
                SESSION.auto = False
                SESSION.stick[:] = 0
                env.reset_to_start()
            elif path == "/api/save":
                RECORD.parent.mkdir(exist_ok=True)
                payload = {
                    "start": env.start.tolist(),
                    "goal": env.goal.tolist(),
                    "start_z": float(env.start[2]),
                    "goal_z": float(env.goal[2]),
                    "height_delta": float(env.goal[2] - env.start[2]),
                    "trace": env.trace,
                }
                RECORD.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                payload["path"] = str(RECORD)
            else:
                self._send(404, "application/json", b'{"message":"not found"}')
                return
            payload = SESSION.public()
        self._send(200, "application/json", json.dumps(payload).encode("utf-8"))

    def _send(self, code, content_type, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


def _vec(value):
    return isinstance(value, list) and len(value) == 3 and all(isinstance(v, (int, float)) for v in value)


def main():
    threading.Thread(target=SESSION.loop, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"radar teach http://127.0.0.1:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        SESSION.alive = False
        server.server_close()


if __name__ == "__main__":
    main()
