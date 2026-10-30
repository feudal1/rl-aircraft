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
  html, body { height: 100%; }
  body { margin: 0; font: 15px/1.45 "Microsoft YaHei", sans-serif; color: var(--ink); background: var(--paper); display: flex; flex-direction: column; }
  header { display: flex; justify-content: space-between; gap: 16px; align-items: end; padding: 16px 20px 8px; }
  h1 { font-size: 20px; margin: 0 0 4px; font-weight: 650; }
  p { margin: 0; color: var(--muted); }
  .delta { font-variant-numeric: tabular-nums; text-align: right; }
  .delta b { display: block; font-size: 28px; color: var(--accent); }
  main { flex: 1; min-height: 0; display: grid; grid-template-columns: 1fr 300px; gap: 14px; padding: 8px 20px 20px; }
  canvas { width: 100%; height: 100%; background: white; border: 1px solid var(--line); border-radius: 8px; touch-action: none; }
  .views { min-height: 420px; }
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
    <p>网页上的方向键就是操纵。拖动三维画面可以转视角。不接遥控器。</p>
  </div>
  <div class="delta">高度差<b id="delta">—</b></div>
</header>
<main>
  <div class="views">
    <canvas id="view" width="960" height="640"></canvas>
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
      <button id="add-low">加矮柱</button>
      <button id="add-tall">加高柱</button>
    </div>
    <div class="row">
      <button id="add-one">随机加一个</button>
      <button id="add-many" class="primary">随机加一批</button>
    </div>
    <button id="clear-obs">清空障碍物</button>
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
async function obstacles(body) {
  const before = state ? state.obstacles.length : 0;
  const s = await post("/api/obstacles", body);
  const n = s.obstacles.length;
  say(body.op === "clear" ? "障碍物已清空" : (n > before ? "现在有 " + n + " 个障碍" : "附近太挤，没放进去"));
}
document.getElementById("add-low").onclick = () => obstacles({op:"add", kind:"low"});
document.getElementById("add-tall").onclick = () => obstacles({op:"add", kind:"tall"});
document.getElementById("add-one").onclick = () => obstacles({op:"random", count:1});
document.getElementById("add-many").onclick = () => obstacles({op:"random", count:4});
document.getElementById("clear-obs").onclick = () => obstacles({op:"clear"});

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

const view = document.getElementById("view");
let camYaw = 0.85, camPitch = 0.62, camDist = 6.4;
view.addEventListener("pointerdown", (e) => { view.setPointerCapture(e.pointerId); view.dataset.drag = e.clientX + "," + e.clientY; });
view.addEventListener("pointermove", (e) => {
  if (!view.dataset.drag) return;
  const [x, y] = view.dataset.drag.split(",").map(Number);
  camYaw -= (e.clientX - x) * 0.008;
  camPitch = Math.min(1.25, Math.max(0.18, camPitch - (e.clientY - y) * 0.006));
  view.dataset.drag = e.clientX + "," + e.clientY;
});
view.addEventListener("pointerup", () => { delete view.dataset.drag; });
view.addEventListener("wheel", (e) => { e.preventDefault(); camDist = Math.min(12, Math.max(2.4, camDist + Math.sign(e.deltaY) * 0.35)); }, {passive:false});

function fitView() {
  const box = view.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const w = Math.max(640, Math.floor(box.width * ratio));
  const h = Math.max(420, Math.floor(box.height * ratio));
  if (view.width !== w) view.width = w;
  if (view.height !== h) view.height = h;
}
window.addEventListener("resize", fitView);
fitView();

function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function norm(a) { const n = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / n, a[1] / n, a[2] / n]; }
function mulR(R, v) {
  return [
    R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
    R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
    R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
  ];
}
function quatR(q) {
  const w = q[0], x = q[1], y = q[2], z = q[3];
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ];
}
function camera() {
  const cp = Math.cos(camPitch), sp = Math.sin(camPitch);
  const cy = Math.cos(camYaw), sy = Math.sin(camYaw);
  const look = [1.35, 0.05, 0.75];
  const eye = [look[0] + camDist * cp * cy, look[1] + camDist * cp * sy, look[2] + camDist * sp];
  const forward = norm(sub(look, eye));
  const right = norm(cross(forward, [0, 0, 1]));
  const up = cross(right, forward);
  return {eye, forward, right, up, look};
}
function project(w, cam) {
  const fromEye = sub(w, cam.eye);
  const depth = dot(fromEye, cam.forward);
  if (depth < 0.15) return null;
  const f = view.height * 0.72;
  return [view.width / 2 + dot(fromEye, cam.right) / depth * f, view.height / 2 - dot(fromEye, cam.up) / depth * f, depth];
}

function draw() {
  if (!state) return;
  fitView();
  const ctx = view.getContext("2d");
  const cam = camera();
  ctx.clearRect(0, 0, view.width, view.height);
  ctx.fillStyle = "#f7fafc";
  ctx.fillRect(0, 0, view.width, view.height);
  const items = [];
  const line = (a, b, color, width) => {
    const pa = project(a, cam), pb = project(b, cam);
    if (!pa || !pb) return;
    items.push({z: (pa[2] + pb[2]) / 2, draw() {
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
    }});
  };
  for (let x = -1; x <= 4; x++) line([x, -2, 0], [x, 2, 0], "#e3ebf2", 1);
  for (let y = -2; y <= 2; y++) line([-1, y, 0], [4, y, 0], "#e3ebf2", 1);
  state.trace.forEach((q, i) => { if (i) line(state.trace[i - 1], q, "#d4762c", 2); });
  for (const o of state.obstacles) cylinder(items, cam, o);
  marker(items, cam, state.start, "#1f8a4c");
  marker(items, cam, state.goal, "#b8860b");
  const p = state.position;
  line([p[0], p[1], 0], p, "rgba(20,48,68,0.35)", 1);
  const R = quatR(state.quat);
  const arm = 0.078; // 220 mm diagonal motor spacing
  const propRadius = 0.0635; // 5 inch propeller
  const motors = [[arm, arm, 0], [arm, -arm, 0], [-arm, arm, 0], [-arm, -arm, 0]];
  for (const local of motors) {
    const tip = add(p, mulR(R, local));
    line(p, tip, state.crashed ? "#b42318" : "#202b34", 4);
    disc(items, cam, tip, add(tip, mulR(R, [0, 0, 0.01])), 0.011, "#4b5963");
    const ring = Array.from({length: 17}, (_, i) => {
      const a = i / 16 * Math.PI * 2;
      return add(tip, mulR(R, [Math.cos(a) * propRadius, Math.sin(a) * propRadius, 0.008]));
    });
    for (let i = 1; i < ring.length; i++) line(ring[i - 1], ring[i], "rgba(43,61,72,0.58)", 1);
  }
  const center = add(p, mulR(R, [0, 0, 0.025]));
  line(add(center, mulR(R, [-0.045, 0, 0])), add(center, mulR(R, [0.045, 0, 0])), "#66737c", 8);
  line(add(center, mulR(R, [0, -0.045, 0])), add(center, mulR(R, [0, 0.045, 0])), "#66737c", 8);
  const deck = add(p, mulR(R, [-0.025, 0, 0.065]));
  line(add(deck, mulR(R, [-0.025, -0.025, 0])), add(deck, mulR(R, [0.025, -0.025, 0])), "#253943", 5);
  line(add(deck, mulR(R, [-0.025, 0.025, 0])), add(deck, mulR(R, [0.025, 0.025, 0])), "#253943", 5);
  const battery = add(p, mulR(R, [-0.025, 0, 0.105]));
  line(add(battery, mulR(R, [-0.045, -0.025, 0])), add(battery, mulR(R, [0.045, -0.025, 0])), "#d1a44a", 7);
  line(add(battery, mulR(R, [-0.045, 0.025, 0])), add(battery, mulR(R, [0.045, 0.025, 0])), "#d1a44a", 7);
  const cameraCenter = add(p, mulR(R, [0.105, 0, 0.055]));
  for (const y of [-0.018, 0.018]) {
    const lens = add(cameraCenter, mulR(R, [0, y, 0]));
    disc(items, cam, lens, add(lens, mulR(R, [0, 0, 0.01])), 0.009, "#111820");
  }
  const radarOrigin = state.radar_origin;
  const radarMount = add(p, mulR(R, [0.22, 0, 0.035]));
  line(cameraCenter, radarMount, "#0f6e6e", 2);
  disc(items, cam, radarOrigin, add(radarOrigin, mulR(R, [0, 0, 0.01])), 0.045, "#d14c35");
  for (const beam of state.radar) {
    if (Math.abs(beam.elev) > 0.2 && beam.dist > 2.9) continue;
    const end = radarOrigin.map((v, i) => v + beam.dir[i] * beam.dist);
    const near = beam.dist < 1.15;
    line(radarOrigin, end, near ? "rgba(180,60,40,0.85)" : "rgba(15,110,110,0.35)", near ? 2 : 1);
  }
  items.sort((a, b) => b.z - a.z);
  for (const item of items) item.draw();
  ctx.fillStyle = "#5c6b7a";
  ctx.font = (14 * (window.devicePixelRatio || 1)) + "px Microsoft YaHei";
  ctx.fillText("拖动旋转  滚轮缩放  机鼻红点是雷达，青线是扫描束", 16, 28);
  ctx.fillText("起点 " + state.start_z.toFixed(2) + " m    终点 " + state.goal_z.toFixed(2) + " m    障碍 " + state.obstacles.length, 16, view.height - 18);
}
function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function marker(items, cam, q, color) {
  const foot = [q[0], q[1], 0], head = [q[0], q[1], q[2]];
  const pa = project(foot, cam), pb = project(head, cam);
  if (!pa || !pb) return;
  items.push({z: pb[2], draw() {
    const ctx = view.getContext("2d");
    ctxLine(pa, pb, color, 2);
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(pb[0], pb[1], 6, 0, 7); ctx.fill();
  }});
}
function ctxLine(a, b, color, width) {
  const ctx = view.getContext("2d");
  ctx.strokeStyle = color; ctx.lineWidth = width;
  ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
}
function cylinder(items, cam, o) {
  const n = 12;
  const ring = (z) => Array.from({length: n}, (_, i) => {
    const t = i / n * Math.PI * 2;
    return [o.x + Math.cos(t) * o.r, o.y + Math.sin(t) * o.r, z];
  });
  const bottom = ring(o.z0), top = ring(o.z1);
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    const pts = [bottom[i], bottom[j], top[j], top[i]].map((p) => project(p, cam));
    if (pts.some((p) => !p)) continue;
    const z = pts.reduce((s, p) => s + p[2], 0) / 4;
    items.push({z, draw() {
      const ctx = view.getContext("2d");
      ctx.fillStyle = o.z1 < 1.3 ? "rgba(120,144,160,0.55)" : "rgba(70,90,110,0.72)";
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      pts.slice(1).forEach((p) => ctx.lineTo(p[0], p[1]));
      ctx.closePath(); ctx.fill();
    }});
  }
}
function disc(items, cam, center, up, radius, color) {
  const pts = [];
  for (let i = 0; i < 8; i++) {
    const t = i / 8 * Math.PI * 2;
    pts.push(project(add(center, [Math.cos(t) * radius, Math.sin(t) * radius, 0]), cam));
  }
  if (pts.some((p) => !p)) return;
  const z = pts.reduce((s, p) => s + p[2], 0) / pts.length;
  items.push({z, draw() {
    const ctx = view.getContext("2d");
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    pts.slice(1).forEach((p) => ctx.lineTo(p[0], p[1]));
    ctx.closePath(); ctx.fill();
  }});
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
            elif path == "/api/obstacles":
                op = body.get("op")
                if op == "clear":
                    env.clear_obstacles()
                elif op == "add":
                    env.add_obstacle(str(body.get("kind", "random")))
                elif op == "random":
                    env.add_random(int(body.get("count", 4)))
                else:
                    self._send(400, "application/json", b'{"message":"op"}')
                    return
            elif path == "/api/save":
                RECORD.parent.mkdir(exist_ok=True)
                payload = {
                    "start": env.start.tolist(),
                    "goal": env.goal.tolist(),
                    "start_z": float(env.start[2]),
                    "goal_z": float(env.goal[2]),
                    "height_delta": float(env.goal[2] - env.start[2]),
                    "trace": env.trace,
                    "obstacles": env.snapshot()["obstacles"],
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
