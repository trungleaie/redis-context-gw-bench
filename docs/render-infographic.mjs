#!/usr/bin/env node
// Dựng docs/infographic-anim.html thành GIF + MP4 + PNG (khung cuối).
// Cách chạy:  node docs/render-infographic.mjs
// Cần: Node 22+ (có WebSocket sẵn), Google Chrome, ffmpeg. Có thể đặt CHROME=/đường/dẫn/chrome.
//
// Cách làm: mở Chrome headless, điều khiển qua DevTools Protocol, gọi window.renderAt(t) cho từng mốc
// thời gian rồi chụp màn hình. Vì trang tính mọi thứ từ t nên kết quả lặp lại được y hệt.

import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync, copyFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const FPS = 20, W = 1080, H = 1350, SCALE = 2;
const POSTER_S = 1.2;   // mở đầu bằng khung hoàn chỉnh: ảnh xem trước của GIF/video luôn đẹp
const HOLD_S = 3.5;     // giữ khung cuối để người xem kịp đọc
const GIF_W = 1080;
const PORT = 9333;

const tmp = mkdtempSync(join(tmpdir(), "infographic-"));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${join(tmp, "profile")}`,
  "--hide-scrollbars", "--disable-gpu", `--window-size=${W},${H}`, "about:blank"], { stdio: "ignore" });

try {
  // Chờ Chrome mở cổng debug rồi lấy tab đầu tiên
  let target;
  for (let i = 0; i < 100 && !target; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
      target = list.find((x) => x.type === "page");
    } catch { /* chưa sẵn sàng */ }
    if (!target) await sleep(100);
  }
  if (!target) throw new Error("Không kết nối được Chrome headless");

  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  let nextId = 1;
  const pending = new Map(), events = [];
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.id && pending.has(msg.id)) {
      const { res, rej } = pending.get(msg.id);
      pending.delete(msg.id);
      msg.error ? rej(new Error(msg.error.message)) : res(msg.result);
    } else if (msg.method) events.push(msg.method);
  };
  const send = (method, params = {}) => new Promise((res, rej) => {
    const id = nextId++;
    pending.set(id, { res, rej });
    ws.send(JSON.stringify({ id, method, params }));
  });
  const evaluate = async (expression) => {
    const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  };

  await send("Page.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: SCALE, mobile: false });
  await send("Page.navigate", { url: pathToFileURL(join(HERE, "infographic-anim.html")).href + "?still" });
  for (let i = 0; i < 100 && !events.includes("Page.loadEventFired"); i++) await sleep(100);
  await evaluate("document.fonts.ready.then(() => true)");
  const usedFont = await evaluate("document.fonts.check('700 20px \"Be Vietnam Pro\"')");
  if (!usedFont) console.warn("⚠ Không tải được font Be Vietnam Pro (cần mạng); đang dùng font hệ thống.");
  const duration = await evaluate("window.DURATION");

  const shot = async (t, file) => {
    await evaluate(`renderAt(${t})`);
    const { data } = await send("Page.captureScreenshot", { format: "png" });
    writeFileSync(file, Buffer.from(data, "base64"));
  };

  // Danh sách khung: poster (khung cuối) -> hoạt cảnh -> giữ khung cuối
  const finalPng = join(tmp, "final.png");
  await shot(duration, finalPng);
  let n = 0;
  const frame = () => join(tmp, `f_${String(n++).padStart(4, "0")}.png`);
  for (let i = 0; i < Math.round(POSTER_S * FPS); i++) copyFileSync(finalPng, frame());
  const steps = Math.round(duration * FPS);
  for (let i = 0; i <= steps; i++) await shot(i / FPS, frame());
  for (let i = 0; i < Math.round(HOLD_S * FPS); i++) copyFileSync(finalPng, frame());
  console.log(`Đã chụp ${n} khung hình (${(n / FPS).toFixed(1)} giây, ${FPS} fps)`);
  ws.close();

  const ff = (args) => {
    const r = spawnSync("ffmpeg", ["-y", "-loglevel", "error", "-framerate", String(FPS), "-i", join(tmp, "f_%04d.png"), ...args], { stdio: "inherit" });
    if (r.status !== 0) throw new Error("ffmpeg lỗi");
  };
  // GIF: bảng màu chung + chỉ ghi vùng thay đổi giữa các khung, không dither (màu phẳng nên nén rất tốt)
  ff(["-vf", `scale=${GIF_W}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle`,
      "-loop", "0", join(HERE, "infographic-2-cach.gif")]);
  // MP4 cho LinkedIn/Facebook (video nét hơn và nhẹ hơn GIF)
  ff(["-vf", `scale=${W}:${H}:flags=lanczos,fps=30,format=yuv420p`, "-c:v", "libx264", "-crf", "18", "-preset", "slow",
      "-movflags", "+faststart", join(HERE, "infographic-2-cach.mp4")]);
  copyFileSync(finalPng, join(HERE, "infographic-2-cach.png"));
  console.log("Xong: docs/infographic-2-cach.gif, .mp4, .png");
} finally {
  chrome.kill();
  await sleep(300);
  rmSync(tmp, { recursive: true, force: true });
}
