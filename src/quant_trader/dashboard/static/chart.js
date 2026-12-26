// 只在日圖疊加預測。每次換版本都以該次的基準日截斷行情。
const $ = (id) => document.getElementById(id);
export const num = (n) =>
  n == null ? "—" : n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
export const vol = (n) =>
  n == null
    ? "—"
    : n >= 1e8
      ? (n / 1e8).toFixed(2) + " 億"
      : n >= 1e4
        ? (n / 1e4).toFixed(1) + " 萬"
        : Math.round(n).toLocaleString();
const md = (day) => day.slice(5).replace("-", "/");
const colors = ["#d48a0c", "#386be4", "#9456d9"];
const periods = [5, 20, 60],
  hidden = new Set();
let interval = "d",
  months = 3,
  rows = [],
  targets = [],
  reference = false,
  hover = -1;

function group(raw) {
  if (interval === "d") return raw;
  const out = [];
  for (const bar of raw) {
    const date = new Date(bar.day + "T00:00:00Z");
    date.setUTCDate(date.getUTCDate() - ((date.getUTCDay() + 6) % 7));
    const key = interval === "m" ? bar.day.slice(0, 7) : date.toISOString().slice(0, 10);
    const last = out.at(-1);
    if (key !== last?.key) out.push({ ...bar, key });
    else {
      last.day = bar.day;
      last.high = Math.max(last.high, bar.high);
      last.low = Math.min(last.low, bar.low);
      last.close = bar.close;
      last.volume += bar.volume;
    }
  }
  return out;
}

function average(series, period) {
  let sum = 0;
  return series.map(({ close }, i) => {
    sum += close;
    if (i >= period) sum -= series[i - period].close;
    return i >= period - 1 ? sum / period : null;
  });
}

function draw() {
  const box = $("canvas"),
    w = box.clientWidth,
    h = box.clientHeight;
  if (!w || !h) return;
  const future = interval === "d" ? targets.slice(0, 5) : [];
  const all = group(rows);
  const cutoff = new Date(all.at(-1)?.day || "2000-01-01");
  cutoff.setUTCMonth(cutoff.getUTCMonth() - months);
  const first = months
    ? Math.max(
        0,
        all.findIndex((b) => b.day >= cutoff.toISOString().slice(0, 10)),
      )
    : 0;
  const bars = all.slice(first),
    n = bars.length,
    series = bars.concat(future);
  $("guide").classList.toggle("plain", !future.length);
  $("guide").textContent = future.length
    ? (reference ? "歷史分布" : "預測") + " · 收盤 P10–P90"
    : "只顯示已收盤行情";
  if (!series.length) {
    box.innerHTML = '<div class="empty">尚無可顯示的已收盤日線</div>';
    $("legend").replaceChildren();
    return;
  }
  const ma = periods.map((p) => average(all, p).slice(first));
  $("legend").innerHTML = periods
    .map(
      (p, i) =>
        `<button style="color:${colors[i]}" data-ma="${p}" class="${hidden.has(p) ? "off" : ""}"><b></b>MA${p}　${num(ma[i].at(-1))}</button>`,
    )
    .join("");
  const tight = w < 520,
    left = 4,
    right = w - (tight ? 59 : 76),
    top = 14,
    bottom = h - 25;
  const height = (bottom - top) * 0.75,
    floor = height + top;
  const cw = (right - left) / series.length;
  const x = (i) => left + cw * (i + 0.5);
  const width = Math.max(0.6, Math.min(20, cw * 0.62));
  let min = Math.min(...series.map((b) => Math.min(b.low, b.p10 ?? Infinity)));
  let max = Math.max(...series.map((b) => Math.max(b.high, b.p90 ?? 0)));
  ma.forEach((line, i) => {
    if (hidden.has(periods[i])) return;
    line.forEach((v) => {
      if (v !== null) {
        min = Math.min(min, v);
        max = Math.max(max, v);
      }
    });
  });
  const spread = max - min || max * 0.02;
  const step0 = spread / 5,
    unit = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].find((v) => v * unit >= step0) * unit;
  max += spread * 0.08;
  min -= spread * 0.06;
  const y = (price) => top + ((max - price) / (max - min)) * height;
  const maxVol = Math.max(1, ...bars.map((b) => b.volume));
  const label = (a, b, t, anchor = "start", color = "#73849b") =>
    `<text x="${a}" y="${b}" fill="${color}" text-anchor="${anchor}">${t}</text>`;
  const line = (x1, y1, x2, y2, color = "#e8edf3", dash = "", sw = 1) =>
    `<line x1="${x1}" x2="${x2}" y1="${y1}" y2="${y2}" stroke="${color}" stroke-width="${sw}" stroke-dasharray="${dash}"/>`;
  let svg = `<svg width="${w}" height="${h}" font-size="11" role="img" aria-label="K 線與成交量">`;
  if (future.length) {
    const start = left + cw * n;
    const band = future
      .map((b, i) => [x(n + i), y(b.p90)])
      .concat(future.map((b, i) => [x(n + i), y(b.p10)]).reverse());
    svg +=
      `<rect x="${start}" y="${top}" width="${right - start}" height="${bottom - top}" fill="#f4f7ff"/>
      <polygon points="${band.join(" ")}" fill="#dce7ff"/>` + line(start, top, start, bottom, "#88a7fb", "4 3");
  }
  for (let v = Math.ceil(min / step) * step; v <= max; v += step) {
    svg +=
      line(left, y(v), right, y(v)) + label(w - 2, y(v) + 4, step < 1 ? num(v) : v.toLocaleString("en-US"), "end");
  }
  const tick = Math.max(1, Math.ceil(series.length / Math.floor((right - left) / 76 || 1)));
  for (let i = 0; i < series.length; i += tick) {
    const day = series[i].day,
      text = interval === "m" || series.length > 330 ? day.slice(2, 7).replace("-", "/") : md(day);
    svg += label(Math.max(17, x(i)), h - 5, text, "middle");
  }
  svg += line(left, floor + 8, right, floor + 8) + line(left, bottom, right, bottom);
  bars.forEach((b, i) => {
    const size = (b.volume / maxVol) * (bottom - floor - 22);
    svg += `<rect x="${x(i) - width / 2}" y="${bottom - size}" width="${width}" height="${size}" fill="${b.close >= b.open ? "#f0a0a8" : "#74c6b9"}"/>`;
  });
  if (n)
    svg +=
      label(left, floor + 23, "成交量  " + vol(bars.at(-1).volume)) + label(w - 2, floor + 23, vol(maxVol), "end");
  series.forEach((b, i) => {
    const color = i >= n ? "#3267e5" : b.close >= b.open ? "#df4555" : "#099785";
    const a = x(i),
      lo = y(b.low),
      hi = y(b.high);
    svg += line(a, hi, a, lo, color, "", Math.min(1.5, cw * 0.45));
    svg += `<rect x="${a - width / 2}" y="${y(Math.max(b.open, b.close))}" width="${width}" height="${Math.max(1, Math.abs(y(b.open) - y(b.close)))}" fill="${i >= n ? "#f9fbff" : color}" stroke="${color}" stroke-width="${i >= n ? 1.4 : 0}"/>`;
  });
  ma.forEach((values, i) => {
    if (hidden.has(periods[i])) return;
    const pts = values.map((v, k) => (v === null ? "" : x(k) + "," + y(v))).join(" ");
    svg += `<polyline fill="none" stroke="${colors[i]}" stroke-width="1.45" points="${pts}" stroke-linejoin="round"/>`;
  });
  if (n) {
    const price = bars.at(-1).close,
      cy = y(price);
    svg +=
      line(left, cy, right, cy, "#566985", "3 4", 0.8) +
      `<rect x="${right}" y="${cy - 10}" rx="4" width="${w - right}" height="20" fill="#263e62"/>` +
      label((w + right) / 2, cy + 4, num(price), "middle", "white");
  }
  svg += '<g id="cross"></g></svg><div class="tip" hidden></div>';
  box.innerHTML = svg;
  const tip = box.querySelector(".tip");
  const point = (i) => {
    hover = i;
    const b = series[i];
    tip.hidden = !b;
    $("cross").innerHTML = b
      ? line(x(i), top, x(i), bottom, "#7384a2", "3 2") +
        line(left, y(b.close), right, y(b.close), "#7384a2", "3 2")
      : "";
    if (!b) return;
    const values = [
      ["開盤", num(b.open)],
      ["最高", num(b.high)],
      ["最低", num(b.low)],
      ["收盤", num(b.close)],
    ];
    if (i < n) values.push(["成交量", vol(b.volume)]);
    else values.push(["P10", num(b.p10)], ["P90", num(b.p90)]);
    tip.innerHTML = `<strong>${b.day} ${i < n ? "" : reference ? "歷史分布" : "預測"}</strong><dl>${values.map(([k, v]) => "<dt>" + k + "</dt><dd>" + v + "</dd>").join("")}</dl>`;
    tip.style.top = "6px";
    tip.style.left = Math.max(0, x(i) > w * 0.5 ? x(i) - tip.offsetWidth - 14 : x(i) + 14) + "px";
  };
  box.onpointermove = (event) => point(Math.floor((event.clientX - box.getBoundingClientRect().left - left) / cw));
  box.onpointerdown = box.onpointermove;
  box.onpointerleave = box.onblur = () => point(-1);
  box.onkeydown = (event) => {
    if (["ArrowLeft", "ArrowRight"].includes(event.key)) {
      event.preventDefault();
      point(
        Math.min(series.length - 1, Math.max(0, hover < 0 ? n - 1 : hover + (event.key === "ArrowLeft" ? -1 : 1))),
      );
    }
  };
}

export function chart(bars, outlook, isReference) {
  rows = bars;
  targets = outlook;
  reference = isReference;
  hover = -1;
  draw();
}

function setRange(value) {
  months = value;
  for (const b of $("range").children) b.classList.toggle("active", +b.dataset.value === months);
  draw();
}
$("range").onclick = (e) => {
  if (e.target.dataset.value) setRange(+e.target.dataset.value);
};
$("interval").onclick = (e) => {
  if (!e.target.dataset.value) return;
  interval = e.target.dataset.value;
  for (const b of $("interval").children) b.classList.toggle("active", b.dataset.value === interval);
  setRange({ d: 3, w: 12, m: 0 }[interval]);
};
$("legend").onclick = (e) => {
  const btn = e.target.closest("button");
  if (!btn) return;
  const p = +btn.dataset.ma;
  if (hidden.has(p)) hidden.delete(p);
  else hidden.add(p);
  draw();
};
const plot = document.querySelector(".plot");
$("expand").onclick = () => plot.classList.toggle("full");
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") plot.classList.remove("full");
});
new ResizeObserver(draw).observe($("canvas"));
