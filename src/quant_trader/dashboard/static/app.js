import { chart, num, vol } from "./chart.js";

const $ = (id) => document.getElementById(id);
const icons = {
  chart: "M3 3v18h18M8 6v10m-2-7h4v4H6zM15 3v12m-2-9h4v5h-4zM20 11v6",
  review: "M3 11a9 9 0 1 1 2 7M3 5v6h6m3-4v5l4 2",
  layers: "m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6",
  upload: "M12 15V3m-5 5 5-5 5 5M4 15v5h16v-5",
  right: "m9 6 6 6-6 6",
  refresh: "M21 10a9 9 0 0 0-16-4L3 9m0-6v6h6M3 14a9 9 0 0 0 16 4l2-3m0 6v-6h-6",
  star: "m12 2 3 6 7 1-5 5 1 7-6-3-6 3 1-7-5-5 7-1z",
  copy: "M9 9h12v12H9zM4 15H3V3h12v2",
  expand: "M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6",
};
document.querySelectorAll("[data-icon]").forEach((el) => {
  el.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[el.dataset.icon]}"/></svg>`;
});
const names = {
  "2330.TW": "台積電",
  "2454.TW": "聯發科",
  "2317.TW": "鴻海",
  "8299.TWO": "群聯",
  "0050.TW": "元大台灣50",
  "006208.TW": "富邦台50",
  "2308.TW": "台達電",
  "2382.TW": "廣達",
  "2303.TW": "聯電",
  "3231.TW": "緯創",
  "2881.TW": "富邦金",
  "2882.TW": "國泰金",
  "2603.TW": "長榮",
  "3711.TW": "日月光投控",
  "3017.TW": "奇鋐",
  "6669.TW": "緯穎",
  "6488.TWO": "環球晶",
  "3034.TW": "聯詠",
  "2345.TW": "智邦",
  NVDA: "NVIDIA",
  AAPL: "Apple",
  MSFT: "Microsoft",
  TSLA: "Tesla",
  GOOGL: "Alphabet",
  AMZN: "Amazon",
  SPY: "SPDR S&P 500",
  QQQ: "Invesco QQQ",
  META: "Meta",
  AVGO: "Broadcom",
  AMD: "AMD",
  TSM: "TSMC",
  VOO: "Vanguard S&P 500",
};
const defaults = ["2330.TW", "2454.TW", "8299.TWO", "0050.TW", "NVDA", "AAPL", "TSLA", "SPY"];
const signed = (n) => (n > 0 ? "+" : "");
const pct = (x, s = false) => (x == null ? "—" : (s ? signed(x) : "") + (100 * x).toFixed(s ? 2 : 1) + "%");
const color = (x) => (x > 0 ? "up" : x < 0 ? "down" : "");
const clock = new Intl.DateTimeFormat("sv-SE", {
  timeZone: "Asia/Taipei",
  dateStyle: "short",
  timeStyle: "medium",
});
const time = (iso) => (iso ? clock.format(new Date(iso)) : "—");
const stamp = (r) => r.doc.model + " · " + r.doc.revision.slice(0, 10);
const empty = (msg) => `<div class="empty">${msg}</div>`;
const line = (a, b) => `<div class="line">${a}<div class="spacer"></div>${b}</div>`;
const table = (head, rows) =>
  `<table><thead><tr>${head.map((x) => "<th>" + x + "</th>").join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
const row = (cells, cls = "") => `<tr class="${cls}">${cells.map((x) => "<td>" + x + "</td>").join("")}</tr>`;
const go = (id) => `<button class="action" data-record="${id}">檢視</button>`;
let catalog,
  data,
  request = 0,
  sourceId = 0,
  horizon = 1,
  tab = "forecast",
  busy = false,
  timer;
let pins = defaults;
try {
  const saved = JSON.parse(localStorage.getItem("qt.pins"));
  if (Array.isArray(saved)) pins = saved;
} catch {}
function toast(text) {
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => ($("toast").hidden = true), 4000);
}
function notice(text = "") {
  $("notice").textContent = text;
  $("notice").hidden = !text;
}
async function api(path, body) {
  const res = await fetch(
    "/api/" + path,
    body === undefined
      ? {}
      : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) },
  );
  const result = await res.json();
  if (!res.ok) throw new Error(result.error || "操作失敗");
  return result;
}
function showTab(name) {
  tab = name;
  document.querySelectorAll("[data-tab]").forEach((b) => {
    const active = b.dataset.tab === tab;
    $(b.dataset.tab).hidden = !active;
    b.classList.toggle("active", active);
  });
}
function showPins() {
  $("pinned").replaceChildren();
  for (const s of pins) {
    const b = document.createElement("button");
    b.textContent = s.endsWith(".TW") || s.endsWith(".TWO") ? s.split(".")[0] + " " + (names[s] || "") : s;
    b.classList.toggle("active", s === data?.symbol);
    b.onclick = () => load(s);
    $("pinned").append(b);
  }
  $("star").classList.toggle("active", pins.includes(data?.symbol));
  $("star").setAttribute("aria-pressed", String(pins.includes(data?.symbol)));
}
function showHeader() {
  const { symbol, market, bars } = data;
  const last = bars.at(-1),
    previous = bars.at(-2)?.close;
  const delta = last?.close - previous,
    tw = market === "TW";
  $("ticker").textContent = symbol;
  $("exchange").textContent = tw ? (symbol.endsWith(".TWO") ? "上櫃" : "上市") : "美股";
  $("company").textContent = names[symbol] || symbol.split(".")[0];
  document.title = symbol + " · Quant Trader";
  $("currency").textContent = tw ? "TWD" : "USD";
  $("price").textContent = num(last?.close);
  $("change").textContent = previous
    ? signed(delta) + num(delta) + "  (" + pct(delta / previous, true) + ")"
    : "—";
  $("change").className = color(delta);
  $("stats").innerHTML = [
    ["開盤", num(last?.open)],
    ["最高", num(last?.high)],
    ["最低", num(last?.low)],
    ["成交量", vol(last?.volume)],
  ]
    .map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`)
    .join("");
  $("cutoff").textContent = last ? last.day + " 收盤" : "沒有已收盤日線";
  $("stamp").textContent =
    "Yahoo Finance · " + (data.updated ? "行情更新於 " + time(data.updated) + " 台北時間" : "尚無快取");
  showPins();
}
function showForecast() {
  const { bars, reference, records } = data;
  const record = records.find((r) => r.id === sourceId);
  const doc = record?.doc;
  const last = bars.at(-1);
  const matches = !doc || record.aligned;
  const targets = doc ? doc.targets.map((t, i) => ({ ...t, ...record.outcomes[i] })) : reference;
  const anchor = doc?.close ?? last?.close,
    day = doc?.as_of || last?.day;
  const warnings = [data.warning];
  if (last && last.day < data.expected) warnings.push("行情落後，最近應收盤日為 " + data.expected);
  if (doc && doc.as_of !== last?.day) warnings.push("檢視 " + doc.as_of + " 的預測，上方報價為最新快取。");
  if (!matches) warnings.push("基準價與行情不符或缺少歷史，已分開顯示，僅保留先前核對過的實績。");
  if (record?.excluded) warnings.push("不計分 · " + record.excluded);
  $("warning").textContent = warnings.filter(Boolean).join("　");
  $("warning").hidden = !$("warning").textContent;
  $("source").replaceChildren();
  for (const r of records) {
    $("source").add(new Option(stamp(r) + " · " + time(r.doc.created_at), r.id));
  }
  $("source").add(new Option("歷史分布參考", 0));
  $("source").value = record ? record.id : 0;
  const model = data.models[0];
  $("sourceMeta").textContent = doc
    ? time(doc.created_at) +
      " 台北 · " +
      (record.source === "local" ? "本機推論" : "匯入檔案") +
      " · 基準 " +
      num(doc.close)
    : "僅使用歷史行情。" +
      (data.benchmark
        ? "ETF 只供對照。"
        : model.name + (model.missing.length ? " 尚未載入，可匯入預測檔。" : " 已備妥，可至模型管理執行。"));
  $("sideTitle").textContent = doc ? "模型預測" : "歷史參考";
  $("detailTitle").textContent = doc ? "每日預測與實績" : "歷史分布換算";
  const point = targets.find((t) => t.days === horizon);
  for (const b of $("horizon").children) b.classList.toggle("active", +b.dataset.value === horizon);
  compareVersions(record, point);
  const actual = matches && doc ? bars.filter((b) => b.day <= doc.as_of) : bars;
  chart(actual, matches ? targets : [], !doc);
  if (!point) {
    $("estimate").innerHTML = empty("完整歷史不足 60 組");
    for (const id of ["trends", "levels", "provenance"]) $(id).replaceChildren();
    return;
  }
  const ret = point.close / anchor - 1,
    pos = point.p90 === point.p10 ? 50 : (100 * (point.close - point.p10)) / (point.p90 - point.p10);
  $("estimate").innerHTML = `<small>${point.day}　收盤中位數</small>
    <div class="line"><strong>${num(point.close)}</strong><b class="${color(ret)}">${pct(ret, true)}</b></div>
    <small>收盤 80% 區間</small><div class="band"><span style="left:${pos}%"></span></div>
    <div class="ends"><span>${num(point.p10)}</span><span>${num(point.p90)}</span></div>`;
  $("trends").innerHTML =
    line(doc ? "收盤上漲機率" : "歷史上漲比例", "<small>中線 50%</small>") +
    targets
      .filter((t) => t.up != null)
      .map(
        (t) =>
          `<div class="barRow"><span>${t.days} 日</span><div class="rail"><span style="width:${100 * t.up}%"></span></div><b>${pct(t.up)}</b></div>`,
      )
      .join("") +
    `<div class="note">${doc ? "第 " + horizon + " 日勝過同市場主要股票中位數的機率　" + pct(point.beat) : "取最近 " + point.n + " 組 " + horizon + " 日報酬，不代表模型命中率。"}</div>`;
  const head = [
    "交易日",
    "日期",
    "開盤",
    "最高",
    "最低",
    "收盤中位數",
    "收盤 80% 區間",
    ...(doc ? ["實際收盤", "絕對誤差"] : ["樣本數"]),
  ];
  $("levels").innerHTML = table(
    head,
    targets.map((t) =>
      row(
        [
          "第 " + t.days + " 日",
          t.day,
          num(t.open),
          num(t.high),
          num(t.low),
          "<b>" + num(t.close) + "</b>",
          num(t.p10) + " – " + num(t.p90),
          ...(doc ? [num(t.actual), t.actual ? pct(Math.abs(t.close / t.actual - 1)) : "—"] : [t.n]),
        ],
        t.days === horizon ? "selected" : "",
      ),
    ),
  );
  $("provenance").textContent = doc
    ? "基準 " +
      day +
      " · " +
      doc.model +
      " / " +
      doc.revision +
      "　盤前報價　" +
      (Object.entries(doc.quotes)
        .map(([s, r]) => s + " " + pct(r, true))
        .join("、") || "無") +
      "　還沒走完　" +
      (doc.waiting.join("、") || "無")
    : "以 " +
      day +
      " 收盤為基準，套用歷史同期間漲跌幅的中位數與第 10、90 百分位數。各欄獨立計算，樣本可能重疊。第 20 日僅提供收盤。";
}
function compareVersions(selected, point) {
  const records = selected
    ? data.records.filter(
        ({ doc }) => doc.as_of === selected.doc.as_of && Math.abs(doc.close / selected.doc.close - 1) <= 0.0001,
      )
    : [];
  $("comparison").hidden = records.length < 2;
  if (records.length < 2) return;
  $("compareTitle").textContent = selected.doc.as_of + " 基準日 · 第 " + horizon + " 日版本對照";
  $("compareRows").innerHTML = table(
    ["模型版本", "產生時間", "收盤中位數", "價差", "上漲機率", "機率差", "狀態", "操作"],
    records.map((r) => {
      const t = r.doc.targets.find((x) => x.days === horizon);
      const diff = t.close - point.close,
        delta = (t.up - point.up) * 100;
      const chosen = selected.id === r.id;
      return row(
        [
          r.doc.model + " · " + r.doc.revision,
          time(r.doc.created_at),
          num(t.close),
          chosen ? "—" : signed(diff) + num(diff),
          pct(t.up),
          chosen ? "—" : signed(delta) + delta.toFixed(1) + " 個百分點",
          r.excluded || "已入庫",
          chosen ? "目前選取" : go(r.id),
        ],
        chosen ? "selected" : "",
      );
    }),
  );
}
function showReview() {
  $("rule").textContent =
    "僅計入基準日收盤後、下次開盤前已入庫的預測。同版本同日採最後一筆，待目標日收盤後檢驗。上漲機率大於 50% 判上漲，平盤算未上漲。";
  $("scores").innerHTML = data.scores.length
    ? table(
        ["模型版本", "期間", "樣本數", "方向命中率", "Brier 分數", "收盤平均絕對百分比誤差", "80% 區間涵蓋率"],
        data.scores.map((s) =>
          row([
            s.model + " · " + s.revision,
            s.days + " 日",
            s.n,
            pct(s.hits / s.n),
            (s.brier / s.n).toFixed(4),
            pct(s.error / s.n),
            pct(s.covered / s.n),
          ]),
        ),
      )
    : empty("尚無符合條件且已到期的預測。歷史分布不列入統計。");
  $("ledger").innerHTML = data.records.length
    ? table(
        ["模型版本", "基準日", "產生時間", "平台入庫", "隔日中位數", "實際收盤", "檢驗狀態", "操作"],
        data.records.map((r) =>
          row([
            stamp(r),
            r.doc.as_of,
            time(r.doc.created_at),
            time(r.received),
            num(r.doc.targets[0].close),
            num(r.outcomes[0].actual),
            r.excluded || (r.outcomes[0].actual ? "已驗證隔日" : "等候行情"),
            go(r.id) + `　<button class="action" data-export="${r.id}">匯出</button>`,
          ]),
        ),
      )
    : empty("目前沒有這檔股票的預測檔。可從模型管理執行或匯入。");
}
function showModels() {
  $("readiness").textContent = data.benchmark
    ? "ETF 僅供行情對照。"
    : "讀取 config/forecast.yaml 的模型設定。更新權重後重新執行，舊預測仍保留原始版本。";
  $("runs").innerHTML = table(
    ["模型", "狀態", "操作"],
    data.models.map((m) =>
      row([
        m.name + (m.default ? '　<span class="badge">預設</span>' : ""),
        data.benchmark ? "觀察用" : m.missing.length ? "缺少 " + m.missing.join("、") : "可執行",
        data.benchmark || m.missing.length
          ? "—"
          : `<button class="btn primary" data-run="${m.name}">執行預測</button>`,
      ]),
    ),
  );
  $("command").textContent =
    "python -m quant_trader.forecast.predict " +
    (data.benchmark ? "2330.TW" : data.symbol) +
    " --run " +
    catalog.live +
    " --export reports/outbox";
  const seen = new Set();
  $("versions").replaceChildren();
  for (const r of data.records) {
    const label = r.doc.model + " · " + r.doc.revision;
    if (seen.has(label)) continue;
    seen.add(label);
    const btn = document.createElement("button");
    btn.className = "action";
    btn.dataset.record = r.id;
    btn.textContent = label;
    $("versions").append(btn);
  }
  $("saved").replaceChildren();
  for (const s of data.saved.filter((s) => s !== data.symbol)) {
    const b = document.createElement("button");
    b.className = "btn";
    b.textContent = s;
    b.onclick = () => load(s);
    $("saved").append(b);
  }
  if (!$("saved").childElementCount) $("saved").textContent = "—";
  if (!seen.size) $("versions").innerHTML = '<p class="note">這檔股票尚無預測紀錄。</p>';
}
async function load(symbol, refresh = false, id = null) {
  const token = ++request;
  notice();
  $("workspace").hidden = true;
  $("busy").hidden = false;
  $("busy").textContent = "正在讀取 " + symbol + " 行情與預測紀錄…";
  try {
    const view = await api("view?symbol=" + encodeURIComponent(symbol) + (refresh ? "&refresh=1" : ""));
    if (token !== request) return;
    data = view;
    sourceId = id ?? data.records.find((r) => r.doc.as_of === data.bars.at(-1)?.day)?.id ?? 0;
    $("workspace").hidden = false;
    showHeader();
    showTab(tab);
    showForecast();
    showReview();
    showModels();
    const url = new URL(location.href);
    url.searchParams.set("symbol", symbol);
    history.replaceState({}, "", url);
  } catch (e) {
    if (token === request) notice(e.message);
  } finally {
    if (token === request) $("busy").hidden = true;
  }
}
function selectRecord(id) {
  sourceId = id;
  showTab("forecast");
  showForecast();
  window.scrollTo(0, 0);
}
function exportFile(id) {
  const { doc } = data.records.find((r) => r.id === id);
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(doc)], { type: "application/json" }));
  a.download = doc.symbol + "_" + doc.model + "_" + id + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
async function run(b) {
  if (busy) return;
  busy = true;
  notice();
  const symbol = data.symbol,
    token = request;
  b.disabled = true;
  b.textContent = "推論中…";
  try {
    const result = await api("run", { symbol, run: b.dataset.run });
    if (request === token) {
      showTab("forecast");
      await load(symbol, true, result.id);
    }
    toast(symbol + " 已儲存預測");
  } catch (e) {
    notice(symbol + " · " + e.message);
  } finally {
    busy = false;
    b.disabled = false;
    b.textContent = "執行預測";
  }
}
async function importFiles(files) {
  if (busy || !files.length) return;
  const entries = Array.from(files);
  busy = true;
  notice();
  const errors = [];
  let last,
    added = 0;
  try {
    for (const file of entries) {
      try {
        if (file.size > 65536) throw new Error("超過 64 KB");
        last = await api("import", JSON.parse(await file.text()));
        if (last.inserted) added++;
      } catch (e) {
        errors.push(file.name + " · " + e.message);
      }
    }
    if (last) {
      showTab("forecast");
      await load(last.symbol, false, last.id);
      toast("新增 " + added + " 筆，略過重複 " + (entries.length - added - errors.length) + " 筆");
    }
    if (errors.length) notice(errors.join("　"));
  } finally {
    busy = false;
    $("file").value = "";
  }
}
document.addEventListener("click", (e) => {
  if (!$("finder").contains(e.target)) $("results").hidden = true;
  const b = e.target.closest("button");
  if (!b) return;
  const d = b.dataset;
  if (d.go || d.tab) {
    showTab(d.go || d.tab);
    window.scrollTo(0, 0);
  }
  if (d.record) selectRecord(+d.record);
  if (d.export) exportFile(+d.export);
  if (d.run) run(b);
});
$("star").onclick = () => {
  const s = data.symbol;
  pins = pins.includes(s) ? pins.filter((x) => x !== s) : [s, ...pins];
  try {
    localStorage.setItem("qt.pins", JSON.stringify(pins));
  } catch {}
  showPins();
};
$("source").onchange = (e) => selectRecord(+e.target.value);
$("horizon").onclick = (e) => {
  if (e.target.dataset.value) {
    horizon = +e.target.dataset.value;
    showForecast();
  }
};
$("refresh").onclick = () => load(data.symbol, true, sourceId);
$("upload").onclick = $("drop").onclick = () => $("file").click();
$("file").onchange = (e) => importFiles(e.target.files);
$("drop").ondragover = (e) => {
  e.preventDefault();
  $("drop").classList.add("hover");
};
$("drop").ondragleave = () => $("drop").classList.remove("hover");
$("drop").ondrop = (e) => {
  e.preventDefault();
  $("drop").ondragleave();
  importFiles(e.dataTransfer.files);
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("command").textContent);
    toast("指令已複製");
  } catch {
    toast("請選取上方指令後複製");
  }
};

const finder = $("search"),
  list = $("results");
let active = 0;
function search() {
  if (!catalog) return;
  const q = finder.value.toUpperCase().trim();
  const matches = q
    ? Object.keys(catalog.symbols)
        .filter((s) => s.startsWith(q) || names[s]?.toUpperCase().includes(q))
        .sort((a, b) => Number(b === q) - Number(a === q) || Number(b.startsWith(q)) - Number(a.startsWith(q)))
    : pins;
  list.replaceChildren();
  active = 0;
  for (const s of matches.slice(0, 40)) {
    const b = document.createElement("button"),
      hint = document.createElement("small");
    b.textContent = s;
    hint.textContent = names[s] || catalog.symbols[s];
    b.append(hint);
    b.onclick = () => {
      finder.value = "";
      finder.blur();
      list.hidden = true;
      load(s);
    };
    list.append(b);
  }
  if (!list.children.length) list.textContent = "查無代號，請輸入股票代碼";
  list.firstElementChild?.classList.add("highlight");
  list.hidden = false;
  list.scrollTop = 0;
}
finder.oninput = finder.onfocus = search;
finder.onkeydown = (e) => {
  const buttons = list.children;
  if (e.key === "Escape") {
    list.hidden = true;
    finder.blur();
  }
  if (e.key === "Enter" && !list.hidden) buttons[active]?.click();
  if (!buttons.length || !["ArrowDown", "ArrowUp"].includes(e.key)) return;
  e.preventDefault();
  buttons[active].classList.remove("highlight");
  active = (active + (e.key === "ArrowDown" ? 1 : -1) + buttons.length) % buttons.length;
  buttons[active].classList.add("highlight");
  buttons[active].scrollIntoView({ block: "nearest" });
};
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && document.activeElement !== finder) {
    e.preventDefault();
    finder.focus();
  }
});
try {
  catalog = await api("catalog");
  pins = pins.filter((s) => Object.hasOwn(catalog.symbols, s));
  const symbol = new URL(location.href).searchParams.get("symbol");
  await load(Object.hasOwn(catalog.symbols, symbol) ? symbol : defaults[0]);
} catch (e) {
  notice(e.message);
  $("busy").hidden = true;
}
