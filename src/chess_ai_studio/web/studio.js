"use strict";
const $ = id => document.getElementById(id);
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;"
} [c]));
const short = id => id?.slice(0, 8) || "—";
const countLabel = (n, name) => `${fmt(n)} ${name}${n === 1 ? "" : "s"}`;
const fmt = (n, d = 0) => n == null ? "—" : Number(n).toLocaleString(undefined, {
  maximumFractionDigits: d
});
const date = t => new Date(t * 1000).toLocaleString();
const empty = t => `<div class="empty">${esc(t)}</div>`;
const line = (label, value) => `<div class="line"><span class="label">${esc(label)}</span><b>${esc(value)}</b></div>`;
const table = (labels, rows) => rows.length ? `<div class="scroll"><table><thead><tr>${labels.map(l=>`<th>${l}</th>`).join("")}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(cell=>`<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : empty("No records yet");
const pages = {
  home: ["Dashboard", "A live overview of your latest training run.", "M3 3h7v8H3z M14 3h7v5h-7z M3 15h7v6H3z M14 12h7v9h-7z"],
  training: ["Training", "Train both sides from self-play and monitor each update.", "M4 20V9 M10 20V4 M16 20v-6 M22 20V7"],
  play: ["Play AI", "Test a frozen checkpoint on an independent board.", "M5 21h14 M7 18c0-5 5-6 6-10l-6 4-3-3 6-5V2c7 1 10 7 8 16z"],
  evaluation: ["Evaluation", "Measure strength against Stockfish and previous checkpoints.", "M12 2v20 M2 12h20 M20 12a8 8 0 1 1-16 0 8 8 0 0 1 16 0 M15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0"],
  ratings: ["Ratings & analytics", "Compare results within a fixed benchmark protocol.", "M3 3v18h18 M6 16l5-6 4 3 6-8"],
  library: ["Checkpoints & games", "Restore models and replay recorded games.", "M3 5h18v4H3z M5 9v12h14V9 M10 13h4"],
  settings: ["Settings", "Manage local storage, appearance and resources.", "M3 6h7m4 0h7M3 18h12m4 0h2M3 12h2m4 0h12 M10 4h4v4h-4z M5 10h4v4H5z M15 16h4v4h-4z"]
};

function icon(path) {
  return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${path}"/></svg>`
}
const pieces = {
  p: '<path d="M11 37q-1-8 7-13c-5-4-3-11 0-12a5 5 0 1 1 9 0c4 3 4 9 0 12q8 5 7 13z"/>',
  r: '<path d="M9 6h6v5h5V6h5v5h5V6h6v10l-5 4v11l5 4v4H9v-4l5-4V20l-5-4z"/><path d="M10 16h25M14 20h17M14 31h17M10 35h25" fill="none" stroke="VAR"/>',
  n: '<path d="M8 38q1-9 10-14 3-2 2-6l-9 7-6-4 5-9 5-3 1-6 5 4C35 7 39 20 37 38z"/><path d="M15 14h1M9 20h.5M23 10q11 6 10 24M10 34h25" stroke="VAR" fill="none"/>',
  b: '<circle cx="22.5" cy="6" r="3"/><path d="M15 28C5 21 17 13 22.5 8 30 14 39 21 30 28l2 4H13zM10 33q12 2 25 0l4 5q-9 3-16-1-9 4-17 1z"/><path d="M27 14l-6 8M15 27h15M17 24h11" stroke="VAR" fill="none"/>',
  q: '<path d="M7 12l8 9-1-12 6 10 2.5-13L26 19l6-10-2 12 9-9-6 17 2 7q-12 5-25 0l2-7z"/><g stroke="VAR" fill="none"><path d="M12 28q10-4 21 0M12 32q10-4 21 0M11 36q11-4 23 0"/></g>' + [
    [6, 11],
    [14, 8],
    [22.5, 5],
    [32, 8],
    [39, 11]
  ].map(([x, y]) => `<circle cx="${x}" cy="${y}" r="2.6"/>`).join(""),
  k: '<path d="M22.5 3v9M18 7h9" stroke-width="2.8"/><path d="M22.5 10q-8 6-4 11C7 8-2 22 12 30l-1 7q11 4 23 0l-1-7C47 22 37 8 27 21q3-6-4.5-11z"/><path d="M12 29q11-5 21 0M12 33q11-5 21 0M12 37q11-5 21 0M22.5 14v11" fill="none" stroke="VAR"/>'
};

function piece(ch) {
  if (!ch) return "";
  const white = ch === ch.toUpperCase();
  return `<svg aria-hidden="true" viewBox="0 0 45 45" stroke="#1b2626" fill="${white?"#fffdf3":"#202928"}" stroke-width="1.9" stroke-linejoin="round" stroke-linecap="round">${pieces[ch.toLowerCase()].replaceAll("VAR",white?"#202928":"#f1f3eb")}</svg>`
}
$("mark").innerHTML = piece("n");
$("nav").innerHTML = Object.entries(pages).filter(([id]) => id !== "settings").map(([id, [label, , path]]) => `<button data-page="${id}">${icon(path)}${id==="library"?"Checkpoints":label}</button>`).join("");
$("settingsNav").innerHTML = icon(pages.settings[2]) + "Settings";
let state, info, historyData, page = "home",
  selected = "",
  archiveOffset = 0,
  review, reviewKey, timer, refreshKey = "",
  lastJob = "",
  probeInfo = null;
const initial = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";

function board(id, fen, play = null) {
  const layout = (fen || initial).split(" ")[0].replaceAll("/", "").replace(/\d/g, n => " ".repeat(+n));
  const flip = play && !play.white;
  const hash = [fen, flip, play?.last, selected, play?.legal.length].join();
  if ($(id).dataset.hash === hash) return;
  $(id).dataset.hash = hash;
  let html = "";
  for (let n = 0; n < 64; n++) {
    const k = flip ? 63 - n : n;
    const ch = layout[k].trim(),
      file = "abcdefgh" [k % 8],
      rank = 8 - Math.floor(k / 8),
      sq = file + rank;
    const tag = play ? "button" : "div";
    const name = ch ? (ch === ch.toUpperCase() ? "White " : "Black ") + ({
      p: "pawn",
      n: "knight",
      b: "bishop",
      q: "queen",
      k: "king",
      r: "rook"
    })[ch.toLowerCase()] : "empty";
    const target = play && selected && play.legal.some(m => m.startsWith(selected + sq));
    const cls = [(n + Math.floor(n / 8)) % 2 ? "dark" : "", ch ? "has" : "", target ? "legal" : "", play?.last.includes(sq) ? "last" : "", play && selected === sq ? "selected" : ""].join(" ");
    html += `<${tag} class="square ${cls}" data-square="${sq}" aria-label="${sq} ${name}${target?", legal destination":""}">${piece(ch)}${n%8===0?`<em>${rank}</em>`:""}${n>=56?`<em class="file">${file}</em>`:""}</${tag}>`;
  }
  const focused = $(id).contains(document.activeElement) ? document.activeElement.dataset.square : null;
  $(id).innerHTML = html;
  if (focused) $(id).querySelector(`[data-square="${focused}"]`)?.focus({
    preventScroll: true
  });
}

function toast(text, fail = false) {
  clearTimeout(timer);
  $("toast").textContent = text;
  $("toast").className = fail ? "bad" : "good";
  $("toast").hidden = false;
  timer = setTimeout(() => $("toast").hidden = true, 5500);
}
async function rpc(action, options = {}) {
  const response = await window.pywebview.api.request({
    action,
    ...options
  });
  if (!response?.ok) throw new Error(response?.error || "Service unavailable");
  return response.data;
}

function handle(error) {
  toast(error.message || String(error), true)
}
window.addEventListener("unhandledrejection", e => {
  handle(e.reason);
  e.preventDefault()
});
window.addEventListener("error", e => handle(e.error || e.message));

function chart(id, rows, series, axis = "games", band = false) {
  const el = $(id);
  if (!rows.length) {
    el.innerHTML = empty(band ? "Complete a rated benchmark to plot estimates." : "Run an experiment to see measured data.");
    return
  }
  const values = rows.flatMap(r => [...series.map(([k]) => r[k]), ...(band ? [r.low, r.high] : [])]).filter(Number.isFinite);
  if (!values.length) {
    el.innerHTML = empty("No finite estimate yet. See the result table below.");
    return
  }
  const w = Math.max(340, el.clientWidth || 500),
    h = 205,
    pad = 51,
    end = w - 26;
  const xvals = rows.map(r => r[axis]),
    minX = Math.min(...xvals),
    maxX = Math.max(...xvals);
  const min = Math.min(...values),
    max = Math.max(...values),
    margin = Math.max((max - min) * .09, band ? 10 : .05);
  const lo = band ? min - margin : Math.max(0, min - margin),
    hi = max + margin;
  const x = r => minX === maxX ? (pad + end) / 2 : pad + (end - pad) * (r[axis] - minX) / (maxX - minX);
  const y = v => h - 32 - (h - 48) * (v - lo) / (hi - lo);
  let svg = "";
  for (let i = 0; i < 5; i++) {
    const v = lo + (hi - lo) * i / 4;
    svg += `<path d="M${pad} ${y(v)}H${end}" stroke="var(--line)"/><text x="${pad-9}" text-anchor="end" y="${y(v)+4}">${fmt(v,band?0:2)}</text>`;
  }
  for (const i of new Set([0, rows.length - 1])) {
    const row = rows[i],
      label = axis === "created" ? new Date(row.created * 1000).toLocaleTimeString() : fmt(row.games);
    svg += `<text x="${x(row)}" text-anchor="${rows.length===1?"middle":i?"end":"start"}" y="${h-7}">${esc(label)}</text>`;
  }
  if (band) rows.forEach((r, i) => {
    const prior = rows[i - 1];
    if (r.low != null && r.high != null) {
      svg += `<path d="M${x(r)} ${y(r.low)}V${y(r.high)}" stroke="var(--accent)" opacity=".6"/>`;
      if (prior?.low != null && prior.high != null) svg += `<polygon points="${x(prior)},${y(prior.low)} ${x(prior)},${y(prior.high)} ${x(r)},${y(r.high)} ${x(r)},${y(r.low)}" fill="var(--accent)" opacity=".17"/>`;
    } else if (r.low != null || r.high != null) svg += `<text x="${x(r)}" y="${y(r.low??r.high)}" text-anchor="middle">${r.low!=null?"↑":"↓"}</text>`;
  });
  for (const [key, label, color] of series) {
    let d = "",
      pen = false,
      dots = "";
    for (const r of rows) {
      if (!Number.isFinite(r[key])) {
        pen = false;
        continue
      }
      d += (pen ? "L" : "M") + x(r) + " " + y(r[key]);
      pen = true;
      dots += `<circle cx="${x(r)}" cy="${y(r[key])}" r="${rows.length<50?3.5:1.6}" fill="var(--${color})"><title>${label} ${fmt(r[key],3)} · ${r.games} games · ${date(r.created)}</title></circle>`;
    }
    svg += `<path d="${d}" fill="none" stroke="var(--${color})" stroke-width="2" stroke-linejoin="round"/>` + dots;
  }
  el.innerHTML = `<div class="legend">${series.map(([,label,color])=>`<span><i style="background:var(--${color})"></i>${label}</span>`).join("")}<span>by ${axis==="games"?"self-play games":"time"}</span></div><svg class="chart" role="img" aria-label="${esc(series.map(s=>s[1]).join(", "))} chart" viewBox="0 0 ${w} ${h}">${svg}</svg>`;
}
const losses = [
  ["policy", "Policy", "accent"],
  ["value", "Value", "blue"]
];
const labels = {
  cpuct: "PUCT constant",
  lr: "Learning rate",
  games: "Games",
  alpha: "Dirichlet α",
  noise: "Root noise",
  batch: "Batch size",
  warm_plies: "Warm plies",
  decay: "Weight decay",
  clip: "Gradient clip",
  simulations: "Simulations / move",
  mate_guard: "Mate guard",
  repetition_penalty: "Repetition penalty",
  tactical_fraction: "Tactical fraction",
  partner_factor: "Partner factor",
  auto_tune: "Auto tune",
  updates: "Updates per trigger",
  save_every: "Save every (games)",
  benchmark_every: "Benchmark every",
  capacity: "Replay positions",
  limit: "Limit type",
  budget: "Budget (time in s)",
  levels: "Elo settings",
  champion: "Compare champion",
  random_baseline: "Random baseline",
  adaptive: "Adaptive extra",
  glicko: "Glicko-2",
  k: "Elo K"
};

function form(id, config) {
  const choices = {
    device: ["cpu", "cuda"],
    limit: ["nodes", "depth", "time"],
    optimizer: ["AdamW", "SGD"]
  };
  $(id).innerHTML = Object.entries(config).filter(([k]) => k !== "supervised_pretraining").map(([k, v]) => {
    let field;
    if (choices[k]) field = `<select name="${k}">${choices[k].map(o=>`<option value="${o}" ${v===o?"selected":""}>${o}</option>`).join("")}</select>`;
    else if (typeof v === "boolean") field = `<input type="checkbox" name="${k}" ${v?"checked":""}>`;
    else field = `<input name="${k}" type="${k==="levels"?"text":"number"}" step="any" value="${esc(v)}">`;
    return `<label>${labels[k]||k[0].toUpperCase()+k.slice(1).replaceAll("_"," ")}${field}</label>`;
  }).join("");
}

function fields(id) {
  return Object.fromEntries([...$(id).querySelectorAll("[name]")].map(e => {
    if (e.type === "number" && !e.value) throw new Error("Missing " + e.name);
    return [e.name, e.type === "checkbox" ? e.checked : e.name === "levels" ? e.value.split(",").filter(x => x.trim()).map(Number) : e.type === "number" ? Number(e.value) : e.value]
  }));
}

function options(id, values, first = "") {
  const old = $(id).value;
  $(id).innerHTML = (first ? `<option value="">${first}</option>` : "") + values.map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`).join("");
  if (values.some(([k]) => k === old)) $(id).value = old;
}

function gameTable(rows) {
  return table(["Source", "Result", "Plies", "Termination", "Played", ""], rows.map(r => [esc(r.source), esc(r.result), r.plies, esc(r.reason.replaceAll("_", " ").toLowerCase()), date(r.created), `<button data-game="${r.id}">Replay</button>`]))
}

function intervalText(r) {
  if (r.low == null && r.high == null) return "Unbounded";
  if (r.low == null) return "≤ " + fmt(r.high);
  if (r.high == null) return "≥ " + fmt(r.low);
  return fmt(r.low) + " – " + fmt(r.high);
}

function showStats() {
  const s = state,
    c = s.latest,
    config = c ? JSON.parse(c.config) : info.profiles.smoke,
    m = s.metrics.at(-1),
    r = s.ratings[0],
    t = s.totals;
  const remaining = config.benchmark_every - (c?.games || 0) % config.benchmark_every;
  const rating = r?.elo != null ? fmt(r.elo) : r?.high != null ? "≤ " + fmt(r.high) : r?.low != null ? "≥ " + fmt(r.low) : "—";
  const cards = [
    ["Self-play games", fmt(c?.games || 0), `${fmt(t.wins||0)} W · ${fmt(t.draws||0)} D · ${fmt(t.losses||0)} L`],
    ["Next benchmark", fmt(remaining), "games remaining"],
    ["Training steps", fmt(c?.step || 0), m ? fmt(m.speed, 1) + " positions / s" : "Awaiting first update"],
    ["Internal Elo", rating, r ? (r.elo == null ? `95% bound · ${r.wins+r.draws+r.losses} games` : `95% interval · ${intervalText(r)}`) : "No measurements"]
  ];
  $("metrics").innerHTML = cards.map(([a, b, d]) => `<article class="metric"><div class="label">${a}</div><b>${b}</b><small>${d}</small></article>`).join("");
  const live = s.job.latest.position;
  board("liveBoard", live?.fen);
  $("ply").textContent = live ? `Game ${live.game} · Ply ${live.ply}` : "Start position";
  $("liveCaption").textContent = live ? "Last self-play sample" : "Standard chess";
  chart("homeChart", s.metrics, losses);
  $("throughput").innerHTML = `<small>Policy ${fmt(m?.policy,3)}</small><small>Value ${fmt(m?.value,3)}</small>`;
  $("run").textContent = short(c?.run);
  $("overview").innerHTML = line("Current checkpoint", short(c?.id)) + line("Champion", short(s.best[0]?.id)) + line("Average length", fmt(t.average, 1) + " plies") + line("Device", config.device.toUpperCase());
  $("recent").innerHTML = gameTable(s.recent);
}

function showPlay() {
  const p = state.play;
  board("playBoard", p.fen, p);
  $("side").textContent = p.key ? (p.white ? "Playing White" : "Playing Black") : "Select a checkpoint";
  $("turn").textContent = p.result || (p.thinking ? "Model thinking…" : p.key ? "Your move" : "Chess board");
  $("notation").textContent = p.moves || "No moves yet";
  $("fen").textContent = p.fen;
  $("playModel").textContent = p.key ? `Current model · ${short(p.key)}` : state.latest ? "Choose your color and start a new game." : "Train a model to begin.";
  $("undo").disabled = !p.moves;
}

function analytics() {
  const h = historyData,
    axis = $("axis").value,
    run = $("filterRun").value;
  const subset = h.ratings.filter(r => r.run === run && r.protocol === $("protocol").value && (!$("filterKey").value || r.checkpoint === $("filterKey").value) && (!$("filterOpponent").value || $("filterOpponent").value in JSON.parse(r.details).opponents)).sort((a, b) => a[axis] - b[axis]);
  const rows = subset.map(r => {
    const details = JSON.parse(r.details);
    const rec = details.opponents[$("filterOpponent").value];
    return rec ? {
      ...r,
      wins: rec[0],
      draws: rec[1],
      losses: rec[2]
    } : r;
  });
  chart("eloChart", subset, [
    ["elo", "Pool estimate", "accent"]
  ], axis, true);
  chart("lossChart", h.metrics.filter(r => r.run === run), losses, axis);
  chart("wdlChart", rows, [
    ["wins", "Wins", "accent"],
    ["draws", "Draws", "blue"],
    ["losses", "Losses", "red"]
  ], axis);
  $("ratingsTable").innerHTML = table(["Games", "Checkpoint", "Pool Elo", "95% interval", "Δ", "Pool score", "Pool W / D / L", "N", "Date"], subset.map(r => [
    r.games, short(r.checkpoint), fmt(r.elo), intervalText(r), fmt(r.delta), fmt(r.score * 100, 1) + "%", `${r.wins} / ${r.draws} / ${r.losses}`, r.wins + r.draws + r.losses, date(r.created)
  ]));
}

function filters() {
  const eligible = historyData.ratings.filter(r => r.run === $("filterRun").value);
  options("protocol", [...new Set(eligible.map(r => r.protocol))].map(k => [k, k]));
  const matches = eligible.filter(r => r.protocol === $("protocol").value);
  options("filterKey", [...new Set(matches.map(r => r.checkpoint))].map(k => [k, short(k)]), "All checkpoints");
  options("filterOpponent", [...new Set(matches.flatMap(r => Object.keys(JSON.parse(r.details).opponents)))].map(k => [k, k]), "All settings (W/D/L)");
  analytics();
}
async function archive() {
  const data = await rpc("games", {
    offset: archiveOffset
  });
  $("prev").disabled = !archiveOffset;
  $("next").disabled = data.rows.length < 50;
  $("archive").innerHTML = gameTable(data.rows);
}
async function historyView() {
  const h = historyData = await rpc("history");
  const keys = h.checkpoints.map(c => [c.id, `${c.champion?"★ ":""}${short(c.id)} · ${c.games} ${c.games===1?"game":"games"}`]);
  options("playKey", keys);
  options("candidate", keys);
  options("against", keys, "Stockfish");
  options("filterRun", [...new Set(h.checkpoints.map(c => c.run))].map(k => [k, short(k)]));
  if (page === "ratings") filters();
  if (page === "library") {
    $("checkpoints").innerHTML = table(["Checkpoint", "Role", "Run", "Games", "Step", "Saved", ""], h.checkpoints.map(c => [
      short(c.id), c.champion ? "★ Champion" : c.pinned ? "Candidate" : "Recovery", short(c.run), c.games, c.step, date(c.created),
      `<button data-play="${c.id}">Play</button> <button data-restore="${c.id}">Restore & train</button>`
    ]));
    await archive();
  }
  if (page === "evaluation") {
    $("jobs").innerHTML = h.jobs.map(j => {
      const entries = h.matches.filter(m => m.job === j.id);
      const rating = h.ratings.find(r => r.job === j.id);
      return `<details><summary>${date(j.created)} · ${short(j.checkpoint)} · ${esc(j.kind)} · ${esc(j.status)} ${esc(j.protocol||"")}</summary>
     <p>${esc(j.error||"")}</p>${j.status!=="done"?`<button data-retry="${j.id}">Retry outstanding games</button>`:""}
     ${table(["Group","Opponent","N","Wins","Draws","Losses"],entries.map(m=>[esc(m.source),esc(m.opponent),m.n,m.wins,m.draws,m.losses]))}
     <pre>${esc(JSON.stringify({request:JSON.parse(j.request),protocol:JSON.parse(j.spec),statistics:rating?JSON.parse(rating.details):null},null,2))}</pre></details>`;
    }).join("") || empty("No benchmarks yet");
  }
}

let tuning = null;
function configureTraining(preview = null) {
  tuning = preview;
  for (const id of ["start", "continue", "profileLabel", "improve"]) $(id).hidden = !!preview;
  for (const id of ["applyTune", "cancelTune", "recipeLabel"]) $(id).hidden = !preview;
  if (preview) {
    $("configTitle").textContent = `Continue · ${short(preview.key)} · ${countLabel(preview.games, "game")}`;
    $("configNote").textContent = "Games are additional. Your weights, optimizer state and replay window carry over. Check the device before starting.";
    form("trainForm", preview[$("recipe").value]);
    for (const key of ["blocks", "channels", "optimizer", "seed"])
      $("trainForm").querySelector(`[name=${key}]`).disabled = true;
  } else {
    $("configTitle").textContent = "Experiment configuration";
    $("configNote").textContent = "Start new run uses this form and random weights. Continue latest uses the saved settings. Choose Improve latest to review and edit a continuation.";
    const config = {...info.profiles[$("profile").value]};
    if (info.training_page && info.cuda) {
      config.device = "cuda";
      if ($("profile").value === "improved") config.workers = 4;
    }
    form("trainForm", config);
  }
  $("trainForm").querySelector('[name="device"] option[value="cuda"]').disabled = !info.cuda;
  updateDeviceControls();
}

function updateDeviceControls() {
  const savedCuda = state.latest && JSON.parse(state.latest.config).device === "cuda";
  const needsCuda = $("trainForm").querySelector('[name="device"]').value === "cuda";
  $("openCuda").hidden = !info.cuda_launcher || !!info.cuda;
  $("openCuda").disabled = state.job.active;
  $("runtimeName").textContent = info.cuda ? `CUDA ready · ${info.cuda}` : info.cuda_build ? "CUDA device unavailable" : "CPU window";
  $("runtimeHelp").textContent = info.cuda
    ? "Choose cuda under Device for GPU training. Play and evaluation run on CPU."
    : info.cuda_launcher
      ? "Open the separate CUDA window to train on your GPU. It uses this workspace and saved checkpoints. Unsaved edits stay here."
      : info.cuda_build ? "PyTorch cannot see an NVIDIA GPU. Check the driver or select CPU."
      : "This installation uses CPU PyTorch. Install the separate CUDA environment for GPU training.";
  if (!info.cuda && (needsCuda || savedCuda))
    $("runtimeHelp").textContent += " The latest checkpoint uses CUDA. To continue here, use Improve latest and select CPU.";
  $("start").disabled = state.job.active || (!info.cuda && needsCuda);
  $("continue").disabled = state.job.active || !state.latest || (!info.cuda && savedCuda);
  $("applyTune").disabled = state.job.active || !tuning || state.latest?.id !== tuning.key || (!info.cuda && needsCuda);
}

function controls() {
  const job = state.job;
  const buttons = job.active ? `<button data-control="${job.status==="paused"?"resume":"pause"}">${job.status==="paused"?"Resume":"Pause"}</button><button data-control="stop">Stop</button>` : "";
  for (const k of ["trainControls", "evalControls"])
    if ($(k).dataset.status !== job.status) {
      $(k).dataset.status = job.status;
      $(k).innerHTML = buttons;
    }
  for (const k of ["choose", "probe", "evaluate", "saveProtocol", "saveSettings", "storage"]) $(k).disabled = job.active;
  if (!state.latest) {
    $("evaluate").disabled = true;
    $("new").disabled = true
  } else $("new").disabled = false;
  $("improve").disabled = job.active || !state.latest;
  updateDeviceControls();
  if (tuning && state.latest?.id !== tuning.key)
    $("configNote").textContent = "The checkpoint changed. Cancel edits and choose Improve latest again.";
  const evalState = job.latest.evaluation;
  $("evalProgress").innerHTML = evalState ? `<p>${esc(evalState.source)} · ${evalState.completed} of ${evalState.total} games</p><progress value="${evalState.completed}" max="${evalState.total}"></progress>` : "";
  if (job.kind === "probe" && job.latest.finished) probeInfo = job.latest.finished;
  if (probeInfo && $("discovery").dataset.source !== probeInfo.sha256) {
    $("discovery").dataset.source = probeInfo.sha256;
    $("discovery").innerHTML = `<div class="good">${esc(probeInfo.name)} · ${esc(probeInfo.range?.join(" – ")||"No Elo settings")}</div><details><summary>UCI options</summary><pre>${esc(JSON.stringify(probeInfo.options,null,2))}</pre></details>`;
  }
  if (page === "training") {
    const m = state.metrics.at(-1),
      pos = job.latest.position;
    $("trainProgress").innerHTML = `<div class="between"><span>${countLabel(state.latest?.games||0,"completed game")} · ${countLabel(state.latest?.step||0,"update")}</span><span>${fmt(m?.speed,1)} positions / s</span></div><p>${pos && job.active ? `Game ${pos.game} · Ply ${pos.ply} · `:""}Last batch ${fmt(m?.seconds,2)} s · Policy ${fmt(m?.policy,4)} · Value ${fmt(m?.value,4)}</p>`;
    const plan = job.latest.plan;
    if (plan && state.latest?.run === plan.run) {
      const completed = Math.min(plan.count, state.latest.games - plan.start);
      $("trainProgress").innerHTML += `<small>Session · ${fmt(completed)} of ${fmt(plan.count)} games</small><progress value="${completed}" max="${plan.count}"></progress>`;
    }
    const schedule = job.latest.schedule;
    if (schedule && plan?.run === state.latest?.run) {
      const e = schedule.evidence, group = job.latest.checkpoint;
      const measured = e.games ? `Previous ${e.games} games · ${fmt(e.length,1)} plies on average · ${fmt(e.repetition * 100,1)}% repetitions<br>` : "";
      const batch = group?.inference_batch ? ` · ${fmt(group.inference_batch,2)} positions / inference batch` : "";
      $("trainProgress").innerHTML += `<div class="trainingPlan"><strong>${esc(schedule.device.toUpperCase())} · ${countLabel(schedule.workers, "worker")}</strong>${batch}<br>${measured}${countLabel(schedule.updates, "update")} per trigger · ${schedule.warm_plies} warm plies · ${fmt(schedule.repetition_penalty,2)} repetition penalty · ${schedule.partner_factor}× partner search${group ? `<br>Last group · ${countLabel(group.tactics ?? 0, "tactical position")}` : ""}</div>`;
    }
    chart("trainingChart", state.metrics, losses);
    $("log").textContent = job.events.slice().reverse().map(e => `${date(e.time)}  ${e.event}  ${e.data.message||JSON.stringify(e.data)}`).join("\n") || "No activity yet.";
  }
}

function render() {
  const job = state.job;
  $("status").textContent = job.active ? `${job.kind} · ${job.status}` : job.status === "failed" ? "Failed" : "Idle";
  $("status").className = job.active ? "live" : "";
  $("cpu").textContent = fmt(state.cpu) + "%";
  $("load").value = state.cpu;
  const pending = state.jobs.filter(j => j.status === "pending");
  const warning = job.latest.failed?.message || (pending.length ? `${pending.length} pending benchmark(s). ${pending[0].error||"Review Evaluation to retry."}` : "");
  $("alert").hidden = !warning;
  $("alert").textContent = warning;
  if (job.status !== lastJob && job.status === "finished") toast("Job completed");
  lastJob = job.status;
  controls();
  if (page === "home") showStats();
  if (page === "play") showPlay();
  const key = [state.latest?.id, job.status, state.jobs[0]?.id, state.jobs[0]?.status].join("/");
  if (key !== refreshKey) {
    refreshKey = key;
    if (["evaluation", "ratings", "play", "library"].includes(page)) historyView()
  }
}
async function navigate(id) {
  page = id;
  document.querySelectorAll("main section").forEach(s => s.hidden = s.id !== page);
  document.querySelectorAll("aside button").forEach(b => b.classList.toggle("active", b.dataset.page === id));
  $("title").textContent = pages[id][0];
  $("subtitle").textContent = pages[id][1];
  render();
  window.scrollTo(0, 0);
  if (["play", "evaluation", "ratings", "library"].includes(id)) await historyView();
}
async function init() {
  info = state = await rpc("init");
  $("discovery").replaceChildren();
  delete $("discovery").dataset.source;
  document.documentElement.classList.toggle("light", info.settings.theme === "light");
  $("gpu").textContent = info.cuda ? `CUDA · ${info.cuda}` : "CPU window";
  $("hardware").textContent = `CPU · ${info.cores} threads`;
  $("path").textContent = info.settings.engine || "Select a trusted Stockfish executable to enable the reference benchmark.";
  $("root").textContent = info.root;
  $("theme").value = info.settings.theme;
  $("level").value = info.settings.log_level;
  $("threads").value = info.settings.threads;
  $("system").innerHTML = line("Compute", info.cuda || "CPU · CUDA unavailable") + line("Stockfish", info.settings.engine ? "Path saved" : "Not configured") + line("Storage", "Connected") + line("Supervised pretraining", "Disabled");
  configureTraining();
  form("evalForm", info.settings.benchmark);
  render();
}
async function run(action, args = {}) {
  selected = "";
  state = await rpc(action, args);
  render();
}
async function viewGame(key) {
  reviewKey = key;
  review = await rpc("game", {
    key
  });
  $("scrub").max = review.positions.length - 1;
  $("scrub").value = 0;
  $("pgn").textContent = review.text;
  $("viewer").showModal();
  scrub();
}

function scrub() {
  board("reviewBoard", review.positions[+$("scrub").value])
}
$("scrub").oninput = scrub;
$("back").onclick = () => {
  $("scrub").stepDown();
  scrub()
};
$("forward").onclick = () => {
  $("scrub").stepUp();
  scrub()
};
$("close").onclick = () => $("viewer").close();
$("saveGame").onclick = async () => {
  const r = await rpc("export", {
    table: "game",
    key: reviewKey
  });
  $("viewer").close();
  toast(r.path)
};
$("playBoard").onclick = async e => {
  const sq = e.target.closest("[data-square]")?.dataset.square,
    p = state.play;
  if (!sq || !p.legal.length) return;
  const valid = p.legal.filter(m => m.startsWith(selected + sq) && selected);
  if (valid.length > 1) {
    $("choices").innerHTML = valid.map(m => `<button data-promotion="${m}">${({q:"Queen",b:"Bishop",r:"Rook",n:"Knight"})[m[4]]}</button>`).join("");
    $("promotion").showModal();
  } else if (valid.length === 1) {
    await run("move", {
      move: valid[0]
    })
  } else {
    selected = p.legal.some(m => m.startsWith(sq)) && selected !== sq ? sq : "";
    showPlay()
  }
};
document.addEventListener("click", async e => {
  const b = e.target.closest("button");
  if (!b) return;
  const d = b.dataset;
  if (d.page) await navigate(d.page);
  if (d.control) await run(d.control);
  if (d.promotion) {
    $("promotion").close();
    await run("move", {
      move: d.promotion
    })
  }
  if (d.export) {
    const r = await rpc("export", {
      table: d.export
    });
    toast("Saved " + r.path)
  }
  if (d.restore) {
    await run("restore", {
      key: d.restore
    });
    await navigate("training")
  }
  if (d.play) {
    await navigate("play");
    $("playKey").value = d.play
  }
  if (d.game) await viewGame(d.game);
  if (d.retry) await run("retry", {
    key: d.retry
  });
});
$("profile").onchange = () => configureTraining();
$("openCuda").onclick = async () => {
  await run("open_cuda");
  toast("Opening the CUDA window on Training. No training has started.");
};
$("improve").onclick = async () => {
  $("recipe").value = "improved";
  configureTraining(await rpc("tune"));
  controls();
};
$("recipe").onchange = () => configureTraining(tuning);
$("cancelTune").onclick = () => configureTraining();
$("applyTune").onclick = async () => {
  await run("continue", {key:tuning.key, config:fields("trainForm")});
  configureTraining();
};
$("trainForm").onchange = ({target}) => {
  const field = name => $("trainForm").querySelector(`[name=${name}]`);
  if (target.name === "mate_guard" && !target.checked) field("tactical_fraction").value = 0;
  if (target.name === "tactical_fraction" && Number(target.value)>0) field("mate_guard").checked = true;
  if (target.name === "device" && target.value === "cuda" &&
      (tuning ? $("recipe").value : $("profile").value) === "improved" && Number(field("workers").value)===1)
    field("workers").value = 4;
  if (target.name === "device") updateDeviceControls();
};
$("start").onclick = () => run("train", {
  config: fields("trainForm")
});
$("continue").onclick = () => run("continue");
$("new").onclick = () => run("new", {
  color: $("color").value,
  key: $("playKey").value,
  simulations: +$("playSims").value,
  mate_guard: $("playGuard").checked
});
$("undo").onclick = () => run("undo");
$("choose").onclick = async () => {
  probeInfo = null;
  await run("engine");
  await init()
};
$("storage").onclick = async () => {
  probeInfo = null;
  await run("storage");
  await init()
};
$("probe").onclick = () => run("probe");
$("evaluate").onclick = () => run("evaluate", {
  key: $("candidate").value,
  opponent: $("against").value,
  benchmark: fields("evalForm")
});
async function save(protocol) {
  await run("save", {
    benchmark: protocol ? fields("evalForm") : null,
    theme: $("theme").value,
    level: $("level").value,
    threads: +$("threads").value
  });
  await init();
  toast("Settings saved");
}
$("saveProtocol").onclick = () => save(true);
$("saveSettings").onclick = () => save(false);
$("prev").onclick = () => {
  archiveOffset = Math.max(0, archiveOffset - 50);
  archive()
};
$("next").onclick = () => {
  archiveOffset += 50;
  archive()
};
$("filters").onchange = filters;
window.addEventListener("resize", () => {
  if (state) {
    render();
    if (page === "ratings" && historyData) analytics()
  }
});
async function poll() {
  try {
    state = await rpc("poll");
    render()
  } catch (error) {
    handle(error)
  }
  setTimeout(poll, state?.job.active || state?.play.thinking ? 450 : 1800);
}
window.addEventListener("pywebviewready", async () => {
  await init();
  await navigate(info.training_page ? "training" : "home");
  document.body.dataset.ready = "true";
  setTimeout(poll, 500);
});
