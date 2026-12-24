/* Range board and workbench. Reads the embedded data only: no network, no storage, no calculation beyond layout. */
"use strict";
const P = JSON.parse(document.getElementById("data").textContent), app = document.getElementById("app"), root = document.documentElement;
const S = {id: P.markets[0].id, h: 1};
const esc = x => String(x ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const has = x => typeof x === "number" && isFinite(x), NA = "n/a";
const n = (x, d) => has(x) ? x.toLocaleString("en-US", {minimumFractionDigits: d, maximumFractionDigits: d}).replace(/^-(?=0(\.0*)?$)/, "").replace("-", "−") : NA;
const px = (m, x) => has(x) ? n(x, m.dec) + (m.yield ? "%" : "") : NA;
const sg = (x, d = 1, u = "%") => has(x) ? (n(x, d).startsWith("−") ? "" : "+") + n(x, d) + u : NA;
const mv = (m, x) => m.yield ? sg(x, 2, " pts") : sg(x);
const pc = (x, d = 0) => has(x) ? n(100 * x, d) + "%" : NA;
const day = s => new Date(s + "T00:00:00Z").toLocaleDateString("en-GB", {day: "numeric", month: "long", timeZone: "UTC"});
const cap = s => s ? s[0].toUpperCase() + s.slice(1).toLowerCase() : NA;
const cur = () => P.markets.find(m => m.id === S.id) || P.markets[0];
const seg = () => `<div class="seg" role="group" aria-label="Forecast horizon">${cur().h.map((x, i) => `<button data-h="${i}" aria-pressed="${i === S.h}">${esc(x.span)}</button>`).join("")}</div>`;
const between = (m, x) => has(x.lo) && has(x.hi) ? `${px(m, x.lo)} to ${px(m, x.hi)}` : "withheld";

/* ---- range board ---- */
function scale(ms) {
  const far = Math.max(...ms.flatMap(m => [m.h[S.h].rlo, m.h[S.h].rhi]).filter(has).map(Math.abs), 0.01), R = far * 1.4;
  const step = [.02, .05, .1, .2, .5, 1, 2, 5, 10, 20, 50, 100].find(s => far / s <= 3) || far, t = [];
  for (let i = -Math.floor(R / step); i <= R / step; i++) if (Math.abs(i * step) < R * .93) t.push(i * step);
  return {at: x => 50 + 50 * x / R, ticks: t, step, dec: step < 1 ? 2 : 0};
}
function rows(ms, unit) {
  const s = scale(ms);
  return `<div class="axis"><span></span><div>${s.ticks.map(t => `<i${Math.round(t / s.step) % 2 ? ' class="odd"' : ""} style="left:${s.at(t)}%">${t ? sg(t, s.dec, unit) : "0"}</i>`).join("")}</div></div>` + ms.map(m => {
    const x = m.h[S.h], full = has(x.rlo) && has(x.rhi);
    return `<button class="row" data-id="${esc(m.id)}" aria-pressed="${m.id === S.id}"><b>${esc(m.name)} <small>${px(m, m.spot)}</small></b><span class="track"><span class="zero"></span>` + (full
      ? `<span class="rng" style="left:${s.at(x.rlo)}%;width:${s.at(x.rhi) - s.at(x.rlo)}%"></span><span class="mid" style="left:${s.at(x.rmid)}%"></span><span class="end l" style="left:${s.at(x.rlo)}%">${mv(m, x.rlo).replace(" pts", "")}</span><span class="end r" style="left:${s.at(x.rhi)}%">${mv(m, x.rhi).replace(" pts", "")}</span>`
      : `<span class="end r" style="left:50%">Range withheld: it did not hold often enough in the past</span>`) + "</span></button>";
  }).join("");
}
function board() {
  const m = cur(), x = m.h[S.h], pr = P.markets.filter(a => !a.yield), yl = P.markets.filter(a => a.yield);
  return `<div class="board"><div class="top"><h1>${esc(P.headline)}</h1><p>Each bar is where the price should finish, 8 times out of 10. Choose a market to see its details.</p></div>
<div class="cols"><section class="ranges" aria-label="Forecast ranges">${seg()}${rows(pr, "%")}<div class="key"><span>Black line: last close</span><span>Orange mark: middle of the forecast</span></div>${yl.length ? `<div class="own">${rows(yl, "")}<div class="key"><span>Yield moves are in percentage points, on their own scale</span></div></div>` : ""}</section>
<aside class="side" aria-live="polite"><div class="hd"><h2>${esc(m.name)}</h2><span>${mv(m, m.day)} on the day</span></div><div class="big">${px(m, m.spot)}</div><div class="spark"></div>
<dl><dt>Range, ${esc(x.span)}</dt><dd>${between(m, x)}</dd><dt>Chance of a rise</dt><dd>${pc(x.up)}, ${m.gates[1] ? "model tested" : "not proven"}</dd><dt>Past ranges held</dt><dd>${pc(x.held)}</dd><dt>Trend</dt><dd>${esc(m.trend)}</dd><dt>Volatility</dt><dd>${esc(cap(m.vol))}</dd><dt>Stop distance</dt><dd>${pc(m.stop, 1)}</dd></dl>
<p>New position: <b>${esc(m.call.toLowerCase())}</b>. Existing position: <b>${esc((m.existing || "hold").toLowerCase())}</b>.</p><a class="go" href="#workbench/${encodeURIComponent(m.id)}">Open in the workbench</a></aside></div>
<section class="figs" aria-label="Key figures">${P.figures.map(f => `<div><b>${esc(f.value)}</b><span>${esc(f.text)}${f.asof ? ` (${esc(f.asof)})` : ""}</span></div>`).join("")}</section>
<div class="two"><section class="why"><h2>Key takeaways</h2>${P.takeaways.map(t => `<div><b>${esc(t.tag)}</b><span>${esc(t.text)} <a href="${esc(P.full)}#${esc(t.link)}">Evidence</a></span></div>`).join("")}</section>
<section class="next"><h2>Coming up</h2>${P.events.length ? P.events.map(e => `<div><span>${esc(e.name)}</span><small>${esc(e.time)}, ${esc(e.status)}</small></div>`).join("") : "<p>No dated event in the data.</p>"}</section></div></div>`;
}

/* ---- charts ---- */
function chart(el, H, small) {
  const m = cur(), days = m.h[S.h].days, hist = m.history.y, W = Math.max(el.clientWidth, 200), right = small ? 0 : 62, foot = small ? 2 : 24, open = has(m.h[S.h].lo);
  const F = {dates: m.fan.dates.slice(0, days), mid: m.fan.mid.slice(0, days), lo: m.fan.lo.slice(0, days), hi: m.fan.hi.slice(0, days)}, N = hist.length;
  const all = [...hist, ...(open ? [...F.lo, ...F.hi] : F.mid)].filter(has), a = Math.min(...all), b = Math.max(...all), g = (b - a) * .05 || 1;
  const gap = Math.max((N * .16) / Math.max(F.mid.length, 1), 1), end = N - 1 + F.mid.length * gap, X = i => i * (W - right) / end, Y = v => 3 + (b + g - v) * (H - foot - 6) / (b - a + 2 * g);
  const at = i => X(N - 1 + (i + 1) * gap), pt = (i, v) => `${i.toFixed(1)} ${Y(v).toFixed(1)}`, last = pt(X(N - 1), hist[N - 1]);
  let s = "";
  if (!small) {
    for (let k = 0; k < 5; k++) { const v = a + (b - a) * k / 4; s += `<path class="grid" d="M0 ${Y(v)}H${W - right}"/><text x="${W - right + 8}" y="${Y(v) + 4}">${px(m, v)}</text>`; }
    let old = "", seen = -99;
    m.history.dates.forEach((d, i) => { const t = d.slice(0, 7); if (old && t !== old && X(i) - seen > 62) { seen = X(i); s += `<text x="${X(i)}" y="${H - 5}">${new Date(d + "T00:00:00Z").toLocaleDateString("en-GB", {month: "short", timeZone: "UTC"})}</text>`; } old = t; });
  }
  if (open) s += `<path class="cone" d="M${last} ${F.hi.map((v, i) => "L" + pt(at(i), v)).join(" ")} ${F.lo.map((v, i) => "L" + pt(at(i), v)).reverse().join(" ")}Z"/>`;
  s += `<path class="fmid" d="M${last} ${F.mid.map((v, i) => "L" + pt(at(i), v)).join(" ")}"/><path class="pr" d="M${hist.map((v, i) => pt(X(i), v)).join(" L")}"/>`;
  const label = `${m.name}: closes from ${day(m.history.dates[0])} to ${day(m.date)}, then the forecast range to ${day(m.h[S.h].target)}: ${between(m, m.h[S.h])}`;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="${esc(label)}">${s}${small ? "" : `<path class="cross" visibility="hidden"/>`}</svg>${small ? "" : `<div class="tip" hidden></div>`}`;
  if (small) return;
  const tip = el.querySelector(".tip"), cross = el.querySelector(".cross");
  el.onpointermove = e => {
    const x = (e.clientX - el.getBoundingClientRect().left) * end / (W - right);
    if (x < 0 || x > end) return el.onpointerleave();
    const f = Math.round((x - N + 1) / gap) - 1, past = f < 0, i = past ? Math.min(Math.round(x), N - 1) : Math.min(f, F.mid.length - 1), p = past ? X(i) : at(i);
    tip.textContent = past ? `${day(m.history.dates[i])}: ${px(m, hist[i])}` : `${day(F.dates[i])}: ${open ? `${px(m, F.lo[i])} to ${px(m, F.hi[i])}` : `middle ${px(m, F.mid[i])}`}`;
    tip.hidden = false; tip.style.left = Math.min(Math.max(p - tip.offsetWidth / 2, 0), W - tip.offsetWidth) + "px";
    cross.setAttribute("d", `M${p} 0V${H - foot}`); cross.setAttribute("visibility", "visible");
  };
  el.onpointerleave = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
}

/* ---- workbench ---- */
const table = (head, body) => `<div class="scroll${head.length > 6 ? " wide" : ""}" tabindex="0"><table><thead><tr>${head.map(h => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${body.map(r => `<tr>${r.map((c, i) => i ? `<td>${c}</td>` : `<th scope="row">${c}</th>`).join("")}</tr>`).join("")}</tbody></table></div>`;
function bench() {
  const m = cur(), x = m.h[S.h], level = v => v ? `${px(m, v[0])}, ${esc(v[1])}` : NA, passed = m.gates.filter(g => g === true).length;
  const say = has(x.lo) ? `By ${day(x.target)}, ${esc(m.name)} should finish between ${px(m, x.lo)} and ${px(m, x.hi)}, 8 times out of 10. Past ranges of this length held ${pc(x.held)} of the time.` : `The range for this horizon is withheld: it did not hold often enough in the past.`;
  return `<div class="bench"><div class="list"><label class="find">Go to <input id="find" list="names" placeholder="Bitcoin, gold" autocomplete="off"></label><datalist id="names">${P.markets.map(a => `<option value="${esc(a.name)}">`).join("")}</datalist><div class="items">${P.markets.map(a => `<button class="item" data-id="${esc(a.id)}" aria-pressed="${a.id === m.id}"><b>${esc(a.name)}</b><span>${px(a, a.spot)}</span><small>${esc(a.trend)}</small><small class="${a.day < 0 ? "down" : "up"}">${mv(a, a.day)}</small></button>`).join("")}</div></div>
<section class="mainc"><div class="hd"><h1>${esc(m.name)}<span>${px(m, m.spot)}</span></h1>${seg()}</div><p class="say">${say}</p><div class="plot"></div>
<div class="stats">${[["Low end", px(m, x.lo)], ["Middle", px(m, x.mid)], ["High end", px(m, x.hi)], [m.gates[1] ? "Chance of a rise" : "Chance of a rise, not proven", pc(x.up)], ["Volatility", esc(cap(m.vol))], ["Stop distance", pc(m.stop, 1)]].map(([a, b]) => `<div><span>${a}</span><b>${b}</b></div>`).join("")}</div></section>
<aside class="gate"><small>New position</small><h2>${esc(cap(m.call))}</h2><p>${esc(m.why)} If you hold it already: ${esc((m.existing || "hold").toLowerCase())}.</p>${P.gates.map((g, i) => `<div class="chk"><span>${esc(g)}</span>${m.gates[i] === true ? '<b class="yes">Pass</b>' : m.gates[i] === false ? '<b class="no">Fail</b>' : '<b class="un">Not reached</b>'}</div>`).join("")}<h3>${passed} of ${P.gates.length} passed. What would change the call</h3>${m.fix.length ? `<ul>${m.fix.map(f => `<li>${esc(f)}</li>`).join("")}</ul>` : "<p>Every check that was reached passed.</p>"}</aside></div>
<div class="pair"><section class="blk"><h2>Every horizon</h2><p>Range that should hold 8 times out of 10, and how often it did.</p>${table(["Horizon", "Range", "Rise", "Held"], m.h.map(a => [esc(a.span), between(m, a), pc(a.up), pc(a.held)]))}</section>
<section class="blk"><h2>Levels and normal moves</h2><p>${m.moves.length ? `The volatility regression forecasts how far ${esc(m.trade)} moves, not which way.` : "No volatility regression was run for this market."}</p>${table(["Item", "Value"], [["Next resistance", level(m.resistance)], ["Next support", level(m.support)], ...m.moves.map(v => [`Normal move, next ${esc(v.horizon)}`, `±${pc(v.move, 1)}${v.passed ? "" : ", test not passed"}`]), ["Round-trip cost, doubled", pc(m.cost, 2)]])}</section></div>
<section class="blk"><h2>If the checks had passed</h2><p>Arithmetic only, on ${esc(m.trade)}. ${m.call === "BUY" || m.call === "SELL" ? "" : "These are not trades to take: the call is to " + esc(m.call.toLowerCase()) + "."}</p>${m.cases.length ? table(["Side", "Entry", "Stop", "Target", "Size, share of capital", "Loss if stopped", "Target first", "Stop first", "Past payoff after double costs"], m.cases.map(c => [cap(c.side), n(c.entry, 2), n(c.stop, 2), n(c.target, 2), pc(c.size), pc(c.loss_if_stopped, 2), pc(c.target_first), pc(c.stop_first), has(c.payoff) ? sg(100 * c.payoff, 2) : NA])) : `<p>${NA}</p>`}</section>
<section class="blk"><h2>Alpha: what each strategy earned beyond its market exposure</h2><p>A strategy counts only if it also passes its own main test.</p>${P.alpha.length ? table(["Strategy", "Alpha a year", "95% range", "Last 3 years", "Own main test"], P.alpha.map(a => [esc(a.name), has(a.alpha) ? sg(100 * a.alpha) : NA, has(a.low) ? `${n(100 * a.low, 1)}% to ${n(100 * a.high, 1)}%` : NA, has(a.recent) ? sg(100 * a.recent) : NA, esc(a.grade)])) : `<p>${NA}</p>`}</section>`;
}

/* ---- page ---- */
function draw() { const p = app.querySelector(".plot"), s = app.querySelector(".spark"); if (p) chart(p, innerWidth < 700 ? 270 : 440, false); if (s) chart(s, 130, true); }
function show() {
  const on = document.activeElement, back = on && app.contains(on) ? on.dataset.h !== undefined ? `[data-h="${on.dataset.h}"]` : on.dataset.id ? `[data-id="${CSS.escape(on.dataset.id)}"]` : "" : "";
  const list = app.querySelector(".items"), left = list ? list.scrollLeft : 0, view = root.dataset.view;
  app.innerHTML = view === "workbench" ? bench() : board();
  document.querySelectorAll("nav [data-to]").forEach(a => a.dataset.to === view ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  const strip = app.querySelector(".items"), sel = strip?.querySelector("[aria-pressed=true]");
  if (strip) { strip.scrollLeft = left; const a = sel.offsetLeft - strip.offsetLeft; if (a < left || a + sel.offsetWidth > left + strip.clientWidth) strip.scrollLeft = a; }
  draw(); if (back) app.querySelector(back)?.focus({preventScroll: true});
}
function route() {
  const [v, id] = location.hash.slice(1).split("/"), old = root.dataset.view, want = (() => { try { return decodeURIComponent(id || ""); } catch { return ""; } })();
  root.dataset.view = v === "workbench" ? "workbench" : "board";
  if (P.markets.some(m => m.id === want)) S.id = want;
  show(); if (old !== root.dataset.view) scrollTo(0, 0);
}
const pick = id => { S.id = id; if (root.dataset.view === "workbench") history.replaceState(null, "", "#workbench/" + encodeURIComponent(id)); show(); };
app.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; if (b.dataset.h !== undefined) { S.h = +b.dataset.h; show(); } else if (b.dataset.id) pick(b.dataset.id); });
app.addEventListener("change", e => { if (e.target.id !== "find") return; const q = e.target.value.trim().toLowerCase(), m = q && P.markets.find(a => a.name.toLowerCase().includes(q) || a.id.toLowerCase().includes(q)); if (m) pick(m.id); });
addEventListener("hashchange", route); addEventListener("resize", draw); route();
