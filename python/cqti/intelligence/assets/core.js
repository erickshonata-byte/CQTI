'use strict';
const D = JSON.parse(document.getElementById('data').textContent), $ = s => document.querySelector(s), tip = $('#tip');
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const ok = x => x !== null && x !== undefined && Number.isFinite(x);
const num = (x, d = 2) => ok(x) ? x.toLocaleString('en-US', {minimumFractionDigits: d, maximumFractionDigits: d}).replace(/^-(?=[0.]*$)/, '').replace('-', '\u2212') : 'n/a';
const pct = (x, d = 1, sign) => ok(x) ? (sign && +(100 * x).toFixed(d) > 0 ? '+' : '') + num(+(100 * x).toFixed(d) || 0, d) + '%' : 'n/a';
const tone = x => !ok(x) || x === 0 ? 'n' : x > 0 ? 'u' : 'd';
const mark = s => !ok(s) ? '<span class="n">n/a</span>' : s > 0 ? '<span class="u">\u25B2 Up</span>' : s < 0 ? '<span class="d">\u25BC Down</span>' : '<span class="n">\u2013 Flat</span>';
const day = s => new Date(s + 'T00:00Z').toLocaleDateString('en-GB', {day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC'});
const A = Object.fromEntries(D.assets.map(a => [a.symbol, a]));
const state = {sym: D.start, years: 1, sig: 'trend'};

function showTip(html, x, y) {
  tip.innerHTML = html; tip.style.display = 'block';
  const r = tip.getBoundingClientRect();
  tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - r.width - 8)) + 'px';
  tip.style.top = (y + r.height + 20 > innerHeight ? y - r.height - 12 : y + 14) + 'px';
}
const hideTip = () => { tip.style.display = 'none'; };
function hover(root) {
  root.querySelectorAll('[data-tip]').forEach(e => {
    e.onpointermove = v => showTip(e.dataset.tip, v.clientX, v.clientY);
    e.onpointerleave = e.onblur = hideTip;
    e.onfocus = () => { const r = e.getBoundingClientRect(); showTip(e.dataset.tip, r.left, r.bottom); };
  });
}
function ticks(lo, hi, n) {
  const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 2.5, 5, 10].find(k => k * p >= raw * .75) * p, t = [];
  for (let v = Math.ceil(lo / s - 1e-9) * s; v <= hi + s * 1e-9; v += s) t.push(+v.toPrecision(12));
  return t;
}
/* Lines on one axis. o = {dates, series:[{name,y,color,dash}], h, fmt, band:{name,y}, refs:[{v,name}], zero, base} */
function chart(el, o) {
  const big = el.closest('.full'), W = Math.max(el.clientWidth, 280), H = big ? Math.max(innerHeight - 170, 260) : o.h, L = 4, R = W - 58, T = 8, B = H - 22, n = o.dates.length;
  const all = o.series.flatMap(s => s.y).concat((o.refs || []).map(r => r.v)).filter(ok);
  let lo = Math.min(...all), hi = Math.max(...all);
  if (o.zero) lo = Math.min(0, lo);
  const pad = (hi - lo || 1) * .05; hi += pad; if (!o.zero || lo < 0) lo -= pad;
  const X = i => L + (R - L) * i / (n - 1), Y = v => B - (v - lo) / (hi - lo) * (B - T);
  let g = '';
  if (o.band) {
    for (let i = 0, a = -1; i <= n; i++) {
      const on = i < n && o.band.y[i] > .5;
      if (on && a < 0) a = i;
      if (!on && a >= 0) { g += `<rect x="${X(a).toFixed(1)}" y="${T}" width="${Math.max(X(i - 1) - X(a), 1.5).toFixed(1)}" height="${B - T}" fill="var(--hot)" opacity=".16"/>`; a = -1; }
    }
  }
  ticks(lo, hi, Math.max(2, Math.round(H / 55))).forEach(v => { g += `<line x1="${L}" x2="${R}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}" stroke="var(--line)"/><text x="${R + 8}" y="${(Y(v) + 4).toFixed(1)}">${o.fmt(v, 1)}</text>`; });
  (o.refs || []).forEach(r => { g += `<line x1="${L}" x2="${R}" y1="${Y(r.v)}" y2="${Y(r.v)}" stroke="var(--axis)" stroke-dasharray="4 3"/>`; });
  const m = Math.max(2, Math.min(6, Math.floor(W / 110))), long = (Date.parse(o.dates[n - 1]) - Date.parse(o.dates[0])) / 864e5 > 560;
  for (let k = 0; k < m; k++) {
    const i = Math.round((n - 1) * k / (m - 1));
    g += `<text x="${X(i).toFixed(1)}" y="${H - 5}" text-anchor="${k ? k === m - 1 ? 'end' : 'middle' : 'start'}">${new Date(o.dates[i] + 'T00:00Z').toLocaleDateString('en-GB', long ? {month: 'short', year: 'numeric', timeZone: 'UTC'} : {day: 'numeric', month: 'short', timeZone: 'UTC'})}</text>`;
  }
  o.series.forEach(s => {
    let d = '', pen = false;
    s.y.forEach((v, i) => { if (ok(v)) { d += (pen ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(v).toFixed(1); pen = true; } else pen = false; });
    g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.w || 1.8}" stroke-linejoin="round"${s.dash ? ` stroke-dasharray="${s.dash}"` : ''}/>`;
  });
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" tabindex="0" role="img" aria-label="${esc(o.label)}">${g}<line class="x" y1="${T}" y2="${B}" stroke="var(--ink2)" style="display:none"/></svg>`;
  const svg = el.firstChild, x = svg.querySelector('.x'); let at = n - 1;
  const show = (i, cx, cy) => {
    at = Math.max(0, Math.min(n - 1, i));
    const r = svg.getBoundingClientRect(), px = X(at);
    x.setAttribute('x1', px); x.setAttribute('x2', px); x.style.display = '';
    showTip(`<b>${day(o.dates[at])}</b>` + o.series.filter(s => ok(s.y[at])).map(s => `<div><span>${esc(s.name)}</span><span>${o.fmt(s.y[at])}</span></div>`).join('')
      + (o.band && ok(o.band.y[at]) ? `<div><span>${esc(o.band.name)}</span><span>${pct(o.band.y[at], 0)}</span></div>` : ''), cx ?? r.left + px / W * r.width, cy ?? r.top + 20);
  };
  svg.onpointermove = e => { const r = svg.getBoundingClientRect(); show(Math.round(((e.clientX - r.left) / r.width * W - L) / (R - L) * (n - 1)), e.clientX, e.clientY); };
  svg.onpointerleave = svg.onblur = () => { hideTip(); x.style.display = 'none'; };
  svg.onkeydown = e => { const k = {ArrowLeft: -1, ArrowRight: 1}[e.key]; if (k) { show(at + k); e.preventDefault(); } };
}
const key = items => `<div class="key">${items.map(([n, c, t]) => `<span><i class="${t === 'box' ? 'box' : ''}" style="${t === 'box' ? `background:${c}` : `border-color:${c};border-top-style:${t || 'solid'}`}"></i>${esc(n)}</span>`).join('')}</div>`;

