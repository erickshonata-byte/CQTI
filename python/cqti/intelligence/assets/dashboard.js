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
  const W = Math.max(el.clientWidth, 280), H = o.h, L = 4, R = W - 58, T = 8, B = H - 22, n = o.dates.length;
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
      if (!on && a >= 0) { g += `<rect x="${X(a).toFixed(1)}" y="${T}" width="${Math.max(X(i - 1) - X(a), 1.5).toFixed(1)}" height="${B - T}" fill="var(--s2)" opacity=".15"/>`; a = -1; }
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
    g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.w || 2}" stroke-linejoin="round"${s.dash ? ` stroke-dasharray="${s.dash}"` : ''}/>`;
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

function spark(y) {
  const v = y.filter(ok), lo = Math.min(...v), hi = Math.max(...v), w = 84, h = 22;
  return `<svg width="${w}" height="${h}" aria-hidden="true"><path fill="none" stroke="var(--s1)" stroke-width="1.5" d="${v.map((p, i) => (i ? 'L' : 'M') + (w * i / (v.length - 1)).toFixed(1) + ' ' + (h - 2 - (p - lo) / (hi - lo || 1) * (h - 4)).toFixed(1)).join('')}"/></svg>`;
}
function board() {
  $('#board').innerHTML = `<thead><tr><th>Asset</th><th>Price</th><th>Day</th><th>Week</th><th>Month</th><th class="c">3 months</th>${D.signals.map(s => `<th class="l">${D.names[s]}</th>`).join('')}<th class="l">State</th><th class="l">Volatility</th><th class="l">Decision</th></tr></thead><tbody>`
    + D.assets.map(a => `<tr data-s="${a.symbol}"><td><button>${esc(a.name)}</button> <span class="n">${a.symbol.replace("-USD", "")}</span></td><td>${num(a.price, a.dec)}</td>${['d1', 'w1', 'm1'].map(k => `<td class="${tone(a[k])}">${pct(a[k], 1, 1)}</td>`).join('')}<td class="c">${spark(a.series.c.slice(a.ppy === 365 ? -91 : -63))}</td>`
      + D.signals.map(s => `<td class="l">${mark(a.states[s])}</td>`).join('')
      + `<td class="l">${a.regime}</td><td class="l"><span class="meter ${a.vol_pct >= .8 ? 'hot' : ''}"><i style="width:${Math.round(a.vol_pct * 100)}%"></i></span>${pct(a.vol, 0)}${a.vol_pct >= .8 ? ' high' : a.vol_pct <= .2 ? ' low' : ''}</td><td class="l"><span class="tag w">${a.decision.call}</span></td></tr>`).join('') + '</tbody>';
  $('#board').querySelectorAll('tbody tr').forEach(r => { r.onclick = () => { pick(r.dataset.s); $('#detail').scrollIntoView({behavior: 'smooth', block: 'start'}); }; });
}
function pick(s) { state.sym = s; detail(); }

function detail() {
  const a = A[state.sym], S = a.series, o = a.outlook, k = Math.min(S.dates.length, Math.round(a.ppy * state.years)), cut = y => y.slice(-k), dates = cut(S.dates), i = a.insight, w = a.week;
  document.querySelectorAll('#board tbody tr').forEach(r => r.classList.toggle('on', r.dataset.s === a.symbol));
  $('#tabs').innerHTML = D.assets.map(x => `<button aria-pressed="${x.symbol === a.symbol}" data-s="${x.symbol}">${esc(x.name)}</button>`).join('');
  $('#tabs').querySelectorAll('button').forEach(b => { b.onclick = () => pick(b.dataset.s); });
  const P = v => num(v, a.dec);
  $('#read').innerHTML = `<h3 style="font-size:17px;line-height:1.3">${esc(i.headline)}</h3><dl><dt>What we see</dt><dd>${esc(i.see)}</dd><dt>Does it predict anything?</dt><dd>${esc(i.evidence)}</dd>
    <dt>What would change it</dt><dd>${esc(i.change)}</dd><dt>Risk</dt><dd>${esc(i.risk)}</dd><dt>Decision: ${a.decision.call}</dt><dd>${esc(a.decision.why)}</dd>${o ? `<dt>Next week: ${esc(o.name)}, close on ${day(o.target)}</dt><dd>${o.fund ? 'Levels are for the market itself, not the fund price. ' : ''}${o.prob.bear}% below ${num(o.lower, o.dec)}${o.unit}, ${o.prob.base}% in between, ${o.prob.bull}% above ${num(o.upper, o.dec)}${o.unit}.${o.view ? ` Our lean: ${esc(o.view.toLowerCase())}. ${o.why}.` : ''}</dd>` : ''}</dl>
    <div class="lv"><span>Close, ${day(a.date)}</span><span>${P(a.price)}</span><span>200-day average</span><span>${P(a.ma200)}</span><span>55-day high and low</span><span>${P(a.hi55)} / ${P(a.lo55)}</span>
    ${w && w.range80 ? `<span>80% range to ${day(w.target)}</span><span>${P(w.range80[0])} to ${P(w.range80[1])}</span>` : ''}
    <span>Size for ${pct(D.target_vol, 0)} yearly risk</span><span>${pct(a.size, 0)} of capital</span><span>Stop distance (${D.stop_atr} x average range)</span><span>${pct(a.stop_pct)}, ${P(a.stop)}</span><span>Loss if that stop is hit</span><span>${pct(a.loss_at_stop)} of capital</span></div>
    <p class="mut" style="margin-top:8px">Size and stop are for a long position. They are risk arithmetic, not a recommendation.</p>`;
  $('#ptitle').textContent = `${a.name} price (${a.symbol.replace("-USD", "")}, US dollars)`;
  const c = {c: 'var(--s1)', m: 'var(--s2)', g: 'var(--ink2)'};
  $('#pkey').innerHTML = key([['Close', c.c], ['200-day average', c.m], ['55-day high and low', c.g, 'dashed']]);
  chart($('#price'), {dates, h: 300, label: a.name + ' price', fmt: v => P(v), series: [
    {name: '55-day high', y: cut(S.hi), color: c.g, dash: '4 3', w: 1.5}, {name: '55-day low', y: cut(S.lo), color: c.g, dash: '4 3', w: 1.5},
    {name: '200-day average', y: cut(S.ma), color: c.m}, {name: 'Close', y: cut(S.c), color: c.c}]});
  chart($('#vol'), {dates, h: 170, zero: 1, label: a.name + ' volatility', fmt: v => pct(v, 0), series: [{name: 'Volatility, yearly', y: cut(S.vol), color: c.c}], band: S.turb && {name: 'Turbulence probability', y: cut(S.turb)}});
  $('#vkey').innerHTML = S.turb ? key([['Turbulent state', 'color-mix(in srgb,var(--s2) 30%,transparent)', 'box']]) : '';
  chart($('#z'), {dates, h: 170, label: a.name + ' distance from 20-day mean', fmt: v => num(v, 1), refs: [{v: 2}, {v: -2}], series: [{name: 'Standard deviations from 20-day mean', y: cut(S.z), color: c.c}]});
  const N = a.nav, t = D.tests.find(x => x.asset === a.symbol && x.signal === state.sig);
  $('#sigs').innerHTML = D.signals.map(s => `<button aria-pressed="${s === state.sig}" data-g="${s}">${D.names[s]}</button>`).join('');
  $('#sigs').querySelectorAll('button').forEach(b => { b.onclick = () => { state.sig = b.dataset.g; detail(); }; });
  $('#nkey').innerHTML = key([[`${D.names[state.sig]} rule, after costs`, c.c], ['Buy and hold', c.m]]);
  chart($('#nav'), {dates: N.dates, h: 220, label: 'Growth of 1', fmt: v => num(v, 2), refs: [{v: 1}], series: [{name: 'Buy and hold', y: N.hold, color: c.m}, {name: D.names[state.sig] + ' rule', y: N[state.sig], color: c.c}]});
  $('#nstat').innerHTML = `Grade: <b>${t.grade}</b>. Sharpe ratio ${num(t.sharpe)} for the rule at normal costs and ${num(t.sharpe2x)} at double costs. Buy and hold: ${num(t.hold_sharpe)}. Deepest fall ${pct(t.max_dd, 0)} against ${pct(t.hold_dd, 0)}. The rule held the asset ${pct(t.in_market, 0)} of the time.`;
  document.querySelectorAll('#range button').forEach(b => b.setAttribute('aria-pressed', +b.dataset.y === state.years));
}
const shade = (v, max) => !ok(v) ? 'background:var(--soft)' : `background:rgba(var(--${v >= 0 ? 'upbg' : 'downbg'}),${(Math.min(Math.abs(v) / max, 1) * .62).toFixed(2)})`;

function heat() {
  const T = {}; D.tests.forEach(t => { T[t.asset + t.signal] = t; });
  const cell = (t, title, g) => `<td><span tabindex="0" style="${shade(t.test.t, 3)}" data-tip="${esc(`<b>${title}</b>${g}`)}">${num(t.test.t, 1)}${t.grade === 'Supported' || t.supported ? ' \u2605' : t.grade === 'Weak' ? ' \u25CB' : ''}</span></td>`;
  const line = (a, b) => `<div><span>${a}</span><span>${b}</span></div>`;
  $('#heat').innerHTML = `<thead><tr><th></th>${D.signals.map(s => `<th class="c">${D.names[s]}</th>`).join('')}</tr></thead><tbody>` + D.assets.map(a => `<tr><td>${esc(a.name)}</td>` + D.signals.map(s => {
    const t = T[a.symbol + s];
    return cell(t, `${a.name}: ${D.names[s].toLowerCase()}`, line('Grade', t.grade) + line('t-statistic since 2021', num(t.test.t, 2)) + line('t-statistic before 2021', num(t.dev.t, 2)) + line('One-sided p since 2021', num(t.test.p, 3))
      + line('Separate signals', t.episodes) + line('Rule Sharpe, double costs', num(t.sharpe2x)) + line('Buy-and-hold Sharpe', num(t.hold_sharpe)));
  }).join('') + '</tr>').join('') + `<tr class="all"><td>All assets together</td>${D.signals.map(s => { const t = D.pooled[s]; return cell(t, D.names[s] + ', all assets', line('t-statistic since 2021', num(t.test.t, 2)) + line('t-statistic before 2021', num(t.dev.t, 2)) + line('One-sided p since 2021', num(t.test.p, 3))); }).join('')}</tr></tbody>`;
  $('#tests').innerHTML = '<thead><tr><th>Asset</th><th class="l">Signal</th><th>Bars held</th><th>t before 2021</th><th>t since 2021</th><th>p since 2021</th><th>Signals</th><th>Sharpe</th><th>Sharpe, 2x costs</th><th>Buy and hold</th><th class="l">Grade</th></tr></thead><tbody>'
    + D.tests.map(t => `<tr><td>${esc(A[t.asset].name)}</td><td class="l">${D.names[t.signal]}</td><td>${t.horizon}</td><td>${num(t.dev.t, 1)}</td><td>${num(t.test.t, 1)}</td><td>${num(t.test.p, 3)}</td><td>${t.episodes}</td><td>${num(t.sharpe)}</td><td>${num(t.sharpe2x)}</td><td>${num(t.hold_sharpe)}</td><td class="l">${t.grade}</td></tr>`).join('') + '</tbody>';
  hover($('#heat'));
}
function risk() {
  const a = [...D.assets].sort((x, y) => y.es - x.es), el = $('#var'), W = Math.max(el.clientWidth, 300), rh = 34, L = 130, R = W - 50, mx = a[0].es, X = v => L + v / mx * (R - L);
  el.innerHTML = `<svg viewBox="0 0 ${W} ${a.length * rh}" role="img" aria-label="Daily loss by asset">` + a.map((v, i) => {
    const y = i * rh, t = v.var_test;
    return `<g tabindex="0" data-tip="${esc(`<b>${v.name}</b><div><span>1 day in 20 loses more than</span><span>${pct(v.var)}</span></div><div><span>Average of the worst 1 in 40</span><span>${pct(v.es)}</span></div><div><span>Breaches since 2021</span><span>${t.breaches} of ${t.n} (${pct(t.rate)})</span></div><div><span>Kupiec p-value</span><span>${num(t.kupiec_p)}</span></div><div><span>Clustering p-value</span><span>${num(t.independence_p)}</span></div>`)}"><rect x="0" y="${y}" width="${W}" height="${rh}" fill="transparent"/><text class="k" x="0" y="${y + 20}">${esc(v.name)}</text>
      <rect x="${L}" y="${y + 5}" width="${X(v.es) - L}" height="10" rx="2" fill="var(--s2)"/><rect x="${L}" y="${y + 17}" width="${X(v.var) - L}" height="10" rx="2" fill="var(--s1)"/><text class="k" x="${X(v.es) + 6}" y="${y + 14}">${pct(v.es)}</text><text x="${X(v.var) + 6}" y="${y + 27}">${pct(v.var)}</text></g>`;
  }).join('') + '</svg>';
  hover(el);
  const n = D.corr.names;
  $('#corr').innerHTML = `<thead><tr><th></th>${D.assets.map(a => `<th class="c" title="${esc(a.name)}">${a.symbol.replace('-USD', '')}</th>`).join('')}</tr></thead><tbody>` + n.map((x, i) => `<tr><td>${esc(x)}</td>${n.map((_, j) => j === i ? '<td><span class="n">\u2013</span></td>' : `<td><span style="${shade(D.corr.now[i][j], 1)}">${num(D.corr.now[i][j], 2)}</span></td>`).join('')}</tr>`).join('') + '</tbody>';
}
document.querySelectorAll('#range button').forEach(b => { b.onclick = () => { state.years = +b.dataset.y; detail(); }; });
$('#theme').onclick = () => {
  const r = document.documentElement, dark = r.dataset.theme ? r.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme:dark)').matches;
  r.dataset.theme = dark ? 'light' : 'dark';
  if ($('#c-forecast.on')) forecasts();
};
function portfolio() {
  const p = D.portfolio; if (!p) return;
  $('#pfkey').innerHTML = key([['Strategies', 'var(--s1)'], ['Buy and hold', 'var(--s2)']]);
  chart($('#pf'), {dates: p.dates, h: 250, label: 'Strategy portfolio and buy and hold', fmt: v => num(v, 2), refs: [{v: 1}], series: [{name: 'Buy and hold', y: p['Buy-and-hold'], color: 'var(--s2)'}, {name: 'Strategies', y: p.Portfolio, color: 'var(--s1)'}]});
}
/* Fan chart: closes, forecast ranges, central path and dated events on one time axis */
const fs = {sym: D.fx && D.fx.views[0].symbol, k: 1};
function fanChart(el, v) {
  const H = v.horizons[fs.k], F = v.fan, n = fs.k > 1 ? 110 : 50, hd = v.history.dates.slice(-n), hy = v.history.y.slice(-n), fd = F.dates.slice(0, H), last = hy[hy.length - 1];
  const bands = ['0.95', '0.8', '0.5'].filter(l => (v.publish[H] || []).includes(l)), W = Math.max(el.clientWidth, 280), Ht = W < 560 ? 300 : 380, R = W - 64, T = 26, B = Ht - 24;
  const all = hy.concat(F.mid.slice(0, H), ...bands.flatMap(l => [F['lo' + l].slice(0, H), F['hi' + l].slice(0, H)])), pad = (Math.max(...all) - Math.min(...all)) * .04, lo = Math.min(...all) - pad, hi = Math.max(...all) + pad;
  const t = s => Date.parse(s), t0 = t(hd[0]), t1 = t(fd[H - 1]), tn = t(hd[hd.length - 1]), cut = .55;
  const X = d => { const q = t(d); return q <= tn ? 4 + (q - t0) / (tn - t0) * (R - 4) * cut : 4 + (R - 4) * (cut + (1 - cut) * (q - tn) / (t1 - tn)); }, Y = y => B - (y - lo) / (hi - lo) * (B - T);
  const now = hd[hd.length - 1], P = (ds, ys) => ds.map((d, i) => X(d).toFixed(1) + ' ' + Y(ys[i]).toFixed(1)).join('L'), f = y => num(y, v.dec) + (v.unit === 'yield' ? '%' : '');
  let g = ticks(lo, hi, 6).map(y => `<line x1="4" x2="${R}" y1="${Y(y)}" y2="${Y(y)}" stroke="var(--line)"/><text x="${R + 6}" y="${Y(y) + 4}">${f(y)}</text>`).join('');
  bands.forEach(l => { g += `<path fill="var(--s1)" opacity="${{'0.95': .12, '0.8': .16, '0.5': .24}[l]}" d="M${P([now, ...fd], [last, ...F['hi' + l].slice(0, H)])}L${P([...fd].reverse().concat(now), F['lo' + l].slice(0, H).reverse().concat(last))}Z"/>`; });
  g += `<line x1="${X(now)}" x2="${X(now)}" y1="${T - 8}" y2="${B}" stroke="var(--axis)"/><text x="${X(now) - 6}" y="${T - 12}" text-anchor="end">History</text><text x="${X(now) + 6}" y="${T - 12}">Forecast</text>`;
  const end = fd[H - 1], ev = D.fx.events.map((e, i) => ({...e, i: i + 1})).filter(e => e.date > now && e.date <= end), days = [...new Set(ev.map(e => e.date))], lanes = [];
  days.forEach(d => {
    const x = X(d), g1 = ev.filter(e => e.date === d), top = Math.max(...g1.map(e => e.importance)), a = g1[0].i, z = g1[g1.length - 1].i, name = a === z ? a : a + '\u2013' + z, w = a === z ? 18 : 34;
    let row = lanes.findIndex(p => x - w / 2 > p + 3); if (row < 0) row = lanes.length; lanes[row] = x + w / 2;
    g += `<line x1="${x}" x2="${x}" y1="${T}" y2="${B}" stroke="var(--ink2)" stroke-dasharray="1 4"/><g tabindex="0" data-tip="${esc(g1.map(e => `<b>${esc(e.name)}</b>${e.when} WIB<br>Importance ${e.importance} of 3`).join('<br>'))}"><rect class="ev" x="${x - w / 2}" y="${B - 19 - row * 20}" width="${w}" height="18" rx="9" ${top === 3 ? 'style="stroke:var(--s2);stroke-width:2"' : ''}/><text class="k" x="${x}" y="${B - 6 - row * 20}" text-anchor="middle">${name}</text></g>`;
  });
  g += `<path d="M${P(hd, hy)}" fill="none" stroke="var(--ink)" stroke-width="2"/><path d="M${P([now, ...fd], [last, ...F.mid.slice(0, H)])}" fill="none" stroke="var(--s1)" stroke-width="2" stroke-dasharray="5 4"/>`;
  const s = d => new Date(d + 'T00:00Z').toLocaleDateString('en-GB', {day: 'numeric', month: 'short', timeZone: 'UTC'});
  g += `<text x="4" y="${Ht - 5}">${s(hd[0])}</text><text x="${X(now)}" y="${Ht - 5}" text-anchor="middle">${s(now)}</text><text x="${R}" y="${Ht - 5}" text-anchor="end">${s(end)}</text>`;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${Ht}" tabindex="0" role="img" aria-label="${esc(v.name)} forecast">${g}<line class="x" y1="${T}" y2="${B}" stroke="var(--ink2)" style="display:none;pointer-events:none"/></svg>`;
  const svg = el.firstChild, x = svg.querySelector('.x'), ds = hd.concat(fd); let at = hd.length - 1;
  const show = (i, cx, cy) => {
    at = Math.max(0, Math.min(ds.length - 1, i)); const j = at - hd.length, r = svg.getBoundingClientRect(), p = X(ds[at]), L = (a, b) => `<div><span>${a}</span><span>${b}</span></div>`;
    x.setAttribute('x1', p); x.setAttribute('x2', p); x.style.display = '';
    showTip(`<b>${day(ds[at])}</b>` + (j < 0 ? L('Close', f(hy[at])) : L('Middle', f(F.mid[j])) + [...bands].reverse().map(l => L(Math.round(l * 100) + '% range', f(F['lo' + l][j]) + ' to ' + f(F['hi' + l][j]))).join('')), cx ?? r.left + p / W * r.width, cy ?? r.top + 20);
  };
  svg.onpointermove = e => { if (e.target.closest('[data-tip]')) { x.style.display = 'none'; return; } const r = svg.getBoundingClientRect(), q = (e.clientX - r.left) / r.width * W; let b = 0; ds.forEach((d, i) => { if (Math.abs(X(d) - q) < Math.abs(X(ds[b]) - q)) b = i; }); show(b, e.clientX, e.clientY); };
  svg.onpointerleave = svg.onblur = () => { hideTip(); x.style.display = 'none'; };
  svg.onkeydown = e => { const k = {ArrowLeft: -1, ArrowRight: 1}[e.key]; if (k) { show(at + k); e.preventDefault(); } };
  hover(svg);
  return bands;
}
function replayChart(el, v) {
  const r = v.replay; if (!r.dates || r.dates.length < 5) { el.innerHTML = '<p class="mut">Too little history.</p>'; return; }
  const W = Math.max(el.clientWidth, 280), H = 210, R = W - 52, n = r.dates.length, u = v.unit === 'yield', f = y => u ? num(y * 100, 0) + ' bp' : pct(y, 1, 1);
  const all = r.lo.concat(r.hi, r.actual), hi = Math.max(...all) * 1.06, lo = Math.min(...all) * 1.06, X = i => 6 + i / (n - 1) * (R - 12), Y = y => 6 + (hi - y) / (hi - lo) * (H - 28), P = a => a.map(([i, y]) => X(i).toFixed(1) + ' ' + Y(y).toFixed(1)).join('L');
  const e = a => a.map((y, i) => [i, y]);
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Forecast range and outcome">` + ticks(lo, hi, 4).map(y => `<line x1="2" x2="${R}" y1="${Y(y)}" y2="${Y(y)}" stroke="var(--line)"/><text x="${R + 5}" y="${Y(y) + 4}">${f(y)}</text>`).join('')
    + `<path d="M${P(e(r.hi))}L${P(e(r.lo).reverse())}Z" fill="var(--s1)" opacity=".18"/>`
    + r.actual.map((y, i) => `<circle cx="${X(i)}" cy="${Y(y)}" r="3.6" fill="${y > r.hi[i] || y < r.lo[i] ? 'var(--s2)' : 'var(--ink)'}" stroke="var(--card)" tabindex="0" data-tip="${esc(`<b>Set on ${day(r.dates[i])}</b><div><span>80% range</span><span>${f(r.lo[i])} to ${f(r.hi[i])}</span></div><div><span>Outcome</span><span>${f(y)}</span></div>`)}"/>`).join('')
    + `<text x="2" y="${H - 4}">${day(r.dates[0])}</text><text x="${R}" y="${H - 4}" text-anchor="end">${day(r.dates[n - 1])}</text></svg>`;
  hover(el);
}
/* Live chart from TradingView, loaded only on request. Display only: nothing is read back from it. */
function liveChart(el, v) {
  const L = D.fx.live, [sym, note] = L.symbols[v.symbol], bg = getComputedStyle(document.body).backgroundColor.match(/\d+/g), dark = +bg[0] < 128, id = sym + dark;
  if (el.dataset.id === id) return;
  el.dataset.id = id;
  el.innerHTML = `<div class="tv"><div class="tradingview-widget-container"><div class="tradingview-widget-container__widget"></div></div></div><p class="mut">Live from <a href="${L.page}${sym.replace(':', '-')}/" target="_blank" rel="noopener">TradingView</a> (${sym}). ${esc(note)} For viewing only. Forecasts and decisions still use the last daily close.</p>`;
  const s = document.createElement('script');
  s.src = L.script; s.async = true;
  s.textContent = JSON.stringify({symbol: sym, interval: L.interval, autosize: true, timezone: 'Asia/Jakarta', theme: dark ? 'dark' : 'light', locale: 'en', allow_symbol_change: false});
  s.onerror = () => { delete el.dataset.id; el.innerHTML = '<p class="mut">TradingView could not be reached. Check the internet connection and press Live again.</p>'; };
  el.querySelector('.tradingview-widget-container').append(s);
}
function forecasts() {
  if (!D.fx) return;
  const V = D.fx.views, v = V.find(x => x.symbol === fs.sym);
  $('#ftabs').innerHTML = V.map(x => `<button aria-pressed="${x === v}" data-s="${esc(x.symbol)}">${esc(x.name)}</button>`).join('');
  $('#ftabs').querySelectorAll('button').forEach(b => { b.onclick = () => { fs.sym = b.dataset.s; forecasts(); }; });
  document.querySelectorAll('.fpanel').forEach(p => { p.hidden = p.dataset.s !== v.symbol; });
  const p = [...document.querySelectorAll('.fpanel')].find(x => !x.hidden);
  p.querySelectorAll('.frange button').forEach(b => { b.setAttribute('aria-pressed', b.dataset.k === (fs.live ? 'live' : String(fs.k))); b.onclick = () => { fs.live = b.dataset.k === 'live'; if (!fs.live) fs.k = +b.dataset.k; forecasts(); }; });
  const live = p.querySelector('.live'), on = !!(fs.live && D.fx.live && D.fx.live.symbols[v.symbol]);
  live.hidden = !on; ['.fkey', '.fan', '.fnote'].forEach(q => { p.querySelector(q).hidden = on; });
  document.querySelectorAll('.live').forEach(x => { if (x !== live || !on) { x.innerHTML = ''; delete x.dataset.id; } });
  if (on) liveChart(live, v);
  const b = fanChart(p.querySelector('.fan'), v), tint = a => `color-mix(in srgb,var(--s1) ${a}%,transparent)`, miss = ['0.95', '0.8', '0.5'].filter(x => !b.includes(x));
  p.querySelector('.fkey').innerHTML = key([['Close', 'var(--ink)'], ['Middle of the forecast', 'var(--s1)', 'dashed'], ...[...b].reverse().map(l => [Math.round(l * 100) + '% range', tint({'0.5': 46, '0.8': 27, '0.95': 12}[l]), 'box'])])
    + (miss.length ? `<p class="mut">Not drawn because the range failed its coverage test: ${miss.map(l => Math.round(l * 100) + '%').join(', ')}.</p>` : '');
  replayChart(p.querySelector('.rep'), v);
}
/* Research charts: data come with the page, drawn when their chapter opens */
const FMT = {num0: v => num(v, 0), num: v => num(v, 1), num2: v => num(v, 2), pc: v => num(v, 0) + '%'};
function autos(root) { root.querySelectorAll('.auto').forEach(e => { const c = D.charts[e.dataset.c]; chart(e, {...c, fmt: FMT[c.fmt]}); }); }
/* One chapter at a time. The address keeps the chapter, so links and the back button work. */
const links = [...document.querySelectorAll('.links a')], caps = [...document.querySelectorAll('.cp')];
const DRAW = {markets: detail, risk, evidence: portfolio, forecast: forecasts};
const ink = c => { if (DRAW[c.id.slice(2)]) DRAW[c.id.slice(2)](); autos(c); };
const here = () => { let e = null; try { e = location.hash && $(location.hash); } catch (_) { /* not an element name */ } return e; };
function open(first) {
  const e = here(), c = (e && e.closest('.cp')) || caps[0], id = c.id.slice(2);
  caps.forEach(x => x.classList.toggle('on', x === c));
  links.forEach(a => { const on = a.hash === '#' + id; a.classList.toggle('on', on); if (on) { a.setAttribute('aria-current', 'page'); const b = a.closest('.links'); if (b.scrollWidth > b.clientWidth) b.scrollLeft += a.getBoundingClientRect().left - b.getBoundingClientRect().left - 20; } else a.removeAttribute('aria-current'); });
  document.title = (id === 'summary' ? '' : links.find(a => a.hash === '#' + id).textContent + ' \u00B7 ') + 'CQTI dashboard';
  hideTip(); ink(c);
  if (e && e !== c.querySelector('section')) e.scrollIntoView(); else if (!first || e) scrollTo(0, 0);
}
document.querySelectorAll('[data-go]').forEach(b => { b.onclick = () => { fs.sym = b.dataset.go; if (location.hash === '#forecast') { forecasts(); scrollTo(0, 0); } else location.hash = '#forecast'; }; });
document.querySelectorAll('.mcs button').forEach(b => { b.onclick = () => {
  b.parentElement.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b));
  document.querySelectorAll('.mcp').forEach(p => { p.hidden = p.dataset.m !== b.dataset.m; });
}; });
document.documentElement.classList.add('app');
board(); heat(); hover(document); open(true);
let width = innerWidth, wait;
addEventListener('hashchange', () => open());
// The browser jumps to the address's section after loading. Show the top of the chapter instead.
addEventListener('load', () => setTimeout(() => { const e = here(); if (!e || e === e.closest('.cp')?.querySelector('section')) scrollTo(0, 0); }, 0));
addEventListener('resize', () => { if (innerWidth !== width) { width = innerWidth; clearTimeout(wait); wait = setTimeout(() => ink($('.cp.on')), 120); } });
addEventListener('scroll', hideTip, {passive: true});
addEventListener('beforeprint', () => { document.documentElement.classList.remove('app'); caps.forEach(ink); });
addEventListener('afterprint', () => { document.documentElement.classList.add('app'); ink($('.cp.on')); });
