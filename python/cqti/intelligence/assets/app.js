/* The application: chapters, asset pages, chart tools, comparison, search, settings, watchlist, market clock. */
const FMT = {num0: v => num(v, 0), num: v => num(v, 1), num1: v => num(v, 1), num2: v => num(v, 2), pc: v => num(v, 0) + '%', pc1: v => num(v, 1) + '%'};
const ICON = {full: '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M1 5V1h4M9 1h4v4M13 9v4H9M5 13H1V9"/></svg>', save: '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M7 1v8M3.5 6 7 9.5 10.5 6M1 13h12"/></svg>'};
const root = document.documentElement, store = {
  get(k, d) { try { const v = localStorage.getItem('cqti.' + k); return v === null ? d : JSON.parse(v); } catch (_) { return d; } },
  set(k, v) { try { localStorage.setItem('cqti.' + k, JSON.stringify(v)); } catch (_) { /* private window: the choice lasts until the page closes */ } }};
const RANGES = [['1M', 31], ['3M', 92], ['6M', 183], ['1Y', 366], ['3Y', 1097], ['All', 1e6]];

/* ---- saving data as CSV ---- */
function saveCsv(name, rows) {
  const q = v => { const s = String(v ?? ''); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; }, a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['\ufeff' + rows.map(r => r.map(q).join(',')).join('\r\n')], {type: 'text/csv'}));
  a.download = 'cqti_' + D.day + '_' + name.toLowerCase().replace(/[^a-z0-9]+/g, '_').slice(0, 40) + '.csv';
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function tables(c) {
  c.querySelectorAll('table').forEach(t => {
    if (t.dataset.csv || t.rows.length < 5 || t.closest('.dq,#read')) return;
    t.dataset.csv = 1;
    const b = document.createElement('button'), box = t.closest('.scroll') || t;
    b.className = 'dl'; b.textContent = 'Download table';
    b.onclick = () => saveCsv((c.querySelector('h2') || c.querySelector('h1')).textContent, [...t.rows].filter(r => !r.hidden).map(r => [...r.cells].map(x => x.innerText.replace(/\s+/g, ' ').trim())));
    box.after(b);
  });
}
/* ---- full screen ---- */
let fullBox = null;
function full(box) {
  if (fullBox) fullBox.classList.remove('full');
  fullBox = box && fullBox !== box ? box : null;
  if (fullBox) fullBox.classList.add('full');
  document.body.style.overflow = fullBox ? 'hidden' : '';
  ink($('.cp.on'));
}
function toolbox(head, box, o) {
  let t = head.querySelector('.tools');
  if (!t) { t = document.createElement('div'); t.className = 'tools'; head.append(t); }
  t.innerHTML = (o.ranges || []).map(([n, d]) => `<button data-r="${d}" aria-pressed="${d === o.now}">${n}</button>`).join('') + (o.ranges && o.ranges.length ? '<i class="sepa"></i>' : '')
    + (o.csv ? `<button class="sv" aria-label="Download this chart's data" title="Download data">${ICON.save}</button>` : '') + `<button class="fu" aria-label="${box === fullBox ? 'Leave full screen' : 'Full screen'}" title="${box === fullBox ? 'Leave full screen (Esc)' : 'Full screen'}">${box === fullBox ? 'Close' : ICON.full}</button>`;
  t.querySelectorAll('[data-r]').forEach(b => { b.onclick = () => o.pick(+b.dataset.r); });
  if (o.csv) t.querySelector('.sv').onclick = o.csv;
  t.querySelector('.fu').onclick = () => full(box);
}
const span = d => (Date.parse(d[d.length - 1]) - Date.parse(d[0])) / 864e5;
const rangesFor = d => { const s = span(d); return RANGES.filter(([n, k]) => n === 'All' || k < s * .85); };
const from = (d, days) => { const t = Date.parse(d[d.length - 1]) - days * 864e5, i = d.findIndex(x => Date.parse(x) >= t); return Math.max(0, Math.min(i, d.length - 6)); };
/* ---- research charts: the data come with the page and are drawn when their chapter opens ---- */
function autos(c) {
  c.querySelectorAll('.auto').forEach(e => {
    const x = D.charts[e.dataset.c], box = e.closest('.cbox'), R = rangesFor(x.dates), now = +(e.dataset.r || 1e6), i = from(x.dates, now);
    chart(e, {...x, dates: x.dates.slice(i), series: x.series.map(s => ({...s, y: s.y.slice(i)})), fmt: FMT[x.fmt]});
    if (box) toolbox(box.querySelector('.chead'), box, {ranges: R.length > 1 ? R : [], now, pick: d => { e.dataset.r = d; autos(c); }, csv: () => saveCsv(x.label, [['date', ...x.series.map(s => s.name)], ...x.dates.map((t, k) => [t, ...x.series.map(s => s.y[k])])])});
  });
}
/* ---- compare markets: every line starts at 100 on the first day shown ---- */
const PAL = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--ink)'], cmp = {days: 366, on: null};
function compare(el, must) {
  const P = D.px, names = Object.keys(P.s);
  if (must && P.s[must] && (!cmp.on || cmp.on[0] !== must)) cmp.on = [must, ...[...(cmp.on || []), 'SPY', 'GLD'].filter((s, i, a) => s !== must && a.indexOf(s) === i)].slice(0, 3);
  if (!cmp.on) cmp.on = ['SPY', 'GLD', 'BTC-USD'].filter(s => P.s[s]);
  const on = cmp.on, i = from(P.dates, cmp.days), dates = P.dates.slice(i);
  const S = on.map((s, k) => { const y = P.s[s].y.slice(i), b = y.find(ok); return {name: P.s[s].name, color: PAL[k], y: y.map(v => ok(v) ? 100 * v / b : null)}; });
  el.innerHTML = `<div class="chead"><h3>Compare markets: 100 on the first day shown</h3></div><div class="cmp" role="group" aria-label="Markets to compare, four at most">${names.map(s => { const k = on.indexOf(s); return `<button data-s="${esc(s)}" aria-pressed="${k >= 0}">${k >= 0 ? `<i style="border-color:${PAL[k]}"></i>` : ''}${esc(P.s[s].name)}</button>`; }).join('')}</div><div class="ch"></div><p class="mut">${S.map(s => { const v = s.y.filter(ok); return `${esc(s.name)} ${pct(v[v.length - 1] / 100 - 1, 1, 1)}`; }).join(' \u00B7 ')}. Funds include dividends. Four markets at most. Source: Yahoo daily closes, US trading days.</p>`;
  chart(el.querySelector('.ch'), {dates, h: 300, label: 'Compared markets', fmt: v => num(v, 0), refs: [{v: 100}], series: S});
  el.querySelectorAll('.cmp button').forEach(b => { b.onclick = () => { const s = b.dataset.s, k = on.indexOf(s); if (k >= 0) { if (on.length > 1) on.splice(k, 1); } else { if (on.length > 3) on.pop(); on.push(s); } compare(el); }; });
  toolbox(el.querySelector('.chead'), el, {ranges: RANGES.map(([n, d]) => [n === 'All' ? '5Y' : n, d]), now: cmp.days, pick: d => { cmp.days = d; compare(el); }, csv: () => saveCsv('compare', [['date', ...S.map(s => s.name)], ...dates.map((t, k) => [t, ...S.map(s => ok(s.y[k]) ? s.y[k].toFixed(3) : '')])])});
}
/* ---- asset pages ---- */
const ap = {days: 366};
function assetPage(c) {
  const s = c.dataset.a, p = D.long[s], el = c.querySelector('.aprice'), box = el.closest('.cbox'), v = D.fx.views.find(x => x.symbol === s), k = c.querySelector('.fan');
  const i = from(p.dates, ap.days), cut = y => y.slice(i), f = x => num(x, v.dec) + (v.unit === 'yield' ? '%' : '');
  const avg = n => { let t = 0; return p.y.map((x, j) => { t += x - (j >= n ? p.y[j - n] : 0); return j >= n - 1 ? t / n : null; }); };
  chart(el, {dates: cut(p.dates), h: 320, label: v.name, fmt: f, series: [{name: '200-day average', y: cut(avg(200)), color: 'var(--s2)', w: 1.4}, {name: '50-day average', y: cut(avg(50)), color: 'var(--mid)', w: 1.4}, {name: 'Close', y: cut(p.y), color: 'var(--s1)'}]});
  toolbox(box.querySelector('.chead'), box, {ranges: RANGES.map(([n, d]) => [n === 'All' ? '5Y' : n, d]), now: ap.days, pick: d => { ap.days = d; assetPage(c); }, csv: () => saveCsv(v.name, [['date', 'close'], ...p.dates.map((t, j) => [t, p.y[j]])])});
  const k0 = fs.k; fs.k = 3; const b = fanChart(k, v); fs.k = k0;
  c.querySelector('.fkey').innerHTML = fanKey(b);
  toolbox(k.closest('.cbox').querySelector('.chead'), k.closest('.cbox'), {});
  const q = c.querySelector('.compare'); if (q) { cmp.on = cmp.on && cmp.page === s ? cmp.on : null; cmp.page = s; compare(q, q.dataset.must); }
}
const fanKey = b => { const tint = a => `color-mix(in srgb,var(--s1) ${a}%,transparent)`; return key([['Close', 'var(--ink)'], ['Median forecast', 'var(--s1)', 'dashed'], ...[...b].reverse().map(l => [Math.round(l * 100) + '% range', tint({'0.5': 46, '0.8': 27, '0.95': 12}[l]), 'box'])]); };
function overview() {
  const e = $('#ofan'); if (!e || !D.fx) return;
  const v = D.fx.views[0], k = fs.k; fs.k = 3; const b = fanChart(e, v); fs.k = k;
  $('#ofkey').innerHTML = fanKey(b); toolbox(e.closest('.cbox').querySelector('.chead'), e.closest('.cbox'), {});
}
/* ---- filters ---- */
document.querySelectorAll('.filt').forEach(f => { const B = [...f.querySelectorAll('button')], T = document.getElementById(f.dataset.for); B.forEach(b => { b.onclick = () => { B.forEach(x => x.setAttribute('aria-pressed', x === b)); T.querySelectorAll('[data-k]').forEach(r => { r.hidden = !!b.dataset.f && r.dataset.k !== b.dataset.f; }); }; }); });
/* ---- one chapter at a time. The address keeps the chapter, so links and the back button work ---- */
const links = [...document.querySelectorAll('.links a')], caps = [...document.querySelectorAll('.cp')];
const DRAW = {summary: overview, markets: () => { detail(); const c = $('#mcompare'); if (c && D.px) { if (cmp.page) { cmp.page = null; cmp.on = null; } compare(c); } }, risk, evidence: portfolio, explorer: () => { forecasts(); document.querySelectorAll('.fpanel:not([hidden]) .fan').forEach(e => { const h = e.closest('.fpanel').querySelector('.chead'); if (h) toolbox(h, e.closest('.fpanel'), {}); }); }};
const ink = c => { const k = c.id.slice(2); if (c.dataset.a) assetPage(c); else if (DRAW[k]) DRAW[k](); autos(c); tables(c); feeds(c); };
const here = () => { let e = null; try { e = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1))); } catch (_) { /* not an element name */ } return e; };
function open(first) {
  if (fullBox) { fullBox.classList.remove('full'); fullBox = null; document.body.style.overflow = ''; }
  const e = here(), c = (e && e.closest('.cp')) || caps[0];
  caps.forEach(x => x.classList.toggle('on', x === c));
  links.forEach(a => { const on = a.dataset.g === c.dataset.g; a.classList.toggle('on', on); if (on) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current'); });
  document.title = (c === caps[0] ? '' : c.dataset.t + ' \u00B7 ') + 'CQTI';
  $('nav').classList.remove('on'); hideTip(); ink(c);
  if (e && e !== c && e !== c.querySelector('section')) e.scrollIntoView(); else if (!first || e) scrollTo(0, 0);
}
const goAsset = s => { location.hash = '#asset-' + (D.slug[s] || ''); };
document.querySelectorAll('[data-go]').forEach(b => { b.onclick = () => goAsset(b.dataset.go); });
document.querySelectorAll('.mcs button').forEach(b => { b.onclick = () => {
  b.parentElement.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x === b));
  document.querySelectorAll('.mcp').forEach(p => { p.hidden = p.dataset.m !== b.dataset.m; });
}; });
document.querySelectorAll('.sw button').forEach(b => { b.onclick = () => {
  const i = [...b.parentElement.children].indexOf(b);
  [...b.parentElement.children].forEach(x => x.setAttribute('aria-pressed', x === b));
  b.closest('.swbox').querySelectorAll(':scope > .swp').forEach((p, k) => { p.hidden = k !== i; });
}; });
document.querySelectorAll('[data-mk]').forEach(a => { a.addEventListener('click', () => { fs.sym = a.dataset.mk; forecasts(); }); });
/* ---- settings ---- */
function prefs() {
  root.dataset.theme = store.get('theme', 'dark'); root.dataset.density = store.get('density', 'comfortable'); root.dataset.live = store.get('live', 'on');
  document.querySelectorAll('#prefs [data-set]').forEach(b => { const [k, v] = b.dataset.set.split(':'); b.setAttribute('aria-pressed', root.dataset[k] === v); b.onclick = () => { store.set(k, v); root.dataset[k] = v; prefs(); ink($('.cp.on')); }; });
}
$('#gear').onclick = e => { e.stopPropagation(); const on = $('#prefs').classList.toggle('on'); $('#gear').setAttribute('aria-expanded', on); };
/* ---- watchlist ---- */
let watch = store.get('watch', (D.fx ? ['^GSPC', 'GC=F', 'BTC-USD'] : []));
function watching() {
  const V = D.fx ? D.fx.views : [], box = $('.wl'); if (!V.length) { box.hidden = true; return; }
  $('#watch').innerHTML = V.filter(v => watch.includes(v.symbol)).map(v => { const y = v.history.y, n = y.length, bp = v.unit === 'yield', d = bp ? 100 * (y[n - 1] - y[n - 2]) : y[n - 1] / y[n - 2] - 1; return `<a href="#asset-${D.slug[v.symbol]}"><b>${esc(v.name)}</b><em class="${tone(+d.toFixed(5))}">${bp ? (d > 0 ? '+' : '') + num(d, 0) + ' bp' : pct(d, 1, 1)}</em>${streamed(v.symbol) ? `<small class="lp" data-s="${v.symbol}" hidden></small>` : ''}</a>`; }).join('') || '<p class="mut">Open an asset and choose Watch.</p>';
  document.querySelectorAll('.star').forEach(b => { const on = watch.includes(b.dataset.w); b.setAttribute('aria-pressed', on); b.textContent = on ? '\u2605 Watching' : '\u2606 Watch'; b.onclick = () => { watch = on ? watch.filter(x => x !== b.dataset.w) : [...watch, b.dataset.w]; store.set('watch', watch); watching(); }; });
}
/* ---- search ---- */
const ov = $('.ov'), qi = $('#q'); let hit = 0;
function find() {
  const w = qi.value.trim().toLowerCase().split(/\s+/).filter(Boolean), H = D.index.filter(x => w.every(k => (x[0] + ' ' + x[1] + ' ' + (x[3] || '')).toLowerCase().includes(k))).slice(0, 14);
  hit = Math.max(0, Math.min(hit, H.length - 1));
  $('#hits').innerHTML = H.map((x, i) => `<li><a href="#${x[2]}" class="${i === hit ? 'on' : ''}">${esc(x[0])}<span>${esc(x[1])}</span></a></li>`).join('') || '<li class="mut" style="padding:10px 12px">Nothing found. Try an asset, a company or a topic.</li>';
  $('#hits').querySelectorAll('a').forEach(a => { a.onclick = () => search(false); });
}
let before = null;
function search(on) { ov.classList.toggle('on', on); if (on) { before = document.activeElement; qi.value = ''; hit = 0; find(); qi.focus(); } else if (before) before.focus({preventScroll: true}); }
$('#find').onclick = () => search(true); ov.onclick = e => { if (e.target === ov) search(false); };
qi.oninput = () => { hit = 0; find(); };
qi.onkeydown = e => { if (e.key === 'ArrowDown') hit++; else if (e.key === 'ArrowUp') hit = Math.max(0, hit - 1); else if (e.key === 'Enter') { const a = $('#hits a.on'); if (a) { search(false); location.hash = a.hash; } return; } else return; e.preventDefault(); find(); const a = $('#hits a.on'); if (a) a.scrollIntoView({block: 'nearest'}); };
addEventListener('keydown', e => {
  const typing = /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName);
  if ((e.key === 'k' && (e.ctrlKey || e.metaKey)) || (e.key === '/' && !typing)) { e.preventDefault(); search(true); }
  else if (e.key === 'Escape') { if (ov.classList.contains('on')) search(false); else if (fullBox) full(null); $('#prefs').classList.remove('on'); $('nav').classList.remove('on'); }
});
$('#menu').onclick = e => { e.stopPropagation(); $('nav').classList.toggle('on'); };
addEventListener('click', e => { if (!e.target.closest('#prefs')) $('#prefs').classList.remove('on'); if (!e.target.closest('nav')) $('nav').classList.remove('on'); });
/* ---- market clock: NYSE hours and full holidays. The page's prices do not change with it ---- */
function clock() {
  const p = Object.fromEntries(new Intl.DateTimeFormat('en-CA', {timeZone: 'America/New_York', year: 'numeric', month: '2-digit', day: '2-digit', weekday: 'short', hour: '2-digit', minute: '2-digit', hourCycle: 'h23'}).formatToParts(new Date()).map(x => [x.type, x.value]));
  const d = `${p.year}-${p.month}-${p.day}`, t = +p.hour * 60 + +p.minute, end = D.early.includes(d) ? 780 : 960, off = /Sat|Sun/.test(p.weekday) || D.holidays.includes(d);
  const w = off ? 'Closed' : t < 240 ? 'Closed' : t < 570 ? 'Pre-market' : t < end ? 'Open' : t < 1200 ? 'After hours' : 'Closed';
  $('#session').innerHTML = `<i class="${w === 'Open' ? 'ok' : w === 'Closed' ? '' : 'w'}"></i>${w}, ${p.hour}.${p.minute} New York`;
  const h = (Date.now() - Date.parse(D.built)) / 36e5;
  $('#fresh').innerHTML = `<i class="${h < 26 ? 'ok' : h < 74 ? 'w' : 'bad'}"></i>${h < 1 ? 'Built just now' : h < 48 ? `Built ${Math.floor(h)} h ago` : `Built ${Math.floor(h / 24)} days ago`}`;
}
/* ---- start ---- */
root.classList.add('app');
prefs(); board(); heat(); watching(); hover(document); clock(); setInterval(clock, 30000); open(true);
let width = innerWidth, wait;
addEventListener('hashchange', () => open());
// The browser jumps to the address's section after loading. Show the top of the chapter instead.
addEventListener('load', () => setTimeout(() => { const e = here(); if (!e || e === e.closest('.cp') || e === e.closest('.cp')?.querySelector('section')) scrollTo(0, 0); }, 0));
addEventListener('resize', () => { if (innerWidth !== width || fullBox) { width = innerWidth; clearTimeout(wait); wait = setTimeout(() => ink($('.cp.on')), 120); } });
addEventListener('scroll', hideTip, {passive: true});
// Printing prints the open chapter. Settings prints them all, without the asset pages, which repeat them.
let whole = false;
addEventListener('beforeprint', () => { root.classList.toggle('app', !whole); (whole ? caps : [$('.cp.on')]).forEach(ink); });
addEventListener('afterprint', () => { whole = false; root.classList.add('app'); ink($('.cp.on')); });
$('#all').onclick = () => { whole = true; $('#prefs').classList.remove('on'); print(); };
