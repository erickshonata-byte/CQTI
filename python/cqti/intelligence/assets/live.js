/* Live prices, for display only. They never enter a forecast, a signal or a file: those use daily closes.
   TradingView draws its own strip and charts. Bitcoin and Ethereum also come as numbers from an exchange's public price stream. */
const LV = {ws: null, q: {}, wait: 1000, timer: 0};
const liveOn = () => !!(D.fx && D.fx.live && document.documentElement.dataset.live !== 'off');
const streamed = s => !!(D.fx && D.fx.live && D.fx.live.stream && D.fx.live.stream.symbols[s]);
/* ---- TradingView ---- */
function tradingView(box, src, options, failed) {
  const dark = document.documentElement.dataset.theme !== 'light', s = document.createElement('script');
  box.innerHTML = '<div class="tradingview-widget-container"><div class="tradingview-widget-container__widget"></div></div>';
  s.src = src; s.async = true; s.onerror = failed;
  s.textContent = JSON.stringify({...options, locale: 'en', [options.symbols ? 'colorTheme' : 'theme']: dark ? 'dark' : 'light'});
  box.firstChild.append(s);
}
function strip() {
  const el = document.getElementById('tape'), L = D.fx && D.fx.live; if (!el) return;
  const id = liveOn() && L.strip ? document.documentElement.dataset.theme : '', page = el.parentElement;
  if (el.dataset.id === id) return;
  el.dataset.id = id; page.classList.remove('taped'); el.innerHTML = '';
  if (!id) return;
  const box = document.createElement('div'); box.className = 'tapebox';
  el.innerHTML = '<div class="tapeby" tabindex="0" data-tip="Prices from TradingView. Indices, oil and the dollar are CFDs, gold is the spot price, and the bond fund is delayed. The research uses daily closes."><i class="ok"></i>Live</div>';
  el.append(box); hover(el);
  // the strip of daily closes stays until the live one has really loaded
  new MutationObserver((_, o) => { const f = box.querySelector('iframe'); if (f) { o.disconnect(); f.addEventListener('load', () => { if (el.contains(f)) page.classList.add('taped'); }); } }).observe(box, {childList: true, subtree: true});
  tradingView(box, L.strip, {symbols: D.fx.views.filter(v => L.symbols[v.symbol]).map(v => ({proName: L.symbols[v.symbol][0], title: v.unit === 'yield' ? 'Bond fund IEF' : v.name})), isTransparent: true, showSymbolLogo: false, displayMode: 'compact'}, () => { el.innerHTML = ''; });
}
function liveChart(el, v) {
  const L = D.fx.live, [sym, note] = L.symbols[v.symbol], id = sym + document.documentElement.dataset.theme;
  if (el.dataset.id === id) return;
  el.dataset.id = id;
  el.innerHTML = `<div class="tv"></div><p class="mut">Live from <a href="${L.page}${sym.replace(':', '-')}/" target="_blank" rel="noopener">TradingView</a> (${sym}). ${esc(note)} For viewing only. Forecasts and decisions still use the last daily close.</p>`;
  tradingView(el.firstChild, L.script, {symbol: sym, interval: L.interval, autosize: true, timezone: 'Asia/Jakarta', allow_symbol_change: false}, () => { delete el.dataset.id; el.innerHTML = '<p class="mut">TradingView could not be reached. Check the internet connection and open this page again.</p>'; });
}
/* The live chart of the market page that is open. Others are removed, so only one connection runs. */
function marketCharts(open) {
  document.querySelectorAll('.lbox').forEach(b => {
    const el = b.querySelector('.live'), v = D.fx.views.find(x => x.symbol === el.dataset.s), on = liveOn() && open && open.contains(b);
    b.hidden = !liveOn(); el.hidden = !on;
    if (on) liveChart(el, v); else { el.innerHTML = ''; delete el.dataset.id; }
  });
}
/* ---- exchange stream ---- */
function stream() {
  const S = D.fx && D.fx.live && D.fx.live.stream, want = !!(S && liveOn() && !document.hidden);
  if (want && !LV.ws) {
    const by = Object.fromEntries(Object.entries(S.symbols).map(([s, x]) => [x.toUpperCase(), s])), ws = LV.ws = new WebSocket(S.url + Object.values(S.symbols).map(x => x + '@miniTicker').join('/'));
    ws.onmessage = e => {
      let d; try { d = JSON.parse(e.data).data; } catch (_) { return; }
      const s = d && by[d.s], p = d && +d.c;
      if (ws !== LV.ws || !s || !(p > 0)) return;
      LV.wait = 1000; LV.q[s] = {p, hi: +d.h, lo: +d.l, at: Date.now()}; quotes();
    };
    ws.onclose = () => { if (LV.ws !== ws) return; LV.ws = null; quotes(); clearTimeout(LV.timer); LV.timer = setTimeout(stream, LV.wait); LV.wait = Math.min(LV.wait * 2, 60000); };
  } else if (!want) {
    clearTimeout(LV.timer);
    if (LV.ws) { const w = LV.ws; LV.ws = null; w.close(); }
  }
  quotes();
}
/* What a live price means against the figures of the last build. Pure, so it can be checked by hand. */
function reading(v, q, today) {
  const F = v.fan, i = F.dates.indexOf(today), H = v.horizons[0], bands = ['0.5', '0.8', '0.95'].filter(b => (v.publish[H] || []).includes(b)), f = x => num(x, v.dec), out = {move: q.p / v.spot - 1};
  if (i < 0) out.range = ['Forecast for today', 'None', 'The page is too old or the day has no forecast. Rebuild the dashboard.'];
  else if (bands.length) {
    const b = bands.find(x => q.p >= F['lo' + x][i] && q.p <= F['hi' + x][i]), w = b || bands[bands.length - 1], side = q.p > F['hi' + w][i] ? 'Above' : 'Below';
    out.range = ["Against today's forecast", `${b ? 'Inside' : side} the ${Math.round(w * 100)}% range`, `${f(F['lo' + w][i])} to ${f(F['hi' + w][i])} at the daily close`];
  }
  if (v.plan) out.plan = [['Trigger for a buy', v.plan.trigger], ['Exit if that buy fails', v.plan.invalidation]].filter(x => x[1] > 0).map(([n, y]) => [n, f(y), `${pct(Math.abs(y / q.p - 1), 1)} ${y >= q.p ? 'above' : 'below'} the live price`]);
  return out;
}
function quotes() {
  const S = D.fx && D.fx.live && D.fx.live.stream, on = liveOn() && !!S;
  document.querySelectorAll('.lp').forEach(e => { const q = LV.q[e.dataset.s], ok = on && q && Date.now() - q.at < 20000; e.hidden = !ok; if (ok) e.textContent = 'live ' + num(q.p, 0); });
  document.querySelectorAll('.spot').forEach(e => {
    e.hidden = !on; if (!on || !e.offsetParent) return;
    const v = D.fx.views.find(x => x.symbol === e.dataset.s), q = LV.q[v.symbol], c = (n, b, t, k) => `<div><span>${n}</span><b class="${k || ''}">${b}</b><small>${t}</small></div>`;
    if (!q) { e.innerHTML = `<p class="mut">Connecting to ${esc(S.source)} for a live price. If nothing appears, your network may block it.</p>`; return; }
    const old = Date.now() - q.at > 20000, r = reading(v, q, new Date().toISOString().slice(0, 10)), at = new Date(q.at).toLocaleTimeString('en-GB', {timeZone: 'Asia/Jakarta'}).replace(/:/g, '.');
    e.innerHTML = c(`<i class="${old ? 'w' : 'ok'}"></i>${old ? 'Connection lost' : 'Live price'}`, num(q.p, v.dec), `${esc(S.source)}, in USDT, ${at} WIB`) + c('Since the last daily close', pct(r.move, 1, 1), `close ${num(v.spot, v.dec)} on ${day(v.history.dates[v.history.dates.length - 1])}`, tone(+r.move.toFixed(4)))
      + c('Past 24 hours', `${num(q.lo, 0)} to ${num(q.hi, 0)}`, 'low to high') + (r.range ? c(...r.range) : '') + (r.plan || []).map(x => c(...x)).join('');
  });
}
function feeds(open) { strip(); if (D.fx && D.fx.live) marketCharts(open); stream(); }
document.addEventListener('visibilitychange', () => { LV.wait = 1000; stream(); });
setInterval(quotes, 5000);          // so that a silent connection is shown as lost
