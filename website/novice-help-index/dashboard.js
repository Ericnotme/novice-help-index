/* The dated HTML doubles as a complete offline and no-script fallback. */
(() => {
  'use strict';
  const sectors = ['nasdaq', 'gold', 'cpo', 'semiconductor'];
  const asOf = document.querySelector('#asof');
  const sourceTime = document.querySelector('#source-time');
  const fetchTime = document.querySelector('#fetch-time');
  const beijingFormat = new Intl.DateTimeFormat('sv-SE', {
    timeZone:'Asia/Shanghai', year:'numeric', month:'2-digit', day:'2-digit',
    hour:'2-digit', minute:'2-digit', hourCycle:'h23'
  });
  let currentTime = Date.parse(sourceTime.dateTime);
  let currentFetch = Date.parse(fetchTime.dateTime);
  const shanghaiDate = new Intl.DateTimeFormat('sv-SE', {
    timeZone: 'Asia/Shanghai', year: 'numeric', month: '2-digit', day: '2-digit'
  });

  const validDate = value => typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value) &&
    new Date(value + 'T12:00:00Z').toJSON()?.slice(0, 10) === value;
  const range = value => Number.isFinite(value) && value >= 0 && value <= 100;
  const count = value => Number.isSafeInteger(value) && value >= 0;
  function validSector(value) {
    const d = value?.details;
    return range(value?.index) && count(d?.valid_posts) && count(d?.newbie_posts) &&
      d.newbie_posts <= d.valid_posts && range(d.newbie_ratio);
  }
  function validHistory(history, day, scores) {
    return Array.isArray(history) && history.length >= 2 && history.length <= 31 &&
      history.every((row, i) => validDate(row?.date) && row.date <= day &&
        (!i || row.date > history[i - 1].date) &&
        sectors.every(k => range(row.scores?.[k]))) &&
      history.at(-1).date === day && sectors.every(k => history.at(-1).scores[k] === scores[k].index);
  }
  function band(score) {
    if (score < 20) return ['cold', '极度冷清'];
    if (score < 40) return ['normal', '正常区间'];
    if (score < 60) return ['warm', '开始升温'];
    if (score < 75) return ['warm', '高度警惕'];
    return ['warm', '极热区间'];
  }
  function instant(value) {
    if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$/.test(value) ||
        !validDate(value.slice(0, 10))) return NaN;
    return Date.parse(value);
  }
  function showTime(element, ms) {
    if (!Number.isFinite(ms)) {
      element.removeAttribute('datetime');
      element.textContent = '未提供';
      return;
    }
    const date = new Date(ms);
    element.dateTime = date.toISOString();
    element.textContent = beijingFormat.format(date);
  }
  function update(payload) {
    const snap = payload?.latest ?? payload;
    if (!validDate(snap?.date) || snap.date > shanghaiDate.format(Date.now()) ||
        !sectors.every(k => validSector(snap.sectors?.[k]))) return;
    const reported = instant(snap.timestamp);
    if (!Number.isFinite(reported) || reported > Date.now() || reported < currentTime) return;
    const sourceDay = new Date(reported);
    if (snap.date !== beijingFormat.format(sourceDay).slice(0, 10) &&
        snap.date !== sourceDay.toISOString().slice(0, 10)) return;
    const seen = instant(snap.fetched_at);
    const collected = seen >= reported && seen <= Date.now() ? seen : NaN;
    if (reported === currentTime && (!Number.isFinite(collected) || collected <= currentFetch)) return;
    currentTime = reported;
    currentFetch = collected;
    showTime(sourceTime, reported);
    showTime(fetchTime, collected);
    const history = snap.history;
    const showHistory = validHistory(history, snap.date, snap.sectors);
    for (const key of sectors) {
      const {index, details} = snap.sectors[key];
      const card = document.querySelector('#card-' + key);
      const [style, label] = band(index);
      card.className = 'card ' + style;
      card.querySelector('[data-score]').textContent = index.toFixed(1);
      card.querySelector('[data-tag]').textContent = label;
      const trail = card.querySelector('.trail');
      trail.replaceChildren();
      trail.hidden = !showHistory;
      if (showHistory) {
        for (const {date, scores} of history) {
          const bar = document.createElement('span');
          bar.style.setProperty('--val', String(scores[key]));
          bar.title = date + ' · ' + scores[key] + ' 分';
          trail.append(bar);
        }
      }
      const row = document.querySelector('#sample-' + key);
      row.querySelector('[data-count]').textContent = details.newbie_posts + ' / ' + details.valid_posts;
      row.querySelector('[data-raw]').textContent = details.valid_posts ?
        (100 * details.newbie_posts / details.valid_posts).toFixed(1) + '%' : '—';
      row.querySelector('[data-weight]').textContent = details.newbie_ratio.toFixed(1) + '%';
    }
    const caption = document.querySelector('#trail-caption');
    caption.hidden = !showHistory;
    if (showHistory) {
      const short = date => date.slice(5).replace('-', '/');
      caption.textContent = '小柱为 ' + short(history[0].date) + '–' + short(history.at(-1).date) +
        ' 的 ' + history.length + ' 期读数，共用 0–100 分刻度。';
    }
    asOf.dateTime = snap.date;
    asOf.textContent = snap.date;
  }
  function refresh(url, mode) {
    return fetch(url, {cache:'no-cache', mode, credentials:'omit', redirect:'error'})
      .then(response => response.ok ? response.json() : null)
      .then(update).catch(() => { /* Keep the newest verified source time. */ });
  }
  refresh('./snapshot.json', 'same-origin');
  if (location.hostname === 'weijia-lab.com' || location.hostname === 'www.weijia-lab.com') {
    const checkLive = () => refresh('./updates/snapshot.json', 'same-origin');
    checkLive();
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden) checkLive();
    });
    setInterval(() => {
      if (!document.hidden) checkLive();
    }, 5 * 60 * 1000);
  }
  refresh('https://raw.githubusercontent.com/Ericnotme/novice-help-index/main/website/novice-help-index/snapshot.json', 'cors');
})();
