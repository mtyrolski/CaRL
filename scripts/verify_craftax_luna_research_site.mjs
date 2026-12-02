import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const [browser, output, origin = 'http://127.0.0.1:4179', includeBoss] = process.argv.slice(2);
if (!browser || !output || !/^http:\/\/127\.0\.0\.1:\d+$/.test(origin)) {
  throw new Error('Supply the installed Chromium binary, an output directory and the loopback origin');
}
const profile = await mkdtemp(join(tmpdir(), 'craftax-research-site-'));
const chromium = spawn(browser, [
  '--headless=new', '--remote-debugging-pipe', '--disable-background-networking', '--disable-dev-shm-usage',
  '--disable-component-update', '--no-first-run', '--no-proxy-server',
  '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1', '--user-data-dir=' + profile, 'about:blank',
], { stdio: ['ignore', 'ignore', 'pipe', 'pipe', 'pipe'] });

const pending = new Map();
const exceptions = [];
let serial = 0;
let buffer = '';
let stderr = '';
chromium.stderr.on('data', value => { stderr += value; });
chromium.on('exit', () => {
  for (const reply of pending.values()) reply.reject(new Error(stderr || 'Chromium exited'));
});
chromium.stdio[4].setEncoding('utf8');
chromium.stdio[4].on('data', data => {
  buffer += data;
  let boundary;
  while ((boundary = buffer.indexOf('\0')) >= 0) {
    const message = JSON.parse(buffer.slice(0, boundary));
    buffer = buffer.slice(boundary + 1);
    if (message.method === 'Runtime.exceptionThrown') exceptions.push(message.params.exceptionDetails.text);
    const reply = pending.get(message.id);
    if (!reply) continue;
    if (message.error) reply.reject(new Error(JSON.stringify(message.error)));
    else reply.resolve(message.result);
  }
});

function send(method, params = {}, sessionId) {
  const id = ++serial;
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error(method + ' timed out\n' + stderr)), 12_000);
    function finish(callback, value) {
      clearTimeout(timeout);
      pending.delete(id);
      callback(value);
    }
    pending.set(id, { resolve: value => finish(resolve, value), reject: value => finish(reject, value) });
    chromium.stdio[3].write(JSON.stringify({ id, method, params, sessionId }) + '\0', error => {
      if (error) pending.get(id)?.reject(error);
    });
  });
}

function check(condition, description) {
  if (!condition) throw new Error(description);
}

const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
const result = { origin, desktop: {}, mobile: {} };
try {
  await mkdir(output, { recursive: true });
  const target = await send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await send('Target.attachToTarget', { targetId: target.targetId, flatten: true });
  const call = (method, params) => send(method, params, sessionId);
  async function evaluate(expression) {
    const response = await call('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (response.exceptionDetails) throw new Error(response.exceptionDetails.exception?.description || response.exceptionDetails.text);
    return response.result.value;
  }
  async function navigate(path) {
    const url = origin + path;
    const response = await call('Page.navigate', { url });
    if (response.errorText) throw new Error(response.errorText);
    for (let i = 0; i < 120; i++) {
      if (await evaluate('document.readyState === "complete" && location.pathname === ' + JSON.stringify(new URL(url).pathname))) {
        await delay(220);
        return;
      }
      await delay(60);
    }
    throw new Error('Page did not complete: ' + url);
  }
  async function capture(name) {
    const png = await call('Page.captureScreenshot', { format: 'png' });
    await writeFile(join(output, name + '.png'), Buffer.from(png.data, 'base64'));
  }
  await call('Page.enable');
  await call('Runtime.enable');
  await call('Network.enable');
  await call('Network.setBlockedURLs', { urls: ['https://*'] });
  await call('Emulation.setDeviceMetricsOverride', { width: 1440, height: 970, deviceScaleFactor: 1, mobile: false });

  await navigate('/craftax-progress/');
  const progress = await evaluate('(async () => {' +
    ' await Promise.allSettled([...document.images].map(img => { img.loading = "eager"; return img.decode(); }));' +
    ' return {lang: document.documentElement.lang, formulas: document.querySelectorAll("math").length,' +
    ' typeset: [...document.querySelectorAll("math")].filter(m => m.getBoundingClientRect().width > 0).length,' +
    ' figures: [...document.images].filter(img => img.complete && img.naturalWidth > 0).length,' +
    ' destinations: [...document.querySelectorAll("nav a")].map(a => new URL(a.href).pathname),' +
    ' coverage: [...document.querySelectorAll("nav a")].some(a => a.hash === "#trajectory-coverage")}; })()');
  check(progress.lang === 'en-GB' && progress.formulas >= 4 && progress.typeset >= 4 && progress.figures >= 3,
        'Timeline maths, images or language are incomplete ' + JSON.stringify(progress));
  for (const route of ['/craftax-intents/', '/craftax-search/', '/craftax-replays/']) {
    check(progress.destinations.includes(route), 'Timeline is missing ' + route);
  }
  result.desktop.timeline = progress;
  await capture('desktop-timeline');
  await navigate('/craftax-progress/#route');
  const arrivals = await evaluate('(() => {' +
    ' const tiles = [...document.querySelectorAll(".floor-path li")];' +
    ' return {ticks: tiles.filter(tile => tile.querySelector("[data-pri-tick]")).map(tile => ' +
    ' [Number(tile.dataset.floor), Number(tile.querySelector("[data-pri-tick]").dataset.priTick)]),' +
    ' restored: tiles.filter(tile => tile.querySelector(".restored-arrival")).map(tile => Number(tile.dataset.floor)),' +
    ' sewers: ["astraTick", "restoredTick"].map((key,i) => Number(tiles[3].querySelector(' +
    ' i ? "[data-restored-tick]" : "[data-astra-tick]").dataset[key])),' +
    ' earlier: tiles[1].querySelector(".pri-arrival a")?.textContent,' +
    ' independent: tiles[1].querySelector("[data-live-tick]")?.textContent,' +
    ' combat: tiles[1].querySelector(\'a[href="../craftax-reset-tick-205/replay.html"]\')?.textContent,' +
    ' recovered: tiles[0].querySelector(\'a[href="../craftax-reset-tick-281/replay.html"]\')?.textContent}; })()');
  check(JSON.stringify(arrivals.ticks) === JSON.stringify([[0, 0], [1, 1075], [2, 1898]]) &&
        JSON.stringify(arrivals.restored) === JSON.stringify([3, 8]) &&
        JSON.stringify(arrivals.sewers) === JSON.stringify([2467, 2656]) && arrivals.earlier.includes('tick 170'),
        'Route cards must preserve the separate PRI paths, restored records and Astra ticks');
  result.desktop.route = arrivals;
  await capture('desktop-route');

  await navigate('/craftax-intents/');
  const intents = await evaluate('(() => {' +
    ' const stats = JSON.parse(document.querySelector("#intent-dashboard-data").textContent);' +
    ' const drop = document.querySelector("#search-floor");' +
    ' const status = document.querySelector("#search-status"); const initial = status.textContent;' +
    ' drop.selectedIndex = 1; drop.dispatchEvent(new Event("change"));' +
    ' return {lang: document.documentElement.lang, changed: initial !== status.textContent, trials: stats.search.summary.attempts,' +
    ' hits: stats.search.summary.hits, durationTrials: stats.search.durations.reduce((n, bin) => n + bin.count, 0),' +
    ' durationsVisible: !document.querySelector("#search-duration").hidden, ceiling: stats.retrieval.coverage.eligible_measured,' +
    ' roster: stats.calibration.summary.planned, ranks: stats.calibration.ranks.length,' +
    ' scalePairs: stats.search.paired_requested_scales.pairs, twoHits: stats.search.paired_requested_scales.both_hit,' +
    ' astraRecords: stats.external.filter(row => row.id === "craftax-win").length}; })()');
  check(intents.lang === 'en-GB' && intents.changed && intents.durationsVisible && intents.trials === intents.durationTrials &&
        intents.ceiling === 38 && intents.roster === 12_800 && intents.astraRecords === 1 &&
        intents.scalePairs === 555 && intents.twoHits === 317, 'Intent filters or source denominators differ');
  result.desktop.intents = intents;
  await capture('desktop-intents');
  const scaleRepair = await evaluate('(() => {' +
    ' const stats = JSON.parse(document.querySelector("#intent-dashboard-data").textContent).scale_repair;' +
    ' if (!stats) return null;' +
    ' const select = document.querySelector("#scale-repair-selector");' +
    ' const bins = () => [...document.querySelectorAll("#scale-repair-duration-table tbody tr")].map(row => ' +
    '   [...row.querySelectorAll("td")].map(cell => Number(cell.textContent)));' +
    ' const specialists = bins(); select.value = "blind_success"; select.dispatchEvent(new Event("change"));' +
    ' const blind = bins(); select.value = "relative_specialists"; select.dispatchEvent(new Event("change"));' +
    ' return {visible: !document.querySelector("#scale-repair").hidden,' +
    ' arms: document.querySelectorAll("#scale-repair-table tbody tr").length,' +
    ' hasSegmentData: Boolean(stats.segment_durations), segmentVisible: !document.querySelector("#segment-durations").hidden,' +
    ' segmentRows: document.querySelectorAll("#segment-duration-table tbody tr").length,' +
    ' segmentSelections: document.querySelectorAll("#segment-selection-table tbody tr").length,' +
    ' specialists, blind, measured: stats.fresh_probe_count, planned: stats.fresh_probe_plan}; })()');
  if (scaleRepair) {
    const { specialists, blind } = scaleRepair;
    check(scaleRepair.visible && scaleRepair.arms === 10 && specialists.length === 6 && specialists[0][0] > specialists[0][1] &&
          specialists[5][0] === 0 && specialists[5][1] === 2 && blind.every(row => row[0] === row[1]) &&
          [0, 1].every(arm => specialists.reduce((count, row) => count + row[arm], 0) === 22),
          'The repaired scale histogram or its selector differs from the scored attempts');
    result.desktop.scaleRepair = scaleRepair;
    await navigate('/craftax-intents/#scale-repair');
    await capture('desktop-scale-repair');
    if (scaleRepair.hasSegmentData) {
      check(scaleRepair.segmentVisible && scaleRepair.segmentRows === 5 && scaleRepair.segmentSelections === 8,
            'Game-phase tables differ from the offline audit');
      await navigate('/craftax-intents/#segment-durations');
      await capture('desktop-segment-durations');
    }
  }
  const gateCalibration = await evaluate(`(async () => {
    const data = JSON.parse(document.querySelector("#intent-dashboard-data").textContent).gate_calibration;
    if (!data) return null;
    const section = document.querySelector("#gate-calibration");
    const image = section.querySelector("img");
    await image.decode();
    const csv = await fetch(section.querySelector("a[download]").href).then(response => response.text());
    const rows = [...section.querySelectorAll("tbody tr")].map(row => row.textContent);
    return {visible: !section.hidden, attempts: data.rollouts, hits: data.preserved_hits, rows,
      sourceRows: csv.trim().split("\\n").length - 1, imageWidth: image.naturalWidth};
  })()`);
  if (gateCalibration) {
    check(gateCalibration.visible && gateCalibration.imageWidth > 0 && gateCalibration.attempts === 64 &&
          gateCalibration.hits === 56 && gateCalibration.sourceRows === 32 && gateCalibration.rows.length === 3 &&
          gateCalibration.rows.some(row => row.includes('15.5') && row.includes('0.679')) &&
          gateCalibration.rows.some(row => row.includes('Sewers') && row.includes('0.071')),
          'Gate calibration differs from its verified measurements');
    result.desktop.gateCalibration = gateCalibration;
    await navigate('/craftax-intents/#gate-calibration');
    await capture('desktop-gate-calibration');
  }
  const coverage = await evaluate('(() => {' +
    ' const panel = JSON.parse(document.querySelector("#intent-dashboard-data").textContent).scale_repair?.trajectory;' +
    ' if (!panel) return null;' +
    ' const filterFloor = document.querySelector("#trajectory-floor");' +
    ' const selector = document.querySelector("#trajectory-split");' +
    ' const count = () => document.querySelectorAll("#trajectory-coverage-table tbody tr").length;' +
    ' const before = count(); filterFloor.value = "8"; filterFloor.dispatchEvent(new Event("change"));' +
    ' const phases = count(); selector.value = "validation"; selector.dispatchEvent(new Event("change"));' +
    ' return {before, phases, filtered: count(), floors: new Set(panel.rows.map(row => row.floor)).size,' +
    '   coverageLink: document.querySelector("#trajectory-coverage-nav").href,' +
    '   planned: panel.planned_attempts, measured: panel.measured_attempts, witnesses: panel.verified_witnesses,' +
    '   checkedCells: panel.rows.filter(row => row.witnessed_short_and_long === true).length}; })()');
  if (coverage) {
    check(progress.coverage && coverage.before === 36 && coverage.phases === 4 && coverage.filtered === 2 &&
          coverage.floors === 9 && coverage.coverageLink === origin + '/craftax-intents/#trajectory-coverage',
          'The route to the coverage view or its floor and split filters differ');
    check(coverage.witnesses === 564 && coverage.checkedCells === 36 && coverage.planned === 1152,
          'The displayed native witness and planned attempt counts differ from the verified panel');
    result.desktop.trajectoryCoverage = coverage;
    await navigate('/craftax-intents/#trajectory-coverage');
    await capture('desktop-trajectory-coverage');
  }

  await navigate('/craftax-replays/#mines');
  const replay = await evaluate('({lang: document.documentElement.lang, frame: document.querySelector("canvas").dataset.painted,' +
    ' graph: document.querySelector("#search-graph-tab").href,' +
    ' intents: document.querySelector("#intent-dashboard-link")?.href,' +
    ' allGraphs: document.querySelector("#all-search-graphs-link")?.href})');
  check(replay.lang === 'en-GB' && replay.frame?.startsWith('mines:') &&
        replay.graph === origin + '/craftax-search/?replay=mines', 'Mines replay link or native frame differs');
  if (coverage) check(replay.intents === origin + '/craftax-intents/' && replay.allGraphs === origin + '/craftax-search/',
                      'The replay studio must link to calibration and the full graph index');
  result.desktop.replay = replay;
  await capture('desktop-replay');
  await evaluate('setTimeout(() => document.querySelector("#search-graph-tab").click(), 50)');
  await delay(600);
  const graph = await evaluate('(() => {' +
    ' const data = JSON.parse(document.querySelector("#search-graph-data").textContent);' +
    ' const run = data.trials.find(row => row.replay_id === "mines"); const slider = document.querySelector("#pop-slider");' +
    ' const waiting = document.querySelector("#queue-count"); const before = waiting.textContent;' +
    ' slider.value = slider.min; slider.dispatchEvent(new Event("input"));' +
    ' return {lang: document.documentElement.lang, waitingChanges: before !== waiting.textContent, trials: data.trials.length,' +
    ' initial: before, firstPop: waiting.textContent, pops: run.summary.pops, expectedLow: run.summary.remaining_by_u["0.25"],' +
    ' linkedPath: run.path.length}; })()');
  check(graph.lang === 'en-GB' && graph.waitingChanges && graph.pops === 533 && graph.expectedLow === 328 &&
        graph.linkedPath > 0, 'Replay-to-graph navigation or queue scrubbing differs');
  result.desktop.search = graph;
  await navigate('/craftax-search/?replay=mines');
  await capture('desktop-search');

  if (includeBoss === '--boss-status') {
    const trials = [['boss', '/craftax-boss-status/', 5, '/craftax-last-wave-status/'],
                    ['lastWave', '/craftax-last-wave-status/', 7, '/craftax-boss-status/'],
                    ['approach', '/craftax-last-wave-approach/', 7, '/craftax-last-wave-status/'],
                    ['checked', '/craftax-last-wave-checked/', 7, '/craftax-last-wave-status/'],
                    ['afterWave', '/craftax-after-luna-wave/', 7, '/craftax-last-wave-status/'],
                    ['fixed', '/craftax-last-wave-fixed/', 7, '/craftax-last-wave-status/']];
    for (const [name, path, startingHits, other] of trials) {
      await navigate(path);
      const boss = await evaluate('({lang: document.documentElement.lang, status: document.querySelector("#status").dataset.state,' +
        ' search: document.querySelector("#search").value, live: document.querySelector("#live").value,' +
        ' start: document.querySelector("#saved-hits").textContent, target: document.querySelector("#search").max,' +
        ' reset: document.querySelector("#reset-frontier").textContent, workers: document.querySelector("#workers").textContent,' +
        ' heartbeat: document.querySelector("#heartbeat").textContent, other: document.querySelector("#other-trial").href,' +
        ' startTick: document.querySelector("#start-tick").textContent, title: document.querySelector("#progress-title").textContent})');
      check(boss.lang === 'en-GB' && boss.status && boss.start === startingHits + ' of 8' && boss.target === 8 - startingHits &&
            boss.search <= boss.target && boss.live <= boss.target && boss.reset.includes('Gnomish Mines') &&
            boss.heartbeat.includes('checked') && boss.other === origin + other,
            'The page must show reset progress, saved hits and new hits as distinct counts');
      if (name === 'afterWave') check(boss.startTick === '39,433' && boss.title.includes('cleared the wave'),
                                    'Post-wave trial must identify its independently restored branch');
      result.desktop[name] = boss;
      if (name === 'boss') {
        const diagnostics = await evaluate(`(() => [...document.querySelectorAll('.journey-trials tr')]
          .filter(row => /Navigation diagnostic|Value diagnostic/.test(row.textContent))
          .map(row => [...row.cells].map(cell => cell.textContent)))()`);
        for (const [label, search] of diagnostics) {
          check(label.includes('Ordinary reset · development seed 985488435') && /\d+ \/ 96 queue pops/.test(search),
                'The active reset trials must show their shared origin and independent budget counters');
        }
        result.desktop.resetDiagnostics = diagnostics;
      }
      await capture('desktop-' + name + '-status');
    }
    await navigate('/craftax-after-luna-wave/replay.html');
    const finishReplay = await evaluate('(() => {' +
      ' const start = document.querySelector("#position").textContent;' +
      ' document.querySelector("#last").click(); return {start, end: document.querySelector("#position").textContent,' +
      '   boss: document.querySelector("#boss").textContent, applied: document.querySelector("#actual").textContent}; })()');
    check(finishReplay.start.includes('39433') && finishReplay.end.includes('39449') &&
          finishReplay.boss.includes('8 / 8') && finishReplay.applied.endsWith('DO'), 'The selected replay must show Luna’s verified final hit');
    result.desktop.finishReplay = finishReplay;
    await capture('desktop-finish-replay');
    if (result.desktop.fixed.status === 'verified_win') {
      await navigate('/craftax-last-wave-fixed/replay.html');
      const waveReplay = await evaluate('(async () => {' +
        ' const q = key => document.querySelector(key); const image = q("#image"); await image.decode();' +
        ' const start = q("#currentTick").textContent; const shield = q("#phase").dataset.state; const initial = image.src;' +
        ' q("#viewMode").click(); const glyphs = image.hidden && !q("#grid").hidden; q("#viewMode").click();' +
        ' [...document.querySelectorAll(".chapter")].find(b => b.textContent.includes("Wave cleared")).click();' +
        ' const wave = q("#currentTick").textContent; const exposed = q("#phase").dataset.state;' +
        ' q("#last").click(); await image.decode();' +
        ' return {start, shield, wave, exposed, end:q("#currentTick").textContent, boss:q("#boss").textContent,' +
        '         applied:q("#actual").textContent, strike:q("#actual .hit")?.textContent,' +
        '         pixels:image.naturalWidth, changed:initial!==image.src, glyphs}; })()');
      check(waveReplay.start.includes('39,414') && waveReplay.shield === 'shielded' && waveReplay.wave.includes('39,430') &&
            waveReplay.exposed === 'exposed' && waveReplay.end.includes('39,451') && waveReplay.boss.includes('8 / 8') &&
            waveReplay.applied.endsWith('DO') && waveReplay.strike === 'DO' &&
            waveReplay.pixels > 0 && waveReplay.changed && waveReplay.glyphs,
            'The native replay must show the live wave clear and final hit ' + JSON.stringify(waveReplay));
      result.desktop.waveReplay = waveReplay;
      await capture('desktop-last-wave-replay');
    }
    const minesCase = await evaluate('(async () => (await fetch("/craftax-mines-semantic/evidence.json")).ok)()');
    if (minesCase) {
      await navigate('/craftax-mines-semantic/replay.html');
      const replay = await evaluate(`(async () => {
        const q = key => document.querySelector(key);
        const evidence = JSON.parse(q('#trace').textContent);
        const first = q('#currentTick').textContent;
        [...document.querySelectorAll('.chapter')].find(button => button.textContent.includes('Luna chooses sleep')).click();
        const sleep = {tick: q('#currentTick').textContent, action: q('#actual').textContent};
        q('#next').click();
        const automatic = {tick: q('#currentTick').textContent, label: q('#outcome').textContent, action: q('#actual').textContent};
        q('#last').click();
        await q('#image').decode();
        const final = {tick: q('#currentTick').textContent, health: evidence.frames.at(-1).vitals.health,
          healthLabel: q('#vitals').textContent, label: q('#decisionHeading').textContent};
        return {first, sleep, automatic, final, frames: evidence.frames.length, gate: q('#boss').textContent,
          actions: evidence.live_actions, autoTicks: evidence.live_automatic_ticks, cost: q('#cost').textContent,
          pixels: q('#image').naturalWidth};
      })()`);
      check(replay.first === 'Tick 2,074' && replay.sleep.tick === 'Tick 2,094' && replay.sleep.action === 'SLEEP' &&
            replay.automatic.tick === 'Tick 2,095' && replay.automatic.label.includes('Automatic world tick') &&
            replay.automatic.action === '' && replay.final.tick === 'Tick 2,140' && replay.final.health === 0 &&
            replay.final.label === 'Death during sleep' && replay.final.healthLabel.includes('Health0') &&
            replay.frames === 67 && replay.actions === 20 && replay.autoTicks === 46 && replay.pixels > 0 &&
            replay.gate.includes('2 / 8 gate defeats') && replay.cost === 'US$0.018499082',
            'The Mines replay must preserve the separate action and clock counts ' + JSON.stringify(replay));
      result.desktop.minesCase = replay;
      await capture('desktop-mines-semantic');
      await navigate('/blog/policy-relative-intents-craftax/#sleep-in-the-mines');
      const article = await evaluate(`(() => {
        const section = document.querySelector('#sleep-in-the-mines');
        return {count: document.querySelectorAll('#sleep-in-the-mines').length, language: section.lang,
          text: section.textContent, links: [...section.querySelectorAll('a')].map(a => new URL(a.href).pathname)};
      })()`);
      check(article.count === 1 && article.language === 'en-GB' && article.text.includes('US$0.018499082') &&
            article.links.includes('/craftax-mines-semantic/replay.html') &&
            article.links.includes('/assets/pri-craftax-pilot/research-note-20261201.pdf'),
            'The article must link the exact Mines proof and updated note');
      result.desktop.minesArticle = {count: article.count, language: article.language, links: article.links};
      await capture('desktop-mines-article');
    }
    const scopedStudy = await evaluate('(async () => (await fetch("/craftax-scoped-feedback/evidence.json")).ok)()');
    if (scopedStudy) {
      await navigate('/craftax-scoped-feedback/');
      const study = await evaluate(`(async () => {
        const summary = await (await fetch('evidence.json')).json();
        const cases = [...document.querySelectorAll('section')];
        const original = cases.map(section => section.querySelector('.miss ol').textContent);
        const scoped = cases.map(section => section.querySelector('.hit ol').textContent);
        const proofs = await Promise.all([...document.querySelectorAll('.arm a')].map(a => fetch(a.href).then(r => r.json())));
        return {original, scoped, hits: summary.hits, costs: summary.settled_nanos, replies: summary.requests,
          exact: proofs.filter(proof => proof.verification_status === 'exact' && proof.new_model_requests === 0).length};
      })()`);
      check(study.hits.anchor === 0 && study.hits.scoped_feedback === 2 && study.costs === 2548054 && study.replies === 11 &&
            study.exact === 4 && study.original[0].includes('ASCEND') && study.original[1].includes('Invalid action JSON') &&
            study.scoped[0].includes('2,094–2,095') && study.scoped[0].includes('RIGHTDO') &&
            study.scoped[1].includes('Tick 15PLACE_TABLE') && study.scoped[1].includes('Tick 16MAKE_WOOD_PICKAXE'),
            'The scoped-feedback comparison must match the verified decision sequences ' + JSON.stringify(study));
      result.desktop.scopedFeedback = study;
      await capture('desktop-scoped-feedback');
      await navigate('/blog/policy-relative-intents-craftax/#scoped-feedback-measurement');
      const sectionCount = await evaluate('document.querySelectorAll("#scoped-feedback-measurement a[href=\'/craftax-scoped-feedback/\']").length');
      check(sectionCount === 1, 'The article needs exactly one link to the scoped-feedback comparison');
    }
    const scopedCalibration = await evaluate('(async () => (await fetch("/craftax-scoped-calibration/evidence.json")).ok)()');
    if (scopedCalibration) {
      await navigate('/craftax-scoped-calibration/');
      const calibration = await evaluate(`(async () => {
        const evidence = await (await fetch('evidence.json')).json();
        const proof = await (await fetch('verification.json')).json();
        const cards = [...document.querySelectorAll('.floor')];
        const visual = cards.map(card => [...card.querySelectorAll('meter')].map(bar => bar.value));
        return {floors: cards.map(card => card.id), counts: document.querySelector('.counts').textContent,
          audited: proof.attempts.length, bank: proof.bank_sha256, evidence, visual};
      })()`);
      const {evidence, visual} = calibration;
      check(evidence.fixture === false && evidence.bank_sha256 === calibration.bank &&
            evidence.audited === calibration.audited && calibration.floors.join(',') === 'floor-0,floor-1,floor-2' &&
            calibration.counts.includes(evidence.eligible + '/' + evidence.planned + ' eligible trials') &&
            visual.every((bars, i) => bars.reduce((total, bar) => total + bar, 0) === evidence.floors[i].hits) &&
            evidence.floors.every(floor => floor.pool_complete || floor.labels.every(row => row.u === null)),
            'The calibration page must match the native proof and omit ranks for incomplete pools');
      result.desktop.scopedCalibration = {eligible: evidence.eligible, audited: evidence.audited,
        hits: evidence.hits, complete: evidence.complete_pools, floors: calibration.floors};
      await capture('desktop-scoped-calibration');
    }
    const surface = await evaluate('(async () => (await fetch("/craftax-reset-iron-sword/proof.json")).ok)()');
    if (surface) {
      await navigate('/craftax-reset-iron-sword/replay.html');
      const replay = await evaluate(`(async () => {
        const q = id => document.getElementById(id);
        const proof = await (await fetch('proof.json')).json();
        const initial = q('currentTick').textContent;
        const range = document.querySelector('input[type="range"]');
        range.value = range.max;
        range.dispatchEvent(new Event('input'));
        await q('image').decode();
        return {initial, final: q('currentTick').textContent, controls: q('controlsCount').textContent,
          title: q('title').textContent, end: proof.end.tick, replayFloor: q('floor').textContent,
          inventory: q('inventory').textContent, pixelWidth: q('image').naturalWidth,
          stages: proof.stages.length, unresolved: proof.all_measured.unresolved_nanos};
      })()`);
      check(replay.initial === 'Tick 0' && replay.final === 'Tick 143' && replay.end === 143 &&
            replay.controls === '143' && replay.replayFloor.includes('Overworld') &&
            replay.inventory.includes('Sword 3') && replay.pixelWidth > 0 &&
            replay.stages === 4 && replay.unresolved === 578767200,
            'The surface replay must show the continuous independent native lineage ' + JSON.stringify(replay));
      result.desktop.ironLineage = replay;
      await capture('desktop-iron-lineage');
      await navigate('/blog/policy-relative-intents-craftax/#small-checked-effects');
      check(await evaluate('document.querySelectorAll("a[href=\'/craftax-reset-iron-sword/replay.html\']").length === 1'),
            'The article should link to the native ordinary-reset replay');
    }
    if (await evaluate('(async () => (await fetch("/craftax-actual-dungeon/proof.json")).ok)()')) {
      check(arrivals.independent?.includes('tick 176'), 'The actual adaptive entry needs its own floor tile');
      await navigate('/craftax-actual-dungeon/replay.html');
      const replay = await evaluate(`(async () => {
        const q = id => document.getElementById(id);
        const proof = await (await fetch('proof.json')).json();
        const range = document.querySelector('input[type="range"]');
        const initial = q('currentTick').textContent;
        range.value = range.max;
        range.dispatchEvent(new Event('input'));
        await q('image').decode();
        return {initial, final: q('currentTick').textContent, controls: q('controlsCount').textContent,
          endFloor: proof.end.floor, replayFloor: q('floor').textContent,
          chapter: q('chapters').textContent, pixelWidth: q('image').naturalWidth};
      })()`);
      check(replay.initial === 'Tick 0' && replay.final === 'Tick 176' && replay.controls === '176' &&
            replay.endFloor === 1 && replay.replayFloor.startsWith('Dungeon') &&
            replay.chapter.includes('Dungeon entry') && replay.pixelWidth > 0,
            'The adaptive Dungeon replay must preserve the native first descent');
      result.desktop.actualDungeon = replay;
      await capture('desktop-actual-dungeon');
    }
    if (await evaluate('(async () => (await fetch("/craftax-reset-tick-205/proof.json")).ok)()')) {
      check(arrivals.combat?.includes('tick 196'), 'The first adaptive Dungeon defeat needs its own floor tile link');
      await navigate('/craftax-reset-tick-205/replay.html');
      const replay = await evaluate(`(async () => {
        const q = id => document.getElementById(id);
        const jump = label => [...q('chapters').querySelectorAll('button')].find(button => button.textContent.includes(label)).click();
        const initial = q('currentTick').textContent;
        jump('First Dungeon orc');
        await q('image').decode();
        const combat = {tick: q('currentTick').textContent, gate: q('boss').textContent,
          hit: Boolean(q('actual').querySelector('.hit')), visible: !q('fight').hidden, pixels: q('image').naturalWidth};
        jump('Retreat to the Overworld');
        return {initial, combat, retreat: q('currentTick').textContent, floor: q('floor').textContent,
          count: q('controlsCount').textContent, gateHidden: q('fight').hidden};
      })()`);
      check(replay.initial === 'Tick 0' && replay.combat.tick === 'Tick 196' && replay.combat.visible &&
            replay.combat.gate === '1 / 8 gate defeats' && replay.combat.hit && replay.combat.pixels > 0 &&
            replay.retreat === 'Tick 205' && replay.floor.startsWith('Overworld') && replay.count === '205' && replay.gateHidden,
            'The adaptive combat replay must connect the exact defeat and independent retreat ' + JSON.stringify(replay));
      result.desktop.dungeonCombat = replay;
      await capture('desktop-dungeon-combat');
    }
    if (await evaluate('(async () => (await fetch("/craftax-reset-tick-281/proof.json")).ok)()')) {
      check(arrivals.recovered?.includes('tick 281'), 'The adaptive recovery needs its own Overworld tile link');
      await navigate('/craftax-reset-tick-281/replay.html');
      const replay = await evaluate(`(async () => {
        const q = id => document.getElementById(id);
        const proof = await (await fetch('proof.json')).json();
        const jump = label => [...q('chapters').querySelectorAll('button')].find(button => button.textContent.includes(label)).click();
        jump('Surface shelter closed');
        const build = {time: q('currentTick').textContent, action: q('actual').lastElementChild?.textContent};
        jump('Awake with recovered energy');
        await q('image').decode();
        return {build, awake: q('currentTick').textContent, heading: q('decisionHeading').textContent,
          vitals: q('vitals').textContent, controls: q('controlsCount').textContent,
          ticks: proof.all_measured.independent_ticks, pixels: q('image').naturalWidth};
      })()`);
      check(replay.build.time === 'Tick 213' && replay.build.action === 'PLACE STONE' &&
            replay.awake === 'Tick 281' && replay.heading === 'Awake with recovered energy' &&
            replay.vitals.includes('Health9') && replay.vitals.includes('Energy9') &&
            replay.controls === '214' && replay.ticks === 281 && replay.pixels > 0,
            'The recovery sprite replay must distinguish chosen actions and automatic ticks ' + JSON.stringify(replay));
      result.desktop.surfaceRecovery = replay;
      await capture('desktop-surface-recovery');
    }
    if (await evaluate('(async () => (await fetch("/craftax-reset-tick-287/proof.json")).ok)()')) {
      await navigate('/craftax-reset-tick-287/replay.html');
      const replay = await evaluate(`(() => {
        const q = id => document.getElementById(id);
        const chapter = [...q('chapters').querySelectorAll('button')].find(button => button.textContent.includes('Returned to the Dungeon'));
        chapter.click();
        return {tick: q('currentTick').textContent, floor: q('floor').textContent, gate: q('boss').textContent,
          action: q('actual').textContent, controls: q('controlsCount').textContent};
      })()`);
      check(replay.tick === 'Tick 287' && replay.floor.startsWith('Dungeon') && replay.gate === '1 / 8 gate defeats' &&
            replay.action === 'DESCEND' && replay.controls === '220',
            'The native return replay must show the one retained gate defeat');
      result.desktop.dungeonReentry = replay;
      await capture('desktop-dungeon-reentry');
      await navigate('/blog/policy-relative-intents-craftax/#small-checked-effects');
      result.desktop.rankFigure = await evaluate(`(async () => {
        const img = document.querySelector('img[src$="/rank-duration-coverage.svg"]');
        img.loading = 'eager';
        await img.decode();
        return {width: img.naturalWidth, visible: img.getBoundingClientRect().width > 0,
          dataLinks: document.querySelectorAll('a[href$="/rank-train-pools.csv"],a[href$="/rank-development.csv"]').length};
      })()`);
      check(result.desktop.rankFigure.width > 0 && result.desktop.rankFigure.visible && result.desktop.rankFigure.dataLinks === 2,
            'The local rank figure must render with both source CSV links');
    }
    const sewersFood = await evaluate('(async () => (await fetch("/craftax-sewers-fresh-food/proof.json")).ok)()');
    if (sewersFood) {
      await navigate('/craftax-sewers-fresh-food/replay.html');
      const replay = await evaluate(`(() => {
        const q = id => document.getElementById(id);
        const range = document.querySelector('input[type="range"]');
        const set = n => { range.value = n; range.dispatchEvent(new Event('input'));
          return {tick: q('currentTick').textContent, outcome: q('outcome').textContent,
            vitals: q('vitals').textContent, gate: q('boss').textContent}; };
        return {initial: set(0), blocked: set(1), food: set(2), range: range.max, cost: q('cost').textContent};
      })()`);
      check(replay.initial.tick === 'Tick 2,690' && replay.blocked.tick === 'Tick 2,691' &&
            replay.blocked.outcome.includes('1 no-op') && replay.food.tick === 'Tick 2,692' &&
            replay.food.vitals.includes('Food11') && replay.food.gate.includes('1 / 8 gate defeats') &&
            replay.range === '2' && replay.cost === 'US$0.000280594',
            'The Sewers replay must show fresh decisions, supply recovery and a separate floor gate ' + JSON.stringify(replay));
      result.desktop.sewersFood = replay;
      await capture('desktop-sewers-food');
    }
    if (await evaluate('(async () => (await fetch("/craftax-sewers-recovery/proof.json")).ok)()')) {
      await navigate('/craftax-sewers-recovery/replay.html');
      const replay = await evaluate(`(async () => {
        const q = id => document.getElementById(id);
        const proof = await (await fetch('proof.json')).json();
        const jump = label => [...q('chapters').querySelectorAll('button')].find(button => button.textContent.includes(label)).click();
        const start = q('currentTick').textContent;
        jump('Both openings closed');
        const built = q('currentTick').textContent;
        jump('Luna chooses sleep');
        const chosen = q('actual').textContent.trim();
        q('next').click();
        const automatic = q('outcome').textContent;
        jump('Awake with full health');
        await q('image').decode();
        return {start, built, chosen, automatic, awake: q('currentTick').textContent, ended: proof.recovery.outcome.final_vitals,
          pixels: q('image').naturalWidth, controls: q('controlsCount').textContent, provenance: q('provenance').parentNode.textContent};
      })()`);
      check(replay.start === 'Tick 2,692' && replay.built === 'Tick 2,702' && replay.chosen === 'SLEEP' &&
            replay.automatic.includes('Automatic world tick') && replay.awake === 'Tick 2,748' &&
            replay.ended.health === 9 && replay.pixels > 0 && replay.controls === '11' &&
            replay.provenance.includes('actual RNG before dispatch'),
            'The Sewers recovery replay must show the exact construction and guarded recovery');
      result.desktop.sewersRecovery = replay;
      await capture('desktop-sewers-recovery');
    }
  }

  await call('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  const mobileRoutes = { timeline: '/craftax-progress/', route: '/craftax-progress/#route', intents: '/craftax-intents/',
                         replay: '/craftax-replays/#grounded', search: '/craftax-search/?replay=grounded' };
  if (coverage) mobileRoutes.trajectory = '/craftax-intents/#trajectory-coverage';
  if (includeBoss === '--boss-status') Object.assign(mobileRoutes, {boss: '/craftax-boss-status/',
    lastWave: '/craftax-last-wave-status/', approach: '/craftax-last-wave-approach/', checked: '/craftax-last-wave-checked/',
    afterWave: '/craftax-after-luna-wave/', fixed: '/craftax-last-wave-fixed/', finishReplay: '/craftax-after-luna-wave/replay.html'});
  if (scaleRepair?.hasSegmentData) mobileRoutes.segments = '/craftax-intents/#segment-durations';
  if (gateCalibration) mobileRoutes.gateCalibration = '/craftax-intents/#gate-calibration';
  if (result.desktop.waveReplay) mobileRoutes.waveReplay = '/craftax-last-wave-fixed/replay.html';
  if (result.desktop.minesCase) mobileRoutes.minesCase = '/craftax-mines-semantic/replay.html';
  if (result.desktop.scopedFeedback) mobileRoutes.scopedFeedback = '/craftax-scoped-feedback/';
  if (result.desktop.scopedCalibration) mobileRoutes.scopedCalibration = '/craftax-scoped-calibration/';
  if (result.desktop.ironLineage) mobileRoutes.ironLineage = '/craftax-reset-iron-sword/replay.html';
  if (result.desktop.actualDungeon) mobileRoutes.actualDungeon = '/craftax-actual-dungeon/replay.html';
  if (result.desktop.dungeonCombat) mobileRoutes.dungeonCombat = '/craftax-reset-tick-205/replay.html';
  if (result.desktop.surfaceRecovery) mobileRoutes.surfaceRecovery = '/craftax-reset-tick-281/replay.html';
  if (result.desktop.dungeonReentry) mobileRoutes.dungeonReentry = '/craftax-reset-tick-287/replay.html';
  if (result.desktop.sewersFood) mobileRoutes.sewersFood = '/craftax-sewers-fresh-food/replay.html';
  if (result.desktop.sewersRecovery) mobileRoutes.sewersRecovery = '/craftax-sewers-recovery/replay.html';
  for (const [name, path] of Object.entries(mobileRoutes)) {
    await navigate(path);
    const dimensions = await evaluate('({width: document.documentElement.clientWidth, content: document.documentElement.scrollWidth})');
    check(dimensions.width === 390 && dimensions.content <= dimensions.width + 1, 'Mobile overflow in ' + path);
    result.mobile[name] = dimensions;
    await capture('mobile-' + name);
  }
  check(exceptions.length === 0, 'Browser reported runtime errors: ' + exceptions.join(', '));
  await writeFile(join(output, 'browser-checks.json'), JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(result));
} finally {
  chromium.kill('SIGTERM');
  await delay(300);
  await rm(profile, { recursive: true, force: true });
}
