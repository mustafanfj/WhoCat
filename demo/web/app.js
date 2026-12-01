/* WhoCat demo: every decision is computed in the browser from 512-d face embeddings.
   Sample homes come from bundle/bundle.json (demo/export_bundle.py). With demo/server.py running,
   photos you take or upload are embedded by the real models through /api/embed. */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const LETTERS = "ABCDEFGHIJKLMNOP";
  const RULE_NAME = { full: "Full door rule", naive: "Threshold only" };
  const MODEL_TITLE = { ours: "WhoCat model (ours)", petface: "PetFace model" };
  const RULE_SUB = { naive: "Plain threshold, as cat flaps ship", full: "WhoCat door rule: look-alike threshold and neighbour memory" };
  const doorName = d => [MODEL_TITLE[d.model], RULE_SUB[d.rule]];
  const PAPER = {   // 3,593 validation homes, from the paper (owner clear %, owner door camera %, look-alikes %)
    "petface|naive": [85.6, 60.4, 20.3], "ours|naive": [92.0, 86.2, 20.1],
    "petface|full": [67.7, 23.4, 0.46], "ours|full": [82.3, 64.9, 0.39],
  };
  const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

  const S = {
    bundle: null, live: false, mode: "sample", cam: "clean", memOn: true,
    doors: [{ model: "petface", rule: "naive" }, { model: "ours", rule: "full" }],
    uploads: [],
    tour: 0, board: "here",
    sample: { home: 0, enrol: [], memory: [], groups: [], visitor: null },
    mine: { enrol: [], memory: [], tests: [], strangers: [], visitor: null, labels: {}, sampleHome: {} },
    tryCam: "clean",
    // continuous camera (server-side camera or replay): see the "continuous camera" section below
    cm: { cfg: null, status: null, recs: [], byId: new Map(), since: 0, epoch: null, polling: false, started: false, timer: null, fails: 0, pin: null, rtt: 0, renderMs: 0 },
  };
  const ctx = () => (S.mode === "mine" ? S.mine : S.sample);
  const embCache = new Map();

  // ---------- maths ----------
  function decode(b64) {
    const bin = atob(b64), u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(u8.buffer);
  }
  function emb(src, model, variant) {
    const key = `${src}|${model}|${variant}`;
    if (!embCache.has(key)) {
      const rec = S.bundle.images[src] || S.uploads.find(u => u.src === src) || S.cm.byId.get(src);
      if (!rec || !rec.emb[model]) return null;
      embCache.set(key, decode(rec.emb[model][variant]));
    }
    return embCache.get(key);
  }
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const tplCache = new Map();
  function template(srcs, model) {
    const key = model + "|" + srcs.join(",");
    if (tplCache.has(key)) return tplCache.get(key);
    const d = S.bundle.dim, t = new Float32Array(d);
    for (const src of srcs) { const e = emb(src, model, "clean"); if (!e) return null; for (let i = 0; i < d; i++) t[i] += e[i]; }
    let n = 0; for (let i = 0; i < d; i++) n += t[i] * t[i];
    n = Math.sqrt(n) || 1;
    for (let i = 0; i < d; i++) t[i] /= n;
    tplCache.set(key, t);
    return t;
  }

  /* The door rule of the paper: admit if s_o > t and (with memory) s_o - max_j s_nj > m.
     The plain door has only the first check, with t set so that 1% of random cats get in. */
  function decide(src, door, cam = S.cam, c = ctx(), memOn = S.memOn) {
    const cfg = S.bundle.models[door.model];
    const enrolled = c.enrol.filter(e => e.on).map(e => e.src);
    if (!enrolled.length || !src) return null;
    const k = String(Math.min(3, enrolled.length));
    const full = door.rule === "full";
    const t = full ? cfg.t_lookalike[k] : cfg.t_random;
    const m = full ? cfg.margin[k] : null;
    const x = emb(src, door.model, cam), tpl = template(enrolled, door.model);
    if (!x || !tpl) return null;
    const so = dot(x, tpl);
    const mem = c.memory.filter(n => n.on && n.stored !== src && emb(n.stored, door.model, "clean"));
    const sims = mem.map(n => ({ n, s: dot(x, emb(n.stored, door.model, "clean")) })).sort((a, b) => b.s - a.s);
    const pass1 = so > t;
    const useMem = full && memOn && sims.length > 0 && m !== null && m !== undefined;
    let why2 = "";
    if (!full) why2 = "This door has no second check.";
    else if (!memOn) why2 = "Neighbour memory is switched off.";
    else if (!sims.length) why2 = "No neighbour remembered yet.";
    const pass2 = useMem ? so - sims[0].s > m : null;
    const open = pass1 && (pass2 === null || pass2);
    return { so, t, m, k, sims, pass1, pass2, useMem, why2, open };
  }

  // ---------- who is who ----------
  function truthOf(src) {
    if (S.mode === "mine") {
      if (S.mine.strangers.includes(src)) return { kind: "stranger", label: "a cat from another home" };
      return { kind: "upload", label: "your photo" };
    }
    const h = S.bundle.homes[S.sample.home];
    if (h.owner_visits.includes(src) || h.enrol.includes(src)) return { kind: "owner", label: "the owner" };
    const i = h.neighbours.findIndex(n => n.visits.includes(src) || n.stored === src);
    if (i >= 0) return { kind: "neighbour", label: `Neighbour ${LETTERS[i]}` };
    return { kind: "stranger", label: "a cat from another street" };
  }
  const rightCall = (kind, open) => (kind === "owner" ? open : kind === "upload" ? null : !open);
  function groups() {
    if (S.mode === "sample") return S.sample.groups;
    return [
      { key: "tests", label: "Your visitors", sub: S.mine.tests.length ? "photos you took" : "none yet", srcs: S.mine.tests },
      { key: "strangers", label: "Cats from other homes", sub: "should stay out", srcs: S.mine.strangers },
    ];
  }
  const allVisits = () => groups().flatMap(g => g.srcs);

  // ---------- homes ----------
  function setHome(i) {
    const h = S.bundle.homes[i], c = S.sample;
    c.home = i;
    c.enrol = h.enrol.map(src => ({ src, on: true }));
    c.memory = h.neighbours.map((n, j) => ({ label: `Neighbour ${LETTERS[j]}`, sub: `cat ${n.cat}`, stored: n.stored, on: true }));
    const others = S.bundle.homes.filter((_, j) => j !== i).slice(0, 3).map(o => o.owner_visits[0] || o.enrol[0]);
    c.groups = [
      { key: "owner", label: "Owner", sub: "on another day", srcs: h.owner_visits },
      ...h.neighbours.map((n, j) => ({ key: `n${j}`, label: `Neighbour ${LETTERS[j]}`, sub: "look-alike", srcs: n.visits })),
      { key: "other", label: "Other cats", sub: "random", srcs: others },
    ];
  }
  function loadHome(i) {
    setHome(i);
    S.sample.visitor = storyVisitor();
    $("#home-select").value = String(i);
    renderAll();
  }
  /* Open on the visit that makes the point: a look-alike the normal door lets in and the WhoCat door keeps out. */
  function storyVisitor() {
    const [a, b] = S.doors;
    const look = S.sample.groups.filter(g => g.key.startsWith("n")).flatMap(g => g.srcs);
    const sd = (src, dr) => decide(src, dr, S.cam, S.sample);
    const hit = look.find(src => sd(src, a).open && !sd(src, b).open);
    return hit || look[0] || S.sample.groups[0].srcs[0];
  }
  function storyHome() {
    const [a, b] = S.doors;
    let best = 0, bestScore = -1e9;
    S.bundle.homes.forEach((_, i) => {
      setHome(i);
      const h = S.bundle.homes[i];
      const own = h.owner_visits, look = h.neighbours.flatMap(n => n.visits);
      const sd = (src, dr) => decide(src, dr, "clean", S.sample).open;
      const ownIn = own.filter(s => sd(s, b)).length / Math.max(1, own.length);
      const score = ownIn * 10 - look.filter(s => sd(s, b)).length * 5 + look.filter(s => sd(s, a)).length;
      if (score > bestScore) { bestScore = score; best = i; }
    });
    return best;
  }

  // ---------- every home at once (the scoreboard and the tour) ----------
  /* Each home with all its enrolment photos and every neighbour remembered, as in the paper. */
  function decideIn(h, src, door, cam) {
    const c = { enrol: h.enrol.map(src => ({ src, on: true })), memory: h.neighbours.map((n, j) => ({ label: `Neighbour ${LETTERS[j]}`, stored: n.stored, on: true })) };
    return decide(src, door, cam, c, true).open;
  }
  const scoreCache = new Map();
  function scoreAll(door) {
    const key = door.model + door.rule;
    if (scoreCache.has(key)) return scoreCache.get(key);
    const r = { own: 0, ownDoor: 0, look: 0, nOwn: 0, nLook: 0 };
    S.bundle.homes.forEach(h => {
      h.owner_visits.forEach(v => { r.nOwn++; r.own += decideIn(h, v, door, "clean"); r.ownDoor += decideIn(h, v, door, "door"); });
      h.neighbours.forEach(n => n.visits.forEach(v => { r.nLook++; r.look += decideIn(h, v, door, "clean"); }));
    });
    scoreCache.set(key, r);
    return r;
  }
  function findVisit(kind, test) {
    for (let i = 0; i < S.bundle.homes.length; i++) {
      const h = S.bundle.homes[i];
      const vis = kind === "owner" ? h.owner_visits : h.neighbours.flatMap(n => n.visits);
      const hit = vis.find(v => test(h, v));
      if (hit) return { home: i, visitor: hit };
    }
    return null;
  }
  const PF = m => ({ model: m, rule: "naive" }), FULL = m => ({ model: m, rule: "full" });
  function buildScenes() {
    const pn = scoreAll(PF("petface")), on = scoreAll(PF("ours")), pf = scoreAll(FULL("petface")), of = scoreAll(FULL("ours"));
    const homes = S.bundle.homes.length;
    const look = findVisit("look", (h, v) => decideIn(h, v, PF("petface"), "clean") && decideIn(h, v, PF("ours"), "clean") && !decideIn(h, v, FULL("ours"), "clean"))
      || findVisit("look", () => true);
    const ownClean = findVisit("owner", (h, v) => !decideIn(h, v, FULL("petface"), "clean") && decideIn(h, v, FULL("ours"), "clean"));
    const ownDoor = findVisit("owner", (h, v) => !decideIn(h, v, FULL("petface"), "door") && decideIn(h, v, FULL("ours"), "door"))
      || findVisit("owner", (h, v) => decideIn(h, v, FULL("ours"), "door"));
    const P = S.paper = PAPER;
    return [
      { title: "A plain threshold lets look-alikes in",
        body: `A normal cat flap opens when the visitor looks enough like the owner. This visitor is a neighbour's look-alike cat, and both face models let it in. Across these ${homes} homes that happens on ${pn.look} of ${pn.nLook} look-alike visits with PetFace's model and ${on.look} with ours, so a better model alone is not enough.`,
        doors: [PF("petface"), PF("ours")], cam: "clean", at: look },
      { title: "Our door rule keeps the look-alike out",
        body: `Same model, two rules. The WhoCat door uses a threshold tuned on look-alike cats, and remembers the neighbours it has turned away: a visitor must look more like the owner than like any of them. The look-alike fails both checks. Look-alikes let in across these homes: ${of.look} of ${of.nLook}.`,
        doors: [PF("ours"), FULL("ours")], cam: "clean", at: look },
      { title: "With the same strict rule, our model still lets the owner in",
        body: `Now both doors use the WhoCat rule, so only the face model differs. A strict rule only helps if the owner still gets in. This is the owner coming home: PetFace's model locks it out, ours opens. Owner let in: ${of.own} of ${of.nOwn} with ours against ${pf.own} with PetFace's, and ${P["ours|full"][0]}% against ${P["petface|full"][0]}% on 3,593 validation homes.`,
        doors: [FULL("petface"), FULL("ours")], cam: "clean", at: ownClean },
      { title: "At the door camera the gap grows",
        body: `A door camera is blurry, dim and close. Our model was trained with photos degraded like this; PetFace's was not. Owner let in from the door camera: ${of.ownDoor} of ${of.nOwn} with ours, ${pf.ownDoor} with PetFace's, and ${P["ours|full"][1]}% against ${P["petface|full"][1]}% on 3,593 validation homes.`,
        doors: [FULL("petface"), FULL("ours")], cam: "door", at: ownDoor },
      { title: "Try it with your own cat",
        body: S.live
          ? "Open “Try your cat” above. Enrol three photos of a cat, then photograph visitors: the same cat on another day, or a different cat. Both models score every new photo live, and a different cat can be remembered as a neighbour."
          : "“Try your cat” needs the live server with the models (demo/README.md). Until then, pick any visitor below and compare the doors yourself.",
        doors: [FULL("petface"), FULL("ours")], cam: "clean", at: ownClean || look },
    ];
  }
  let SCENES = [];
  function applyScene(i) {
    S.tour = i;
    const sc = SCENES[i];
    S.doors = sc.doors.map(d => ({ ...d }));
    S.cam = sc.cam;
    setSegValue("#cam-seg", S.cam);
    S.mode = sc.mine ? "mine" : "sample";
    setSegValue("#mode-seg", S.mode);
    if (sc.at) {
      setHome(sc.at.home);
      S.sample.visitor = sc.at.visitor;
      $("#home-select").value = String(sc.at.home);
    }
    renderAll();
  }
  function renderTour() {
    if (!S.hasSamples) return;
    const sc = SCENES[S.tour];
    $("#tour-count").textContent = `Scene ${S.tour + 1} of ${SCENES.length}`;
    $("#tour-title").textContent = sc.title;
    $("#tour-body").textContent = sc.body;
    $("#tour-prev").disabled = S.tour === 0;
    $("#tour-next").textContent = S.tour === SCENES.length - 1 ? "Start again" : "Next";
    const dots = $("#tour-dots"); dots.replaceChildren();
    SCENES.forEach((x, i) => {
      const b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "tab");
      b.setAttribute("aria-selected", String(i === S.tour)); b.setAttribute("aria-label", x.title);
      b.addEventListener("click", () => applyScene(i));
      dots.append(b);
    });
  }

  function renderBoard() {
    if (!S.hasSamples) S.board = "paper";
    const rows = [PF("petface"), PF("ours"), FULL("petface"), FULL("ours")];
    const here = S.board === "here";
    const body = $("#board-body"); body.replaceChildren();
    const cur = S.doors.map(d => d.model + d.rule);
    const best = col => {
      const vals = rows.map(r => val(r, col));
      return col === 2 ? Math.min(...vals) : Math.max(...vals);
    };
    function val(r, col) {
      if (!here) return PAPER[`${r.model}|${r.rule}`][col];
      const x = scoreAll(r);
      return [x.own / x.nOwn, x.ownDoor / x.nOwn, x.look / x.nLook][col] * 100;
    }
    function cell(r, col) {
      if (!here) return `${PAPER[`${r.model}|${r.rule}`][col]}%`;
      const x = scoreAll(r);
      return [`${x.own}/${x.nOwn}`, `${x.ownDoor}/${x.nOwn}`, `${x.look}/${x.nLook}`][col];
    }
    rows.forEach(r => {
      const tr = document.createElement("tr");
      if (cur.includes(r.model + r.rule)) tr.setAttribute("aria-current", "true");
      if (r.model === "ours" && r.rule === "full") tr.className = "ours";
      const bad = col => (col === 2 ? val(r, 2) > 5 : false);
      tr.innerHTML = `<td>${MODEL_TITLE[r.model]}</td><td>${r.rule === "full" ? "WhoCat door rule" : "Plain threshold"}</td>` +
        [0, 1, 2].map(col => `<td class="num ${val(r, col) === best(col) ? "best" : ""} ${bad(col) ? "bad" : ""}">${cell(r, col)}</td>`).join("");
      body.append(tr);
    });
    const pf = here ? scoreAll(FULL("petface")) : null, of = here ? scoreAll(FULL("ours")) : null;
    $("#board-sub").textContent = here
      ? `Every visit to the ${S.bundle.homes.length} sample homes, counted by the page. Rows in use by the two doors above are marked.`
      : "From the paper: 3,593 validation homes, each visited by its owner and three look-alike neighbours.";
    $("#board-take").innerHTML = here
      ? `A plain threshold lets look-alikes in with either model. With the WhoCat rule both keep them out, and <b>our model lets the owner in ${of.own} of ${of.nOwn} times against ${pf.own}</b>, and ${of.ownDoor} against ${pf.ownDoor} at the door camera.`
      : `A plain threshold lets in about one look-alike visit in five with either model. With the WhoCat rule both keep them out, and <b>our model lets the owner in 82.3% of the time against 67.7%</b>, and 64.9% against 23.4% at the door camera.`;
  }

  // ---------- rendering ----------
  const imgUrl = (src, cam = "clean") => {
    const up = S.uploads.find(u => u.src === src);
    if (up) return cam === "door" ? up.doorUrl : up.dataUrl;
    const path = cam === "door" && S.bundle.hasDoorImages ? src.replace(/^img\//, "img_door/") : src;
    const im = window.WHOCAT_IMAGES;
    return im ? im[path] || im[src] : "bundle/" + path;
  };

  function renderMode() {
    const mine = S.mode === "mine";
    $("#try").hidden = !mine;
    $$(".sample-only").forEach(el => (el.hidden = mine));
    $("#try-live").hidden = !S.live;
    $("#try-off").hidden = S.live;
    $(".scope").hidden = mine || !S.hasSamples;
    $("#tour").hidden = !S.hasSamples || (mine && !(SCENES[S.tour] && SCENES[S.tour].mine));
    const h = S.bundle.homes[S.sample.home];
    $("#crumb").textContent = mine ? "Try your cat" : h ? `Example homes / ${h.name}` : "Example homes";
    const src = $("#source");
    src.className = "source " + (mine ? (S.live ? "live" : "off") : "saved");
    src.textContent = !mine
      ? "Saved embeddings: these cats were scored by the trained models in advance. The page recalculates the decisions; no model runs here."
      : !S.live ? "No models connected: this page cannot read new photos."
      : S.liveModels && !S.liveModels.includes("petface") ? "Live model inference on this computer: WhoCat only (PetFace's model is not installed)."
      : "Live model inference: both models run on this computer for every new photo.";
    if (!S.hasSamples) return;
    $("#visits-sub").textContent = `Cat ${h.owner} lives here and ${h.neighbours.length} look-alike neighbour${h.neighbours.length > 1 ? "s" : ""} come by. All are PetFace validation cats the models never trained on.`;
  }

  // ---------- try your cat: three enrolment photos, visitors, neighbour memory ----------
  const TRY_DOORS = [{ model: "petface", rule: "full" }, { model: "ours", rule: "full" }];
  const TRY_NAME = { petface: "PetFace", ours: "WhoCat" };
  const STEPS = ["enrol", "visit", "result"];
  const fmt3 = v => { const s = v.toFixed(3); return s.startsWith("-") ? "−" + s.slice(1) : s; };
  const signed3 = v => (v >= 0 ? "+" : "−") + fmt3(Math.abs(v));
  const isSample = src => !!S.bundle.images[src];
  const upload = src => S.uploads.find(u => u.src === src);
  const installed = model => !S.liveModels || S.liveModels.includes(model);
  /* Ground truth for a try-tab visitor: only what the presenter says, or a cat from another example home. */
  function tryLabel(src) {
    if (isSample(src)) return "other";
    return S.mine.labels[src] || null;
  }
  const tryReady = () => S.mine.enrol.length === 3;
  function tryDecide(src, door, cam = S.tryCam) {
    if (!tryReady()) return null;
    return decide(src, door, cam, S.mine, true);
  }

  function renderTry() {
    if (S.mode !== "mine" || !S.live) return;
    const c = S.mine, n = c.enrol.length, ready = n === 3;
    const step = !ready ? 0 : !c.visitor ? 1 : 2;
    $$("#try-steps li").forEach(li => {
      const i = STEPS.indexOf(li.dataset.step);
      li.dataset.state = i < step ? "done" : i === step ? "current" : "todo";
      if (i === step) li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
    });

    // step 1: enrolment, exactly three photos
    const prog = $("#enrol-progress");
    prog.textContent = ready ? "Ready" : `${n} of 3`;
    prog.classList.toggle("ready", ready);
    const slots = $("#enrol-slots"); slots.replaceChildren();
    for (let i = 0; i < 3; i++) {
      const e = c.enrol[i], u = e && upload(e.src);
      const slot = document.createElement("div");
      slot.className = "eslot" + (e ? (e.src === c.lastAdded ? " fresh" : "") : i === n ? " next" : " empty");
      if (e) {
        slot.innerHTML = `<button class="inspect-crop" type="button" aria-label="Inspect original and crop for enrolment photo ${i + 1}"><img src="${imgUrl(e.src)}" alt="Enrolment photo ${i + 1}"></button><span class="eslot-n">${i + 1}</span>
          <span class="eslot-tag ${u && u.found ? "" : "warn"}">${u && u.found ? "face found" : "centre crop"}</span>
          <button class="icon-btn on-img" type="button" aria-label="Remove enrolment photo ${i + 1}"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 5l10 10M15 5 5 15"/></svg></button>`;
        $(".inspect-crop", slot).addEventListener("click", () => { if (pendingCrop) return toast("Retry or discard the pending photo first."); showCropReview(u, "enrol"); $("#crop-review").scrollIntoView({ block: "nearest" }); });
        $(".icon-btn", slot).addEventListener("click", () => { c.enrol.splice(i, 1); renderAll(); });
      } else {
        slot.innerHTML = `<span class="eslot-n">${i + 1}</span><span class="eslot-empty">${i === n ? "Next photo" : "Photo " + (i + 1)}</span>`;
      }
      slots.append(slot);
    }
    c.lastAdded = null;
    $$('#enrol-btns [data-capture], #enrol-btns [data-upload]').forEach(b => {
      (b.tagName === "INPUT" ? b.closest("label") : b).classList.toggle("disabled", ready);
      b.disabled = ready;
    });

    // step 2: the visitor
    $("#visit-card").classList.toggle("locked", !ready);
    $$('#try-visit-btns [data-capture], #try-visit-btns [data-upload]').forEach(b => {
      (b.tagName === "INPUT" ? b.closest("label") : b).classList.toggle("disabled", !ready);
      b.disabled = !ready;
    });
    $("#visit-hint").textContent = ready
      ? "Photograph the resident cat on another day, or a different cat. Both models compare the visitor with the resident template."
      : `Enrol three photos of the resident cat first (${n} of 3 so far).`;
    const v = c.visitor, img = $("#try-visit-img"), u = v && upload(v);
    img.hidden = !v; $("#try-visit-empty").hidden = !!v;
    $("#try-visit-empty").textContent = ready ? "No visitor yet" : "Waiting for enrolment";
    if (v) { img.src = imgUrl(v, S.tryCam); img.alt = u?.found === false ? "Centre-crop fallback scored by the models" : "Visitor crop scored by the models"; }
    const door = S.tryCam === "door";
    const exactDoor = !!u || S.bundle.hasDoorImages;
    setFrameNote($(".try-visitor .visit-frame"), !!v && door && !exactDoor);
    $("#try-visit-cap").textContent = !v ? "" : u
      ? (u.found ? "Detector found a cat face. " : "No cat face detected: centre-crop fallback. ") + (door ? "Simulated door-camera crop scored." : "Clear crop scored.")
      : `Cat from ${c.sampleHome[v] || "another example home"} (saved embeddings).`;
    $("#try-cam").hidden = !v;

    $("#try-doors").replaceChildren(...TRY_DOORS.map(tryDoorCard));
    renderTryTruth();
    renderTryStrips();
    renderTryMemory();
    if (!pendingCrop && v && !u) $("#crop-review").hidden = true;
    if (!pendingCrop && u && reviewPurpose === "visit") showCropReview(u, "visit", false, S.tryCam);
    renderLive();
  }

  function tryDoorCard(door) {
    const c = S.mine, v = c.visitor, ours = door.model === "ours";
    const el = document.createElement("article");
    el.className = "door-card try-door" + (ours ? " ours" : "");
    const head = `<header><h3>${TRY_NAME[door.model]}</h3><p>${S.bundle.models[door.model].detail}, full door rule</p></header>`;
    const idle = (msg, note = "") => { el.innerHTML = `${head}<div class="dverdict idle"><span class="dicon">${MARK.skip}</span><span>${msg}</span></div>${note ? `<p class="cnote flush">${note}</p>` : ""}`; return el; };
    if (!installed(door.model)) return idle("Model not installed", "PetFace's released cat model is not on this server, so this side has no result. To add it, save it as checkpoints/petface/cat.pt and restart the server.");
    if (!tryReady()) return idle("Waiting for three enrolment photos");
    if (!v) return idle("Waiting for a visitor");
    const d = tryDecide(v, door);
    if (!d) return idle("No score for this photo", "This model has no embedding for this photo.");
    const fallback = upload(v)?.found === false;
    const label = fallback ? null : tryLabel(v);
    const right = label === null ? null : label === "resident" ? d.open : !d.open;
    const outcome = right === null ? ""
      : label === "resident" ? (d.open ? "Right: the resident cat gets in." : "Wrong: the resident cat is kept out.")
      : d.open ? "Wrong: a different cat gets in." : "Right: a different cat stays out.";
    const top = d.sims[0], diff = top ? d.so - top.s : 0;
    const c1 = clamp(d.so, 0, 1), t1 = clamp(d.t, 0, 1), half = 0.5;
    const c2 = d.useMem ? clamp(diff, -half, half) : 0, t2 = d.useMem ? clamp(d.m, -half, half) : 0;
    const why2 = !c.memory.length ? "No neighbour memory yet."
      : !d.sims.length ? "The only remembered neighbour is this same photo, so it is not compared with itself. Test a new photo of that cat."
      : "";
    el.innerHTML = `${head}
      <div class="dverdict ${d.open ? "open" : "closed"}"><span class="dicon">${d.open ? MARK.enter : MARK.lock}</span>
        <span class="dsentence">${fallback ? "Centre-crop comparison only: " + (d.open ? "above door checks." : "below door checks.") : d.open ? "Accepted as the resident cat — door opens." : "Not accepted as the resident cat — door stays closed."}</span></div>
      ${right === null ? "" : `<p class="doutcome ${right ? "right" : "wrong"}"><span class="omark">${right ? MARK.pass : MARK.fail}</span>${outcome}</p>`}
      <div class="dcheck">
        <div class="dcheck-head"><span class="cmark" data-state="${d.pass1 ? "pass" : "fail"}">${d.pass1 ? MARK.pass : MARK.fail}</span><span class="cname">Resident similarity vs threshold</span><span class="cval">${fmt3(d.so)} ${d.pass1 ? "&gt;" : "≤"} ${fmt3(d.t)}</span></div>
        <div class="bar"><span class="bar-fill" data-state="${d.pass1 ? "pass" : "fail"}" style="transform:scaleX(${c1})"></span><span class="bar-tick" style="left:${t1 * 100}%"></span></div>
        <p class="cnote">Similarity to the resident template must be above ${fmt3(d.t)}, this model's threshold for three enrolment photos, tuned on look-alike cats.</p>
      </div>
      <div class="dcheck ${d.useMem ? "" : "skipped"}">
        <div class="dcheck-head"><span class="cmark" data-state="${d.pass2 === null ? "skip" : d.pass2 ? "pass" : "fail"}">${d.pass2 === null ? MARK.skip : d.pass2 ? MARK.pass : MARK.fail}</span><span class="cname">Resident vs closest neighbour</span><span class="cval">${d.useMem ? `${signed3(diff)} ${d.pass2 ? "&gt;" : "≤"} ${signed3(d.m)}` : "not checked"}</span></div>
        ${d.useMem ? `<div class="bar centred"><span class="bar-mid"></span><span class="bar-fill" data-state="${d.pass2 ? "pass" : "fail"}" style="${c2 >= 0 ? "left:50%;transform-origin:left center" : "left:0;transform-origin:right center"};transform:scaleX(${Math.abs(c2) / half})"></span><span class="bar-tick" style="left:${(0.5 + t2) * 100}%"></span></div>` : ""}
        <p class="cnote">${d.useMem ? `Resident ${fmt3(d.so)} minus ${top.n.label} ${fmt3(top.s)} is ${signed3(diff)}. It must be above the margin ${signed3(d.m)}.` : why2}</p>
      </div>`;
    return el;
  }

  function renderTryTruth() {
    const c = S.mine, v = c.visitor, box = $("#try-truth"); box.replaceChildren();
    if (!v || !tryReady()) return;
    if (upload(v)?.found === false) {
      box.textContent = "No cat face was detected. These fallback scores do not confirm a cat or its identity. Retry with a clearer face photo before remembering a neighbour.";
      return;
    }
    const remembered = c.memory.find(n => n.stored === v);
    const label = tryLabel(v);
    const p = document.createElement("p");
    if (isSample(v)) {
      p.innerHTML = "This cat is from the example homes, so it is known <b>not</b> to be your cat.";
      box.append(p);
    } else {
      p.innerHTML = "The page cannot know who this is. <b>Who was it, really?</b>";
      const g = document.createElement("div"); g.className = "seg small"; g.setAttribute("role", "radiogroup"); g.setAttribute("aria-label", "Who was the visitor");
      g.innerHTML = `<button role="radio" data-value="resident">The resident cat</button><button role="radio" data-value="other">A different cat</button>`;
      $$("button", g).forEach(b => {
        b.setAttribute("aria-checked", String(label === b.dataset.value));
        b.tabIndex = label === b.dataset.value || (!label && b.dataset.value === "resident") ? 0 : -1;
        b.addEventListener("click", () => {
          c.labels[v] = b.dataset.value;
          if (b.dataset.value === "resident" && remembered) forget(v);
          renderTry();
        });
      });
      box.append(p, g);
    }
    if (label === "other") {
      const b = document.createElement("button"); b.type = "button"; b.className = "btn" + (remembered ? "" : " primary");
      b.textContent = remembered ? `Forget ${remembered.label}` : "Remember as a neighbour";
      b.addEventListener("click", () => {
        if (remembered) { forget(v); toast("Forgotten. The neighbour check no longer uses this cat."); }
        else {
          c.memory.push({ label: "", sub: isSample(v) ? "from the example homes" : "from your photos", stored: v, on: true });
          relabel();
          toast(`Remembered as ${c.memory[c.memory.length - 1].label}. Now test a new photo of that cat.`);
        }
        renderTry();
      });
      box.append(b);
      if (remembered) {
        const q = document.createElement("p"); q.className = "hint";
        q.textContent = `Next: photograph ${remembered.label} again. The new photo is compared with the resident and with this remembered one.`;
        box.append(q);
      }
    }
  }
  const relabel = () => S.mine.memory.forEach((n, j) => (n.label = `Neighbour ${LETTERS[j]}`));
  function forget(src) { S.mine.memory = S.mine.memory.filter(n => n.stored !== src); relabel(); }

  function tryThumb(src, onPick) {
    const c = S.mine;
    const ds = TRY_DOORS.map(dr => (installed(dr.model) ? tryDecide(src, dr) : null));
    const label = tryLabel(src), mem = c.memory.find(n => n.stored === src);
    const b = document.createElement("button"); b.type = "button"; b.className = "thumb-btn";
    if (src === c.visitor) b.setAttribute("aria-current", "true");
    const fallback = upload(src)?.found === false;
    const word = d => (d ? (fallback ? "fallback comparison " + (d.open ? "passes" : "fails") : d.open ? "accepted" : "not accepted") : "no result");
    b.setAttribute("aria-label", `Visitor${mem ? ", " + mem.label : ""}: PetFace ${word(ds[0])}, WhoCat ${word(ds[1])}`);
    const dot = d => (d ? (d.open ? "open" : "closed") : "none");
    const tag = fallback ? "centre crop" : mem ? mem.label.replace("Neighbour ", "N ") : label === "resident" ? "resident" : label === "other" && !isSample(src) ? "other cat" : "";
    b.innerHTML = `<img src="${imgUrl(src, S.tryCam)}" alt="" loading="lazy" decoding="async">${tag ? `<span class="tag">${tag}</span>` : ""}<span class="dots" aria-hidden="true"><i class="${dot(ds[0])}"></i><i class="${dot(ds[1])}"></i></span>`;
    b.addEventListener("click", onPick);
    return b;
  }
  function renderTryStrips() {
    const c = S.mine, ready = tryReady();
    const hist = $("#try-history"); hist.replaceChildren();
    if (ready && c.tests.length) {
      hist.innerHTML = `<p class="strip-label"><b>Visitors this session</b> Pick one to see it again. Dots under each photo: PetFace, then WhoCat. <span class="lg open"></span>accepted <span class="lg closed"></span>not accepted</p><div class="pick-thumbs"></div>`;
      c.tests.forEach(src => $(".pick-thumbs", hist).append(tryThumb(src, () => { c.visitor = src; reviewPurpose = "visit"; renderTry(); })));
    }
    const sam = $("#try-samples"); sam.replaceChildren();
    if (ready && S.hasSamples) {
      sam.innerHTML = `<p class="strip-label"><b>No second cat at hand?</b> Use a cat from the example homes as a visitor. These use their saved embeddings.</p><div class="pick-thumbs"></div>`;
      c.strangers.forEach(src => {
        const b = document.createElement("button"); b.type = "button"; b.className = "thumb-btn";
        b.setAttribute("aria-label", "Use this cat from the example homes as a visitor");
        b.innerHTML = `<img src="${imgUrl(src)}" alt="" loading="lazy" decoding="async">`;
        b.addEventListener("click", () => {
          if (!c.tests.includes(src)) c.tests.unshift(src);
          c.visitor = src; reviewPurpose = "visit"; renderTry(); scrollToResult();
        });
        $(".pick-thumbs", sam).append(b);
      });
    }
  }
  function renderTryMemory() {
    const c = S.mine, ul = $("#try-memory"); ul.replaceChildren();
    if (!c.memory.length) {
      ul.innerHTML = '<li class="hint">No neighbour memory yet. After a visitor, choose “A different cat”, then “Remember as a neighbour”.</li>';
      return;
    }
    c.memory.forEach(n => {
      const li = document.createElement("li");
      li.innerHTML = `<img src="${imgUrl(n.stored)}" alt=""><div><p class="name">${n.label}</p><p class="sub">${n.sub}</p></div>
        <button class="btn" type="button">Forget</button>`;
      $("button", li).addEventListener("click", () => { forget(n.stored); renderTry(); });
      ul.append(li);
    });
  }
  function scrollToResult() { $("#visit-card").scrollIntoView({ behavior: reduced() ? "auto" : "smooth", block: "start" }); }
  function resetTry() {
    liveReset();
    const mineSrcs = new Set([...S.mine.enrol.map(e => e.src), ...S.mine.tests]);
    S.uploads = S.uploads.filter(u => !mineSrcs.has(u.src));
    for (const k of [...embCache.keys()]) if (k.startsWith("upload-")) embCache.delete(k);
    Object.assign(S.mine, { enrol: [], memory: [], tests: [], labels: {}, visitor: null });
    pendingCrop = null; $("#crop-review").hidden = true;
    S.tryCam = "clean"; setSegValue("#try-cam", "clean");
    renderAll();
    $("#try").scrollIntoView({ behavior: reduced() ? "auto" : "smooth", block: "start" });
    toast("Session reset. Enrol three new photos to start again.");
  }
  function setFrameNote(frame, on) {
    let n = $(".frame-note", frame);
    if (!on) { if (n) n.remove(); return; }
    if (!n) { n = document.createElement("p"); n.className = "frame-note"; frame.append(n); }
    n.textContent = "Clear photo shown. The door-camera copy that was scored is not in this bundle; the scores use its saved embedding.";
  }

  function renderFaces() {
    const c = ctx();
    const stack = $("#owner-stack"); stack.replaceChildren();
    const enrolled = c.enrol.filter(e => e.on);
    enrolled.forEach((e, i) => {
      const im = document.createElement("img"); im.src = imgUrl(e.src); im.alt = ""; im.style.setProperty("--i", i); stack.append(im);
    });
    stack.style.setProperty("--n", Math.max(1, enrolled.length));
    stack.classList.toggle("empty", !enrolled.length);
    $("#owner-cap").textContent = enrolled.length ? `${enrolled.length} photo${enrolled.length > 1 ? "s" : ""} averaged` : "not enrolled yet";

    const img = $("#visit-img"), empty = $("#visit-empty");
    const v = c.visitor;
    img.hidden = !v; empty.hidden = !!v;
    if (!v) {
      empty.textContent = S.mode === "mine" && !S.live ? "Needs the live server" : !enrolled.length ? "Enrol your cat first" : "Photograph a visitor below";
      $("#visit-cap").textContent = "nobody yet";
      setFrameNote($("#visit-frame"), false);
    } else {
      const url = imgUrl(v, S.cam);
      if (img.dataset.src !== url) {
        if (!reduced()) img.classList.add("swap");
        const done = () => requestAnimationFrame(() => img.classList.remove("swap"));
        img.onload = done; img.onerror = done;
        img.src = url; img.dataset.src = url;
      }
      img.alt = `Visitor at the door: ${truthOf(v).label}`;
      $("#visit-cap").textContent = S.cam !== "door" ? "clear photo"
        : S.uploads.some(u => u.src === v) || S.bundle.hasDoorImages ? "as the door camera sees it" : "door camera: clear photo shown";
      setFrameNote($("#visit-frame"), S.cam === "door" && !S.uploads.some(u => u.src === v) && !S.bundle.hasDoorImages);
    }

    const d = v && decide(v, S.doors[1]);
    const top = d && d.sims[0];
    const nImg = $("#neigh-img");
    $("#neigh-empty").hidden = !!top; nImg.hidden = !top;
    if (top) { nImg.src = imgUrl(top.n.stored); nImg.alt = top.n.label; }
    $("#neigh-name").textContent = top ? top.n.label : "Closest neighbour";
  }

  const MARK = {
    pass: '<svg viewBox="0 0 16 16"><path d="M4 8.5l2.5 2.5L12 5.5"/></svg>',
    fail: '<svg viewBox="0 0 16 16"><path d="M5 5l6 6M11 5l-6 6"/></svg>',
    skip: '<svg viewBox="0 0 16 16"><path d="M5 8h6"/></svg>',
    enter: '<svg viewBox="0 0 16 16"><path d="M2.5 8h7M7 5l3 3-3 3M12.5 3v10"/></svg>',
    lock: '<svg viewBox="0 0 16 16"><rect x="3.5" y="7" width="9" height="6.5" rx="1.5"/><path d="M5.5 7V5.2a2.5 2.5 0 0 1 5 0V7"/></svg>',
  };
  function doorCard(door, i) {
    const v = ctx().visitor, d = v && decide(v, door);
    const [name, sub] = doorName(door);
    const el = document.createElement("article");
    el.className = "door-card" + (i === 1 ? " ours" : "");
    if (!d) {
      const missing = S.live && S.liveModels && !S.liveModels.includes(door.model) && S.mode === "mine";
      el.innerHTML = `<header><h3>${name}</h3><p>${sub}</p></header><div class="dverdict idle"><span class="dicon">${MARK.skip}</span><span>${missing ? "Model not installed on this server" : "Waiting for a visitor"}</span></div>${missing ? '<p class="cnote" style="margin:0">PetFace\'s released cat model is optional: see the README to add it.</p>' : ""}`;
      return el;
    }
    const truth = truthOf(v), right = rightCall(truth.kind, d.open);
    const top = d.sims[0], diff = top ? d.so - top.s : 0;
    const c1 = clamp(d.so, 0, 1), t1 = clamp(d.t, 0, 1);
    const half = 0.5, c2 = d.useMem ? clamp(diff, -half, half) : 0, t2 = d.useMem ? clamp(d.m, -half, half) : 0;
    const outcome = right === null ? (d.open ? "It thinks this is your cat." : "It does not think this is your cat.")
      : truth.kind === "owner" ? (d.open ? "Right: the owner is home." : "Wrong: the owner is locked out.")
      : d.open ? (truth.kind === "neighbour" ? "Wrong: a look-alike got in." : "Wrong: a stranger got in.") : "Right: kept out.";
    el.innerHTML = `
      <header><h3>${name}</h3><p>${sub}</p></header>
      <div class="dverdict ${d.open ? "open" : "closed"}"><span class="dicon">${d.open ? MARK.enter : MARK.lock}</span><span>${d.open ? "Opens" : "Stays closed"}</span></div>
      <p class="doutcome ${right === null ? "" : right ? "right" : "wrong"}">${right === null ? "" : `<span class="omark">${right ? MARK.pass : MARK.fail}</span>`}${outcome}</p>
      <div class="dcheck">
        <div class="dcheck-head"><span class="cmark" data-state="${d.pass1 ? "pass" : "fail"}">${d.pass1 ? MARK.pass : MARK.fail}</span><span class="cname">Looks like the owner</span><span class="cval">${fmt(d.so)} ${d.pass1 ? "&gt;" : "≤"} ${fmt(d.t)}</span></div>
        <div class="bar"><span class="bar-fill" data-state="${d.pass1 ? "pass" : "fail"}" style="transform:scaleX(${c1})"></span><span class="bar-tick" style="left:${t1 * 100}%"></span></div>
        <p class="cnote">${door.rule === "full" ? `Similarity to the owner template must beat t, tuned so 1% of look-alike visits pass (${d.k} photo${d.k > 1 ? "s" : ""}).` : "Similarity to the owner must beat t, set so 1% of random cats pass."}</p>
      </div>
      <div class="dcheck ${d.useMem ? "" : "skipped"}">
        <div class="dcheck-head"><span class="cmark" data-state="${d.pass2 === null ? "skip" : d.pass2 ? "pass" : "fail"}">${d.pass2 === null ? MARK.skip : d.pass2 ? MARK.pass : MARK.fail}</span><span class="cname">More like the owner than any neighbour</span><span class="cval">${d.useMem ? `${signed(diff)} ${d.pass2 ? "&gt;" : "≤"} ${signed(d.m)}` : "not used"}</span></div>
        <div class="bar centred"><span class="bar-mid"></span><span class="bar-fill" data-state="${d.pass2 === null ? "skip" : d.pass2 ? "pass" : "fail"}" style="${c2 >= 0 ? "left:50%;transform-origin:left center" : "left:0;transform-origin:right center"};transform:scaleX(${Math.abs(c2) / half})"></span>${d.useMem ? `<span class="bar-tick" style="left:${(0.5 + t2) * 100}%"></span>` : ""}</div>
        <p class="cnote">${d.useMem ? `Owner ${fmt(d.so)} minus ${top.n.label} ${fmt(top.s)} must beat the margin m.` : d.why2}</p>
      </div>`;
    return el;
  }
  let lastKey = "";
  function renderDoors() {
    const wrap = $("#doors"), cards = S.doors.map(doorCard);
    const v = ctx().visitor, key = v + S.cam + S.doors.map(d => d.model + d.rule).join();
    wrap.replaceChildren(...cards);
    if (key !== lastKey && !reduced()) cards.forEach(c => { const dv = $(".dverdict", c); dv && dv.classList.add("bump"); });
    lastKey = key;

    const truth = $("#truth"); truth.replaceChildren();
    if (!v) return;
    const t = truthOf(v);
    if (S.mode === "mine" && t.kind === "upload") {
      const remembered = S.mine.memory.some(n => n.stored === v);
      truth.innerHTML = remembered ? `<p>The door remembers this cat as a neighbour. Visitors that look more like it than like your cat are kept out.</p>` : `<p>Not your cat? Let the door remember it as a neighbour, as it does with every look-alike it keeps out. The WhoCat door then checks each visitor against it.</p>`;
      const b = document.createElement("button"); b.type = "button"; b.className = "btn";
      b.textContent = remembered ? "Forget this neighbour" : "Remember as a neighbour";
      b.addEventListener("click", () => {
        if (remembered) S.mine.memory = S.mine.memory.filter(n => n.stored !== v);
        else S.mine.memory.push({ label: `Neighbour ${LETTERS[S.mine.memory.length]}`, sub: "from your photos", stored: v, on: true });
        S.mine.memory.forEach((n, j) => (n.label = `Neighbour ${LETTERS[j]}`));
        renderAll();
      });
      truth.append(b);
    } else {
      truth.innerHTML = `<p>This visitor was <b>${t.label}</b>${t.kind === "neighbour" ? ", a look-alike of the owner" : ""}.</p>`;
    }
  }

  function renderVisits() {
    const wrap = $("#pick"); wrap.replaceChildren();
    const c = ctx();
    groups().forEach(g => {
      if (!g.srcs.length && g.key !== "tests") return;
      const row = document.createElement("div"); row.className = "pick-row";
      row.innerHTML = `<div class="pick-label"><b>${g.label}</b> ${g.sub}</div><div class="pick-thumbs"></div>`;
      g.srcs.forEach((src, i) => {
        const ds = S.doors.map(dr => decide(src, dr));
        const t = truthOf(src);
        const b = document.createElement("button"); b.type = "button"; b.className = "thumb-btn";
        if (src === c.visitor) b.setAttribute("aria-current", "true");
        const word = d => (d ? (d.open ? "opens" : "stays closed") : "no decision");
        b.setAttribute("aria-label", `${g.label}, visit ${i + 1}: ${doorName(S.doors[0])[0]} ${word(ds[0])}, ${doorName(S.doors[1])[0]} ${word(ds[1])}`);
        const dotCls = d => { if (!d) return "none"; const r = rightCall(t.kind, d.open); return r === null ? (d.open ? "open" : "closed") : r ? "right" : "wrong"; };
        const remembered = c.memory.some(n => n.stored === src && n.on);
        b.innerHTML = `<img src="${imgUrl(src, S.cam)}" alt="" loading="lazy" decoding="async">${remembered ? '<span class="tag">remembered</span>' : ""}<span class="dots" aria-hidden="true"><i class="${dotCls(ds[0])}"></i><i class="${dotCls(ds[1])}"></i></span>`;
        b.addEventListener("click", () => { c.visitor = src; renderStage(); renderVisits(); });
        $(".pick-thumbs", row).append(b);
      });
      if (!g.srcs.length) $(".pick-thumbs", row).innerHTML = `<p class="hint">${c.enrol.length ? "Use “Photo a visitor” above." : "Enrol your cat first, then photograph a visitor."}</p>`;
      wrap.append(row);
    });

    const tallies = $("#tallies"); tallies.replaceChildren();
    const doorNote = S.cam === "door" && !S.bundle.hasDoorImages
      ? " Door camera: these thumbnails are the clear photos; the decisions use each photo's saved door-camera embedding." : "";
    $("#legend").innerHTML = S.mode === "sample"
      ? `Under each photo, left dot: <b>${doorName(S.doors[0])[0]}</b>; right dot: <b>${doorName(S.doors[1])[0]}</b>. <span class="lg right"></span>right call <span class="lg wrong"></span>wrong call${doorNote}`
      : `Under each photo, left dot: <b>${doorName(S.doors[0])[0]}</b>; right dot: <b>${doorName(S.doors[1])[0]}</b>. <span class="lg open"></span>opens <span class="lg closed"></span>stays closed <span class="lg right"></span>stranger kept out <span class="lg wrong"></span>stranger let in`;
    if (S.mode !== "sample") return;
    const vis = c.groups.filter(g => g.key !== "other").flatMap(g => g.srcs);
    const own = vis.filter(s => truthOf(s).kind === "owner"), look = vis.filter(s => truthOf(s).kind === "neighbour");
    S.doors.forEach((door, i) => {
      const oi = own.filter(s => decide(s, door).open).length, li = look.filter(s => decide(s, door).open).length;
      const el = document.createElement("div"); el.className = "tally" + (i === 1 ? " ours" : "");
      el.innerHTML = `<p class="tname">${doorName(door)[0]}</p>
        <p class="tstat"><span class="big ${oi === own.length ? "" : "bad"}">${oi}/${own.length}</span> owner visits let in</p>
        <p class="tstat"><span class="big ${li === 0 ? "" : "bad"}">${li}/${look.length}</span> look-alike visits let in</p>`;
      tallies.append(el);
    });
  }

  function renderAdjust() {
    const c = ctx();
    const on = c.enrol.filter(e => e.on).length;
    $("#enrol-count").textContent = c.enrol.length ? `${on} of ${c.enrol.length} in use` : "";
    const enrol = $("#enrol"); enrol.replaceChildren();
    if (!c.enrol.length) enrol.innerHTML = '<p class="hint">No enrolment photos yet.</p>';
    c.enrol.forEach((e, i) => {
      const b = document.createElement("button"); b.type = "button"; b.className = "thumb-btn";
      b.setAttribute("aria-pressed", String(e.on));
      b.setAttribute("aria-label", `Enrolment photo ${i + 1}, ${e.on ? "in use" : "left out"}`);
      b.innerHTML = `<img src="${imgUrl(e.src)}" alt=""><span class="tag">${e.on ? "in use" : "left out"}</span>`;
      b.addEventListener("click", () => {
        if (e.on && c.enrol.filter(x => x.on).length === 1) return toast("The owner needs at least one enrolment photo.");
        e.on = !e.on; renderAll();
      });
      enrol.append(b);
    });
    const mem = $("#memory"); mem.replaceChildren(); mem.classList.toggle("off", !S.memOn);
    if (!c.memory.length) mem.innerHTML = `<li class="hint">${S.mode === "mine" ? "Pick a visitor and choose “Remember as a neighbour”." : "This home has no neighbours."}</li>`;
    c.memory.forEach(n => {
      const li = document.createElement("li");
      li.innerHTML = `<img src="${imgUrl(n.stored)}" alt=""><div><p class="name">${n.label}</p><p class="sub">${n.sub}</p></div>
        <label class="mini-switch"><input type="checkbox" ${n.on ? "checked" : ""} ${S.memOn ? "" : "disabled"}><span class="track"></span><span class="sr">Remember ${n.label}</span></label>`;
      $("input", li).addEventListener("change", ev => { n.on = ev.target.checked; renderAll(); });
      mem.append(li);
    });
    $("#mem-switch").checked = S.memOn;

    const cfg = $("#door-cfg"); cfg.replaceChildren();
    S.doors.forEach((door, i) => {
      const k = String(Math.min(3, Math.max(1, on))), mc = S.bundle.models[door.model];
      const t = door.rule === "full" ? mc.t_lookalike[k] : mc.t_random, m = door.rule === "full" ? mc.margin[k] : null;
      const row = document.createElement("div"); row.className = "cfg-row";
      row.innerHTML = `<p class="cfg-name">${i === 0 ? "Left" : "Right"} door <span class="hint">t ${fmt(t)}${m !== null ? `, m ${signed(m)}` : ""}</span></p>
        <div class="seg small" role="radiogroup" aria-label="${i === 0 ? "Left" : "Right"} door face model">
          <button role="radio" data-value="petface">PetFace model</button><button role="radio" data-value="ours">Our model</button></div>
        <div class="seg small" role="radiogroup" aria-label="${i === 0 ? "Left" : "Right"} door rule">
          <button role="radio" data-value="naive">Threshold only</button><button role="radio" data-value="full">Full door rule</button></div>`;
      const [segM, segR] = $$(".seg", row);
      if (S.liveModels && !S.hasSamples) $$("button", segM).forEach(b => { if (!S.liveModels.includes(b.dataset.value)) { b.disabled = true; b.title = "Not installed on this server"; } });
      wireSeg(segM, door.model, val => { door.model = val; renderAll(); });
      wireSeg(segR, door.rule, val => { door.rule = val; renderAll(); });
      cfg.append(row);
    });
  }

  function renderStage() { renderFaces(); renderDoors(); }
  function renderAll() { tplCache.clear(); renderMode(); renderTry(); renderStage(); renderVisits(); renderAdjust(); renderBoard(); if (SCENES.length) renderTour(); }

  // ---------- helpers ----------
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const fmt = v => { const s = (Math.round(v * 100) / 100).toFixed(2); return s.startsWith("-") ? "−" + s.slice(1) : s; };
  const signed = v => (v >= 0 ? "+" : "−") + fmt(Math.abs(v));
  let toastTimer;
  function toast(msg) {
    const t = $("#toast"); t.textContent = msg; t.hidden = false;
    requestAnimationFrame(() => t.removeAttribute("data-hide"));
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.setAttribute("data-hide", ""); setTimeout(() => (t.hidden = true), 220); }, 3200);
  }
  function setSegValue(sel, v) {
    $$("button", $(sel)).forEach(x => { const on = x.dataset.value === v; x.setAttribute("aria-checked", String(on)); x.tabIndex = on ? 0 : -1; });
  }
  function wireSeg(seg, value, onPick) {
    const bs = $$("button", seg);
    const set = v => bs.forEach(x => { const on = x.dataset.value === v; x.setAttribute("aria-checked", String(on)); x.tabIndex = on ? 0 : -1; });
    set(value);
    bs.forEach(b => b.addEventListener("click", () => { set(b.dataset.value); onPick(b.dataset.value); }));
    seg.addEventListener("keydown", ev => {
      if (!["ArrowLeft", "ArrowRight"].includes(ev.key)) return;
      const i = bs.findIndex(b => b.getAttribute("aria-checked") === "true");
      const n = bs[(i + (ev.key === "ArrowRight" ? 1 : bs.length - 1)) % bs.length];
      n.click(); n.focus();
    });
  }

  // ---------- routing ----------
  const TITLES = { door: "Front door", how: "How it works", results: "Results" };
  function route() {
    const r = (location.hash || "#door").slice(1);
    const name = TITLES[r] ? r : "door";
    $$(".screen").forEach(s => (s.hidden = s.dataset.screen !== name));
    $$(".nav-item").forEach(a => a.dataset.route === name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
    $("#topbar-title").textContent = TITLES[name];
    document.title = `WhoCat · ${TITLES[name]}`;
    $(".sidebar").classList.remove("open"); $("#menu-btn").setAttribute("aria-expanded", "false");
    $("#sheet").scrollTop = 0;
  }

  // ---------- photos: embed through the live server ----------
  async function shrinkFile(file) {
    const bmp = await createImageBitmap(file);
    return shrinkSource(bmp, bmp.width, bmp.height);
  }
  function shrinkSource(srcEl, w, h) {
    const f = Math.min(1, 1280 / Math.max(w, h));
    const c = document.createElement("canvas"); c.width = Math.round(w * f); c.height = Math.round(h * f);
    c.getContext("2d").drawImage(srcEl, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", 0.92);
  }
  async function embedPhoto(dataUrl, purpose) {
    const res = await fetch("api/embed", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image: dataUrl }) });
    const out = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(out.error || "The server could not read that photo.");
    if (purpose === "enrol" && S.mine.enrol.length >= 3) return toast("Three enrolment photos are already in. Remove one to replace it.");
    const src = `upload-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const photo = { src, originalUrl: out.original || dataUrl, dataUrl: out.crop, doorUrl: out.door_crop, emb: out.emb, found: !!out.face_found };
    pendingCrop = photo.found ? null : { photo, purpose };
    showCropReview(photo, purpose);
    if (!photo.found) {
      $("#crop-review").scrollIntoView({ block: "start", behavior: reduced() ? "auto" : "smooth" });
      return false;
    }
    acceptPhoto(photo, purpose);
    return true;
  }
  let pendingCrop = null, reviewPurpose = "enrol";
  function showCropReview(photo, purpose, pending = !!pendingCrop, variant = "clean") {
    if (!photo) return;
    reviewPurpose = purpose;
    const box = $("#crop-review");
    if (purpose === "visit") $("#visit-card").insertBefore(box, $(".visit-body"));
    else $(".enrol-card").before(box);
    box.hidden = false; box.dataset.found = String(photo.found);
    $("#crop-original").src = photo.originalUrl;
    $("#crop-scored").src = variant === "door" ? photo.doorUrl : photo.dataUrl;
    $("#crop-caption").textContent = (variant === "door" ? "Simulated door-camera crop" : "224 × 224 crop") + " scored by the models";
    $("#crop-status").textContent = photo.found
      ? "Detector found a cat face. The crop below was scored."
      : "No cat face detected — centre-crop fallback. " + (pending ? "This photo has not been added. Retry, or explicitly use the fallback scores. Any visitor result below still refers to the previous photo." : "You chose to use this fallback. Scores do not confirm a cat or its identity.");
    $("#crop-use").hidden = !pending;
    $("#crop-dismiss").hidden = !pending;
  }
  function acceptPhoto(photo, purpose) {
    if (purpose === "enrol" && S.mine.enrol.length >= 3) return toast("Remove an enrolment photo before replacing it.");
    const src = photo.src;
    S.uploads.push(photo);
    const face = photo.found ? "Cat face detected." : "Centre-crop fallback used; no cat face detected.";
    if (purpose === "enrol") {
      S.mine.enrol.push({ src, on: true });
      S.mine.lastAdded = src;
      const n = S.mine.enrol.length;
      toast(n === 3 ? `Photo 3 of 3 enrolled. Ready for visitors. ${face}` : `Photo ${n} of 3 enrolled. ${face}`);
    } else {
      S.mine.tests.unshift(src);
      S.mine.visitor = src;
      toast(face);
    }
    renderAll();
    showCropReview(photo, purpose, false, purpose === "visit" ? S.tryCam : "clean");
    if (purpose === "visit") scrollToResult();
  }
  async function handleFile(file, purpose, btn) {
    if (!file) return;
    if (!file.type.startsWith("image/")) return toast("Choose a photo file (JPEG or PNG).");
    btn && btn.setAttribute("aria-busy", "true");
    toast("Looking for a cat face…");
    try { return await embedPhoto(await shrinkFile(file), purpose); }
    catch (err) { toast(err.message || "Upload failed. Is demo/server.py still running?"); }
    finally { btn && btn.removeAttribute("aria-busy"); }
  }
  async function handleFiles(files, purpose, btn) {
    const list = [...files];
    const room = purpose === "enrol" ? 3 - S.mine.enrol.length : 1;
    for (const f of list.slice(0, Math.max(0, room))) {
      await handleFile(f, purpose, btn);
      if (pendingCrop) break; // resolve this failed detection before the next upload
    }
    if (list.length > room && purpose === "enrol") setTimeout(() => toast(`Only ${room} more photo${room === 1 ? " was" : "s were"} needed, so the rest were skipped.`), 1600);
  }

  // ---------- camera ----------
  const cam = { stream: null, facing: "environment", purpose: "visit", shot: null, devices: 0 };
  async function startStream() {
    stopStream();
    const msg = $("#cam-msg"); msg.hidden = true;
    try {
      cam.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: cam.facing }, width: { ideal: 1280 }, height: { ideal: 960 } }, audio: false });
      const v = $("#cam-video"); v.srcObject = cam.stream; await v.play().catch(() => {});
      const devs = await navigator.mediaDevices.enumerateDevices();
      cam.devices = devs.filter(d => d.kind === "videoinput").length;
      $("#cam-flip").hidden = cam.devices < 2;
      $("#cam-snap").disabled = false;
    } catch (err) {
      msg.hidden = false;
      msg.textContent = err && err.name === "NotAllowedError"
        ? "The browser blocked the camera. Allow it in the address bar, or use Upload instead."
        : "No camera found. Use Upload instead.";
      $("#cam-snap").disabled = true;
      $("#cam-flip").hidden = true;
    }
  }
  function stopStream() { if (cam.stream) cam.stream.getTracks().forEach(t => t.stop()); cam.stream = null; }
  function showShot(on) {
    $("#cam-shot").hidden = !on; $("#cam-video").hidden = on;
    $("#cam-snap").hidden = on; $("#cam-use").hidden = !on; $("#cam-retake").hidden = !on;
    $(".cam-guide").hidden = on;
  }
  function openCamera(purpose) {
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      return toast("The camera only works when the page is opened as http://localhost. Use Upload instead.");
    }
    cam.purpose = purpose;
    camTitle();
    $("#cam-hint").textContent = purpose === "enrol"
      ? "Fill the square with your cat's face, eyes level, in good light."
      : "Photograph the visitor's face: your cat on another day, or a different cat.";
    showShot(false);
    $("#cam-use").removeAttribute("aria-busy");
    const dlg = $("#cam"); dlg.showModal();
    startStream();
  }
  function camTitle() {
    $("#cam-title").textContent = cam.purpose === "enrol" ? `Resident cat, photo ${Math.min(3, S.mine.enrol.length + 1)} of 3` : "Who's at the door?";
  }
  function closeCamera() {
    stopStream();
    const dlg = $("#cam");
    if (!dlg.open) return;
    if (reduced()) return dlg.close();
    dlg.classList.add("closing");
    setTimeout(() => { dlg.classList.remove("closing"); dlg.close(); }, 150);
  }
  function snap() {
    const v = $("#cam-video");
    if (!v.videoWidth) return;
    cam.shot = shrinkSource(v, v.videoWidth, v.videoHeight);
    $("#cam-shot").src = cam.shot;
    showShot(true);
  }
  async function useShot() {
    const btn = $("#cam-use"); btn.setAttribute("aria-busy", "true"); btn.textContent = "Finding the face…";
    try {
      const added = await embedPhoto(cam.shot, cam.purpose);
      if (!added) { closeCamera(); return; }
      if (cam.purpose === "enrol" && S.mine.enrol.length < 3) { camTitle(); showShot(false); }
      else closeCamera();
    }
    catch (err) { toast(err.message || "The server did not answer. Is demo/server.py running?"); }
    finally { btn.removeAttribute("aria-busy"); btn.textContent = "Use this photo"; }
  }

  // ---------- continuous camera ----------
  /* The server (demo/camera.py) reads a camera or a replay, scores sampled frames with both models and returns
     embeddings. Each frame is decided here with the same decide() as a photo. Real camera frames are scored
     as they are ("clean"): no synthetic door-camera degradation is added on top.
     How the frames of one visit become a visitor-level result is EXPERIMENTAL and has not been evaluated; the
     single-photo numbers in the paper do not apply to it. Only the newest `window` scored frames from the last
     `maxAgeMs` count. Fewer than `minScored` of them, or `missRun` frames in a row without a scored face, means
     waiting. Otherwise the door opens only if at least `needOpen` of those frames opened it. */
  const CAM = { pollMs: 300, keep: 12, staleMs: 3000, failsDown: 3, agg: { window: 5, minScored: 3, needOpen: 3, maxAgeMs: 5000, missRun: 3 } };
  const STATE_WORD = { scored: "scored", no_face: "no cat face", multiple_faces: "several faces", error: "error" };

  /* items: oldest first, each { state, ageMs, open } where open is true/false for a scored frame and null otherwise. */
  function aggregate(items, A = CAM.agg) {
    const recent = items.filter(i => i.ageMs <= A.maxAgeMs);
    if (!recent.length) return { state: "waiting", why: "no recent frames", n: 0, open: 0 };
    const tail = recent.slice(-A.missRun);
    if (tail.length >= A.missRun && tail.every(i => i.state !== "scored")) {
      const multi = tail[tail.length - 1].state === "multiple_faces";
      return { state: "waiting", why: multi ? "several faces in view" : tail[tail.length - 1].state === "error" ? "frames could not be processed" : "no cat face in view", n: 0, open: 0 };
    }
    const scored = recent.filter(i => i.state === "scored" && i.open !== null).slice(-A.window);
    if (scored.length < A.minScored) return { state: "waiting", why: `${scored.length} of ${A.minScored} scored frames so far`, n: scored.length, open: scored.filter(i => i.open).length };
    const open = scored.filter(i => i.open).length;
    return { state: open >= A.needOpen ? "open" : "closed", n: scored.length, open };
  }

  async function camApi(path, body) {
    const res = await fetch("api/camera/" + path, body === undefined ? { cache: "no-store" } : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const out = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(out.error || "The camera request failed.");
    return out;
  }
  const camAge = (r, now = performance.now()) => r.age_ms + (now - r.arrivedAt);   // how old this result is right now, by this browser's clock
  function camPurge() {
    const cm = S.cm;
    for (const k of [...embCache.keys()]) if (k.startsWith("cam-")) embCache.delete(k);
    cm.byId.clear(); cm.recs = []; cm.pin = null; cm.since = 0;
  }
  function camIngest(r, tRecv) {
    const cm = S.cm;
    r.id = "cam-" + r.seq; r.arrivedAt = tRecv;
    cm.since = Math.max(cm.since, r.seq);
    if (r.state === "scored") cm.byId.set(r.id, r);
    cm.recs.push(r);
    while (cm.recs.length > CAM.keep) {
      const old = cm.recs.shift();
      cm.byId.delete(old.id);
      for (const m of ["ours", "petface"]) embCache.delete(`${old.id}|${m}|clean`);
    }
    return r;
  }
  const camView = () => { const cm = S.cm; return (cm.pin && cm.recs.find(r => r.seq === cm.pin)) || cm.recs[cm.recs.length - 1] || null; };
  const camDec = (rec, door) => (rec && rec.state === "scored" && tryReady() && installed(door.model) ? decide(rec.id, door, "clean", S.mine, true) : null);
  const camItems = door => { const now = performance.now(); return S.cm.recs.map(r => ({ state: r.state, ageMs: camAge(r, now), open: r.state === "scored" ? (camDec(r, door) ? camDec(r, door).open : null) : null })); };

  /* Whether anything on screen may be read as current. Anything but "ok" means: show no door decision. */
  function camHealth() {
    const cm = S.cm, st = cm.status, src = st && st.source;
    if (!cm.polling) {
      if (!cm.started) return { kind: "idle", msg: "Not started. Press Start to read the camera.", short: "Not running" };
      const why = st && st.stopped_reason && st.stopped_reason !== "Stopped" ? st.stopped_reason : "Stopped. The camera is released and no frames are being scored.";
      return { kind: "stopped", msg: why, short: "Stopped" };
    }
    if (cm.fails >= CAM.failsDown) return { kind: "unreachable", msg: "The server is not answering. Nothing shown here is current.", short: "Server not answering" };
    if (src && src.state !== "streaming") {
      const msg = { opening: "Opening the camera…", disconnected: `The camera is disconnected${src.detail ? " (" + src.detail + ")" : ""}. It will be picked up again if it comes back.`,
        stalled: "The camera has stopped delivering frames.", ended: "The replay has finished." }[src.state] || `Camera state: ${src.state}.`;
      return { kind: "source", msg, short: src.state === "opening" ? "Opening the camera" : "Camera not delivering frames" };
    }
    const last = cm.recs[cm.recs.length - 1];
    if (!last) return { kind: "starting", msg: "Waiting for the first frame…", short: "Waiting for the first frame" };
    const age = camAge(last);
    if (age > CAM.staleMs) return { kind: "stale", msg: `No new result for ${(age / 1000).toFixed(1)} s. The last decision is not current.`, short: "No current result" };
    return { kind: "ok", msg: "", short: "" };
  }

  async function liveStart() {
    const cm = S.cm;
    if (cm.polling) return;
    camPurge(); cm.fails = 0; cm.status = null; cm.started = true;
    try {
      const st = await camApi("start", {});
      cm.epoch = st.epoch; cm.status = st; cm.polling = true;
      livePoll();
    } catch (err) { cm.started = false; toast(err.message || "Could not start the camera."); }
    renderLive();
  }
  async function liveStop() {
    const cm = S.cm;
    cm.polling = false; clearTimeout(cm.timer);
    try { cm.status = await camApi("stop", {}); } catch { /* the page already treats it as stopped */ }
    renderLive();
  }
  function liveReset() {
    const cm = S.cm;
    cm.polling = false; cm.started = false; clearTimeout(cm.timer);
    camPurge(); cm.status = null; cm.fails = 0;
    if (cm.cfg) camApi("reset", {}).catch(() => {});
    renderLive();
  }
  async function livePoll() {
    const cm = S.cm;
    clearTimeout(cm.timer);
    if (!cm.polling) return;
    const t0 = performance.now();
    let newest = null;
    try {
      const res = await fetch(`api/camera/results?since=${cm.since}&epoch=${cm.epoch || ""}`, { cache: "no-store" });
      const out = await res.json();
      if (!res.ok) throw new Error(out.error || "bad answer");
      const t1 = performance.now();
      if (!cm.polling) return;   // Stop or Reset was pressed while this request was in flight
      if (cm.epoch && out.epoch !== cm.epoch) camPurge();   // the server was restarted
      cm.epoch = out.epoch; cm.status = out.status; cm.fails = 0; cm.rtt = t1 - t0;
      for (const r of out.results) newest = camIngest(r, t1);
      if (!out.status.running) cm.polling = false;   // stopped on the server: idle timeout, shutdown or another tab
    } catch { cm.fails++; }
    const t2 = performance.now();
    renderLive();
    cm.renderMs = performance.now() - t2;
    if (newest) { newest.shownMs = Math.round(newest.age_ms + (performance.now() - newest.arrivedAt)); renderLiveFacts(); }
    if (cm.polling) cm.timer = setTimeout(livePoll, CAM.pollMs);
  }

  async function livePromote(rec, purpose) {
    try {
      const out = await camApi("frame", { seq: rec.seq });
      if (purpose === "enrol" && S.mine.enrol.length >= 3) return toast("Three enrolment photos are already in. Remove one to replace it.");
      const src = `upload-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      acceptPhoto({ src, originalUrl: out.original, dataUrl: out.crop, doorUrl: out.door_crop, emb: out.emb, found: true }, purpose);
    } catch (err) { toast(err.message || "Could not use that frame."); }
  }

  const cache = (el, html) => { if (el._html !== html) { el._html = html; el.innerHTML = html; } };   // do not rebuild identical markup: it would re-announce to screen readers
  function liveDoorHtml(door, health, view) {
    const head = `<header><h3>${TRY_NAME[door.model]}</h3><p>${S.bundle.models[door.model].detail}, full door rule. Simulated door: nothing is connected to a cat flap.</p></header>`;
    const idle = (msg, note = "") => `${head}<div class="dverdict idle"><span class="dicon">${MARK.skip}</span><span>${msg}</span></div>${note ? `<p class="cnote flush">${note}</p>` : ""}`;
    if (!installed(door.model)) return idle("Model not installed", "This model is not on this server, so this side has no result.");
    if (!tryReady()) return idle("Waiting for three enrolment photos");
    if (health.kind !== "ok") return idle(health.short, "No door decision is shown while the results are not current.");
    // the checks of the frame on show (the latest, or the one picked below)
    const d = camDec(view, door);
    let frame = "";
    if (view && view.state !== "scored") frame = `<p class="cnote flush">Frame ${view.frame_id} was not scored: ${STATE_WORD[view.state]}.</p>`;
    else if (d) {
      const top = d.sims[0], diff = top ? d.so - top.s : 0;
      frame = `<div class="dcheck"><div class="dcheck-head"><span class="cmark" data-state="${d.pass1 ? "pass" : "fail"}">${d.pass1 ? MARK.pass : MARK.fail}</span><span class="cname">Frame ${view.frame_id}: resident similarity</span><span class="cval">${fmt3(d.so)} ${d.pass1 ? "&gt;" : "≤"} ${fmt3(d.t)}</span></div></div>
        <div class="dcheck ${d.useMem ? "" : "skipped"}"><div class="dcheck-head"><span class="cmark" data-state="${d.pass2 === null ? "skip" : d.pass2 ? "pass" : "fail"}">${d.pass2 === null ? MARK.skip : d.pass2 ? MARK.pass : MARK.fail}</span><span class="cname">Frame ${view.frame_id}: resident vs closest neighbour</span><span class="cval">${d.useMem ? `${signed3(diff)} ${d.pass2 ? "&gt;" : "≤"} ${signed3(d.m)}` : "not checked"}</span></div></div>
        <p class="cnote flush">This frame alone: <b>${d.open ? "would open" : "would stay closed"}</b>.${d.useMem ? "" : " " + (S.mine.memory.length ? "The remembered neighbours are this same photo." : "No neighbour remembered yet.")}</p>`;
    }
    const agg = aggregate(camItems(door));
    if (agg.state === "waiting") return idle(`Waiting: ${agg.why}`, `Experimental visitor rule: it needs ${CAM.agg.minScored} recent scored frames before it shows a decision.`) + frame;
    const open = agg.state === "open";
    return `${head}<div class="dverdict ${open ? "open" : "closed"}"><span class="dicon">${open ? MARK.enter : MARK.lock}</span><span class="dsentence">${open ? "Door would open" : "Door stays closed"}</span></div>
      <p class="cnote flush"><b>Visitor result:</b> ${agg.open} of the last ${agg.n} scored frames open the door (needs ${CAM.agg.needOpen}). Experimental rule, not evaluated.</p>${frame}`;
  }

  function liveChip(rec, view) {
    const ds = TRY_DOORS.map(dr => camDec(rec, dr));
    const word = d => (d ? (d.open ? "open" : "closed") : "no result");
    const b = document.createElement("button"); b.type = "button"; b.className = "thumb-btn live-chip";
    if (view && rec.seq === view.seq) b.setAttribute("aria-current", "true");
    b.setAttribute("aria-label", `Frame ${rec.frame_id} at ${rec.t_iso}: ${STATE_WORD[rec.state]}${rec.state === "scored" ? `. PetFace ${word(ds[0])}, WhoCat ${word(ds[1])}` : ""}`);
    const tag = { no_face: "no face", multiple_faces: "2+ faces", error: "error" }[rec.state] || "";
    const dot = d => (d ? (d.open ? "open" : "closed") : "none");
    const thumb = (rec.state === "scored" && rec.crop) || rec.frame;
    b.innerHTML = `${thumb ? `<img src="${thumb}" alt="">` : '<span class="empty-face">no image</span>'}${tag ? `<span class="tag">${tag}</span>` : ""}${rec.state === "scored" ? `<span class="dots" aria-hidden="true"><i class="${dot(ds[0])}"></i><i class="${dot(ds[1])}"></i></span>` : ""}`;
    b.addEventListener("click", () => { S.cm.pin = rec.seq; renderLive(); });
    return b;
  }

  function renderLiveFacts() {
    const cm = S.cm, st = cm.status, view = camView(), src = st && st.source, t = view && view.timing;
    const ms = v => (v === undefined || v === null ? "–" : `${Math.round(v)} ms`);
    const mem = st && st.memory;
    const rows = [
      ["Source", src ? `${src.kind === "replay" ? "REPLAY" : "Live camera"}: ${src.label}${src.width ? `, ${src.width}×${src.height}` : ""}, ${src.state}` : "–"],
      ["Capture", src && src.state === "streaming" ? `${src.capture_fps} frames/s from the camera` : "–"],
      ["Scored", st ? `${st.effective_fps} frames/s now (target ${st.target_fps}); ${st.processed} scored, ${st.skipped} skipped to stay current` : "–"],
      ["This frame", t ? `waited ${ms(t.capture_wait_ms)} for pickup · detection ${ms(t.detect_ms)} · both models ${ms(t.embed_ms)} · server total ${ms(t.server_total_ms)}` : "–"],
      ["Browser", view && view.shownMs !== undefined ? `result was ${view.shownMs} ms old when drawn · poll ${Math.round(cm.rtt)} ms · draw ${Math.round(cm.renderMs)} ms` : "–"],
      ["Memory", mem ? `server process ${mem.rss_mb ?? "–"} MB${mem.gpu_allocated_mb !== undefined ? ` · GPU tensors ${mem.gpu_allocated_mb} MB (${mem.gpu_reserved_mb} MB reserved)` : ""}` : "–"],
    ];
    cache($("#live-facts"), rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join(""));
  }

  function renderLive() {
    const card = $("#live-card"), cm = S.cm;
    card.hidden = !cm.cfg;
    if (!cm.cfg || S.mode !== "mine" || !S.live) return;
    if (cm.pin && !cm.recs.some(r => r.seq === cm.pin)) cm.pin = null;
    const health = camHealth(), view = camView(), replay = cm.cfg.kind === "replay";
    $("#live-start").disabled = cm.polling; $("#live-stop").disabled = !cm.polling;
    const src = $("#live-source");
    src.className = "source " + (replay ? "replay" : "live");
    src.textContent = replay
      ? `REPLAY of a recording (${cm.cfg.label}). This is not live camera footage and it is not a live cat.`
      : `Live camera: ${cm.cfg.label}, read by the computer running the server. A photo or a screen held up to it is scored like any other face; there is no check that the cat is real.`;
    const alert = $("#live-alert");
    alert.hidden = health.kind === "ok" || health.kind === "idle";
    alert.className = "live-alert" + (["unreachable", "source", "stale"].includes(health.kind) ? " bad" : "");
    alert.textContent = health.msg;

    // the frame and the crop that was scored
    const fi = $("#live-frame"), ci = $("#live-crop"), cur = view ? view.seq : 0;
    if (!view) {
      $("#live-frame-box").dataset.seq = "";
      fi.hidden = ci.hidden = true; $("#live-frame-empty").hidden = false; $("#live-crop-empty").hidden = false;
      $("#live-frame-empty").textContent = cm.polling ? "Waiting for the first frame…" : "No frame yet";
      $("#live-crop-empty").textContent = "Nothing scored yet";
      $("#live-frame-cap").textContent = ""; $("#live-crop-cap").textContent = ""; $("#live-boxes").replaceChildren();
      $("#live-status").textContent = "";
    } else if ($("#live-frame-box").dataset.seq !== String(cur)) {
      $("#live-frame-box").dataset.seq = String(cur);
      fi.hidden = !view.frame; $("#live-frame-empty").hidden = !!view.frame;
      if (view.frame) fi.src = view.frame; else $("#live-frame-empty").textContent = "No image for this frame";
      fi.alt = `Camera frame ${view.frame_id}`;
      const boxes = view.boxes.map((b, i) => {
        const d = document.createElement("div");
        d.className = "live-box" + (i === view.chosen ? " chosen" : " other") + (view.state === "multiple_faces" || view.state === "error" ? " skipped" : "");
        d.style.cssText = `left:${(100 * b[0]) / view.frame_w}%;top:${(100 * b[1]) / view.frame_h}%;width:${(100 * b[2]) / view.frame_w}%;height:${(100 * b[3]) / view.frame_h}%`;
        return d;
      });
      $("#live-boxes").replaceChildren(...boxes);
      const scored = view.state === "scored" && !!view.crop;
      ci.hidden = !scored; $("#live-crop-empty").hidden = scored;
      if (scored) { ci.src = view.crop; ci.alt = "224 by 224 crop scored by the models"; }
      $("#live-crop-empty").textContent = { no_face: "Not scored: no cat face detected", multiple_faces: "Not scored: several cat faces", error: "Not scored: processing error" }[view.state] || "";
      $("#live-frame-cap").textContent = `${cm.pin ? "Earlier frame" : "Latest frame"} ${view.frame_id} · captured ${view.t_iso} (clock of the computer running the server)`;
      $("#live-crop-cap").textContent = scored ? "The crop both models scored (clear, as captured)" : "";
      $("#live-status").textContent = { scored: "Detector: one cat face found. The crop was scored.", no_face: "Detector: no cat face found. This frame was not scored and no centre crop is used.",
        multiple_faces: "Detector: several cat faces of similar size. This frame was not scored, because it is unclear which cat is meant.", error: `Frame could not be processed${view.error ? " (" + view.error + ")" : ""}.` }[view.state];
    }
    renderLiveFacts();

    const wrap = $("#live-doors");
    if (!wrap.children.length) TRY_DOORS.forEach(() => wrap.append(Object.assign(document.createElement("article"), { className: "door-card try-door" })));
    TRY_DOORS.forEach((door, i) => {
      const el = wrap.children[i];
      el.className = "door-card try-door" + (door.model === "ours" ? " ours" : "");
      cache(el, liveDoorHtml(door, health, view));
    });

    // the individual frames, newest first
    const strip = $("#live-strip"), key = [cm.recs.map(r => r.seq).join(), cm.pin, tryReady(), S.mine.memory.length, S.mine.enrol.length].join("|");
    if (strip._key !== key) {
      strip._key = key;
      const pick = $(".pick-thumbs", strip); pick.replaceChildren(...[...cm.recs].reverse().map(r => liveChip(r, view)));
      $("#live-strip-label").hidden = !cm.recs.length;
      const act = $("#live-actions"); act.replaceChildren();
      if (view && cm.recs.length) {
        if (cm.pin) { const b = Object.assign(document.createElement("button"), { type: "button", className: "btn", textContent: "Back to the latest frame" }); b.addEventListener("click", () => { cm.pin = null; renderLive(); }); act.append(b); }
        if (view.state === "scored") {
          const mk = (text, purpose) => { const b = Object.assign(document.createElement("button"), { type: "button", className: "btn", textContent: text }); b.addEventListener("click", () => livePromote(view, purpose)); act.append(b); };
          if (tryReady()) mk("Use this frame as the visitor", "visit");
          else if (S.mine.enrol.length < 3) mk(`Add this frame as enrolment photo ${S.mine.enrol.length + 1} of 3`, "enrol");
        }
      }
    }
  }

  if (window.__WHOCAT_TEST__) Object.assign(window.__WHOCAT_TEST__, { aggregate, CAM, S, camHealth, liveStart, liveStop, liveReset, livePoll, renderLive, camDec, camAge, embCache });

  // ---------- start ----------
  async function start() {
    $("#crop-retry-file").addEventListener("change", async ev => {
      const file = ev.target.files[0]; ev.target.value = "";
      if (file) await handleFile(file, reviewPurpose, ev.target.closest("label"));
    });
    $("#crop-retry-camera").addEventListener("click", () => openCamera(reviewPurpose));
    $("#crop-use").addEventListener("click", () => {
      if (!pendingCrop) return;
      const { photo, purpose } = pendingCrop; pendingCrop = null;
      showCropReview(photo, purpose, false); acceptPhoto(photo, purpose);
    });
    $("#crop-dismiss").addEventListener("click", () => { pendingCrop = null; $("#crop-review").hidden = true; });
    window.addEventListener("hashchange", route); route();
    $("#menu-btn").addEventListener("click", () => {
      const open = $(".sidebar").classList.toggle("open");
      $("#menu-btn").setAttribute("aria-expanded", String(open));
    });
    document.addEventListener("keydown", ev => { if (ev.key === "Escape") $(".sidebar").classList.remove("open"); });
    if (window.WHOCAT_BUNDLE) S.bundle = window.WHOCAT_BUNDLE;   // single-file build (demo/build_single.py)
    else {
      for (const url of ["bundle/bundle.json", "models.json"]) {   // models.json: thresholds only, no sample homes
        try { const res = await fetch(url); if (res.ok) { S.bundle = await res.json(); break; } } catch { /* try the next */ }
      }
    }
    if (!S.bundle) {
      $("#doors").innerHTML = '<p class="hint">The demo files are incomplete (demo/web/models.json is missing). Download the repository again.</p>';
      $$("#mode-seg button, #cam-seg button").forEach(b => (b.disabled = true));
      return;
    }
    S.hasSamples = S.bundle.homes.length > 0;
    /* export_bundle.py marks bundles that ship img_door/ with door_images: "exact". Older bundles have
       neither the flag nor the folder: show the clear photo then, and say that it is not the scored image. */
    S.bundle.hasDoorImages = S.bundle.door_images === "exact" || S.bundle.door_images === true;
    if (location.protocol !== "file:") try {
      const h = await fetch("api/health", { cache: "no-store" });
      const hj = h.ok ? await h.json() : {};
      S.live = hj.ok === true; S.liveModels = hj.models || null; S.cm.cfg = hj.camera || null;
    } catch { S.live = false; }
    const chip = $("#mode-chip"); chip.hidden = false;
    chip.textContent = S.live ? "Live: the models are running on this computer" : S.hasSamples ? `${S.bundle.homes.length} sample homes, scored by the trained models` : "Start demo/server.py to use the models";
    chip.classList.toggle("live", S.live);

    // strangers for "your own cat": owners of the sample homes
    S.mine.strangers = S.bundle.homes.slice(0, 6).map(h => {
      const src = h.owner_visits[0] || h.enrol[0];
      S.mine.sampleHome[src] = h.name;
      return src;
    });

    const sel = $("#home-select");
    S.bundle.homes.forEach((h, i) => sel.add(new Option(h.name, i)));
    sel.addEventListener("change", () => loadHome(+sel.value));
    if (/[?&]mode=mine/.test(location.search) || !S.hasSamples) S.mode = "mine";
    if (!S.hasSamples) {
      $('#mode-seg [data-value="sample"]').disabled = true;
      $('#mode-seg [data-value="sample"]').title = "Sample homes need the PetFace bundle (see README)";
      $('#board-seg [data-value="here"]').disabled = true;
      S.board = "paper";
      if (S.liveModels && !S.liveModels.includes("petface")) S.doors = [{ model: "ours", rule: "naive" }, { model: "ours", rule: "full" }];
    }
    if (location.protocol === "file:") {   // opened as a file (the presentation backup): saved embeddings only, no models
      S.mode = "sample";
      $("#try-off-title").textContent = "Try your cat needs the live server";
      $("#try-off-why").textContent = "This file is the presentation backup. It holds the example homes with embeddings the trained models computed in advance, so it can recalculate their decisions, but it cannot run the models on new photos.";
    }
    wireSeg($("#mode-seg"), S.mode, v => { S.mode = v; renderAll(); });
    wireSeg($("#cam-seg"), S.cam, v => { S.cam = v; renderStage(); renderVisits(); });
    wireSeg($("#try-cam"), S.tryCam, v => { S.tryCam = v; renderTry(); });
    $("#try-reset").addEventListener("click", resetTry);
    $("#live-start").addEventListener("click", liveStart);
    $("#live-stop").addEventListener("click", liveStop);
    $("#mem-switch").addEventListener("change", ev => { S.memOn = ev.target.checked; renderAll(); });

    $$("[data-capture]").forEach(b => b.addEventListener("click", () => openCamera(b.dataset.capture)));
    $$("[data-upload]").forEach(inp => inp.addEventListener("change", ev => { handleFiles(ev.target.files, inp.dataset.upload, inp.closest("label")); inp.value = ""; }));
    $("#cam-close").addEventListener("click", closeCamera);
    $("#cam").addEventListener("cancel", ev => { ev.preventDefault(); closeCamera(); });
    $("#cam").addEventListener("click", ev => { if (ev.target === ev.currentTarget) closeCamera(); });
    $("#cam-snap").addEventListener("click", snap);
    $("#cam-retake").addEventListener("click", () => showShot(false));
    $("#cam-use").addEventListener("click", useShot);
    $("#cam-flip").addEventListener("click", () => { cam.facing = cam.facing === "user" ? "environment" : "user"; startStream(); });

    wireSeg($("#board-seg"), S.board, v => { S.board = v; renderBoard(); });
    if (!S.hasSamples) { renderAll(); document.body.classList.add("ready"); return; }
    SCENES = buildScenes();
    $("#tour-prev").addEventListener("click", () => applyScene(Math.max(0, S.tour - 1)));
    $("#tour-next").addEventListener("click", () => applyScene((S.tour + 1) % SCENES.length));
    document.addEventListener("keydown", ev => {
      if (S.mode === "mine" || $("#cam").open || ev.target.closest("input, select, textarea, .seg, [role=tablist]")) return;
      if (ev.key === "ArrowRight") applyScene(Math.min(SCENES.length - 1, S.tour + 1));
      if (ev.key === "ArrowLeft") applyScene(Math.max(0, S.tour - 1));
    });
    if (S.mode === "mine") { setHome(storyHome()); S.sample.visitor = storyVisitor(); renderAll(); }
    else applyScene(0);
    document.body.classList.add("ready");
  }
  start();
})();
