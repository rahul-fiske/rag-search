'use strict';
/* People: name the faces found in photographs, and group the people (family, friends). Names live in one place
   (<home>/people.sqlite), never in the photographs or the index; see core/faces.py and core/people.py. */
(function () {
  let refs = {}, data = null, clusters = null, person = null, skip = 0, ticks = 0;
  const picked = new Set();       // faces selected in the groups of look-alikes: the next "Name" is for them
  const hidden = new Set();       // groups skipped for now (by their key, see keyOf)

  /* What the page is doing, said in a corner of the tab until it is done ("Saving…", "Updating the matches…"). */
  const doing = new Map();
  async function during(label, work) {
    const id = {}; doing.set(id, label); renderStatus();
    try { return await work(); } finally { doing.delete(id); renderStatus(); }
  }
  function renderStatus() {
    if (!refs.status) return;
    const all = [...doing.values()], label = all.find(l => l.startsWith('Saving')) || all[0];
    fill(refs.status, label ? pill(label, 'warn', true) : null); refs.status.classList.toggle('hidden', !label);
  }
  /* A button that saves: it says so and cannot be pressed again until the save has ended. */
  async function saving(btn, work) {
    if (btn.disabled) return undefined;
    const text = btn.textContent;
    btn.disabled = true; btn.textContent = 'Saving\u2026'; btn.setAttribute('aria-busy', 'true');
    try { return await during('Saving\u2026', work); } finally { btn.disabled = readOnly(); btn.textContent = text; btn.removeAttribute('aria-busy'); }
  }
  /* The answers are asked for together and may come back out of order: only the newest question of each kind is shown. */
  const asked = {};
  const ask = kind => { const n = asked[kind] = (asked[kind] || 0) + 1; return () => asked[kind] === n; };
  /* Draw a card again without taking away the field being typed in (fields carry data-k), nor moving it on the screen. A block
     being worked on without a field in focus (*block*, its data-g) stays where it is too. */
  let drawing = false;            // a field that goes away because its card is drawn again was not left by the user
  function redraw(card, draw, block) {
    const a = document.activeElement, k = a && card.contains(a) && a.dataset.k, at = k ? [a.selectionStart, a.selectionEnd] : null;
    const find = (what, v) => v ? [...card.querySelectorAll(`[data-${what}]`)].find(x => x.dataset[what] === String(v)) : null;
    const spot = () => { const el = find('g', block) || find('k', k); return el && el.getBoundingClientRect(); };
    const was = spot(), seen = was && was.bottom > 0 && was.top < window.innerHeight;
    drawing = true; try { draw(); } finally { drawing = false; }
    const b = find('k', k), now = spot();
    if (b) { b.focus({ preventScroll: true }); b.setSelectionRange(...at); }
    if (seen && now) window.scrollBy(0, now.top - was.top);
  }
  const wait = text => h('p', { class: 'muted' }, pill(text, 'warn', true));

  /* Ticks and crosses are queued here and saved together ("Save changes"): the matching of every face is worked out again after a
     save, which takes a moment, so it is done once for a whole batch and not after every click. */
  const pending = new Map();                    // face id -> { op: confirm | reject | unlabel, person }
  const Q_CLASS = { confirm: 'q-yes', reject: 'q-no', unlabel: 'q-off' };
  let viewerAt = null;                          // { face, selected } while the photograph viewer is open
  function queue(op, person, face, tile) {
    const cur = pending.get(face);
    if (cur && cur.op === op) pending.delete(face); else pending.set(face, { op, person });
    const now = pending.get(face);
    if (tile) {
      tile.classList.remove('q-yes', 'q-no', 'q-off');
      if (now) tile.classList.add(Q_CLASS[now.op]);
      tile.querySelectorAll('.face-actions button').forEach(b => b.classList.toggle('on', !!now && b.dataset.op === now.op));
    }
    renderPendBar();
  }
  /* The other names and the groups changed in the People list or on a person's card, not saved yet:
     person id -> { aliases: text, groups: Set of group ids and names of new groups }, only what differs from the store. */
  const edits = new Map();
  const unsaved = () => pending.size + edits.size;
  const pendContent = () => unsaved() ? [
    h('span', null, `${num(unsaved())} unsaved change${unsaved() === 1 ? '' : 's'}`),
    h('button', { class: 'btn small primary', disabled: readOnly() || savingPending, on: { click: savePending } }, savingPending ? 'Saving\u2026' : 'Save changes'),
    h('button', { class: 'btn small', disabled: savingPending, on: { click: discardPending } }, 'Discard')] : [];
  function renderPendBar() {
    if (refs.pendbar) { fill(refs.pendbar, ...pendContent()); refs.pendbar.classList.toggle('hidden', !unsaved()); }
    const v = viewer && viewer.querySelector('#pv-pend'); if (v) fill(v, ...pendContent());
  }
  let savingPending = false;
  async function savePending() {
    if (savingPending) return;
    savingPending = true; renderPendBar();
    let ticks = false, details = false;
    try { await during('Saving\u2026', async () => { ticks = await saveTicks(); details = await saveEdits(); }); } finally { savingPending = false; }
    renderPendBar();
    if (!ticks && !details) return;
    refreshAll();
    if (ticks && viewerAt && viewer && viewer.open) await paintPhoto(viewerAt.face, viewerAt.selected);
  }
  async function saveTicks() {
    if (!pending.size) return false;
    const ops = [], by = new Map();
    const sent = new Map(pending);              // a tick made while these are being saved stays queued
    for (const [face, { op, person }] of sent) {
      const k = op + ':' + person;
      if (!by.has(k)) { const o = { op, person, faces: [] }; by.set(k, o); ops.push(o); }
      by.get(k).faces.push(face);
    }
    const r = await act('people/batch', { ops });
    if (r.ok === false) return false;
    for (const [face, change] of sent) if (pending.get(face) === change) pending.delete(face);
    toast(`Saved ${num(r.applied)} change(s)`, 'ok');
    return true;
  }
  const words = text => text.split(',').map(w => w.trim()).filter(Boolean);
  async function saveEdits() {
    if (!edits.size) return false;
    const wire = (id, e) => Object.assign({ person: id }, e.aliases === undefined ? {} : { aliases: words(e.aliases) }, e.groups ? { groups: [...e.groups] } : {});
    const sent = new Map([...edits].map(([id, e]) => [id, JSON.stringify(wire(id, e))]));
    const r = await act('people/details', { people: [...sent.values()].map(t => JSON.parse(t)) }, `Saved the changes to ${num(sent.size)} ${sent.size === 1 ? 'person' : 'people'}`);
    if (r.ok === false) return false;           // nothing was saved: the changes stay, to be put right
    for (const [id, t] of sent) if (edits.has(id) && JSON.stringify(wire(id, edits.get(id))) === t) edits.delete(id);
    data.groups = r.groups;
    (data.people || []).forEach(p => { const now = r.people.find(x => x.id === p.id); if (now) p.aliases = now.aliases; p.groups = r.groups.filter(g => g.members.includes(p.id)).map(g => g.name); });
    tidyEdits(); renderGroups(); (data.people || []).forEach(p => paintDetails(p.id));
    return true;
  }
  async function discardPending() {
    pending.clear(); edits.clear(); typing = null; renderPerson(); if (data) renderPeople(); renderPendBar();
    if (viewerAt && viewer && viewer.open) await paintPhoto(viewerAt.face, viewerAt.selected);
  }
  window.addEventListener('beforeunload', e => { if (unsaved()) { e.preventDefault(); e.returnValue = ''; } });

  const splitFile = f => [f.slice(0, f.indexOf('/')), f.slice(f.indexOf('/') + 1)];       // "collection/path" of the Files tab
  const faceImg = (f, extra) => h('img', Object.assign({ class: 'face', src: 'api/people/face?id=' + f, loading: 'lazy', alt: '', width: 72, height: 72 }, extra || {}));
  /* a face with a small "photo" button: opens the whole photograph with every face found in it boxed */
  const faceWithPhoto = (f, extra) => h('span', { class: 'facewrap' }, faceImg(f, extra),
    h('button', { class: 'facezoom', type: 'button', title: 'see the whole photograph, with every face found in it', 'aria-label': 'see the whole photograph',
      on: { click: e => { e.stopPropagation(); e.preventDefault(); openPhoto(f); } } }, '\u{1F50D}'));

  /* ---- the whole photograph of a face, with a box on every face found in it ---- */
  let viewer = null;
  async function openPhoto(faceId) {
    if (!viewer) {
      viewer = h('dialog', { class: 'photo-viewer' });
      viewer.addEventListener('click', e => { if (e.target === viewer) viewer.close(); });
      document.body.append(viewer);
    }
    fill(viewer, h('p', { class: 'muted', style: { padding: '24px' } }, 'loading\u2026'));
    if (!viewer.open) viewer.showModal();
    await paintPhoto(faceId, faceId);
  }
  // drag a box over a face the model did not find; it becomes a face of the photograph that you can name
  function drawBox(btn, faceId, r) {
    const stage = viewer.querySelector('.pv-stage'), hint = viewer.querySelector('#pv-hint');
    if (!stage) return;
    btn.disabled = true; hint.textContent = 'Drag a box around the face on the photograph.'; stage.classList.add('drawing');
    let start = null, rect = null;
    const at = e => { const b = stage.getBoundingClientRect(); return [Math.min(1, Math.max(0, (e.clientX - b.left) / b.width)), Math.min(1, Math.max(0, (e.clientY - b.top) / b.height))]; };
    const down = e => { e.preventDefault(); start = at(e); rect = h('div', { class: 'pv-box sel pv-new' }); stage.append(rect); };
    const move = e => { if (!start) return; const p = at(e), x = Math.min(start[0], p[0]), y = Math.min(start[1], p[1]);
      Object.assign(rect.style, { left: 100 * x + '%', top: 100 * y + '%', width: 100 * Math.abs(p[0] - start[0]) + '%', height: 100 * Math.abs(p[1] - start[1]) + '%' }); };
    const done = async e => {
      stage.removeEventListener('mousedown', down); window.removeEventListener('mousemove', move); window.removeEventListener('mouseup', done); stage.classList.remove('drawing');
      if (!start) { await paintPhoto(faceId, faceId); return; }
      const p = at(e), x = Math.min(start[0], p[0]), y = Math.min(start[1], p[1]), w = Math.abs(p[0] - start[0]), hh = Math.abs(p[1] - start[1]);
      if (w < 0.02 || hh < 0.02) { toast('That box is too small: drag around the whole face', 'bad'); await paintPhoto(faceId, faceId); return; }
      hint.textContent = 'Adding the face\u2026';
      const res = await during('Saving\u2026', () => api('people/face/add', { face: faceId, x, y, w, h: hh }));
      if (res.ok === false) { toast(res.error || 'could not add the face', 'bad'); await paintPhoto(faceId, faceId); return; }
      refreshAll(); await paintPhoto(faceId, res.face);
    };
    stage.addEventListener('mousedown', down); window.addEventListener('mousemove', move); window.addEventListener('mouseup', done);
  }
  // only a face you named, or one matched with good reason, carries a name; a weaker match is a guess, shown as one
  const sure = f => (f.how === 'you' || f.how === 'auto') && !!f.name;
  const boxColour = f => f.how === 'you' ? 'var(--ok)' : f.how === 'auto' ? 'var(--accent)' : f.how === 'suggested' ? 'var(--warn)' : 'var(--muted)';
  async function paintPhoto(faceId, selected) {
    const newest = ask('photo'), r = await api('people/photo/faces?face=' + faceId);
    if (!newest()) return;
    if (r.ok === false) { fill(viewer, h('div', { style: { padding: '24px' } }, h('div', { class: 'notice bad' }, r.error || 'cannot show the photograph'),
      h('button', { class: 'btn small', on: { click: () => viewer.close() } }, 'Close'))); return; }
    const faces = r.faces || [], ro = readOnly();
    const sel = faces.find(f => f.id === selected) || faces.find(f => f.id === faceId) || faces[0];
    viewerAt = { face: faceId, selected: sel.id };
    const pick = id => paintPhoto(faceId, id);
    const boxes = faces.map(f => h('div', { class: 'pv-box' + (f.id === sel.id ? ' sel' : '') + (f.score < 0.8 ? ' weak' : ''), title: (sure(f) ? f.name : f.how === 'suggested' ? 'unnamed (a guess: ' + f.name + ')' : 'unnamed') + ' \u00b7 score ' + f.score + (f.score < 0.8 ? ' (the model is unsure it is a face)' : ''),
      style: { left: (100 * f.x) + '%', top: (100 * f.y) + '%', width: (100 * f.w) + '%', height: (100 * f.h) + '%', borderColor: boxColour(f) },
      on: { click: () => pick(f.id) } }, h('span', { class: 'pv-tag', style: { background: boxColour(f) } }, sure(f) ? f.name : '?')));
    const input = h('input', { type: 'text', list: 'people-names', placeholder: 'Name (new or existing)', disabled: ro, style: { width: '200px' } });
    // saved, then the photograph is drawn with the new name; the tab behind it follows on its own
    const change = (btn, path, body, okMsg) => saving(btn, async () => {
      const res = await act(path, body, okMsg);
      if (res.ok !== false) { refreshAll(); if (viewerAt && viewerAt.face === faceId && viewerAt.selected === sel.id) await paintPhoto(faceId, sel.id); }
    });
    const nameBtn = h('button', { class: 'btn small primary', disabled: ro, on: { click: () => name() } }, sel.how === 'you' ? 'Rename face' : 'Name');
    const name = () => {
      const n = input.value.trim(); if (!n) { input.focus(); return; }
      change(nameBtn, 'people/name', { name: n, faces: [sel.id] }, `Named ${n}`);
    };
    input.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); name(); } });
    const unname = e => change(e.currentTarget, 'people/unlabel', { faces: [sel.id] }, 'Name taken off');
    const how = { you: 'named by you', auto: 'matched automatically' + (sel.similarity ? ` (similarity ${sel.similarity})` : ''), suggested: 'not named', '': 'not named: nobody is matched to it' }[sel.how || ''];
    const queued = pending.get(sel.id);
    const guess = sel.how === 'suggested' && sel.name ? h('div', { class: 'small', style: { marginTop: '4px' } },
      `Closest guess: ${sel.name} (similarity ${sel.similarity}; 0.36 or more is likely the same person) `,
      h('button', { class: 'btn tiny' + (queued && queued.op === 'confirm' ? ' on' : ''), disabled: ro, title: `yes, ${sel.name}`, on: { click: () => { queue('confirm', sel.person, sel.id); paintPhoto(faceId, sel.id); } } }, '\u2713 yes'),
      h('button', { class: 'btn tiny' + (queued && queued.op === 'reject' ? ' on' : ''), disabled: ro, title: `not ${sel.name}`, on: { click: () => { queue('reject', sel.person, sel.id); paintPhoto(faceId, sel.id); } } }, '\u2715 no'),
      queued ? h('span', { class: 'muted' }, ' queued: save to apply') : null) : null;
    fill(viewer,
      h('div', { class: 'pv-head' }, h('b', null, r.name || 'photograph'), h('span', { class: 'muted small' }, `${faces.length} face${faces.length === 1 ? '' : 's'} found`),
        r.file ? h('a', { class: 'small', href: RS.fileLink ? RS.fileLink(...splitFile(r.file)) : '#/files', title: 'everything recorded about this file', on: { click: () => viewer.close() } }, 'Open in Files') : null,
        h('button', { class: 'btn small', style: { marginLeft: 'auto' }, on: { click: () => viewer.close() } }, 'Close')),
      r.available === false ? h('div', { class: 'notice warn' }, 'The photograph is not in a source folder any more: only its faces can be shown.') : null,
      r.available === false ? null : h('div', { class: 'pv-stage' }, h('img', { src: 'api/people/photo?face=' + faceId, alt: r.name || 'photograph' }), boxes),
      h('div', { class: 'pv-pend', id: 'pv-pend' }, ...pendContent()),
      h('div', { class: 'pv-side' },
        h('div', { class: 'row', style: { gap: '8px', alignItems: 'center', flexWrap: 'wrap' } }, faceImg(sel.id, { class: 'face', style: { cursor: 'default' } }),
          h('div', null, h('b', null, sure(sel) ? sel.name : 'unnamed'), h('div', { class: 'small muted' }, `${how} \u00b7 face score ${sel.score} \u00b7 ${sel.px} px` + (sel.px < 40 ? ' (too small to match reliably)' : '')), guess),
          input, nameBtn,
          sel.how === 'you' ? h('button', { class: 'btn small', disabled: ro, on: { click: unname } }, 'Take the name off') : null),
        h('div', { class: 'row', style: { gap: '8px', marginTop: '8px', alignItems: 'center' } },
          h('button', { class: 'btn small', disabled: ro || r.available === false, id: 'pv-draw',
            title: 'then drag a box around the face on the photograph', on: { click: e => drawBox(e.currentTarget, faceId, r) } }, 'Add a face the model missed'),
          h('span', { class: 'small muted', id: 'pv-hint' }, 'Dashed boxes: the model is unsure it is a face.')),
        h('div', { class: 'small muted', style: { marginTop: '6px' } }, 'Click a box to pick that face.',
          '  ', h('span', { class: 'pv-key' }, h('i', { style: { background: 'var(--ok)' } }), 'named by you'), h('span', { class: 'pv-key' }, h('i', { style: { background: 'var(--accent)' } }), 'matched'),
          h('span', { class: 'pv-key' }, h('i', { style: { background: 'var(--warn)' } }), 'a guess (shown as ?)'), h('span', { class: 'pv-key' }, h('i', { style: { background: 'var(--muted)' } }), 'nobody'))));
  }

  const taskActive = () => !!(data && data.task && (data.task.status === 'running' || data.task.status === 'queued'));

  async function load() {
    const newest = ask('people'), r = await api('people');
    if (!newest()) return;
    if (r.ok === false) {
      const why = () => h('div', { class: 'notice bad' }, r.error || 'cannot read the people store');
      if (data) toast(r.error || 'cannot read the people store', 'bad'); else { fill(refs.setup, why()); fill(refs.people); fill(refs.groups); }
      return;
    }
    data = r; tidyEdits(); renderPendBar(); renderSetup(); renderPeople(); renderGroups(); renderList();
    if (person && !person.loading) renderPerson();            // its aliases are part of this answer
  }
  async function loadClusters() {
    const saved = [...named].filter(([, state]) => state === 'saved').map(([f]) => f);          // this answer already knows of these
    const newest = ask('clusters'), r = await api('people/clusters?limit=20&skip=' + skip);
    if (!newest()) return;
    saved.forEach(f => named.delete(f));
    clusters = r.ok === false ? { error: r.error } : r; renderClusters();
  }
  async function loadPerson(id) {
    const newest = ask('person');
    if (!id) { person = null; renderPerson(); if (data) renderPeople(); return; }
    if (!person || person.id !== id) {           // another person: the card opens at once and says it is loading
      person = { id, name: ((data && data.people || []).find(p => p.id === id) || {}).name || '', loading: true };
      renderPerson(); if (data) renderPeople();
      refs.person.scrollIntoView({ block: 'nearest' });
    }
    const r = await api('people/person?id=' + id);
    if (!newest()) return;
    if (r.ok === false) { if (r.network) toast(r.error, 'bad'); person = null; } else person = r;
    renderPerson(); if (data) renderPeople();
  }
  const refreshAll = () => during(data ? 'Updating the matches\u2026' : 'Loading\u2026',
    () => Promise.all([load(), loadClusters(), person ? loadPerson(person.id) : null]));
  /* Save, then bring the tab up to date behind it: the answer is back as soon as the change is saved. */
  async function post(path, body, okMsg, btn) {
    const work = () => act('people/' + path, body, okMsg);
    const r = await (btn ? saving(btn, work) : during('Saving\u2026', work));
    if (r && r.ok !== false) refreshAll();
    return r || { ok: false };
  }

  function renderList() {
    fill(refs.names, (data.people || []).map(p => h('option', { value: p.name })));
  }

  /* ---- faces: the models, and what the indexing run (step 3.9 Faces) has found ---- */
  function renderSetup() {
    const c = data.counts || {}, t = data.task, ro = readOnly(), busy = taskActive();
    const missing = (data.missing_models || []).length > 0;
    let task = null;
    if (t && (busy || (Date.now() / 1000 - (t.finished_at || t.updated_at || 0)) < 3600)) {
      task = h('div', { style: { margin: '8px 0' } },
        h('div', { class: 'small' }, pill(t.status, t.status === 'failed' ? 'bad' : t.status === 'succeeded' ? 'ok' : 'warn', busy), ' ', busy ? (t.phase || '') : ''),
        t.error ? h('div', { class: 'notice bad' }, t.error) : null);
    }
    fill(refs.setup,
      h('div', { class: 'card-head' }, h('h2', null, 'Faces'),
        h('div', { class: 'spacer' },
          missing ? h('button', { class: 'btn small primary', disabled: ro || busy, on: { click: setup } }, 'Download the face models (38 MB)')
            : h('button', { class: 'btn small primary', disabled: ro, on: { click: indexNow } }, 'Index now to find faces'))),
      c.photos !== undefined ? h('div', { class: 'cd-tiles' }, statCard(num(c.photos), 'photographs looked at'), statCard(num(c.faces), 'faces found'),
        statCard(num(c.people), 'people named'), statCard(num(c.labelled), 'faces you named'), statCard(num(c.named_auto), 'faces matched to them'),
        statCard(num(c.unknown), 'faces nobody is matched to')) : null,
      !missing && data.available ? h('div', { class: 'notice warn' }, data.available) : null,
      task,
      h('p', { class: 'small muted', style: { margin: '8px 0 0' } },
        missing ? 'The face models are downloaded once and run on this computer. ' : '',
        'Faces are found by the indexing run, as its step 3.9 Faces: in each photograph while it is converted, and in photographs indexed before without converting them again, so the first run after the download looks at all of them (about 0.1 s each). Follow it on the ', h('a', { href: '#/indexing' }, 'Indexing'), ' tab. ',
        'Name a few faces of each person below; every other face that is clearly theirs is matched automatically, and a weaker match is asked about under the person. Then search with the names: \u201cme and Samidha\u201d, \u201cAvni eating ice cream\u201d, \u201cmy family at the beach\u201d. The names stay in this store, never in the photographs or the index, so renaming or regrouping changes one place.'));
  }
  async function setup() {
    const r = await api('people/setup', {});
    if (r.ok === false) { toast(r.error || 'failed', 'bad'); return; }
    toast('Downloading the face models.', 'ok'); load();
  }
  async function indexNow() {
    const r = await act('index/start', { mode: 'new' });
    if (r.ok !== false) toast(r.already_running ? 'A run is already active: it finds the faces as it goes' : 'Indexing started', r.already_running ? '' : 'ok');
  }

  /* ---- who is this: faces nobody is matched to, in groups of look-alikes ---- */
  // a group shows its first faces; "Show more" adds the rest, and Name applies only to the faces on show
  const expanded = new Set();
  const named = new Map();        // faces just named: "saving", then "saved" until the list is read again
  const typed = new Map();        // names typed but not given yet, by group, so that a refresh does not lose them
  /* A group is known by its first face.  When some of its faces are named the rest come back as a group with another first face:
     they keep the key, so that the group stays open, in its place, with what was typed. */
  const keys = new Map();         // face -> the key of the group it was in when some of that group were named
  let working = null;             // the key of the group last clicked in
  function keyed(list) {
    const used = new Set();
    return list.map(c => {
      const old = c.faces.concat(c.more || []).map(f => keys.get(f)).find(k => k && !used.has(k)), key = old || c.faces[0];
      used.add(key);
      return Object.assign({}, c, { key });
    });
  }
  const shownFaces = c => (expanded.has(c.key) ? c.faces.concat(c.more || []) : c.faces).filter(f => !named.has(f));
  const renderClusters = () => redraw(refs.clusters, drawClusters, working);
  function drawClusters() {
    const ro = readOnly();
    if (!clusters) { fill(refs.clusters, h('div', { class: 'card-head' }, h('h2', null, 'Who is this?')), wait('Loading the faces\u2026')); return; }
    if (clusters.error) { fill(refs.clusters, h('div', { class: 'notice bad' }, clusters.error)); return; }
    const shown = keyed(clusters.clusters || []).filter(c => !hidden.has(c.key) && shownFaces(c).length);
    const body = shown.length ? shown.map(c => {
      const key = c.key, faces = shownFaces(c), chosen = () => faces.filter(f => picked.has(f));
      const input = h('input', { type: 'text', list: 'people-names', placeholder: 'Name (new or existing)', disabled: ro, 'data-k': 'c' + key, value: typed.get(key) || '',
        style: { width: '220px' }, on: { input: () => typed.set(key, input.value) } });
      // the named faces leave the list at once, so the next ones can be named; they come back if they could not be saved
      const name = async () => {
        const n = input.value.trim(); if (!n) { input.focus(); return; }
        const some = chosen(), ids = some.length ? some : faces, all = c.faces.concat(c.more || []);
        working = key; all.forEach(f => keys.set(f, key));
        ids.forEach(f => named.set(f, 'saving')); typed.delete(key); input.value = ''; renderClusters();
        const r = await during('Saving\u2026', () => act('people/name', { name: n, faces: ids }, `Saved: ${ids.length} face(s) named ${n}`));
        if (r.ok === false) { ids.forEach(f => named.delete(f)); if (!typed.get(key)) typed.set(key, n); renderClusters(); return; }
        ids.forEach(f => { named.set(f, 'saved'); picked.delete(f); });
        refreshAll();
      };
      input.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); name(); } });
      const nameBtn = h('button', { class: 'btn small primary', disabled: ro, on: { click: name } });
      const clear = h('button', { class: 'btn small', on: { click: () => pick(() => faces.forEach(f => picked.delete(f))) } }, 'Clear');
      const every = h('button', { class: 'btn small', title: 'then click the few that are someone else', on: { click: () => pick(() => faces.forEach(f => picked.add(f))) } }, 'Select all');
      const imgs = new Map();
      // a click changes the face and the buttons in place: nothing is drawn again
      const pick = change => { working = key; change(); mark(); };
      const mark = () => {
        const n = chosen().length;
        imgs.forEach((img, f) => { img.classList.toggle('picked', picked.has(f)); img.title = picked.has(f) ? 'selected: click to take it out' : 'click to select this face'; });
        nameBtn.textContent = n ? `Name ${num(n)} selected` : faces.length > 1 ? `Name all ${num(faces.length)} shown` : 'Name';
        clear.classList.toggle('hidden', !n); every.classList.toggle('hidden', faces.length < 2 || n === faces.length);
      };
      const tiles = faces.map(f => {
        const tile = faceWithPhoto(f, { class: 'face', on: { click: () => pick(() => { picked.has(f) ? picked.delete(f) : picked.add(f); }) } });
        imgs.set(f, tile.querySelector('img'));
        return tile;
      });
      mark();
      return h('div', { class: 'cluster', 'data-g': key },
        h('div', { class: 'faces' }, tiles,
          c.more && c.more.length && !expanded.has(key)
            ? h('button', { class: 'btn small', style: { alignSelf: 'center' }, title: 'show the rest of this group', on: { click: () => { working = key; expanded.add(key); renderClusters(); } } }, `Show ${num(c.more.length)} more like these`)
            : null),
        h('div', { class: 'row cluster-bar' }, input, nameBtn, every, clear,
          h('button', { class: 'btn small', on: { click: () => { hidden.add(key); renderClusters(); } } }, 'Skip')));
    }) : h('p', { class: 'muted' }, named.size ? 'Bringing the next faces\u2026' : clusters.total ? 'Nothing more to ask in this batch.' : 'No unnamed faces to ask about.');
    // the same Previous / Next 20 above and below the groups; at the bottom they also bring the top of the list back into view
    const nav = (down, below) => {
      const go = to => { skip = to; below && refs.clusters.scrollIntoView({ block: 'start' }); during('Loading\u2026', loadClusters); };
      const prev = skip ? h('button', { class: 'btn small', on: { click: () => go(Math.max(0, skip - 20)) } }, 'Previous 20') : null;
      const next = clusters.total > skip + 20 ? h('button', { class: 'btn small' + (below ? ' primary' : ''), on: { click: () => go(skip + 20) } }, 'Next 20') : null;
      return h(down, { class: below ? 'row' : 'spacer', style: below ? { gap: '8px', marginTop: '10px', alignItems: 'center' } : {} },
        prev, next, below && (prev || next) ? h('span', { class: 'muted small' }, `groups ${num(skip + 1)}\u2013${num(Math.min(clusters.total, skip + 20))} of ${num(clusters.total)}`) : null);
    };
    fill(refs.clusters,
      h('div', { class: 'card-head' }, h('h2', null, 'Who is this?'),
        h('span', { class: 'muted small' }, clusters.total ? `${num(clusters.total)} group(s) of look-alike faces, ${num(clusters.faces)} faces` : ''),
        nav('div', false)),
      h('p', { class: 'small muted', style: { margin: '0 0 6px' } }, 'Faces that look alike are shown together. Click the faces of one person to select them, then give the name: only the selected faces get it, and the others stay here. With none selected, the name is for all the faces you see (“Show more” lists the rest of a group). Naming one group of a person is enough to start: the rest of their faces are matched from it.'),
      body, nav('div', true));
  }

  /* ---- people ---- */
  const groupsOf = id => (data && data.groups || []).filter(g => g.members.includes(id)).map(g => g.id);
  const personOf = id => (data.people || []).find(p => p.id === id) || {};
  const aliasText = id => { const e = edits.get(id); return e && e.aliases !== undefined ? e.aliases : (personOf(id).aliases || []).join(', '); };
  const groupSet = id => { const e = edits.get(id); return new Set(e && e.groups || groupsOf(id)); };
  const same = (a, b) => a.length === b.length && a.every(x => b.includes(x));
  function edit(id, what, value) {
    const e = Object.assign({}, edits.get(id)); e[what] = value;
    if (e.aliases !== undefined && words(e.aliases).join() === (personOf(id).aliases || []).join()) delete e.aliases;
    if (e.groups && same([...e.groups], groupsOf(id))) delete e.groups;
    if (Object.keys(e).length) edits.set(id, e); else edits.delete(id);
    renderPendBar(); paintDetails(id);
  }
  /* After the store is read again: a new group that is there now is known by its id, and people and groups that are gone go. */
  function tidyEdits() {
    for (const [id, e] of [...edits]) {
      if (!personOf(id).id) { edits.delete(id); continue; }
      if (e.groups) e.groups = new Set([...e.groups].map(g => { const g2 = typeof g === 'string' ? data.groups.find(x => x.name.toLowerCase() === g.toLowerCase()) : null; return g2 ? g2.id : g; })
        .filter(g => typeof g === 'string' || data.groups.some(x => x.id === g)));
      if (e.groups && same([...e.groups], groupsOf(id))) delete e.groups;
      if (e.aliases !== undefined && words(e.aliases).join() === (personOf(id).aliases || []).join()) delete e.aliases;
      if (!Object.keys(e).length) edits.delete(id);
    }
  }
  /* The same two things are shown in the list and on the open card: a change in one is painted in both, in place, so that
     nothing under the pointer is drawn again. */
  const rows = new Map();         // person id -> function that paints the row's two cells
  let paintCard = null;           // ... and the open card's fields
  function paintDetails(id) { const row = rows.get(id); if (row) row(); if (person && person.id === id && paintCard) paintCard(); }

  /* The groups of a person: a drop-down of tick boxes, with a field to make a new group. */
  let menu = null, menuFor = null;
  function groupButton(id, ro) {
    let wasOpen = false;
    const b = h('button', { class: 'group-pick', type: 'button', disabled: ro, 'aria-haspopup': 'dialog', 'aria-label': `Groups of ${personOf(id).name}`, on: {
      pointerdown: () => { wasOpen = menuFor === id && menu.matches(':popover-open'); }, click: () => { if (!wasOpen) openMenu(id, b); wasOpen = false; } } });
    b.paint = () => {
      const names = [...groupSet(id)].map(g => typeof g === 'string' ? g : (data.groups.find(x => x.id === g) || {}).name).filter(Boolean);
      fill(b, names.length ? names.join(', ') : h('span', { class: 'muted' }, 'none'), h('span', { class: 'muted', 'aria-hidden': 'true' }, ' \u25be'));
      b.classList.toggle('changed', !!(edits.get(id) || {}).groups);
    };
    b.paint();
    return b;
  }
  function openMenu(id, at) {
    if (!menu) {
      menu = h('div', { class: 'group-menu', popover: 'auto', role: 'dialog', 'aria-label': 'Groups' }); document.body.append(menu);
      window.addEventListener('scroll', () => { if (menu.matches(':popover-open')) menu.hidePopover(); }, { passive: true });
    }
    const draw = () => {
      const mine = groupSet(id), made = new Set([...edits.values()].flatMap(e => [...(e.groups || [])]).filter(g => typeof g === 'string'));
      const box = (g, name, isNew) => h('label', { class: 'check' }, h('input', { type: 'checkbox', checked: mine.has(g), on: { change: e => { const now = groupSet(id); e.target.checked ? now.add(g) : now.delete(g); edit(id, 'groups', now); } } }),
        name, isNew ? h('span', { class: 'muted small' }, '(new)') : null);
      const input = h('input', { type: 'text', placeholder: 'New group', 'aria-label': 'New group', maxlength: 80 });
      const add = () => {
        const n = input.value.trim(); if (!n) return;
        if (n.includes(',')) { toast('A group name cannot have a comma', 'bad'); return; }
        const low = n.toLowerCase(), known = data.groups.find(g => g.name.toLowerCase() === low), staged = [...made].find(m => m.toLowerCase() === low);
        const now = groupSet(id); now.add(known ? known.id : staged || n); edit(id, 'groups', now); draw(); menu.querySelector('input[type=text]').focus();
      };
      input.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); add(); } });
      fill(menu, data.groups.map(g => box(g.id, g.name)), [...made].map(n => box(n, n, true)),
        h('div', { class: 'row', style: { gap: '6px', flexWrap: 'nowrap' } }, input, h('button', { class: 'btn small', on: { click: add } }, 'Add')));
    };
    draw(); menuFor = id; menu.showPopover();
    const b = at.getBoundingClientRect(), m = menu.getBoundingClientRect();
    menu.style.left = Math.max(8, Math.min(b.left, window.innerWidth - m.width - 8)) + 'px';
    menu.style.top = (b.bottom + m.height + 8 > window.innerHeight ? Math.max(8, b.top - m.height - 4) : b.bottom + 4) + 'px';
  }
  /* The other names of a person: a click turns them into a field; leaving it (or Enter) keeps the change for "Save changes",
     Escape puts back what was there. */
  let typing = null;              // { id, was } while a field is open in the list
  function aliasCell(id, ro) {
    const cell = h('span', { class: 'alias-cell' });
    const show = () => {
      const text = aliasText(id), open = () => { typing = { id, was: aliasText(id) }; field(); const i = cell.firstChild; i.focus(); i.select(); };
      fill(cell, h('button', { class: 'alias-text' + ((edits.get(id) || {}).aliases !== undefined ? ' changed' : ''), type: 'button', disabled: ro, title: 'click to change', 'aria-label': `Other names of ${personOf(id).name}: ${text || 'none'}`, on: { click: open } },
        text || h('span', { class: 'muted' }, 'add')));
    };
    const close = () => { if (drawing || !typing || typing.id !== id) return; typing = null; show(); };
    const done = () => { close(); if (cell.firstChild) cell.firstChild.focus(); };
    const field = () => {
      const input = h('input', { type: 'text', 'data-k': 'alias', value: aliasText(id), placeholder: 'me, papa', 'aria-label': `other names of ${personOf(id).name}`, on: {
        input: () => edit(id, 'aliases', input.value),
        keydown: e => { if (e.key === 'Enter') { e.preventDefault(); done(); } else if (e.key === 'Escape') { e.preventDefault(); if (typing) edit(id, 'aliases', typing.was); done(); } },
        blur: close } });
      fill(cell, input);
    };
    cell.paint = () => { if (!typing || typing.id !== id) show(); };
    if (typing && typing.id === id) field(); else show();
    return cell;
  }

  const renderPeople = () => redraw(refs.people, drawPeople);
  function drawPeople() {
    const ps = data.people || [], ro = readOnly();
    rows.clear();
    const row = p => {
      const names = aliasCell(p.id, ro), groups = groupButton(p.id, ro);
      rows.set(p.id, () => { names.paint(); groups.paint(); });
      return h('tr', { class: person && person.id === p.id ? 'sel' : '', 'data-g': 'p' + p.id },
        h('td', null, h('a', { href: '#/people', on: { click: ev => { ev.preventDefault(); loadPerson(p.id); } } }, p.name)),
        h('td', null, names), h('td', null, groups),
        h('td', { class: 'num' }, num(p.photos)), h('td', { class: 'num' }, `${num(p.labelled)} / ${num(p.auto)}`),
        h('td', { class: 'num' }, p.suggested ? num(p.suggested) : ''));
    };
    fill(refs.people, h('div', { class: 'card-head' }, h('h2', null, 'People'), ps.length && !ro ? h('span', { class: 'muted small' }, 'Click the other names or the groups to change them, for as many people as you like, then save them all.') : ''),
      ps.length ? h('div', { class: 'table-wrap' }, h('table', { class: 'plain' },
        h('thead', null, h('tr', null, ['Name', 'Also called', 'Groups', 'Photographs', 'Faces named / matched', 'To check'].map((t, n) => h('th', { class: n >= 3 && n <= 5 ? 'num' : '' }, t)))),
        h('tbody', null, ps.map(row)))) :
        h('p', { class: 'muted' }, 'Nobody is named yet: give a name under “Who is this?”.'));
  }

  let fields = null;              // the name field of the open card, to keep what is typed there over a refresh
  const edited = (id, k, now) => fields && fields.id === id && fields[k].value !== fields[k + '0'] ? fields[k].value : now;
  const renderPerson = () => redraw(refs.person, drawPerson);
  function drawPerson() {
    paintCard = null;
    if (!person) { fields = null; fill(refs.person); refs.person.classList.add('hidden'); return; }
    refs.person.classList.remove('hidden');
    if (person.loading) {
      fields = null;
      fill(refs.person, h('div', { class: 'card-head' }, h('h2', null, person.name), h('div', { class: 'spacer' }, h('button', { class: 'btn small', on: { click: () => loadPerson(null) } }, 'Close'))),
        wait('Loading the photographs\u2026'));
      return;
    }
    const ro = readOnly(), p = person;
    const nameIn = h('input', { type: 'text', 'data-k': 'name', value: edited(p.id, 'name', p.name), disabled: ro, style: { width: '200px' } });
    const aliasIn = h('input', { type: 'text', 'data-k': 'aliases', value: aliasText(p.id), placeholder: 'me, papa', disabled: ro, style: { width: '200px' }, on: { input: () => edit(p.id, 'aliases', aliasIn.value) } });
    const groupsIn = groupButton(p.id, ro);
    paintCard = () => { if (document.activeElement !== aliasIn) aliasIn.value = aliasText(p.id); aliasIn.classList.toggle('changed', (edits.get(p.id) || {}).aliases !== undefined); groupsIn.paint(); };
    paintCard();
    fields = { id: p.id, name: nameIn, name0: p.name };
    const rename = async e => {
      const btn = e.currentTarget;
      const n = nameIn.value.trim(); if (!n || n === p.name) return;
      let r = await saving(btn, () => api('people/rename', { person: p.id, name: n }));
      if (r.merge_needed) {
        if (!await confirmDialog('Merge two people?', `${n} is already a person. ${p.name} and ${n} become one person called ${n}; the faces named ${p.name} are then ${n}'s.`, 'Merge')) return;
        r = await saving(btn, () => api('people/rename', { person: p.id, name: n, merge: true }));
      }
      if (r.ok === false) { toast(r.error || 'failed', 'bad'); return; }
      toast('Saved', 'ok'); fields = null; refreshAll(); if (r.merged_into) loadPerson(r.merged_into);
    };
    const del = async e => {
      const btn = e.currentTarget;
      if (!await confirmDialog(`Forget ${p.name}?`, 'The name and the faces you named go; the faces themselves stay, unnamed.', 'Forget', true)) return;
      const r = await post('delete', { person: p.id }, 'Forgotten', btn); if (r.ok !== false) loadPerson(null);
    };
    const section = (title, note, items, actions) => items.length ? h('div', { style: { marginTop: '12px' } },
      h('h3', { style: { margin: '0 0 4px' } }, title), note ? h('p', { class: 'small muted', style: { margin: '0 0 6px' } }, note) : null,
      h('div', { class: 'faces' }, items.map(it => {
        const tile = h('div', { class: 'facebox' + (pending.has(it.face) ? ' ' + Q_CLASS[pending.get(it.face).op] : '') });
        tile.append(faceWithPhoto(it.face, { title: it.score !== undefined ? `similarity ${it.score}` : '' }), h('div', { class: 'face-actions' }, actions(it, tile)));
        return tile;
      }))) : null;
    const btn = (label, title, fn, op) => h('button', { class: 'btn tiny' + (op && pending.has(op.face) && pending.get(op.face).op === op.op ? ' on' : ''), title, 'data-op': op ? op.op : null, disabled: ro, on: { click: fn } }, label);
    // a tick or a cross is queued, not saved: the face shows what it will become and "Save changes" applies them all
    const yes = (it, tile, why) => btn('\u2713', why, () => queue('confirm', p.id, it.face, tile), { op: 'confirm', face: it.face });
    const no = (it, tile, why) => btn('\u2715', why, () => queue('reject', p.id, it.face, tile), { op: 'reject', face: it.face });
    fill(refs.person,
      h('div', { class: 'card-head' }, h('h2', null, p.name), h('span', { class: 'muted small' }, `${num(p.photos)} photograph(s)`),
        h('div', { class: 'spacer' }, h('button', { class: 'btn small', on: { click: () => loadPerson(null) } }, 'Close'))),
      h('div', { class: 'row', style: { gap: '8px', flexWrap: 'wrap' } },
        h('label', null, 'Name ', nameIn), h('button', { class: 'btn small', disabled: ro, on: { click: rename } }, 'Rename'),
        h('label', null, 'Also called ', aliasIn), h('span', null, 'Groups ', groupsIn),
        h('button', { class: 'btn small danger', disabled: ro, on: { click: del } }, 'Forget')),
      h('p', { class: 'small muted', style: { margin: '6px 0 0' } }, 'A search can use any of these names; give yourself “me” to search “me and Samidha”. Giving the name of another person merges the two.'),
      section('Is this ' + p.name + '?', p.suggested_total ? `${num(p.suggested_total)} face(s) look somewhat like ${p.name}, the closest first.` : '', p.suggested,
        (it, tile) => [yes(it, tile, `yes, ${p.name}`), no(it, tile, `not ${p.name}`)]),
      p.suggested.length > 1 ? h('button', { class: 'btn small', disabled: ro, style: { marginTop: '6px' }, on: { click: () => { p.suggested.forEach(s => { if (!pending.has(s.face) || pending.get(s.face).op !== 'confirm') pending.set(s.face, { op: 'confirm', person: p.id }); }); renderPerson(); renderPendBar(); } } }, `All ${p.suggested.length} shown are ${p.name}`) : null,
      section('Matched automatically', `${num(p.auto_total)} face(s), the least sure first: ✕ the ones that are someone else.`, p.auto,
        (it, tile) => [yes(it, tile, `yes, ${p.name} (named by you from now on)`), no(it, tile, `not ${p.name}`)]),
      section('Named by you', `${num(p.labelled_total)} face(s).`, p.labelled.map(f => ({ face: f })),
        (it, tile) => [btn('\u2715', 'take the name off this face', () => queue('unlabel', p.id, it.face, tile), { op: 'unlabel', face: it.face })]));
  }

  /* ---- groups ---- */
  let newGroup = '';
  const renderGroups = () => redraw(refs.groups, drawGroups);
  function drawGroups() {
    const ro = readOnly(), gs = data.groups || [], ps = data.people || [];
    const nameOf = id => (ps.find(p => p.id === id) || {}).name || '?';
    const newIn = h('input', { type: 'text', 'data-k': 'group', value: newGroup, placeholder: 'family', disabled: ro, style: { width: '160px' }, on: { input: () => { newGroup = newIn.value; } } });
    const create = async e => {
      const n = newIn.value.trim(); if (!n) return;
      const r = await post('group/create', { name: n }, `Group ${n} made`, e.currentTarget);
      if (r.ok !== false && newGroup.trim() === n) { newGroup = ''; newIn.value = ''; }
    };
    const edit = async g => {
      const boxes = ps.map(p => h('label', { class: 'check', style: { display: 'flex' } }, h('input', { type: 'checkbox', value: String(p.id), checked: g.members.includes(p.id) }), p.name));
      const nm = h('input', { type: 'text', value: g.name, style: { width: '200px' } });
      if (!await dialog(`Group ${g.name}`, h('div', null, h('label', null, 'Name ', nm), h('p', { class: 'small muted' }, 'Members:'),
        boxes.length ? h('div', { class: 'grid g2' }, boxes) : h('p', { class: 'muted' }, 'Name some people first.')), { okText: 'Save' })) return;
      if (nm.value.trim() && nm.value.trim() !== g.name) { const r = await act('people/group/rename', { group: g.id, name: nm.value.trim() }); if (r.ok === false) return; }
      await post('group/members', { group: g.id, people: boxes.map(b => b.querySelector('input')).filter(i => i.checked).map(i => Number(i.value)) }, 'Saved');
    };
    const del = async g => { if (await confirmDialog(`Delete group ${g.name}?`, 'The people stay; only the group goes.', 'Delete', true)) post('group/delete', { group: g.id }, 'Deleted'); };
    fill(refs.groups, h('div', { class: 'card-head' }, h('h2', null, 'Groups')),
      gs.length ? gs.map(g => h('div', { class: 'row', style: { gap: '8px', padding: '6px 0', borderTop: '1px solid var(--line)', flexWrap: 'wrap' } },
        h('b', null, g.name), h('span', { class: 'muted' }, g.members.length ? g.members.map(nameOf).join(', ') : 'no members yet'),
        h('div', { class: 'spacer row', style: { marginLeft: 'auto', gap: '6px' } },
          h('button', { class: 'btn small', disabled: ro, on: { click: () => edit(g) } }, 'Edit'),
          h('button', { class: 'btn small danger', disabled: ro, on: { click: () => del(g) } }, 'Delete')))) :
        h('p', { class: 'muted' }, 'A group lets a search say “my family”: the photographs with at least one of its members (besides anyone named).'),
      h('div', { class: 'row', style: { gap: '8px', marginTop: '8px' } }, newIn, h('button', { class: 'btn small', disabled: ro, on: { click: create } }, 'New group')));
  }

  RS.views.people = {
    init(root) {
      refs.setup = h('div', { class: 'card' }); refs.clusters = h('div', { class: 'card', style: { marginTop: '16px' } });
      refs.person = h('div', { class: 'card hidden', style: { marginTop: '16px' } });
      refs.people = h('div', { class: 'card', style: { marginTop: '16px' } }); refs.groups = h('div', { class: 'card', style: { marginTop: '16px' } });
      refs.names = h('datalist', { id: 'people-names' }); refs.pendbar = h('div', { class: 'pendbar hidden', role: 'status' });
      refs.status = h('div', { class: 'people-status hidden', role: 'status' });
      root.append(h('h2', null, 'People'), refs.names, refs.pendbar, refs.status, refs.setup, refs.person, refs.people, refs.groups, refs.clusters);
      for (const [card, title] of [[refs.setup, 'Faces'], [refs.people, 'People'], [refs.groups, 'Groups']]) fill(card, h('div', { class: 'card-head' }, h('h2', null, title)), wait('Loading\u2026'));
      renderClusters();
    },
    show() {
      refreshAll();
      if (RS.openFace) { const f = RS.openFace; RS.openFace = null; openPhoto(f); }       // asked for by the Files tab
    },
    tick() { if (taskActive() && ++ticks % 2 === 0) load().then(() => { if (!taskActive()) loadClusters(); }); },
  };
})();
