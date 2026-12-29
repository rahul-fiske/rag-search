'use strict';
/* Architecture: how indexing, search, the daemons and the clients fit together.
   Every number on this page is fetched from /api/architecture, i.e. from the constants the engine itself uses. */
(function () {
  let A = null, refs = {}, section = 'system', docLoaded = false;
  const SECTIONS = [['system', 'System overview'], ['indexing', 'Indexing pipeline'], ['format', 'Index files'], ['search', 'Search pipeline'],
    ['daemons', 'Daemons & clients'], ['platform', 'This computer'], ['doc', 'Full document']];

  const node = (title, text, opts) => {
    opts = opts || {};
    return h('div', { class: 'node' + (opts.hl ? ' hl' : '') + (opts.store ? ' store' : '') },
      opts.tag ? h('span', { class: 'tag' }, opts.tag) : null,
      opts.live ? h('span', { class: 'live', 'data-live': opts.live }) : null,
      h('h4', null, title), text ? h('p', null, text) : null, opts.extra || null);
  };
  const flow = (...kids) => h('div', { class: 'flow' }, kids);
  const arrow = t => h('div', { class: 'arrow', title: t || '' }, '→');
  const down = t => h('div', { class: 'between' }, '▼ ' + (t || ''));
  const card = (title, sub, ...kids) => h('div', { class: 'card', style: { marginBottom: '16px' } },
    h('div', { class: 'card-head' }, h('h3', null, title), sub ? h('span', { class: 'muted small' }, sub) : null), kids);
  const code = t => h('code', null, t);
  const isProps = x => x && typeof x === 'object' && !(x instanceof Node) && !Array.isArray(x);
  const p = (...k) => isProps(k[0]) ? h('p', k[0], k.slice(1)) : h('p', null, k);
  const table = (head, rows, cls) => h('div', { class: 'table-wrap' }, h('table', { class: cls || '' },
    h('thead', null, h('tr', null, head.map(t => h('th', null, t)))),
    h('tbody', null, rows.map(r => h('tr', null, r.map((c, i) => h('td', { class: i === 0 ? 'nowrap' : '' }, c)))))));
  const fixed = n => (Math.round(n * 1e6) / 1e6).toString();

  /* ---------- pictures ----------
     Hand-drawn SVG built with the DOM (no library, nothing external, CSP-safe).  Every colour
     comes from the theme variables in style.css (.dg rules), so light and dark both work, and
     the viewBox scales the drawing to the card. */
  const SVGNS = 'http://www.w3.org/2000/svg';
  function sv(tag, attrs, ...kids) {
    const el = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v != null && v !== false) el.setAttribute(k, String(v));
    for (const k of kids.flat(Infinity)) if (k != null && k !== false) el.append(k instanceof Node ? k : document.createTextNode(String(k)));
    return el;
  }
  /* A box: bold title, then short lines.  cls: hl (a daemon / the key step), store (files), dim. */
  function dbox(x, y, w, hh, title, lines, cls, live) {
    return sv('g', { class: 'box ' + (cls || '') },
      sv('rect', { x, y, width: w, height: hh, rx: 10 }),
      sv('text', { x: x + 14, y: y + 24, class: 't' }, title),
      (lines || []).filter(l => l != null).map((l, i) => sv('text', { x: x + 14, y: y + 44 + i * 17, class: 's' }, l)),
      live ? sv('circle', { cx: x + w - 18, cy: y + 19, r: 6, class: 'dot', 'data-live-dot': live }, sv('title', null, '')) : null);
  }
  /* An arrow along path d, with an optional label at (lx, ly). */
  const dedge = (id, d, label, lx, ly, anchor, dashed) => [
    sv('path', { d, class: 'edge' + (dashed ? ' dash' : ''), 'marker-end': `url(#ah-${id})` }),
    label ? sv('text', { x: lx, y: ly, class: 'lbl', 'text-anchor': anchor || 'middle' }, label) : null];
  const dhead = (x, y, t) => sv('text', { x, y, class: 'hd' }, t);
  function dsvg(id, w, hh, aria, ...kids) {
    return sv('svg', { class: 'dg', viewBox: `0 0 ${w} ${hh}`, role: 'img', 'aria-label': aria, preserveAspectRatio: 'xMidYMin meet' },
      sv('defs', null, sv('marker', { id: 'ah-' + id, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' },
        sv('path', { d: 'M0,0 L10,5 L0,10 z', class: 'ah' }))),
      kids);
  }
  const figure = (svg, caption) => h('figure', { class: 'dg-fig' }, h('div', { class: 'dg-wrap' }, svg), h('figcaption', null, caption));
  const shortName = s => String(s || '?').split('/').pop();

  function systemDiagram() {
    const hosts = ((A && A.hosts) || []).map(x => x.label);
    const hostLine = hosts.length ? (hosts.join(', ').length > 26 ? hosts.length + ' more hosts' : hosts.join(', ')) : 'any MCP host';
    const E = (...a) => dedge('sys', ...a);
    return dsvg('sys', 1180, 530,
      'System overview: clients call rag_search.api, which talks to the search daemon for queries and the indexer daemon for jobs; the indexer spawns a worker that reads the source folders and writes indexer_workspace; publishing hard-links the workspace into serving, which the search daemon loads.',
      dhead(20, 20, 'CLIENTS · SHORT-LIVED'), dhead(320, 20, 'SHARED FRONT DOOR'), dhead(660, 20, 'DAEMONS · ONE OF EACH'), dhead(990, 20, 'FILES ON DISK'),
      // clients
      dbox(20, 60, 210, 64, 'rag-search CLI', ['administrator (“cli”)', 'search · index · access']),
      dbox(20, 138, 210, 64, 'Claude Desktop / Code', ['MCP · --profile claude', 'seven rag_* tools']),
      dbox(20, 216, 210, 64, 'Other MCP hosts', [hostLine, 'same tools, own identity']),
      dbox(20, 294, 210, 64, 'This dashboard', ['same api calls as the CLI', 'loopback + token'], 'hl'),
      E('M230,92 H316', 'commands', 274, 86), E('M230,170 H316', 'MCP · stdio', 274, 164),
      E('M230,248 H316', 'MCP · stdio', 274, 242), E('M230,326 H316', 'HTTP', 274, 320),
      // front door
      dbox(320, 60, 240, 298, 'rag_search.api', ['the only code that knows', 'the daemon sockets', '', '• starts a daemon on demand', '• one protocol for all clients:', '  JSON lines, Unix sockets', '• list and grep still work', '  when the search daemon', '  is down (dashed path)', '', 'loads no model itself'], 'hl'),
      dbox(320, 400, 240, 108, 'Settings & rules', ['config.json · access.json', 'locations.json', 'written by CLI + dashboard'], 'store'),
      E('M440,358 V396', 'settings · rules', 448, 383, 'start'),
      // daemons
      dbox(660, 60, 230, 110, 'Search daemon', ['both models + the published', 'index, held in memory', 'checks access rules', 'search · grep · list · reload'], 'hl', 'search'),
      dbox(660, 246, 230, 96, 'Indexer daemon', ['one job at a time', 'start · status · cancel', 'stdlib only, tiny'], 'hl', 'indexer'),
      dbox(660, 412, 230, 96, 'Worker process', ['one per job, killable', 'convert · chunk · embed', 'docling + embedding model']),
      E('M560,115 H656', 'queries', 608, 109), E('M560,294 H656', 'jobs', 608, 288),
      E('M760,246 V174', 'reload', 768, 214, 'start'), E('M775,342 V408', 'spawns · can kill', 783, 380, 'start'),
      // files
      dbox(990, 60, 170, 110, 'serving/', ['gen-N ← current', 'published, never', 'edited in place'], 'store'),
      dbox(990, 246, 170, 96, 'indexer_workspace/', ['markup/ + index/', 'per collection'], 'store'),
      dbox(990, 412, 170, 96, 'Source folders', ['docs/ + locations', 'read, never changed'], 'store'),
      E('M990,115 H894', 'loads', 940, 109), E('M1075,246 V174', 'publish', 1083, 214, 'start'),
      E('M890,440 H948 V320 H986', 'writes', 956, 385, 'start'), E('M990,480 H894', 'read only', 940, 474),
      // fallback
      E('M440,60 V44 H1075 V56', 'list · grep read the published files directly when the search daemon is down', 760, 39, 'middle', true));
  }

  /* hardware chip drawn on a box: dark GPU, outlined CPU */
  const hwchip = (x, y, kind) => sv('g', { class: 'hwc ' + kind },
    sv('rect', { x, y, width: 36, height: 17, rx: 5 }), sv('text', { x: x + 18, y: y + 12.5, 'text-anchor': 'middle' }, kind.toUpperCase()));

  /* a setting's value in effect, from the numbered pipeline (/api/architecture -> stages) */
  const stageOf = id => ((A && A.stages) || []).find(s => s.id === id) || { settings: [] };
  const setting = (id, key) => { const r = stageOf(id).settings.find(x => x.id === key); return r ? PL.valueText(r) : '?'; };

  /* ONE pipeline: every box carries the number it has everywhere else (Indexing tab, Settings, page traces, logs). */
  function pipelineDiagram() {
    const live = RS.state.live && RS.state.live.conversion, t = (live && live.totals) || {};
    const br = t.branches || {}, out = t.outcomes || {};
    const n = (...ks) => ks.reduce((a, k) => a + (br[k] || 0), 0);
    const e = A.models.embedding, c = A.chunking;
    const E = (...a) => dedge('idx', ...a);
    const rw = t.runways || {}, rwn = Object.values(rw).reduce((x, y) => x + y, 0);
    const nPhoto = br.photo || 0, nTl = br.timeline || 0, nVid = br.video || 0;
    const mv = Object.entries(t.moves || {}).filter(([k]) => k.endsWith('>d')).reduce((x, [, y]) => x + y, 0);
    const envOf = name => { const key = { RAG_SEARCH_LAYER_FILL: 'indexer.layer_fill', RAG_SEARCH_OCR_FIRST: 'indexer.ocr_first', RAG_SEARCH_RESIDUE: 'indexer.residue' }[name]; const r = (stageOf('3.2').settings || []).find(x => x.id === key); return r ? String(r.value || '') : ''; };
    const lane = (k, y, title, l1, l2, hwk) => [
      dbox(420, y, 340, 70, title, [l1, l2], k === 'd' ? 'hl' : (rw[k] ? 'hl' : null)), hwchip(718, y + 6, hwk)];
    const band = (y, h) => sv('rect', { x: 60, y, width: 1130, height: h, rx: 14, class: 'grp' });
    const plain = d => sv('path', { d, class: 'edge' });
    const kindNote = (k, one, many) => { const n = { photograph: nPhoto, video: nVid, timeline: nTl }[k]; return n ? ` · ${num(n)} ${n === 1 ? one : many} this run` : ''; };
    const exits = [292, 712, 866, 982];                        // where each band's result leaves it, on the right
    return dsvg('idx', 1250, 1410,
      'The indexing pipeline as one numbered list, drawn as a shared head (1, 2 and 3.0 Sniff), one band for each kind of file (documents of pages, photographs, videos, Google Maps Timelines) with its own steps of 3 Convert, and a shared tail (4 to 8). 1 Discover lists the files of every collection (formats that are not read, and the video of a Live Photo, are counted and left out); 2 Fingerprint skips unchanged documents (an unchanged photograph still gets faces, a picture vector or a description it lacks); 3 Convert turns a file into page-marked Markdown. Documents go page by page through 3.1 Profile looks at every page, 3.2 Read sends each page down one of four lanes (a: docling on the text layer, b: OCR for a clean scan, c: the text layer plus the document reader on pictures, d: the document reader for every other scan and photo; a page a cheaper lane doubts goes on to d), 3.3 Gate checks the result, 3.4 Repair re-reads a suspect table cell of a scanned page, 3.5 Reconcile joins tables that run across pages. 3.0 Sniff decides, from the file itself and before any page is looked at, what kind of file this is: a photograph (an image with camera data and little text) takes 3.6 Photo details, 3.7 Locate, 3.9 Faces and 3.10 Describe and is never read by the document reader, a video takes 3.11 Video details and 3.7 Locate, a Google Maps Timeline .json takes 3.8 Timeline and 3.7 Locate, anything else, a photographed page too, goes to 3.1 Profile and the lanes. 3.7 Locate gives every position its area, town and places nearby from the installed map data; 3.9 Faces finds and fingerprints the faces for the People store; 3.10 Describe, after it and before 4 Chunk, writes a machine-written description of the photograph. Then 4 Chunk, 5 Embed with the model loaded once per run (5.2 Picture vectors: one more vector per photograph, from its pixels), 6 Write, 7 Merge per collection and 8 Publish.',
      // shared head: 1, 2 and 3.0
      dhead(20, 24, 'PER RUN, THEN PER DOCUMENT · every kind of file takes these steps'),
      dbox(20, 40, 170, 90, '1 · Discover', ['registered folders', 'and imports; a Live', 'Photo video is left out'], 'store'),
      dbox(240, 40, 180, 90, '2 · Fingerprint', ['SHA-256 of the file +', 'chunk, model and', 'conversion settings'], 'hl'),
      sv('g', { class: 'box hl' }, sv('polygon', { points: '515,40 575,85 515,130 455,85' }),
        sv('text', { x: 515, y: 82, class: 't', 'text-anchor': 'middle' }, 'same as'), sv('text', { x: 515, y: 99, class: 't', 'text-anchor': 'middle' }, 'last time?')),
      dbox(640, 40, 250, 90, 'Skip: keep it', ['seconds for a collection (decided from the', 'record when size and time are the same);', 'a photograph still gets the faces, picture', 'vector or description it lacks'], 'dim'),
      dbox(930, 40, 290, 90, 'One numbered pipeline', ['the numbers are the same in the Indexing', 'tab, Settings, page traces and logs', 'CPU outlined · GPU dark'], 'store'),
      E('M190,85 H236', 'each file', 213, 79), E('M420,85 H451', null), E('M575,85 H636', 'yes', 605, 79), E('M515,130 V166', 'no', 523, 154, 'start'),
      dbox(20, 170, 1160, 78, '3.0 · Sniff  ·  3 Convert begins: what kind of file is this?', ['decided from the file itself, before any page is read: a video (by its extension) · a Google Maps Timeline .json (by its content) · an image with camera data and little text → a photograph', (nPhoto || nTl || nVid) ? `anything else, a photographed page too, is a document of pages  ·  this run: ${num(nPhoto)} photographs · ${num(nVid)} videos · ${num(nTl)} Timelines` : 'anything else, a photographed page too, is a document of pages'], 'hl'), hwchip(1138, 176, 'cpu'),
      // the way each kind takes: a trunk down the left, one band per kind, the results gathered on the right
      plain('M30,248 V982'), E('M30,292 H56', null), E('M30,712 H56', null), E('M30,866 H56', null), E('M30,982 H56', null),
      // ---- pages ----
      band(270, 398),
      dhead(80, 292, 'DOCUMENTS OF PAGES · documents, scans and photographed pages · 3.1–3.5' + (t.pages ? ` · ${num(t.pages)} pages this run` : '')),
      sv('g', { transform: 'translate(40,102)' },
      dbox(40, 300, 150, 76, '3.1 · Profile', [t.pages ? `${num(t.pages)} pages this run` : 'text layer? scan? photo?', 'pictures · ink · script'], 'hl'), hwchip(148, 306, 'cpu'),
      dbox(222, 300, 150, 76, '3.2 · Router', [rwn ? `${num(rwn)} pages sent` : 'cheapest lane that', 'is sure enough'], 'hl'), hwchip(330, 306, 'cpu'),
      lane('a', 204, '3.2a · text layer', `${num(rw.a || 0)} pages · docling, tables ${setting('3.2', 'indexer.table_mode')}`, `compared with the PDF's text layer · ${envOf('RAG_SEARCH_LAYER_FILL') || 'fill'}`, 'cpu'),
      lane('b', 280, '3.2b · OCR', `${num(rw.b || 0)} pages · docling OCR · Tesseract`, `clean scans first · ${envOf('RAG_SEARCH_OCR_FIRST') === 'auto' ? 'on' : 'off (default)'}`, 'cpu'),
      lane('c', 356, '3.2c · text layer + pictures', `${num(rw.c || 0)} pages · reader on the pictures`, `regions too · ${envOf('RAG_SEARCH_RESIDUE') === 'auto' ? 'on' : 'off (default)'}`, 'gpu'),
      lane('d', 432, '3.2d · document reader', `${num(rw.d || 0)} pages · vision model`, mv ? `took over ${mv} pages the others doubted` : 'takes over what a, b and c doubt', 'gpu'),
      dbox(796, 300, 150, 76, '3.3 · Gate', ['coverage · script ·', 'tables · balances'], 'hl'), hwchip(904, 306, 'cpu'),
      dbox(990, 206, 150, 76, '3.4 · Repair', [t.repair_tried ? `${num(t.repaired_cells || 0)} of ${num(t.repair_tried)} fixed` : 'suspect cell of a scan', 're-read; sums must agree'], 'hl'), hwchip(1098, 212, 'gpu'),
      dbox(990, 394, 150, 76, '3.5 · Reconcile', [t.merged_tables ? `${num(t.merged_tables)} tables joined` : 'tables across', 'a page break'], 'hl'), hwchip(1098, 400, 'cpu'),
      E('M190,338 H218', null), E('M372,338 H396', null),
      E('M396,338 V239 H420', null), E('M396,338 V315 H420', null), E('M396,338 V391 H420', null), E('M396,338 V467 H420', null),
      E('M760,239 H776 V338 H792', null), E('M760,315 H776 V338', null), E('M760,391 H776 V338', null), E('M760,467 H776 V338', null),
      E('M946,338 H966 V240 H986', 'suspect', 976, 232, 'middle'), E('M946,350 H966 V432 H986', 'pass', 976, 450, 'middle'),
      E('M1065,282 V390', 'repaired', 1072, 336, 'start'),
      sv('text', { x: 36, y: 514, class: 's' }, 'A page that lane a, b or c doubts after the gate is read again by lane d (b tries Tesseract first). Outcome per page: pass · repaired · low confidence (kept, flagged) · no text · error.'),
      sv('text', { x: 36, y: 532, class: 's' }, 'A photographed page (camera data and a page of text) takes this path too, and gets the photo details (3.6, 3.7) added at the end.')),
      // ---- photographs ----
      band(690, 140),
      dhead(80, 712, 'PHOTOGRAPHS · an image with camera data (or little text) · 3.6, 3.7, 3.9, 3.10 · never read by the document reader' + kindNote('photograph', 'photograph', 'photographs')),
      dbox(80, 726, 200, 80, '3.6 · Photo details', ['time + zone · GPS · camera', 'size · text in the picture'], 'hl'), hwchip(238, 732, 'cpu'),
      E('M280,766 H304', null),
      dbox(308, 726, 250, 80, '3.7 · Locate', ['for every position, from the map', 'data that is installed: area · town ·', 'places within 100 m (no download)'], 'hl'), hwchip(516, 732, 'cpu'),
      E('M558,766 H582', null),
      dbox(586, 726, 230, 80, '3.9 · Faces', ['YuNet finds each face, SFace', 'fingerprints it: People store;', 'indexed photos are looked at only'], 'hl'), hwchip(774, 732, 'cpu'),
      E('M816,766 H840', null),
      dbox(844, 726, 250, 80, '3.10 · Describe', ['a vision model writes a short', 'machine-written description; one', 'process holds it; cached by photo'], 'hl'), hwchip(1052, 732, 'gpu'),
      sv('text', { x: 80, y: 822, class: 's' }, 'Photographs left undescribed, or described by an older model or prompt, are described by the next runs (500 a run, each one publishes).'),
      // ---- videos ----
      band(846, 100),
      dhead(80, 866, 'VIDEOS · known by their extension · 3.11, 3.7, 3.10 · the header facts and what three frames show, not the sound' + kindNote('video', 'video', 'videos')),
      dbox(80, 878, 340, 62, '3.11 · Video details', ['time + zone · GPS · camera · size · duration'], 'hl'), hwchip(378, 884, 'cpu'),
      E('M420,909 H444', null),
      dbox(448, 878, 340, 62, '3.7 · Locate', ['area · town · places within 100 m'], 'hl'), hwchip(746, 884, 'cpu'),
      // ---- timelines ----
      band(962, 100),
      dhead(80, 982, 'GOOGLE MAPS TIMELINES · a .json recognised by its content · 3.8, 3.7 · one that is not one goes on as pages' + kindNote('timeline', 'Timeline', 'Timelines')),
      dbox(80, 994, 340, 62, '3.8 · Timeline', ['a day-by-day log of visits and journeys'], 'hl'), hwchip(378, 1000, 'cpu'),
      E('M420,1025 H444', null),
      dbox(448, 994, 340, 62, '3.7 · Locate', ['area · town · places within 100 m'], 'hl'), hwchip(746, 1000, 'cpu'),
      // the results gathered
      ...exits.map(y => plain(`M1190,${y} H1220`)), plain('M1220,292 V1112'), E('M1220,1112 H1194', null),
      dbox(60, 1082, 1130, 62, 'One result for every kind', ['page-marked Markdown (a details section for a photograph, a video or a Timeline) + a trace of every page'], 'store'),
      E('M155,1144 V1186', null),
      // shared tail: 4 .. 8
      sv('g', { transform: 'translate(40,614)' },
      dhead(132, 560, 'THEN, FOR EVERY KIND: 4 PER DOCUMENT · 5 ONCE PER RUN, MODEL LOADED A SINGLE TIME · 6 PER DOCUMENT · 7–8 PER COLLECTION'),
      dbox(20, 576, 190, 100, '4 · Chunk', [`~${c.size} tokens, ~${c.overlap} overlap`, 'never across a page', 'page + heading kept'], null), hwchip(168, 582, 'cpu'),
      dbox(257, 576, 190, 100, '5 · Embed', [shortName(e.name), `${e.dim || 1024}-d vectors, batch ${e.batch}`, `≤ ${e.max_seq} tokens per chunk`], 'hl'), hwchip(405, 582, 'gpu'),
      dbox(494, 576, 190, 100, '6 · Write', ['nodes.json', 'embeddings.npy', 'index.meta.json last'], 'store'),
      dbox(731, 576, 190, 100, '7 · Merge', ['_all/ per collection', 'concatenate, no', 're-embedding']),
      dbox(968, 576, 190, 100, '8 · Publish', ['hard-link → serving/gen-N', 'switch “current” symlink', 'old one removed on reload'], 'hl'),
      dbox(257, 700, 190, 70, '5.2 · Picture vectors', ['photographs: one vector', 'from the pixels (SigLIP 2)'], 'hl'), hwchip(405, 706, 'gpu'),
      E('M352,676 V696', null),
      E('M210,626 H253', 'new chunks', 232, 620), E('M447,626 H490', null), E('M684,626 H727', null), E('M921,626 H964', null)));
  }

  function searchDiagram() {
    const m = A.models, f = A.fusion;
    const E = (...a) => dedge('srch', ...a);
    const pic = m.picture || { name: '', enabled: false };
    return dsvg('srch', 1180, 410,
      'Search pipeline: the query passes an access check, then a keyword (BM25), a vector (cosine) and a picture-vector branch (the query against every photograph\'s picture vector) each rank candidates in every allowed collection; reciprocal rank fusion merges the lists into one pool, a photograph being one candidate; the reranker re-orders the best candidates (a multimodal reranker looks at the picture of each photograph) and the top k are returned.',
      dbox(20, 105, 130, 90, 'Query', ['text + top_k', 'collections'], 'store'),
      dbox(190, 105, 150, 90, 'S1 · Access check', ['forbidden =', 'unknown, like', 'a typo'], 'hl'),
      dbox(390, 30, 220, 100, 'S2 · Keyword · BM25', ['exact terms, IDs, versions', `k1 ${A.keyword.k1} · b ${A.keyword.b}`, 'best pool_n over all'], null),
      dbox(390, 170, 220, 100, 'S3 · Vectors · cosine', ['meaning, paraphrases', shortName(m.embedding.name), 'best pool_n over all'], null),
      dbox(390, 300, 220, 90, 'S3b · Picture vectors', pic.enabled ? ['photographs by what they show', shortName(pic.name), '"a photo of …" vs each picture'] : ['switched OFF (Models tab):', 'no picture vectors made', 'or searched'], pic.enabled ? null : 'dim'),
      dbox(660, 105, 150, 90, 'S4 · Fuse · RRF', [`Σ 1/(${f.k} + rank)`, 'one pool, a photo', 'is one candidate'], 'hl'),
      dbox(850, 105, 150, 90, 'S5 · Rerank', [shortName(m.reranker.name), m.reranker.enabled ? 'query + chunk read' : 'switched OFF:', m.reranker.enabled ? 'together, 0 – 1' : 'RRF order used'], m.reranker.enabled ? 'hl' : 'dim'),
      dbox(1040, 105, 120, 90, 'S6 · Top k', ['page, heading,', 'snippet, score'], 'store'),
      E('M150,150 H186', null),
      E('M340,150 H365 V80 H386', null), E('M340,150 H365 V220 H386', null), E('M365,220 V345 H386', null),
      E('M610,80 H635 V135 H656', null), E('M610,220 H635 V165 H656', null), E('M610,345 H635 V165', null),
      E('M810,150 H846', `≤ ${m.reranker.cap}`, 828, 144), E('M1000,150 H1036', 'top_k', 1018, 144),
      sv('text', { x: 20, y: 404, class: 's' }, 'grep is a separate path: a regular-expression scan of the converted Markdown, no models, answers even while they load.'));
  }

  /* ---------- 1. system overview ---------- */
  function sysView() {
    return [
      card('How the pieces fit', 'the dots on the daemons are live',
        figure(systemDiagram(), 'Reads and writes never meet: indexing writes only to indexer_workspace/, searches read only the published serving/ generation, and “publish” is the one step that moves data from one side to the other. Source folders are only ever read.')),
      card('Design rules that shape everything else', null, h('ul', { class: 'tight' },
        h('li', null, 'Front-ends never load a model. Only the search daemon (queries) and the worker (indexing) do.'),
        h('li', null, 'Only the indexer writes indexes; only ', code('publish'), ' makes them visible; searches always see one consistent generation.'),
        h('li', null, 'Source documents are never changed or deleted. Deleting a collection removes only its converted Markdown and index from the workspace.'),
        h('li', null, 'Everything is local: no network calls at run time. Models are downloaded only when you ask (Models tab, or rag-search models / setup) and then come from the local cache.'),
        h('li', null, 'Restricting a collection changes what a client can list, search or grep immediately; a restricted collection looks like a missing one.')),
        p({ class: 'small muted' }, 'Where the documents come from is on the ', h('a', { href: '#/collections' }, 'Collections'), ' tab; every setting, its value in effect and where it is stored on the ',
          h('a', { href: '#/settings' }, 'Settings'), ' tab; the models on the ', h('a', { href: '#/models' }, 'Models'), ' tab.'))];
  }

  /* ---------- 2. indexing ---------- */
  function idxView() {
    const c = A.chunking;
    return [
      card('The indexing pipeline, one numbered list', 'the same numbers are used in the Indexing tab, Settings, page traces and logs',
        figure(pipelineDiagram(), 'Every document is handled on its own and takes the same way: fingerprinted, sorted by 3.0 Sniff, converted by the steps of its kind (one band each), then chunked, embedded, written, merged and published. Only a changed document is converted and chunked. 3.0 Sniff decides what kind of file it is: a document goes page by page (3.1–3.5); a photograph (an image with camera data and little text) takes 3.6, 3.7, 3.9 and 3.10 and is never read by the document reader; a video takes 3.11 and 3.7 (its header facts, not its frames); a Google Timeline .json takes 3.8 and 3.7. 3.9 Faces finds the faces (a photograph indexed before is looked at without being converted again) and 3.10 Describe writes a machine-written description of a photograph after it and before 4 Chunk; the next runs catch up what was left, 500 a run. The embedding model is loaded once per run for all new chunks. index.meta.json is written last, so a half-written document is never mistaken for a finished one, and nothing becomes searchable until publish.'),
        h('ul', { class: 'tight' },
          h('li', null, h('b', null, 'Chunks: '), `split at the page markers, so a chunk never straddles two pages; tables and code are kept whole where they fit; packed to about ${c.size} estimated tokens with about ${c.overlap} of overlap; each records page, nearest heading and source.`),
          h('li', null, h('b', null, 'Keyword index: '), `built in memory by the search daemon from the chunk text, not stored. Compound tokens such as `, code('9.16.1'), ` are kept whole and also split, so identifiers and their parts both match (BM25, k1 ${A.keyword.k1}, b ${A.keyword.b}).`)),
        p({ class: 'small muted' }, 'What each stage does and the settings it uses, with the values in effect: the ', h('a', { href: '#/settings' }, 'Settings'), ' tab, one card per stage.')),
      card('When is a document re-indexed?', 'the redone stages are numbered',
        table(['Changes', 'What is redone'], [
          ['the source file (SHA-256)', '3 convert · 4 chunk · 5 embed · 6 write'],
          ['chunk size / overlap, chunker version, tokenizer version, index format', '4 chunk · 5 embed · 6 write (the Markdown is reused)'],
          ['embedding model', '4 chunk · 5 embed · 6 write (the Markdown is reused)'],
          ['conversion settings (OCR, tables, routing, a lane switched on, the document reader or repair switched off)', '3 convert · 4 chunk · 5 embed · 6 write (pages come from the page cache)'],
          ['map data downloaded or updated (Models tab, Maps) · Refresh places', '3.7 locate again, only for the photographs and Timeline files whose map cells changed · 4 chunk · 5 embed · 6 write (a photograph is updated in place: its picture is not read again, its description is kept)'],
          ['a photograph description (a new model or prompt, or a photograph left undescribed)', '3.10 describe · 4 chunk · 5 embed · 6 write (cached by photograph, model and prompt; nothing else is converted again)'],
          ['the face models are downloaded (People tab) or a photograph has no faces on record yet', '3.9 faces only: the People store changes, nothing is converted, chunked or embedded again'],
          ['nothing', '2 fingerprint only: skipped, seconds for a whole collection']]))];
  }

  /* ---------- 3. files ---------- */
  function fieldTable(fields) { return table(['Field', 'Meaning'], Object.entries(fields).map(([k, v]) => [code(k), v])); }
  function fmtView() {
    const ix = A.index;
    return [
      card('Where the index lives', 'under the home folder: ' + A.paths.home,
        h('pre', null, `indexer_workspace/                       written by the worker (and collection import / delete)
  markup/<collection>/<doc>.md            page-annotated Markdown (+ .md.sha256 of the source)
  index/<collection>/<doc>/
    nodes.json                            the chunks: id, text, metadata
    embeddings.npy                        float32 matrix, one row per chunk, same order as nodes.json
    index.meta.json                       written LAST: fingerprint + sizes + timings
  index/<collection>/_all/                merged view of the collection
    nodes.json  embeddings.npy  merge.manifest.json
  index/<collection>/collection.origin.json   only for imported collections

serving/                                  what the search daemon reads
  gen-000042/                             immutable, hard-linked; only the live one is kept
    catalog.json                          generation, content_sha, model, collections, documents
    index/<collection>/_all/…   markup/…
  current -> gen-000042                   symlink, switched atomically`)),
      card('Vector format', null, h('ul', { class: 'tight' },
        h('li', null, code('embeddings.npy'), ': NumPy ', code('float32'), ' array of shape (chunks, ' + (A.models.embedding.dim || 'dim') + '). Row i belongs to node i of nodes.json.'),
        h('li', null, 'Vectors are L2-normalised, so the dot product of two vectors is their cosine similarity.'),
        h('li', null, 'There is no ANN structure (no HNSW/IVF): the whole matrix is held in memory and searched exactly with one matrix-vector product. At this scale that is both exact and fast, and there is nothing to tune or rebuild.'),
        h('li', null, 'The search daemon loads text and vectors into memory once per collection and builds the keyword index from the text; memory use is on the Overview tab.'))),
      h('details', { class: 'fold' }, h('summary', null, 'The fields of nodes.json, index.meta.json and catalog.json'),
      h('div', { class: 'split' },
        card('nodes.json', 'format ' + ix.format, p(code('{"format": 1, "nodes": [ … ]}'), ' one entry per chunk:'), fieldTable(ix.node_fields),
          h('pre', null, `{ "id": "…", "text": "## Enabling MFA\\n…",
  "metadata": { "page_label": "12", "heading": "Enabling MFA", /* "confidence": "low" appears only on flagged pages */
    "file_name": "Authentication_and_access_control",
    "source_name": "Authentication_and_access_control.pdf",
    "collection": "security", "doc_path": "…", "src_path": "/…/docs/security/…pdf" } }`)),
        card('index.meta.json', 'the completeness marker', fieldTable(ix.meta_fields))),
      card('catalog.json (per generation)', null, fieldTable(ix.catalog_fields),
        p({ class: 'small muted' }, 'The search daemon compares each collection’s manifest_sha and the model with what it already holds; matching collections are reused from memory and only changed ones are loaded.')))];
  }

  /* ---------- 4. search ---------- */
  function rrfCalc() {
    const K = A.fusion.k;
    const rows = [['exact term in the text', 1, 9], ['paraphrase, no shared words', '', 1], ['fairly good in both', 3, 4], ['in another collection, good keyword hit', 2, '']];
    const wrap = h('div');
    const inputs = rows.map(r => [h('input', { type: 'number', min: 1, value: r[1], placeholder: '–', style: { width: '64px' } }),
      h('input', { type: 'number', min: 1, value: r[2], placeholder: '–', style: { width: '64px' } })]);
    const out = h('tbody');
    const calc = () => {
      const vals = rows.map((r, i) => {
        const a = parseInt(inputs[i][0].value, 10), d = parseInt(inputs[i][1].value, 10);
        const pa = a > 0 ? 1 / (K + a) : 0, pd = d > 0 ? 1 / (K + d) : 0;
        return { name: r[0], a, d, pa, pd, s: pa + pd };
      });
      const order = vals.slice().sort((x, y) => y.s - x.s);
      fill(out, vals.map(v => h('tr', null, h('td', null, v.name), h('td', null, inputs[vals.indexOf(v)][0]), h('td', null, inputs[vals.indexOf(v)][1]),
        h('td', { class: 'num mono' }, v.a > 0 ? `1/(${K}+${v.a}) = ${fixed(v.pa)}` : '–'), h('td', { class: 'num mono' }, v.d > 0 ? `1/(${K}+${v.d}) = ${fixed(v.pd)}` : '–'),
        h('td', { class: 'num mono' }, h('b', null, fixed(v.s))), h('td', { class: 'num' }, chip('#' + (order.indexOf(v) + 1), order.indexOf(v) === 0 ? 'ok' : '')))));
    };
    for (const pair of inputs) for (const i of pair) i.addEventListener('input', calc);
    wrap.append(h('div', { class: 'table-wrap' }, h('table', null,
      h('thead', null, h('tr', null, ['Chunk', 'Rank in keyword list', 'Rank in vector list', 'Keyword share', 'Vector share', 'RRF score', 'Fused'].map((t, i) => h('th', { class: i > 0 ? 'num' : '' }, t)))), out)));
    calc();
    return wrap;
  }
  function searchView() {
    const f = A.fusion, m = A.models, L = A.limits, pools = A.pools;
    return [
      card('One query, step by step', 'every collection the client may use is searched; all share one candidate pool',
        figure(searchDiagram(), `Keyword search finds exact identifiers, vector search finds paraphrases, picture vectors find what a photograph shows; fusion needs no score calibration because it uses only ranks. Each branch keeps max(4 × top_k, 20) chunks per collection; at most ${m.reranker.cap} reach the reranker, which reads query and chunk together. Default top_k is ${L.top_k_default}, at most ${L.top_k_max}; snippets are cut to ${L.snippet_chars} characters.`)),
      card('Why fuse ranks instead of scores?', null,
        p('BM25 scores are unbounded and depend on the collection; cosine similarities sit in a narrow band. Adding them needs careful calibration. RRF only uses ', h('i', null, 'positions'), ', so the two lists combine without tuning: a chunk near the top of both lists beats one that is first in only one, and the constant ',
          code('k = ' + f.k), ' keeps a single first place from dominating.'),
        h('div', { class: 'formula' }, `RRF(chunk) = 1/(${f.k} + rank_keyword) + 1/(${f.k} + rank_vector)   (rank starts at 1; a missing list adds 0)`),
        h('h4', { style: { marginTop: '14px' } }, 'Try it: change the ranks'), rrfCalc(),
        p({ class: 'small muted' }, 'Pool sizes: each retriever keeps max(4 × top_k, 20) chunks per collection; min(max(2 × top_k, 15), ' + m.reranker.cap + ') go to the reranker, which is too slow to read every chunk. The settings of S1–S6 are on the ', h('a', { href: '#/settings' }, 'Settings'), ' tab.'))];
  }

  /* ---------- 6. daemons ---------- */
  function daemonsView() {
    return [
      card('Who talks to whom', 'live status on the daemon boxes',
        h('div', { class: 'lanes' },
          h('div', { class: 'lane' }, h('h4', null, 'Clients'),
            node('CLI', 'client “cli”: administrator, may use every collection, the only writer of access.json besides this dashboard.'),
            node('MCP adapter: Claude', 'one process per host; identity fixed by --profile claude.'),
            ((A && A.hosts) || []).map(x => node('MCP adapter: ' + x.label, `identity fixed by --profile ${x.name}; tools identical to Claude’s.`)),
            node('Dashboard', 'this page. Runs its own searches as “cli” or “as” another client, flagged so they are not counted as that client connecting.', { hl: true })),
          h('div', { class: 'lane' }, h('h4', null, 'Search daemon'),
            node('Search daemon', 'single instance (flock on run/search.alive). Socket run/search.sock. Reloads generations off to the side and swaps them in with one pointer change.', { live: 'search', hl: true }),
            h('div', { class: 'between' }, 'state: starting → loading_models → loading_index → ready (or error)'),
            node('What it keeps in memory', 'per collection: chunk text, vectors, BM25 postings; both models; the access rules; the set of client names it has served.', { store: true })),
          h('div', { class: 'lane' }, h('h4', null, 'Indexer daemon'),
            node('Indexer daemon', 'single instance (flock on run/indexer.alive). Socket run/indexer.sock. Stdlib only, so it stays tiny. Only writer of job records.', { live: 'indexer', hl: true }),
            h('div', { class: 'between' }, 'spawns, tails events, can kill the whole process group'),
            node('Worker', 'python -m rag_search.core.worker <job-id>. Reads jobs/<id>.json, writes indexer_workspace/ and jobs/<id>.events.jsonl.', { tag: 'own process group' })))),
      h('div', { class: 'split' },
        card('Lifecycle and a search, end to end', null, h('ul', { class: 'tight' },
          h('li', null, 'Both daemons start on demand the first time a client needs them, or at login via ', code('rag-search service install'), '; by default they never exit by themselves.'),
          h('li', null, 'A search: the host calls ', code('rag_search'), '; the adapter sends one JSON line with its client name to run/search.sock; the daemon applies the access rules, waits if models are still loading, runs the pipeline on the current generation and replies with hits and timings.'),
          h('li', null, 'If the search daemon is down, list and grep read the published files directly; search needs the daemon (it holds the models).'),
          h('li', null, 'Stopping the indexer cancels the active run; finished documents and pages are kept.'),
          h('li', null, 'A client’s identity is declared (', code('--profile NAME'), '), not authenticated: a guard against mix-ups. A restricted collection is invisible to other clients, like a missing one.'))),
        card('Indexing job states', null, table(['State', 'Meaning'], [
          [pill('queued', ''), 'accepted, worker not started yet'], [pill('running', 'warn'), 'worker active: convert → chunk → embed → merge'],
          [pill('succeeded', 'ok'), 'everything indexed and published'], [pill('partial', 'warn'), 'some documents failed; the rest is published'],
          [pill('failed', 'bad'), 'nothing could be published (also a run stopped as stalled)'], [pill('cancelled', ''), 'cancelled by a user'], [pill('interrupted', 'warn'), 'daemon or machine stopped mid-run']]))),
      p({ class: 'small muted' }, 'The wire protocol, the error codes and the access rules in full are in the ', h('a', { href: '#/architecture/doc' }, 'full document'), '.')];
  }

  /* ---------- 6b. platforms: what each kind of machine gets, this one highlighted ---------- */
  function platformView() {
    const m = (A && A.machine) || {};
    const KINDS = [
      ['apple_silicon', 'Apple Silicon Mac', ['Apple GPU (Metal), half precision', 'Reader: MLX (Qwen3-VL, PaddleOCR-VL)', 'Scans: reader, Apple Vision, docling OCR, Tesseract', 'Start at login: launchd', 'Data: ~/Library/Application Support']],
      ['intel_mac', 'Intel Mac', ['CPU, full precision (int8 opt-in)', 'Reader: none yet (CPU reader planned)', 'Scans: Apple Vision, docling OCR, Tesseract', 'Start at login: launchd', 'Older stack: torch 2.2, docling 2.7x']],
      ['linux', 'Linux (prepared)', ['CPU, or a CUDA card (RAG_SEARCH_DEVICE=cuda)', 'Reader: none yet (CPU reader planned)', 'Scans: docling OCR, Tesseract', 'Start at login: systemd (user service)', 'Data: $XDG_DATA_HOME or ~/.local/share']]];
    const W = 900, bw = 280, gap = 30, x0 = 10, y1 = 120;
    const here = KINDS.find(k => k[0] === m.kind);
    const kids = [
      dhead(10, 18, 'ONE CODE BASE, THREE KINDS OF MACHINE'),
      dbox(x0, 30, W - 20, 56, 'machine.py: the one place that asks what machine this is',
        ['decisions by capability (GPU, MLX, Apple Vision, CUDA, service manager, data folder), worked out at every call'], 'store')];
    KINDS.forEach(([id, title, lines], i) => {
      const x = x0 + i * (bw + gap), on = id === m.kind;
      kids.push(dedge('pl', `M${x + bw / 2},86 L${x + bw / 2},${y1 - 2}`, null));
      kids.push(dbox(x, y1, bw, 150, title + (on ? '  (this computer)' : ''), lines, on ? 'hl' : ''));
    });
    const svg = dsvg('pl', W, 290, 'What each kind of machine gets', kids,
      dhead(10, 296, 'THE SAME ON EVERY MACHINE'),
      sv('text', { x: 10, y: 316, class: 's' }, 'indexing, BM25 + dense + rerank search, the dashboard, the MCP server, docling reading of text, Office files and PDFs with a text layer'));
    svg.setAttribute('viewBox', `0 0 ${W} 330`);
    const row = (k, v) => [k, String(v == null || v === '' ? '-' : v)];
    return [
      card('What this computer is', 'from rag-search’s machine layer (machine.py)', figure(svg, here ? here[1] + ' is highlighted.' : 'This kind of machine is not one of the three.')),
      card('This computer, in numbers', null, table(['', ''], [
        row('Kind', m.kind), row('System', (m.system || '') + ' ' + (m.arch || '')), row('Memory', m.ram_gb ? m.ram_gb + ' GB' : ''),
        row('Models run on', m.device), row('Bytes per weight', m.weight_bytes), row('CPU cores (physical)', m.cpu_cores),
        row('Reader backends', (m.reader_backends || []).join(', ') || 'none'), row('Apple Vision', m.apple_vision ? 'yes' : 'no'),
        row('Service manager', m.service_manager || 'none yet'), row('Package manager', m.package_manager || '-')])),
      m.note ? p({ class: 'small muted' }, m.note) : null];
  }

  /* ---------- 7. full document ---------- */
  async function docView() {
    const box = refs.body;
    fill(box, empty('Loading…'));
    const r = await api('help');
    if (r.ok === false) { fill(box, h('div', { class: 'notice bad' }, r.error || 'cannot load')); return; }
    const d = r.architecture_doc || {}; const md = h('div', { class: 'md' });
    md.innerHTML = d.html || '<p>The architecture document is not packaged with this install.</p>';
    const toc = h('nav', { class: 'toc', 'aria-label': 'Contents' }, h('h4', null, 'Contents'), (d.toc || []).map(t => h('a', { href: '#/architecture/doc', class: 'l' + t.level, on: { click: e => { e.preventDefault(); const el = md.querySelector('#' + CSS.escape(t.id)); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' }); } } }, t.title)));
    fill(box, h('div', { class: 'with-toc' }, toc, md));
    docLoaded = true;
  }

  const BUILD = { system: sysView, indexing: idxView, format: fmtView, search: searchView, daemons: daemonsView, platform: platformView };

  function refreshLive() {
    const s = searchStatus(), i = indexerStatus();
    for (const el of $$('[data-live]', refs.body)) {
      const st = el.dataset.live === 'search' ? s : i;
      patch(el, pill(st.label, st.cls, st.busy));
    }
    for (const el of $$('[data-live-dot]', refs.body)) {
      const st = el.dataset.liveDot === 'search' ? s : i;
      el.setAttribute('class', 'dot ' + (st.cls || ''));
      el.firstChild.textContent = (el.dataset.liveDot === 'search' ? 'search daemon: ' : 'indexer daemon: ') + st.label;
    }
  }

  function render() {
    for (const b of $$('button[data-s]', refs.nav)) b.classList.toggle('on', b.dataset.s === section);
    if (section === 'doc') { docView(); return; }
    if (!A) { fill(refs.body, empty('Loading…')); return; }
    fill(refs.body, h('div', { class: 'explain-wrap' }, BUILD[section]()));
    refreshLive();
  }

  function go(s) {
    section = s;
    if (location.hash !== '#/architecture/' + s) history.replaceState(null, '', '#/architecture/' + s);
    render();
  }

  RS.views.architecture = {
    init(root) {
      refs.nav = h('div', { class: 'subnav' }, SECTIONS.map(([k, t]) => h('button', { type: 'button', 'data-s': k, on: { click: () => go(k) } }, t)));
      refs.body = h('div');
      root.append(h('h2', null, 'Architecture'),
        p({ class: 'muted' }, 'How documents become searchable, how a query is answered, and how the daemons and clients cooperate. Numbers come from the running engine, so this page cannot drift from the code.'),
        refs.nav, refs.body);
      api('architecture').then(r => { if (r.ok === false) { fill(refs.body, h('div', { class: 'notice bad' }, r.error || 'cannot load')); return; } A = r; if (RS.current === 'architecture') render(); });
    },
    show() {
      const want = location.hash.split('/')[2];
      const next = SECTIONS.some(s => s[0] === want) ? want : section;
      if (next !== section || !refs.body.childNodes.length || refs.body.dataset.s !== next) { section = next; refs.body.dataset.s = next; render(); }
      else for (const b of $$('button[data-s]', refs.nav)) b.classList.toggle('on', b.dataset.s === section);
    },
    update() { if (A && section !== 'doc') refreshLive(); },
    tick() {},
  };
})();
