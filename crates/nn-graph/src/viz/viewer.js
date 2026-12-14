const $ = (id) => document.getElementById(id);
const esc = (value) =>
  String(value ?? '').replace(
    /[&<>"']/g,
    (c) =>
      ({
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#39;',
      })[c],
  );
const number = (n) => (n == null ? 'Unavailable' : n.toLocaleString('en-US'));
const compact = (n) =>
  new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 2 }).format(n);
function bytes(n) {
  if (n == null) return 'Unavailable';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'];
  const i = Math.min(units.length - 1, Math.max(0, Math.floor(Math.log2(n || 1) / 10)));
  return number(Number((n / 1024 ** i).toFixed(2))) + ' ' + units[i];
}
const card = (title, body, info = '') =>
  `<section class="card"><div class="cardhead"><h2>${esc(title)}</h2><span class="hint">${esc(info)}</span></div>${body}</section>`;
const pairs = (rows) =>
  '<dl>' +
  rows
    .filter(([, v]) => v != null && v !== '')
    .map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`)
    .join('') +
  '</dl>';
const option = (value, label, selected) =>
  `<option value="${esc(value)}" ${value === selected ? 'selected' : ''}>${esc(label)}</option>`;
const pretty = (obj) => `<pre>${esc(JSON.stringify(obj, null, 2))}</pre>`;
const sourceDetails = (title, obj) =>
  obj ? `<details><summary>${esc(title)}</summary>${pretty(obj)}</details>` : '';
const scopeNote = (msg) => `<div class="notice">${esc(msg)}</div>`;
const net = () => BUNDLE.networks.find((n) => n.id === state.net) || BUNDLE.networks[0];
const inventory = () => BUNDLE.inventories?.[net().id] || BUNDLE.inventories?.[''];
const packet = () => net().kind === 'packet';
const configOnly = () => net().kind === 'config';
const hasOps = () => net().graph.nodes.length > 0;
const state = {
  net: BUNDLE.default_network,
  view: 'overview',
  section: '',
  op: null,
  query: '',
  weightSet: '',
  weightBlock: '',
  role: '',
  page: 0,
  sort: 'size',
  diagram: false,
};
const models = new Map();
const blockColors = ['var(--accent)', 'var(--series-2)', 'var(--stem)', 'var(--furrow)', 'var(--series-base)', 'var(--mark-dot)'];
function opName(n) {
  const value = typeof n.detail === 'object' && n.detail ? Object.values(n.detail)[0] : null;
  if (typeof value === 'string') return value.replace(/([a-z])([A-Z])/g, '$1_$2').toLowerCase();
  if (n.op === 'reduce' && value?.kind) return 'reduce_' + value.kind.toLowerCase();
  return n.op;
}
function prepare() {
  if (models.has(net().id)) return models.get(net().id);
  const g = net().graph,
    sections = new Map(),
    sectionOf = [],
    consumers = g.tensors.map(() => []);
  const weights = new Map(),
    stages = new Map(net().stages.map((s) => [s.id, []]));
  const blockById = new Map(g.blocks.map((b) => [b.id, b]));
  let lastRun = null;
  for (const n of g.nodes) {
    const stage = net().stages.find((s) => s.id === n.stage);
    if (n.block) lastRun = null;
    else if (!lastRun || lastRun.stage !== n.stage) lastRun = { key: 'r:' + n.id, stage: n.stage };
    const key = n.block ? 'b:' + n.block : lastRun.key;
    if (!sections.has(key))
      sections.set(key, { label: n.block || stage?.name || 'Operations', nodes: [] });
    sections.get(key).nodes.push(n.id);
    sectionOf[n.id] = key;
    stages.get(n.stage)?.push(n.id);
    for (const t of new Set(n.inputs)) consumers[t].push(n.id);
  }
  for (const t of g.tensors) {
    if (t.origin !== 'weight') continue;
    const key = t.name || t.id;
    if (weights.has(key)) {
      weights.get(key).users.push(...consumers[t.id]);
      continue;
    }
    const w = { ...t, users: [...consumers[t.id]] };
    weights.set(key, w);
  }
  const kinds = new Map();
  const blocks = g.blocks.map((b) => {
    const ns = b.node_ids.map((id) => g.nodes[id]);
    const has = (op) => ns.some((n) => n.op === op);
    const attn = ns.find((n) => n.op === 'attention')?.detail?.Attention;
    const parts = [];
    if (has('linear_attention')) parts.push('Linear attention');
    if (has('dsa_attention')) parts.push('Sparse attention');
    if (attn) parts.push(attn.sliding_window ? 'Sliding attention' : 'Full attention');
    if (has('moe_router') || has('moe_experts')) parts.push('MoE');
    const kind = parts.join(' + ') || (packet() ? 'Instruction group' : 'Block');
    if (!kinds.has(kind)) kinds.set(kind, blockColors[kinds.size % blockColors.length]);
    return { block: b, kind };
  });
  const data = {
    g,
    sections,
    sectionOf,
    consumers,
    weights: [...weights.values()],

    stages,
    blocks,
    kinds,
    blockById,
  };
  models.set(net().id, data);
  return data;
}
const cfg = () => BUNDLE.config || {};
function configSections(root) {
  const sections = [];
  function visit(key, value) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return;
    sections.push([key, value]);
    for (const [k, v] of Object.entries(value)) {
      if (k.endsWith('_config') && k !== 'quantization_config') visit(key ? key + '.' + k : k, v);
    }
  }
  visit('', root);
  return sections;
}
function configCard() {
  if (!BUNDLE.config) return '';
  const fields = [
    ['Model type', 'model_type'],
    ['Layers', 'num_hidden_layers'],
    ['Hidden width', 'hidden_size'],
    ['Attention heads', 'num_attention_heads'],
    ['KV heads', 'num_key_value_heads'],
    ['Head width', 'head_dim'],
    ['Experts', 'n_routed_experts', 'num_experts', 'num_local_experts'],
    ['Experts per token', 'num_experts_per_tok', 'num_experts_per_token'],
    ['Shared experts', 'n_shared_experts', 'num_shared_experts'],
    ['Expert width', 'moe_intermediate_size'],
    ['Vocabulary', 'vocab_size'],
    ['Context limit', 'max_position_embeddings'],
    ['Config dtype', 'dtype', 'torch_dtype'],
    ['Codebooks', 'num_codebooks', 'audio_num_codebooks'],
    ['Sample rate', 'sampling_rate', 'sample_rate'],
  ];
  const body = configSections(cfg())
    .map(([key, v]) => {
      const rows = fields
        .map(([label, ...keys]) => {
          const value = keys
            .map((k) => v[k])
            .find((x) => typeof x === 'number' || typeof x === 'string');
          return [label, typeof value === 'number' ? number(value) : value];
        })
        .filter(([, v]) => v != null);
      const q = v.quantization_config;
      if (q) rows.push(['Quantization method', q.quant_method], ['Storage format', q.format]);
      if (!rows.length) return '';
      return (
        (key ? `<div class="section-title"><h3 class="mono">${esc(key)}</h3></div>` : '') + pairs(rows)
      );
    })
    .join('');
  return card(
    'Model configuration',
    `<div class="pad">${body}${sourceDetails('Inspect config JSON', cfg())}</div>`,
  );
}
function architecture() {
  const { g, blocks, kinds } = prepare();
  const notes = BUNDLE.notes
    .map((n) =>
      n.length > 230
        ? '<details class="notice"><summary>Graph coverage</summary>' + esc(n) + '</details>'
        : scopeNote(n),
    )
    .join('');
  const blockIndex = blocks.length
    ? card(
        packet() ? 'Instruction groups' : 'Block weights',
        '<div class="field"><div class="blocks">' +
          blocks
            .map(
              ({ block: b, kind }) =>
                `<button class="block" style="--block:${kinds.get(kind)}" data-block="${esc(b.id)}" title="${esc(b.id + ' · ' + kind)}" aria-label="${esc(b.id + ' · ' + kind)}">${esc(b.id.split('.').at(-1))}</button>`,
            )
            .join('') +
          '</div><div class="legend">' +
          [...kinds]
            .map(
              ([name, color]) =>
                `<span><i class="sw" style="background:${color}"></i>${esc(name)}</span>`,
            )
            .join('') +
          '</div></div>',
      )
    : '';
  const categoryColor = (k) =>
    CATEGORIES[k]?.[document.documentElement.dataset.theme] || 'var(--accent)';
  const bars = Object.entries(g.summary.category_counts).sort((a, b) => b[1] - a[1]);
  const composition = bars.length
    ? card(
        'Operation mix',
        `<div class="pad bars">${bars
          .map(
            ([k, n]) =>
              `<div class="bar-row"><span>${esc(CATEGORIES[k]?.label || k)}</span><div class="track"><i class="fill" style="width:${(100 * n) / g.nodes.length}%;background:${categoryColor(k)}"></i></div><span class="num">${number(n)}</span></div>`,
          )
          .join('')}</div>`,
        number(g.nodes.length) + ' total',
      )
    : '';
  const io =
    !packet() && hasOps()
      ? card(
          'Network interface',
          `<div class="pad">${['inputs', 'outputs']
            .map(
              (k) =>
                `<h3>${k === 'inputs' ? 'Inputs' : 'Outputs'}</h3>${pairs(
                  g[k].map((id) => {
                    const t = g.tensors[id];
                    return [t.name || 'Tensor ' + id, t.shape + ' · ' + t.dtype];
                  }),
                )}`,
            )
            .join('')}</div>`,
        )
      : '';
  const source = packet()
    ? card(
        'Program metadata',
        `<div class="pad">${sourceDetails('Inspect packet metadata', net().metadata)}</div>`,
      )
    : configCard();
  return (
    architectureFlow() +
    `<div class="cols"><div class="column">${configOnly() ? checkpointStructure() + source : blockIndex + composition}${notes}</div><div class="column">${weightProfile()}${configOnly() ? '' : source}${io}</div></div>`
  );
}
function checkpointStructure() {
  const inv = inventory();
  if (!inv) return '';
  const blocks = [...new Set(inv.groups.map((w) => w.block || outside))].sort((a, b) =>
    a.localeCompare(b, undefined, { numeric: true }),
  );
  if (!blocks.includes(state.storageMapBlock))
    state.storageMapBlock = blocks.find((b) => b !== outside) || outside;
  const block = state.storageMapBlock;
  const roles = new Map();
  for (const w of inv.groups) {
    if ((w.block || outside) !== block) continue;
    const role = weightRole(w.name);
    roles.set(role, (roles.get(role) || 0) + (inv.headers ? w.bytes * w.copies : w.copies));
  }
  const measure = (n) => (inv.headers ? bytes(n) : number(n) + ' tensors');
  const nodes = [
    {
      label: block === outside ? 'Outside blocks' : shortBlock(block),
      meta: measure([...roles.values()].reduce((sum, n) => sum + n, 0)),
    },
  ];
  for (const [role, total] of [...roles].sort((a, b) => b[1] - a[1])) {
    nodes.push({
      label: role,
      meta: measure(total),
      color: blockColors[(nodes.length - 1) % blockColors.length],
      action: `data-stored-block="${esc(block)}" data-storage-role="${esc(role)}"`,
    });
  }
  const controls =
    '<div class="flow-toolbar"><label>Block <select id="storage-map-block">' +
    blocks.map((k) => option(k, k, block)).join('') +
    '</select></label></div>';
  return card(
    'Checkpoint structure',
    controls +
      flowChart(
        nodes,
        nodes.slice(1).map((_, i) => [0, i + 1]),
        'Weight groups in selected block',
        'storage-flow',
      ),
    'Tensor hierarchy',
  );
}
const loads = new Map();
const inventoryKey = () => (BUNDLE.inventories?.[net().id] ? net().id : '');
function headerAction() {
  const i = inventory();
  if (!i || i.headers) return '';
  const key = inventoryKey(),
    loading = loads.get(key);
  if (document.body.dataset.live !== 'true')
    return '<p class="hint">Export with <code>--checkpoint-headers</code> to include per-tensor storage geometry.</p>';
  return (
    `<div class="section-title"><button class="compact" id="load-headers" ${typeof loading === 'number' ? 'disabled' : ''}>${typeof loading === 'number' ? 'Reading headers · ' + loading + ' / ' + number(i.shards) : 'Load stored shapes and sizes'}</button></div>` +
    (typeof loading === 'string' ? scopeNote(loading) : '')
  );
}
async function loadStorage() {
  const key = inventoryKey(),
    id = state.net,
    block = state.weightBlock;
  if (typeof loads.get(key) === 'number') return;
  loads.set(key, 0);
  render();
  try {
    let data;
    for (;;) {
      const response = await fetch('/weight-headers?scope=' + encodeURIComponent(key), {
        cache: 'no-store',
      });
      data = await response.json();
      if (!response.ok || data.error) throw new Error(data.error || 'Checkpoint headers unavailable');
      if (data.headers) break;
      if (!Number.isInteger(data.completed)) throw new Error('Invalid header progress response');
      loads.set(key, data.completed);
      const button = $('load-headers');
      if (button && inventoryKey() === key)
        button.textContent = 'Reading headers · ' + data.completed + ' / ' + data.shards;
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    BUNDLE.inventories[key] = data;
    for (const p of models.values()) delete p.checkpointInventory;
    loads.delete(key);
    if (
      state.net === id &&
      state.weightBlock === block &&
      (!block || data.groups.some((w) => w.block === block))
    ) {
      state.weightSet = 'checkpoint';
      state.role = '';
      state.query = '';
      state.page = 0;
    }
  } catch (e) {
    loads.set(key, e.message);
  }
  render();
}
function weightProfile() {
  if (packet())
    return card(
      'Buffer capacities',
      `<div class="pad">${pairs([['Declared storage', bytes(net().graph.summary.total_weight_bytes)]])}<p class="hint">Packet contracts describe allocated buffers. Logical parameter counts are unavailable.</p></div>`,
    );
  const i = inventory(),
    c = net().checkpoint;
  const rows = [
    ['Checkpoint tensor bytes', bytes(c?.stored_bytes ?? i?.stored_bytes)],
    ['Stored tensors', number(c?.tensor_count ?? i?.tensors)],
    ['Index-reported parameters', i?.reported_parameters != null ? number(i.reported_parameters) : null],
    ['Shards', i ? number(i.shards) : null],
    ['Source', c || i?.headers ? 'Safetensors headers' : i?.source_file || 'Config only'],
    ...configSections(cfg())
      .filter(([, v]) => v.quantization_config)
      .map(([k, v]) => [
        k ? k + ' quantization' : 'Quantization',
        v.quantization_config.format || v.quantization_config.quant_method,
      ]),
    [
      'Graph weight ' + (c ? 'storage' : 'estimate'),
      configOnly() ? null : bytes(net().graph.summary.total_weight_bytes),
    ],
  ];
  return card(
    'Weight storage',
    `<div class="pad">${pairs(rows)}${(i?.notes || []).map(scopeNote).join('')}${headerAction()}<div class="section-title"><span class="hint">${c ? number(c.matched_tensors) + ' matched tensors' : 'Checkpoint totals cover the full weight source.'}</span>
    <button class="link" data-view="weights">Inspect weights →</button></div></div>`,
  );
}

function metrics() {
  const s = net().graph.summary,
    i = inventory(),
    c = net().checkpoint;
  const stored = c?.stored_bytes ?? i?.stored_bytes;
  const exact = (value) => (value == null ? '' : number(value));
  const cards = packet()
    ? [
        [
          'Declared buffers',
          bytes(s.total_weight_bytes),
          'Packet capacities',
          exact(s.total_weight_bytes),
        ],
        ['Operations', number(s.total_nodes), net().title],
        ['Stages', number(net().stages.length), 'Selected network'],
        ['Networks', number(BUNDLE.networks.length), 'Pipeline and programs'],
      ]
    : [
        [
          'Checkpoint storage',
          bytes(stored),
          c || i?.headers
            ? 'Safetensors headers'
            : i
              ? i.source_file.endsWith('.json')
                ? 'Safetensors index'
                : 'Safetensors header'
              : 'No weight metadata',
          exact(stored),
        ],
        [
          'Graph weight elements',
          configOnly() ? 'Unavailable' : compact(s.total_params),
          configOnly() ? 'No operation graph' : net().title,
          configOnly() ? '' : exact(s.total_params),
        ],
        [
          'Stored tensors',
          number(c?.tensor_count ?? i?.tensors),
          i
            ? number(i.shards) + ' checkpoint ' + (i.shards === 1 ? 'file' : 'files')
            : 'Checkpoint inventory',
        ],
        [
          configOnly() ? 'Checkpoint blocks' : 'Graph blocks',
          configOnly()
            ? i
              ? number(new Set(i.groups.map((w) => w.block).filter(Boolean)).size)
              : 'Unavailable'
            : number(s.num_blocks),
          configOnly() ? 'Indexed module paths' : number(s.total_nodes) + ' operations',
        ],
      ];
  $('metrics').innerHTML = cards
    .map(
      ([k, v, desc, title]) =>
        `<div class="metric"><small>${esc(k)}</small><strong title="${esc(title)}">${esc(v)}</strong><span>${esc(desc)}</span></div>`,
    )
    .join('');
}

function weightRole(name, consumer, linearAttention) {
  const parts = name.toLowerCase().split('.');
  if (parts.some((p) => /^shared_experts?$/.test(p))) return 'Shared experts';
  if (parts.includes('experts') || parts.includes('routed_experts')) return 'Routed experts';
  if (
    parts.some(
      (p) =>
        [
          'self_attn',
          'attention',
          'attn',
          'cross_attn',
          'linear_attn',
          'linear_attention',
          'self_attention',
        ].includes(p) || /^attn[0-9]+$/.test(p),
    )
  ) {
    return linearAttention || parts.some((p) => p.startsWith('linear_att'))
      ? 'Linear attention'
      : 'Attention';
  }
  if (consumer?.op === 'moe_router' || parts.some((p) => ['router', 'gate', 'router_gate'].includes(p)))
    return 'Router';
  if (parts.some((p) => p.startsWith('routed_expert_'))) return 'Expert projections';
  if (consumer?.category === 'normalization' || parts.some((p) => p.includes('norm')))
    return 'Normalization';
  if (parts.some((p) => /^(mlp|ffn|feed_forward[0-9]*|fc1|fc2)$/.test(p))) return 'Feed-forward linear';
  if (consumer?.op === 'embedding' || parts.some((p) => p.includes('embed'))) return 'Embeddings';
  if (consumer?.category === 'convolution' || parts.some((p) => p.startsWith('conv')))
    return 'Convolution';
  if (consumer?.category === 'linear' || parts.some((p) => /(_proj|^lm_head|^linear[0-9]*)$/.test(p)))
    return 'Linear';
  return 'Other';
}
const outside = '(outside blocks)';
function weightSets() {
  if (packet()) return [['buffers', 'Referenced buffers']];
  const sets = [];
  if (!configOnly()) sets.push(['graph', 'Graph weights']);
  if (inventory()?.headers) sets.unshift(['checkpoint', 'Checkpoint storage']);
  else if (inventory()) sets.push(['checkpoint', 'Checkpoint storage']);
  return sets;
}
function weightData() {
  const P = prepare(),
    g = P.g,
    set = state.weightSet,
    i = inventory();
  if (P[set + 'Inventory']) return P[set + 'Inventory'];
  const groups = new Map(),
    linearBlocks = new Set(
      P.blocks.filter((b) => b.kind.includes('Linear attention')).map((b) => b.block.id),
    );
  const rows = [];
  const add = (r) => {
    r.block = r.block || outside;
    r.role = weightRole(r.name, g.nodes[r.user], linearBlocks.has(r.block));
    rows.push(r);
    if (!groups.has(r.block)) groups.set(r.block, []);
    groups.get(r.block).push(r);
  };
  if (set === 'graph') {
    const owner = new Map();
    for (const b of g.blocks) for (const id of b.weight_ids || []) owner.set(id, b.id);
    for (const w of P.weights)
      add({
        name: w.name || 'Tensor ' + w.id,
        block: owner.get(w.id),
        copies: w.copies || 1,
        shape: w.shape,
        dtype: w.dtype,
        bytes: w.bytes,
        elements: w.elements,
        user: w.users[0],
      });
    for (const b of g.blocks) if (!groups.has(b.id)) groups.set(b.id, []);
  } else if (set === 'checkpoint') {
    for (const w of i.groups)
      add({
        name: w.name,
        block: w.block,
        copies: w.copies,
        shape: w.shape ? JSON.stringify(w.shape) : null,
        dtype: w.dtype,
        bytes: w.bytes == null ? null : w.bytes * w.copies,
      });
  } else {
    // Instruction groups can reference the same handle. The network denominator counts it once.
    const all = new Map();
    for (const b of g.blocks) {
      const local = new Map();
      for (const id of b.node_ids)
        for (const w of g.nodes[id].detail.Packet?.buffers || []) {
          if (local.has(w.handle)) continue;
          const r = {
            name: w.name,
            block: b.id,
            copies: 1,
            shape: w.shape ? JSON.stringify(w.shape) : null,
            dtype: w.dtype,
            bytes: w.bytes,
            user: id,
            role: 'Buffer',
          };
          local.set(w.handle, r);
          all.set(w.handle, r);
        }
      groups.set(b.id, [...local.values()]);
    }
    rows.push(...all.values());
  }
  return (P[set + 'Inventory'] = { groups, rows });
}
function share(value, total) {
  if (value == null || !total) return '—';
  const percent = (100 * value) / total;
  if (percent > 0 && percent < 0.01) return '<0.01%';
  return number(Number(percent.toFixed(2))) + '%';
}
function weightScope() {
  const data = weightData();
  return state.weightBlock ? data.groups.get(state.weightBlock) || [] : data.rows;
}
function roleChart(rows, measured) {
  const sums = new Map();
  for (const r of rows) sums.set(r.role, (sums.get(r.role) || 0) + (measured ? r.bytes : r.copies));
  const total = [...sums.values()].reduce((a, b) => a + b, 0);
  const entries = [...sums].sort((a, b) => b[1] - a[1]);
  const title = measured ? 'Share of weight bytes' : 'Share of stored tensor count';
  const label = packet() ? 'Share of declared buffer bytes' : title;
  return `<div class="breakdown"><div class="section-title"><h3>${label}</h3><span class="mono">${measured ? bytes(total) : number(total) + ' tensors'}</span></div>
    <div class="stacked">${entries.map(([k, v], n) => `<i style="flex:${v};background:${blockColors[n % blockColors.length]}" title="${esc(k + ' · ' + share(v, total))}"></i>`).join('')}</div>
    <div class="shares">${entries.map(([k, v], n) => `<button data-role="${esc(k)}" aria-pressed="${state.role === k}"><i class="sw" style="background:${blockColors[n % blockColors.length]}"></i>${esc(k)} <b>${esc(share(v, total))}</b> <small>${measured ? bytes(v) : number(v)}</small></button>`).join('')}</div></div>`;
}
function weightsView() {
  const sets = weightSets();
  if (!sets.length) return scopeNote('Weight metadata is unavailable for this source.');
  if (!sets.some(([k]) => k === state.weightSet)) state.weightSet = sets[0][0];
  const { groups } = weightData(),
    i = inventory();
  if (!groups.has(state.weightBlock)) state.weightBlock = '';
  const rows = weightScope(),
    graph = state.weightSet === 'graph',
    indexed = state.weightSet === 'checkpoint';
  const measured = indexed ? i.headers : rows.every((r) => r.bytes != null);
  const scopeSelect =
    option('', indexed ? 'Whole checkpoint' : 'Whole network', state.weightBlock) +
    [...groups.keys()]
      .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }))
      .map((k) => option(k, k, state.weightBlock))
      .join('');
  const controls = `<div class="tools"><label>Weight source<select id="weight-set">${sets.map(([k, v]) => option(k, v, state.weightSet)).join('')}</select></label>
    <label>Block<select id="weight-block">${scopeSelect}</select></label>
    ${prepare().blockById.has(state.weightBlock) ? `<button class="link" data-op="${prepare().blockById.get(state.weightBlock).node_ids[0]}">Explore operations →</button>` : ''}</div>`;
  const note = graph
    ? 'Shapes and dtypes describe one graph tensor. Bytes include all copies. Tied weights are attributed once.'
    : indexed
      ? i.headers
        ? 'Storage shapes and dtypes come from safetensors headers. Bytes include all copies.'
        : 'The shard index supplies tensor names and counts. Byte shares require the shard headers.'
      : 'Each referenced handle counts once in this selection. Shapes and dtypes appear where the packet declares them.';
  const title = graph
    ? net().checkpoint
      ? 'Validated graph weights'
      : 'Estimated graph weights'
    : indexed
      ? 'Checkpoint tensor storage'
      : 'Packet buffer capacities';
  return (
    controls +
    card(
      title,
      `<div class="pad"><p class="hint">${note}</p>${(i?.notes || []).map(scopeNote).join('')}${headerAction()}${roleChart(rows, measured)}</div>
    <div class="tools weight-tools"><input id="weight-query" aria-label="Find weights" type="search" placeholder="Filter names, roles or dtype…" value="${esc(state.query)}">
    <select id="weight-sort" aria-label="Sort weights">${option('size', measured ? 'Largest size first' : 'Most tensors first', state.sort)}${option('name', 'Name A–Z', state.sort)}</select>
    ${state.role ? `<button data-role="${esc(state.role)}">Clear ${esc(state.role)} filter ×</button>` : ''}</div><div id="weight-rows"></div>`,
      state.weightBlock || (indexed ? 'Whole checkpoint' : 'Whole network'),
    )
  );
}
function weightRows() {
  if (!$('weight-rows')) return;
  const rows = weightScope(),
    graph = state.weightSet === 'graph',
    q = state.query.trim().toLowerCase();
  const measured =
    state.weightSet === 'checkpoint' ? inventory().headers : rows.every((r) => r.bytes != null);
  const value = (r) => (measured ? r.bytes : r.copies);
  const total = rows.reduce((sum, r) => sum + value(r), 0);
  const matches = rows.filter(
    (r) =>
      (!state.role || r.role === state.role) &&
      [r.name, r.role, r.dtype].join(' ').toLowerCase().includes(q),
  );
  matches.sort((a, b) => (state.sort === 'size' && value(b) - value(a)) || a.name.localeCompare(b.name));
  const size = 40,
    last = Math.max(0, Math.ceil(matches.length / size) - 1);
  state.page = Math.min(last, Math.max(0, state.page));
  const start = state.page * size,
    end = Math.min(start + size, matches.length);
  const headers = [
    'Tensor / buffer',
    'Role',
    ...(measured ? ['Shape / copy', 'Dtype'] : []),
    'Copies',
    ...(graph ? ['Elements'] : []),
    ...(measured ? ['Bytes'] : []),
    measured ? 'Byte share' : 'Count share',
  ];
  const html = matches
    .slice(start, end)
    .map((r) => {
      const name =
        r.user != null
          ? `<button class="link mono" data-op="${r.user}" title="Inspect consuming operation">${esc(r.name)}</button>`
          : `<code>${esc(r.name)}</code>`;
      return `<tr><td>${name}</td><td>${esc(r.role)}</td>${measured ? `<td>${esc(r.shape || '—')}</td><td>${esc(r.dtype || '—')}</td>` : ''}<td class="num">${number(r.copies)}</td>
      ${graph ? `<td class="num">${number(r.elements)}</td>` : ''}${measured ? `<td class="num" title="${number(r.bytes)} bytes">${bytes(r.bytes)}</td>` : ''}<td class="num">${esc(share(value(r), total))}</td></tr>`;
    })
    .join('');
  $('weight-rows').innerHTML =
    `<div class="scroll"><table class="table"><thead><tr>${headers.map((k) => '<th>' + k + '</th>').join('')}</tr></thead><tbody>${html}</tbody></table></div>
    <div class="pager"><span class="hint" role="status">${end ? number(start + 1) + '–' + number(end) + ' of ' + number(matches.length) : 'No matching entries'}</span><div>
    <button class="compact" id="prev-page" ${state.page ? '' : 'disabled'}>Previous</button><button class="compact" id="next-page" ${state.page < last ? '' : 'disabled'}>Next</button></div></div>`;
}
function opButton(id) {
  return `<button data-op="${id}">#${id} ${esc(opName(prepare().g.nodes[id]))}</button>`;
}
function diagramOpName(n) {
  const base = opName(n).replaceAll('_', ' ');
  const w = n.inputs.map((id) => prepare().g.tensors[id]).find((t) => t.origin === 'weight');
  if (!w) return base;
  const parts = w.name.split('.');
  const leaf = ['weight', 'bias'].includes(parts.at(-1)) ? parts.at(-2) : parts.at(-1);
  if (leaf && ['linear', 'normalization', 'convolution'].includes(n.category)) {
    const projection = {
      q_proj: 'Query projection',
      k_proj: 'Key projection',
      v_proj: 'Value projection',
      o_proj: 'Output projection',
    }[leaf];
    if (projection) return projection;
    return leaf.replaceAll('_', ' ') + (n.op === 'linear' && !leaf.endsWith('proj') ? ' · linear' : '');
  }
  return base;
}
function operationInfo(id) {
  const { g, consumers } = prepare(),
    n = g.nodes[id];
  if (!n) return '<div class="pad">Select an operation.</div>';
  const p = n.detail?.Packet;
  const tensor = (t) => {
    const producer = t.origin?.node;
    return `<div class="tensor-row"><strong>${esc(t.name || 'Tensor ' + t.id)}</strong> <span class="hint">${esc(t.dtype + ' ' + t.shape)}</span>
      ${producer != null ? opButton(producer) : ''}</div>`;
  };
  const inputs = n.inputs.map((t) => g.tensors[t]),
    activation = inputs.filter((t) => t.origin !== 'weight'),
    weights = inputs.filter((t) => t.origin === 'weight');
  const programs = (p?.programs || [])
    .map((x) => `<button data-network="${esc(x.id)}">${esc(x.label)}</button>`)
    .join('');
  const users = consumers[n.output];
  const links = (ids) =>
    `<div class="chips">${ids.map(opButton).join('') || '<span class="hint">None</span>'}</div>`;
  return `<div class="pad"><div class="over">${esc(n.block || net().title)} · #${id}</div><h2>${esc(opName(n))}</h2>
    ${programs ? '<div class="section-title"><h3>Explore operations</h3></div><div class="chips">' + programs + '</div>' : ''}
    ${
      packet()
        ? `<div class="section-title"><h3>Scheduler dependencies</h3></div>${links(activation.map((t) => t.origin?.node).filter((x) => x != null))}
      ${p?.buffers?.length ? '<div class="section-title"><h3>Referenced buffers</h3></div>' + pairs(p.buffers.map((b) => [b.name, bytes(b.bytes) + (b.shape ? ' · ' + b.dtype + ' ' + JSON.stringify(b.shape) : '')])) : ''}`
        : `<div class="section-title"><h3>Inputs</h3></div>${activation.map(tensor).join('') || '<span class="hint">None</span>'}
      ${weights.length ? '<div class="section-title"><h3>Weight operands</h3></div>' + pairs(weights.map((w) => [w.name, w.dtype + ' ' + w.shape + (w.copies ? ' × ' + w.copies : '') + ' · ' + bytes(w.bytes)])) : ''}
      <div class="section-title"><h3>Output</h3></div>${pairs([
        ['Shape', g.tensors[n.output].shape],
        ['Dtype', g.tensors[n.output].dtype],
      ])}`
    }
    <div class="section-title"><h3>${packet() ? 'Dependent instructions' : 'Consumers'}</h3></div>${links(users)}
    <div class="section-title"><h3>Attributes</h3></div>${pretty(n.detail)}</div>`;
}
function operationRows() {
  const { g, sections } = prepare(),
    q = state.query.trim().toLowerCase();
  const ids = q
    ? g.nodes
        .filter((n) =>
          (opName(n) + ' ' + (n.block || '') + ' ' + n.inputs.map((id) => g.tensors[id].name).join(' '))
            .toLowerCase()
            .includes(q),
        )
        .map((n) => n.id)
    : sections.get(state.section)?.nodes || [];
  const size = 80,
    start = state.page * size;
  $('op-list').innerHTML =
    ids
      .slice(start, start + size)
      .map((id) => {
        const n = g.nodes[id],
          w = n.inputs.map((t) => g.tensors[t]).find((t) => t.origin === 'weight');
        return `<button class="op${id === state.op ? ' active' : ''}" data-op="${id}" aria-pressed="${id === state.op}"><code>#${id}</code><strong>${esc(opName(n))}</strong><code class="end">${esc(w?.name || n.block || '')}</code></button>`;
      })
      .join('') || '<div class="pad muted">No matching operations</div>';
  $('op-pager').innerHTML =
    `<span class="hint" role="status">${ids.length ? number(start + 1) + '–' + number(Math.min(start + size, ids.length)) + ' of ' + number(ids.length) : '0 results'}</span>
    <div><button class="compact" id="prev-ops" ${start > 0 ? '' : 'disabled'}>Previous</button><button class="compact" id="next-ops" ${start + size < ids.length ? '' : 'disabled'}>Next</button></div>`;
}
function operations() {
  const { g, sections, sectionOf } = prepare();
  if (!hasOps()) return scopeNote('No operation graph is available.');
  if (!sections.has(state.section)) state.section = sectionOf[0];
  if (state.op == null || !g.nodes[state.op]) state.op = sections.get(state.section).nodes[0];
  const controls = `<div class="tools"><select id="section" aria-label="Graph section">${[...sections].map(([k, s]) => option(k, s.label, state.section)).join('')}</select>
    <input id="op-query" type="search" placeholder="Search all operations and operands…" aria-label="Search all operations" value="${esc(state.query)}">
    <button id="toggle-diagram" aria-pressed="${state.diagram}">${state.diagram ? 'Show list' : 'Show diagram'}</button></div>`;
  const browser = '<div id="op-list" class="ops"></div><div class="pager" id="op-pager"></div>';
  const diagram = `<div class="diagram-tools"><button id="zoom-in" class="compact" aria-label="Zoom in">+</button><button id="zoom-out" class="compact" aria-label="Zoom out">−</button><button id="center-op" class="compact">Center selection</button><button id="fit" class="compact">Fit</button><button id="trace-up" class="compact">Trace inputs</button><button id="trace-down" class="compact">Trace outputs</button>
    ${packet() ? '' : `<label><input id="show-weights" type="checkbox" ${state.showWeights ? 'checked' : ''}> Weights</label><label><input id="show-shapes" type="checkbox" ${state.showShapes ? 'checked' : ''}> Tensor shapes</label>`}
    <span class="hint" id="diagram-status" role="status"></span></div><div id="diagram" aria-label="Operation dependency diagram"></div>`;
  return (
    controls +
    `<div class="cols ${state.diagram ? 'graph-layout' : ''}"><div class="card">${state.diagram ? diagram : browser}</div><div class="card" id="op-info">${operationInfo(state.op)}</div></div>`
  );
}
let libraryPromise,
  cy,
  drawVersion = 0;
function loadLibraries() {
  if (libraryPromise) return libraryPromise;
  libraryPromise = (async () => {
    for (const src of $('libraries').content.querySelectorAll('script')) {
      await new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = src.src;
        script.onload = resolve;
        script.onerror = reject;
        document.head.append(script);
      });
    }
  })().catch((err) => {
    libraryPromise = null;
    throw err;
  });
  return libraryPromise;
}
function drawConnections() {
  const { g, consumers } = prepare(),
    n = g.nodes[state.op];
  const inputs = [...new Set(n.inputs)]
    .map((i) => g.tensors[i])
    .filter((t) => t.origin !== 'weight' || state.showWeights);
  const nodes = inputs.map((t) => {
    const from = t.origin?.node;
    return {
      label: from != null ? diagramOpName(g.nodes[from]) : t.name || 'Input',
      meta: (from != null ? '#' + from : t.dtype) + (state.showShapes ? ' · ' + t.shape : ''),
      action: from != null ? `data-op="${from}"` : '',
    };
  });
  const selected = nodes.length;
  nodes.push({ label: diagramOpName(n), meta: 'Selected · #' + n.id, active: true });
  const edges = inputs.map((_, i) => [i, selected]);
  for (const id of new Set(consumers[n.output])) {
    edges.push([selected, nodes.length]);
    nodes.push({ label: diagramOpName(g.nodes[id]), meta: '#' + id, action: `data-op="${id}"` });
  }
  $('diagram').innerHTML = flowChart(nodes, edges, 'Immediate dependencies', 'neighbour-flow');
  observeFlows();
  for (const k of ['fit', 'center-op', 'zoom-in', 'zoom-out', 'trace-up', 'trace-down'])
    $(k).disabled = true;
}
async function drawDiagram() {
  const version = ++drawVersion;
  if (cy) {
    cy.destroy();
    cy = null;
  }
  drawConnections();
  $('diagram-status').textContent = 'Local connections · loading section diagram…';
  try {
    await loadLibraries();
    if (version !== drawVersion || !$('diagram')) return;
    const { g, sections } = prepare(),
      ids = sections.get(state.section).nodes,
      inside = new Set(ids);
    const elements = [],
      edges = new Set(),
      tensors = new Set();
    const shape = $('show-shapes')?.checked;
    // Cytoscape accepts sRGB colors. The shared category palette uses CSS OKLCH.
    const ctx = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
    const srgb = (value) => {
      ctx.fillStyle = value;
      ctx.fillRect(0, 0, 1, 1);
      const rgb = ctx.getImageData(0, 0, 1, 1).data.slice(0, 3);
      return 'rgb(' + rgb.join(',') + ')';
    };
    const palette = Object.fromEntries(Object.entries(CATEGORIES).map(([key, value]) =>
      [key, srgb(value[document.documentElement.dataset.theme])]));
    const edge = (source, target) => {
      const key = source + '>' + target;
      if (!edges.has(key)) {
        edges.add(key);
        elements.push({ data: { id: key, source, target } });
      }
    };
    const tensor = (t, label) => {
      if (tensors.has(t.id)) return;
      tensors.add(t.id);
      elements.push({ data: { id: 't' + t.id, label, tid: t.id }, classes: 'tensor' });
    };
    for (const id of ids) {
      const n = g.nodes[id];
      elements.push({
        data: {
          id: 'n' + id,
          label: diagramOpName(n) + '\n#' + id,
          nid: id,
          color: palette[n.category],
        },
        classes: 'opnode',
      });
      for (const t of n.inputs.map((i) => g.tensors[i])) {
        if (t.origin === 'weight' && !$('show-weights')?.checked) continue;
        const from = t.origin?.node;
        if (inside.has(from) && !shape) edge('n' + from, 'n' + id);
        else {
          const label =
            t.origin === 'weight'
              ? 'Weight · ' + t.name.split('.').slice(-2).join('.')
              : t.name ||
                (from == null
                  ? 'Input'
                  : inside.has(from)
                    ? 'Tensor ' + t.id
                    : diagramOpName(g.nodes[from]) + ' #' + from);
          tensor(t, label + (shape ? '\n' + t.shape : ''));
          edge('t' + t.id, 'n' + id);
          if (inside.has(from)) edge('n' + from, 't' + t.id);
        }
      }
      if (
        !packet() &&
        (g.outputs.includes(n.output) || prepare().consumers[n.output].some((i) => !inside.has(i)))
      ) {
        const t = g.tensors[n.output];
        tensor(t, 'Output\n' + t.shape);
        edge('n' + id, 't' + t.id);
      }
    }
    if (cy) cy.destroy();
    const css = getComputedStyle(document.body),
      color = (k) => srgb(css.getPropertyValue(k).trim());
    $('diagram').replaceChildren();
    cy = cytoscape({
      container: $('diagram'),
      elements,
      layout: { name: 'dagre', rankDir: 'LR', nodeSep: 20, rankSep: 54 },
      style: [
        {
          selector: 'node',
          style: {
            label: 'data(label)',
            shape: 'round-rectangle',
            width: 'label',
            height: 'label',
            padding: 8,
            'font-size': 14,
            'font-family': '-apple-system, BlinkMacSystemFont, sans-serif',
            'text-max-width': 180,
            'text-wrap': 'wrap',
            'text-valign': 'center',
            'text-halign': 'center',
            color: color('--ink'),
            'background-color': color('--panel'),
            'border-color': color('--muted'),
            'border-width': 1,
          },
        },
        { selector: '.opnode', style: { 'border-color': 'data(color)', 'border-width': 2 } },
        { selector: '.dim', style: { opacity: 0.16 } },
        { selector: '.tensor', style: { 'border-style': 'dashed' } },
        {
          selector: 'edge',
          style: {
            width: 1.5,
            'line-color': color('--muted'),
            'target-arrow-color': color('--muted'),
            'target-arrow-shape': 'triangle',
            'curve-style': 'bezier',
          },
        },
        { selector: 'node:selected', style: { 'border-color': color('--accent'), 'border-width': 3 } },
      ],
    });
    cy.on('tap', 'node', (e) => {
      const d = e.target.data();
      if (d.nid != null) selectOp(d.nid);
      else {
        const t = g.tensors[d.tid];
        $('op-info').innerHTML =
          '<div class="pad"><div class="over">Tensor</div><h2>' +
          esc(t.name || 'Tensor ' + t.id) +
          '</h2>' +
          pairs([
            ['Shape', t.shape],
            ['Dtype', t.dtype],
            ['Size', bytes(t.bytes)],
            ['Copies', t.copies],
          ]) +
          (t.origin?.node != null
            ? '<div class="section-title"><h3>Producer</h3>' + opButton(t.origin.node) + '</div>'
            : '') +
          '</div>';
      }
    });
    const selected = cy.getElementById('n' + state.op);
    selected.select();
    if (cy.zoom() < 0.95) focusDiagram();
    for (const k of ['fit', 'center-op', 'zoom-in', 'zoom-out', 'trace-up', 'trace-down'])
      $(k).disabled = false;
    $('diagram-status').textContent = 'Scroll to zoom · drag to pan';
  } catch {
    if (version === drawVersion && $('diagram-status'))
      $('diagram-status').textContent = 'Offline view · immediate connections';
  }
}

function focusDiagram() {
  if (!cy) return;
  const node = cy.getElementById('n' + state.op);
  cy.zoom(1);
  const pos = node.position();
  cy.pan({ x: cy.width() * 0.3 - pos.x, y: cy.height() * 0.5 - pos.y });
}

function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  state.net = BUNDLE.networks.find((n) => n.id === h.get('network'))?.id || BUNDLE.default_network;
  state.view = ['weights', 'detail'].includes(h.get('view')) ? h.get('view') : 'overview';
  state.diagram = h.get('diagram') === '1';
  state.mapStage = h.get('stage') || '';
  state.mapSection = h.get('section') || '';
  state.weightSet = h.get('source') || '';
  state.weightBlock = h.get('block') || '';
  state.role = '';
  state.section = h.get('section') || '';
  state.op = h.has('op') ? Number(h.get('op')) : null;
  const data = prepare();
  if (state.op != null && data.g.nodes[state.op]) state.section = data.sectionOf[state.op];
  else if (!state.section && h.has('stage'))
    state.section = data.sectionOf[data.stages.get(h.get('stage'))?.[0]];
  state.query = '';
  state.page = 0;
}
function writeHash() {
  const h = new URLSearchParams();
  if (state.net !== BUNDLE.default_network) h.set('network', state.net);
  if (state.view !== 'overview') h.set('view', state.view);
  if (state.view === 'overview' && state.mapStage) {
    h.set('stage', state.mapStage);
    if (state.mapSection) h.set('section', state.mapSection);
  }
  if (state.view === 'weights') {
    h.set('source', state.weightSet);
    if (state.weightBlock) h.set('block', state.weightBlock);
  }
  if (state.view === 'detail') {
    if (state.diagram) h.set('diagram', '1');
    if (state.section) h.set('section', state.section);
    if (state.op != null) h.set('op', state.op);
  }
  const url = new URL(location.href);
  url.hash = h.toString();
  history.replaceState(null, '', url.href);
}
function render() {
  drawVersion++;
  if (cy) {
    cy.destroy();
    cy = null;
  }
  if (
    (packet() && !net().graph.blocks.length && state.view === 'weights') ||
    (!hasOps() && state.view === 'detail')
  )
    state.view = 'overview';
  $('title').textContent = BUNDLE.title;
  const modality =
    {
      llm: 'Language model',
      tts: 'Text to speech',
      asr: 'Speech recognition',
      vad: 'Voice activity detection',
      audio_codec: 'Audio codec',
      unknown: 'Model configuration',
    }[BUNDLE.modality] || BUNDLE.modality;
  $('modality').textContent = modality + (packet() ? ' / Compiled packet' : '');
  const revision = BUNDLE.provenance?.revision;
  const hf = /^[\w.-]+\/[\w.-]+$/.test(BUNDLE.source);
  $('source').innerHTML =
    (hf
      ? `<a href="https://huggingface.co/${esc(BUNDLE.source)}${revision ? '/tree/' + encodeURIComponent(revision) : ''}" rel="noopener" target="_blank">${esc(BUNDLE.source)}</a>`
      : esc(BUNDLE.source)) +
    (revision ? ' @ ' + esc(revision.slice(0, 10)) : '') +
    ' · ' +
    esc(net().title);
  $('network-label').hidden = BUNDLE.networks.length < 2;
  $('network').innerHTML = BUNDLE.networks.map((n) => option(n.id, n.title, state.net)).join('');
  document.querySelectorAll('nav [data-view]').forEach((b) => {
    b.hidden =
      (b.dataset.view === 'weights' && packet() && !net().graph.blocks.length) ||
      (b.dataset.view === 'detail' && !hasOps());
    if (b.dataset.view === state.view) b.setAttribute('aria-current', 'page');
    else b.removeAttribute('aria-current');
  });
  document.querySelector('nav [data-view=weights]').textContent = packet() ? 'Buffers' : 'Weights';
  metrics();
  const p = BUNDLE.provenance;
  $('evidence').innerHTML =
    (p
      ? pairs([
          ['Source', BUNDLE.source],
          ['Revision', p.revision || 'Local'],
          ['Source SHA-256', p.source_sha256],
          ['Generator', 'plowc ' + p.generator_version],
          [
            'Shape bindings',
            Object.entries(p.bindings)
              .map(([k, v]) => k + '=' + v)
              .join(', '),
          ],
        ])
      : '') +
    BUNDLE.notes.map((n) => '<p>' + esc(n) + '</p>').join('') +
    (net().checkpoint ? sourceDetails('Header validation', net().checkpoint) : '');
  $('workspace').innerHTML =
    state.view === 'overview' ? architecture() : state.view === 'weights' ? weightsView() : operations();
  observeFlows();
  if (state.view === 'weights') weightRows();
  if (state.view === 'detail') {
    if (state.diagram) drawDiagram();
    else operationRows();
  }
  writeHash();
}
function setView(v) {
  state.view = v;
  state.query = '';
  state.page = 0;
  render();
}
// Large pages carry non-default networks as gzip + base64 blocks (`lazy` is the block index).
async function loadNetwork(id) {
  const n = BUNDLE.networks.find((x) => x.id === id);
  if (n?.lazy == null) return;
  const el = document.getElementById('lazy-' + n.lazy);
  const bytes = Uint8Array.from(atob(el.textContent), (c) => c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  Object.assign(n, JSON.parse(await new Response(stream).text()));
  delete n.lazy;
  el.remove();
  models.delete(id);
}
async function selectNetwork(id) {
  await loadNetwork(id);
  state.net = id;
  state.mapStage = state.mapSection = '';
  state.op = null;
  state.section = '';
  state.weightSet = '';
  state.weightBlock = '';
  state.role = '';
  state.page = 0;
  state.query = '';
  render();
}
function selectOp(id) {
  const { g, sectionOf } = prepare();
  if (!g.nodes[id]) return;
  const changed = state.view !== 'detail' || state.section !== sectionOf[id];
  state.op = id;
  state.section = sectionOf[id];
  state.view = 'detail';
  if (changed) {
    state.page = 0;
    state.query = '';
    render();
  } else {
    $('op-info').innerHTML = operationInfo(id);
    if (cy) {
      cy.elements().removeClass('dim');
      cy.$(':selected').unselect();
      cy.getElementById('n' + id).select();
    }
    if ($('diagram') && !cy) drawConnections();
    if ($('op-list')) operationRows();
    writeHash();
  }
  if (window.parent !== window)
    window.parent.postMessage(
      { type: 'plow-viz:select', network: state.net, view: 'detail', id, kind: 'op' },
      '*',
    );
}
function setTheme(theme) {
  document.documentElement.dataset.theme = theme === 'light' ? 'light' : 'dark';
  $('theme').textContent = theme === 'light' ? 'Dark theme' : 'Light theme';
}
document.addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b || b.disabled) return;
  if (b.dataset.stage != null) {
    state.mapStage = b.dataset.stage;
    state.mapSection = '';
    render();
    document.querySelector('.flow-node[aria-pressed="true"]')?.focus({ preventScroll: true });
    return;
  }
  if (b.dataset.diagramOp != null) {
    state.diagram = true;
    return selectOp(Number(b.dataset.diagramOp));
  }
  if (b.id === 'load-headers') return loadStorage();
  if (b.dataset.view) return setView(b.dataset.view);
  if (b.dataset.network) {
    state.view = 'detail';
    return selectNetwork(b.dataset.network);
  }
  if (b.dataset.op != null) return selectOp(Number(b.dataset.op));
  if (b.dataset.role) {
    state.role = state.role === b.dataset.role ? '' : b.dataset.role;
    state.page = 0;
    return render();
  }
  if (b.dataset.storedBlock != null) {
    state.weightSet = 'checkpoint';
    state.weightBlock = b.dataset.storedBlock;
    state.role = b.dataset.storageRole || '';
    return setView('weights');
  }
  if (b.dataset.block != null) {
    state.weightSet = packet()
      ? 'buffers'
      : inventory()?.headers && inventory().groups.some((w) => w.block === b.dataset.block)
        ? 'checkpoint'
        : 'graph';
    state.weightBlock = b.dataset.block;
    state.role = '';
    return setView('weights');
  }
  switch (b.id) {
    case 'theme':
      setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
      try {
        localStorage.setItem('plow-viz-theme', document.documentElement.dataset.theme);
      } catch {}
      render();
      break;
    case 'toggle-diagram':
      state.diagram = !state.diagram;
      state.query = '';
      state.page = 0;
      render();
      break;
    case 'trace-up':
    case 'trace-down':
      if (cy) {
        const selected = cy.getElementById('n' + state.op);
        const path = (b.id === 'trace-up' ? selected.predecessors() : selected.successors()).union(
          selected,
        );
        cy.elements().not(path).addClass('dim');
        path.removeClass('dim');
      }
      break;
    case 'center-op':
      focusDiagram();
      break;
    case 'zoom-in':
    case 'zoom-out':
      if (cy)
        cy.zoom({
          level: cy.zoom() * (b.id === 'zoom-in' ? 1.25 : 0.8),
          renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 },
        });
      break;
    case 'fit':
      if (cy) cy.fit(undefined, 20);
      break;
    case 'prev-page':
    case 'next-page':
      state.page += b.id === 'next-page' ? 1 : -1;
      weightRows();
      break;
    case 'prev-ops':
    case 'next-ops':
      state.page += b.id === 'next-ops' ? 1 : -1;
      operationRows();
      break;
  }
});
document.addEventListener('change', (e) => {
  switch (e.target.id) {
    case 'storage-map-block':
      state.storageMapBlock = e.target.value;
      render();
      $('storage-map-block').focus({ preventScroll: true });
      break;
    case 'map-section':
      state.mapSection = e.target.value;
      render();
      $('map-section')?.focus({ preventScroll: true });
      break;
    case 'network':
      selectNetwork(e.target.value);
      break;
    case 'program-network':
      if (e.target.value) selectNetwork(e.target.value);
      break;
    case 'section':
      state.query = '';
      state.page = 0;
      selectOp(prepare().sections.get(e.target.value).nodes[0]);
      break;
    case 'weight-block':
      state.weightBlock = e.target.value;
      state.role = '';
      state.query = '';
      state.page = 0;
      render();
      break;
    case 'weight-set':
      state.weightSet = e.target.value;
      state.role = '';
      state.query = '';
      state.page = 0;
      render();
      break;
    case 'weight-sort':
      state.sort = e.target.value;
      state.page = 0;
      weightRows();
      break;
    case 'show-weights':
    case 'show-shapes':
      state.showWeights = $('show-weights').checked;
      state.showShapes = $('show-shapes').checked;
      drawDiagram();
      break;
  }
});
document.addEventListener('input', (e) => {
  if (e.target.id === 'weight-query') {
    state.query = e.target.value;
    state.page = 0;
    weightRows();
  }
  if (e.target.id === 'op-query') {
    state.query = e.target.value;
    state.page = 0;
    if (state.diagram) {
      state.diagram = false;
      render();
      $('op-query').focus();
    } else operationRows();
  }
});
document.addEventListener('keydown', (e) => {
  if (e.target.matches('select,input,textarea') || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === '/') {
    e.preventDefault();
    if (state.view === 'overview') setView(hasOps() ? 'detail' : 'weights');
    ($('op-query') || $('weight-query'))?.focus();
  }
  if (e.key === '1') setView('overview');
  if (e.key === '2' && hasOps()) setView('detail');
  if (e.key === '3' && !packet()) setView('weights');
  if (e.key.toLowerCase() === 'f' && cy) cy.fit(undefined, 20);
  if (state.view === 'detail' && ['ArrowLeft', 'ArrowRight'].includes(e.key)) {
    const keys = [...prepare().sections.keys()];
    const section = keys[keys.indexOf(state.section) + (e.key === 'ArrowLeft' ? -1 : 1)];
    if (section) selectOp(prepare().sections.get(section).nodes[0]);
  }
});
window.addEventListener('hashchange', () => {
  readHash();
  loadNetwork(state.net).then(render);
});
window.addEventListener('message', (e) => {
  if (e.data?.type === 'plow-viz:theme') {
    setTheme(e.data.theme);
    render();
  }
});
const params = new URLSearchParams(location.search);
let savedTheme;
try {
  if (!document.body.classList.contains('mode-embed'))
    savedTheme = localStorage.getItem('plow-viz-theme');
} catch {}
setTheme(params.get('theme') || savedTheme || 'dark');
const back = params.get('back');
if (back && /^\/(?!\/)[\w\-./]*$/.test(back)) {
  $('back').href = back;
  $('back').hidden = false;
}
readHash();
loadNetwork(state.net).then(render);
