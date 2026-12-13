// The same edges drive layout, arrows and accessible dependency descriptions.
function flowChart(nodes, edges, label, size) {
  if (!nodes.length) return '';
  const ranks = nodes.map(() => 0);
  const incoming = nodes.map(() => []);
  const links = [...new Set(edges.map(([a, b]) => a + ',' + b))].map((key) =>
    key.split(',').map(Number),
  );
  for (const [a, b] of links) incoming[b].push(a);
  for (let b = 0; b < nodes.length; b++) {
    for (const a of incoming[b]) if (a < b) ranks[b] = Math.max(ranks[b], ranks[a] + 1);
  }
  const columns = [];
  for (const [i, node] of nodes.entries()) {
    const tag = node.action ? 'button' : 'div';
    const sources = incoming[i].map((j) => nodes[j].label).join(', ');
    const title = [node.label, node.meta, sources && 'From ' + sources].filter(Boolean).join(' · ');
    (columns[ranks[i]] ||= []).push(`<${tag} class="flow-node" data-node="${i}" ${node.action || ''}
      ${node.active == null ? '' : 'aria-pressed="' + node.active + '"'} title="${esc(title)}" aria-label="${esc(title)}"
      style="--tone:${node.color || 'var(--accent)'}"><strong>${esc(node.label).replace(/([a-z0-9])(?=[A-Z])/g, '$1<wbr>')}</strong><small>${esc(node.meta)}</small></${tag}>`);
  }
  return `<div class="flow-scroll" tabindex="0" role="region" aria-label="${esc(label)}"><div class="flow-canvas ${size}" data-links="${links.join(';')}">
    <svg class="wires" aria-hidden="true"></svg>${columns.map((c) => '<div class="flow-rank">' + c.join('') + '</div>').join('')}</div></div>`;
}

let flowObserver;
function observeFlows() {
  flowObserver?.disconnect();
  flowObserver = new ResizeObserver((entries) => {
    for (const { target } of entries) drawWires(target);
  });
  document.querySelectorAll('.flow-canvas').forEach((canvas) => {
    drawWires(canvas);
    flowObserver.observe(canvas);
  });
}
function drawWires(canvas) {
  const svg = canvas.querySelector('svg');
  const frame = canvas.getBoundingClientRect();
  const vertical = getComputedStyle(canvas).flexDirection === 'column';
  const folded = canvas.classList.contains('module-flow') && !vertical;
  const ranks = [...canvas.querySelectorAll('.flow-rank')];
  const columns = Math.max(1, Math.min(ranks.length, Math.floor((frame.width - 30) / 174)));
  if (folded) {
    canvas.style.gridTemplateColumns = 'repeat(' + columns + ', minmax(0,1fr))';
    ranks.forEach((el, i) => {
      const row = Math.floor(i / columns);
      el.style.gridRow = row + 1;
      el.style.gridColumn = row % 2 ? columns - (i % columns) : (i % columns) + 1;
    });
  }
  const boxes = [];
  for (const el of canvas.querySelectorAll('[data-node]')) {
    const r = el.getBoundingClientRect();
    boxes[+el.dataset.node] = {
      x: r.x - frame.x,
      y: r.y - frame.y,
      w: r.width,
      h: r.height,
      rank: el.parentNode,
      row: folded ? +el.parentNode.style.gridRow : 1,
    };
  }
  const marker = 'arrow-' + canvas.classList[1];
  let lines = '';
  for (const pair of canvas.dataset.links.split(';').filter(Boolean)) {
    const [a, b] = pair.split(',').map((id) => boxes[+id]);
    const down = vertical || a.row !== b.row;
    const sign = folded && a.row % 2 === 0 ? -1 : 1;
    const x1 = a.x + a.w * (down ? 0.5 : sign > 0 ? 1 : 0),
      y1 = a.y + a.h * (down ? 1 : 0.5);
    const x2 = b.x + b.w * (down ? 0.5 : sign > 0 ? 0 : 1),
      y2 = b.y + b.h * (down ? 0 : 0.5);
    let path;
    if (folded && a.row !== b.row) {
      // Turn through the column gutters, including when parallel branches share a rank.
      const targetSign = b.row % 2 ? 1 : -1;
      const ax = a.x + (sign > 0 ? a.w : 0),
        ay = a.y + a.h / 2;
      const bx = b.x + (targetSign > 0 ? 0 : b.w),
        by = b.y + b.h / 2;
      const exit = ax + 9 * sign,
        entry = bx - 9 * targetSign;
      const gutter = a.rank.getBoundingClientRect().bottom - frame.y + 13;
      const arrival = b.rank.getBoundingClientRect().top - frame.y - 12;
      const detour = b.row === a.row + 1 ? '' : `H8 V${arrival}`;
      path = `M${ax} ${ay} H${exit} V${gutter} ${detour} H${entry} V${by} H${bx}`;
    } else if (a.rank.nextElementSibling === b.rank) {
      const mx = (x1 + x2) / 2,
        my = (y1 + y2) / 2;
      path = down
        ? `M${x1} ${y1} C${x1} ${my} ${x2} ${my} ${x2} ${y2}`
        : `M${x1} ${y1} C${mx} ${y1} ${mx} ${y2} ${x2} ${y2}`;
    } else {
      // Keep long residual paths in the margin so they do not cross intervening nodes.
      const offset = 7 + (Number(pair.split(',')[0]) % 4) * 3;
      const rail = folded && !down ? a.rank.getBoundingClientRect().top - frame.y - offset : offset;
      path = down
        ? `M${x1} ${y1} v9 H${rail} V${y2 - 10} H${x2} V${y2}`
        : `M${x1} ${y1} h${10 * sign} V${rail} H${x2 - 11 * sign} V${y2} H${x2}`;
    }
    lines += `<path data-link="${pair}" d="${path}" marker-end="url(#${marker})"/>`;
  }
  svg.innerHTML =
    `<defs><marker id="${marker}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path class="tip" d="M0 0L10 5L0 10Z"/></marker></defs>` +
    lines;
  if (canvas.dataset.trace != null) markFlow(canvas, canvas.dataset.trace);
}
function highlightFlow(event) {
  const node = event.target.closest?.('.flow-node');
  if (!node || node.contains(event.relatedTarget)) return;
  const canvas = node.closest('.flow-canvas');
  const active = event.type === 'pointerover' || event.type === 'focusin';
  const next = active ? node : canvas.querySelector('.flow-node:focus-visible, .flow-node:hover');
  markFlow(canvas, next?.dataset.node);
}
function markFlow(canvas, id) {
  const active = id != null,
    connected = new Set([id]);
  if (active) canvas.dataset.trace = id;
  else delete canvas.dataset.trace;
  canvas.classList.toggle('tracing', active);
  for (const path of canvas.querySelectorAll('[data-link]')) {
    const ends = path.dataset.link.split(',');
    const match = active && ends.includes(id);
    path.classList.toggle('linked', match);
    if (match) ends.forEach((n) => connected.add(n));
  }
  for (const n of canvas.querySelectorAll('.flow-node')) {
    n.classList.toggle('linked', active && connected.has(n.dataset.node));
  }
}
for (const type of ['pointerover', 'pointerout', 'focusin', 'focusout'])
  document.addEventListener(type, highlightFlow);

function flowEdges(ids, groupOf) {
  const { g } = prepare(),
    edges = [];
  for (const id of ids) {
    const to = groupOf.get(id);
    for (const t of g.nodes[id].inputs) {
      const from = groupOf.get(g.tensors[t].origin?.node);
      if (from != null && to != null && from !== to) edges.push([from, to]);
    }
  }
  return edges;
}
function stageTitle(stage, ids) {
  const { g } = prepare();
  if (stage.id === 'input' && ids.length === 1 && g.nodes[ids[0]].op === 'embedding')
    return 'Token embedding';
  if (stage.id === 'blocks' && stage.block_count) return 'Repeated blocks';
  if (
    stage.id === 'output' &&
    ids.some((id) => g.nodes[id].inputs.some((i) => g.tensors[i].name?.includes('lm_head')))
  )
    return 'Output head';
  return stage.name;
}
function moduleTitle(n, weight, linear, parents) {
  if (packet())
    return n.op === 'packet'
      ? net().stages.find((s) => s.id === n.stage)?.name || net().title
      : opName(n);
  if (n.op === 'block_residual') return 'Block residual';
  if (n.op === 'moe_router') return 'Router';
  if (n.op === 'linear_attention') return 'Linear attention';
  if (n.op === 'attention' || n.op === 'dsa_attention')
    return n.op === 'attention' ? 'Attention' : 'Sparse attention';
  if (weight) {
    const role = weightRole(weight.name, n, linear);
    if (role !== 'Other') return role;
  }
  if (n.detail?.Elementwise === 'Add' && parents.size > 1) return 'Add';
  if (parents.size === 1 && !parents.has(null)) return parents.values().next().value;
  const name = opName(n).replaceAll('_', ' ');
  return name[0].toUpperCase() + name.slice(1);
}
function sectionFlow(section, linear) {
  const { g } = prepare(),
    nodes = [],
    groupOf = new Map();
  for (const id of section.nodes) {
    const n = g.nodes[id],
      inputs = n.inputs.map((i) => g.tensors[i]);
    const weight = inputs.find((t) => t.origin === 'weight');
    const parents = new Set(
      inputs
        .filter((t) => t.origin !== 'weight')
        .map((t) => nodes[groupOf.get(t.origin?.node)]?.label ?? null),
    );
    const label = moduleTitle(n, weight, linear, parents);
    let group = nodes.at(-1);
    if (!group || group.label !== label) {
      group = {
        label,
        ids: [],
        action: `data-diagram-op="${id}"`,
        color: CATEGORIES[n.category]?.[document.documentElement.dataset.theme],
      };
      nodes.push(group);
    }
    group.ids.push(id);
    groupOf.set(id, nodes.length - 1);
  }
  for (const group of nodes) {
    const last = g.nodes[group.ids.at(-1)];
    group.meta = number(group.ids.length) + (group.ids.length === 1 ? ' operation' : ' operations');
    if (!packet()) group.meta += ' · ' + g.tensors[last.output].dtype;
  }
  const edges = flowEdges(section.nodes, groupOf).map(([a, b]) => [a + 1, b + 1]);
  const inputs = new Set(),
    outputs = new Set(),
    outputIds = new Set(g.outputs);
  for (const id of section.nodes) {
    const n = g.nodes[id],
      group = groupOf.get(id) + 1;
    for (const tid of n.inputs) {
      const t = g.tensors[tid];
      if (t.origin !== 'weight' && !groupOf.has(t.origin?.node)) {
        inputs.add(tid);
        edges.push([0, group]);
      }
    }
    if (outputIds.has(n.output) || prepare().consumers[n.output].some((next) => !groupOf.has(next))) {
      outputs.add(n.output);
      edges.push([group, nodes.length + 1]);
    }
  }
  const boundary = (label, ids) => ({
    label,
    meta: packet()
      ? 'Scheduler dependency'
      : ids.size === 1
        ? g.tensors[ids.values().next().value].shape
        : number(ids.size) + ' tensors',
  });
  if (outputs.size) nodes.push(boundary('Output', outputs));
  if (inputs.size) nodes.unshift(boundary('Input', inputs));
  else
    for (const e of edges) {
      e[0]--;
      e[1]--;
    }
  return flowChart(nodes, edges, 'Grouped operation diagram', 'module-flow');
}
function architectureFlow() {
  const p = prepare(),
    stages = net().stages.filter((s) => p.stages.get(s.id)?.length);
  if (!stages.length) return '';
  const stage =
    stages.find((s) => s.id === state.mapStage) || stages.find((s) => s.block_count) || stages[0];
  state.mapStage = stage.id;
  const groupOf = new Map();
  const nodes = stages.map((s, i) => {
    const ids = p.stages.get(s.id);
    ids.forEach((id) => groupOf.set(id, i));
    const ops = number(ids.length) + (ids.length === 1 ? ' operation' : ' operations');
    return {
      label: stageTitle(s, ids),
      meta: (s.block_count ? number(s.block_count) + ' blocks · ' : '') + ops,
      color: blockColors[i % blockColors.length],
      active: s.id === stage.id,
      action: `data-stage="${esc(s.id)}"`,
    };
  });
  const stageMap = flowChart(
    nodes,
    flowEdges(groupOf.keys(), groupOf),
    'Model stage diagram',
    'stage-flow',
  );
  const sections = [...new Set(p.stages.get(stage.id).map((id) => p.sectionOf[id]))];
  if (!sections.includes(state.mapSection)) {
    const kinds = new Map();
    for (const b of p.blocks.filter((b) => b.block.stage === stage.id)) {
      const entry = kinds.get(b.kind) || { count: 0, key: 'b:' + b.block.id };
      entry.count++;
      kinds.set(b.kind, entry);
    }
    const representative = [...kinds.values()].sort((a, b) => b.count - a.count)[0];
    state.mapSection = representative?.key || sections[0];
  }
  const section = p.sections.get(state.mapSection);
  const block = p.blockById.get(section.label);
  const kind = block && p.blocks.find((b) => b.block === block)?.kind;
  const choices = sections
    .map((k) => {
      const s = p.sections.get(k),
        label = k.startsWith('b:') ? shortBlock(s.label) : s.label + ' · #' + s.nodes[0];
      return option(k, label, state.mapSection);
    })
    .join('');
  const programs = p.g.nodes[section.nodes[0]].detail?.Packet?.programs || [];
  return `<section class="card architecture-map"><div class="cardhead"><h2>${packet() ? 'Execution diagram' : 'Model diagram'}</h2><span class="hint">${esc(net().title)} · ${packet() ? 'scheduler dependencies' : 'tensor flow'}</span></div>
    ${stageMap}<div class="flow-toolbar"><div><span class="over">${block ? 'Inside the block' : 'Inside the stage'}</span>
    <div class="flow-heading">${sections.length > 1 ? '<select id="map-section" aria-label="Select block or section">' + choices + '</select>' : '<h3>' + esc(block ? shortBlock(block.id) : stageTitle(stage, p.stages.get(stage.id))) + '</h3>'}
    ${kind ? '<span class="hint">' + esc(kind) + '</span>' : ''}</div></div><div class="flow-actions">
    ${block ? '<button class="compact" data-block="' + esc(block.id) + '">' + (packet() ? 'Buffers' : 'Weights') + '</button>' : ''}
    <button class="compact primary-graph" data-diagram-op="${section.nodes[0]}">Operation graph →</button></div></div>
    ${sectionFlow(section, kind?.includes('Linear attention'))}
    ${programs.length ? '<div class="flow-programs">' + programList(programs) + '</div>' : ''}
    </section>`;
}
// Speech encoders carry one program per input-length bucket; a button each buries the diagram.
function programList(programs) {
  const shown = 12;
  const buttons = programs
    .slice(0, shown)
    .map((x) => '<button class="compact" data-network="' + esc(x.id) + '">' + esc(x.label) + '</button>')
    .join(' ');
  if (programs.length <= shown) return buttons;
  return (
    buttons +
    `<select id="program-network" aria-label="Open program"><option value="">All ${number(programs.length)} programs…</option>` +
    programs.map((x) => option(x.id, x.label)).join('') +
    '</select>'
  );
}
function shortBlock(id) {
  const match = id.match(/(?:^|\.)(?:layers|blocks)\.(\d+)$/);
  return match ? 'Block ' + match[1] : id;
}
