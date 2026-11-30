// PBR map preview: two models' maps on the same quad, same camera, same light. Built into ../viewer.js by build.sh.
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

const $ = (id) => document.getElementById(id);
let resolveUrl = (p) => p;            // a path inside the export folder -> URL, or a promise of one (blob URLs when the folder was picked)
const urlOf = (p) => Promise.resolve(resolveUrl(p));
const picPath = (s) => s.picture_path || `${s.name}/${s.picture}`;   // gallery: the picture's own path in the work folder
let INDEX = null, SET = null;
const S = { view: 'lit', light: 'mouse', normal: 'hybrid', split: true, a: null, b: null, wobble: false };

const VIEWS = [['lit', 'Lit'], ['picture', 'Picture'], ['albedo', 'Albedo'], ['normal', 'Normal'], ['roughness', 'Roughness'],
  ['metallic', 'Metal'], ['ao', 'AO'], ['emission', 'Emission'], ['height', 'Height']];
const LIGHTS = [['mouse', 'Follow mouse'], ['orbit', 'Orbit'], ['painted', 'Painted light'], ['env', 'Reflections only']];
const NORMALS = [['net', 'Network'], ['hybrid', 'Hybrid'], ['off', 'Off']];

// ------------------------------------------------------------------ renderer, camera, environment
const stage = $('stage');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.toneMapping = THREE.NeutralToneMapping;
renderer.outputColorSpace = THREE.SRGBColorSpace;
stage.prepend(renderer.domElement);
const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
camera.position.set(0, 0, 2.4);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.12;
const pmrem = new THREE.PMREMGenerator(renderer);
const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
const loader = new THREE.TextureLoader();
const maxAniso = renderer.capabilities.getMaxAnisotropy();
const bgColor = new THREE.Color();

function makeSide() {
  const scene = new THREE.Scene();
  scene.environment = envTex;
  const mat = new THREE.MeshStandardMaterial();
  const basic = new THREE.MeshBasicMaterial({ toneMapped: false });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1, 1, 1), mat);
  const point = new THREE.PointLight(0xffffff, 1, 0, 2);
  const dir = new THREE.DirectionalLight(0xffffff, 1);
  const marker = new THREE.Mesh(new THREE.SphereGeometry(0.01, 16, 8), new THREE.MeshBasicMaterial({ color: 0xffe2a0, toneMapped: false }));
  scene.add(mesh, point, dir, marker);
  return { scene, mesh, mat, basic, point, dir, marker, tex: null, name: null };
}
const sides = [makeSide(), makeSide()];

// ------------------------------------------------------------------ textures
const cache = new Map();
function tex(path, srgb) {
  const key = path + (srgb ? '|srgb' : '|lin');
  const cv = CANVASES.get(path);
  if (cv && !cache.has(key)) {                           // folder mode: a map composed in the page, used as it is
    const t = new THREE.CanvasTexture(cv);
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.anisotropy = maxAniso;
    t.flipY = true;
    cache.set(key, Promise.resolve(t));
  }
  if (!cache.has(key)) {
    cache.set(key, urlOf(path).then((url) => new Promise((res) => loader.load(url, (t) => {
      t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      t.anisotropy = maxAniso;
      res(t);
    }, undefined, () => res(null)))).catch(() => null));
  }
  return cache.get(key);
}
function dropCache(set) {
  const keep = INDEX && INDEX.gallery ? (k) => k.includes(`/${set.name}_`) || k.startsWith(picPath(set) + '|') : (k) => k.startsWith(set.name + '/');
  for (const [k, p] of cache) {
    if (!keep(k)) { p.then((t) => t && t.dispose()); cache.delete(k); }
  }
}

// ------------------------------------------------------------------ UI helpers
function seg(el, items, get, set) {
  el.innerHTML = '';
  for (const [v, label] of items) {
    const b = document.createElement('button');
    b.textContent = label;
    b.onclick = () => { set(v); paint(); };
    b.dataset.v = v;
    el.appendChild(b);
  }
  const paint = () => { for (const b of el.children) b.classList.toggle('on', b.dataset.v === get()); };
  paint();
  return paint;
}
const ranges = {};
for (const id of ['lightStr', 'lightH', 'envStr', 'bg', 'nStr', 'aoStr', 'emStr', 'dispStr']) {
  const r = $(id), out = r.nextElementSibling;
  const show = () => { out.textContent = (+r.value).toFixed(2); };
  r.addEventListener('input', () => { show(); if (['nStr', 'aoStr', 'emStr', 'dispStr'].includes(id)) applyAll(); });
  show();
  ranges[id] = () => +r.value;
}
for (const id of ['useRough', 'useMetal']) $(id).addEventListener('change', applyAll);
$('wobble').addEventListener('change', (e) => { S.wobble = e.target.checked; });
const paintViews = seg($('views'), VIEWS, () => S.view, (v) => { S.view = v; applyAll(); });
const paintLights = seg($('lightModes'), LIGHTS, () => S.light, (v) => { S.light = v; });
const paintNormals = seg($('normalModes'), NORMALS, () => S.normal, (v) => { S.normal = v; applyAll(); });
$('swap').onclick = () => { [S.a, S.b] = [S.b, S.a]; loadSides(); };
$('split').onclick = () => {
  S.split = !S.split;
  stage.classList.toggle('single', !S.split);
  $('split').textContent = S.split ? 'Single view' : 'Split view';
};
$('selA').onchange = (e) => { S.a = e.target.value; loadSides(); };
$('selB').onchange = (e) => { S.b = e.target.value; loadSides(); };

// ------------------------------------------------------------------ sets
function listed(s) {
  const f = $('splitFilter').value;
  return !INDEX.gallery || f === 'all' || (f === 'none' ? !s.split : s.split === f);
}
function buildList() {
  const box = $('sets');
  box.querySelectorAll('.set, h2').forEach((e) => e.remove());
  const groups = INDEX.gallery ? INDEX.setOrder.map((g) => [g, g])
    : [['picture', 'Your pictures'], ['test', 'Test samples (with ground truth)']];
  for (const [kind, title] of groups) {
    const items = INDEX.sets.filter((s) => (INDEX.gallery ? s.group : (s.kind || 'picture')) === kind && listed(s));
    if (!items.length) continue;
    const h = document.createElement('h2'); h.textContent = title; box.appendChild(h);
    for (const s of items) {
      const d = document.createElement('div');
      d.className = 'set'; d.dataset.name = s.name;
      d.innerHTML = `<img loading="lazy" alt=""><div class="t"><div class="n"></div><div class="s"></div></div>`;
      urlOf(picPath(s)).then((u) => { d.querySelector('img').src = u; });
      d.querySelector('.n').textContent = s.name;
      if (s.split) d.querySelector('.n').insertAdjacentHTML('beforeend', `<span class="badge ${s.split}">${s.split}</span>`);
      d.querySelector('.s').textContent = s.material ? s.material.replace(/\+/g, ' + ') : s._prepare ? Object.keys(s.models).join(', ')
        : INDEX.gallery ? `${Object.keys(s.models).length} models` + (Object.keys(s.labels || {}).length ? ` · labels: ${Object.keys(s.labels).join(', ')}` : '')
        : `${s.width}×${s.height} · ${Object.keys(s.models).join(', ')}`;
      d.title = s.material || s.source || s.name;
      d.onclick = () => selectSet(s.name);
      box.appendChild(d);
    }
  }
}

function modelNames(set) {
  const n = Object.keys(set.models);
  return n.includes('truth') ? ['truth', ...n.filter((x) => x !== 'truth')] : n;
}

async function selectSet(name) {
  const hadTruth = SET && 'truth' in SET.models;
  const next = INDEX.sets.find((s) => s.name === name) || INDEX.sets[0];
  if (next._prepare) {                                   // folder mode: read the picture and compose its maps first
    $('busy').style.display = 'block';
    try { await next._prepare(); } catch (e) { console.error(e); }
  }
  SET = next;
  document.querySelectorAll('.set').forEach((e) => e.classList.toggle('on', e.dataset.name === SET.name));
  const names = modelNames(SET);
  const trained = names.filter((n) => n !== 'truth');
  if (!names.includes(S.a)) S.a = trained[trained.length - 1] || names[0];
  if (names.includes('truth') && !hadTruth && S.a !== 'truth') S.b = 'truth';    // a test sample: compare with its real maps
  if (!names.includes(S.b) || S.b === S.a) S.b = names.includes('truth') && S.a !== 'truth' ? 'truth' : (names.find((n) => n !== S.a) || S.a);
  for (const id of ['selA', 'selB']) {
    const sel = $(id);
    sel.innerHTML = names.map((n) => `<option value="${n}">${n === 'truth' ? 'truth (the real maps)' : n}</option>`).join('');
  }
  // geometry: the picture's aspect, finely divided for displacement
  const asp = SET.width / SET.height;
  const w = asp >= 1 ? 1 : asp, h = asp >= 1 ? 1 / asp : 1;
  const segs = Math.round(Math.min(512, Math.max(SET.width, SET.height)) / 2);
  for (const s of sides) {
    s.mesh.geometry.dispose();
    s.mesh.geometry = new THREE.PlaneGeometry(w, h, Math.max(1, Math.round(segs * w)), Math.max(1, Math.round(segs * h)));
  }
  SET._w = w; SET._h = h;
  dropCache(SET);
  fitCamera();
  loadSides();
}

async function loadSides() {
  $('selA').value = S.a; $('selB').value = S.b;
  $('busy').style.display = 'block';
  const set = SET;
  await Promise.all([S.a, S.b].map(async (name, i) => {
    const m = set.models[name], d = `${m.dir}/`, f = m.files;
    const [alb, nrm, nh, orm, em, hgt] = await Promise.all([tex(d + f.albedo, true), tex(d + f.normal), f.normal_hybrid ? tex(d + f.normal_hybrid) : null,
      tex(d + f.orm), tex(d + f.emission, true), tex(d + f.height)]);
    if (set !== SET) return;
    Object.assign(sides[i], { tex: { alb, nrm, nh, orm, em, hgt }, name, model: m, dir: d });
  }));
  if (set !== SET) return;
  $('busy').style.display = 'none';
  await applyAll();
  labels();
  files();
}

let applyToken = 0;
async function applyAll() {
  const token = ++applyToken;
  for (const s of sides) {
    if (!s.tex) continue;
    const t = s.tex, m = s.mat, f = s.model.files;
    const nStr = ranges.nStr(), disp = ranges.dispStr();
    m.map = t.alb;
    m.normalMap = S.normal === 'off' ? null : (S.normal === 'hybrid' && t.nh ? t.nh : t.nrm);
    m.normalScale.set(nStr, nStr);
    const ur = $('useRough').checked, um = $('useMetal').checked;
    m.roughnessMap = ur ? t.orm : null; m.roughness = ur ? 1 : 0.6;
    m.metalnessMap = um ? t.orm : null; m.metalness = um ? 1 : 0;
    m.aoMap = t.orm; m.aoMapIntensity = ranges.aoStr();
    m.emissiveMap = t.em; m.emissive.set(0xffffff); m.emissiveIntensity = ranges.emStr();
    // displacement in the same units as the normals: the height's range in pixels over the picture's width
    const scale = disp * (s.model.height_px || 0) / SET.width * SET._w;
    m.displacementMap = disp > 0 ? t.hgt : null; m.displacementScale = scale; m.displacementBias = -scale / 2;
    m.alphaTest = SET.alpha ? 0.5 : 0;
    m.needsUpdate = true;
    // the flat views
    if (S.view !== 'lit') {
      const key = { picture: null, albedo: f.albedo, normal: S.normal === 'hybrid' && f.normal_hybrid ? f.normal_hybrid : f.normal, roughness: f.roughness,
        metallic: f.metallic, ao: f.ao, emission: f.emission, height: f.height }[S.view];
      const tx = await tex(key ? s.dir + key : picPath(SET), true);
      if (token !== applyToken) return;
      s.basic.map = tx; s.basic.alphaTest = SET.alpha ? 0.5 : 0; s.basic.needsUpdate = true;
    }
    s.mesh.material = S.view === 'lit' ? m : s.basic;
  }
  paintViews(); paintNormals();
}

function pct(x) { return x == null ? '–' : `${(100 * x).toFixed(x < 0.1 ? 1 : 0)} %`; }
function labels() {
  for (const [i, id] of [[0, 'labA'], [1, 'labB']]) {
    const s = sides[i], st = s.model.stats || {};
    const nm = s.name === 'truth' ? 'truth (the real maps)' : s.name;
    $(id).innerHTML = `<b>${i ? 'B' : 'A'}: ${nm}</b><div class="s">metal ${pct(st.metal_share)} · roughness ${st.rough_mean == null ? '–' : st.rough_mean.toFixed(2)} · glow ${pct(st.glow_share)}</div>`;
  }
}
function files() {
  const out = [];
  for (const s of sides.slice(0, S.split ? 2 : 1)) {
    const f = s.model.files;
    out.push(`<p><b>${s.name}</b>: ${INDEX.gallery ? s.model.dir : `${SET.name}/${s.model.dir.split('/').pop()}`}/<br>` +
      Object.entries(f).filter(([k, v]) => !CANVASES.has(s.dir + v))
        .map(([k, v]) => `<a data-path="${s.dir + v}" target="_blank" ${k === 'glb' ? `download="${v}"` : ''}>${k.replace(/^src_/, '')}</a>`).join(' · ') + '</p>');
  }
  if (SET.material) out.push(`<p>Materials: ${SET.material.replace(/\+/g, ', ')}</p>`);
  if (INDEX.gallery) {
    out.push(`<p>Picture: ${SET.picture_path}${SET.split ? ` · <b>${SET.split}</b>${SET.group ? ` (${SET.group})` : ''}` : ''}</p>`);
    const lab = Object.entries(SET.labels || {});
    if (lab.length) out.push(`<p>Labels: ${lab.map(([k, v]) => `<a data-path="${v}" target="_blank">${k}</a>`).join(' · ')}</p>`);
  }
  $('files').innerHTML = out.join('');
  $('files').querySelectorAll('a[data-path]').forEach((a) => urlOf(a.dataset.path).then((u) => { a.href = u; }));
}

// ------------------------------------------------------------------ camera and light
function viewRects() {
  const w = stage.clientWidth, h = stage.clientHeight;
  return S.split ? [[0, 0, w / 2, h], [w / 2, 0, w / 2, h]] : [[0, 0, w, h]];
}
function fitCamera() {
  const [r] = viewRects();
  const asp = r[2] / r[3], t = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  const d = Math.max((SET?._h || 1) / 2 / t, (SET?._w || 1) / 2 / (t * asp)) * 1.1;
  camera.position.set(0, 0, d); controls.target.set(0, 0, 0); controls.update();
}
renderer.domElement.addEventListener('dblclick', fitCamera);

const lightPos = new THREE.Vector3(0.2, 0.25, 0.25);
const ray = new THREE.Raycaster();
renderer.domElement.addEventListener('pointermove', (e) => {
  if (e.buttons) return;                                  // dragging orbits the camera
  const box = renderer.domElement.getBoundingClientRect();
  const x = e.clientX - box.left, y = e.clientY - box.top;
  const rects = viewRects();
  const i = rects.findIndex((r) => x >= r[0] && x < r[0] + r[2]);
  if (i < 0) return;
  const r = rects[i];
  ray.setFromCamera(new THREE.Vector2(((x - r[0]) / r[2]) * 2 - 1, -(y / r[3]) * 2 + 1), camera);
  const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(new THREE.Vector3(0, 0, 1).applyQuaternion(sides[i].mesh.quaternion), new THREE.Vector3());
  const p = ray.ray.intersectPlane(plane, new THREE.Vector3());
  if (p) lightPos.copy(sides[i].mesh.worldToLocal(p));
});

function lightDir(t) {
  if (S.light === 'orbit') {
    const az = t * 0.7, el = THREE.MathUtils.degToRad(35);
    return new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el));
  }
  // painted: model A's estimate of the picture's light (the render's own light for a test sample's truth)
  const L = sides[0].model?.light || sides[1].model?.light || [0.4, 0.5, 0.77];
  return new THREE.Vector3(...L).normalize();
}

function updateLights(t) {
  const str = ranges.lightStr(), h = ranges.lightH();
  const v = S.view === 'lit';
  for (const s of sides) {
    s.scene.environmentIntensity = ranges.envStr();
    s.point.visible = S.light === 'mouse';
    s.dir.visible = S.light === 'orbit' || S.light === 'painted';
    if (S.light === 'mouse') {
      const p = new THREE.Vector3(lightPos.x, lightPos.y, h);
      s.point.position.copy(s.mesh.localToWorld(p));
      s.point.intensity = str * Math.PI * h * h * 1.4;     // about the albedo at the spot under the light
      s.marker.position.copy(s.point.position);
    } else if (s.dir.visible) {
      const d = lightDir(t).applyQuaternion(s.mesh.quaternion);
      s.dir.position.copy(d);
      s.dir.intensity = str * Math.PI * 0.9;
      s.marker.position.copy(d.clone().multiplyScalar(0.55));
    }
    s.marker.visible = v && $('marker').checked && S.light !== 'env';
  }
}

// ------------------------------------------------------------------ loop
let lastW = 0, lastH = 0;
const clock = new THREE.Timer();
function frame(ts) {
  requestAnimationFrame(frame);
  clock.update(ts);
  const t = clock.getElapsed();
  const w = stage.clientWidth, h = stage.clientHeight;
  if (w !== lastW || h !== lastH) { renderer.setSize(w, h, false); lastW = w; lastH = h; }
  controls.update();
  if (!SET || !sides[0].tex) return;
  for (const s of sides) {
    if (S.wobble) s.mesh.rotation.set(Math.sin(t * 0.8) * 0.22, Math.sin(t * 0.55) * 0.4, 0);
    else s.mesh.rotation.set(0, 0, 0);
  }
  updateLights(t);
  const g = ranges.bg();
  bgColor.setRGB(g, g, g, THREE.SRGBColorSpace);
  const rects = viewRects();
  camera.aspect = rects[0][2] / rects[0][3];
  camera.updateProjectionMatrix();
  renderer.setScissorTest(true);
  rects.forEach((r, i) => {
    renderer.setViewport(r[0], r[1], r[2], r[3]);
    renderer.setScissor(r[0], r[1], r[2], r[3]);
    sides[i].scene.background = bgColor;
    renderer.render(sides[i].scene, camera);
  });
}
requestAnimationFrame(frame);

window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
  const k = e.key.toLowerCase();
  if (k >= '1' && k <= '9' && VIEWS[+k - 1]) { S.view = VIEWS[+k - 1][0]; applyAll(); }
  else if (k === 'w') { S.wobble = !S.wobble; $('wobble').checked = S.wobble; }
  else if (k === 's') $('swap').click();
  else if (k === 'arrowdown' || k === 'arrowup') {
    const order = [...document.querySelectorAll('.set')].map((d) => d.dataset.name);
    const j = order.indexOf(SET.name) + (k === 'arrowdown' ? 1 : -1);
    if (order[j]) { selectSet(order[j]); e.preventDefault(); }
  }
});

// ------------------------------------------------------------------ start: index.json over http, or a picked / dropped folder
// ------------------------------------------------------------------ folder mode: pictures with their maps
// Maps are found by the picture's name plus a suffix, beside the picture or in added maps folders (each folder is
// one column to compare). The generator's names (_normal, _albedo, _ao, _glow, _material, _relief, _height,
// _depth, _maps.json) and the export's (_roughness, _metallic, _orm, _emission, _normal_hybrid ...) are both read.
const RESERVED = ['_normal_hybrid', '_metallic_smoothness', '_mask_map', '_solid_normal', '_fluid_normal', '_da3_near', '_da3_sky',
  '_horizon2', '_flowdir', '_normal', '_height', '_glow', '_ao', '_albedo', '_depth', '_masks', '_mask', '_fx', '_fuel', '_horizon',
  '_flow', '_layers', '_relief', '_material', '_ids', '_order', '_alt', '_grid', '_scene', '_roughness', '_rough', '_metallic',
  '_metal', '_emission', '_orm', '_maps'];
const IMG_EXT = /\.(png|jpe?g|webp|bmp|gif)$/i;
const MAP_KEYS = { normal: ['_normal'], normal_hybrid: ['_normal_hybrid'], albedo: ['_albedo'], roughness: ['_roughness', '_rough'],
  metallic: ['_metallic', '_metal'], ao: ['_ao'], emission: ['_emission'], glow: ['_glow'], material: ['_material'], orm: ['_orm'],
  relief: ['_relief'], height: ['_height'], depth: ['_depth'], ms: ['_metallic_smoothness'], maskmap: ['_mask_map'] };
const FOLDERS = { pictures: null, maps: [] };          // each: { name, files: Map(lower relative name -> File) }
const VIRTUAL = new Map();                              // virtual path -> blob URL
const CANVASES = new Map();                             // virtual path -> canvas (maps composed in the page)

function splitName(path) {
  const base = path.split('/').pop();
  const dot = base.lastIndexOf('.');
  return [dot > 0 ? base.slice(0, dot) : base, dot > 0 ? base.slice(dot) : ''];
}
function isMap(stem) { const l = stem.toLowerCase(); return RESERVED.some((r) => l.endsWith(r)); }

function folderFrom(list) {
  const files = new Map();
  let name = '';
  for (const { path, file } of list) {
    const p = path.replace(/\\/g, '/').replace(/^\/+/, '');
    if (!name) name = p.includes('/') ? p.split('/')[0] : 'folder';
    files.set(p.split('/').pop().toLowerCase(), file);   // by file name: sub-folders are flattened
  }
  return { name, files };
}

function findMaps(folder, stem) {
  const out = {};
  const l = stem.toLowerCase();
  for (const [key, sufs] of Object.entries(MAP_KEYS)) {
    for (const suf of sufs) {
      for (const ext of ['.png', '.jpg', '.jpeg', '.webp']) {
        const f = folder.files.get(l + suf + ext);
        if (f) { out[key] = f; break; }
      }
      if (out[key]) break;
    }
  }
  const side = folder.files.get(l + '_maps.json');
  if (side) out.sidecar = side;
  return out;
}

async function pixelsOf(file, w, h) {
  const bmp = await createImageBitmap(file);
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(bmp, 0, 0, w, h);
  bmp.close && bmp.close();
  return g.getImageData(0, 0, w, h).data;
}

function canvasOf(data, w, h) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  c.getContext('2d').putImageData(new ImageData(data, w, h), 0, 0);
  return c;
}

async function composeModel(set, mname, maps, pic, w, h) {
  // one model column: albedo, normal, ORM (R AO, G roughness, B metal), emission, height, as the viewer wants them
  const side = maps.sidecar ? JSON.parse(await maps.sidecar.text()) : {};
  const packs = side.packs || {};
  const chan = (suf, kind, dflt) => { const k = packs[suf]; const i = k ? k.findIndex((x) => x.toLowerCase() === kind) : -1; return i >= 0 ? i : dflt; };
  const px = {};
  for (const [k, f] of Object.entries(maps)) if (k !== 'sidecar') px[k] = await pixelsOf(f, w, h);
  const n = w * h, orm = new Uint8ClampedArray(n * 4), emi = new Uint8ClampedArray(n * 4), hgt = new Uint8ClampedArray(n * 4);
  const iR = chan('_material', 'roughness', 0), iM = chan('_material', 'metal', 1), iA = chan('_relief', 'ao', 1);
  const iH = Math.max(chan('_relief', 'height', -1), chan('_relief', 'depth', -1), 0);
  const glowGrey = px.glow ? (() => { for (let i = 0; i < n * 4; i += 4 * 97) if (Math.abs(px.glow[i] - px.glow[i + 1]) > 3 || Math.abs(px.glow[i] - px.glow[i + 2]) > 3) return false; return true; })() : true;
  const farther = side.depth && side.depth.larger_is_farther;
  let metalN = 0, roughS = 0, glowN = 0;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    const ao = px.ao ? px.ao[j] : px.orm ? px.orm[j] : px.maskmap ? px.maskmap[j + 1] : px.relief ? px.relief[j + iA] : 255;
    const r = px.roughness ? px.roughness[j] : px.material ? px.material[j + iR] : px.orm ? px.orm[j + 1]
      : px.ms ? 255 - px.ms[j + 3] : px.maskmap ? 255 - px.maskmap[j + 3] : 153;
    const m = px.metallic ? px.metallic[j] : px.material ? px.material[j + iM] : px.orm ? px.orm[j + 2] : px.ms ? px.ms[j] : px.maskmap ? px.maskmap[j] : 0;
    orm[j] = ao; orm[j + 1] = r; orm[j + 2] = m; orm[j + 3] = 255;
    metalN += m > 127; roughS += r; 
    if (px.emission) { emi[j] = px.emission[j]; emi[j + 1] = px.emission[j + 1]; emi[j + 2] = px.emission[j + 2]; }
    else if (px.glow) {
      if (glowGrey) { const g = px.glow[j] / 255; emi[j] = pic[j] * g; emi[j + 1] = pic[j + 1] * g; emi[j + 2] = pic[j + 2] * g; glowN += g > 0.5; }
      else { emi[j] = px.glow[j]; emi[j + 1] = px.glow[j + 1]; emi[j + 2] = px.glow[j + 2]; glowN += px.glow[j] + px.glow[j + 1] + px.glow[j + 2] > 384; }
    }
    emi[j + 3] = 255;
    const hv = px.height ? px.height[j] : px.relief ? px.relief[j + iH] : px.depth ? (farther ? 255 - px.depth[j] : px.depth[j]) : 128;
    hgt[j] = hgt[j + 1] = hgt[j + 2] = hv; hgt[j + 3] = 255;
  }
  const dir = `${set.name}/${mname}`, files = {};
  const put = (key, url) => { files[key] = key + '.png'; VIRTUAL.set(`${dir}/${key}.png`, url); };
  const putCanvas = (key, data) => { files[key] = key + '.png'; CANVASES.set(`${dir}/${key}.png`, canvasOf(data, w, h)); };
  putCanvas('orm', orm);
  putCanvas('emission', emi);
  putCanvas('height', hgt);
  put('albedo', maps.albedo ? URL.createObjectURL(maps.albedo) : VIRTUAL.get(`${set.name}/picture`));
  for (const k of ['normal', 'normal_hybrid']) if (maps[k]) put(k, URL.createObjectURL(maps[k]));
  if (!files.normal) {                                   // no normal map: flat
    const flat = new Uint8ClampedArray(n * 4);
    for (let j = 0; j < n * 4; j += 4) { flat[j] = 128; flat[j + 1] = 128; flat[j + 2] = 255; flat[j + 3] = 255; }
    putCanvas('normal', flat);
  }
  for (const [k, f] of Object.entries(maps)) if (!['sidecar', 'albedo', 'normal', 'normal_hybrid'].includes(k)) files['src_' + k] = f.name, VIRTUAL.set(`${dir}/${f.name}`, URL.createObjectURL(f));
  const L = side.light && side.light.direction;
  return { dir, files, light: L || null, height_px: 0.04 * Math.max(w, h),
           stats: { metal_share: metalN / n, rough_mean: roughS / n / 255, glow_share: glowN / n } };
}

function buildFolderIndex() {
  const pics = [];
  const pf = FOLDERS.pictures;
  if (!pf) return;
  for (const [lname, file] of pf.files) {
    if (!IMG_EXT.test(lname)) continue;
    const [stem] = splitName(file.name);
    if (isMap(stem)) continue;
    pics.push({ stem, file });
  }
  pics.sort((a, b) => a.stem.localeCompare(b.stem));
  const sources = [{ name: 'beside the pictures', files: pf.files }, ...FOLDERS.maps];
  const sets = [];
  for (const { stem, file } of pics) {
    const found = sources.map((src) => [src.name, findMaps(src, stem)]).filter(([, m]) => Object.keys(m).some((k) => k !== 'sidecar'));
    const set = { name: stem, kind: 'picture', picture: 'picture', models: {}, source: file.name, width: 1, height: 1 };
    for (const [n] of found) set.models[n] = { dir: `${stem}/${n}`, files: {} };
    if (!found.length) set.models['no maps'] = { dir: `${stem}/none`, files: {} };
    VIRTUAL.set(`${stem}/picture`, URL.createObjectURL(file));
    set._prepare = async () => {
      if (set._ready) return;
      const bmp = await createImageBitmap(file);
      const sc = Math.min(1, 2048 / Math.max(bmp.width, bmp.height));
      const w = Math.max(1, Math.round(bmp.width * sc)), h = Math.max(1, Math.round(bmp.height * sc));
      bmp.close && bmp.close();
      const pic = await pixelsOf(file, w, h);
      let alpha = false;
      for (let i = 3; i < pic.length; i += 4 * 13) if (pic[i] < 250) { alpha = true; break; }
      set.width = w; set.height = h; set.alpha = alpha;
      set.models = {};
      for (const [n, maps] of (found.length ? found : [['no maps', {}]])) set.models[n] = await composeModel(set, n, maps, pic, w, h);
      set._ready = true;
    };
    sets.push(set);
  }
  INDEX = { sets };
  resolveUrl = (p) => VIRTUAL.get(p) || p;
  cache.clear();
  CANVASES.clear();
  if (!sets.length) { alert('No pictures in that folder (png, jpg, webp; maps are recognised by their suffix).'); return; }
  start();
}

function filesOf(input) { return [...input.files].map((f) => ({ path: f.webkitRelativePath || f.name, file: f })); }
$('openPics').onchange = (e) => { FOLDERS.pictures = folderFrom(filesOf(e.target)); FOLDERS.maps = []; buildFolderIndex(); e.target.value = ''; };
$('addMaps').onchange = (e) => {
  if (!FOLDERS.pictures) { alert('Open a pictures folder first.'); return; }
  FOLDERS.maps.push(folderFrom(filesOf(e.target))); buildFolderIndex(); e.target.value = '';
};
$('pickPics').onchange = (e) => { FOLDERS.pictures = folderFrom(filesOf(e.target)); FOLDERS.maps = []; buildFolderIndex(); };

function start() {
  if (!INDEX.sets || !INDEX.sets.length) { $('busy').textContent = INDEX.gallery ? 'gallery.json lists no pictures with maps' : 'index.json lists no sets'; $('busy').style.display = 'block'; return; }
  $('drop').style.display = 'none';
  $('splitFilter').hidden = !INDEX.gallery;
  buildList();
  selectSet(INDEX.sets[0].name);
  $('folderNote').textContent = FOLDERS.pictures ? `${FOLDERS.pictures.name}` + (FOLDERS.maps.length ? ` + maps from ${FOLDERS.maps.map((m) => m.name).join(', ')}` : '') : '';
}

function useFiles(list) {
  const map = new Map();
  for (const { path, file } of list) map.set(path.replace(/\\/g, '/').replace(/^\/+/, ''), file);
  const key = [...map.keys()].filter((k) => k === 'index.json' || k.endsWith('/index.json')).sort((a, b) => a.length - b.length)[0];
  if (!key) { alert('No index.json in that folder: choose the pbr folder the export wrote.'); return; }
  const base = key.slice(0, key.length - 'index.json'.length);
  const urls = new Map();
  resolveUrl = (p) => {
    const f = map.get(base + p);
    if (!f) return p;
    if (!urls.has(f)) urls.set(f, URL.createObjectURL(f));
    return urls.get(f);
  };
  cache.clear();
  map.get(key).text().then((t) => { INDEX = JSON.parse(t); start(); });
}

async function walk(entry, prefix, out) {
  if (entry.isFile) {
    out.push({ path: prefix + entry.name, file: await new Promise((res, rej) => entry.file(res, rej)) });
  } else if (entry.isDirectory) {
    const rd = entry.createReader();
    for (;;) {
      const batch = await new Promise((res, rej) => rd.readEntries(res, rej));
      if (!batch.length) break;
      for (const e of batch) await walk(e, prefix + entry.name + '/', out);
    }
  }
}

function showDrop() {
  const d = $('drop');
  d.style.display = 'grid';
  $('pick').onchange = (e) => useFiles([...e.target.files].map((f) => ({ path: f.webkitRelativePath || f.name, file: f })));
  d.addEventListener('dragover', (e) => { e.preventDefault(); d.classList.add('over'); });
  d.addEventListener('dragleave', () => d.classList.remove('over'));
  d.addEventListener('drop', async (e) => {
    e.preventDefault(); d.classList.remove('over');
    const out = [];
    for (const it of [...e.dataTransfer.items]) {
      const en = it.webkitGetAsEntry && it.webkitGetAsEntry();
      if (en) await walk(en, '', out);
    }
    useFiles(out);
  });
}

window.pbrViewer = { state: () => ({ a: S.a, b: S.b, set: SET && SET.name, sets: INDEX && INDEX.sets.map((x) => [x.name, Object.keys(x.models)]),
  folders: FOLDERS.maps.map((m) => [m.name, [...m.files.keys()]]) }) };

// ------------------------------------------------------------------ gallery: the work folder's manifest (tools/gallery.py)
function fromGallery(g) {
  const sets = [];
  const order = g.sets.map((x) => x.name);
  for (const st of g.sets) {
    for (const key of st.pictures) {
      const e = g.pictures[key];
      const models = {};
      for (const v of g.variants || Object.keys(e.maps)) if (e.maps[v]) models[v] = e.maps[v];
      if (!Object.keys(models).length) continue;
      sets.push({ name: key, group: st.name, split: e.split, picture_path: e.file, width: e.width, height: e.height,
        alpha: !!e.alpha, models, labels: e.labels, source: e.file });
    }
  }
  return { gallery: true, setOrder: order, sets, updated: g.updated };
}

let workDir = null;
async function fileAt(dir, path) {
  const parts = path.split('/').filter(Boolean);
  let d = dir;
  for (const p of parts.slice(0, -1)) d = await d.getDirectoryHandle(p);
  return (await d.getFileHandle(parts[parts.length - 1])).getFile();
}
async function useWorkDir(dir) {
  const g = JSON.parse(await (await fileAt(dir, 'gallery.json')).text());
  workDir = dir;
  const urls = new Map();
  resolveUrl = (p) => {
    if (!urls.has(p)) urls.set(p, fileAt(workDir, p).then((f) => URL.createObjectURL(f)));
    return urls.get(p);
  };
  cache.clear();
  INDEX = fromGallery(g);
  FOLDERS.pictures = null;
  start();
  $('folderNote').textContent = `${dir.name} · updated ${g.updated || '?'}`;
}
// the last work folder, remembered in this browser (IndexedDB); the browser asks again for permission
function idb(mode, fn) {
  return new Promise((res, rej) => {
    const r = indexedDB.open('pbr-viewer', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('kv');
    r.onsuccess = () => { const tx = r.result.transaction('kv', mode); const q = fn(tx.objectStore('kv')); tx.oncomplete = () => res(q && q.result); tx.onerror = () => rej(tx.error); };
    r.onerror = () => rej(r.error);
  });
}
async function pickWork() {
  try {
    const dir = await window.showDirectoryPicker({ id: 'pbr-work', mode: 'read' });
    await useWorkDir(dir);
    idb('readwrite', (st) => st.put(dir, 'work')).catch(() => {});
  } catch (e) {
    if (e.name !== 'AbortError') alert(`Could not open the work folder: ${e.message}\n(It needs gallery.json: run tools/gallery.py --root <folder> first.)`);
  }
}
async function offerWork() {
  if (!window.showDirectoryPicker) return;               // Firefox, Safari: serve the folder instead (gallery.py --serve)
  for (const id of ['openWork', 'openWork2']) { $(id).hidden = false; $(id).onclick = pickWork; }
  $('workRow').hidden = false;
  let last = null;
  try { last = await idb('readonly', (st) => st.get('work')); } catch (e) { /* no storage */ }
  if (!last) return;
  for (const id of ['reopenWork', 'reopenWork2']) {
    const b = $(id);
    b.hidden = false; b.textContent = `Reopen ${last.name}`;
    b.onclick = async () => {
      if ((await last.requestPermission({ mode: 'read' })) === 'granted') useWorkDir(last).catch((e) => alert(e.message));
    };
  }
}
$('splitFilter').onchange = () => { buildList(); if (SET) document.querySelectorAll('.set').forEach((e) => e.classList.toggle('on', e.dataset.name === SET.name)); };

window.pbrViewer.gallery = () => INDEX && INDEX.gallery ? INDEX.sets.map((x) => [x.name, x.group, x.split, Object.keys(x.models)]) : null;

offerWork();
fetch('gallery.json', { cache: 'no-store' })
  .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
  .then((g) => { INDEX = fromGallery(g); start(); $('folderNote').textContent = `work folder · updated ${g.updated || '?'}`; })
  .catch(() => fetch('index.json', { cache: 'no-store' })
    .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then((j) => { INDEX = j; start(); })
    .catch(showDrop));
