// PointCloud - dependency-free WebGL1 point-cloud renderer (ES module).
//
// public API (see dev/cloud-demo.html for usage):
//   new PointCloud(canvas, { background, pointSize, autoRotate })
//   setPositions(Float32Array, { animate })
//   setColors(Uint8Array)
//   setSizes(Float32Array | null)
//   setHighlight(indices, rgba)
//   focus(index, { ms, zoom })
//   reset({ ms })
//   setAutoRotate(bool)
//   onPick(fn) / onHover(fn) / onFrame(fn)
//   project(index) -> { x, y, depth, visible }
//   resize() / destroy()
//
// Importing this module touches neither window nor document; all DOM access
// happens inside the constructor and its methods.

const TAU = Math.PI * 2;
const FOV = (40 * Math.PI) / 180;
const MAX_PITCH = (85 * Math.PI) / 180;
const DEFAULT_YAW = 0.6;
const DEFAULT_PITCH = 0.25;
const ORBIT_SPEED = 0.006;
const AUTO_SPEED = TAU / 90;
const AUTO_DELAY = 4000;
const PICK_RADIUS = 14;
const CLICK_SLOP = 9;
const DOUBLE_TAP_MS = 320;
const DOUBLE_TAP_PX = 28;

function nowMs() {
  return typeof performance !== 'undefined' && performance.now
    ? performance.now()
    : Date.now();
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function mat4Perspective(out, fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) / (near - far);
  out[11] = -1;
  out[14] = (2 * far * near) / (near - far);
  return out;
}

function mat4LookAt(out, eye, center, up) {
  let zx = eye[0] - center[0];
  let zy = eye[1] - center[1];
  let zz = eye[2] - center[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len;
  zy /= len;
  zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len;
  xy /= len;
  xz /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  out[0] = xx;
  out[1] = yx;
  out[2] = zx;
  out[3] = 0;
  out[4] = xy;
  out[5] = yy;
  out[6] = zy;
  out[7] = 0;
  out[8] = xz;
  out[9] = yz;
  out[10] = zz;
  out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function mat4Multiply(out, a, b) {
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4];
    const b1 = b[c * 4 + 1];
    const b2 = b[c * 4 + 2];
    const b3 = b[c * 4 + 3];
    out[c * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

const POINT_VS = `
attribute vec3 a_position;
attribute vec4 a_color;
attribute float a_size;
uniform mat4 u_viewProj;
uniform vec3 u_cameraPos;
uniform float u_pointSize;
uniform float u_dpr;
uniform float u_refDist;
uniform float u_sizeScale;
uniform float u_minSize;
uniform float u_maxSize;
varying vec4 v_color;
varying float v_px;
void main() {
  float d = max(distance(a_position, u_cameraPos), 0.0001);
  float att = clamp(pow(u_refDist / d, 0.5), 0.4, 2.5);
  float px = u_pointSize * a_size * u_dpr * att * u_sizeScale;
  px = max(px, u_minSize * u_dpr);
  v_px = min(px, u_maxSize);
  gl_PointSize = v_px;
  gl_Position = u_viewProj * vec4(a_position, 1.0);
  v_color = a_color;
}
`;

const POINT_FS = `
precision mediump float;
varying vec4 v_color;
varying float v_px;
void main() {
  vec2 p = gl_PointCoord - vec2(0.5);
  float r = length(p) * 2.0;
  if (r > 1.0) discard;
  float w = max(2.0 / max(v_px, 1.0), 0.02);
  float a = 1.0 - smoothstep(1.0 - w, 1.0, r);
  float alpha = v_color.a * a;
  if (alpha <= 0.0) discard;
  gl_FragColor = vec4(v_color.rgb * alpha, alpha);
}
`;

const RING_VS = `
attribute vec3 a_position;
attribute float a_size;
uniform mat4 u_viewProj;
uniform vec3 u_cameraPos;
uniform float u_pointSize;
uniform float u_dpr;
uniform float u_refDist;
uniform float u_sizeScale;
uniform float u_minSize;
uniform float u_maxSize;
varying float v_px;
void main() {
  float d = max(distance(a_position, u_cameraPos), 0.0001);
  float att = clamp(pow(u_refDist / d, 0.5), 0.4, 2.5);
  float px = u_pointSize * a_size * u_dpr * att * u_sizeScale;
  px = max(px, u_minSize * u_dpr);
  v_px = min(px, u_maxSize);
  gl_PointSize = v_px;
  gl_Position = u_viewProj * vec4(a_position, 1.0);
}
`;

const RING_FS = `
precision mediump float;
uniform vec4 u_ringColor;
varying float v_px;
void main() {
  vec2 p = gl_PointCoord - vec2(0.5);
  float r = length(p) * 2.0;
  if (r > 1.0) discard;
  float w = max(2.0 / max(v_px, 1.0), 0.02);
  float inner = 0.68;
  float a = smoothstep(inner - w, inner, r) * (1.0 - smoothstep(1.0 - w, 1.0, r));
  float alpha = u_ringColor.a * a;
  if (alpha <= 0.0) discard;
  gl_FragColor = vec4(u_ringColor.rgb * alpha, alpha);
}
`;

export class PointCloud {
  constructor(canvas, options = {}) {
    if (!canvas) throw new Error('PointCloud: a canvas element is required');
    const opt = options || {};

    this.canvas = canvas;
    const bg = opt.background || [0.04, 0.05, 0.07, 1];
    this._background = new Float32Array([bg[0] || 0, bg[1] || 0, bg[2] || 0, bg[3] != null ? bg[3] : 1]);
    this._pointSize = opt.pointSize != null ? Number(opt.pointSize) : 3;
    if (!isFinite(this._pointSize) || this._pointSize <= 0) this._pointSize = 3;
    this._autoRotate = !!opt.autoRotate;

    this._count = 0;
    this._positions = new Float32Array(0);
    this._colors = new Uint8Array(0);
    this._sizes = new Float32Array(0);

    this._dirtyPos = false;
    this._dirtyColor = false;
    this._dirtySize = false;
    this._dirtyRings = false;

    this._posTween = null;
    this._camTween = null;

    this._target = [0, 0, 0];
    this._yaw = DEFAULT_YAW;
    this._pitch = DEFAULT_PITCH;
    this._distance = 3;
    this._baseDistance = 3;
    this._refDistance = 3;
    this._minDistance = 0.15;
    this._maxDistance = 60;

    this._viewProj = new Float32Array(16);
    this._proj = new Float32Array(16);
    this._view = new Float32Array(16);
    this._cameraPos = new Float32Array(3);
    this._eye = [0, 0, 0];

    this._cssW = 1;
    this._cssH = 1;
    this._dpr = 1;

    this._highlightIndices = [];
    this._highlightColor = new Float32Array([1, 1, 1, 1]);
    this._ringPos = new Float32Array(0);
    this._ringSize = new Float32Array(0);
    this._ringCount = 0;

    this._onPick = null;
    this._onHover = null;
    this._onFrame = null;

    this._pointers = new Map();
    this._pinch = null;
    this._interacting = false;
    this._dragging = false;
    this._dragMoved = 0;
    this._dragStartX = 0;
    this._dragStartY = 0;
    this._dragStartTime = 0;
    this._vyaw = 0;
    this._vpitch = 0;
    this._lastTap = null;

    this._needsDraw = true;
    this._raf = 0;
    this._lastFrame = 0;
    this._wakeTimer = 0;
    this._hoverRaf = 0;
    this._hoverX = 0;
    this._hoverY = 0;
    this._lost = false;
    this._destroyed = false;
    this._ro = null;
    this._lastInteraction = this._autoRotate ? -1e9 : nowMs();

    if (canvas.style) canvas.style.touchAction = 'none';

    this._initGL();

    this._bDown = (e) => this._pointerDown(e);
    this._bMove = (e) => this._pointerMove(e);
    this._bUp = (e) => this._pointerUp(e);
    this._bCancel = (e) => this._pointerCancel(e);
    this._bLeave = (e) => this._pointerLeave(e);
    this._bWheel = (e) => this._wheel(e);
    this._bDbl = (e) => {
      e.preventDefault();
      this.reset();
    };
    this._bLost = (e) => this._contextLost(e);
    this._bRestored = (e) => this._contextRestored(e);

    canvas.addEventListener('pointerdown', this._bDown, { passive: false });
    window.addEventListener('pointermove', this._bMove, { passive: false });
    window.addEventListener('pointerup', this._bUp);
    window.addEventListener('pointercancel', this._bCancel);
    canvas.addEventListener('pointerleave', this._bLeave);
    canvas.addEventListener('wheel', this._bWheel, { passive: false });
    canvas.addEventListener('dblclick', this._bDbl);
    canvas.addEventListener('webglcontextlost', this._bLost, false);
    canvas.addEventListener('webglcontextrestored', this._bRestored, false);

    if (typeof ResizeObserver !== 'undefined') {
      this._ro = new ResizeObserver(() => this.resize());
      this._ro.observe(canvas);
    }

    this.resize();
    this._requestFrame();
  }

  // ----- WebGL setup -------------------------------------------------------

  _initGL() {
    const attrs = {
      alpha: true,
      antialias: true,
      depth: true,
      premultipliedAlpha: true,
      preserveDrawingBuffer: false,
      powerPreference: 'high-performance',
    };
    const gl = this.canvas.getContext('webgl', attrs) ||
      this.canvas.getContext('experimental-webgl', attrs);
    if (!gl) throw new Error('PointCloud: WebGL is not available');
    this.gl = gl;

    const range = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE);
    this._maxPointSize = range && range[1] ? Math.max(16, range[1]) : 128;

    this._progPoints = this._program(POINT_VS, POINT_FS);
    this._progRings = this._program(RING_VS, RING_FS);
    this._locPoints = this._locations(this._progPoints, true);
    this._locRings = this._locations(this._progRings, false);
    this._uRingColor = gl.getUniformLocation(this._progRings, 'u_ringColor');

    this._posBuf = gl.createBuffer();
    this._colBuf = gl.createBuffer();
    this._sizeBuf = gl.createBuffer();
    this._ringPosBuf = gl.createBuffer();
    this._ringSizeBuf = gl.createBuffer();

    gl.disable(gl.CULL_FACE);
    gl.disable(gl.DEPTH_TEST);
    this._dirtyPos = this._count > 0;
    this._dirtyColor = this._count > 0;
    this._dirtySize = this._count > 0;
    this._dirtyRings = this._highlightIndices.length > 0;
  }

  _shader(type, source) {
    const gl = this.gl;
    const sh = gl.createShader(type);
    gl.shaderSource(sh, source);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error('PointCloud: shader compile failed\n' + log);
    }
    return sh;
  }

  _program(vsSource, fsSource) {
    const gl = this.gl;
    const vs = this._shader(gl.VERTEX_SHADER, vsSource);
    const fs = this._shader(gl.FRAGMENT_SHADER, fsSource);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error('PointCloud: program link failed\n' + log);
    }
    return prog;
  }

  _locations(prog, withColor) {
    const gl = this.gl;
    const loc = {
      aPos: gl.getAttribLocation(prog, 'a_position'),
      aSize: gl.getAttribLocation(prog, 'a_size'),
      aColor: withColor ? gl.getAttribLocation(prog, 'a_color') : -1,
    };
    const uniforms = [
      'u_viewProj', 'u_cameraPos', 'u_pointSize', 'u_dpr',
      'u_refDist', 'u_sizeScale', 'u_minSize', 'u_maxSize',
    ];
    for (const name of uniforms) loc[name] = gl.getUniformLocation(prog, name);
    return loc;
  }

  resize() {
    if (this._destroyed) return;
    const canvas = this.canvas;
    let w = canvas.clientWidth;
    let h = canvas.clientHeight;
    if ((!w || !h) && canvas.getBoundingClientRect) {
      const r = canvas.getBoundingClientRect();
      if (r && r.width && r.height) { w = r.width; h = r.height; }
    }
    if (!w || !h) { w = canvas.width || 1; h = canvas.height || 1; }
    const rawDpr = (typeof window !== 'undefined' && window.devicePixelRatio) || 1;
    const dpr = Math.min(rawDpr, 2);
    const pw = Math.max(1, Math.round(w * dpr));
    const ph = Math.max(1, Math.round(h * dpr));
    this._cssW = w;
    this._cssH = h;
    this._dpr = dpr;
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    this._needsDraw = true;
    this._requestFrame();
  }

  // ----- data --------------------------------------------------------------

  _ensureCount(n) {
    if (this._count === n) return;
    this._posTween = null;
    const oldPos = this._positions;
    const oldCol = this._colors;
    const oldSize = this._sizes;

    const pos = new Float32Array(n * 3);
    pos.set(oldPos.subarray(0, Math.min(oldPos.length, n * 3)));
    const col = new Uint8Array(n * 4);
    col.fill(255);
    col.set(oldCol.subarray(0, Math.min(oldCol.length, n * 4)));
    const sizes = new Float32Array(n);
    sizes.fill(1);
    sizes.set(oldSize.subarray(0, Math.min(oldSize.length, n)));

    this._positions = pos;
    this._colors = col;
    this._sizes = sizes;
    this._count = n;
    this._dirtyPos = true;
    this._dirtyColor = true;
    this._dirtySize = true;
    this._dirtyRings = true;
  }

  setPositions(positions, options) {
    if (this._destroyed) return this;
    if (!positions || typeof positions.length !== 'number') return this;
    const n = Math.floor(positions.length / 3);
    const src = positions instanceof Float32Array ? positions : Float32Array.from(positions);
    const animate = options && Number(options.animate) > 0 ? Number(options.animate) : 0;
    const first = this._count === 0 && n > 0;

    if (animate > 0 && this._count > 0 && this._count === n) {
      this._posTween = {
        from: new Float32Array(this._positions),
        to: new Float32Array(src.subarray(0, n * 3)),
        start: nowMs(),
        dur: animate,
      };
      this._needsDraw = true;
      this._requestFrame();
      return this;
    }

    this._posTween = null;
    this._ensureCount(n);
    if (n > 0) this._positions.set(src.subarray(0, n * 3));
    this._dirtyPos = true;
    this._dirtyRings = true;
    if (first) this._fitInstant();
    this._needsDraw = true;
    this._requestFrame();
    return this;
  }

  setColors(colors) {
    if (this._destroyed) return this;
    if (!colors || typeof colors.length !== 'number') return this;
    const n = Math.floor(colors.length / 4);
    this._ensureCount(n);
    const src = colors instanceof Uint8Array ? colors : Uint8Array.from(colors);
    if (n > 0) this._colors.set(src.subarray(0, n * 4));
    this._dirtyColor = true;
    this._dirtyRings = true;
    this._needsDraw = true;
    this._requestFrame();
    return this;
  }

  setSizes(sizes) {
    if (this._destroyed) return this;
    if (sizes == null) {
      this._sizes.fill(1);
    } else {
      const n = Math.floor(sizes.length);
      this._ensureCount(n);
      this._sizes.fill(1);
      const src = sizes instanceof Float32Array ? sizes : Float32Array.from(sizes);
      this._sizes.set(src.subarray(0, Math.min(n, this._count)));
    }
    this._dirtySize = true;
    this._dirtyRings = true;
    this._needsDraw = true;
    this._requestFrame();
    return this;
  }

  setHighlight(indices, rgba) {
    if (this._destroyed) return this;
    const list = [];
    if (indices) {
      const seen = new Set();
      for (let k = 0; k < indices.length; k++) {
        const i = Math.floor(indices[k]);
        if (i >= 0 && i < this._count && !seen.has(i)) {
          seen.add(i);
          list.push(i);
        }
      }
    }
    this._highlightIndices = list;
    if (rgba && rgba.length >= 3) {
      this._highlightColor[0] = (rgba[0] || 0) / 255;
      this._highlightColor[1] = (rgba[1] || 0) / 255;
      this._highlightColor[2] = (rgba[2] || 0) / 255;
      this._highlightColor[3] = (rgba[3] != null ? rgba[3] : 255) / 255;
    } else {
      this._highlightColor[0] = 1;
      this._highlightColor[1] = 1;
      this._highlightColor[2] = 1;
      this._highlightColor[3] = 1;
    }
    this._dirtyRings = true;
    this._needsDraw = true;
    this._requestFrame();
    return this;
  }

  // ----- camera ------------------------------------------------------------

  _fit() {
    const pos = this._positions;
    const col = this._colors;
    const n = this._count;
    let visible = 0;
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (let i = 0; i < n; i++) {
      if (col[i * 4 + 3] === 0) continue;
      cx += pos[i * 3];
      cy += pos[i * 3 + 1];
      cz += pos[i * 3 + 2];
      visible++;
    }
    if (visible === 0 && n > 0) {
      for (let i = 0; i < n; i++) {
        cx += pos[i * 3];
        cy += pos[i * 3 + 1];
        cz += pos[i * 3 + 2];
        visible++;
      }
    }
    if (visible === 0) return { target: [0, 0, 0], distance: 3, radius: 1 };

    cx /= visible;
    cy /= visible;
    cz /= visible;
    // Robust frame: centre on the middle of each axis's 1st-99th percentile range (long tails stay in view),
    // radius = the 99th percentile of distances from that centre.
    const useVisible = col.length >= n * 4;
    const xs = [], ys = [], zs = [];
    for (let i = 0; i < n; i++) {
      if (useVisible && col[i * 4 + 3] === 0) continue;
      xs.push(pos[i * 3]); ys.push(pos[i * 3 + 1]); zs.push(pos[i * 3 + 2]);
    }
    const mid = a => { if (!a.length) return 0; a.sort((p, q) => p - q); return (a[Math.floor(a.length * 0.01)] + a[Math.min(a.length - 1, Math.floor(a.length * 0.99))]) / 2; };
    if (xs.length) { cx = mid(xs); cy = mid(ys); cz = mid(zs); }
    const ds = [];
    for (let i = 0; i < n; i++) {
      if (useVisible && col[i * 4 + 3] === 0) continue;
      const dx = pos[i * 3] - cx;
      const dy = pos[i * 3 + 1] - cy;
      const dz = pos[i * 3 + 2] - cz;
      ds.push(dx * dx + dy * dy + dz * dz);
    }
    ds.sort((p, q) => p - q);
    const r2 = ds.length ? ds[Math.min(ds.length - 1, Math.floor(ds.length * 0.99))] : 0;
    let radius = Math.sqrt(r2);
    if (!isFinite(radius) || radius < 1e-4) radius = 1e-4;

    const aspect = this._cssW > 0 && this._cssH > 0 ? this._cssW / this._cssH : 1;
    const halfV = FOV / 2;
    const halfH = Math.atan(Math.tan(halfV) * aspect);
    const half = Math.min(halfV, halfH);
    const distance = (radius / Math.sin(half)) * (aspect < 1 ? 1.22 : 1.02);

    return { target: [cx, cy, cz], distance, radius };
  }

  _fitInstant() {
    const fit = this._fit();
    this._target = fit.target;
    this._distance = fit.distance;
    this._baseDistance = fit.distance;
    this._refDistance = fit.distance;
    this._minDistance = Math.max(fit.distance * 0.05, 0.01);
    this._maxDistance = fit.distance * 20;
    this._yaw = DEFAULT_YAW;
    this._pitch = DEFAULT_PITCH;
    this._camTween = null;
    this._needsDraw = true;
  }

  reset(options) {
    if (this._destroyed) return this;
    const ms = options && options.ms != null ? Math.max(0, options.ms) : 600;
    const fit = this._fit();
    this._baseDistance = fit.distance;
    this._refDistance = fit.distance;
    this._minDistance = Math.max(fit.distance * 0.05, 0.01);
    this._maxDistance = fit.distance * 20;
    this._startCameraTween(fit.target, fit.distance, DEFAULT_YAW, DEFAULT_PITCH, ms);
    return this;
  }

  focus(index, options) {
    if (this._destroyed) return this;
    const i = Math.floor(index);
    if (!(i >= 0 && i < this._count)) return this;
    const opts = options || {};
    const ms = opts.ms != null ? Math.max(0, opts.ms) : 800;
    const zoom = opts.zoom != null && opts.zoom > 0 ? opts.zoom : 2.5;
    const p = this._positions;
    const target = [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]];
    const distance = clamp(this._distance / zoom, this._minDistance, this._maxDistance);
    this._startCameraTween(target, distance, this._yaw, this._pitch, ms);
    return this;
  }

  _startCameraTween(target, distance, yaw, pitch, ms) {
    this._vyaw = 0;
    this._vpitch = 0;
    this._lastInteraction = nowMs();
    this._cancelWake();

    if (ms <= 0) {
      this._camTween = null;
      this._target = [target[0], target[1], target[2]];
      this._distance = distance;
      this._yaw = yaw;
      this._pitch = pitch;
      this._needsDraw = true;
      this._requestFrame();
      return;
    }

    let dyaw = yaw - this._yaw;
    dyaw = (((dyaw + Math.PI) % TAU) + TAU) % TAU - Math.PI;
    this._camTween = {
      from: {
        tx: this._target[0],
        ty: this._target[1],
        tz: this._target[2],
        distance: this._distance,
        yaw: this._yaw,
        pitch: this._pitch,
      },
      to: {
        tx: target[0],
        ty: target[1],
        tz: target[2],
        distance,
        yaw: this._yaw + dyaw,
        pitch,
      },
      start: nowMs(),
      dur: ms,
    };
    this._needsDraw = true;
    this._requestFrame();
  }

  _stepCamera(now) {
    const tw = this._camTween;
    if (!tw) return false;
    const t = clamp((now - tw.start) / tw.dur, 0, 1);
    const e = t * t * (3 - 2 * t);
    this._target[0] = tw.from.tx + (tw.to.tx - tw.from.tx) * e;
    this._target[1] = tw.from.ty + (tw.to.ty - tw.from.ty) * e;
    this._target[2] = tw.from.tz + (tw.to.tz - tw.from.tz) * e;
    this._distance = tw.from.distance + (tw.to.distance - tw.from.distance) * e;
    this._yaw = tw.from.yaw + (tw.to.yaw - tw.from.yaw) * e;
    this._pitch = tw.from.pitch + (tw.to.pitch - tw.from.pitch) * e;
    if (t >= 1) this._camTween = null;
    return true;
  }

  setAutoRotate(on) {
    if (this._destroyed) return this;
    this._autoRotate = !!on;
    if (this._autoRotate) {
      const idle = nowMs() - this._lastInteraction;
      if (idle >= AUTO_DELAY) {
        this._needsDraw = true;
        this._requestFrame();
      } else {
        this._scheduleWake(AUTO_DELAY - idle);
      }
    } else {
      this._cancelWake();
    }
    return this;
  }

  onPick(fn) {
    this._onPick = typeof fn === 'function' ? fn : null;
    return this;
  }

  onHover(fn) {
    this._onHover = typeof fn === 'function' ? fn : null;
    return this;
  }

  onFrame(fn) {
    this._onFrame = typeof fn === 'function' ? fn : null;
    return this;
  }

  // ----- matrices, uploads -------------------------------------------------

  _updateMatrices() {
    const aspect = this._cssW > 0 && this._cssH > 0 ? this._cssW / this._cssH : 1;
    const near = Math.max(0.001, this._distance * 0.02);
    const far = Math.max(near * 10, this._distance * 50 + this._baseDistance * 10 + 1);
    const cp = Math.cos(this._pitch);
    const sp = Math.sin(this._pitch);
    const cy = Math.cos(this._yaw);
    const sy = Math.sin(this._yaw);
    const t = this._target;

    const ex = t[0] + this._distance * cp * sy;
    const ey = t[1] + this._distance * sp;
    const ez = t[2] + this._distance * cp * cy;
    this._eye[0] = ex;
    this._eye[1] = ey;
    this._eye[2] = ez;
    this._cameraPos[0] = ex;
    this._cameraPos[1] = ey;
    this._cameraPos[2] = ez;

    mat4Perspective(this._proj, FOV, aspect, near, far);
    mat4LookAt(this._view, this._eye, t, [0, 1, 0]);
    mat4Multiply(this._viewProj, this._proj, this._view);
  }

  _uploadPending() {
    const gl = this.gl;
    if (this._dirtyPos) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this._posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this._positions, gl.DYNAMIC_DRAW);
      this._dirtyPos = false;
      this._dirtyRings = true;
    }
    if (this._dirtyColor) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this._colBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this._colors, gl.STATIC_DRAW);
      this._dirtyColor = false;
    }
    if (this._dirtySize) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this._sizeBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this._sizes, gl.DYNAMIC_DRAW);
      this._dirtySize = false;
      this._dirtyRings = true;
    }
    if (this._dirtyRings) this._buildRings();
  }

  _buildRings() {
    const gl = this.gl;
    const indices = this._highlightIndices;
    this._dirtyRings = false;
    if (!indices.length) {
      this._ringCount = 0;
      return;
    }
    const pos = this._positions;
    const col = this._colors;
    const sizes = this._sizes;
    const rp = new Float32Array(indices.length * 3);
    const rs = new Float32Array(indices.length);
    let k = 0;
    for (let m = 0; m < indices.length; m++) {
      const i = indices[m];
      if (i < 0 || i >= this._count) continue;
      if (col[i * 4 + 3] === 0) continue;
      rp[k * 3] = pos[i * 3];
      rp[k * 3 + 1] = pos[i * 3 + 1];
      rp[k * 3 + 2] = pos[i * 3 + 2];
      rs[k] = sizes[i];
      k++;
    }
    this._ringPos = rp;
    this._ringSize = rs;
    this._ringCount = k;
    if (k > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this._ringPosBuf);
      gl.bufferData(gl.ARRAY_BUFFER, rp, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this._ringSizeBuf);
      gl.bufferData(gl.ARRAY_BUFFER, rs, gl.DYNAMIC_DRAW);
    }
  }

  _setCameraUniforms(loc) {
    const gl = this.gl;
    gl.uniformMatrix4fv(loc.u_viewProj, false, this._viewProj);
    gl.uniform3fv(loc.u_cameraPos, this._cameraPos);
    gl.uniform1f(loc.u_pointSize, this._pointSize);
    gl.uniform1f(loc.u_dpr, this._dpr);
    gl.uniform1f(loc.u_refDist, Math.max(this._refDistance, 0.001));
    gl.uniform1f(loc.u_maxSize, this._maxPointSize);
  }

  // ----- rendering ----------------------------------------------------------

  _render() {
    const gl = this.gl;
    if (!gl) return;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.depthMask(true);
    gl.disable(gl.DEPTH_TEST);

    const bg = this._background;
    gl.clearColor(bg[0], bg[1], bg[2], bg[3]);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    this._updateMatrices();
    this._uploadPending();

    if (this._count > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.depthMask(false);

      const lp = this._locPoints;
      gl.useProgram(this._progPoints);
      this._setCameraUniforms(lp);
      gl.uniform1f(lp.u_sizeScale, 1);
      gl.uniform1f(lp.u_minSize, 1);
      gl.bindBuffer(gl.ARRAY_BUFFER, this._posBuf);
      gl.enableVertexAttribArray(lp.aPos);
      gl.vertexAttribPointer(lp.aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this._colBuf);
      gl.enableVertexAttribArray(lp.aColor);
      gl.vertexAttribPointer(lp.aColor, 4, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this._sizeBuf);
      gl.enableVertexAttribArray(lp.aSize);
      gl.vertexAttribPointer(lp.aSize, 1, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.POINTS, 0, this._count);

      if (this._ringCount > 0) {
        const lr = this._locRings;
        gl.useProgram(this._progRings);
        this._setCameraUniforms(lr);
        gl.uniform1f(lr.u_sizeScale, 2.6);
        gl.uniform1f(lr.u_minSize, 9);
        gl.uniform4fv(this._uRingColor, this._highlightColor);
        gl.disable(gl.DEPTH_TEST);
        gl.bindBuffer(gl.ARRAY_BUFFER, this._ringPosBuf);
        gl.enableVertexAttribArray(lr.aPos);
        gl.vertexAttribPointer(lr.aPos, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, this._ringSizeBuf);
        gl.enableVertexAttribArray(lr.aSize);
        gl.vertexAttribPointer(lr.aSize, 1, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.POINTS, 0, this._ringCount);
      }
    }

    gl.depthMask(true);
    this._needsDraw = false;
    if (this._onFrame) this._onFrame();
  }

  // ----- loop ---------------------------------------------------------------

  _requestFrame() {
    if (this._destroyed || this._lost) return;
    if (this._raf) return;
    this._raf = requestAnimationFrame((ts) => this._frame(ts));
  }

  _cancelWake() {
    if (this._wakeTimer) {
      clearTimeout(this._wakeTimer);
      this._wakeTimer = 0;
    }
  }

  _scheduleWake(ms) {
    if (!this._autoRotate || this._destroyed || this._lost) return;
    if (this._wakeTimer) return;
    const wait = Math.max(0, ms) + 20;
    this._wakeTimer = setTimeout(() => {
      this._wakeTimer = 0;
      if (this._autoRotate && !this._destroyed && !this._lost) this._requestFrame();
    }, wait);
  }

  _frame(ts) {
    this._raf = 0;
    if (this._destroyed || this._lost) return;
    const now = typeof ts === 'number' ? ts : nowMs();
    let dt = this._lastFrame ? (now - this._lastFrame) / 1000 : 1 / 60;
    this._lastFrame = now;
    if (!isFinite(dt)) dt = 1 / 60;
    dt = clamp(dt, 0.001, 0.1);
    let animating = false;

    if (this._posTween) {
      const tw = this._posTween;
      const t = clamp((now - tw.start) / tw.dur, 0, 1);
      const e = t * t * (3 - 2 * t);
      const from = tw.from;
      const to = tw.to;
      const pos = this._positions;
      for (let i = 0; i < pos.length; i++) pos[i] = from[i] + (to[i] - from[i]) * e;
      if (t >= 1) {
        pos.set(to);
        this._posTween = null;
      }
      this._dirtyPos = true;
      this._dirtyRings = true;
      animating = true;
    }

    if (this._stepCamera(now)) animating = true;

    if (!this._dragging && !this._camTween) {
      const speed = Math.abs(this._vyaw) + Math.abs(this._vpitch);
      if (speed > 0.002) {
        this._yaw += this._vyaw * dt;
        this._pitch = clamp(this._pitch + this._vpitch * dt, -MAX_PITCH, MAX_PITCH);
        const decay = Math.exp(-dt * 4);
        this._vyaw *= decay;
        this._vpitch *= decay;
        if (Math.abs(this._vyaw) + Math.abs(this._vpitch) < 0.002) {
          this._vyaw = 0;
          this._vpitch = 0;
        }
        animating = true;
      }
    }

    if (this._autoRotate && !this._interacting && !this._camTween) {
      const idle = now - this._lastInteraction;
      if (idle >= AUTO_DELAY) {
        this._yaw += AUTO_SPEED * dt;
        animating = true;
      } else {
        this._scheduleWake(AUTO_DELAY - idle);
      }
    }

    if (animating || this._needsDraw) this._render();
    if (animating) this._requestFrame();
  }

  // ----- pointer input -------------------------------------------------------

  _pointerDown(e) {
    if (this._destroyed || this._lost) return;
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    const now = nowMs();
    this._pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, t: now });
    try { this.canvas.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
    this._vyaw = 0;
    this._vpitch = 0;
    this._interacting = true;
    this._dragging = true;
    this._lastInteraction = now;
    this._cancelWake();

    if (this._pointers.size === 1) {
      this._dragStartX = e.clientX;
      this._dragStartY = e.clientY;
      this._dragStartTime = now;
      this._dragMoved = 0;
      this._pinch = null;
    } else if (this._pointers.size === 2) {
      this._initPinch();
      this._dragMoved = CLICK_SLOP + 1;
    }
    if (e.pointerType !== 'mouse') e.preventDefault();
  }

  _pointerMove(e) {
    if (this._destroyed) return;
    if (e.pointerType === 'mouse') this._queueHover(e);
    const p = this._pointers.get(e.pointerId);
    if (!p) return;
    const now = nowMs();
    const dx = e.clientX - p.x;
    const dy = e.clientY - p.y;
    const dt = clamp((now - (p.t || now - 16)) / 1000, 0.001, 0.1);
    p.x = e.clientX;
    p.y = e.clientY;
    p.t = now;

    if (this._pointers.size >= 2) {
      const st = this._pinchState();
      if (!st) return;
      if (!this._pinch) {
        this._initPinch();
      } else {
        const prev = this._pinch;
        if (prev.dist > 0 && st.dist > 0) {
          this._distance = clamp(
            this._distance * (prev.dist / st.dist),
            this._minDistance,
            this._maxDistance
          );
        }
        const wpp = (2 * this._distance * Math.tan(FOV / 2)) / Math.max(this._cssH, 1);
        const mdx = st.x - prev.x;
        const mdy = st.y - prev.y;
        const right = this._cameraRight();
        const up = this._cameraUp();
        this._target[0] += (-right[0] * mdx + up[0] * mdy) * wpp;
        this._target[1] += (-right[1] * mdx + up[1] * mdy) * wpp;
        this._target[2] += (-right[2] * mdx + up[2] * mdy) * wpp;
        prev.dist = st.dist;
        prev.x = st.x;
        prev.y = st.y;
      }
      this._dragMoved += Math.abs(dx) + Math.abs(dy);
      this._lastInteraction = now;
      this._needsDraw = true;
      this._requestFrame();
      e.preventDefault();
      return;
    }

    const yawDelta = -dx * ORBIT_SPEED;
    const pitchDelta = dy * ORBIT_SPEED;
    this._yaw += yawDelta;
    this._pitch = clamp(this._pitch + pitchDelta, -MAX_PITCH, MAX_PITCH);
    this._vyaw = clamp(this._vyaw * 0.6 + (yawDelta / dt) * 0.4, -4, 4);
    this._vpitch = clamp(this._vpitch * 0.6 + (pitchDelta / dt) * 0.4, -4, 4);
    this._dragMoved += Math.abs(dx) + Math.abs(dy);
    this._lastInteraction = now;
    this._needsDraw = true;
    this._requestFrame();
    e.preventDefault();
  }

  _pinchState() {
    const it = this._pointers.values();
    const a = it.next();
    const b = it.next();
    if (a.done || b.done) return null;
    const p = a.value;
    const q = b.value;
    return {
      dist: Math.hypot(p.x - q.x, p.y - q.y),
      x: (p.x + q.x) / 2,
      y: (p.y + q.y) / 2,
    };
  }

  _initPinch() {
    const st = this._pinchState();
    this._pinch = st ? { dist: st.dist, x: st.x, y: st.y } : null;
  }

  _cameraRight() {
    return [Math.cos(this._yaw), 0, -Math.sin(this._yaw)];
  }

  _cameraUp() {
    const sp = Math.sin(this._pitch);
    const cp = Math.cos(this._pitch);
    return [-sp * Math.sin(this._yaw), cp, -sp * Math.cos(this._yaw)];
  }

  _queueHover(e) {
    if (this._destroyed || this._lost) return;
    const rect = this.canvas.getBoundingClientRect();
    this._hoverX = e.clientX - rect.left;
    this._hoverY = e.clientY - rect.top;
    if (this._hoverRaf) return;
    this._hoverRaf = requestAnimationFrame(() => {
      this._hoverRaf = 0;
      if (this._destroyed || this._lost) return;
      if (this._onHover) this._onHover(this._pickAt(this._hoverX, this._hoverY));
    });
  }

  _pointerUp(e) {
    if (this._destroyed) return;
    const p = this._pointers.get(e.pointerId);
    if (!p) return;
    const now = nowMs();
    this._pointers.delete(e.pointerId);
    try { this.canvas.releasePointerCapture(e.pointerId); } catch (err) { /* ignore */ }
    if (this._pointers.size >= 2) this._pinch = null;

    if (this._pointers.size === 1) {
      this._pinch = null;
      this._vyaw = 0;
      this._vpitch = 0;
      this._dragMoved = Math.max(this._dragMoved, CLICK_SLOP + 1);
      const rest = this._pointers.values().next().value;
      if (rest) rest.t = now;
      return;
    }
    if (this._pointers.size > 1) return;

    this._interacting = false;
    this._dragging = false;
    this._lastInteraction = now;

    const wasClick = this._dragMoved < CLICK_SLOP &&
      now - this._dragStartTime < 700 &&
      Math.abs(e.clientX - this._dragStartX) < CLICK_SLOP &&
      Math.abs(e.clientY - this._dragStartY) < CLICK_SLOP;

    let doubleTap = false;
    if (wasClick && (e.pointerType === 'touch' || e.pointerType === 'pen')) {
      const lt = this._lastTap;
      if (lt && now - lt.t < DOUBLE_TAP_MS &&
          Math.hypot(e.clientX - lt.x, e.clientY - lt.y) < DOUBLE_TAP_PX) {
        doubleTap = true;
        this._lastTap = null;
      } else {
        this._lastTap = { t: now, x: e.clientX, y: e.clientY };
      }
    } else if (!wasClick) {
      this._lastTap = null;
    }

    if (doubleTap) {
      this._vyaw = 0;
      this._vpitch = 0;
      this.reset();
    } else if (wasClick) {
      this._vyaw = 0;
      this._vpitch = 0;
      const rect = this.canvas.getBoundingClientRect();
      const idx = this._pickAt(e.clientX - rect.left, e.clientY - rect.top);
      if (this._onPick) this._onPick(idx);
    } else if (Math.abs(this._vyaw) + Math.abs(this._vpitch) > 0.01) {
      this._requestFrame();
    }

    if (this._autoRotate) this._scheduleWake(AUTO_DELAY);
  }

  _pointerCancel(e) {
    if (this._destroyed) return;
    const p = this._pointers.get(e.pointerId);
    if (!p) return;
    this._pointers.delete(e.pointerId);
    try { this.canvas.releasePointerCapture(e.pointerId); } catch (err) { /* ignore */ }
    if (this._pointers.size === 0) {
      this._interacting = false;
      this._dragging = false;
      this._pinch = null;
      this._vyaw = 0;
      this._vpitch = 0;
      this._lastInteraction = nowMs();
      if (this._autoRotate) this._scheduleWake(AUTO_DELAY);
    } else if (this._pointers.size === 1) {
      this._pinch = null;
      const rest = this._pointers.values().next().value;
      if (rest) rest.t = nowMs();
    }
  }

  _pointerLeave(e) {
    if (this._destroyed || e.pointerType !== 'mouse') return;
    if (this._pointers.size > 0) return;
    if (this._hoverRaf) {
      cancelAnimationFrame(this._hoverRaf);
      this._hoverRaf = 0;
    }
    if (this._onHover) this._onHover(null);
  }

  _wheel(e) {
    if (this._destroyed || this._lost) return;
    e.preventDefault();
    let dy = e.deltaY;
    if (e.deltaMode === 1) dy *= 16;
    else if (e.deltaMode === 2) dy *= Math.max(this._cssH, 1) / 2;
    const factor = Math.exp(clamp(dy, -2000, 2000) * 0.0012);
    this._distance = clamp(this._distance * factor, this._minDistance, this._maxDistance);
    this._lastInteraction = nowMs();
    this._needsDraw = true;
    this._requestFrame();
    if (this._autoRotate) this._scheduleWake(AUTO_DELAY);
  }

  // ----- context loss --------------------------------------------------------

  _contextLost(e) {
    if (e && e.preventDefault) e.preventDefault();
    this._lost = true;
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = 0;
    if (this._hoverRaf) cancelAnimationFrame(this._hoverRaf);
    this._hoverRaf = 0;
    this._cancelWake();
  }

  _contextRestored(e) {
    if (e && e.preventDefault) e.preventDefault();
    if (this._destroyed) return;
    this._lost = false;
    try {
      this._initGL();
    } catch (err) {
      this._lost = true;
      return;
    }
    this.resize();
    this._needsDraw = true;
    this._requestFrame();
  }

  // ----- picking / projection ------------------------------------------------

  project(index) {
    const i = Math.floor(index);
    if (!(i >= 0 && i < this._count)) {
      return { x: 0, y: 0, depth: Infinity, visible: false };
    }
    this._updateMatrices();
    const m = this._viewProj;
    const p = this._positions;
    const px = p[i * 3];
    const py = p[i * 3 + 1];
    const pz = p[i * 3 + 2];
    const cw = m[3] * px + m[7] * py + m[11] * pz + m[15];
    let x = 0;
    let y = 0;
    let visible = false;
    if (cw > 0) {
      const cx = m[0] * px + m[4] * py + m[8] * pz + m[12];
      const cy = m[1] * px + m[5] * py + m[9] * pz + m[13];
      const cz = m[2] * px + m[6] * py + m[10] * pz + m[14];
      const nx = cx / cw;
      const ny = cy / cw;
      const nz = cz / cw;
      x = (nx * 0.5 + 0.5) * this._cssW;
      y = (0.5 - ny * 0.5) * this._cssH;
      visible = this._colors[i * 4 + 3] > 0 && nz > -1 && nz < 1 &&
        x >= 0 && x <= this._cssW && y >= 0 && y <= this._cssH;
    }
    return { x, y, depth: cw, visible };
  }

  _pickAt(px, py) {
    if (this._count === 0) return null;
    this._updateMatrices();
    const m = this._viewProj;
    const pos = this._positions;
    const col = this._colors;
    const maxD2 = PICK_RADIUS * PICK_RADIUS;
    let best = -1;
    let bestDepth = Infinity;
    for (let i = 0; i < this._count; i++) {
      if (col[i * 4 + 3] === 0) continue;
      const w = this._cssW;
      const h = this._cssH;
      const x = pos[i * 3];
      const y = pos[i * 3 + 1];
      const z = pos[i * 3 + 2];
      const cw = m[3] * x + m[7] * y + m[11] * z + m[15];
      if (cw <= 0) continue;
      const cx = m[0] * x + m[4] * y + m[8] * z + m[12];
      const cy = m[1] * x + m[5] * y + m[9] * z + m[13];
      const cz = m[2] * x + m[6] * y + m[10] * z + m[14];
      const nx = cx / cw;
      const ny = cy / cw;
      const nz = cz / cw;
      if (nz <= -1 || nz >= 1) continue;
      const sx = (nx * 0.5 + 0.5) * w;
      const sy = (0.5 - ny * 0.5) * h;
      const ddx = sx - px;
      const ddy = sy - py;
      if (ddx * ddx + ddy * ddy > maxD2) continue;
      if (cw < bestDepth) {
        bestDepth = cw;
        best = i;
      }
    }
    return best >= 0 ? best : null;
  }

  // ----- teardown --------------------------------------------------------------

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this._cancelWake();
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = 0;
    if (this._hoverRaf) cancelAnimationFrame(this._hoverRaf);
    this._hoverRaf = 0;
    if (this._ro) {
      this._ro.disconnect();
      this._ro = null;
    }

    const c = this.canvas;
    c.removeEventListener('pointerdown', this._bDown);
    window.removeEventListener('pointermove', this._bMove);
    window.removeEventListener('pointerup', this._bUp);
    window.removeEventListener('pointercancel', this._bCancel);
    c.removeEventListener('pointerleave', this._bLeave);
    c.removeEventListener('wheel', this._bWheel);
    c.removeEventListener('dblclick', this._bDbl);
    c.removeEventListener('webglcontextlost', this._bLost);
    c.removeEventListener('webglcontextrestored', this._bRestored);

    const gl = this.gl;
    if (gl) {
      const buffers = [this._posBuf, this._colBuf, this._sizeBuf, this._ringPosBuf, this._ringSizeBuf];
      for (let i = 0; i < buffers.length; i++) {
        if (buffers[i]) gl.deleteBuffer(buffers[i]);
      }
      if (this._progPoints) gl.deleteProgram(this._progPoints);
      if (this._progRings) gl.deleteProgram(this._progRings);
    }
    this.gl = null;
    this._pointers.clear();
    this._onPick = null;
    this._onHover = null;
    this._onFrame = null;
    this._posTween = null;
    this._camTween = null;
  }
}

