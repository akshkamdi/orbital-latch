import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { SMAAPass } from "three/addons/postprocessing/SMAAPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";

const el = (id) => document.getElementById(id);
const statusBadge = el("status-badge");
const statusDot = el("status-dot");
const statusText = el("status-text");
const loadingOverlay = el("loadingOverlay");
const loadingText = el("loadingText");

const orientSelect = el("orientSelect");
const inputDistance = el("input-distance");
const inputTumble = el("input-tumble");
const inputGlare = el("input-glare");
const j2Check = el("j2Check");
const dofCheck = el("dofCheck");
const pilCheck = el("pilCheck");
const scrubber = el("scrubber");
const speedSelect = el("speedSelect");
const playBtn = el("playBtn");
const coasHud = el("coasHud");

let selectedLaw = "lqr";
let selectedNavMode = "mekf15";
let outlierPct = 2;
let targetAccelMm = 0.0;

const LAW_NOTES = {
  lqr: "LQR balances fuel savings with a smooth trajectory.",
  glideslope: "Glide-Slope slows down linearly as Crew Dragon nears the port.",
  smc: "Sliding Mode holds course aggressively against target drift.",
};

const NAV_NOTES = {
  mekf15: "15-state IMU strapdown MEKF with gyro/accel bias & GPS/LIDAR/VBS handover.",
  ekf9: "9-state legacy EKF with 20 Hz relative LIDAR updates.",
};

const PRESETS = {
  safe: { law: "lqr", orient: "diagonal", dist: 80, tumble: 0.5, glare: 5, outlier: 2, accel: 0.0, j2: false },
  spinning: { law: "glideslope", orient: "behind", dist: 75, tumble: 1.4, glare: 5, outlier: 2, accel: 0.0, j2: false },
  glare: { law: "lqr", orient: "diagonal", dist: 80, tumble: 0.5, glare: 20, outlier: 8, accel: 0.0, j2: false },
  drifting: { law: "smc", orient: "above", dist: 70, tumble: 0.5, glare: 5, outlier: 2, accel: 1.0, j2: true },
};

function syncLabels() {
  el("val-distance").textContent = `${inputDistance.value} m`;
  el("val-tumble").textContent = `${Number(inputTumble.value).toFixed(1)} deg/s`;
  el("val-glare").textContent = `${inputGlare.value}%`;
}

document.querySelectorAll(".seg-btn").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.remove("bg-light-surface-container-lowest", "text-light-primary", "shadow-sm");
      b.classList.add("text-light-on-surface-variant");
    });
    btn.classList.add("bg-light-surface-container-lowest", "text-light-primary", "shadow-sm");
    btn.classList.remove("text-light-on-surface-variant");
    selectedLaw = btn.dataset.law;
    el("lawNote").textContent = LAW_NOTES[selectedLaw];
  };
});

document.querySelectorAll(".nav-seg-btn").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll(".nav-seg-btn").forEach((b) => {
      b.classList.remove("bg-light-surface-container-lowest", "text-light-primary", "shadow-sm");
      b.classList.add("text-light-on-surface-variant");
    });
    btn.classList.add("bg-light-surface-container-lowest", "text-light-primary", "shadow-sm");
    btn.classList.remove("text-light-on-surface-variant");
    selectedNavMode = btn.dataset.nav;
    el("navNote").textContent = NAV_NOTES[selectedNavMode] || "";
  };
});

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll(".preset-btn").forEach((b) => {
      b.classList.remove("bg-light-surface-container-lowest", "text-light-primary");
      b.classList.add("text-light-on-surface-variant");
    });
    btn.classList.add("bg-light-surface-container-lowest", "text-light-primary");
    btn.classList.remove("text-light-on-surface-variant");

    const p = PRESETS[btn.dataset.preset];
    selectedLaw = p.law;
    document.querySelectorAll(".seg-btn").forEach((b) => {
      const active = b.dataset.law === p.law;
      b.classList.toggle("bg-light-surface-container-lowest", active);
      b.classList.toggle("text-light-primary", active);
      b.classList.toggle("shadow-sm", active);
      b.classList.toggle("text-light-on-surface-variant", !active);
    });
    el("lawNote").textContent = LAW_NOTES[p.law];
    orientSelect.value = p.orient;
    inputDistance.value = p.dist;
    inputTumble.value = p.tumble;
    inputGlare.value = p.glare;
    outlierPct = p.outlier;
    targetAccelMm = p.accel;
    j2Check.checked = p.j2;
    syncLabels();
    runSingle();
  };
});

[inputDistance, inputTumble, inputGlare].forEach((s) => (s.oninput = syncLabels));
syncLabels();

// === 1. PROCEDURAL 2048x1024 EARTH & PBR SPACECRAFT TEXTURES ===
function hash2(x, y) {
  let n = (Math.imul(x, 374761393) + Math.imul(y, 668265263)) | 0;
  n = Math.imul(n ^ (n >>> 13), 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}
function noise2(x, y) {
  const ix = Math.floor(x), iy = Math.floor(y);
  const fx = x - ix, fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy);
  const a = hash2(ix, iy), b = hash2(ix + 1, iy);
  const c = hash2(ix, iy + 1), d = hash2(ix + 1, iy + 1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}
function fbm(x, y, octaves = 4) {
  let v = 0, amp = 0.5;
  for (let i = 0; i < octaves; i++) {
    v += amp * noise2(x, y);
    x *= 2.03; y *= 2.03; amp *= 0.5;
  }
  return v;
}

function makeEarthTextures() {
  const W = 2048, H = 1024;
  const cColor = document.createElement("canvas"); cColor.width = W; cColor.height = H;
  const cRough = document.createElement("canvas"); cRough.width = W; cRough.height = H;
  const cMetal = document.createElement("canvas"); cMetal.width = W; cMetal.height = H;
  const cBump = document.createElement("canvas"); cBump.width = W; cBump.height = H;
  const cCloud = document.createElement("canvas"); cCloud.width = W; cCloud.height = H;
  const cNight = document.createElement("canvas"); cNight.width = W; cNight.height = H;

  const ctxC = cColor.getContext("2d");
  const ctxR = cRough.getContext("2d");
  const ctxM = cMetal.getContext("2d");
  const ctxB = cBump.getContext("2d");
  const ctxCl = cCloud.getContext("2d");
  const ctxN = cNight.getContext("2d");

  const imgC = ctxC.createImageData(W, H);
  const imgR = ctxR.createImageData(W, H);
  const imgM = ctxM.createImageData(W, H);
  const imgB = ctxB.createImageData(W, H);
  const imgCl = ctxCl.createImageData(W, H);
  const imgN = ctxN.createImageData(W, H);

  for (let y = 0; y < H; y++) {
    const lat = (y / H) * Math.PI;
    const polar = Math.abs(Math.cos(lat));
    for (let x = 0; x < W; x++) {
      const idx = (y * W + x) * 4;
      const nx = (x / W) * 8.0, ny = (y / H) * 4.0;
      const h = fbm(nx + 1.3, ny + 0.7, 4);
      const detail = fbm(nx * 3.8 + 2.1, ny * 3.8 + 5.2, 3);
      const cl = fbm(nx * 2.5 + 7.2 + Math.sin(ny * 2.2) * 0.4, ny * 2.5 + 3.1, 4);

      let r, g, b, rough, metal, bump;
      if (polar > 0.87 + (h - 0.5) * 0.14) {
        r = 232; g = 242; b = 252; rough = 190; metal = 10; bump = 160;
      } else if (h > 0.495) {
        const elev = (h - 0.495) / 0.505;
        const arid = fbm(nx * 2.0 + 4.1, ny * 2.0 + 1.1, 3);
        if (elev > 0.48) {
          r = 225; g = 230; b = 236; bump = Math.min(255, Math.round(170 + elev * 85));
        } else if (arid > 0.52) {
          r = Math.round(188 + detail * 30);
          g = Math.round(145 + detail * 24);
          b = Math.round(88 + detail * 18);
          bump = Math.round(135 + elev * 75);
        } else {
          r = Math.round(28 + detail * 26);
          g = Math.round(108 + detail * 42);
          b = Math.round(48 + detail * 20);
          bump = Math.round(132 + elev * 75);
        }
        rough = 228; metal = 0;
      } else if (h > 0.46) {
        const t = (h - 0.46) / 0.035;
        r = Math.round(10 + t * 24);
        g = Math.round(92 + t * 62);
        b = Math.round(148 + t * 44);
        rough = 62; metal = 36; bump = 120;
      } else {
        const depth = Math.max(0, (0.46 - h) * 3.4);
        r = Math.round(6 + (1 - depth) * 12);
        g = Math.round(34 + (1 - depth) * 44);
        b = Math.round(96 + (1 - depth) * 52);
        rough = 42; metal = 50; bump = 115;
      }

      imgC.data[idx] = r; imgC.data[idx + 1] = g; imgC.data[idx + 2] = b; imgC.data[idx + 3] = 255;
      imgR.data[idx] = rough; imgR.data[idx + 1] = rough; imgR.data[idx + 2] = rough; imgR.data[idx + 3] = 255;
      imgM.data[idx] = metal; imgM.data[idx + 1] = metal; imgM.data[idx + 2] = metal; imgM.data[idx + 3] = 255;
      imgB.data[idx] = bump; imgB.data[idx + 1] = bump; imgB.data[idx + 2] = bump; imgB.data[idx + 3] = 255;

      const cAlpha = cl > 0.505 ? Math.min(235, Math.round((cl - 0.505) * 680)) : 0;
      imgCl.data[idx] = 248; imgCl.data[idx + 1] = 251; imgCl.data[idx + 2] = 255; imgCl.data[idx + 3] = cAlpha;

      // Night-side city lights on habitable coastal/lowland continents
      const cityNoise = h > 0.495 && h < 0.68 && polar < 0.78 ? hash2(x * 3, y * 3) : 0;
      const cityGlow = cityNoise > 0.965 ? Math.round((cityNoise - 0.965) * 7000) : 0;
      imgN.data[idx] = Math.min(255, cityGlow);
      imgN.data[idx + 1] = Math.min(255, Math.round(cityGlow * 0.72));
      imgN.data[idx + 2] = Math.min(255, Math.round(cityGlow * 0.32));
      imgN.data[idx + 3] = 255;
    }
  }
  ctxC.putImageData(imgC, 0, 0);
  ctxR.putImageData(imgR, 0, 0);
  ctxM.putImageData(imgM, 0, 0);
  ctxB.putImageData(imgB, 0, 0);
  ctxCl.putImageData(imgCl, 0, 0);
  ctxN.putImageData(imgN, 0, 0);

  const map = new THREE.CanvasTexture(cColor); map.wrapS = THREE.RepeatWrapping; map.colorSpace = THREE.SRGBColorSpace;
  const roughnessMap = new THREE.CanvasTexture(cRough); roughnessMap.wrapS = THREE.RepeatWrapping;
  const metalnessMap = new THREE.CanvasTexture(cMetal); metalnessMap.wrapS = THREE.RepeatWrapping;
  const bumpMap = new THREE.CanvasTexture(cBump); bumpMap.wrapS = THREE.RepeatWrapping;
  const cloudMap = new THREE.CanvasTexture(cCloud); cloudMap.wrapS = THREE.RepeatWrapping;
  const nightMap = new THREE.CanvasTexture(cNight); nightMap.wrapS = THREE.RepeatWrapping; nightMap.colorSpace = THREE.SRGBColorSpace;
  return { map, roughnessMap, metalnessMap, bumpMap, cloudMap, nightMap };
}

function makeSolarTexture(baseHex, lineHex, busHex = "rgba(255,255,255,0.22)") {
  const c = document.createElement("canvas"); c.width = 256; c.height = 256;
  const ctx = c.getContext("2d");
  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, 256, 256);
  ctx.strokeStyle = lineHex;
  ctx.lineWidth = 2;
  for (let i = 0; i <= 256; i += 32) {
    ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, 256); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, i); ctx.lineTo(256, i); ctx.stroke();
  }
  ctx.strokeStyle = busHex;
  ctx.lineWidth = 1;
  for (let i = 8; i < 256; i += 16) {
    ctx.beginPath(); ctx.moveTo(0, i); ctx.lineTo(256, i); ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 6);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeHullTexture(bg = "#dce3ec", seam = "#94a3b8") {
  const c = document.createElement("canvas"); c.width = 256; c.height = 256;
  const ctx = c.getContext("2d");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, 256, 256);
  for (let y = 0; y < 256; y += 64) {
    for (let x = 0; x < 256; x += 64) {
      const shade = 216 + Math.floor(hash2(x, y) * 18);
      ctx.fillStyle = `rgb(${shade},${shade + 4},${shade + 10})`;
      ctx.fillRect(x + 2, y + 2, 60, 60);
      ctx.strokeStyle = seam;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x + 1, y + 1, 62, 62);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function enableShadows(root) {
  root.traverse((obj) => {
    if (obj.isMesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
    }
  });
}

// === 2. THREE.JS SCENE: LEO EARTH + ORBITAL LIGHTING + SHADOWS ===
const toThree = (v) => new THREE.Vector3(v[1], v[0], v[2]);
const container = el("canvas3d");
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x02040a);

const camera = new THREE.PerspectiveCamera(44, container.clientWidth / container.clientHeight, 0.1, 30000);
camera.position.set(-42, 24, 52);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.10;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
container.appendChild(renderer.domElement);

const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
const composer = new EffectComposer(renderer);
composer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
composer.setSize(container.clientWidth, container.clientHeight);
composer.addPass(new RenderPass(scene, camera));
const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(container.clientWidth, container.clientHeight),
  0.35, 0.4, 0.85
);
composer.addPass(bloomPass);
const smaaPass = new SMAAPass(
  container.clientWidth * Math.min(window.devicePixelRatio, 2),
  container.clientHeight * Math.min(window.devicePixelRatio, 2)
);
composer.addPass(smaaPass);
composer.addPass(new OutputPass());

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;

// High-contrast LEO Sunlight + Shadow Map + Earthshine Albedo Fill
const hemiLight = new THREE.HemisphereLight(0xbae6fd, 0x0c4a6e, 0.42);
scene.add(hemiLight);

const sunDir = new THREE.Vector3(110, 95, 75).normalize();
const sun = new THREE.DirectionalLight(0xfffcf5, 3.4);
sun.position.copy(sunDir).multiplyScalar(140);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.near = 20;
sun.shadow.camera.far = 280;
sun.shadow.camera.left = -28;
sun.shadow.camera.right = 28;
sun.shadow.camera.top = 28;
sun.shadow.camera.bottom = -28;
sun.shadow.bias = -0.0005;
sun.shadow.normalBias = 0.025;
scene.add(sun);

const earthBounce = new THREE.DirectionalLight(0x38bdf8, 0.65);
earthBounce.position.set(0, -120, 15);
scene.add(earthBounce);

// Multi-magnitude blackbody starfield + subtle Milky Way band
function addStarLayer(count, minR, maxR, size, opacity, galacticBand = false) {
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array(count * 3);
  const cols = new Float32Array(count * 3);
  const palette = [
    new THREE.Color(0x9bbcff), // O/B blue-white
    new THREE.Color(0xf8fafc), // A/F white
    new THREE.Color(0xfff4d6), // G yellow-white
    new THREE.Color(0xffd2a1), // K/M warm orange
  ];
  for (let i = 0; i < count; i++) {
    const u = galacticBand ? (Math.random() - 0.5) * 0.35 : (Math.random() * 2 - 1);
    const th = Math.random() * Math.PI * 2;
    const r = minR + Math.random() * (maxR - minR);
    const s = Math.sqrt(1 - u * u);
    pos[i * 3] = r * s * Math.cos(th);
    pos[i * 3 + 1] = r * u;
    pos[i * 3 + 2] = r * s * Math.sin(th);
    const c = palette[Math.floor(Math.random() * palette.length)];
    cols[i * 3] = c.r; cols[i * 3 + 1] = c.g; cols[i * 3 + 2] = c.b;
  }
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(cols, 3));
  scene.add(new THREE.Points(geo, new THREE.PointsMaterial({
    size, transparent: true, opacity, vertexColors: true, sizeAttenuation: false,
  })));
}
addStarLayer(1800, 9000, 14000, 1.3, 0.78, false);
addStarLayer(600, 9500, 14000, 1.1, 0.35, true);
addStarLayer(260, 9000, 14000, 2.2, 0.95, false);

// True-Horizon Scale LEO Earth (R = 4500, gentle ~19.5 deg limb curvature below ISS)
const earthTex = makeEarthTextures();
for (const t of [earthTex.map, earthTex.roughnessMap, earthTex.metalnessMap, earthTex.bumpMap, earthTex.cloudMap, earthTex.nightMap]) {
  t.anisotropy = maxAniso;
}
const earthGroup = new THREE.Group();
earthGroup.position.set(0, -4760, 0);
earthGroup.rotation.z = Math.PI / 2;
earthGroup.rotation.x = 0.35;

const earthMesh = new THREE.Mesh(
  new THREE.SphereGeometry(4500, 96, 64),
  new THREE.MeshStandardMaterial({
    map: earthTex.map,
    roughnessMap: earthTex.roughnessMap,
    metalnessMap: earthTex.metalnessMap,
    bumpMap: earthTex.bumpMap,
    bumpScale: 12.0,
    emissiveMap: earthTex.nightMap,
    emissive: new THREE.Color(0xffb347),
    emissiveIntensity: 0.85,
    roughness: 0.85,
    metalness: 0.25,
  })
);
earthMesh.receiveShadow = false;
earthGroup.add(earthMesh);

const cloudMesh = new THREE.Mesh(
  new THREE.SphereGeometry(4514, 96, 64),
  new THREE.MeshStandardMaterial({
    map: earthTex.cloudMap,
    transparent: true,
    opacity: 0.82,
    roughness: 0.9,
    depthWrite: false,
  })
);
earthGroup.add(cloudMesh);

const atmoMat = new THREE.ShaderMaterial({
  transparent: true,
  side: THREE.BackSide,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
  uniforms: { uSunDir: { value: sunDir } },
  vertexShader: `
    varying vec3 vNormalWorld;
    varying vec3 vNormalView;
    varying vec3 vViewPos;
    void main() {
      vec4 worldPos = modelMatrix * vec4(position, 1.0);
      vNormalWorld = normalize(mat3(modelMatrix) * normal);
      vec4 mvPos = viewMatrix * worldPos;
      vNormalView = normalize(normalMatrix * normal);
      vViewPos = -mvPos.xyz;
      gl_Position = projectionMatrix * mvPos;
    }`,
  fragmentShader: `
    uniform vec3 uSunDir;
    varying vec3 vNormalWorld;
    varying vec3 vNormalView;
    varying vec3 vViewPos;
    void main() {
      float ndotv = dot(vNormalView, normalize(vViewPos));
      float rim = pow(clamp(0.68 - ndotv, 0.0, 1.0), 3.4);
      float sunTerm = clamp(dot(-vNormalWorld, uSunDir) * 0.65 + 0.55, 0.12, 1.0);
      vec3 dayCol = vec3(0.28, 0.74, 1.0);
      vec3 twiCol = vec3(0.08, 0.24, 0.55);
      vec3 col = mix(twiCol, dayCol, sunTerm);
      gl_FragColor = vec4(col, clamp(rim * 0.92 * sunTerm, 0.0, 0.85));
    }`,
});
earthGroup.add(new THREE.Mesh(new THREE.SphereGeometry(4620, 96, 64), atmoMat));
scene.add(earthGroup);

// === 3. PBR INTERNATIONAL SPACE STATION (ISS) + IDA-2 ===
const issGroup = new THREE.Group();
const hullTex = makeHullTexture("#dce4ee", "#94a3b8");
const issSolarTex = makeSolarTexture("#172554", "#ca8a04", "rgba(251, 191, 36, 0.28)");
const radTex = makeSolarTexture("#f1f5f9", "#64748b", "rgba(148, 163, 184, 0.25)");

const issBodyMat = new THREE.MeshStandardMaterial({ map: hullTex, color: 0xe2e8f0, metalness: 0.65, roughness: 0.32 });
const mliGoldMat = new THREE.MeshStandardMaterial({ color: 0xd97706, metalness: 0.86, roughness: 0.24 });
const trussMat = new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.82, roughness: 0.34 });
const darkMetalMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.88, roughness: 0.24 });
const issSolarMat = new THREE.MeshStandardMaterial({
  map: issSolarTex, metalness: 0.72, roughness: 0.18, emissive: 0x1e1b4b, emissiveIntensity: 0.16, side: THREE.DoubleSide,
});
const radiatorMat = new THREE.MeshStandardMaterial({ map: radTex, metalness: 0.22, roughness: 0.45, side: THREE.DoubleSide });

// Integrated Truss Structure (lattice chords + SARJ rotary joints)
const trussSpine = new THREE.Mesh(new THREE.BoxGeometry(24.5, 0.55, 0.55), trussMat);
trussSpine.position.z = -3.8;
issGroup.add(trussSpine);
for (let x = -11.5; x <= 11.5; x += 1.9) {
  const rib = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.72, 0.72), darkMetalMat);
  rib.position.set(x, 0, -3.8);
  issGroup.add(rib);
}
for (const xJ of [-5.8, 5.8]) {
  const sarj = new THREE.Mesh(new THREE.CylinderGeometry(0.64, 0.64, 0.58, 20), darkMetalMat);
  sarj.rotation.z = Math.PI / 2;
  sarj.position.set(xJ, 0, -3.8);
  issGroup.add(sarj);
}

// Pressurized Modules along -Z from PMA-2/IDA nose (z=0)
const pma = new THREE.Mesh(new THREE.CylinderGeometry(0.48, 0.66, 1.15, 24), darkMetalMat);
pma.rotation.x = Math.PI / 2; pma.position.z = -0.58;
const harmony = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.75, 2.25, 28), issBodyMat);
harmony.rotation.x = Math.PI / 2; harmony.position.z = -2.25;
const destiny = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.75, 4.0, 28), issBodyMat);
destiny.rotation.x = Math.PI / 2; destiny.position.z = -5.35;
const unity = new THREE.Mesh(new THREE.CylinderGeometry(0.73, 0.73, 1.85, 28), mliGoldMat);
unity.rotation.x = Math.PI / 2; unity.position.z = -8.25;
const zvezda = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.69, 2.8, 24), issBodyMat);
zvezda.rotation.x = Math.PI / 2; zvezda.position.z = -10.55;
issGroup.add(pma, harmony, destiny, unity, zvezda);

// MMOD Shielding Ribs & Longitudinal Handrails on Harmony/Destiny
for (const zRing of [-1.4, -2.3, -3.2, -4.4, -5.4, -6.4, -7.2]) {
  const collar = new THREE.Mesh(new THREE.TorusGeometry(0.76, 0.03, 8, 28), darkMetalMat);
  collar.position.z = zRing;
  issGroup.add(collar);
}
for (const side of [-0.77, 0.77]) {
  const rail = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 5.8, 8), mliGoldMat);
  rail.rotation.x = Math.PI / 2;
  rail.position.set(side, 0.15, -4.2);
  issGroup.add(rail);
}

// Columbus & Kibo Lab Modules
const columbus = new THREE.Mesh(new THREE.CylinderGeometry(0.62, 0.62, 2.55, 24), issBodyMat);
columbus.rotation.z = Math.PI / 2; columbus.position.set(2.05, 0, -3.1);
const kibo = new THREE.Mesh(new THREE.CylinderGeometry(0.64, 0.64, 3.15, 24), issBodyMat);
kibo.rotation.z = Math.PI / 2; kibo.position.set(-2.35, 0, -3.1);
issGroup.add(columbus, kibo);

// Cupola Observation Dome
const cupola = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.46, 0.42, 8), darkMetalMat);
cupola.position.set(0, -0.86, -5.35);
issGroup.add(cupola);

// 8 Articulated Solar Array Wings + Gold Kapton Masts
const wingGeo = new THREE.BoxGeometry(1.7, 0.035, 4.1);
const mastGeo = new THREE.BoxGeometry(0.12, 0.08, 4.2);
for (const xOff of [-11.3, -8.5, 8.5, 11.3]) {
  for (const [yOff, zOff] of [[0.1, -1.5], [-0.1, -6.1]]) {
    const wing = new THREE.Mesh(wingGeo, issSolarMat);
    wing.position.set(xOff, yOff, zOff);
    wing.rotation.x = 0.22;
    const mast = new THREE.Mesh(mastGeo, mliGoldMat);
    mast.position.set(xOff, yOff - 0.03, zOff);
    mast.rotation.x = 0.22;
    issGroup.add(wing, mast);
  }
}

// Thermal Radiators
for (const xOff of [-3.6, -2.0, 2.0, 3.6]) {
  const rad = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.03, 2.9), radiatorMat);
  rad.position.set(xOff, 0.36, -5.5);
  issGroup.add(rad);
}

// Navigation Strobes
const navAmber = new THREE.Mesh(new THREE.SphereGeometry(0.18, 10, 10), new THREE.MeshBasicMaterial({ color: 0xfbbf24 }));
navAmber.position.set(-12.3, 0, -3.8);
const navCyan = new THREE.Mesh(new THREE.SphereGeometry(0.18, 10, 10), new THREE.MeshBasicMaterial({ color: 0x38bdf8 }));
navCyan.position.set(12.3, 0, -3.8);
issGroup.add(navAmber, navCyan);
enableShadows(issGroup);
scene.add(issGroup);

// Detailed IDA-2 Port (concentric ring, 3 soft-capture petals, retroreflector crosshair)
const portGroup = new THREE.Group();
const idaOuter = new THREE.Mesh(
  new THREE.TorusGeometry(0.52, 0.075, 16, 32),
  new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.85, roughness: 0.22 })
);
const idaAccent = new THREE.Mesh(
  new THREE.TorusGeometry(0.45, 0.025, 10, 32),
  new THREE.MeshStandardMaterial({ color: 0xf43f5e, emissive: 0xbe123c, emissiveIntensity: 0.6, metalness: 0.5, roughness: 0.3 })
);
idaAccent.position.z = 0.03;
const idaInner = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.52, 0.38, 28), darkMetalMat);
idaInner.rotation.x = Math.PI / 2;
idaInner.position.z = -0.15;
portGroup.add(idaOuter, idaAccent, idaInner);

for (let k = 0; k < 3; k++) {
  const ang = (k * Math.PI * 2) / 3 + Math.PI / 6;
  const petal = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.14, 0.04), trussMat);
  petal.position.set(Math.cos(ang) * 0.42, Math.sin(ang) * 0.42, 0.08);
  petal.rotation.z = ang + Math.PI / 2;
  petal.rotation.x = -0.35;
  portGroup.add(petal);
}
// Glowing Retroreflector Crosshair inside IDA-2
const targetCrossMat = new THREE.MeshBasicMaterial({ color: 0x34d399 });
const crossH = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.022, 0.015), targetCrossMat);
const crossV = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.32, 0.015), targetCrossMat);
crossH.position.z = 0.05; crossV.position.z = 0.05;
portGroup.add(crossH, crossV);
enableShadows(portGroup);
scene.add(portGroup);

// Volumetric 25-deg Docking Approach Corridor + Range Rings (2m, 10m, 20m, 50m)
const approachGroup = new THREE.Group();
const coneLen = 20;
const coneRad = coneLen * Math.tan((25 * Math.PI) / 180);
const coneGeo = new THREE.ConeGeometry(coneRad, coneLen, 36, 1, true);
coneGeo.translate(0, -coneLen / 2, 0);
coneGeo.rotateX(-Math.PI / 2);
const approachConeMesh = new THREE.Mesh(
  coneGeo,
  new THREE.MeshBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.06, side: THREE.DoubleSide, depthWrite: false })
);
approachGroup.add(approachConeMesh);

for (const dRing of [2, 10, 20, 50]) {
  const rRing = Math.max(0.5, dRing * Math.tan((25 * Math.PI) / 180));
  const pts = [];
  for (let a = 0; a <= 48; a++) {
    const th = (a / 48) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(th) * rRing, Math.sin(th) * rRing, dRing));
  }
  approachGroup.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: dRing <= 20 ? 0.36 : 0.18 })
  ));
}
scene.add(approachGroup);

issGroup.up.set(0, 0, 1);
portGroup.up.set(0, 0, 1);
approachGroup.up.set(0, 0, 1);

// === 4. PBR SPACEX CREW DRAGON + RETRACTABLE NOSECONE + DRACO PLUMES ===
const dragonGroup = new THREE.Group();
const dragonMeshRoot = new THREE.Group();
dragonMeshRoot.position.z = -1.55; // Nose docking ring at dragonGroup local (0,0,0)
dragonGroup.add(dragonMeshRoot);

const dragonHullMat = new THREE.MeshStandardMaterial({ map: makeHullTexture("#f8fafc", "#cbd5e1"), color: 0xffffff, metalness: 0.14, roughness: 0.24 });
const dragonBlackMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.45, roughness: 0.45 });
const dragonSolarMat = new THREE.MeshStandardMaterial({ map: makeSolarTexture("#0f172a", "#38bdf8"), metalness: 0.72, roughness: 0.2 });

const pts = [
  new THREE.Vector2(0.36, 1.54),
  new THREE.Vector2(0.42, 1.46),
  new THREE.Vector2(0.60, 1.16),
  new THREE.Vector2(0.86, 0.62),
  new THREE.Vector2(0.99, 0.05),
  new THREE.Vector2(0.99, -0.15),
  new THREE.Vector2(0.0, -0.15),
];
const capsuleGeo = new THREE.LatheGeometry(pts, 36);
capsuleGeo.rotateX(Math.PI / 2);
dragonMeshRoot.add(new THREE.Mesh(capsuleGeo, dragonHullMat));

// IDSS Docking Ring at Nose
const noseRing = new THREE.Mesh(new THREE.TorusGeometry(0.38, 0.055, 14, 28), darkMetalMat);
noseRing.position.z = 1.53;
dragonMeshRoot.add(noseRing);

// Retractable Clamshell Nosecone Door (hinges open during terminal approach < 35 m)
const noseconePivot = new THREE.Group();
noseconePivot.position.set(0, 0.42, 1.48);
const noseconeCap = new THREE.Mesh(
  new THREE.SphereGeometry(0.40, 24, 14, 0, Math.PI * 2, 0, Math.PI * 0.45),
  dragonHullMat
);
noseconeCap.rotation.x = Math.PI / 2;
noseconeCap.position.set(0, -0.42, -0.12);
noseconePivot.add(noseconeCap);
dragonMeshRoot.add(noseconePivot);

// Cabin Window Band
const windowBand = new THREE.Mesh(
  new THREE.CylinderGeometry(0.61, 0.71, 0.16, 24),
  new THREE.MeshStandardMaterial({ color: 0x0284c7, emissive: 0x0369a1, emissiveIntensity: 0.45, metalness: 0.85, roughness: 0.1 })
);
windowBand.rotation.x = Math.PI / 2; windowBand.position.z = 1.05;
dragonMeshRoot.add(windowBand);

// Black PICA-X Heatshield Base
const heatshield = new THREE.Mesh(new THREE.CylinderGeometry(1.01, 1.01, 0.20, 36), dragonBlackMat);
heatshield.rotation.x = Math.PI / 2; heatshield.position.z = -0.22;
dragonMeshRoot.add(heatshield);

// 4 SuperDraco Nacelle Pods + 4 Forward Draco RCS Blisters
const dracoPodLocals = [];
for (let a = 0; a < 4; a++) {
  const ang = (a * Math.PI) / 2 + Math.PI / 4;
  const pod = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.26, 0.65), dragonHullMat);
  pod.position.set(Math.cos(ang) * 0.96, Math.sin(ang) * 0.96, 0.15);
  pod.lookAt(0, 0, 1.4);
  dragonMeshRoot.add(pod);

  const fwd = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.14, 0.28), darkMetalMat);
  const fx = Math.cos(ang) * 0.56, fy = Math.sin(ang) * 0.56, fz = 1.15;
  fwd.position.set(fx, fy, fz);
  dragonMeshRoot.add(fwd);
  dracoPodLocals.push(new THREE.Vector3(fx, fy, fz - 1.55));
}

// Unpressurized Trunk + Solar Wrap + 4 Fins
const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.96, 0.98, 1.35, 36), dragonHullMat);
trunk.rotation.x = Math.PI / 2; trunk.position.z = -0.96;
const trunkSolar = new THREE.Mesh(new THREE.CylinderGeometry(0.988, 0.998, 1.25, 28, 1, true, 0, Math.PI), dragonSolarMat);
trunkSolar.rotation.x = Math.PI / 2; trunkSolar.position.z = -0.96;
dragonMeshRoot.add(trunk, trunkSolar);

for (let a = 0; a < 4; a++) {
  const ang = (a * Math.PI) / 2;
  const fin = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.38, 1.2), dragonHullMat);
  fin.position.set(Math.cos(ang) * 1.12, Math.sin(ang) * 1.12, -0.98);
  fin.rotation.z = ang + Math.PI / 2;
  dragonMeshRoot.add(fin);
}
enableShadows(dragonGroup);
scene.add(dragonGroup);

// 30-deg LIDAR Sensor FoV Cone attached to Dragon's nose (+Z_mesh)
const fovLen = 8.0;
const fovRad = fovLen * Math.tan((30 * Math.PI) / 180);
const fovGeo = new THREE.ConeGeometry(fovRad, fovLen, 28, 1, true);
fovGeo.translate(0, -fovLen / 2, 0);
fovGeo.rotateX(-Math.PI / 2);
const fovConeMat = new THREE.MeshBasicMaterial({
  color: 0x38bdf8, transparent: true, opacity: 0.08, side: THREE.DoubleSide, depthWrite: false,
});
const fovConeMesh = new THREE.Mesh(fovGeo, fovConeMat);
dragonGroup.add(fovConeMesh);

// Dynamic Cold-Gas Draco RCS Plumes (4 nozzles, additive-blended cones)
const plumeGeo = new THREE.ConeGeometry(0.14, 1.4, 14, 1, true);
plumeGeo.translate(0, 0.7, 0);
plumeGeo.rotateX(Math.PI / 2);
const plumeMat = new THREE.MeshBasicMaterial({
  color: 0x6ee7b7, transparent: true, opacity: 0.65, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide,
});
const plumeMeshes = dracoPodLocals.map(() => {
  const m = new THREE.Mesh(plumeGeo, plumeMat);
  m.visible = false;
  scene.add(m);
  return m;
});
const thrusterLight = new THREE.PointLight(0x6ee7b7, 0.0, 14.0, 2.0);
scene.add(thrusterLight);

// LIDAR LOS Beam & Live EKF 3-sigma Uncertainty Ellipsoid
const losBeam = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
  new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.38 })
);
scene.add(losBeam);

const ekfEllipsoid = new THREE.Mesh(
  new THREE.SphereGeometry(1, 20, 14),
  new THREE.MeshBasicMaterial({ color: 0xfbbf24, wireframe: true, transparent: true, opacity: 0.28 })
);
scene.add(ekfEllipsoid);

const trajGroup = new THREE.Group();
scene.add(trajGroup);

function makeTubeTrajectory(points, color, radius = 0.08, opacity = 0.92) {
  const vecs = points.map(toThree);
  if (vecs.length < 2) return new THREE.Group();
  const dedup = [vecs[0]];
  for (let i = 1; i < vecs.length; i++) {
    if (vecs[i].distanceToSquared(dedup[dedup.length - 1]) > 1e-4) dedup.push(vecs[i]);
  }
  if (dedup.length < 2) return new THREE.Group();
  const curve = new THREE.CatmullRomCurve3(dedup);
  const geo = new THREE.TubeGeometry(curve, Math.min(240, dedup.length * 2), radius, 6, false);
  return new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color, transparent: true, opacity }));
}

// === 5. SIMULATION STATE & API ===
let currentData = null;
let compareData = null;
let frameIdx = 0;
let playing = true;
let camMode = "iso";

function setLoading(show, text = "Simulating 3D orbital approach…") {
  loadingText.textContent = text;
  loadingOverlay.classList.toggle("hidden-veil", !show);
}

function setStatusBadge(variant, label) {
  statusText.textContent = label;
  statusBadge.className = "inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full";
  statusDot.className = "w-2 h-2 rounded-full";
  if (variant === "success") {
    statusBadge.classList.add("bg-light-tertiary-container", "text-light-on-tertiary-container");
    statusDot.classList.add("bg-light-tertiary");
  } else if (variant === "warning") {
    statusBadge.classList.add("bg-light-secondary-container", "text-light-on-secondary-container");
    statusDot.classList.add("bg-light-secondary");
  } else {
    statusBadge.classList.add("bg-light-error-container", "text-light-on-error-container");
    statusDot.classList.add("bg-light-error");
  }
}

function getStartVector() {
  const d = parseFloat(inputDistance.value);
  const o = orientSelect.value;
  if (o === "behind") return [0.0, -d, 0.0];
  if (o === "above") return [d * 0.85, -d * 0.4, 0.0];
  if (o === "side") return [0.0, -d * 0.65, d * 0.75];
  return [d * 0.18, -d * 0.96, -d * 0.08];
}

function getParams() {
  return {
    law: selectedLaw,
    nav_mode: selectedNavMode,
    dof_mode: dofCheck && !dofCheck.checked ? "3dof" : "6dof",
    pil_mode: pilCheck ? pilCheck.checked : false,
    rho0: getStartVector(),
    rho_dot0: [0.0, 0.05, 0.0],
    tumble_deg_s: parseFloat(inputTumble.value),
    glare_prob: parseFloat(inputGlare.value) / 100.0,
    outlier_prob: outlierPct / 100.0,
    target_accel_y: targetAccelMm * 1e-3,
    j2: j2Check.checked,
    max_time_s: 480.0,
  };
}

async function runSingle() {
  setLoading(true);
  setStatusBadge("warning", "Simulating…");
  el("compareCard").classList.add("hidden");
  compareData = null;
  try {
    const res = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getParams()),
    });
    if (!res.ok) {
      const errJson = await res.json().catch(() => null);
      throw new Error(errJson?.error || `HTTP ${res.status}`);
    }
    currentData = await res.json();
    frameIdx = 0;
    playing = true;
    playBtn.textContent = "Pause";
    scrubber.max = currentData.t.length - 1;
    rebuildTrajectories();
    updateFrame(0);
    const s = currentData.summary;
    const st = s.status || (s.docked ? "DOCKED" : "TIMEOUT");
    const pilText = s.pil_mean_latency_us != null
      ? ` · PIL ${Number(s.pil_mean_latency_us).toFixed(0)} µs avg${s.pil_max_latency_us != null ? ` (${Number(s.pil_max_latency_us).toFixed(0)} µs max)` : ""}`
      : "";
    if (s.docked) {
      setStatusBadge("success", `Docked · ${s.dock_time_s}s`);
      el("outcome-summary").textContent = `Clean Crew Dragon capture in ${s.dock_time_s}s! Touchdown at ${(s.final_vel_err_mps * 100).toFixed(1)} cm/s using ${s.dv_total_mps} m/s Δv (${s.pulse_count ?? 0} RCS pulses, ${s.rejected_measurements} outliers blocked)${pilText}.`;
    } else {
      setStatusBadge("error", st);
      el("outcome-summary").textContent = `Terminated with ${st} at ${s.dock_time_s}s (final distance ${s.final_pos_err_m} m)${pilText}. Try reducing ISS spin or switching to Safe (Glide).`;
    }
  } catch (err) {
    setStatusBadge("error", "Error");
    el("outcome-summary").textContent = `Simulation error: ${err.message}`;
    console.error(err);
  } finally {
    setLoading(false);
  }
}

async function runCompare() {
  setLoading(true, "Comparing Smooth (LQR), Safe (Glide), and Robust (SMC)…");
  setStatusBadge("warning", "Comparing…");
  try {
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getParams()),
    });
    if (!res.ok) {
      const errJson = await res.json().catch(() => null);
      throw new Error(errJson?.error || `HTTP ${res.status}`);
    }
    const payload = await res.json();
    compareData = payload.runs;
    currentData = compareData[selectedLaw] || compareData.lqr;
    frameIdx = 0;
    playing = true;
    playBtn.textContent = "Pause";
    scrubber.max = currentData.t.length - 1;
    rebuildTrajectories();
    updateFrame(0);

    const names = { lqr: "Smooth (LQR)", glideslope: "Safe (Glide)", smc: "Robust (SMC)" };
    const rows = Object.entries(compareData).map(([k, d]) => {
      const s = d.summary;
      return `<tr class="border-b border-light-outline-variant"><td class="py-2 font-semibold">${names[k] || k}</td><td class="py-2 text-right">${s.status || (s.docked ? "DOCKED" : "MISSED")}</td><td class="py-2 text-right font-mono">${s.dock_time_s} s</td><td class="py-2 text-right font-mono">${(s.final_vel_err_mps * 100).toFixed(1)} cm/s</td><td class="py-2 text-right font-mono">${s.dv_total_mps} m/s</td></tr>`;
    }).join("");
    el("extraBody").innerHTML = `<table class="w-full text-[13px] tabular-nums"><thead><tr class="border-b border-light-outline-variant text-light-on-surface-variant"><th class="py-2 text-left">Method</th><th class="py-2 text-right">Result</th><th class="py-2 text-right">Time</th><th class="py-2 text-right">Touchdown</th><th class="py-2 text-right">Fuel (Δv)</th></tr></thead><tbody>${rows}</tbody></table>`;
    el("compareCard").classList.remove("hidden");
    el("compareCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
    setStatusBadge("success", "Comparison ready");
  } catch (err) {
    setStatusBadge("error", "Error");
    el("outcome-summary").textContent = `Comparison error: ${err.message}`;
    console.error(err);
  } finally {
    setLoading(false);
  }
}

function rebuildTrajectories() {
  trajGroup.clear();
  if (compareData) {
    const colors = { lqr: 0x38bdf8, smc: 0xe879f9, glideslope: 0x34d399 };
    for (const [k, d] of Object.entries(compareData)) {
      trajGroup.add(makeTubeTrajectory(d.rho_true, colors[k], 0.08, 0.9));
    }
  } else if (currentData) {
    trajGroup.add(makeTubeTrajectory(currentData.rho_true, 0x38bdf8, 0.085, 0.92));
    trajGroup.add(makeTubeTrajectory(currentData.x_hat.map((x) => x.slice(0, 3)), 0xfbbf24, 0.05, 0.55));
    // Subtle 3D uncertainty ellipsoid markers along EKF trail
    const stride = Math.max(12, Math.floor(currentData.x_hat.length / 10));
    const markerGeo = new THREE.SphereGeometry(1, 10, 8);
    const markerMat = new THREE.MeshBasicMaterial({ color: 0xfbbf24, wireframe: true, transparent: true, opacity: 0.14 });
    for (let k = stride; k < currentData.x_hat.length - 5; k += stride) {
      const m = new THREE.Mesh(markerGeo, markerMat);
      m.position.copy(toThree(currentData.x_hat[k].slice(0, 3)));
      const p = currentData.p_std[k];
      m.scale.set(Math.max(0.18, 3 * p[1]), Math.max(0.18, 3 * p[0]), Math.max(0.18, 3 * p[2]));
      trajGroup.add(m);
    }
  }
}

function updateFrame(i) {
  if (!currentData) return;
  const rho = currentData.rho_true[i];
  const xhat = currentData.x_hat[i];
  const pstd = currentData.p_std[i];
  const port = currentData.port_pos[i];
  const act = currentData.a_act[i];

  dragonGroup.position.copy(toThree(rho));
  const portV = toThree(port);
  portGroup.position.copy(portV);
  issGroup.position.copy(portV);
  if (portV.lengthSq() > 1e-6) {
    const outTarget = portV.clone().multiplyScalar(2);
    portGroup.lookAt(outTarget);
    issGroup.lookAt(outTarget);
    approachGroup.position.copy(portV);
    approachGroup.lookAt(outTarget);
  }
  // Drive Crew Dragon's 3D attitude directly from 6-DOF quaternion q_chaser [qw, qx, qy, qz]
  const qCh = currentData.q_chaser ? currentData.q_chaser[i] : null;
  if (qCh) {
    const [qw, qx, qy, qz] = qCh;
    const xB_l = [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qw * qz), 2 * (qx * qz - qw * qy)];
    const zB_l = [2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)];
    const zMesh = toThree(xB_l).normalize();
    const yMesh = toThree([-zB_l[0], -zB_l[1], -zB_l[2]]).normalize();
    const xMesh = new THREE.Vector3().crossVectors(yMesh, zMesh).normalize();
    dragonGroup.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(xMesh, yMesh, zMesh));
  } else {
    dragonGroup.lookAt(portV);
  }

  const fovLocked = Array.isArray(currentData.fov_locked) && typeof currentData.fov_locked[i] === "boolean"
    ? currentData.fov_locked[i]
    : true;
  const boreDeg = Array.isArray(currentData.boresight_deg) && Number.isFinite(currentData.boresight_deg[i])
    ? currentData.boresight_deg[i]
    : 0.0;
  fovConeMat.color.setHex(fovLocked ? 0x38bdf8 : (boreDeg > 35.0 ? 0xef4444 : 0xf59e0b));
  fovConeMat.opacity = fovLocked ? 0.07 : 0.22;

  losBeam.geometry.setFromPoints([dragonGroup.position, portV]);
  losBeam.material.color.setHex(fovLocked ? 0x38bdf8 : 0xef4444);

  const drVec = dragonGroup.position.clone().sub(portV);
  const dr = drVec.length();

  // Retractable Crew Dragon Nosecone opens smoothly inside 35 m
  const openFrac = THREE.MathUtils.clamp((35 - dr) / 15, 0, 1);
  noseconePivot.rotation.x = -openFrac * 1.85;

  ekfEllipsoid.position.copy(toThree(xhat.slice(0, 3)));
  ekfEllipsoid.scale.set(
    Math.max(0.20, 3 * pstd[1]),
    Math.max(0.20, 3 * pstd[0]),
    Math.max(0.20, 3 * pstd[2])
  );

  // Dynamic Draco RCS plumes driven by discrete PWPF valve states [-1, 0, +1] + a_act
  const rcs = currentData.rcs_state ? currentData.rcs_state[i] : [0, 0, 0];
  const rcsActive = Math.abs(rcs[0]) + Math.abs(rcs[1]) + Math.abs(rcs[2]) > 0;
  const rcsVec = toThree(rcs);
  const aVec = toThree(act);
  const fireVec = rcsActive ? rcsVec : aVec;
  const fireMag = rcsActive ? rcsVec.length() : aVec.length();
  if ((rcsActive || aVec.length() > 8e-4) && fireMag > 1e-6) {
    const exhaustDir = fireVec.clone().normalize().negate();
    const plumeScale = rcsActive ? 1.35 : THREE.MathUtils.clamp(0.45 + aVec.length() * 55, 0.45, 2.2);
    for (let p = 0; p < plumeMeshes.length; p++) {
      const nozzleWorld = dracoPodLocals[p].clone().applyQuaternion(dragonGroup.quaternion).add(dragonGroup.position);
      const pm = plumeMeshes[p];
      pm.visible = true;
      pm.position.copy(nozzleWorld);
      pm.lookAt(nozzleWorld.clone().add(exhaustDir));
      pm.scale.set(1, 1, plumeScale * (0.85 + Math.random() * 0.35));
    }
    thrusterLight.position.copy(dragonGroup.position);
    thrusterLight.intensity = 1.6 + Math.random() * 0.9;
  } else {
    for (const pm of plumeMeshes) pm.visible = false;
    thrusterLight.intensity = 0.0;
  }

  earthMesh.rotation.y = currentData.t[i] * 0.0022;
  cloudMesh.rotation.y = currentData.t[i] * 0.0028;

  const v = currentData.rho_dot_true[i];
  const spd = Math.hypot(v[0], v[1], v[2]);
  const sig3 = 3 * Math.hypot(pstd[0], pstd[1], pstd[2]);

  // Axial / lateral decomposition for live Aerospace HUD
  const uAx = portV.lengthSq() > 1e-6 ? portV.clone().normalize() : new THREE.Vector3(-1, 0, 0);
  const axial = drVec.dot(uAx);
  const latErrCm = drVec.clone().sub(uAx.clone().multiplyScalar(axial)).length() * 100.0;

  const isEnd = i >= currentData.t.length - 1;
  const termStatus = currentData.summary.status || (currentData.summary.docked ? "DOCKED" : "TIMEOUT");
  const liveStatus = isEnd ? termStatus : "APPROACHING";

  el("mTime").textContent = `${currentData.t[i].toFixed(1)} s`;
  el("telem-range").textContent = `${dr.toFixed(2)} m`;
  el("telem-speed").textContent = `${(spd * 100).toFixed(1)} cm/s`;
  el("mDv").textContent = `${currentData.dv_used[i].toFixed(2)} m/s`;
  el("mSigma").textContent = `±${sig3.toFixed(2)} m`;
  el("mRejects").textContent = `${currentData.summary.rejected_measurements}`;
  el("telem-latch").textContent = isEnd && currentData.summary.docked ? "Locked" : (isEnd ? termStatus : "Approaching");

  el("hud-range").textContent = `${dr.toFixed(2)} m`;
  el("hud-rate").textContent = `${(spd * 100).toFixed(1)} cm/s`;
  el("hud-lat").textContent = `${latErrCm.toFixed(1)} cm`;
  el("hud-status").textContent = liveStatus;

  const attArr = currentData.attitude_err_deg;
  const attErr = Array.isArray(attArr) && Number.isFinite(attArr[i]) ? attArr[i] : null;
  const hudAttEl = el("hud-att-err");
  if (attErr !== null) {
    hudAttEl.textContent = `${attErr.toFixed(1)}°`;
    if (!fovLocked || attErr > 30.0) {
      hudAttEl.className = "text-[#ef4444]";
    } else if (attErr > 4.0) {
      hudAttEl.className = "text-[#fbbf24]";
    } else {
      hudAttEl.className = "text-[#34d399]";
    }
  } else {
    hudAttEl.textContent = "—";
    hudAttEl.className = "text-[#94A3B8]";
  }

  const rwArr = currentData.rw_saturation_pct;
  const rwSat = Array.isArray(rwArr) && Number.isFinite(rwArr[i]) ? rwArr[i] : null;
  const hudRwEl = el("hud-rw-sat");
  if (rwSat !== null) {
    hudRwEl.textContent = `${rwSat.toFixed(0)}%${rwSat >= 85.0 ? " DESAT" : ""}`;
    if (rwSat >= 85.0) {
      hudRwEl.className = "text-[#ef4444]";
    } else if (rwSat > 75.0) {
      hudRwEl.className = "text-[#fbbf24]";
    } else {
      hudRwEl.className = "text-[#E0E2E8]";
    }
  } else {
    hudRwEl.textContent = "—";
    hudRwEl.className = "text-[#94A3B8]";
  }

  const sensorArr = currentData.active_sensor;
  const rawSensor = Array.isArray(sensorArr) && typeof sensorArr[i] === "string" ? sensorArr[i] : null;
  const sensorMode = rawSensor || (fovLocked ? "MID_LIDAR" : "COAST_IMU");
  const hudSensorEl = el("hud-sensor");
  hudSensorEl.textContent = sensorMode;
  const baseSensorCls = "px-1.5 py-0.5 rounded text-[10px] font-semibold tracking-wide border";
  if (sensorMode === "FAR_GPS") {
    hudSensorEl.className = `${baseSensorCls} bg-[#6366f1]/25 text-[#a5b4fc] border-[#6366f1]/45`;
  } else if (sensorMode === "MID_LIDAR") {
    hudSensorEl.className = `${baseSensorCls} bg-[#38bdf8]/20 text-[#38bdf8] border-[#38bdf8]/40`;
  } else if (sensorMode === "CLOSE_VBS") {
    hudSensorEl.className = `${baseSensorCls} bg-[#34d399]/20 text-[#34d399] border-[#34d399]/40`;
  } else {
    hudSensorEl.className = !fovLocked
      ? `${baseSensorCls} bg-[#ef4444]/25 text-[#fca5a5] border-[#ef4444]/50`
      : `${baseSensorCls} bg-[#f59e0b]/25 text-[#fbbf24] border-[#f59e0b]/45`;
  }

  scrubber.value = i;
  drawAllCharts(i);

  if (camMode === "target") {
    controls.target.copy(portV);
  } else if (camMode === "chaser") {
    controls.target.copy(dragonGroup.position);
  } else if (camMode === "coas") {
    // Centerline Optical Alignment Sight (COAS) looking from Dragon's nose into IDA-2
    const fwd = portV.clone().sub(dragonGroup.position);
    const dLen = fwd.length();
    const dir = dLen > 1e-3 ? fwd.normalize() : uAx.clone().negate();
    const camOffset = dLen > 1.2 ? 0.15 : -0.9;
    camera.position.copy(dragonGroup.position).addScaledVector(dir, camOffset);
    controls.target.copy(portV);
  }
}

// === 6. TELEMETRY CHARTS ===
function drawLineChart(canvasId, seriesList, opts = {}) {
  const c = el(canvasId);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = c.getBoundingClientRect();
  const W = Math.max(240, Math.floor(rect.width));
  const H = Math.max(140, Math.floor(rect.height));
  if (c.width !== W * dpr || c.height !== H * dpr) {
    c.width = W * dpr;
    c.height = H * dpr;
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const pad = { l: 40, r: 8, t: 8, b: 14 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  let allY = [];
  for (const s of seriesList) for (const v of s.y) if (v !== null && Number.isFinite(v)) allY.push(v);
  if (opts.hLine) allY.push(opts.hLine.y);
  if (!allY.length) return;
  let ymin = opts.ymin !== undefined ? opts.ymin : Math.min(...allY);
  let ymax = opts.ymax !== undefined ? opts.ymax : Math.max(...allY);
  if (ymax - ymin < 1e-6) { ymin -= 1; ymax += 1; }

  const n = seriesList[0].y.length;
  const xMap = (i) => pad.l + (i / Math.max(1, n - 1)) * pw;
  const yMap = (v) => pad.t + (1 - (Math.min(ymax, Math.max(ymin, v)) - ymin) / (ymax - ymin)) * ph;

  ctx.strokeStyle = "rgba(0,0,0,0.06)";
  ctx.lineWidth = 1;
  for (let g = 0; g <= 3; g++) {
    const yy = pad.t + (g / 3) * ph;
    ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(W - pad.r, yy); ctx.stroke();
  }

  if (opts.hLine) {
    ctx.strokeStyle = opts.hLine.color;
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(pad.l, yMap(opts.hLine.y)); ctx.lineTo(W - pad.r, yMap(opts.hLine.y)); ctx.stroke();
    ctx.setLineDash([]);
  }

  for (const s of seriesList) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < s.y.length; i++) {
      const v = s.y[i];
      if (v === null || !Number.isFinite(v)) { started = false; continue; }
      const x = xMap(i), y = yMap(v);
      if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
    }
    ctx.stroke();

    if (s.fill) {
      ctx.lineTo(xMap(s.y.length - 1), pad.t + ph);
      ctx.lineTo(xMap(0), pad.t + ph);
      ctx.closePath();
      ctx.fillStyle = s.fill;
      ctx.fill();
    }
  }

  if (opts.outliers) {
    ctx.fillStyle = "#BA1A1A";
    for (let i = 0; i < opts.outliers.length; i++) {
      if (opts.outliers[i]) ctx.fillRect(xMap(i) - 1, pad.t + 1, 2.5, 5);
    }
  }

  if (opts.cursorIdx !== undefined && opts.cursorIdx >= 0) {
    const cx = xMap(opts.cursorIdx);
    ctx.strokeStyle = "rgba(25, 28, 32, 0.35)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, pad.t + ph); ctx.stroke();
  }

  ctx.fillStyle = "#40474F";
  ctx.font = '10px "Spline Sans Mono", monospace';
  ctx.fillText(ymax >= 10 ? ymax.toFixed(1) : ymax.toFixed(2), 2, pad.t + 8);
  ctx.fillText(ymin >= 10 ? ymin.toFixed(1) : ymin.toFixed(2), 2, pad.t + ph);
}

function drawAllCharts(cursorIdx = 0) {
  if (!currentData) return;
  const d = currentData;
  const ranges = d.rho_true.map((r, i) => Math.hypot(r[0] - d.port_pos[i][0], r[1] - d.port_pos[i][1], r[2] - d.port_pos[i][2]));
  const speeds = d.rho_dot_true.map((v) => Math.hypot(v[0], v[1], v[2]) * 100);
  drawLineChart("chartRange", [
    { y: ranges, color: "#00507D", fill: "rgba(0, 80, 125, 0.08)" },
    { y: speeds, color: "#047857" },
  ], { cursorIdx });

  const errPos = d.rho_true.map((r, i) => Math.hypot(r[0] - d.x_hat[i][0], r[1] - d.x_hat[i][1], r[2] - d.x_hat[i][2]));
  const sig3 = d.p_std.map((p) => 3 * Math.hypot(p[0], p[1], p[2]));
  drawLineChart("chartEkf", [
    { y: errPos, color: "#D97707", fill: "rgba(217, 119, 7, 0.08)" },
    { y: sig3, color: "#BA1A1A" },
  ], { cursorIdx });

  const finiteNis = (d.nis || []).filter((v) => v !== null && Number.isFinite(v));
  const maxNis = finiteNis.length ? Math.max(...finiteNis) : 0;
  drawLineChart("chartNis", [
    { y: d.nis, color: "#0369A1" },
  ], {
    ymin: 0,
    ymax: Math.max(18, Math.ceil(maxNis * 1.1)),
    hLine: { y: 14.156, color: "#BA1A1A" },
    outliers: d.nis_outliers,
    cursorIdx,
  });
}

el("btn-launch").onclick = runSingle;
el("btn-compare").onclick = runCompare;
playBtn.onclick = () => {
  playing = !playing;
  playBtn.textContent = playing ? "Pause" : "Play";
};
el("resetBtn").onclick = () => { frameIdx = 0; updateFrame(0); };
scrubber.oninput = () => {
  playing = false;
  playBtn.textContent = "Play";
  frameIdx = parseInt(scrubber.value, 10);
  updateFrame(frameIdx);
};

document.querySelectorAll(".cam-btn").forEach((b) => {
  b.onclick = () => {
    document.querySelectorAll(".cam-btn").forEach((x) => {
      x.classList.remove("bg-white/15", "text-white");
      x.classList.add("text-[#C0C7D1]");
    });
    b.classList.add("bg-white/15", "text-white");
    b.classList.remove("text-[#C0C7D1]");
    camMode = b.dataset.cam;
    coasHud.classList.toggle("hidden", camMode !== "coas");
    if (camMode === "iso") { camera.position.set(-42, 24, 52); controls.target.set(0, 0, 0); }
    if (camMode === "top") { camera.position.set(0, 110, 0.1); controls.target.set(0, 0, 0); }
    if (camMode === "target") { camera.position.set(-12, 5, 11); controls.target.set(0, 0, 0); }
    if (camMode === "chaser" && currentData) {
      const p = toThree(currentData.rho_true[frameIdx]);
      camera.position.copy(p.clone().add(new THREE.Vector3(-10, 6, 10)));
      controls.target.copy(p);
    }
    if (camMode === "coas" && currentData) {
      updateFrame(frameIdx);
    }
  };
});

function syncViewportSize() {
  const w = Math.max(1, container.clientWidth);
  const h = Math.max(1, container.clientHeight);
  const dpr = Math.min(window.devicePixelRatio, 2);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  composer.setSize(w, h);
  smaaPass.setSize(w * dpr, h * dpr);
  drawAllCharts(frameIdx);
}
new ResizeObserver(syncViewportSize).observe(container);
window.addEventListener("resize", syncViewportSize);

let tick = 0;
function animate() {
  requestAnimationFrame(animate);
  const nowSec = performance.now() * 0.001;
  // Blinking navigation strobes & pulsing IDA-2 laser beacon
  const strobeOn = (nowSec % 1.2) < 0.14;
  navAmber.visible = strobeOn;
  navCyan.visible = !strobeOn;
  targetCrossMat.color.setHex((Math.sin(nowSec * 4.0) > 0.0) ? 0x34d399 : 0x10b981);

  if (playing && currentData) {
    tick++;
    const step = parseInt(speedSelect.value, 10);
    if (tick % 2 === 0) {
      frameIdx = Math.min(currentData.t.length - 1, frameIdx + step);
      updateFrame(frameIdx);
      if (frameIdx >= currentData.t.length - 1) {
        playing = false;
        playBtn.textContent = "Play";
      }
    }
  }
  controls.update();
  composer.render();
}

animate();
runSingle();
