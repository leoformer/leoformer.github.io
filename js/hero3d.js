/* LEOFormer cover: a 3D globe of land dots, satellites moving on their orbits, and the cooperating satellites that
   send coherent copies of each user's streams, timed to arrive in step. Built on the LUMEN cover (js/vendor/three.min.js,
   r149, MIT licence). Without WebGL the static picture in the page stays. */
{
  const hero = document.querySelector('.hero');
  const box = hero && hero.querySelector('.hero-3d');
  const T = window.THREE;
  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let renderer = null;
  if (box && T) {
    try {
      renderer = new T.WebGLRenderer({ canvas: box.querySelector('canvas'), antialias: true, alpha: true, powerPreference: 'high-performance' });
    } catch (e) { renderer = null; }
  }
  if (renderer) {
    hero.classList.add('gl');
    try { start(); } catch (e) { hero.classList.remove('gl'); console.warn('3D cover off:', e); }
  }

  function start() {
    // ---------------------------------------------------------------- land: bit i set when Fibonacci point i is on land
    const N = 42000;
    const LAND = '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IaisBISHshIQVEpCUFkJCAolJaCsBISCshIUFEpCQFkJCAslJaCohISAshIQFEpCQFkJCAVlJSColISAshIQFkpCQFkJCAFlJSAolISAsBIQGkpKQFApCAFlJSAklISAshIQCspKQFAoCAFlJSAklIWAgFIQAspKQEgoCwEhJSA0lIWAgFAUAspKQEgoCwEhpSAUlIWAkFAUAkJKQEgoCgEBoSAElJWAkFAUAkJKQWgoCwEhoSgElJSA0FAUAgJKQQgoKwEhoSgEhJSAkFAUAkJCUQgoKQGhoSgEhJSCUBAQAkJCUQgIKQEhoSAEhISCEFBQAkJCUQgIKQWhISAEhISiEBBQAkJCUQgIKQUhICAEhIaiEBBQAkJCQAgICQUhoKAEhISiEBBQCkJAQAgIDUUhKKAEhIaQEBASCkJQQAkIDUUhKKAEhKCQEBASikJASQkIDSEhKCQEhKCQEBAaikJQSAkIQSEhKCQVhKCQEBCSAkJQSAkIQSEhICQVhYCQEhCKQkJQSAoIQSEhICQFhKCQEhCCQkJQSAoKQSUhKAQFhKCQFBSCQkpAaAoIQSElKASFhKCQFBSCSkJQKAoIQSEpKASFlKDQFBCCQlJAKAoIQSEpIASVlKDQFBCCQlJQKAoJQSEpIASFhIAQFBCCQlJACAopQSEpIASFpIAQFBCCQlJACAoJAaEoIBSFpIAQVFKCQlBACApJASEoIASFpAAQVFKCQlFAKApJASGoIAWFoAAQFJICQlBAKgpJASCoIAWFoABQFJICQlBBKgpBASAoBAWEoABUVJICQFABCgpBASAoBAWEoABUVIICQFABCgJBAaioBAWAoAJUFIICQFAICgBBAaioBAWAoAJUBIICUFAJCgBBBagoBAWAoAAUBIICUFAJCgBBBagIBAWAoAIUAIICUFEICgBBAagIBAWgoBIUAIIKUFEICgBBBagIBAWgohAUAIICUBEICkBBBSgABBWgohAUAIIKUBEICkBFAagABBWgohAUgIIKUBEICkBFISgAFBWgIhAUgIoCUBEoCkBFoSgAFBWgIhAUgIoCUAEoKkBFICgABQWgIhAUgIoCUAAIKkBFICgABQWgIhBUgIpCUAAqCkBFICgAFQWgAhBUgIpAUAAKCkBFIKgAFQWgABRUiIpAUAAKCkBFqKgAFQWgAFQUiIpQUAEqCkABqKgQFYGgQBQUgIpQUAEqCkABqCgQFaGgQhQUgIJQUCEqAkCBKCgAFaGgAlQUgAJRUSAqQkCFKCgABaGgAlSEgAJRUQAqQkGFKCgRBaKiQFSEiAJRUAIKRkGFqAgBBaKiABSEgApRUAIKRkWBKAgBBaKgBBSMggpREAIKREEBKAgBFaKgBBSMigJQEAIKREUJKBgBFaKgBBSMggJQEAIKRMEJKBgFBaAgBBSIghJQMAIqQMEJKBgFB6AgBBSIghJQMAIKQMEIKBAFJaBgBFSIghJQMAoOQEEIqBAFJaBgBBSAghBQMApKRMEIqBAFJaBiFBSAghBQIQpKQMEIKAAFJaBCFJSAghBQIQpKQMUIKAAFIaBCFJSAghFwIApKQMUoKAAFIaBAFJSAihBQAApCQIEoKAEVI6IAFJSAglBQAApCQIGoKAEFIaIAVJSAAlFQAApGQAEoKAEFIaIAFISAAlBQAgpCQAEoKAEFoKAAFIyAAlBQAgpCQAEoCAEFoKAAFISAAlBQAgpCQQEoGAEHoKAAFISAAlAQAgpAQQEoCAEFoKAEFISCAlAQAgpAQQEoCAEFoKAEFICCAlAQAgpAQQEoCAEFoCAEFIiCAlAQAgpAQQkoAAUFoCAEFICCAlEQAgpAQYkoAAUFoiAEFICCAlEACgpAQQgoEAUFoiAEFICCAlEACgpEQQgoAAUFoiAEFICCElEgCgpEQQgoAAUFogAUFICCEFAgCgpFQQgoAAUFogAUFICCEFAACgpFASgoAAUlokAUFIqCEFEACgpEgSgoAAUhoAAUFIoCEFEACkpEgSgoAAUhogAUFIoCUVEACkpEgSgoFAcgogAUFIoCUVAgCkJEASgoFAUgogAUlIoCUVAgCsBEASgoFAWiokAUlIoCUVAoCsBEASgoFAWioEAUgIgCUFAoCkREgSggFQWiokAUgIgCUFAoCkREgSgAFQWioFAUiIkCUUAoCkREgSgAEQWioFAUiIkCUUAqCkRAgSgAEQWigFAUiIgCUQAiCkRBoSgQEQWigFAUiIgCUQAiCkQBoSgQEQWiAEQUiIgCUSAiCkQBoSgQEQWiAEQUiIhCUSAiCkQBoCgQEQWiQEQUiApCcSAiCkQBiCgQEQWiQEQUiApAUSAiCkSBiCgQEYXiQEQUiApAUSAiCkSBiCgQFYSiQEQUiApRUSAiCsWBiCgQFYCiQEQUiAoRUSAqCEWBiCgQFYKiQEQUiAIRUSAqAEWBiCgQFSKiQFQUigIRUSAqBEWBiCgQFQKiQFQAigIRUSAqBEWBiCgQBQKiQFQIigIRUSAqBESBqCgUBQKiQFQIigIRUSAqBESBqBAUBQKiQFQIiAIRUSAKBESBqBAUBSKiQFQIiAIRMSgKBESBqBAQBSKiQBQIiAIRISgKBESBqBAQBSLiQBQIiAJRISAKBESBqBAQBSJCQBQIiAJRISAKRESBKBAQBSJCQBQIiAJRISAKRMSAKBAQBaJCQBQIiAJRICAKRISAKBAQBaJCQBSIiAFRICAKRIWAKBAQBaJCQBSIiAFRICAKRIWAKBARB6JAQBSICAFRICAKRIWAKBARA6JAQBSICgFRICAKRIGAKBARA6JAQBSICgFRICAGRIGAKBARAqJAQBSIAgFRICIGRIGAKBARAqJAQASIAgFRICIERIGAKBAVAqJAQAyIAgFRICIERIGACBAFAqJARAyIAgFRICIERIGACBAFAqJARAiAAgERIAIERIGAGBAFAqJARAiAAgERIAIERIGAGAAFAqJARAiAAgERAAoERIGAEAAFAiJABAiAAgERAAoERIGIEAAFAiIABAiAAgEhAAoERICIEAAFAiIABAiAAgAhAAIEQAAIEAAFAiIABAiAABEhAAIEQAAAEAABAmIABAiAABAgAAIEQAAIEAABAEAABAiBAAAgAAIEQAAIEAABAEAABAiAAAAgAAIAwAAIEAABAEAABACAABAgAAIAgAAIEAABAEAABACAABAgBAIAgAAIEAABIEAABACAARAgAAIAgAAIAAABIEAIBAAAARAgAAIAgBAIAAABIEAIBAAAARAAAAIAABAIAAAAIAAABAAAARAAAAIAABAIAAAAAAAABAAAABAAAAIAABAIAAAAIAAABAAAIBAAAAAAAAAIAAAAIAAABAAAIBAAAABAAAAIAAAAIAAABAAAABAAAABAAAAIAABAIAAACAAAIBAAAAQAAAAIAAAAIAAACAAAIBAAAABAAAAIAABAIAAACIAAABAAAABAAAAQAABAIAAAAIAAAAAAAABAAAAQAABAIAAAAIAAAAAAAABAAAAAAABAIAAAAIAAAAAAAABAAAAAAAFAAAAAAIAAAAAAAIBAAAAAAAFAIAAAAIAAAAAAAIBAAAAAAAFAAAAAAIAAAAAAAIBAAAAAAAEAAAAAAIAAAAAAAABAAAAAAAEAAAAAAIAAAAAAAgAAAAAAAAEAAAAEAIAAAAAAAgAAAAAAAAEAAAAEAAAAAAAAAgAAAAAAAAEAAAAEAAAAAAAAAgAAAAAAAAEAAAAEAAAAAAAAAgAAAAwAAAAAAAAEAAAAAAAAAgAAAAgAAAAAAAAEAAAAAAAAAgAAAAgAAAAAAAAEAAAAAAAAAAAAAAgAAAAAAAAEAAAAEAAAAAAAAAgAAQAAAAAAAAAAEAAAAAAAAAgAAAAgAAAAAAAAEAAAAAAAAAAAAAAgAAAAAAAAEAAAAEAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAgAAAAAAAAEAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAQAAAAAAAQAQAAACAAABCQAAISAEAICAlRKSEgBCQEgJSQEoISAkJISAlJKSElBCQklJSQkqISAkpKSAlpaSElBSTklJSQkqKS0lpKScl5aWktBSXktJSWlqKS2tpKS+t5aW1tByX1tLSXlpKS2tpaS+tpaW1vLyX19LyXl7Ky2t5eT8v5ef1/LSfl/Pzfn7Oz+/5eT0/5+f1/Lyfn/fzen5+z+/7+T0/7+f3/fye3/f3+35ez+/7ez0/7+/1/L2ev/fz+n7ez+/7eX8/7+///b2///f3/v7f//v/////////////';
    const bytes = Uint8Array.from(atob(LAND), (c) => c.charCodeAt(0));
    const rad = Math.PI / 180;
    const ecef = (lat, lon) => new T.Vector3(Math.cos(lat) * Math.cos(lon), Math.sin(lat), -Math.cos(lat) * Math.sin(lon));
    // the scene is built around the user (Chicago, where the authors work) at the top of the globe, +Y
    const home = ecef(41.88 * rad, -87.63 * rad);
    const north = new T.Vector3(0, 1, 0).sub(home.clone().multiplyScalar(home.y)).normalize();
    const toLocal = new T.Quaternion().setFromUnitVectors(home, new T.Vector3(0, 1, 0));
    const n2 = north.clone().applyQuaternion(toLocal);
    toLocal.premultiply(new T.Quaternion().setFromAxisAngle(new T.Vector3(0, 1, 0), Math.atan2(n2.x, -n2.z)));
    const pos = [];
    for (let i = 0; i < N; i++) {
      if (!((bytes[i >> 3] >> (i & 7)) & 1)) continue;
      const lat = Math.asin(1 - 2 * (i + 0.5) / N);
      const lon = ((180 * (1 + Math.sqrt(5)) * (i + 0.5)) % 360 - 180) * rad;
      const p = ecef(lat, lon).applyQuaternion(toLocal).multiplyScalar(1.0025);
      pos.push(p.x, p.y, p.z);
    }

    // ---------------------------------------------------------------- scene
    const scene = new T.Scene();
    const camera = new T.PerspectiveCamera(40, 1, 0.01, 400);
    camera.rotation.order = 'YXZ';
    const world = new T.Group();
    scene.add(world);
    const sun = new T.Vector3(0.75, 0.42, -0.5).normalize();
    const U = new T.Vector3(0, 1, 0);

    const vSphere = 'varying vec3 vN; varying vec3 vP; void main(){ vN = normalize(mat3(modelMatrix) * normal); vec4 w = modelMatrix * vec4(position, 1.0); vP = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }';
    const earth = new T.Mesh(new T.SphereGeometry(1, 128, 96), new T.ShaderMaterial({
      uniforms: { sun: { value: sun } },
      vertexShader: vSphere,
      fragmentShader: `uniform vec3 sun; varying vec3 vN; varying vec3 vP;
        void main(){
          vec3 N = normalize(vN), V = normalize(cameraPosition - vP);
          float mu = max(dot(N, V), 0.0);
          float day = smoothstep(-0.3, 0.75, dot(N, sun));
          vec3 col = mix(vec3(0.004, 0.012, 0.032), vec3(0.018, 0.07, 0.19), day);
          col += pow(1.0 - mu, 2.4) * mix(vec3(0.05, 0.15, 0.40), vec3(0.32, 0.64, 1.0), day);
          gl_FragColor = vec4(col, 1.0);
        }`,
    }));
    world.add(earth);

    const atmo = new T.Mesh(new T.SphereGeometry(1.07, 128, 96), new T.ShaderMaterial({
      uniforms: { sun: { value: sun } },
      vertexShader: vSphere,
      fragmentShader: `uniform vec3 sun; varying vec3 vN; varying vec3 vP;
        void main(){
          vec3 N = normalize(vN), V = normalize(cameraPosition - vP);
          float f = clamp(-dot(N, V) / 0.36, 0.0, 1.0);
          float day = 0.35 + 0.65 * smoothstep(-0.4, 0.8, dot(N, sun));
          gl_FragColor = vec4(vec3(0.36, 0.66, 1.0) * pow(f, 2.6) * day * 0.95, 1.0);
        }`,
      side: T.BackSide, blending: T.AdditiveBlending, transparent: true, depthWrite: false,
    }));
    world.add(atmo);

    const dotsGeo = new T.BufferGeometry();
    dotsGeo.setAttribute('position', new T.Float32BufferAttribute(pos, 3));
    const dots = new T.Points(dotsGeo, new T.ShaderMaterial({
      uniforms: { sun: { value: sun }, px: { value: 1 } },
      vertexShader: `uniform float px; uniform vec3 sun; varying float vA;
        void main(){
          vec4 w = modelMatrix * vec4(position, 1.0);
          vec3 N = normalize(w.xyz);
          float mu = dot(N, normalize(cameraPosition - w.xyz));
          vA = smoothstep(0.0, 0.3, mu) * (0.45 + 0.55 * smoothstep(-0.35, 0.6, dot(N, sun))) * (1.0 + 0.7 * smoothstep(0.82, 0.995, N.y));
          vec4 mv = viewMatrix * w;
          gl_PointSize = px * 4.2 / -mv.z;
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: `varying float vA;
        void main(){
          float d = length(gl_PointCoord - 0.5);
          if (d > 0.5) discard;
          gl_FragColor = vec4(vec3(0.62, 0.80, 1.0), smoothstep(0.5, 0.25, d) * vA);
        }`,
      transparent: true, depthWrite: false,
    }));
    world.add(dots);

    // stars, far away and slowly twinkling
    const starPos = [], starPh = [];
    let seed = 7;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let i = 0; i < 1600; i++) {
      const z = 2 * rnd() - 1, a = 2 * Math.PI * rnd(), r = Math.sqrt(1 - z * z);
      starPos.push(90 * r * Math.cos(a), 90 * z, 90 * r * Math.sin(a));
      starPh.push(rnd() * 6.28, 0.4 + rnd() * 1.6, 0.25 + 0.75 * rnd() ** 2);
    }
    const starGeo = new T.BufferGeometry();
    starGeo.setAttribute('position', new T.Float32BufferAttribute(starPos, 3));
    starGeo.setAttribute('ph', new T.Float32BufferAttribute(starPh, 3));
    const starMat = new T.ShaderMaterial({
      uniforms: { t: { value: 0 }, px: { value: 1 } },
      vertexShader: `attribute vec3 ph; uniform float t; uniform float px; varying float vA;
        void main(){ vA = ph.z * (0.7 + 0.3 * sin(t * ph.y + ph.x)); gl_PointSize = px * (0.9 + 1.6 * ph.z); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `varying float vA; void main(){ float d = length(gl_PointCoord - 0.5); if (d > 0.5) discard; gl_FragColor = vec4(1.0, 1.0, 1.0, vA * smoothstep(0.5, 0.1, d)); }`,
      transparent: true, depthWrite: false,
    });
    world.add(new T.Points(starGeo, starMat));

    // soft round glow, drawn once on a canvas
    const glowTex = (() => {
      const c = document.createElement('canvas'); c.width = c.height = 128;
      const g = c.getContext('2d'), gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
      gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.18, 'rgba(190,225,255,0.55)'); gr.addColorStop(0.5, 'rgba(120,180,255,0.12)'); gr.addColorStop(1, 'rgba(120,180,255,0)');
      g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
      return new T.CanvasTexture(c);
    })();
    const glow = (s, o, top) => { const m = new T.Sprite(new T.SpriteMaterial({ map: glowTex, blending: T.AdditiveBlending, transparent: true, depthWrite: false, depthTest: !top, opacity: o })); m.scale.set(s, s, 1); return m; };

    // satellites: a body, two solar wings and an antenna panel facing the Earth
    const mBody = new T.MeshStandardMaterial({ color: 0xe8edf4, metalness: 0.55, roughness: 0.32 });
    const mWing = new T.MeshStandardMaterial({ color: 0x2b5fd0, emissive: 0x0b2a6e, emissiveIntensity: 0.6, metalness: 0.35, roughness: 0.45 });
    const mAnt = new T.MeshStandardMaterial({ color: 0xc9d6e8, metalness: 0.2, roughness: 0.6 });
    const mFrame = new T.MeshStandardMaterial({ color: 0x9fb4d6, metalness: 0.6, roughness: 0.4 });
    const gBody = new T.BoxGeometry(0.016, 0.016, 0.022), gWing = new T.BoxGeometry(0.036, 0.0012, 0.017);
    const gAnt = new T.BoxGeometry(0.014, 0.003, 0.014), gBoom = new T.BoxGeometry(0.012, 0.0016, 0.0016);
    function makeSat() {
      const s = new T.Group();
      s.add(new T.Mesh(gBody, mBody));
      for (const k of [-1, 1]) {
        const w = new T.Mesh(gWing, mWing); w.position.x = k * 0.032; s.add(w);
        const b = new T.Mesh(gBoom, mFrame); b.position.x = k * 0.011; s.add(b);
      }
      const a = new T.Mesh(gAnt, mAnt); a.position.y = -0.0095; s.add(a);
      const h = glow(0.07, 0.35); s.add(h);
      return s;
    }
    scene.add(new T.AmbientLight(0x9fb6dc, 0.7));
    const sunLight = new T.DirectionalLight(0xffffff, 1.9); sunLight.position.set(-0.35, 0.75, 0.9); scene.add(sunLight);
    const rim = new T.DirectionalLight(0x8fc0ff, 0.9); rim.position.copy(sun); scene.add(rim);

    // orbits: great circles at an exaggerated height, each passing near the user, four satellites per orbit
    const RS = 1.24;
    const orbits = [[4, 18], [-11, 72], [15, 124], [-19, 163]].map(([off, head], k) => {
      // the orbit's closest point to the zenith is off degrees from it, crossing the sky towards heading head
      const h = head * rad, o = off * rad;
      const along = new T.Vector3(Math.sin(h), 0, -Math.cos(h));
      const side = new T.Vector3().crossVectors(new T.Vector3(0, 1, 0), along);
      const top = new T.Vector3(0, Math.cos(o), 0).addScaledVector(side, Math.sin(o));
      const ring = new T.LineLoop(new T.BufferGeometry().setFromPoints(Array.from({ length: 256 }, (_, i) => {
        const a = (i / 256) * 2 * Math.PI; return top.clone().multiplyScalar(Math.cos(a)).addScaledVector(along, Math.sin(a)).multiplyScalar(RS);
      })), new T.LineBasicMaterial({ color: 0x9cc4ff, transparent: true, opacity: 0.16, depthWrite: false }));
      world.add(ring);
      const sats = Array.from({ length: 8 }, (_, j) => { const s = makeSat(); world.add(s); return { s, ph: j * Math.PI / 4 + k * 0.37 }; });
      return { top, along, w: 0.085 + 0.012 * k, sats };
    });
    const allSats = orbits.flatMap((o) => o.sats.map((x) => ({ ...x, o })));


    // ---------------------------------------------------------------- the user terminals, a cluster on the ground, each in its own colour
    const groundTarget = (dx, dz) => new T.Vector3(dx, 1, dz).normalize();
    const UCOL = [0x5aaeff, 0xff9152, 0x34dcae, 0xffc93d, 0xf393c6, 0xa594ff, 0xff7373];
    const UOFF = [[0, 0], [0.052, 0.02], [-0.047, 0.03], [0.027, -0.05], [-0.032, -0.043], [0.074, -0.02], [-0.075, -0.006]];
    const NSRV = 3; // serving satellites per user
    const uts = UOFF.map(([dx, dz], i) => {
      const p = groundTarget(dx, dz).multiplyScalar(1.004), c = new T.Color(UCOL[i]);
      const g = glow(0.075, 0.8, true); g.material.color = c; g.position.copy(p); world.add(g);
      const core = glow(0.02, 1, true); core.position.copy(p); world.add(core);
      return { p, c, g, core, off: (i * 0.37) % 1 };
    });

    // ---------------------------------------------------------------- beams: one narrow cone per serving satellite and user, in the user's colour
    const coneGeo = new T.CylinderGeometry(0.0006, 1, 1, 40, 1, true).translate(0, -0.5, 0);
    const beamMat = (c) => new T.ShaderMaterial({
      uniforms: { op: { value: 0 }, col: { value: c } },
      vertexShader: 'varying float vY; void main(){ vY = uv.y; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: `uniform float op; uniform vec3 col; varying float vY;
        void main(){ float a = op * (0.26 * pow(vY, 1.4) + 0.05); gl_FragColor = vec4(mix(col, vec3(1.0), 0.35) * a, a); }`,
      blending: T.AdditiveBlending, transparent: true, depthWrite: false, side: T.DoubleSide,
    });
    const PER = 1.7, VEL = 0.42; // a copy of a stream reaches its user every PER seconds, all copies in step
    const links = uts.flatMap((u) => Array.from({ length: NSRV }, () => {
      const m = new T.Mesh(coneGeo, beamMat(u.c)); world.add(m);
      const pulses = [0, 1].map(() => { const g = glow(0.03, 0, true); g.material.color = u.c; world.add(g); return g; });
      return { u, m, pulses, sat: null, op: 0 };
    }));
    // inter-satellite links between the cooperating satellites
    const NCOOP = 6;
    const isl = Array.from({ length: NCOOP - 1 }, () => {
      const l = new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3()]),
        new T.LineDashedMaterial({ color: 0xbfdcff, dashSize: 0.008, gapSize: 0.012, transparent: true, opacity: 0, depthWrite: false }));
      world.add(l); return l;
    });

    // ---------------------------------------------------------------- labels that follow the scene
    const tagYou = box.querySelector('.tag-you'), tagSat = box.querySelector('.tag-sat');
    let featured = null;
    U.copy(uts[0].p);

    // ---------------------------------------------------------------- framing: the user sits low, below the text
    let W = 0, H = 0;
    const text = hero.querySelector('.hero-text');
    const view = { mx: 0, my: 0, tx: 0, ty: 0, k: 0 };
    const cam = { D: 1.5, yu: 0 };
    function layout() {
      W = box.clientWidth; H = box.clientHeight;
      if (!W || !H) return;
      const pr = Math.min(window.devicePixelRatio || 1, W < 700 ? 1.75 : 2);
      renderer.setPixelRatio(pr);
      renderer.setSize(W, H, false);
      const a = W / H;
      const hfov = (a < 0.8 ? 38 + 14 * a : Math.max(50, Math.min(64, 50 + (1.6 - a) * 8))) * rad;
      camera.fov = Math.min(80, 2 * Math.atan(Math.tan(hfov / 2) / a) / rad);
      camera.aspect = a;
      cam.D = a < 0.8 ? 1.4 : 1.5;
      const tb = text ? text.offsetTop + text.offsetHeight : H * 0.5;
      cam.yu = Math.min(H - 40, tb + (a < 0.8 ? 0.74 : 0.8) * (H - tb));
      camera.updateProjectionMatrix();
      dots.material.uniforms.px.value = pr * Math.min(1.25, Math.max(0.8, H / 900));
      starMat.uniforms.px.value = pr;
    }


    // ---------------------------------------------------------------- one frame at time t (seconds)
    const v1 = new T.Vector3(), v2 = new T.Vector3(), v3 = new T.Vector3(), q = new T.Quaternion(), up = new T.Vector3(0, -1, 0), basis = new T.Matrix4();
    const EL0 = 18 * rad, EL1 = 38 * rad;
    function draw(t) {
      world.rotation.y = 0.6 - t * 0.03;
      view.mx += (view.tx - view.mx) * 0.04; view.my += (view.ty - view.my) * 0.04;
      const k = Math.min(1, Math.max(0, -hero.getBoundingClientRect().top / Math.max(H, 1)));
      view.k += (k - view.k) * 0.12;
      const e = (15 + 14 * view.k) * rad;
      camera.position.set(0, 1 + cam.D * Math.sin(e), cam.D * Math.cos(e));
      const pitch = -e - Math.atan((1 - 2 * cam.yu / H) * Math.tan(camera.fov * rad / 2));
      camera.rotation.set(pitch + view.my * 0.025, view.mx * 0.04, 0);
      for (const x of allSats) {
        const a = x.ph + t * x.o.w;
        x.s.position.copy(x.o.top).multiplyScalar(Math.cos(a)).addScaledVector(x.o.along, Math.sin(a)).multiplyScalar(RS);
        const vel = v1.copy(x.o.top).multiplyScalar(-Math.sin(a)).addScaledVector(x.o.along, Math.cos(a)).normalize();
        const zen = v2.copy(x.s.position).normalize();
        x.s.quaternion.setFromRotationMatrix(basis.makeBasis(v3.crossVectors(zen, vel), zen, vel));
        const dy = x.s.position.y - 1, dist = Math.hypot(x.s.position.x, dy, x.s.position.z);
        x.el = Math.asin(dy / dist);
      }
      // the cooperating cluster: the satellites highest in the sky; each user is served by the closest of them
      const coop = allSats.filter((x) => x.el > EL0).sort((p, r) => r.el - p.el).slice(0, NCOOP);
      const fade = (x) => Math.min(1, Math.max(0, (x.el - EL0) / (EL1 - EL0)));
      let li = 0;
      for (const u of uts) {
        const near = coop.slice().sort((p, r) => p.s.position.distanceToSquared(u.p) - r.s.position.distanceToSquared(u.p)).slice(0, NSRV);
        let flash = 0;
        for (let j = 0; j < NSRV; j++, li++) {
          const L = links[li], x = near[j];
          const op = x ? fade(x) : 0;
          L.m.visible = op > 0.01;
          L.pulses.forEach((p) => { p.visible = false; });
          if (!L.m.visible) continue;
          const d = v1.copy(u.p).sub(x.s.position), len = d.length();
          L.m.position.copy(x.s.position);
          L.m.quaternion.copy(q.setFromUnitVectors(up, d.normalize()));
          L.m.scale.set(0.014, len, 0.014);
          L.m.material.uniforms.op.value = op;
          // copies of the stream leave each satellite at different times and arrive at the user together
          const tau = (t / PER + u.off) % 1; // fraction of the period since the last arrival
          for (let n = 0; n < 2; n++) {
            const rem = (1 - tau + n) * PER * VEL; // distance still to travel for the next arrivals
            const p = L.pulses[n];
            if (rem < len) { p.visible = true; p.position.copy(u.p).addScaledVector(d, -rem); p.material.opacity = 0.9 * op; }
          }
          flash = Math.max(flash, op * Math.exp(-tau * PER * 3.2));
        }
        u.g.material.opacity = 0.55 + 0.45 * flash;
        u.g.scale.setScalar(0.075 * (1 + 0.7 * flash));
      }
      // inter-satellite links along the cluster
      const chain = coop.slice().sort((p, r) => Math.atan2(p.s.position.z, p.s.position.x) - Math.atan2(r.s.position.z, r.s.position.x));
      isl.forEach((l, i) => {
        const a = chain[i], b = chain[i + 1];
        l.visible = !!(a && b);
        if (!l.visible) return;
        const p = l.geometry.attributes.position;
        p.setXYZ(0, a.s.position.x, a.s.position.y, a.s.position.z); p.setXYZ(1, b.s.position.x, b.s.position.y, b.s.position.z); p.needsUpdate = true;
        l.computeLineDistances();
        l.material.opacity = 0.35 * Math.min(fade(a), fade(b));
      });
      world.updateMatrixWorld();
      const sx = (p) => { v1.copy(p).applyMatrix4(world.matrixWorld).project(camera); return [(v1.x + 1) / 2 * W, (1 - v1.y) / 2 * H, v1.z]; };
      const [ux, uy] = sx(U);
      const dU = v2.copy(U).applyMatrix4(world.matrixWorld).distanceTo(camera.position);
      for (const x of allSats) {
        const dC = v1.copy(x.s.position).applyMatrix4(world.matrixWorld).distanceTo(camera.position);
        let f = Math.min(1, Math.max(0, (dC - 0.7) / 0.35));
        const [px, py] = sx(x.s.position), r0 = dC < dU ? 70 : 34;
        f *= Math.min(1, Math.max(0, (Math.hypot(px - ux, py - uy) - r0) / 60));
        x.s.scale.setScalar(Math.max(f, 1e-3)); x.s.visible = f > 0.01;
      }
      renderer.render(scene, camera);
      tagYou.style.transform = `translate(${(ux + 18).toFixed(1)}px, ${(uy - 34).toFixed(1)}px)`;
      const fits = (x) => { if (!x || fade(x) < 0.5 || !coop.includes(x)) return false; const [fx] = sx(x.s.position); return fx > W * 0.52 && fx < W - 360; };
      if (!fits(featured)) {
        if (tagSat.style.opacity !== '0') tagSat.style.opacity = '0';
        else featured = coop.find(fits) || null;
      }
      if (featured && fits(featured)) {
        const [fx, fy] = sx(featured.s.position);
        tagSat.style.transform = `translate(${(fx + 42).toFixed(1)}px, ${(fy - 11).toFixed(1)}px)`;
        tagSat.style.opacity = '1';
      }
    }

    // ---------------------------------------------------------------- run only while the cover is on screen
    let on = false, onScreen = true, t0 = performance.now(), tStill = 9;
    const loop = (now) => { if (!on) return; draw((now - t0) / 1000); requestAnimationFrame(loop); };
    const run = () => {
      const want = !still && onScreen && !document.hidden;
      if (want && !on) { on = true; requestAnimationFrame(loop); } else if (!want) on = false;
    };
    new IntersectionObserver(([e]) => { onScreen = e.isIntersecting; run(); }).observe(hero);
    document.addEventListener('visibilitychange', run);
    const heroRO = new ResizeObserver(() => { layout(); if (!on) draw(still ? tStill : (performance.now() - t0) / 1000); });
    heroRO.observe(box);
    hero.addEventListener('pointermove', (e) => {
      if (e.pointerType !== 'mouse') return;
      const r = hero.getBoundingClientRect();
      view.tx = ((e.clientX - r.left) / r.width - 0.5) * 2; view.ty = ((e.clientY - r.top) / r.height - 0.5) * 2;
    });
    renderer.domElement.addEventListener('webglcontextlost', () => { on = false; hero.classList.remove('gl'); });
    layout();
    draw(still ? tStill : 0);
    run();
  }
}
