// The menu shows where you are: the link of the section in view is bold and bright, the others are gray, and a
// thin line glides from link to link, both when a link is clicked and while the page scrolls. On phones, where
// the links are hidden, the middle of the bar shows only the name of the section in view, which slides up to
// the next name as the page scrolls, and a sideways swipe turns to the next or previous section.
(() => {
  const strip = document.querySelector('.top .links');
  if (!strip) return;
  const links = [...strip.querySelectorAll('a[href^="#"]')];
  const secs = links.map((a) => document.querySelector(a.getAttribute('href')));
  const bar = document.querySelector('.top');
  const reduce = matchMedia('(prefers-reduced-motion: reduce)');
  const line = document.createElement('span');
  line.className = 'ind';
  line.setAttribute('aria-hidden', 'true');
  strip.append(line);
  strip.classList.add('spy');
  const here = document.createElement('span'); // phones: the name of the section in view
  here.className = 'here';
  here.setAttribute('aria-hidden', 'true');
  const hereT = document.createElement('span');
  hereT.className = 'here-t';
  here.append(hereT);
  strip.after(here);

  let cur = -1; // index of the current link, -1 on the cover
  let lock = -1, lockUntil = 0; // after a click, the clicked link stays current until the page gets there

  function place(jump) {
    if (cur < 0) { line.classList.remove('on'); return; }
    const a = links[cur];
    if (jump) line.style.transition = 'opacity 0.3s, background-color 0.3s'; // appear in place, no glide
    line.style.width = `${a.offsetWidth}px`;
    line.style.transform = `translateX(${a.offsetLeft}px)`;
    if (jump) { void line.offsetWidth; line.style.transition = ''; }
    line.classList.add('on');
  }

  function setHere(i) {
    const text = i >= 0 ? links[i].dataset.label || links[i].textContent : '';
    if (here.dataset.text === text) return;
    here.dataset.text = text;
    if (hereT.getAnimations) hereT.getAnimations().forEach((a) => a.cancel());
    const animate = !!hereT.animate && !reduce.matches && here.offsetParent !== null;
    const slideIn = () => { if (animate && text) hereT.animate([{ opacity: 0, transform: 'translateY(70%)' }, { opacity: 1, transform: 'none' }], { duration: 320, easing: 'cubic-bezier(0.32, 0.72, 0, 1)' }); };
    if (!animate || !hereT.textContent) { hereT.textContent = text; slideIn(); return; }
    const out = hereT.animate([{ opacity: 1, transform: 'none' }, { opacity: 0, transform: 'translateY(-70%)' }], { duration: 150, easing: 'ease-in', fill: 'forwards' });
    out.finished.then(() => {
      if (here.dataset.text !== text) return; // a newer section took over
      hereT.textContent = text;
      out.cancel();
      slideIn();
    }, () => {});
  }

  function setCur(i) {
    if (i === cur) return;
    const appear = cur < 0;
    cur = i;
    setHere(i);
    links.forEach((a, k) => (k === i ? a.setAttribute('aria-current', 'location') : a.removeAttribute('aria-current')));
    strip.classList.toggle('has-cur', i >= 0); // on the cover no link is current and none is grayed
    place(appear);
    if (i >= 0 && strip.scrollWidth > strip.clientWidth + 1) { // keep the link in view when the menu scrolls sideways
      const a = links[i];
      strip.scrollTo({ left: Math.max(0, a.offsetLeft - (strip.clientWidth - a.offsetWidth) / 2), behavior: reduce.matches ? 'auto' : 'smooth' });
    }
  }

  function spy() {
    const top = bar.offsetHeight;
    if (lock >= 0) {
      const s = secs[lock];
      if (performance.now() < lockUntil && s && Math.abs(s.getBoundingClientRect().top - top) > 2) return;
      lock = -1;
    }
    const y = top + innerHeight * 0.35; // a section is current once its top passes 35% of the screen
    let i = -1;
    secs.forEach((s, k) => { if (s && s.getBoundingClientRect().top <= y) i = k; });
    if (i >= 0 && innerHeight + scrollY >= document.documentElement.scrollHeight - 2) i = secs.length - 1; // page end
    setCur(i);
  }

  let queued = false;
  const onScroll = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; spy(); });
  };
  addEventListener('scroll', onScroll, { passive: true });
  addEventListener('scrollend', spy);
  links.forEach((a, k) => a.addEventListener('click', () => {
    lock = k;
    lockUntil = performance.now() + 1800;
    setCur(k);
    setTimeout(spy, 1850); // settle on the section in view if the page could not get there
  }));
  for (const ev of ['wheel', 'touchstart']) addEventListener(ev, () => { lock = -1; }, { passive: true });

  // Phones: a sideways swipe turns to the next section (swipe left) or the previous one (swipe right), like turning
  // a page: the page slides out, jumps to the section, and the section slides in. Swipes that start on the maps,
  // the sliders or anything that scrolls sideways (tabs, wide tables) are left to those; on a chart only a quick
  // flick turns the page, so a slow drag still moves the chart's readout. Swipes from the screen edges (the
  // browser's own back and forward) and swipes on a zoomed-in page are ignored.
  const phone = matchMedia('(max-width: 640px)');
  const panes = [...document.querySelectorAll('header.hero, section.band, footer.foot')];
  const NO_SWIPE = '.map, input, select, textarea, [data-noswipe]';
  const scrollsSideways = (el) => {
    for (let n = el; n && n !== document.body; n = n.parentElement) {
      const o = getComputedStyle(n).overflowX;
      if ((o === 'auto' || o === 'scroll') && n.scrollWidth > n.clientWidth + 1) return true;
    }
    return false;
  };
  let t0 = null, turning = false;

  function nudge(dir) { // nothing further this way: a small bounce
    if (reduce.matches || !document.body.animate) return;
    for (const p of panes) {
      const r = p.getBoundingClientRect();
      if (r.bottom > 0 && r.top < innerHeight) p.animate([{ transform: 'none' }, { transform: `translateX(${-14 * dir}px)` }, { transform: 'none' }], { duration: 320, easing: 'ease-out' });
    }
  }

  function turn(dir) {
    if (turning) return;
    const to = cur + dir; // -1 is the cover
    if (to < -1 || to >= secs.length || (to >= 0 && !secs[to])) { nudge(dir); return; }
    const go = () => {
      const top = to < 0 ? 0 : secs[to].getBoundingClientRect().top + scrollY - bar.offsetHeight;
      scrollTo({ top: Math.max(0, top), behavior: 'instant' });
      if (to >= 0) { lock = to; lockUntil = performance.now() + 1800; }
      setCur(to);
    };
    if (reduce.matches || !document.body.animate) { go(); return; }
    turning = true;
    const shift = 36 * dir;
    const outs = panes.map((p) => p.animate([{ transform: 'none', opacity: 1 }, { transform: `translateX(${-shift}px)`, opacity: 0 }], { duration: 150, easing: 'ease-in', fill: 'forwards' }));
    const done = () => {
      go();
      panes.forEach((p, k) => {
        outs[k].cancel();
        p.animate([{ transform: `translateX(${shift}px)`, opacity: 0 }, { transform: 'none', opacity: 1 }], { duration: 340, easing: 'cubic-bezier(0.32, 0.72, 0, 1)' });
      });
      turning = false;
    };
    outs[0].finished.then(done, done);
  }

  addEventListener('touchstart', (e) => {
    t0 = null;
    if (!phone.matches || e.touches.length !== 1) return;
    if (window.visualViewport && visualViewport.scale > 1.01) return;
    const t = e.touches[0];
    if (t.clientX < 24 || t.clientX > innerWidth - 24) return;
    const el = e.target instanceof Element ? e.target : e.target.parentElement;
    if (!el || el.closest(NO_SWIPE) || scrollsSideways(el)) return;
    t0 = { x: t.clientX, y: t.clientY, time: performance.now(), sy: scrollY, flickOnly: !!el.closest('.plot') };
  }, { passive: true });
  addEventListener('touchmove', (e) => { if (t0 && e.touches.length !== 1) t0 = null; }, { passive: true });
  addEventListener('touchcancel', () => { t0 = null; }, { passive: true });
  addEventListener('touchend', (e) => {
    if (!t0) return;
    const t = e.changedTouches[0], dx = t.clientX - t0.x, dy = t.clientY - t0.y;
    const dt = performance.now() - t0.time;
    const ok = Math.abs(dx) >= 60 && Math.abs(dy) <= Math.abs(dx) * 0.5 && Math.abs(scrollY - t0.sy) < 30 && dt < (t0.flickOnly ? 320 : 800);
    t0 = null;
    if (ok) turn(dx < 0 ? 1 : -1);
  }, { passive: true });
  addEventListener('resize', () => place(true));
  if (document.fonts) document.fonts.ready.then(() => place(true));
  spy();
})();
