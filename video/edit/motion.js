// The presentation runs normally, except that its clock advances by one
// output frame at a time. This keeps the SVG transitions smooth on export.
const recording = (() => {
  const $ = selector => document.querySelector(selector);
  const group = selector => Array.from(document.querySelectorAll(selector));
  let time = 0, id = 0, flow;
  const tasks = new Map(), starts = new WeakMap();
  function schedule(action, delay) {
    tasks.set(++id, { action, at: time + delay });
    return id;
  }
  window.setTimeout = (fn, delay = 0) => schedule(fn, delay);
  window.requestAnimationFrame = fn => schedule(fn, 1000/30);
  window.cancelAnimationFrame = id => tasks.delete(id);
  performance.now = () => time;
  function refresh() {
    for (const animation of document.getAnimations()) {
      if (!starts.has(animation)) {
        starts.set(animation, time);
        animation.pause();
      }
      const elapsed = time - starts.get(animation);
      animation.currentTime = elapsed;
      if (elapsed >= animation.effect.getComputedTiming().endTime) animation.finish();
    }
  }
  function tick() {
    time += 1000/30;
    for (const [key, task] of tasks) {
      if (task.at <= time + 0.001) {
        tasks.delete(key);
        task.action(time);
      }
    }
    refresh();
  }
  function settle() {
    for (let i = 0; i < 90; i++) tick();
  }
  function cover(data) {
    const header = $('h1');
    const title = header.innerText.trim();
    const lines = title.split(/\s+in a JEPA on\s+/);
    if (lines.length === 2) {
      const highlight = document.createElement('span');
      highlight.textContent = lines[1];
      header.replaceChildren(lines[0], document.createElement('br'), 'in a JEPA on',
        document.createElement('br'), highlight);
    }
    flow = coverFlow(data);
    for (let i = 0; i < 40; i++) flow();
    // Make the first frame useful even as a thumbnail.
    header.classList.remove('fade');
  }
  function decorateRank() {
    const slide = $('#rankSlide');
    for (const [x, w, center] of [[135,442,384],[577,445,830],[1022,443,1277]]) {
      const veil = document.createElement('div');
      veil.className = 'plot-veil';
      Object.assign(veil.style, {left:x+'px', width:w+'px', top:'118px', height:'530px'});
      const line = document.createElement('div');
      line.className = 'plot-line';
      Object.assign(line.style, {left:(center-37)+'px', width:'74px', top:'113px'});
      slide.append(veil, line);
    }
  }
  function rankFocus(active) {
    group('.plot-veil').forEach((el,i) => el.style.opacity = active < 0 || i === active ? 0 : .44);
    group('.plot-line').forEach((el,i) => el.style.opacity = i === active ? 1 : 0);
  }
  function fitResults() {
    // Leave the lower right clear for Lucas. Keep the deck's horizontal
    // scales and text sizes, tightening just the vertical spacing.
    for (const [i,svg] of group('.active .results svg').entries()) {
      svg.setAttribute('viewBox', '0 0 ' + svg.viewBox.baseVal.width + ' 250');
      const items = Array.from(svg.children);
      for (const node of items.slice(1)) {
        const y = Number(node.getAttribute('y'));
        const row = Math.round((y-80)/66);
        const bar = node.tagName === 'rect';
        node.setAttribute('y', 67 + 53 * row + (bar ? -15 : 8));
        if (bar) node.setAttribute('height', 30);
        node.dataset.row = row;
      }
      svg.animate([{opacity:.2,transform:'translateY(8px)'},{opacity:1,transform:'none'}],
        {duration:420,delay:i < 2 ? 0 : 110,fill:'backwards',easing:'ease-out'});
    }
  }
  function resultFocus(focus) {
    for (const svg of group('.active .results svg')) {
      const alpha = svg.dataset.score.endsWith('Alpha');
      for (const node of svg.children) {
        const row = node.dataset.row;
        const label = node.tagName === 'text' && node.getAttribute('x') === '0';
        const active = focus === 'zeta' ? !alpha || label : !row || focus === row;
        node.style.opacity = !focus || active ? 1 : .55;
      }
    }
  }
  function emphasise(selector, opacity) {
    for (const node of group(selector)) {
      node.style.transition = 'opacity .43s ease';
      node.style.opacity = opacity;
    }
  }
  function cue(name, data) {
    settle();
    switch (name) {
      case 'intro':
        show(0);
        cover(data);
        break;
      case 'problem':
        show(1);
        for (const node of group('.active > svg > g > text').slice(-3)) {
          node.classList.add('shortcut');
          node.style.opacity = 0;
        }
        break;
      case 'encoder':
        emphasise('.collapse-examples, .collapse-controls', .45);
        break;
      case 'shortcut': emphasise('.shortcut', 1); break;
      case 'examples':
        emphasise('.collapse-examples, .collapse-controls', 1);
        break;
      case 'complete': setCloud(1); break;
      case 'dimensional': setCloud(2); break;
      case 'average': setCloud(3); break;
      case 'pool': show(2); break;
      case 'pooled': setPool('pooled'); break;
      case 'batch':
        $('.active').classList.add('compare');
        group('#pooledBars rect').forEach((bar,i) => {
          const end = bar.getAttribute('width');
          bar.style.transition = 'none';
          bar.setAttribute('width', 0);
          setTimeout(() => {
            bar.style.transition = 'width .65s cubic-bezier(.2,.7,.2,1)';
            bar.setAttribute('width', end);
          }, 350 + i * 95);
        });
        break;
      case 'slices': show(3); break;
      case 'direction': {
        const bar = group('#sliceSvg rect[fill=transparent]')[5];
        bar.dispatchEvent(new MouseEvent('click'));
        break;
      }
      case 'floor': {
        const bar = group('#sliceSvg rect[fill=transparent]')[5];
        bar.dispatchEvent(new MouseEvent('click'));
        bar.dispatchEvent(new MouseEvent('mouseleave'));
        break;
      }
      case 'loophole': setSlices('loophole'); break;
      case 'component': emphasise('#sliceSvg .projections', .58); break;
      case 'measure':
        show(4);
        $('.active h2').animate([{opacity:.12,transform:'translateY(14px)'},{opacity:1,transform:'none'}],
          {duration:550, easing:'ease-out'});
        break;
      case 'measuring': show(4); break;
      case 'pca': {
        show(5);
        const v = $('#pcaMovie');
        v.pause();
        settle();
        const rect = v.getBoundingClientRect();
        return [rect.x,rect.y,rect.width,rect.height].map(Math.round);
      }
      case 'reference': case 'sigreg': case 'svreg': case 'vicreg': break;
      case 'counts': $('.pca-counts').classList.add('compare'); break;
      case 'spectra': show(6); decorateRank(); break;
      case 'singular': rankFocus(0); break;
      case 'rank': rankFocus(1); break;
      case 'spread': rankFocus(2); break;
      case 'all': rankFocus(-1); break;
      case 'jepa': show(7); break;
      case 'hierarchy': setHjepaStage(2); break;
      case 'zeta': $('.active').classList.add('result'); break;
      case 'results': show(8); fitResults(); break;
      case 'pooledScores': resultFocus('1'); break;
      case 'zetaScores': resultFocus('zeta'); break;
      case 'hierarchyScores': resultFocus('3'); break;
      case 'closing': resultFocus(null); break;
      default: throw Error(name);
    }
    refresh();
  }
  return { cue, next(intro) { tick(); if (intro) flow(); } };
})();
