// Render only the frames that move. Long holds and the unmodified PCA movie
// are conformed separately so capture speed never affects the cut.
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { pathToFileURL } = require('node:url');
const { chromium } = require('playwright');
const { parts, pip, introFrames } = require('./shots.cjs');

const root = path.resolve(__dirname, '../..');
const deck = path.join(root, 'presentation/presentation.html');
const cache = path.join(root, '.cache/presentation-video');
fs.mkdirSync(cache, {recursive: true});
const velocity = () => execFileSync(path.join(root,'baselines/.venv/bin/python'),
  [path.join(__dirname,'velocity.py')], {maxBuffer: 8000000}).toString('base64');

async function portraitAssets(browser) {
  const page = await browser.newPage({viewport:{width:pip.w+80, height:pip.h+80}});
  await page.evaluate(p => {
    const box = document.createElement('div');
    Object.assign(box.style, {
      position: 'absolute', left:'40px', top:'40px', width:p.w+'px', height:p.h+'px',
      borderRadius:p.radius+'px', background:'#fff',
    });
    document.body.append(box);
  }, pip);
  await page.screenshot({path:path.join(cache,'matte.png'),omitBackground:true,
    clip:{x:40, y:40, width:pip.w, height:pip.h}});
  await page.evaluate(() => {
    const box = document.querySelector('div');
    box.style.boxShadow = '0 5px 24px rgba(12,40,37,.13), 0 1px 5px rgba(12,40,37,.1)';
    box.style.outline = '2px solid white';
  });
  await page.screenshot({path:path.join(cache,'shadow.png'),omitBackground:true});
  for (const speaker of new Set(parts.map(p => p.speaker))) {
    await page.evaluate(label => {
      const box = document.querySelector('div');
      Object.assign(box.style, {
        boxShadow:'none', outline:'none', boxSizing:'border-box', color:'#fff',
        background:'linear-gradient(transparent 61%,rgba(8,22,20,.64))',
        font:'500 21px "Helvetica Neue",Helvetica,sans-serif', display:'flex',
        alignItems:'end', padding:'14px 18px', textShadow:'0 1px 4px rgba(0,0,0,.22)',
      });
      box.textContent = label;
    }, speaker);
    await page.screenshot({path:path.join(cache,speaker+'.png'),omitBackground:true,
      clip:{x:40, y:40, width:pip.w, height:pip.h}});
  }
  // A viewport screenshot after resizing can repeat part of the border.
  // Draw the PCA outline at the exact overlay size, independent of the page.
  const focus = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = 382;
    canvas.height = 374;
    const pen = canvas.getContext('2d');
    pen.lineWidth = 3;
    pen.strokeStyle = '#17695f';
    pen.globalAlpha = .88;
    const inset = pen.lineWidth / 2;
    pen.roundRect(inset, inset, canvas.width - pen.lineWidth, canvas.height - pen.lineWidth, 16 - inset);
    pen.stroke();
    return canvas.toDataURL('image/png').split(',')[1];
  });
  fs.writeFileSync(path.join(cache,'focus.png'),Buffer.from(focus,'base64'));
  await page.close();
}

async function capture(browser, shots, preview) {
  const page = await browser.newPage({viewport:{width:1920,height:1080}, offline:true});
  page.on('pageerror', err => { throw err; });
  const cdp = await page.context().newCDPSession(page);
  await page.goto(pathToFileURL(deck).href+'#5', {waitUntil:'domcontentloaded'});
  await page.addStyleTag({path:path.join(__dirname,'recording.css')});
  for (const file of ['flow.js','motion.js']) await page.addScriptTag({path:path.join(__dirname,file)});
  await page.evaluate(async () => {
    await document.fonts.ready;
    await document.querySelector('#rankSlide img').decode();
  });
  for (const shot of shots) {
    const {id,n} = shot;
    const box = await page.evaluate(([id,flow]) => recording.cue(id,flow),
      [id,id === 'intro' ? velocity() : null]);
    if (id === 'pca') {
      const movie = await page.evaluate(() => document.querySelector('#pcaMovie').src.split(',')[1]);
      fs.writeFileSync(path.join(cache,'trajectory.mp4'),Buffer.from(movie,'base64'));
      fs.writeFileSync(path.join(cache,'placement.json'),JSON.stringify(box));
      console.log('Movie inset',box);
    }
    const captureFrame = async frame => {
      const {data} = await cdp.send('Page.captureScreenshot', {format:'png', optimizeForSpeed:true});
      fs.writeFileSync(path.join(cache,frame+'.png'), Buffer.from(data,'base64'));
    };
    if (preview) {
      await page.evaluate(([n, intro]) => {
        for (let i = 1; i < n; i++) recording.next(intro);
      }, [n,id === 'intro']);
      await captureFrame('check-'+id);
    } else {
      for (let f = 0; f < n; f++) {
        if (f > 0) await page.evaluate(intro => recording.next(intro),id === 'intro');
        await captureFrame(id+'-'+String(f).padStart(3,'0'));
      }
    }
    console.log('Rendered',id);
  }
  await page.close();
}

async function main() {
  const browser = await chromium.launch({channel:'chrome',headless:true,
    args:['--disable-background-timer-throttling','--force-color-profile=srgb','--disable-background-networking']});
  try {
    const groups = [{id:'intro',clips:[{id:'intro',n:introFrames}]},...parts];
    const ids = process.argv.slice(2).filter(s=>!s.startsWith('--'));
    const shots = groups.filter(g => !ids.length || ids.includes(g.id));
    await portraitAssets(browser);
    await Promise.all(shots.map(part => capture(browser,part.clips,process.argv.includes('--check'))));
  } finally {
    await browser.close();
  }
}
main().catch(err => { console.error(err); process.exitCode=1; });
