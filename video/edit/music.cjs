// Score for the presentation. The four notes in the title are D3, A3, F#4, E5.
// The two outside voices move slowly while the inner parts carry the motif.
const {fps, parts, introFrames} = require('./shots.cjs');
const rate = 48000, tau = Math.PI * 2;
const hz = midi => 440 * 2 ** ((midi - 69) / 12);
const smooth = x => x <= 0 ? 0 : x >= 1 ? 1 : x*x*(3-2*x);

const chords = {
  D:  [50, 57, 62, 66, 69, 76],
  D6: [50, 57, 59, 64, 66, 74],
  DF: [42, 50, 57, 64, 66, 69],
  Bm: [47, 54, 57, 62, 66, 73],
  G:  [43, 50, 59, 62, 66, 69],
  GA: [43, 50, 57, 59, 62, 74],
  Em: [52, 59, 62, 66, 67, 71],
  A:  [45, 52, 59, 61, 64, 69],
  As: [45, 52, 57, 62, 64, 71],
};

// Fraction of phrase, voice in the chord, relative touch.
const figures = {
  air:   [[.46, 4, .28], [.73, 3, .22]],
  rise:  [[0, 0, .62], [.028, 1, .41], [.115, 3, .33], [.205, 5, .20], [.67, 4, .25]],
  echo:  [[0, 1, .51], [.13, 3, .38], [.44, 4, .29], [.69, 3, .20]],
  fall:  [[0, 2, .47], [.047, 4, .28], [.33, 3, .30], [.57, 1, .30]],
  open:  [[0, 0, .65], [.067, 2, .35], [.53, 4, .31], [.68, 3, .24]],
  still: [[0, 1, .42], [.27, 2, .32], [.76, 3, .27]],
  high:  [[0, 3, .40], [.075, 5, .22], [.37, 4, .22], [.62, 2, .33]],
  turn:  [[0, 1, .48], [.05, 3, .30], [.35, 2, .34], [.61, 3, .25], [.70, 4, .18]],
  land:  [[0, 0, .58], [.036, 1, .42], [.15, 3, .29], [.32, 5, .19]],
};

function timing() {
  const cue = {};
  let frame = introFrames;
  for (const part of parts) {
    for (const clip of part.clips) {
      cue[clip.id] = frame / fps;
      frame += clip.duration;
    }
  }
  cue.end = frame / fps;
  return cue;
}

function arrangement(c) {
  // The score follows speech and picture edits. Each line starts a new section.
  return [
    [1.05,'D','air'], [c.encoder,'G','echo'], [c.shortcut,'Bm','fall'],
    [c.examples,'DF','still'], [c.dimensional,'GA','open'], [c.average,'Em','fall'],
    [c.average+5,'As','still'],
    [c.pool-.18,'D','rise'], [c.pool+7.7,'G','fall'], [c.pooled,'D6','turn'],
    [c.batch,'A','still'],
    [c.slices-.22,'Bm','open'], [c.direction+.8,'G','echo'],
    [c.loophole,'DF','fall'], [c.component-.5,'As','still'],
    [c.measure,'GA','high'], [c.measuring+.03,'D','rise'],
    [c.reference-.8,'D6','fall'], [c.sigreg-.18,'Bm','echo'],
    [c.svreg+.32,'G','open'], [c.vicreg-.2,'As','turn'],
    [c.spectra-.25,'D','rise'], [c.spectra+7.7,'DF','still'], [c.spectra+15.6,'G','fall'],
    [c.rank-.35,'Bm','high'], [c.rank+7.9,'A','echo'],
    [c.spread-.37,'GA','open'], [c.spread+7.6,'Em','still'], [c.all-2,'As','echo'],
    [c.jepa-.14,'D','rise'], [c.jepa+6.6,'G','echo'], [c.jepa+13,'A','fall'],
    [c.hierarchy-.12,'Bm','turn'], [c.hierarchy+6.45,'DF','still'],
    [c.hierarchy+12.6,'G','fall'], [c.zeta-.75,'As','still'], [c.results-3.45,'D','land'],
    [c.results-.16,'G','open'], [c.zetaScores,'D6','echo'], [c.hierarchyScores+2,'As','turn'],
    [c.end-2.23,'D','land'],
  ];
}

function play(out, start, duration, midi, level, pan, pad) {
  const begin = Math.round(start*rate), stop = Math.min(out.length/2, begin+Math.round(duration*rate));
  const step = tau*hz(midi)/rate, beat = pad ? 1.00125 : 1.0019;
  const decay = Math.exp(-1.04/rate), rise = Math.exp(-24/rate), colour = Math.exp(-2.2/rate);
  const release = pad ? 1.55 : .25;
  let envelope = 1, transient = 1, partial = 1;
  for (let i=begin,k=0; i<stop; i++,k++) {
    const phase = k*step;
    const tail = smooth((stop-i)/(rate*release));
    let tone, side;
    if (pad) {
      const swell = smooth(k/(rate*1.36)) * (.93+.07*Math.sin(k*1.32/rate+pan*4));
      const a = Math.sin(phase), b = Math.sin(phase*beat+.32);
      tone = swell * (.65*a+.35*b+.10*Math.sin(phase*2));
      side = swell * .15 * (b-a);
    } else {
      const attack = (1-transient)**2;
      const base = Math.sin(phase)+.49*Math.sin(phase*beat);
      const bell = .38*Math.sin(phase*2)+.18*Math.sin(phase*3.003);
      tone = envelope * attack * (base + partial*bell);
      side = 0;
      envelope *= decay;
      transient *= rise;
      partial *= colour;
    }
    out[2*i] += (tone*(1-pan)+side) * level*tail;
    out[2*i+1] += (tone*(1+pan)-side) * level*tail;
  }
}

// Four non-coincident reflection times and a damped feedback path give
// the sparse notes a small stereo room. Dry voices bypass it entirely.
function room(out) {
  const lines = [1877,2341,2903,3371].map(n => new Float32Array(n));
  const state = new Float32Array(4);
  for (let i=0; i<out.length/2; i++) {
    const l=out[2*i], r=out[2*i+1];
    for (let j=0; j<4; j++) state[j] += .23*(lines[j][i%lines[j].length]-state[j]);
    const [a,b,c,d] = state;
    lines[0][i%1877] = l + .385*(a+b+c+d);
    lines[1][i%2341] = r + .385*(a-b+c-d);
    lines[2][i%2903] = l + .385*(a+b-c-d);
    lines[3][i%3371] = -r + .385*(a-b-c+d);
    out[2*i] += .108*(a+c-d);
    out[2*i+1] += .108*(b+d-c);
  }
}

// Measure the dry narration in 10 ms windows. Look ahead before a consonant
// and ease back over a pause. The very small gain range avoids syllable pumping.
function automate(out, speech, c) {
  const lifts = [
    [c.pool-.10,2.4], [c.slices-.15,1.8], [c.measure,1.7], [c.measuring+.24,2.9],
    [c.pca+.85,1.9], [c.spectra-.06,2.3], [c.rank-.32,1.7], [c.spread-.25,1.7],
    [c.jepa+.08,3.2], [c.hierarchy+.10,2.1], [c.results-.04,2.3], [c.end-1.75,3],
  ];
  const step = rate/100, meter = new Float32Array(Math.ceil(out.length/(2*step)));
  for (let k=0; k<meter.length; k++) {
    let energy=0;
    for (let i=0; i<80; i++) energy += (speech[k*80+i]||0)**2;
    meter[k] = smooth((Math.sqrt(energy/80)-.006)/.038);
  }
  let prev=0, voice=0;
  for (let k=0; k<meter.length; k++) {
    const t = k/100;
    let peak = 0;
    for (let i=k-3; i<=k+16; i++) peak = Math.max(peak,meter[i]||0);
    voice += (peak-voice)*(peak > voice ? .17 : .023);
    let db = -2.7*voice;
    for (const [center,gain] of lifts) db += gain*Math.exp(-(((t-center)/.86)**2));
    const end = smooth((c.end-t)/1.15);
    const target = end * 10**(db/20);
    for (let i=0; i<step && k*step+i<out.length/2; i++) {
      const gain = prev+(target-prev)*(i+1)/step;
      out[2*(k*step+i)] *= gain;
      out[2*(k*step+i)+1] *= gain;
    }
    prev = target;
  }
}

module.exports = function score(speech) {
  const cue = timing(), phrases = arrangement(cue);
  const out = new Float32Array(2*Math.round(rate*cue.end));
  const levels = [.0109,.0085,.0050,.0048], pans = [-.07,.23,-.36,.33];
  phrases.forEach(([start,chord,figure],n) => {
    const length = (phrases[n+1]?.[0] ?? cue.end)-start;
    const notes = chords[chord];
    for (let j=0; j<4; j++) {
      play(out,start-.32,length+1.60,notes[j],levels[j],pans[j],true);
    }
    for (const [position,index,touch] of figures[figure]) {
      const pan = [-.12,.23,-.30,-.24,.22,.33][index];
      play(out,start+position*length,6.5,notes[index],touch*.052,pan,false);
    }
  });
  room(out);
  automate(out,speech,cue);
  return Buffer.from(out.buffer);
};
