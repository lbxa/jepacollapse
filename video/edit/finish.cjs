// Conform source-time captions, track markers and 48 kHz PCM to the same
// frame boundaries as the picture edit. Only the final mux encodes AAC.
const fs = require('node:fs');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { parts, fps, introFrames } = require('./shots.cjs');
const score = require('./music.cjs');
const cache = path.resolve(__dirname, '../../.cache/presentation-video');
const video = path.resolve(__dirname,'..');
const filename = 'Representation Collapse - Final';
const rate = 48000, frameSamples = rate / fps;

function convert(args,input) {
  execFileSync('ffmpeg',['-hide_banner','-v','error','-y',...args],{
    cwd:cache, input, stdio:['pipe','ignore','inherit'],
  });
}

// The original D add9 opening rings into the quieter continuous accompaniment.
function opening() {
  const length = introFrames * frameSamples;
  const samples = new Float32Array(length*2);
  const notes = [[0,146.83,0.55,-.20],[.11,220,.32,.25],[.51,369.99,.22,-.28],[.85,659.25,.11,.27]];
  for (const [when,hz,gain,pan] of notes) {
    for (let i = Math.floor(when*rate); i < length; i++) {
      const t = i/rate - when;
      const angle = t * 2 * Math.PI * hz;
      const attack = (1 - Math.exp(-32*t)) ** 2;
      const tail = Math.min(1, (length-i) / (rate*.82));
      const env = gain * attack * Math.exp(-1.3*t) * tail**2;
      const note = Math.sin(angle) + .49*Math.sin(1.0019*angle) +
        Math.exp(-2.2*t)*(.38*Math.sin(2*angle)+.18*Math.sin(3.003*angle));
      samples[i*2] += (1-pan)*note*env*.15;
      samples[i*2+1] += (1+pan)*note*env*.15;
    }
  }
  convert(['-f','f32le','-ar',String(rate),'-ac','2','-i','pipe:0','-c:a','pcm_s24le','intro.wav'],
    Buffer.from(samples.buffer));
}

// Mono dialogue measured separately for each mic before stereo duplication.
const trimSettings = {
  'george': [4.3, .016],
  'noga-part-1': [11.8, .11],
  'noga-part-2': [8.7, .035],
  'lucas-hjepa': [9, .28],
  'lucas-last': [7.6, .22],
};
function mix(part) {
  const [gain,fade] = trimSettings[part.id];
  const count = part.length * frameSamples;
  const filters = [
    'aresample=48000:first_pts=0','aformat=sample_fmts=fltp:channel_layouts=mono',
    'highpass=f=75','equalizer=f=3000:t=q:w=0.9:g=1.3','volume='+gain+'dB',
    'agate=threshold=0.0045:ratio=1.45:attack=4:release=120:range=0.42',
    'acompressor=threshold=0.19:ratio=1.6:attack=12:release=115:knee=2.3',
    'aresample=192000','alimiter=limit=0.775:attack=5:release=75:level=false:latency=1',
    'aresample=48000',
  ];
  if (part.id === 'noga-part-1') {
    // One keyboard click in the silent gap before the PCA slide.
    filters.push("volume=0.02:enable='between(t,4.15,4.72)'");
  }
  filters.push('afade=t=out:st='+(part.end-fade)+':d='+fade,
    'atrim=start_sample='+(part.skip*frameSamples),'asetpts=PTS-STARTPTS','afade=t=in:d=0.005',
    'adelay='+(part.pre*frameSamples)+'S:all=1','apad=whole_len='+count,'atrim=end_sample='+count,
    'pan=stereo|c0=c0|c1=c0');
  convert(['-i',path.join(video,part.id+'.mov'),'-map','0:a:0','-af',filters.join(','),
    '-c:a','pcm_s24le',part.id+'.wav']);
}

const pad = (n,d=2) => String(n).padStart(d,'0');
// MP4 muxers can enable the sole subtitle track even with disposition 0.
// Clear just that track's enabled flag so it stays selectable in QuickTime.
function captionsOffByDefault(file) {
  const mp4 = fs.readFileSync(file);
  function *boxes(start, end, type) {
    for (let p=start; p+8<=end;) {
      const size = mp4.readUInt32BE(p);
      if (size < 8 || p+size > end) throw Error('Unexpected MP4 box size');
      if (mp4.toString('ascii',p+4,p+8) === type) yield [p+8, p+size];
      p += size;
    }
  }
  const [moov] = boxes(0,mp4.length,'moov');
  for (const track of boxes(...moov, 'trak')) {
    const [media] = boxes(...track,'mdia');
    const [[handler]] = boxes(...media,'hdlr');
    if (mp4.toString('ascii',handler+8,handler+12) !== 'sbtl') continue;
    const [[header]] = boxes(...track, 'tkhd');
    const flags = header+3;
    if (mp4[flags] & 1) {
      const dest = fs.openSync(file,'r+');
      try { fs.writeSync(dest, Buffer.of(mp4[flags] & ~1), 0, 1, flags); }
      finally { fs.closeSync(dest); }
    }
  }
}
function milliseconds(stamp) {
  const [hh,mm,ss,ms] = stamp.split(/[:,]/).map(Number);
  return ((hh*60+mm)*60+ss)*1000 + ms;
}
function offsetTime(stamp, frames) {
  const value = milliseconds(stamp) + Math.round(1000*frames/fps);
  return pad(Math.floor(value/3600000))+':'+pad(Math.floor(value/60000)%60)+':'+
    pad(Math.floor(value/1000)%60)+','+pad(value%1000,3);
}
const chapters = {
  problem: 'The problem', pool: 'Preventing VICReg collapse with pooling',
  slices: 'SVReg’s loophole', measure:'Measuring collapse',
  pca:'PCA of trained encoders', spectra:'Dimensional and scale collapse',
  jepa:'From JEPA to H-JEPA',
  results:'Our best results',
};
function conform() {
  const markers = [[0,'Representation collapse in a JEPA on Active Matter']];
  let offset = introFrames;
  const captions = [];
  for (const part of parts) {
    const srt = fs.readFileSync(path.join(__dirname,part.id+'.srt'),'utf8');
    for (const block of srt.trim().split(/\n\s*\n/)) {
      const [,timing,...lines] = block.split('\n');
      const [from,to] = timing.split(' --> ').map(milliseconds);
      if (to <= part.skip*1000/fps || from >= part.end*1000) continue;
      captions.push([captions.length+1,timing.replace(/\d+:\d+:\d+,\d+/g,
        t=>offsetTime(t,offset+part.shift)),...lines].join('\n'));
    }
    for (const clip of part.clips) {
      if (chapters[clip.id]) markers.push([offset,chapters[clip.id]]);
      offset += clip.duration;
    }
  }
  const names = ['intro',...parts.map(p=>p.id)];
  for (const ext of ['mp4','wav']) {
    fs.writeFileSync(path.join(cache,ext+'.ffconcat'), 'ffconcat version 1.0\n'+
      names.map(name => 'file '+name+'.'+ext+'\n').join(''));
  }
  const dry = execFileSync('ffmpeg',['-v','error','-f','concat','-i','wav.ffconcat',
    '-ac','1','-ar','8000','-f','f32le','pipe:1'],{cwd:cache,maxBuffer:32*1024*1024});
  const speech = new Float32Array(dry.buffer,dry.byteOffset,dry.length/4);
  convert(['-f','f32le','-ar',String(rate),'-ac','2','-i','pipe:0','-c:a','pcm_s24le','music.wav'],
    score(speech));
  const chapterData = markers.map(([start,name],i)=>[
    '[CHAPTER]','TIMEBASE=1/'+fps,'START='+start,'END='+(markers[i+1]?.[0]??offset),'title='+name,
  ].join('\n')).join('\n');
  fs.writeFileSync(path.join(cache,'chapters.ffmeta'),';FFMETADATA1\n'+chapterData+'\n');
  fs.writeFileSync(path.join(video,filename+'.en.srt'),captions.join('\n\n')+'\n');
  convert(['-f','concat','-i','mp4.ffconcat','-f','concat','-i','wav.ffconcat',
    '-i',path.join(video,filename+'.en.srt'),'-f','ffmetadata','-i','chapters.ffmeta',
    '-i','music.wav','-filter_complex','[1:a][4:a]amix=inputs=2:normalize=0:duration=first[mix]',
    '-map','0:v:0','-map','[mix]','-map','2:s:0','-map_chapters','3','-map_metadata','3',
    '-metadata','title='+markers[0][1],'-metadata','artist=Lucas, Noga and George',
    '-metadata:s:a:0','language=eng','-metadata:s:s:0','language=eng',
    '-metadata:s:s:0','handler_name=English','-disposition:s:0','0',
    '-c:v','copy','-c:a','aac','-b:a','224k','-ar','48000','-c:s','mov_text',
    '-movflags','+faststart',filename+'.mp4']);
  captionsOffByDefault(path.join(cache,filename+'.mp4'));
  fs.renameSync(path.join(cache,filename+'.mp4'),path.join(video,filename+'.mp4'));
  console.log('Exported',offset,'frames,',captions.length,'cues,',markers.length,'chapters.');
}

if (!process.argv.includes('--mux-only')) {
  opening();
  parts.forEach(mix);
}
conform();
