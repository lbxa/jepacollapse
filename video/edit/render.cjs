// Assemble lossless slide frames and camera originals in one pass per take.
// Cache video-only segments so changes to the mix never re-encode the pictures.
const path = require('node:path');
const fs = require('node:fs');
const { spawnSync } = require('node:child_process');
const { parts, fps, pip, introFrames } = require('./shots.cjs');
const cache = path.resolve(__dirname,'../../.cache/presentation-video');
const video = path.resolve(__dirname,'..');

function ffmpeg(args) {
  const proc = spawnSync('ffmpeg', ['-hide_banner','-loglevel','error','-nostdin','-y',...args],
    {cwd:cache, stdio:'inherit'});
  if (proc.status !== 0) throw proc.error || Error('Video render failed');
}
const encode = (name, length) => [
  '-an','-frames:v',String(length),'-c:v','libx264','-threads','9','-preset','fast','-crf','15',
  '-profile:v','high','-level:v','4.1','-pix_fmt','yuv420p','-g','60','-fps_mode','cfr','-r',String(fps),
  '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv',
  '-video_track_timescale','90000',name+'.mp4'
];
const rgbToYuv = 'scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p';

function renderTake(part) {
  const inputs = [], graph = [];
  function source(filename,options=[]) {
    const id = inputs.length;
    inputs.push(['-threads','2',...options,'-i',filename]);
    return '['+id+':v:0]';
  }
  function still(name) {
    return source(name+'.png',['-framerate',String(fps)]);
  }
  const segments = part.clips.map(({id,n,duration}, i) => {
    if (n > duration) throw Error('Motion exceeds shot length: '+id);
    const label = '[slide'+i+']';
    const sequence = source(id+'-%03d.png',['-framerate',String(fps)]);
    graph.push(sequence+'trim=end_frame='+n+','+rgbToYuv+',setsar=1,'+
      'tpad=stop_mode=clone:stop='+(duration-n)+',settb=1/'+fps+',setpts=N'+label);
    return label;
  });
  graph.push(segments.join('')+'concat=n='+segments.length+':v=1:a=0,settb=1/'+fps+',setpts=N[stage]');
  let layers = 0, composite = '[stage]';
  function layer(foreground,x,y,options='') {
    const out = '[layer'+(++layers)+']';
    graph.push(composite+foreground+'overlay=x='+x+':y='+y+options+out);
    composite = out;
  }
  if (part.id === 'noga-part-1') {
    const [x,y,w,h] = JSON.parse(fs.readFileSync(path.join(cache,'placement.json')));
    const start = name => part.shift + Math.round(fps * part.shots.find(s=>s[1]===name)[0]);
    const movie = source('trajectory.mp4',['-stream_loop','-1']);
    graph.push(movie+'fps=30,scale='+w+':'+h+':flags=lanczos:out_color_matrix=bt709,'+
      'setsar=1,settb=1/30,setpts=N+'+start('pca')+'[pca]');
    layer('[pca]', x, y, ":enable='gte(n,"+start('pca')+")'");
    // Positions relative to the original 1440 × 810 movie, excluding its colour scale.
    const panels = [['reference',506,55],['sigreg',72,432],['svreg',506,432],['vicreg',940,55]];
    panels.forEach(([name,left,top],i) => {
      const first = start(name), count = start(panels[i+1]?.[0] || 'counts') - first;
      const label = '[accent'+i+']';
      graph.push(still('focus')+'format=yuva420p,tpad=stop_mode=clone:stop='+(count-1)+
        ',fade=t=in:s=0:n=7:alpha=1,fade=t=out:s='+(count-8)+':n=7:alpha=1,settb=1/30,setpts=N+'+first+label);
      layer(label,x+left,y+top,':eof_action=pass');
    });
  }
  const fade = part.fadeCameraIn
    ? ',fade=t=in:s='+part.pre+':n='+part.fadeCameraIn+':alpha=1'
    : part.fadeCameraOut
      ? ',fade=t=out:s='+(part.cameraFrames-1-part.fadeCameraOut)+':n='+part.fadeCameraOut+':alpha=1'
      : '';
  const shadow = still('shadow');
  if (fade) {
    graph.push(shadow+'format=yuva420p,tpad=stop_mode=clone:stop='+(part.cameraFrames-1)+fade+'[shadow]');
  }
  layer(fade ? '[shadow]' : shadow, pip.x-40, pip.y-40);
  const camera = source(path.join(video,part.id+'.mov'));
  graph.push(camera+'fps=30,trim=start_frame='+part.skip+',setpts=PTS-STARTPTS,crop='+part.crop+',scale='+pip.w+':'+pip.h+
    ':flags=lanczos,setsar=1,eq='+part.grade+',tpad=start_mode=clone:start='+part.pre+
    ':stop_mode=clone:stop=4,trim=end_frame='+part.cameraFrames+',settb=1/30,setpts=N[face]');
  graph.push(still('matte')+'alphaextract[alpha]');
  graph.push('[face][alpha]alphamerge'+fade+'[portrait]');
  layer('[portrait]',pip.x,pip.y,':eof_action=pass');
  if (parts.find(take => take.speaker === part.speaker) === part) {
    graph.push(still(part.speaker)+'format=yuva420p,tpad=stop_mode=clone:stop=125,'+
      'fade=t=in:s='+(part.pre+3)+':n=10:alpha=1,fade=t=out:s=108:n=15:alpha=1[name]');
    layer('[name]',pip.x,pip.y,':eof_action=pass');
  }
  console.log('Rendering',part.id,part.length,'frames');
  ffmpeg([...inputs.flat(),'-filter_complex_threads','5','-filter_complex',graph.join(';'),
    '-map',composite,...encode(part.id,part.length)]);
}

const ids = process.argv.slice(2);
if (!ids.length || ids.includes('intro')) {
  ffmpeg(['-framerate',String(fps),'-i','intro-%03d.png','-vf',rgbToYuv,...encode('intro',introFrames)]);
}
for (const part of parts) {
  if (!ids.length || ids.includes(part.id)) renderTake(part);
}
