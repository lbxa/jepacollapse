// Cues refer to source MOV time. Preserve the audio offset recorded by each camera.
const fps = 30;
const frames = seconds => Math.round(seconds * fps);
const pip = { x: 1552, y: 792, w: 320, h: 240, radius: 20 };
const introFrames = 108;
const parts = [
  {
    id: 'george', speaker: 'George', end: 2878 / fps, fadeCameraOut: 6,
    crop: '600:450:300:178', grade: 'gamma=1.14:contrast=1.035:saturation=0.93',
    // [time, shot ID, length of motion before holding the final image]
    shots: [
      [0, 'problem', 0.6],
      [7.57, 'encoder', 0.5],
      [15.42, 'shortcut', 0.5],
      [21.04, 'examples', 0.6],
      [24.03, 'complete', 1.4],
      [27.33, 'dimensional', 1.4],
      [32.63, 'average', 1.4],
      [42.77, 'pool', 1.9],
      [58.63, 'pooled', 1.9],
      [63.07, 'batch', 2.2],
      [68.7, 'slices', 1.5],
      [73.73, 'direction', 0.84],
      [77.4, 'floor', 0.46],
      [82.0, 'loophole', 1.5],
      [89.07, 'component', 0.5],
      [93.17, 'measure', 0.75],
    ],
  },
  {
    // "Starting with PCA" begins at 2.90. Keep five live frames before
    // the first syllable and ten frames of the title alone before that.
    id: 'noga-part-1', speaker: 'Noga', start: 82 / fps, end: 33.8,
    lead: 10 / fps, fadeCameraIn: 6,
    crop: '824:618:212:94', grade: 'gamma=1.095:contrast=1.025:saturation=0.92',
    shots: [
      [0, 'measuring', 0],
      [3.43, 'pca', 0],
      [12.4, 'reference', 0.4],
      [16.9, 'sigreg', 0.4],
      [19.83, 'svreg', 0.4],
      [25.9, 'vicreg', 0.4],
      [29.3, 'counts', 0.45],
    ],
  },
  {
    id: 'noga-part-2', speaker: 'Noga', end: 58.9, lead: 0.13,
    crop: '890:668:144:48', grade: 'gamma=1.08:contrast=1.025:saturation=0.92',
    shots: [
      [0, 'spectra', 0],
      [0.8, 'singular', 0.5],
      [24.3, 'rank', 0.5],
      [41.17, 'spread', 0.5],
      [56.4, 'all', 0.5],
    ],
  },
  {
    id: 'lucas-hjepa', speaker: 'Lucas', end: 43.1,
    crop: '660:496:322:190', grade: 'gamma=1.04:contrast=1.025:saturation=0.98',
    shots: [
      [0, 'jepa', 1.1],
      [18.67, 'hierarchy', 1.2],
      [37.23, 'zeta', 0.6],
    ],
  },
  {
    // Cut after "Thank you", before Lucas reaches for the camera.
    id: 'lucas-last', speaker: 'Lucas', start: 37 / fps, end: 509 / fps,
    fadeCameraOut: 10, hold: 56,
    crop: '660:496:318:184', grade: 'gamma=1.04:contrast=1.025:saturation=0.98',
    shots: [
      [0, 'results', .75],
      [2.47, 'pooledScores', .5],
      [6.24, 'zetaScores', .5],
      [9.1, 'hierarchyScores', .5],
      [13.1, 'closing', .6],
    ],
  },
];
for (const part of parts) {
  part.pre = frames(part.lead || 0);
  part.skip = frames(part.start || 0);
  part.shift = part.pre - part.skip;
  part.cameraFrames = part.shift + frames(part.end);
  part.length = part.cameraFrames + (part.hold || 0);
  const cuts = part.shots.map(([at],i) => i === 0 ? 0 : frames(at) + part.shift);
  cuts.push(part.length);
  part.clips = part.shots.map(([,id,motion], i) => ({
    id, n: frames(motion) + 1, duration: cuts[i+1] - cuts[i],
  }));
}
module.exports = { fps, frames, parts, pip, introFrames };
