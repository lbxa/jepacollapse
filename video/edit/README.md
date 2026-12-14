# Presentation edit

`video/Representation Collapse - Final.mp4` runs for 4:10.667 at 30 fps (7,520 frames). It includes all nine main slides, one chapter per slide, and an optional English caption track. The adjacent SRT has the same timings. The earlier eight-slide review cut is separate.

George finishes on “collapse” over the transition slide. Half a second later, Noga starts with “Starting with PCA.” Her first take uses a source in-point of 82 frames and ten frames of lead time. All later overlays and captions follow that edit.

Slide 9 starts at 3:53.067. Lucas’s last take runs from source frame 37 through 508. The recording leaves room for his camera below the four charts. His camera fades out at “Thank you” and the results hold for another 56 frames while the final chord fades.

The opening chord continues into a soft instrumental score in `music.cjs`. Chord changes follow the slide cues in `shots.cjs`. The music dips under speech and rises gently at handoffs. To remix the score with the cached narration and pictures, run `node video/edit/finish.cjs --mux-only`.

## Rebuild

From the project root, use Node.js with Playwright available to Node, Google Chrome, FFmpeg with libx264, and the existing Baselines Python environment with h5py. If Playwright is installed in a separate tools folder, set `NODE_PATH` to its `node_modules` directory.

```sh
node video/edit/capture.cjs
node video/edit/render.cjs
node video/edit/finish.cjs
```

Capture reads the HTML deck and the validation velocity field named in `velocity.py`. It runs in an offline browser. The title animation follows that field. The PCA movie comes directly from the deck. `recording.css` affects the recording only.

## Revise a section

The shot times in `shots.cjs` and the five source SRTs use the original MOV timelines. `motion.js` advances the deck and its animations. The cached segments in `.cache/presentation-video/` let you change one speaker without re-encoding the others. To replace the pictures behind Lucas with a revised slide 9, run

```sh
node video/edit/capture.cjs lucas-last
node video/edit/render.cjs lucas-last
node video/edit/finish.cjs --mux-only
```

The same commands accept `george`, `noga-part-1`, `noga-part-2`, `lucas-hjepa` or `intro` for the first two steps. Omit `--mux-only` when changing audio or durations. The final step rebuilds the chapter and subtitle timing from the shot list.
