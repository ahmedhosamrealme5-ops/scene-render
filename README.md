# scene-render

Frame renderer for the 2D drawing pipeline used by the channel. Python + Pillow + numpy,
no GPU. Every frame is drawn from scratch at 2x supersampling (2160x3840) and downsampled
to 1080x1920, then encoded with ffmpeg.

## Files

- `render.py` - the renderer. One scene for now (`hall`), animated by time, so the same
  code produces a still or a sequence.
- `.github/workflows/render.yml` - benchmark workflow. Runs on `ubuntu-latest`: one still
  frame, then 3 seconds at 24 fps, prints the timings and uploads the frame and the clip
  as a build artifact.

## Run locally

```
pip install pillow numpy
python render.py --scene hall --frames 1 --out out/one
python render.py --scene hall --frames 72 --fps 24 --out out/seq --encode out/seq.mp4
```

`out/times.json` holds the per-frame wall times and the encode time.

## Notes

- 2x supersampling is what makes a frame look clean; it is also what makes it expensive.
- Nothing is cached between frames, so the timings are the true cost of one frame.
- A full video is thousands of frames. Long renders should be split per scene, because a
  runner has about 14 GB of disk.
