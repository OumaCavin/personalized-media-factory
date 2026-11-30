# The assets of the run

These are files the run produced. They are in the repository so that a reader
can look at what was made instead of taking the measurements on trust.

| File | What it is |
| --- | --- |
| `contact-sheet.png` | The ten frames that were animated, one per origin, in the order of `data/origins.csv` |
| `o01/illustration.png` | The illustration Sana drew for Nyeri, 512x512 |
| `o01/first_frame.png` | The frame that was fed to the clip model, 832x480 |
| `o01/clip.mp4` | The animation itself, 832x480, 121 frames at 24 fps, 5.04 s |
| `o01/clip-frames.png` | The first, the middle and the last frame of that clip, so the animation can be seen without playing it |

The other nine clips, the other nine illustrations and the other nine first
frames are in the run directory on the cluster. The metrics file lists all ten
clips with a byte count and a sha256 each, and the ten files match those
hashes.

## What the assets say about the run

The clip is a real animation and not a still with a file extension. `ffprobe`
reads it as H.264, 832x480, 24 frames per second, 121 frames, 5.041667
seconds, which is exactly the video configuration the metrics file records.
The three frames cut out of it show the leaves moving and the mist changing.

One of the ten origins came out with black bars down both sides. Sana
composed Nyeri in portrait inside the 512x512 canvas it was given, padding
the sides with black, and the crop to the clip's shape kept the padding: 107
pixels on the left and 126 on the right of the first frame. The other nine
illustrations fill the canvas edge to edge and have no bars at all.

That is one asset in ten, and it is a defect of the illustration stage rather
than of the animation: the illustration was asked for in a square and then
cropped into a landscape frame, so a portrait composition cannot fill it. The
crop now cuts the padding off before it takes the frame, on the axis the crop
keeps, so a picture with a dark sky keeps its sky and only a solid bar is
cut. That change came after this run, so the card in this directory is the
one the run made, and a later run of the same origins draws the same
illustrations and comes out without the bars.
