# Course fixtures

The files here come from the course repository, not from a run of this project.
They are the prepared images and the recorded clip that the Module 2 judge is
tested on, so that everyone judges the same bytes.

| File | What it is | Reference verdict |
| --- | --- | --- |
| `judge-fixtures/02-first-image.png` | The telescope on snow under the stars, from lesson 1.2 | `PASS` |
| `judge-fixtures/2b_gift_under_stars.webp` | Everything the brief asks for, and Emma | `RETRY` |
| `judge-fixtures/h100_k01_illustration.png` | A signature in the bottom-right corner | `RETRY` |
| `judge-fixtures/h100_k01_clip.mp4` | The recorded clip the replay returns | not judged |

A reference verdict is a label, and a label can be wrong too. The judge is
measured against these labels in Module 2, and the question is how often it
agrees with them, not whether the labels are right.

## Where they come from

DataTalks.Club, Production AI Agents for Generative Media, at commit
`67c19295cdcb6466e1c44b9ad912951b91333dc5`, in
`02-multi-agent-media-workflows/assets/judge-fixtures/`.

The course repository is MIT licensed, Copyright (c) 2026 Nebius and
DataTalks.Club, so these files are MIT licensed under the same terms. They are
copied here so that the judge runs against the same bytes on every machine,
and the hashes are:

| File | sha256 |
| --- | --- |
| `02-first-image.png` | `6dd0a6ff2029a4fe9289130e000b64dc1cf3b36c74e725dae9397666979edac1` |
| `2b_gift_under_stars.webp` | `478fc9866749604deccc268c8d8c11326a05c8a85855ad718498bb15a949d2ee` |
| `h100_k01_clip.mp4` | `dd74c9729baaa3fe8e64ee4706192f6192c362b959e9ed05bc78dd036f29944a` |
| `h100_k01_illustration.png` | `0d9b435063485c6170f45245753d280dfefc9c25a0ae06529d86f719824a00c3` |
