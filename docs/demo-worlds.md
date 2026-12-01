# Demo worlds

Packaged worlds live in `worlds/<id>/v<N>/`; the viewer loads the newest, or `?v=N` to pin one. Only `9lY7iZl1KbI` is committed. Every other world folder is
git-ignored (`/worlds/*` in `.gitignore`, KAN-89) because each one adds 40–220 MB to the repo history for good.
Share them outside git: copy the folder from the GPU box or a teammate into `worlds/`. Then
`cd web && npm i && npm run dev` and open `http://localhost:5173/w/<id>`. `web/public/worlds` is a symlink to
the repo-root `worlds/`.

A world folder needs only what the viewer loads: `manifest.json`, `video.mp4`, `thumbs.jpg/json`,
`s0/cameras.json` and `s0/world.rad`, plus the S5 bounds and people files when present.
`pipeline/s9_package.py` builds the folder. Sources, frames and the training `world.ply` stay in `work/`.

Versions: v1 is the hackathon build. v2/v3 were rebuilt on 2026-11-29 with the `refine` preset (splat-quality.md) and the people fixes in people-pipeline.md.

| ID | Title | In git | Notes |
|---|---|---|---|
| `9lY7iZl1KbI` | Misty forest path | yes | No people. G2 alignment PSNR 27.6 / SSIM 0.89 (KAN-30) |
| `2PBXchYQdao` | Modern living room | no | No people. v2: `refine` preset |
| `CEl6P5wo6ro` | Dark hallway | no | No people. v2: 8:46–9:46 (60 s), `refine`, people masked out and not added back. **Failed reconstruction** (blurry renders: dark stone chamber, crowd, YouTube compression); keep v1 |
| `CThxyXWWqA0` | Hilltop overlook | no | 10 people, holo layer |
| `SJZnVmv_8Ns` | Snowy ridge traverse | no | 1 person |
| `evADsZV13gc` | Cathedral nave | no | 6 people |
| `h357f076SRw` | Mossy forest trail | no | No people (v1's "person" was a red trail marker SAM matched). v2: `refine`, `--no-people` |
| `IMG_6713` | Study room 360 | no | 1 person |
| `IMG_6714` | Study room walkaround | no | No people |
| `IMG_6716` | Lounge chair spin | no | 3 people. v2: `refine`. v3: v2 + S6b glitch filter (before track linking) |
| `IMG_6719` | Meeting room corner | no | 5 people |
| `IMG_6722` | Fourth floor hallway | no | v1: 5 people. v2: `refine` + track linking, 4 people |
| `IMG_6723` | Hallway hangout | no | 3 real people; v1's 17 were duplicates and figures in a poster. v2: `refine` + track linking + S6b's steady-frame minimum |

**What the carousel shows (KAN-93).** The landing and `/unavailable` carousels list the world folders that are
actually on *your* machine: every `worlds/<folder>/v<N>/manifest.json` (newest `N` per folder). This list comes from `/worlds-index.json`, which
`web/vite.config.ts` serves in dev (re-read on every request, so a copied-in world appears on refresh) and writes into
the build. Each card links to `/w/<folder>`, which the viewer resolves to the newest `worlds/<folder>/v<N>/` (`/w/<folder>?v=2` pins a version). Any folder name
works, including `IMG_*` uploads and renamed copies such as `IMG_6719000`.

- **Order:** the `ORDER` list at the top of `web/src/carousel.ts`, by folder name. Folders not in it follow,
  alphabetically; listed names with no folder are skipped.
- **Cover:** for an 11-character YouTube id, YouTube's 1280×720 `maxresdefault.jpg`; otherwise (or when YouTube has
  no maxres cover) a frame at 0.5 s of the world's own `video.mp4`. No `thumb.jpg` is needed.
- **No title or credit on the cards:** we don't reliably know each video's name, so a card is just its cover and
  link. (`web/public/gallery.json`, the old hand-curated list, was removed.)
- **Left out:** `worlds/test/` (the G1 fixture), folders without a `v<N>/manifest.json`, and an alternate build such as
  `2PBXchYQdao-atlas` when the folder named for its `youtubeId` also exists.

**Landing and /unavailable (KAN-88).** No new videos are processed for the demo. The landing form opens `/w/<id>`
only if `<id>` is one of the worlds on disk; any other valid link goes to `/unavailable` ("The GPU cluster is
unavailable"). To add a world, copy its folder into `worlds/` (not committed).

### Checking spatial audio in desktop Chrome

Open a world with an audible soundtrack and use headphones. Click the viewer to enable sound and capture the mouse. Ride-along uses the original stereo mix. Face along the recorded path and strafe right with D. The soundtrack should move toward the left ear. Turn around in place and the bearing should reverse. Press R to return to the recorded camera and restore the original mix. Seek to another time and repeat. Audio follows the master video through pauses, seeks, and loops. Unreconstructed intervals use the original mix.

The whole soundtrack is one source at the current recorded camera. The first half metre away blends from stereo into directional audio. Distance does not reduce the volume. CDN video files must permit anonymous CORS access from the viewer origin.
