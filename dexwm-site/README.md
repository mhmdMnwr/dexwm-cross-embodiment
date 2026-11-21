# DexWM presentation site

Two pages about the DexWM reproduction (cross-embodiment world model for dexterous hands),
built with Next.js 16, React Three Fiber and three.js:

- **`/` - the scroll story** (no text except the names of the hands). The opening plays by itself, then the scroll
  position drives every animation, forwards and backwards: the Ability Hand and the XHand arrive in a lab, point and
  touch fingertips (the touch lights both hands up and the lab falls away into 3D space), dissolve into the 50 points
  the model sees, the points form the graph network that trains (real validation loss, predictions settling onto the
  truth), the trained model plans a push (40 imagined futures, the best one chosen, then executed), a new hand - the
  Allegro Hand, never seen in training - is introduced, turns into points like the others, and the same model drives it
  to the goal; the three hands end together, turning in place.
- **`/report`** - the earlier scroll-driven report with text and figures.

## Preview

![Scroll story opening — Ability Hand and XHand](../docs/screenshots/01-hero-hands.png)

| Surface-to-Points Dissolve | Contact Graph & Training |
| :---: | :---: |
| ![Dissolve into 50 canonical points](../docs/screenshots/02-point-cloud-dissolve.png) | ![DPI-Net contact graph and loss curve](../docs/screenshots/03-graph-training.png) |

| MPC Candidate Planning | Interactive Report (`/report`) |
| :---: | :---: |
| ![MPC planning with 40 imagined futures](../docs/screenshots/04-mpc-planning.png) | ![Interactive report overview](../docs/screenshots/07-report-overview.png) |

## Run it

```bash
npm install
npm run dev          # http://localhost:3000
# or a production build
npm run build && npm start
```

**Scroll story controls:** scroll (or swipe) to move through it; down / right / space / page down = play to the end of the
next scene, up / left = back one scene, the dots on the right jump to a scene, Home / End, F = full screen.
`/?t=40` opens at story second 40 (useful for rehearsing one scene).

**If the 3D view does not start** ("Error creating WebGL context"): the browser has WebGL switched off, usually after
its graphics process crashed. Quit the browser completely and reopen it (Chrome: `chrome://restart`); if it persists, turn
on "Use graphics acceleration when available". The page shows this hint instead of crashing, and replaces the 3D canvas by
itself if the GPU context is lost mid-session. For presenting, use the production build (`npm run build && npm start`):
the dev server rebuilds the 3D canvas on every hot reload, which is heavy for a laptop GPU.

**Report:** scroll, or use the left and right arrow keys, to move between sections. The bottom timeline jumps to a section.

## What is on screen

- **Hand models:** Allegro Hand and Shadow Hand from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  (`vendor/menagerie`, BSD and Apache-2.0 licences, see the LICENSE files there). Meshes are the original CAD exports.
- **Motion:** the recorded runs of the experiments, which used the Ability Hand and the XHand. For every frame the
  palm pose and the closure of each finger are carried over to the stand-in hand (Ability Hand → Allegro,
  XHand → Shadow), and each run is shifted so the stand-in touches the box when the real hand started pushing.
- **Boxes, predictions, numbers:** real simulator output and the trained model's predictions (epoch 54 checkpoint).

## What the scroll story shows

- **Hands:** Ability Hand and XHand meshes from the robot descriptions used to train the model; the Allegro Hand
  from MuJoCo Menagerie. The 50 points per hand are the exact canonical points the model was trained on.
- **Training scene:** real recorded pushes from the training set (as points), the real validation loss curve.
- **Testing and unseen-hand scenes:** recorded MPC runs of the trained model (epoch 54) in the simulator, with 40 of the
  candidate futures the planner imagined in each cycle and the plan it chose. The Allegro Hand was never in the
  training data.
- **Surfaces:** each hand has a texture baked in Blender (Cycles): ambient occlusion in grooves, joints and recesses
  (red channel) and a fine roughness pattern that follows the surface (green channel). Parts are baked separately,
  because the fingers move; contact shading between parts comes from the real-time ambient occlusion pass.
  Files: `public/film/hd/{ability,xhand,allegro}.glb` (same parts and geometry as before, plus texture coordinates)
  and `*_orm.webp` (1024 px).
- **Image:**
  - The network, contact links, loss curve and planner outlines are drawn with real line widths (instanced quads), not 1 px WebGL lines.
  - Dust drifts in the lab air (only where the lab is visible), and a soft light pool sits on the 3D grid under the hands.
  - The camera breathes very slightly, and the fingertip pads have a rubber sheen.
  - Post-processing: ambient occlusion, bloom, AgX tone mapping with a light contrast and saturation lift, vignette, SMAA and faint grain.
  - None of this changes the story's timing, poses or data.
- **Lab background:** Poly Haven HDRI "Aerodynamics Workshop" by Oliksiy Yakovlyev (CC0), `public/hdri/lab_2k.hdr`.

## Regenerate the data

The scroll story's data (`public/film/*`) is produced from the research repository:

```bash
cd ../dexwm_repro
python scripts/site/capture_plans.py --hand ability_hand --out outputs/film_ability.json
python scripts/site/capture_plans.py --hand allegro --cycles 9 --out outputs/film_allegro.json
python -I scripts/site/build_film_data.py --site ../dexwm-site
```

Re-bake the hand surfaces (Blender 4.2+ with Cycles; uses the GPU when there is one):

```bash
cd ../dexwm_repro/scripts/blender
SITE=../../../dexwm-site/public
blender --background --factory-startup --python bake_hand.py -- $SITE/film/ability.glb $SITE/film/hd/ability.glb ability_orm.png
blender --background --factory-startup --python bake_hand.py -- $SITE/film/xhand.glb $SITE/film/hd/xhand.glb xhand_orm.png 2048 96 66 weld
blender --background --factory-startup --python bake_hand.py -- $SITE/models/allegro.glb $SITE/film/hd/allegro.glb allegro_orm.png
for h in ability xhand allegro; do python3 finish_orm.py $SITE/film/hd/$h.glb ${h}_orm.png $SITE/film/hd/${h}_orm.webp; done
```

`showcase.py` builds the three hands in Blender (assembled from their joint data, lab lighting); with Blender's
MCP add-on running, `python3 bl.py code showcase.py` sends it to the open Blender.

The report's data:

`data/story.json` and `public/models/*.glb` are produced from the research repository:

```bash
cd ../dexwm_repro
python scripts/story/build_story_data.py        # numbers and unseen pushes
python scripts/story/build_story3d_data.py      # recorded runs
python -I scripts/site/build_site_data.py --menagerie ../dexwm-site/vendor/menagerie --site ../dexwm-site
```

## Code map

```
app/                 layout (fonts, metadata), scroll story (/), report page (/report), global styles
components/film/     the scroll story: ScrollStory.tsx (scroll mapping, keys, dots, names), FilmCanvas.tsx (lab lighting, post-processing)
lib/film/engine.ts   the story itself: 9 scenes as a pure function of story time, hand rigs, touch, dissolve shaders, graph, planner fans
lib/film/store.ts    shared scroll state (story time, opening progress)
public/film/         generated story data (hand meshes, points, pushes, planner runs)
components/Story.tsx section text, timeline, scroll handling
components/SceneCanvas.tsx   R3F canvas: studio lights, post-processing, model loading
components/LossChart.tsx     Figure 1 (training curve)
lib/world.ts         the 3D story: hand rigs, boxes, points, contact graph, camera per section
lib/scroll.ts        scroll position shared by the text and the scene
data/story.json      generated data (see above)
public/models/       generated hand meshes (GLB)
vendor/menagerie/    original MJCF models, meshes and licences
```
