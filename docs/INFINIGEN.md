# Infinigen Indoors renders for floor_seg (sim pilot, docs/SIM_PLAN.md)

Photoreal procedural rooms (Infinigen 2.0, BSD-3, no third-party assets) rendered with Blender Cycles from the
robot's viewpoint, labelled by the project's height rule, in the same format as the AI2-THOR sets: `floor_seg.train`
reads the folder unchanged.

Code:
- `floor_seg/infinigen_labels.py`: Blender-free parts (camera conventions, labels, lens remap, room types,
  stats); tested in `tests/test_infinigen_labels.py`.
- `floor_seg/infinigen_render.py`: runs with Infinigen's Python (Blender 4.2 as `bpy`) on one generated room:
  ordinary-home bias, cameras, render, labels.
- `scripts/infinigen_gen.py`: the driver (rooms, seeds, shards, resume, merge).

## What a set contains

Per view `r<room:05d>_<k>`: `.jpg` (640x360 through the calibrated Reachy Mini lens), `_floor.png` (255 floor /
0 not), `_under.png` (255 = floor with something lower than 0.45 m above it, a subset of floor; as thor_v3),
`_depth.png` (uint16 mm, optical-axis z); `stats.jsonl` with `name`, `house` (= room index: rooms with
index % 10 == 0 are the validation split), `kind` = floor, camera `h`, `pitch`, `roll`, `yaw`, `x`, `y`,
`floor_frac`, `under_frac` (share of the floor), `room_type`, `seed`, `floor_material`, `wall_paint`, `cables`,
`thresholds`, `aim`, `render_s`.

- **Under** (so the floor below a bed, sofa, low table or chair seat is not trained as plain open floor): measured
  from the geometry once per room, on thor_render's 2 cm UndersideMap raster with the same rules. Per cell, a ray
  down from 3 cm above the floor checks contact (something stands there: not under), then a ray straight up from
  1 mm above the floor gives the height of the lowest surface above, skipping rug tops / cables / strips;
  structure (walls, doors, windows, skirting, ceiling) and nothing hit count as clear. Under = lowest surface <
  0.45 m; slat gaps up to ~10 cm closed; free pockets < 0.25 m^2 enclosed by under / contact cells are under.
  Each floor pixel looks up its world (x, y) (position pass). Cost: 1.5-3 s per room (all cells, 5-15 m^2
  rooms; `--under-step 2` measures every 2nd cell if a large room is slow), nothing per view.
- **Heavy-under cap**: a view where under covers > 40 % of the floor is kept at most 1 in 3 per room
  (ceil(views / 3); 2 of 5), so rooms full of low furniture do not dominate; the others are dropped after
  rendering (the render time is lost, rare).

- **Labels**: floor = within 1.5 cm of the floor plane (world-position pass) AND the floor object or something
  flat lying on it (thin floor-level objects, cables, threshold strips; object-index pass). Rugs are floor by rule
  although they are 1-2 cm thick (their top up to 4 cm, wrinkles included). Walls, skirting boards, furniture,
  objects and anything above are not floor.
- **Camera**: 0.25-0.40 m above the floor, pitch 5-25 deg down, roll +-3 deg, collision-free (rays around a 0.22 m
  footprint at 5 cm and at camera height); aimed at furniture / objects 40 %, at a wall 30 %, random 30 %; a ray
  grid rejects poses with < 12 % floor or > 60 % within 0.8 m before rendering; renders with < 15 % floor are
  dropped (as thor_render).
- **Lens**: a pinhole image (680x410, f = 410.6 px) rendered and remapped through the calibrated lens (same as
  thor_render, with Blender's half-pixel centre). Cycles' fisheye polynomial was fitted to the calibration but
  cannot match it (rms 19 px, max 31 px at 640x360: the model is centred, our principal point is ~16 px off).
- **Ordinary homes** (knobs in `floor_seg/infinigen_labels.py`):
  - room types: living 30 %, bedroom 25 %, kitchen 18 %, dining 12 %, bathroom 15 %; Infinigen 2.0 has no
    corridor room; `house_furnished_rand` (several rooms with doors: floor seen through doorways) is `house`,
    15 % of the draws since infinigen_v2 (slower; cameras and the under map then cover all floors at the main
    floor's level). `--room-weights` overrides the weights.
  - floors: Infinigen draws concrete / wood planks / carpet / indoor tiles / layered mixes, mostly wood (pilot
    infinigen_v1: no room detected as tiles). Without `--tex`, a room with a concrete floor is regenerated with
    probability 0.85, a carpeted one always in bathrooms / kitchens / dining rooms, else 0.5. With `--tex
    data/textures/ambientcg` (the training textures; since infinigen_v2) the floor is re-materialled instead
    (`floor_plan` / `floor_look`): replaced concrete and carpet become tiles (bathroom 80 %, kitchen 70 %,
    dining / house 30 %, else 15 %) or wood, and wood floors become tiles with the same chances, about a third of
    the rooms tiled. Tiles: ambientCG tile photos 50 %, floor_tex.procedural_tiles 30 %, terrazzo / marble /
    stone 20 %; laid in world x-y along the walls (45 deg 10 %), bump from the image, roughness 0.05-0.45
    (glazed tiles reflect). The room's log prints the floor's Infinigen node groups (to check floor_kind).
  - walls: Infinigen's wall materials include bricks, hexagonal concrete, tiles, wood planks and patterned paint;
    the walls are repainted with an ordinary matte paint (white / off-white 40 %, cream 15 %, beige 15 %, light
    grey 15 %, soft pastel 15 %; an accent wall 20 %) in 90 % of rooms (kitchens 60 %, bathrooms 35 %: tiles are
    normal there); the skirting board then becomes white 50 %, the wall colour 30 %, unchanged 20 %. Some wall
    materials have their relief baked into the mesh at generation: it stays under the paint (textured plaster).
  - Infinigen's own knobs are code-level (`pf.control.choice` weights in `infinigen2/shaders/functionality_lists.py`:
    `wall_material_rand`, `floor_material_rand`, `skirt_material_rand`); the CLI only takes a generator and a seed,
    so the bias is applied after generation.
- **Optional additions** (driver flags, defaults below): `--cables 0.3` (chance per room of 1-3 cables, 2-4 mm
  radius, lying on the floor: floor), `--thresholds 0.5` (chance per door of a flush strip 4-12 mm high, 4-10 cm
  deep, across the door: floor).
- **Cross-door views** (infinigen_v3; `--cross-door P --far-bright Q`, off by default; houses only, needs `--tex`):
  the real doorways come from Infinigen's `door_affordance_collider` helper boxes (one per doorway, centred on
  its centre line, where the two rooms' floors meet); the boxes are then removed (hidden in the render but not in
  `scene.ray_cast`: they blocked cameras near doorways and the ray-grid preview through them). One doorway per
  house is the target: its floor on one side becomes tiles, beyond it wood (60 %) or other tiles (40 %), each
  floor with its own material. A view is cross-door with chance P: camera 0.5-2.5 m before the doorway (on the
  tiled side 75 %), up to 0.4 m off its axis, facing a point of the doorway +-10 deg, height / pitch / roll as
  usual; kept if >= 3 % of the preview rays meet floor beyond the doorway. Threshold strips (`--thresholds`) go
  on the real doorways' centre lines. With chance Q per such view the far room's lamps are x 2.5-5 and a 1.5 m
  ceiling area light 1 m into it adds (gain - 1) x their power (>= 20 W). stats.jsonl adds `near_floor`,
  `far_floor`, `far_gain` (0 = off) and `far_near_lum` (measured far / near floor brightness, QA).
- **Bases and obstacles** (infinigen_v4; off by default). Aimed at the base band of `eval_real` (false floor on
  the strip just above the floor edge: v10c 5-13 % at cutoff 0.7, 10-23 % at 0.5, on the three real sets).
  `--skirting`: the skirting boards scaled in height x0.6-2 about the floor, then white 45 %, wall colour 25 %,
  kept 10 %, wood 10 %, dark 10 %. `--furniture-bases P`: each floor-standing furniture piece (on the floor,
  0.25-2.5 m tall, not structure / chair / table / desk / lamp / plant by name: Infinigen's names are `bed`,
  `sofa`, `storage_cell_shelf`, `alias*`, not factory names; `infinigen_labels.base_candidate`; a body more than
  30 cm above the floor is skipped) gets with chance P a
  board on its 4 sides along its own bounding box, 1.2-2 cm thick, like a kitchen toe-kick or a bed / sofa skirt.
  One choice per room: recessed 3-7 cm under the body (60 %) or flush with it; a look (white, grey, anthracite,
  wood, aluminium, beige); a height of 5-15 cm, except under a body on legs (3-30 cm above the floor, upward rays
  between the legs) where the board reaches the body (smoke test: shorter boards outside a dresser on legs looked
  like an open tray). The log's `room N standing:` line lists the floor-standing objects by factory name, `+` for
  those that may get a base. `--obstacles P`:
  with chance P per room, 2-8 boxes, cylinders, flat slabs (2-5 cm) and squashed spheres on free floor (never under
  a table), plain colours or a texture photo; cameras aim at them like at furniture. All labelled not floor (object
  index other). stats.jsonl adds `furniture_bases` (boards), `base_look`, `obstacles`, `skirt_look`,
  `skirt_scale`.

## Install on a GPU machine

Linux with an NVIDIA GPU (OptiX / CUDA; HIP and oneAPI are tried too, else CPU), ~3 GB of disk for Infinigen.

```bash
git clone https://github.com/princeton-vl/infinigen.git ~/infinigen
git -C ~/infinigen checkout 53033dd55c7191cbc436be6ffbb63c026935a509   # the commit this was tested with
cd ~/infinigen && uv sync          # its own Python 3.11 env with Blender 4.2 as a module (~2.3 GB)
~/infinigen/.venv/bin/python -c "import bpy; p = bpy.context.preferences.addons['cycles'].preferences; \
    p.compute_device_type = 'OPTIX'; p.get_devices(); print([d.name for d in p.devices])"   # GPU check
git clone <floor_seg repo> ~/floor_seg && git -C ~/floor_seg checkout infinigen
```

## Generate the pilot set (~1,000 images: 200 rooms x 5 views)

One process per GPU, sharded by room index; re-running skips finished rooms. infinigen_v2 (1,000 rooms) is the
same with `--out data/synth/infinigen_v2 --rooms 1000 --tex data/textures/ambientcg`; infinigen_v3 (cross-door
houses) adds `--first 2000 --room-weights house=1 --cross-door 0.8 --far-bright 0.5 --thresholds 0.7
--under-step 2` (rooms 2000+: seeds and validation split distinct from v1 / v2); infinigen_v4 (bases and
obstacles, single rooms with the ordinary-home weights: kitchens and bedrooms hold the furniture) is
`--out data/synth/infinigen_v4 --first 5000 --rooms 600 --tex data/textures/ambientcg --skirting
--furniture-bases 0.8 --obstacles 0.6 --under-step 2` (smoke test first: `--rooms 5 --overlay`, check the
`room ...` lines show base boards and obstacles, and the overlays label them red):

```bash
cd ~/floor_seg
for i in 0 1; do   # N GPUs: --shard i N
  CUDA_VISIBLE_DEVICES=$i nohup ~/infinigen/.venv/bin/python scripts/infinigen_gen.py run \
      --infinigen ~/infinigen --out data/synth/infinigen_v1 --rooms 200 --views 5 --shard $i 2 \
      > infinigen_v1_$i.log 2>&1 &
done
~/infinigen/.venv/bin/python scripts/infinigen_gen.py merge data/synth/infinigen_v1   # stats.jsonl
```

QA: add `--overlay` to write `<name>_overlay.jpg` (photo | label: green floor, blue under, red not floor).

### One GPU shared with a training run (e.g. a single RTX 5090 with many CPU cores)

Room generation is CPU-only (~25-40 s per room) and rendering is GPU, so 2-3 shards on the same GPU overlap
well: while one renders, the others generate. Same GPU for all (no CUDA_VISIBLE_DEVICES split), CPU threads
capped per Blender process so the training's data loader keeps its cores:

```bash
cd ~/floor_seg
for i in 0 1 2; do
  nohup nice -n 10 ~/infinigen/.venv/bin/python scripts/infinigen_gen.py run --infinigen ~/infinigen \
      --out data/synth/infinigen_v1 --rooms 200 --views 5 --shard $i 3 --cpu-threads 6 \
      > infinigen_v1_$i.log 2>&1 &
done
watch -n 5 nvidia-smi   # check memory: training + 3 Cycles processes must fit (a room's GPU memory was not
                        # measured; start with 2 shards if the training already uses most of the 32 GB)
~/infinigen/.venv/bin/python scripts/infinigen_gen.py merge data/synth/infinigen_v1   # stats.jsonl at the end
```

If the training slows down too much, stop a shard (`kill` its PID); finished rooms are kept and a restart skips them.

Timings (smoke tests, RTX 4070 Laptop shared with another render job, 64 samples + denoising, 680x410 pinhole):
generating a room 24-38 s, setup 2-5 s (incl. the under map), 11-15 s per view in simple rooms; a heavier
living room took 39 s per view and 234 s for its first view (Cycles scene / shader sync with displacement, on a
shared GPU). So ~1.5-6 min per room of 5 views: plan ~5-15 h for 200 rooms on one such GPU, less on a 5090 and
with 2-3 overlapping shards. Output ~0.25 MB per view (~250 MB for 1,000 views); the generated .blend files
(~70 MB each) are deleted after rendering unless `--keep-blend`.

Copy back: `rsync -a --exclude work/ server:~/floor_seg/data/synth/infinigen_v1 data/synth/`.

## Train with it

```bash
python -m floor_seg.train --data data/synth/thor_v1 data/synth/infinigen_v1 --kinds floor \
    --out models/floor_inf_v1 --tex data/textures/ambientcg --under
```

Floor retexturing (`--tex`) applies to Infinigen views too (it uses the stored depth / pitch / roll / height);
their floors are already varied, so a run without `--tex` is worth comparing. Score on the real test set:
`python -m floor_seg.eval_real --data data/real/test_v2/labels --groups ... models/floor_inf_v1/best.pt`.

## Limitations / TODO

- Under: the room's floor bounding box is rastered (L-shaped rooms: cells outside the floor are measured too,
  harmless: no floor pixel lands there).
- Single rooms: no corridors, doorways between rooms only in `house` scenes (weight 0 by default).
- Rug detection is by object name (`rug*`); other mats Infinigen may add under other names are labelled by the
  height rule only.
- Lighting is Infinigen's (sky + sun through the windows, ceiling lights); film exposure 2.0 x 0.7-1.4.
- Infinigen's one-command render with its own ground truth crashed after the RGB image on the laptop; the
  render here is our own (Cycles directly), so it is not affected.
