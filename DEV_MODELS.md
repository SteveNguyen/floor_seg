---
license: apache-2.0
tags: [image-segmentation, robotics, onnx]
---

# floor_seg development models

Development models for the Reachy Mini floor segmentation (code: the `floor_seg` repo), public at
[SteveNguyen/reachy-mini-floor-seg-dev](https://huggingface.co/SteveNguyen/reachy-mini-floor-seg-dev): working
versions, not a release. Each folder holds `best.pt` (state dict, chosen by synthetic val floor IoU),
`last.pt`, `floor.onnx` (export of `best.pt`) and `metrics.jsonl` (one line per epoch).

**Release:** [pollen-robotics/floor_seg](https://huggingface.co/pollen-robotics/floor_seg) holds `v10c_crossdoor`
(model card, `floor.onnx`, `model.safetensors`). Use it rather than this repo.

**Current choice for navigation: `v10c_crossdoor`**, floor cutoff 0.7, under cutoff 0.5 (see its section at the
end; before it, `v7_floor_under`, then `v10a` (local only), then `v10b_infinigen2`).

## Render sets (training data, `floor_seg.thor_render`, ProcTHOR-10K houses)

| Set | Views | Content |
|---|---|---|
| thor_v1 | 9,929 | low camera views; floor / not floor |
| thor_v2 | | + table-top views and "floor under low furniture = not floor". Abandoned: the model then doubted plain open floor |
| thor_v3 | | new scenes, clutter resting on the floor, table-top views, + `_under.png`: floor with something < 0.45 m above it, from an upward depth render of the scene |

Validation = houses with index % 10 == 0, never trained on.

## Models (LR-ASPP / MobileNetV3, input 320 x 192)

| Folder | Data | Outputs | Synthetic val floor IoU | Real floor IoU, cutoff 0.5 / 0.7 |
|---|---|---|---|---|
| B (`floor_v3_neg`, local only) | thor_v1 | floor | 0.947 (thor_v1 val) | **0.911** / **0.896** |
| `v5_under` | thor_v3 | floor + under | 0.933 | 0.822 / 0.773 |
| `v6_mix_small` | thor_v1 + thor_v3 | floor + under | 0.940 | 0.870 / 0.829 |
| `v6_mix_large` (MobileNetV3-Large, 3.2 M) | thor_v1 + thor_v3 | floor + under | 0.953 | 0.875 / 0.839 |
| **`v7_floor_under`** | thor_v1 + thor_v3 floor views (no table views) | floor + under | 0.946 | 0.889 / 0.877 |
| `v7_floor_only` | same as v7_floor_under | floor | 0.951 | 0.895 / 0.873 |

All trained 30 epochs with floor retexturing (`--tex`). Synthetic val sets differ (v5 / v6 include table views),
so compare that column within a row group only. Real = 50 hand-labelled home frames (private, never published).

- **Table views hurt real floor** (v6 -> v7): they label visible floor below the table as not floor.
- **v7 vs B on real frames**: same false floor; the remaining ~0.02 IoU gap is mostly two frames (sunlit dark
  shiny tiles, a slatted wooden bath mat). The under head costs ~0.005.
- **Closed-loop sim** (the Python prototype's v3 behaviour, 16 houses, same seed): v7 drives 4.19 m mean (B 3.43), sees more
  floor (0.548 vs 0.511) and passes the bed frame B collided with. Using the under output as obstacles changed
  nothing measurable in 16 episodes.
- **Second real test set** (75 hand-labelled frames from the robot's own runs, private, grouped by difficulty;
  `floor_seg.eval_real --groups`): v7_floor_under floor IoU 0.946 / 0.932 at cutoff 0.5 / 0.7; weakest on wall
  plinths (14 % false floor at 0.5) and on doorsteps (5-13 % missed floor), the targets of v8.

## The "under" output

Three logit channels: 0-1 floor (softmax over these two only), 2 under (sigmoid, meaningful on floor pixels).
Drivable = floor > 0.7 and not under > 0.5.

| v7_floor_under on thor_v3 val floor views (892) | Cutoff 0.3 | Cutoff 0.5 |
|---|---|---|
| Strict IoU / precision / recall | 0.402 / 0.59 / 0.56 | 0.358 / 0.73 / 0.41 |
| Lenient IoU / precision (a false alarm under something < 1 m is not counted) | 0.437 / 0.67 | 0.373 / 0.80 |

Most disagreement is outlines (within 6 px of the label edge), and small tables (top 0.45-1 m) called under.
Not yet checked on real frames (no under labels there).

## Training command (v7_floor_under)

```bash
python -m floor_seg.train --data data/synth/thor_v1 data/synth/thor_v3 --kinds floor \
    --out models/floor_v7_floor_under --tex data/textures/ambientcg --under
```

## v8 (`floor_v8_struct`, local only): v7 + structure augmentations, worse than v7

v7 recipe plus `--aug-structures` with the augmentation defaults of the time (commit `a44ccd3`): plinths on wall
bases (70 % the floor's own tiles, 5-12 cm, obstacle), flush threshold strips (floor), level changes (the floor
beyond an edge 2-18 cm higher or lower: obstacle; 20 % within 1 cm: floor), sun streaks / specular highlights
(floor). Probabilities plinth 0.3, threshold 0.3, level 0.3, sun 0.25, specular 0.2. Synthetic val floor IoU 0.9365.

Real test set (75 frames, cutoff 0.5), v7 -> v8, floor IoU (false floor / missed floor):

| Group (frames) | v7 | v8 |
|---|---|---|
| all (75) | 0.946 (2.7 / 2.9 %) | 0.930 (3.2 / 4.1 %) |
| doorstep (7) | 0.932 (1.8 / 5.0 %) | **0.955** (1.8 / 2.7 %) |
| blocked (5) | 0.931 (1.0 / 5.7 %) | **0.957** (1.7 / 2.2 %) |
| doorstep_rough (3) | 0.869 (0.5 / 12.7 %) | 0.749 (0.3 / 24.8 %) |
| plinth (3) | 0.743 (14.2 / 3.3 %) | 0.713 (16.1 / 4.3 %) |
| ordinary (15) | 0.973 (2.2 / 0.9 %) | 0.954 (3.8 / 1.5 %) |
| passage (26) | 0.962 (2.3 / 1.8 %) | 0.951 (2.6 / 2.7 %) |

Lessons (side-by-side images of the frames that changed most):
- **Threshold strips work**: doorsteps v7 refused are accepted (missed floor 2-6x lower on those frames).
- **Small level changes taught a shortcut.** A 2-8 cm step is hardly visible in one image from 0.3 m high, so
  the model learned "another flooring past a line across the floor = obstacle" and refused flat doorways
  (terracotta beyond a white-tile threshold: IoU 0.97 -> 0.46). Real homes have drivable doorsteps or real steps,
  hardly anything in between.
- **Sun / specular** most likely taught "bright, washed-out = floor": v8 calls white plinths and wall bases floor.
- **The plinth augmentation did not match real plinths** (mostly painted white or wall-coloured boards 8-20 cm,
  rarely tiles): no gain on real plinths.

## v9a (`floor_v9a_steps`, local only): steps and door-wide thresholds only, worse than v7

Augmentations revised after v8 (current defaults of [floor_seg/aug_structures.py](floor_seg/aug_structures.py)):
real steps only (10-20 cm, obstacle) in 5 % of views; flat flooring changes (<= 1 cm, floor) 3x as often, 70 %
with another flooring beyond; threshold strips and level edges door-wide only (room-wide ones in open floor
looked like random bars); sun / specular off. Plinths and tiled wall bases are off: painted in 2D they also land
on doors, cabinets and bins (the renders have no wall mask). The 2D plinth styles (wall colour, white, wood,
floor tiles, grey / black; lit top edge, joint line, contact line) stay available (`--aug-p-plinth`).
Next (v9b): plinths and doorway thresholds rendered in 3D in `thor_render` (walls and doors are known there).
Preview: `python -m floor_seg.aug_preview --data data/synth/thor_v3 --n 12 --all-only --out p.jpg`.

```bash
python -m floor_seg.train --data data/synth/thor_v1 data/synth/thor_v3 --kinds floor \
    --out models/floor_v9a_steps --tex data/textures/ambientcg --under --aug-structures
```

Synthetic val floor IoU 0.9430 (not comparable with v8: other augmentations in val). Real test set, cutoff 0.5:

| Group (frames) | v7 | v9a |
|---|---|---|
| all (75) | **0.946** (2.7 / 2.9 %) | 0.921 (3.5 / 4.7 %) |
| doorstep (7) | 0.932 (1.8 / 5.0 %) | **0.945** (2.1 / 3.4 %) |
| blocked (5) | 0.931 (1.0 / 5.7 %) | **0.955** (2.4 / 1.7 %) |
| doorstep_rough (3) | 0.869 (0.5 / 12.7 %) | **0.918** (1.1 / 7.0 %) |
| plinth (3) | **0.743** (14.2 / 3.3 %) | 0.677 (20.3 / 3.2 %) |
| ordinary (15) | **0.973** (2.2 / 0.9 %) | 0.965 (2.9 / 1.2 %) |
| passage (26) | **0.962** (2.3 / 1.8 %) | 0.904 (2.6 / 7.5 %) |

19 frames worse by > 0.02 IoU, 7 better. Doorsteps and door frames improve (no longer refused). The loss is one dim,
motion-blurred tiled hallway (5 frames of one run): v9a calls large patches of the plain far floor non-floor
(IoU 0.99 -> 0.37); v8 did not fail there, so the cause is not isolated (candidates: frequent flooring changes,
steps whose lower floor keeps the same texture, or run-to-run variance). Plinths get worse with no plinth
augmentation (floor-matching tiled plinths read as floor).

Diagnosis of the hallway failure (no retraining): v9a is unsure there rather than confidently wrong (missed floor
mostly at p 0.1-0.5, diffuse over the far floor, no sharp edge at a grout line). Smoothing the speckled tile
texture (median 9 px) or blurring the frame restores v9a (IoU 0.37 -> 0.99 on the worst frame); brightening makes
it worse. Previewing steps with the same texture beyond (p_level_other 0.7 of steps) shows the likely source:
step-downs of 10-20 cm often leave the image almost unchanged (uniform floor, edge barely visible) while most of
the floor is relabelled obstacle, so the model learns "far floor may be obstacle, no visible cue needed", and its
far-floor confidence then hangs on texture. Fix to try: keep only steps with visual evidence (another flooring
beyond, a visible nosing or riser), or drop same-texture step-downs; v9b runs with steps off.

## v9b (`floor_v9b_plinth`, local only): rendered plinths and real doorways, steps off; about equal to v7

thor_v4 = the thor_v3 houses and cameras (same seed) rendered with `thor_render --plinths`: a 1 cm board, 8-20 cm
high (one height per house), along every room wall, cut at the doors, labelled obstacle by the floor rule;
`<name>_plinth.png` its pixels; stats.jsonl `doorways` (door floor segments in view). Training recolours the
board on its rendered shading (style mix: wall colour 40 %, white 30 %, wood 15 %, the retextured floor's tiles
10 %, grey / black 5 %; lit top edge, joint, contact line) and puts the threshold strips in real doorways
(`--aug-p-door-threshold`, 0.5), never on open floor. thor_v1 has no plinths: about half the views without.
Steps / flat flooring changes and 2D strips off (after the v9a diagnosis), no sun / specular, no painted plinths.
Validation (unaugmented) keeps the rendered boards neutral grey.

```bash
python -m floor_seg.thor_render --out data/synth/thor_v4 --houses 2000 --views 5 --plinths   # AI2-THOR env
python -m floor_seg.train --data data/synth/thor_v1 data/synth/thor_v4 --kinds floor \
    --out models/floor_v9b_plinth --tex data/textures/ambientcg --under --aug-structures \
    --aug-p-level 0 --aug-p-threshold 0 --workers 16
```

Synthetic val floor IoU 0.9420. Real test set, cutoff 0.5:

| Group (frames) | v7 | v9b |
|---|---|---|
| all (75) | 0.946 (2.7 / 2.9 %) | 0.952 (2.0 / 3.0 %) |
| plinth (3) | 0.743 (14.2 / 3.3 %) | 0.825 (7.6 / 4.2 %) |
| passage (26) | 0.962 (2.3 / 1.8 %) | 0.964 (1.7 / 2.0 %) |
| doorstep (7) | 0.932 (1.8 / 5.0 %) | 0.958 (0.6 / 3.5 %) |
| ordinary (15) | 0.973 (2.2 / 0.9 %) | 0.971 (2.1 / 1.2 %) |
| doorstep_rough (3) | 0.869 (0.5 / 12.7 %) | 0.872 (0.3 / 12.5 %) |
| blocked (5) | 0.931 (1.0 / 5.7 %) | 0.928 (2.1 / 4.8 %) |

Not a measurable gain. Paired over frames (bootstrap 95 % interval of the pooled-IoU difference): +0.006
[-0.001, +0.013], 12 frames better / 7 worse by > 0.02 (sign test p 0.36); without the 3 plinth frames +0.003
[-0.003, +0.008]. Plinth false floor halves, but on 3 frames, and thor_v4 also replaces thor_v3 (renders differ),
so the gain is not cleanly the plinths'. The hallway failure of v9a is gone (passage 0.964). v7 stays the
default; the test set cannot resolve differences below about 1 point.

## v10a (`floor_v10a_infinigen`, local only): v9b + the Infinigen pilot; best on the real test set

infinigen_v1 = `scripts/infinigen_gen.py` (docs/INFINIGEN.md), 200 rooms x 5 views on the RTX 5090 (3 shards,
~85 min): 805 views from 163 rooms (37 rooms rejected 3 times, mostly concrete); floors wood 140 / concrete 26 /
carpet 23 rooms (carpet only in bedrooms and living rooms). Same recipe as v9b plus infinigen_v1, whose 720
training views come 4 times per epoch (`--repeat`, ~14 % of an epoch); 85 more validation views.

```bash
python -m floor_seg.train --data data/synth/thor_v1 data/synth/thor_v4 data/synth/infinigen_v1 --repeat 1 1 4 \ --kinds floor --out models/floor_v10a_infinigen --tex data/textures/ambientcg --under --aug-structures \ --aug-p-level 0 --aug-p-threshold 0 --workers 16
```

Synthetic val floor IoU 0.9413 (v9b 0.9420; 96 % of the val set is ProcTHOR). Real test set, cutoff 0.5:

| Group (frames) | v7 | v9b | v10a |
|---|---|---|---|
| all (75) | 0.946 (2.7 / 2.9 %) | 0.952 (2.0 / 3.0 %) | 0.962 (1.4 / 2.5 %) |
| plinth (3) | 0.743 (14.2 / 3.3 %) | 0.825 (7.6 / 4.2 %) | 0.943 (1.2 / 3.3 %) |
| passage (26) | 0.962 (2.3 / 1.8 %) | 0.964 (1.7 / 2.0 %) | 0.971 (1.0 / 2.1 %) |
| doorstep (7) | 0.932 (1.8 / 5.0 %) | 0.958 (0.6 / 3.5 %) | 0.963 (0.9 / 2.7 %) |
| ordinary (15) | 0.973 (2.2 / 0.9 %) | 0.971 (2.1 / 1.2 %) | 0.976 (1.5 / 1.2 %) |
| doorstep_rough (3) | 0.869 (0.5 / 12.7 %) | 0.872 (0.3 / 12.5 %) | 0.933 (0.6 / 6.1 %) |
| blocked (5) | 0.931 (1.0 / 5.7 %) | 0.928 (2.1 / 4.8 %) | 0.925 (1.2 / 6.1 %) |

Paired over frames: vs v7 +0.015 [+0.006, +0.026], 19 frames better / 7 worse (sign test p 0.03), still
+0.009 [+0.002, +0.016] without the plinth frames. vs v9b +0.010 [+0.002, +0.018], 16 / 9 (p 0.23); without
the plinth frames +0.006 [-0.001, +0.013]. The first synthetic change that beats v7 beyond noise; most of the
gain over v9b is plinths (false floor on them 7.6 -> 1.2 %). Worse frames: the tiled hallway run (172522, -0.005
vs v9b), far floor beyond a doorway missed, a flat bag strap called floor. With 720 training views from 146 rooms,
the next test is more Infinigen rooms.

## v10b (`v10b_infinigen2`): v10a + Infinigen v2; the choice before v10c

infinigen_v2 = `scripts/infinigen_gen.py --tex` (docs/INFINIGEN.md), 1000 rooms x 5 views on the RTX 5090 (3 shards,
~7.5 h): 4,982 views from 998 rooms (130 furnished houses with doors and thresholds). Floors re-materialled where
Infinigen's pick is unusual: tiles of many patterns (plain, procedural, terrazzo, stone, marble), wood, carpet
(bedrooms and living rooms only), some concrete. 73 % of views show at least one threshold, 30 % cables. v10a's
data plus infinigen_v2 twice per epoch (29,702 training views per epoch), but NOT quite v10a's recipe: the run
left out `--aug-p-level 0 --aug-p-threshold 0`, so the 2D level changes (0.2) and threshold strips (0.3) of
`aug_structures` were on at their defaults (off for v9b / v10a). Two changes at once: the gains below cannot be
split between Infinigen v2 and those augmentations.

```bash
python -m floor_seg.train --data data/synth/thor_v1 data/synth/thor_v4 data/synth/infinigen_v1 data/synth/infinigen_v2 \
    --repeat 1 1 4 2 --kinds floor --out models/floor_v10b_infinigen2 --tex data/textures/ambientcg --under \
    --aug-structures
```

Synthetic val floor IoU 0.9441 (val now includes the Infinigen v2 rooms: not comparable with v10a). Real test set
(75 frames), cutoff 0.5: floor IoU 0.962 (false floor 1.8 %, missed 2.2 %), equal to v10a: paired +0.000
[-0.006, +0.007], 6 frames better / 8 worse. By group: plinth 0.962, passage 0.968, doorstep 0.950, ordinary
0.969 (v10a 0.976: -0.007 [-0.015, -0.001]), doorstep_rough 0.945, blocked 0.973.

Doorstep set (16 more hand-labelled frames from the robot's own runs at two doorways where v10a stopped: a
flooring change at a door with a low threshold; private), floor IoU, false / missed floor:

| Cutoff | v7 | v10a | v10b |
|---|---|---|---|
| 0.5 | 0.846 (2.8 / 13.6 %) | 0.884 (2.6 / 9.9 %) | **0.958** (3.3 / 1.8 %) |
| 0.7 (navigation) | 0.786 (1.6 / 20.4 %) | 0.848 (1.3 / 14.4 %) | **0.954** (1.9 / 3.3 %) |

Paired v10a -> v10b over the 16 frames: +0.074 [+0.036, +0.119], 11 better / 0 worse (sign test p < 0.01). 14 of
the 16 frames are from one run and the same two doorways: a large gain there, not yet shown on other doorways.
The cost: slightly more false floor (75 frames at 0.7: 0.7 -> 1.0 %), as thin bands at object bases and a few
far patches. Chosen for navigation: the doorway stops were the main failure of v10a on the robot.

## v10c (`v10c_crossdoor`): v10b + cross-door views + bright-step augmentation; current choice

The robot still stopped at a kitchen doorstep with v10b: tiles before the door, another flooring beyond it, the far
room brighter. infinigen_v3 = `scripts/infinigen_gen.py` in houses only, with cross-door views (docs/INFINIGEN.md:
camera 0.5-2.5 m before a doorway looking across it, the two floors made different, threshold strips on the real
doorway line; `--cross-door 0.8 --far-bright 0.5 --thresholds 0.7`, the far room lit brighter in half of them).
Training adds infinigen_v3 twice per epoch and `--aug-p-bright-step 0.3` (everything beyond a line on the floor
brightened, labels unchanged). Two changes at once again: the gain below is not split between them.

```bash
python -m floor_seg.train --data data/synth/thor_v1 data/synth/thor_v4 data/synth/infinigen_v1 data/synth/infinigen_v2 \
    data/synth/infinigen_v3 --repeat 1 1 4 2 2 --kinds floor --out models/floor_v10c_crossdoor \
    --tex data/textures/ambientcg --under --aug-structures --aug-p-bright-step 0.3
```

30 epochs, ~780 s each on the RTX 5090; synthetic val floor IoU 0.9502 (best epoch 29; val includes infinigen_v3:
not comparable with v10b). Real test sets (private, hand-labelled from the robot's runs), floor IoU (false / missed
floor), v10b -> v10c:

| Set (frames) | Cutoff 0.5 | Cutoff 0.7 (navigation) |
|---|---|---|
| test set (75) | 0.962 (1.8 / 2.2 %) -> **0.967** (1.9 / 1.5 %) | 0.956 (1.0 / 3.5 %) -> **0.962** (1.1 / 2.8 %) |
| doorsteps (16) | 0.958 (3.3 / 1.8 %) -> 0.961 (3.8 / 1.2 %) | 0.954 (1.9 / 3.3 %) -> **0.965** (2.0 / 2.1 %) |
| kitchen doorstep (17, new) | 0.923 (2.0 / 5.8 %) -> **0.952** (3.2 / 1.8 %) | 0.904 (1.0 / 8.7 %) -> **0.953** (1.9 / 2.9 %) |

Better or equal on every set; the target doorstep's missed floor at 0.7 falls from 8.7 to 2.9 %, for about one
point more false floor there. On the robot since 2026-11-28. Still false floor on plinths
and on low furniture and large objects that look like them, and on a rug and a bed edge in later runs: the next
target.
