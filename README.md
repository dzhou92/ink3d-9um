# ink3d-9um

3D ink for native 8-9 µm scans of the Herculaneum scrolls, straight from a 2.4 mm cube of the scan. No traced sheet needed.

The organisers' open 3D ink model was made for 2.4 µm scans, while most unread scrolls were scanned at 8.64-9.37 µm. The best
readers at that size are 2D: somebody must first trace a sheet of papyrus for them. This method lets such a 2D reader work
inside the raw scan:

1. **Direction.** In a crop of 256³ voxels, measure which way the papyrus faces (structure tensor).
2. **Follow.** Fit a curved surface through the middle of the crop that runs along the layers.
3. **Flatten.** Resample the crop along that surface, so the layers lie flat.
4. **Read.** Run the public 2D reader [reader-v3](https://github.com/DomRusso2/reader-v3) at 17 depths, 4 voxels apart.
   Every depth is a parallel surface, so the result is ink in 3D.
5. **Blend** the overlapping crops into one volume that lines up with the scan.

Nothing is trained here: the reading skill is reader-v3's, by Domenico Russo (MIT). Steps 1-3 and 5 free it from the traced
sheet. The same settings are used for every scroll. The only thing used from outside a crop is a rough centre line of the
scroll, to tell the inner face of the papyrus from the outer one.

**New on Dec 25, 2026: [ink readings on eleven misplaced sheets of a Grand Prize scroll, in two scans](#eleven-sheets-of-pherc-1447-put-back-in-place-and-read-in-two-scans).** Eleven published sheets
of PHerc. 1447 lie in the wrong place in their scan, so the ink maps made with them are nearly blank. We put them in place and read them in two scans that were made 19 months apart. The same marks come back in both.
Corrected sheets alone are not new: [vesuvius-mesh-rescue](https://github.com/Mickey123123/vesuvius-mesh-rescue) published them four days earlier, without ink. Our places were found separately and agree with theirs.

![Four sheets of PHerc. 1447: the published ink map, and reader-v3 on the corrected sheet in two scans](figures/1447_before_after.png)

*The same reader (reader-v3) each time; dark is a high ink score. Top: the maps in the open data bucket, white where the sheet left the scroll. The bar is 1 cm. We claim no letters.*

**We are not the first with the 3D ink idea.** Several people published the same approach in December 2026, most of them before us;
see [Related work](#related-work). This is an independent, small version of it, with its tests and its failures written down.

## Results

PHerc. 0841, a scroll that neither reader-v3 nor the open 3D model was trained on. AUC against the organisers' hand-marked
letters, with 95% intervals (0.5 is guessing, 1 is perfect). s1 was also used to choose settings, s2 and s3 were not:

| Method | Needs a traced sheet | s1 | s2 | s3 |
|---|---|---|---|---|
| Open 3D model (stos, made for 2.4 µm), scan enlarged 4x | no | 0.469 (0.444-0.493) | 0.546 (0.515-0.581) | 0.540 (0.512-0.566) |
| **This method** | **no** | **0.900 (0.874-0.920)** | **0.818 (0.778-0.852)** | **0.835 (0.798-0.866)** |
| This method, crops 48 apart (`--every 48`, 1.8 times as many crops) | no | 0.899 (0.873-0.920) | 0.834 (0.795-0.866) | 0.840 (0.807-0.872) |
| This method, flat plane instead of following the layer | no | 0.867 (0.833-0.893) | 0.806 (0.766-0.841) | 0.827 (0.789-0.860) |
| ink9um | yes | 0.778 (0.754-0.809) | 0.721 (0.672-0.766) | 0.733 (0.695-0.766) |
| reader-v3 | yes | 0.915 (0.890-0.935) | 0.855 (0.816-0.888) | 0.835 (0.800-0.872) |
| reader-v4 | yes | 0.899 (0.873-0.919) | 0.816 (0.774-0.851) | 0.827 (0.795-0.859) |
| argus-v3 | yes | 0.928 (0.908-0.945) | 0.848 (0.803-0.886) | 0.853 (0.819-0.885) |

All scores are in `scores/PHerc0841.json`.

**How sure is this?** The three pieces hold only 18 marked letters, and s1 and s3 share some of them. Resampling whole letters
instead of squares gives wider intervals: 0.843-0.939, 0.741-0.879 and 0.748-0.896. The marks are a person's reading of the
same kind of picture; there is no infrared photo to prove them. stos was made for finer scans, so beating it at 9 µm says little.

Without the sheet, the method keeps most of what reader-v3 reads with it. The paired difference to reader-v3 is
-0.015 (-0.035 to 0.002), -0.038 (-0.059 to -0.015) and 0.000 (-0.017 to 0.017). Following the curved layer clearly helps on
s1 (0.033, 0.021 to 0.047); on s2 and s3 the gain is within the noise.

![s1: scan, open 3D model, this method, reader-v3 with a traced sheet, hand-marked ink](figures/0841_s1.png)
![s2](figures/0841_s2.png)
![s3](figures/0841_s3.png)

**On a 2027 Grand Prize scroll.** PHerc. 1447 (8.64 µm, 116 keV), a 9 x 9 mm window of sheet w058, chosen by the published
reader-v3 map alone. Same settings, no changes. The result correlates 0.92 with the published reader-v3 map, 0.85 with
argus-v3 and 0.86 with reader-v4, which all had the traced sheet. This shows agreement, not correctness.
The published hand marks do not reach that window; the marked part of the sheet is scored below.

![PHerc. 1447: scan, this method, reader-v3 and argus-v3 with a traced sheet](figures/1447_w058.png)

**Against hand marks on the same scroll.** Youssef Nader has published
[hand marks](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) for one strip of w058: 2.9 cm², about ten letters.
We wrote down the method and what would count as good or bad [before opening them](scores/1447_marks_method.md), then ran our method
on the whole strip with unchanged settings:

| Reading | Needs a traced sheet | AUC (95% interval) | Unmarked papyrus called ink when 80% of the marks are found |
|---|---|---|---|
| **This method** | **no** | **0.864 (0.832-0.897)** | **25%** |
| reader-v3 | yes | 0.855 (0.823-0.890) | 27% |
| argus-v3 | yes | 0.853 (0.798-0.896) | 26% |
| reader-v4 | yes | 0.846 (0.808-0.883) | 28% |
| ink_9um | yes | 0.701 (0.661-0.741) | 58% |
| v8-in, by the author of the marks | yes | 0.862 (0.838-0.889) | 24% |
| v8-in, tuned on two neighbouring sheets | yes | 0.846 (0.819-0.880) | 27% |

"No traced sheet" means not as input: the sheet only decides which crops to compute and where to look the result up. Intervals here come from whole letters or
3 mm squares, whichever is wider.

This met what we had called good beforehand. **It is a tie with reader-v3, not a win:** the difference is 0.010 (-0.016 to 0.032). Our method runs reader-v3
inside, and the two maps correlate at 0.89, so this is not independent confirmation.

![The marked strip of w058: hand marks, this method, reader-v3](figures/marks_1447_w058.png)

*Dark is a high ink score; the lower half of each map is drawn white, and grey was not marked. The bar is 1 cm. The letters are the reading of the author of the marks, not ours.*

What to keep in mind:

- **It is one strip.** The strokes form only 7 separate groups, so the intervals are rough.
- **The marks are not independent of AI.** Their author ran ink models again and again while editing the sheets, and calls the marks "refined". No infrared
  photo exists. All models here may share a mistake with the marks.
- **Nothing here was trained on these marks,** as far as the authors say; for argus-v3 we do not know. The `w058` in reader-v3's training list is a sheet of
  another scroll, PHerc. 0139. But reader-v3's author had already tested on this strip (0.850 there), and v8-in's author on the same marks (0.862 and 0.845), so those three scores are repeats.
- **Part of the score is knowing where the line of writing runs.** With the marks moved 3 or 5 mm in eight directions our AUC is 0.51 on average, but 0.60 to
  0.66 when they are moved along the line. For reader-v3 it is 0.58 to 0.63.
- **The depth is not sharp here either:** 4 voxels to either side of the sheet the AUC is still 0.86 and 0.83.
- **Where the sheet leaves the papyrus:** the two bad stretches of w058 in [villa issue 3076](https://github.com/ScrollPrize/villa/issues/3076) lie outside the marked strip.
  In the strip 0.5% is as dark as air and 5% is darker than halfway between air and papyrus. Without those the AUCs change by less than 0.005.

Only our scores and the picture are here, not the marks themselves. All numbers: `scores/1447_marks.json`.

**The 3D volume itself.** `predict_volume_follow.py` was run on a box of 896 x 768 x 768 voxels of PHerc. 0841 and the finished
file was looked up along s1 (`check_volume.py`). AUC there is 0.881; reader-v3 with the sheet has 0.887 on the same pixels.
The score at marked ink is highest within 4 voxels of the sheet and is close to the background level 16 voxels (0.15 mm) away.
**It is not sharp enough:** 8 voxels away about 60% of the peak is left, while neighbouring sheets lie about 10 voxels apart, and
about a third of the voxels scored above 0.5 lie in the air between sheets. So ink can show up on the wrong sheet.
Below, one slice through that box, with ink scores above 0.5 in orange. Only s1's letters in it have been checked by hand.

![Slice through the scan, and the same slice with the 3D ink in orange](figures/0841_section.jpg)

That box took 4 minutes on an RTX 5080 (16 GB), about 10 crops a second.

**A whole third of a Grand Prize scroll, and no text.** We ran the method unchanged on the reserved third of PHerc. 1447 (z 16198 to
24297): 73,425 blocks of 128³ voxels, 17 hours on the same card with two restarts. Only 0.5% of the voxels score above 0.6. To look at it we laid 176 surfaces along the
papyrus from the scan alone, and viewed the 77 that follow it over at least 35% of their area. There are blobs of the right size, but
no row of letters. The one clear "letter" lies over a hole in the papyrus (top row). Without a proper traced sheet, faint text could
still be there and missed.

![Three places of PHerc. 1447: our 3D ink, the scan, and both together](figures/1447_places.jpg)

## Does a traced sheet follow the papyrus? A check of 212 published sheets

A 2D reader can only be as good as the sheet it gets. `check_trace.py` measures that in the scan alone, with no ink model and no graphics card: at
random points of the sheet it compares the sheet's direction with the direction of the papyrus layers round it. 0 degrees means that the sheet lies along
the layer, and random directions would give a middle value of 60.

We ran it on every published sheet that comes with coordinates on an 8-10 µm scan of the open data bucket (as of Dec 24, 2026):

| Scroll | Sheets | Follow the papyrus | Leave it in places | Cut across the layers |
|---|---|---|---|---|
| PHerc. 0139 | 38 | 38 | 0 | 0 |
| PHerc. 0172 | 53 | 52 | 1 | 0 |
| PHerc. 0500P2 | 46 | 44 | 2 | 0 |
| PHerc. 0814 | 19 | 19 | 0 | 0 |
| PHerc. 0009B | 18 | 18 | 0 | 0 |
| PHerc. 0343P, 0800, 0841, 0211, 0306B, 0343 | 20 | 20 | 0 | 0 |
| **PHerc. 1447** | **18** | **7** | **0** | **11** |

**The eleven automatic sheets of PHerc. 1447 from May 2, 2025 do not match the scan they are published for** (`20250521151220`). They meet the layers at 50 to 79 degrees,
while the seven later sheets lie at 4 to 7. Do not use the published files with this scan. [The next part](#eleven-sheets-of-pherc-1447-put-back-in-place-and-read-in-two-scans) says why, and gives
corrected ones. (The date conflict of these eleven was found first by others, see there.) In the picture the orange line is the sheet: two of the eleven on the left, two later ones on the right.

![Four sheets of PHerc. 1447 in a slice of the scan](figures/1447_traces.jpg)

"Follows" means that at least 80% of the points are within 20 degrees, "cuts across" that fewer than 40% are. We looked at 40 points per sheet. For PHerc. 1447 it was 300, but the eleven sheets lie partly outside
the papyrus, and the number that could be used was 20 to 300. The check sees direction only. A sheet that jumps to the neighbouring layer and runs on along it passes. It also says nothing about
the mesh itself: `20251105093211-z_dbg_gen_00320` passes here, but falls apart into 153 pieces ([villa issue 1964](https://github.com/ScrollPrize/villa/issues/1964)).
The two checks complete each other: that report found nothing wrong with the shape of the other PHerc. 1447 meshes. A second scan of PHerc. 0172 is stored
in a way our reader does not support and is left out. All values are in `scores/traces.csv`.

Set up first as in [Run it](#run-it).

```
python scripts/check_trace.py SCAN MESH          # one sheet, from the bucket or your own folder
python scripts/draw_trace.py SCAN OUT.jpg MESH   # the picture
python scripts/check_all_traces.py OUT.csv       # everything, a few hours
```

## Eleven sheets of PHerc. 1447, put back in place and read in two scans

PHerc. 1447 is on the 2027 Grand Prize list and has 18 published sheets. Eleven of them run across the papyrus in the scan they are published for, so ink cannot be read with the files as published.
Together they are 38 cm², and about 35 cm² without the papyrus that was traced twice.

**Why, and who was first.**

- [villa issue 1730](https://github.com/ScrollPrize/villa/issues/1730) (kadenpool, September 2026) showed that these eleven were traced on May 2, 2025, while the scan they are listed under, `20250521151220`, was made on May 9.
  It concluded that they were traced on an earlier scan. In [pull request 2273](https://github.com/ScrollPrize/villa/pull/2273) a member of the team put the conflict down to their publishing pipeline.
- [vesuvius-mesh-rescue](https://github.com/Mickey123123/vesuvius-mesh-rescue) (Mickey123123, Dec 21, 2026) published corrected sheets for the May 2025 scan, found from their shape and the scan. We learned of it only after our own work was done.
  **The two solutions agree:** across the sheet they are 1.7 voxels apart in the middle and less than 4 for 98% of all points, while the layers lie about 11 voxels apart. So all eleven are in the same layer in both.
- Transforms from the May 2025 to the December 2026 scan have also been published by [scroll-relink](https://github.com/milosontheGIT/scroll-relink) (Dec 24), [pherc1447-rescan](https://github.com/ckchmod/pherc1447-rescan) (Dec 25)
  and [vesuvius-remount-1447](https://github.com/NicholasWierenga/vesuvius-remount-1447) (Dec 25).

**What this part adds:** ink readings on the corrected sheets, in both scans and with controls; the corrected sheets for the December scan; and a placing tool that was tested where the answer is known.

The published points fit a scan with voxels of about 7.9 µm and the other way up. We infer that scan from the fit; it is not in the open catalogue.

**How we placed them.** No ink model is used, only the scan and the shape of the sheets (`ink3d/place.py`):

1. **Direction.** Turn, flip, stretch and shift all eleven together until they run along the papyrus in a small copy of the scan. We score how well sheet and papyrus point the same way, from 0.33 (chance) to 1. The best place scores 0.97, the best one that is really different 0.89.
2. **Layer.** Across a well-traced sheet the scan usually goes from dark (a gap) to bright (papyrus). The model for this step comes from three later sheets of the same scroll. Shift the eleven until this change is as clear as possible, at full detail.
3. **All together.** One smooth transform for the eleven, with a matrix at five heights. The sheets overlap, so they hold each other in the right layer.

**How sure is the place?** The best evidence is that the two separate solutions agree, see above. Our own checks:

- After the fit, the middle patch of a sheet lies 0 to 1 voxels from the middle of its layer, and 90% of the patches within 1 to 2.
- A second run with other points moves no sheet by more than 1.3 voxels (90% of its points).
- We left each sheet out of the last step and placed it with the transform of the others. Its middle lands within 0.3 voxels of the final place. The first, rough step had seen all eleven, so this is not a fully blind test.
  It cannot be done for `20250502205333`, which lies far below the others.
- We also moved each sheet up to 36 voxels away and fitted it without the others. Ten of the eleven come back to the final place. For some of them the next layer is almost as clear, so one sheet alone is weak evidence.
  `20250502182456` goes to a neighbouring layer instead, because its own is thin, with a gap on both sides. We keep it where the common transform puts it: one layer from `20250502184845`, as in the published files.

**A test with a known answer.** We took three well-traced sheets of another scroll, PHerc. 0139, and moved them away on purpose: turned by 137 degrees, put upside down, shrunk to 0.92, and bent by 10 voxels. The tool saw only
the moved copies. It brought all three back to the right layer: half of each sheet within 1.0 to 1.3 voxels of the true place, measured across the sheet, and 90% within 1.8 to 3.1 (`scripts/check_placing.py`, `scores/0139_known_places.json`).
This is easier than the real task, because these sheets are much larger (16 to 38 cm² instead of 2 to 5).

![A slice of PHerc. 1447 with the sheets as published, and after the correction](figures/1447_moved.jpg)

![Four corrected sheets close up in the scan](figures/1447_close.jpg)

*Four of the corrected sheets at full detail, 3.5 mm wide: the scan, and below it the same place with the sheet in orange. From left: `20250502183421`, `20250502185519`, `20250502182456`, `20250502184201`.*

**Ready to use:** `sheets1447/may` holds the eleven sheets for scan `20250521151220` (made May 2025, 8.64 µm), and `sheets1447/dec` for scan `20261223111419`
(made December 2026, 8.139 µm). Both are tifxyz.

**From one scan to the other.** `scores/1447_may_to_dec.json` takes any point of the May 2025 scan to the December 2026 scan, so other sheets, labels and volumes can be moved too. The scroll bent a little between the scans. The best
single straight transform misses by about 17 voxels near z 1,600, 6 to 8 at z 3,000 to 5,000 and about 10 at the top. So there are twelve heights with a transform each, and a smooth change between them. Of the places
left out of the fit, half are met within 0.82 voxels (7 µm) and 90% within 1.47. It was fitted between z 1,600 and 23,000; do not trust it beyond.
The published transforms named above are alternatives with similar errors.

**On another scroll.** For PHerc. 0125 the organisers have published their own transform between two scans, so our tool can be compared with it. The two agree within 0.08 voxels for half of their 6,661 marked places, and within 0.19 for all.
Without a transform these places are 28 voxels apart.

### Ink readings on them, in two scans

We read each corrected sheet with three public ink readers, in both scans. The two scans were made 19 months apart, with another energy and another voxel size. If a reading
came from scan noise, it would not come back in the other scan.

![Sheet 20250502183421: read in both scans, on the neighbouring papyrus, and close up](figures/1447_two_scans.png)

*Sheet `20250502183421`, turned the right way up; dark is a high ink score. Top: reader-v3 in both scans, and in the December scan 24 voxels to one side of the sheet. Bottom: the same place closer, and with ink_9um.
The neighbouring papyrus is not empty: 40% of it scores as ink, against 19% on the sheet. What is gone there is the pattern.*

| Sheet | cm² | Angle, published | Angle, corrected | Scored as ink, published map | May | December | May against December: reader-v3 | reader-v4 | ink_9um | Control, 0.2 mm to either side |
|---|---|---|---|---|---|---|---|---|---|---|
| `20250502180708` | 2.7 | 79° | 3.5° | 0.9% | 16% | 16% | 0.79 | 0.83 | 0.62 | 0.04, -0.01 |
| `20250502180748` | 2.4 | 50° | 3.4° | 0.9% | 63% | 60% | 0.90 | 0.89 | 0.75 | 0.15, 0.05 |
| `20250502182142` | 2.8 | 50° | 3.4° | 0.1% | 16% | 11% | 0.78 | 0.79 | 0.62 | -0.03, 0.04 |
| `20250502182456` | 4.5 | 53° | 3.5° | 0.9% | 14% | 13% | 0.84 | 0.86 | 0.64 | 0.03, 0.01 |
| `20250502183138` | 1.9 | 53° | 3.5° | 1.4% | 17% | 17% | 0.80 | 0.83 | 0.62 | 0.10, 0.03 |
| `20250502183421` | 4.2 | 51° | 3.6° | 1.1% | 21% | 19% | 0.86 | 0.88 | 0.67 | 0.03, 0.07 |
| `20250502184201` | 3.5 | 72° | 3.5° | 0.1% | 7% | 6% | 0.80 | 0.79 | 0.52 | -0.05, 0.08 |
| `20250502184658` | 4.2 | 56° | 3.8° | 0.4% | 15% | 14% | 0.82 | 0.85 | 0.60 | -0.05, -0.10 |
| `20250502184845` | 4.7 | 68° | 3.9° | 0.3% | 11% | 8% | 0.76 | 0.75 | 0.50 | -0.08, -0.01 |
| `20250502185519` | 3.7 | 68° | 3.7° | 0.0% | 21% | 17% | 0.82 | 0.83 | 0.65 | 0.16, -0.01 |
| `20250502205333` | 3.3 | 69° | 3.5° | 0.1% | 5% | 6% | 0.79 | 0.80 | 0.59 | 0.05, 0.05 |
| `w058`, a part, for comparison | 3.5 | | | | 14% | 10% | 0.84 | | | -0.08 |

"Scored as ink" is the share above one half: first in the reader-v3 map from the open data bucket, counting only the part that was read (most of these sheets lie half outside the scroll there), then in our readings with
reader-v3. The next three columns give the correlation between the May and the December reading, for each reader. The last column is a control: reader-v3 in the
December scan, 24 voxels (0.2 mm) to one side of the sheet and then to the other, against the May reading of the sheet itself. `w058` is one of the organisers' own later sheets, with letters marked by hand.

**What this shows**

- The readings come back: 0.80 for the middle sheet with reader-v3, 0.83 with reader-v4 and 0.62 with ink_9um. For `w058` it is 0.84.
- The match comes from this layer of papyrus and not from our method, the sheet's outline or its holes. On the next papyrus it is gone: between -0.10 and 0.16.
- The match of the two scans used the scans only, never an ink reading.
- Two pairs of sheets were traced separately on largely the same papyrus: `20250502180708` with `20250502183138`, and `20250502184201` with `20250502184845`. Where they share it, their readings agree at 0.87 to 0.92.

**What it does not show**

- **We do not claim any letters.** `20250502183421` has strokes that look like writing, and `20250502185519` has a few. No papyrologist has looked at them.
- Coming back in a second scan does not prove ink. Papyrus has texture, both scans show the same texture (their greys correlate at 0.92), and a reader that takes texture for ink does so twice.
- The readers do not agree fully. reader-v3 and reader-v4 are close relatives (0.80). reader-v3 and ink_9um, trained by different people on partly the same labels, correlate at 0.26 to 0.58, 0.39 for the middle sheet. On the [hand-marked strip of w058](#results), another sheet of this scroll, reader-v3 scores 0.855, reader-v4 0.846 and ink_9um only 0.701. So trust ink_9um least.
- `20250502180748` is dark over 60% of its area. That is far too much for writing.
- Ten of the eleven lie in the innermost turns of the scroll. The sheets have holes, and at least one jumps: over 26% of their overlap `20250502184201` and `20250502184845` lie one layer apart, and on the rest they share a layer.
  That is so in the published files too. We corrected where the sheets lie, not how they were traced.

```
python scripts/place_sheets.py SCAN OUT.json MESH [MESH ...]        # sheets that lie wrong: find where they belong
python scripts/check_placing.py SCAN FOLDER MESH [MESH ...]         # the test with a known answer
python scripts/move_sheets_1447.py OUT_FOLDER                       # the eleven published sheets, corrected for the May scan
python scripts/match_two_scans.py SCAN_A SCAN_B OUT.json --bands 12 # where each point of one scan lies in another
python scripts/match_two_scans.py --move OUT.json MESH NEW_MESH     # carry a sheet over
python scripts/read_traced_sheet.py SCAN MESH OUT --reader reader-v3 reader-v4 ink_9um   # read a sheet; --shift 24 for the control
python scripts/compare_readings.py FOLDER_A FOLDER_B                # how alike two readings are
```

`match_two_scans.py` was tested on PHerc. 1447 and 0125, `place_sheets.py` on PHerc. 1447 and 0139. It needs about 11 GB on the graphics card. The transform of the eleven and its checks are in `scores/1447_moves.json`, the numbers of the table and of the comparisons in `scores/1447_two_scans.json`. Set up first as in [Run it](#run-it).
The two scans above are `PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr` and `PHerc1447/volumes/20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr`. The packed `.vcd3d.zarr` scans are read directly.
For example, one sheet read in the December scan:

```
python scripts/read_traced_sheet.py PHerc1447/volumes/20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr sheets1447/dec/20250502183421-auto_grown_20250502161744358 readings
```

## Run it

Python 3.12 or 3.13 and an NVIDIA card. Scans are read piece by piece from the open data bucket, and the reader's weights
(138 MB) are downloaded once and checked.

```
uv sync
export INK3D_DATA=/path/to/cache PYTHONPATH=.
python scripts/predict_volume_follow.py SCAN OUT.zarr --z Z0 Z1
```

`SCAN` is the path of a scan in the bucket, for example `PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr`.
`--z` is a z-range in full-size voxels, `--box Z0 Z1 Y0 Y1 X0 X1` a smaller part, and neither means the whole scan. The output is OME-Zarr on the
scan's own grid: 0 is no papyrus, 1-255 an ink score from 0 to 1 (a ranking, not a probability). It can be interrupted and
started again, and several cards can work on different z-ranges of the same output. `--centre` takes an umbilicus file; without it the middle of the scan's papyrus mask is used. The centre lines behind our numbers
are in `centres/`.

Suggested slab for looking at it: 4 voxels either side of the sheet, highest value.

To repeat the test: `fetch_sheets.py`, `prepare_sheet.py s1 20260220213127-w00` (s2 `20260221022814-auto_grown_20260220174252405`,
s3 `20260220214732-auto_grown_20260220144552896`), `predict_sheet_follow.py s1 follow`, then
`score_sheet.py s1 pub_reader-v3 follow`. `check_reader.py` compares the rebuilt network with the published map.
For the stos row, put [stos-25.57m-linear-fs4.pt](https://huggingface.co/scrollprize/stos) into `$INK3D_DATA` and run `predict_sheet.py s1 stos stos`.
For PHerc. 1447: `prepare_open_sheet.py`, then `predict_sheet_follow.py` with the same name. For the hand marks: download `w058/` of Youssef Nader's set,
then `prepare_marks_1447.py FOLDER`, `predict_sheet_follow.py w058m follow` and `score_marks_1447.py`.

`python -m unittest discover tests` checks the geometry on made-up layers in under a minute, without a scan or weights.

## Related work

All read ink in 3D without a traced sheet, at 8-9 µm. The scores are for the public PHerc. 0841 benchmark of
[villa pull request 2877](https://github.com/ScrollPrize/villa/pull/2877) (60,213 points, mean AUC of three pieces) and were
published by each project. Ours were computed by our own copy of that benchmark, so allow about 0.01.

| Project | Public since | At the surface | Maximum within 4 voxels |
|---|---|---|---|
| [yupengtang/vesuvius-3d-ink](https://github.com/yupengtang/vesuvius-3d-ink), with finished volumes of five scrolls | Dec 23 | 0.876 | 0.878 |
| **This repository** | Dec 23 | 0.876 | 0.851 |
| [ToukoUrsin/ink3d](https://github.com/ToukoUrsin/ink3d) | Dec 22 | 0.795 | 0.855 |
| [yuichi916/vesuvius-ink3d](https://github.com/yuichi916/vesuvius-ink3d) | Dec 13 | not given | 0.828 |
| [ericnyt/vesuvius-3d-recto-stos](https://github.com/ericnyt/vesuvius-3d-recto-stos) | Dec 13 | 0.750 | 0.812 |
| Organisers' stos on this scan (made for 2.4 µm) | | 0.550 | 0.546 |

[Grudgeboy/incrop-3d-ink](https://github.com/Grudgeboy/incrop-3d-ink) (Dec 13) works along the same lines. These pieces hold few letters and some
projects chose settings on this scroll (we used s1), so small differences mean nothing. If you only want ink to look at, start with yupengtang's volumes.

## How the test works

PHerc. 0841 is the scroll the community keeps for validation. The organisers traced three pieces of it (`s1`, `s2`, `s3`
here; s1 and s3 share 7% of their papyrus) on the 9.37 µm scan and marked letters by hand.

- A pixel's reading is the smooth maximum of a model's logits within 4 voxels (37 µm) of the sheet.
- AUC is over all hand-marked pixels: 0.5 is guessing, 1 is perfect. Intervals are 95%, from resampling 0.6 mm squares.
- For the 3D methods the traced sheet only decides which crops to compute and where to look the result up. The crops lie on
  a fixed grid, 64 voxels apart, and are not centred on the sheet.
- The 2D readers' numbers are the organisers' published maps, scored on the same pixels. They had the traced sheet as input.

## Limits

- It inherits reader-v3's limits: where reader-v3 is blind with a perfect sheet, this is blind too.
- It reads whatever layer passes through each depth. Where layers cross, tear or fold inside 2.4 mm, the fitted surface is wrong.
- The scores say how well ink is ranked against blank papyrus on known text. They do not prove text anywhere new.
- The centre line matters. With the wrong side taken for the inner face, three test crops fell from 0.97, 0.90 and 0.84 to
  0.75, 0.58 and 0.60. Near the middle of a scroll, give a proper umbilicus file with `--centre`.
- Ink bleeds towards the neighbouring sheet, as described above.

## What did not work

None of these is part of the method. Code for the training attempts is in `earlier/`.

- **Making the ink thinner afterwards.** We kept a voxel's score only where it is the highest within 6 to 10 voxels along the
  papyrus direction, and lowered the rest. On s1 the AUC fell from 0.881 to between 0.73 and 0.81, and the share of the peak left 8 voxels
  away stayed at about 0.6. The reader looks at 17 layers at once, so its answer has no sharp depth that could be found later.
- **Setting air to zero** (scan grey below 70) removes the third of the high scores that lie between sheets, but the AUC along s1 falls
  from 0.881 to 0.862, because the traced sheet itself runs through small gaps. We leave the volume as it is and suggest the mask for viewing.

- **Retraining the open 2.4 µm model on coarse scans** (scans enlarged 4x, 0.3 mm windows, 3D scribble labels) reached AUC
  0.886 on a held-back slab of a training scroll and only 0.54-0.57 on PHerc. 0841. A held-back slab of a familiar scroll
  says little about a new one.
- **Training a 3D network from scratch** on hand-labelled sheets and on sheets labelled by a 2.4 µm reading stayed near guessing on cubes cut along the scan's own
  axes (validation AUC 0.53-0.55). On cubes turned so that the papyrus lies flat the same network did better, 0.59 after
  2,000 steps and 0.63 after 6,000, when it was stopped for the method above.
- **Trusting the canvas ratio of two copies of a sheet.** Mesh points are cell centres, so labels drawn on the fine canvas
  land 6-7 coarse pixels off. `ink3d/surface.py` fits the two meshes in space instead.

## Data used

- Training: none by us. reader-v3 was trained by its author on 99 sheets of eight objects: PHerc. 0139 (34), 0500P2 (18),
  0009B (14), 0814 (9), Paris 4 (8), 1667 (6), 0343P (6) and 0172 (4). None is a 2027 Grand Prize scroll, so no reserved
  region was used. Every sheet is listed in its
  [training config](https://github.com/DomRusso2/reader-v3/blob/main/train_config.json); the labels its author made are in
  [reader-v2-labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels), the other labels are the organisers'.
  It did not see PHerc. 0841 or PHerc. 1447, and the 3D ink prize rules list it as allowed. Its author did look at PHerc. 0841
  while developing it, and tested it on two marked strips of PHerc. 1447, so both scrolls are unseen in training but not untouched.
- Settings were chosen while looking at one sheet of PHerc. 0814 and at s1 of PHerc. 0841, never at s2, s3 or PHerc. 1447. s2 and
  s3 were scored with three spacings along the way; the spacing was still picked on s1, although s2 does better with a denser one.
- The attempts in `earlier/` trained on PHerc. 0139, 0814, 0009B, 0500P2, 0343P, 1667 and Paris 4, never on a 2027 Grand
  Prize scroll.

## Credits and licences

- Code: MIT. `ink3d/reader.py` follows the organisers' network code (MIT, ScrollPrize/villa, licence in
  `third_party/koine_machines`). `third_party/stos` is their 3D ink network (MIT).
- reader-v3 weights: Domenico Russo, MIT. Downloaded, not copied here.
- reader-v4 (Domenico Russo) and ink_9um (Vesuvius Challenge) are downloaded the same way when asked for.
- Scans, meshes, labels and published readings: Vesuvius Challenge open data, CC BY-NC 4.0. Not copied here.
  `figures/` and the corrected sheets in `sheets1447/` are made from them and are shared under CC BY-NC 4.0 too.
- Hand marks of w058 and the two v8-in readings: [Youssef Nader](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces), CC BY-NC 4.0.
  Not copied here, except as a small picture in `figures/marks_1447_w058.png`: redrawn on the organisers' grid, reduced, under the same licence.
- Code and text were written with an AI model (Claude, by Anthropic), directed by the author.
