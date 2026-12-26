# Scoring against the hand marks of PHerc. 1447, sheet w058: the method, written before the marks were opened

Written on Dec 25, 2026, 10:50 PM Pacific. At this point the files `inklabels.png` and `mask.png` had not been downloaded.

**Marks.** `w058/labels` in [ink-8um-pherc1447-surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces)
by Youssef Nader (CC BY-NC 4.0), revision 7e4d918. Ink is a mark above 127. Only pixels inside the certainty mask count.

**Known before the scoring.** The data card gives AUC 0.862 for its base model v8-in and 0.845 for its fine-tuned model on these
marks. The author of reader-v3 has already scored it on two windows of this scroll with these marks (mean AUC 0.807). So the
reader-v3 score is a repeat. The score of our 3D method is new. Our 3D result for one 9 x 9 mm window was already published here.

**Was anything trained on these marks?** Our method trains nothing; it uses reader-v3. The training config of reader-v3 has no sheet
of PHerc. 1447. (It lists a `w058` of PHerc. 0139, another scroll.) reader-v4 was built from the same training sheets. ink_9um names
PHerc. 0139, 1667, 0814 and Paris 4. v8-in was trained without PHerc. 1447. `loo_w058` was trained on the neighbours w060 and w062,
marked by the same person. For argus-v3 we do not know. The model fine-tuned on w058 itself is left out.
**The marks are not independent of AI:** the data card says ink was predicted again and again while the sheets were edited, and calls
the marks "refined". The author of reader-v3 looked at this sheet while testing. So this is unseen in training, not untouched.

**Area.** Every pixel of the certainty mask that both readings cover, on the organisers' version of the sheet
(`20260928183143-w058`). The 3D method is run on all of it, with the published settings and no changes. The marks are carried over by
position in the scan. A second table covers only the window published before; reader-v3's own map chose that window, which favours it.

**Readings.** Ours: the smooth maximum within 4 voxels of the sheet, as for PHerc. 0841. reader-v3: the organisers' published map.
For comparison only: argus-v3, reader-v4, ink_9um, v8-in, `loo_w058`.

**Scores.** (1) AUC, 0.5 is guessing. (2) How much unmarked papyrus is called ink when 80% of the marked ink is found, the measure
reader-v3's author uses. (3) The difference between ours and reader-v3.

**Intervals.** 95%, by drawing whole letters again, 2,000 times. A letter is a group of marked strokes less than 0.25 mm apart; groups
under 0.1 mm² join the nearest letter. Every unmarked pixel goes with its nearest letter. As a check, the same with squares of 3 mm;
the wider of the two is reported as the interval.

**What counts as good or bad (our 3D method, whole mask).**
- Good: AUC at least 0.80, the whole interval above 0.70, and at most 0.05 below reader-v3.
- Bad: AUC below 0.65, or an interval that reaches 0.55.
- Anything else is mixed, and is called that.

**Control.** The marks are moved by 3 and 5 mm in eight directions. The AUC should fall to about 0.5. If it stays above 0.6, the score
partly measures where on the sheet the text is, not the letters.

**Where the sheet leaves the papyrus.** [villa issue 3076](https://github.com/ScrollPrize/villa/issues/3076) names two stretches: rows 30 to
139 and 110 to 219, both columns 250 to 360 of the mesh. We also measure it: a pixel is off the papyrus if the mean scan
brightness within 3 voxels of the sheet, averaged over 0.3 mm, is below half of the sheet's median. Scores are given with and without both.

**Whatever comes out is published in the README, good or bad.**

---

## Changes and additions after the marks were opened (Dec 25, 2026, late evening)

Everything above this line is as it was committed before the download (commit fb23477).

1. **The second table fell away.** The marks do not reach the 9 x 9 mm window published before.
2. **The rule for "off the papyrus" was wrong.** Air in this scan is about 55% as bright as the sheet, so "below half" can hardly happen, not
   even in the known hole of issue 3076. Two limits were added: 60% of the sheet's median, and halfway between hole and sheet.
3. **Added:** both maps blurred by the same amounts, to see whether our score only comes from a smoother map. It does not.
4. The strokes make 7 groups, not single letters: some letters touch.
5. The author of reader-v3 gives 0.850 for this sheet alone. The file with that number was downloaded 21 seconds before the method was committed, in the
   same step that wrote the method. It was not used to set the rules, which were already written, but the times alone cannot show that.
6. **The time at the top, 10:50 PM, is wrong.** The method was committed at 10:41:43 PM and the marks were downloaded at 10:41:44 PM.
