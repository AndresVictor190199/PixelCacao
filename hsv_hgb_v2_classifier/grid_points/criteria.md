# Point classes - agreed rule (2026-12-09)

Label the single pixel inside the small square. Judge its colour against the
healthy green **of the same leaf in the same photo**, never against other
photos: the light changes between sessions. Zoom out (-) and the context view
help you see the whole leaf.

## Decide in this order: the first answer that fits is the label

1. **Not leaf (X / 5)**: the pixel is not on a leaf blade: tarp, pot, soil,
   concrete, stem, petiole, or a hole in the leaf. A dead leaf lying on the
   tarp *is* leaf: answer by its colour. Stems are narrow, round and of even
   width; leaves are flat and show veins.
2. **Uncertain (U / 4)**: you cannot see the tissue:
   - glare (a smooth bright sheen with soft edges and no texture);
   - a shadow so dark that no colour can be read;
   - a blurred pixel that mixes two classes.

   Use it only for points you truly cannot decide, not for points that are
   merely hard.
3. **Necrotic (D / 3)**: dead tissue.
   - Colours: brown, red-brown, tan, beige, straw, cream, bleached white, or
     dull olive-khaki.
   - Usually dry, papery, matte, cracked, curled or torn, often with a
     darker rim.
   - Short form: *it has lost the green and it is NOT clearly yellow*.
4. **Chlorotic (Y / 2)**: living tissue that lost its green and is clearly
   yellow.
   - Lemon, golden or lime-yellow, clearly yellower than the healthy green of
     the same leaf.
   - Smooth and intact, with the same texture as living leaf.
   - Yellow halos around spots and yellowing between veins count.
5. **Healthy (G / 1)**: green, in any shade. Sunlit, light, dark or in
   shadow (a shadow keeps the same green, only darker), and the normally
   paler midrib and veins.

## The three hard calls

- **Pale tissue: chlorotic or necrotic?** Saturated yellow (lemon, golden,
  lime) is chlorotic. Washed-out or brownish (cream, beige, straw, tan,
  whitish) is necrotic.
- **Dark tissue: healthy or necrotic?** If it has the same green hue as the
  leaf beside it and its edge follows the outline of a shadow, it is healthy.
  If its hue is browner or more olive than the green beside it and its edge
  follows a lesion or the leaf margin, it is necrotic. If it is too dark to
  see a hue, it is uncertain.
- **Light green: healthy or chlorotic?** Chlorotic only if it is clearly
  yellower than the healthy parts of that leaf. Just brighter or sunlit is
  healthy.

## Why this rule

Chlorotic tissue is alive: it has lost chlorophyll and shows its yellow
pigments. Once tissue dies and dries, the yellow fades and turns brown, so
washed-out or brownish tissue counts as dead. A separate "dull" class would
break the three-class comparison of the paper.

## Rules while labelling

- Label alone. Do not look at another annotator's labels before you submit.
- Do not change screen brightness, contrast or night-light settings during a
  session.
- Pause (P) when you stop. The timer also stops when the window loses focus,
  and after one minute without a key press or click.
- After submitting, use the 'comment' command for any mistake you notice.

## Examples (boxes 1-4; left: what the window shows, right: a wider view)

Look-alikes first: the same question, two different answers.

![contrast](atlas/atlas_contrast.jpg)

Healthy

![healthy](atlas/atlas_healthy.jpg)

Chlorotic

![chlorotic](atlas/atlas_chlorotic.jpg)

Necrotic: typical brown

![necrotic_typical](atlas/atlas_necrotic_typical.jpg)

Necrotic: pale (cream, beige, straw, bleached)

![necrotic_pale](atlas/atlas_necrotic_pale.jpg)

Necrotic: dull dark (olive-khaki, dark brown)

![necrotic_dull_dark](atlas/atlas_necrotic_dull_dark.jpg)

Not leaf

![not_leaf](atlas/atlas_not_leaf.jpg)

Uncertain

![uncertain](atlas/atlas_uncertain.jpg)
