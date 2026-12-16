# Development annotations

AI-assisted independent visual annotation. Human verification required. All eight original 1280 × 720 frames were reviewed without detector output. Face IDs start at 1 in each frame and follow JSON order from left to right. Boxes use original pixel coordinates [x1, y1, x2, y2] with exclusive right and bottom edges. The sheet is scaled. Inspect the individual PNGs at full resolution.

## Review decisions

- 90 and 120 — Excluded the distant left pedestrian whose facial features are blurred or hidden. Included the softer but discernible face on the right.
- 180 and 330 — Included the turned profile (ID 3) with visible eye, nose, mouth and chin.
- 210 — Included ID 5 behind the passing pedestrian. One eye, nose and part of the mouth remain visible. Box limited to the exposed region.
- 270 — Included ID 2 despite slight overlap at the cheek and ID 5 at the right edge. Excluded the distant rear view by the advertising board, also visible in 330.
- 390 — Included ID 4 at the right as a borderline case. The forehead, eye region and part of the cheek remain visible above and beside the shoulder. The lower face is hidden.
- 420 — Excluded the white-haired person behind ID 2 and the dark-haired person behind ID 4. Too little facial detail remains. ID 4 is clipped to the right image boundary. IDs 1 and 2 are out of focus but discernible.

Printed figures were excluded throughout. Review the occlusion decisions before using these labels for method selection.
