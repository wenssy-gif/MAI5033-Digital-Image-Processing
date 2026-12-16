# Audit annotation review

AI-assisted independent visual annotation requiring human verification. Each original was inspected without detector outputs. As in development, boxes cover discernible facial features from forehead to chin, limited to the visible region under occlusion or cropping. Exclude printed faces, rear views and indistinct regions. IDs restart at 1 per frame in JSON order from left to right. Coordinates are original 1280 × 720 pixels with exclusive right and bottom edges. Use the full-size PNGs to verify the scaled contact sheet.

## Decisions for review

- 570 — Only the man facing forward is clearly visible. Excluded the narrow eye fragment to his left and forehead behind the foreground pedestrian.
- 630 — Included the soft but discernible face at left and turned face with glasses. Excluded rear views.
- 660 — Included ID 2 despite foreground overlap. Excluded the distant blurred, partly hidden person in a dark hat and the people turned away at left.
- 720 — Borderline ID 1 is a blurred cyclist. Both eye regions and nose remain visible, though a shoulder obscures part of the lower face. Confirm eligibility alongside 660.
- 750 — Included the two profiles and the partly covered face behind the red sweater. Background pedestrians show insufficient facial detail.
- 810 — ID 3 is clipped at the right edge. One eye, cheek and parts of the nose and mouth remain visible.
- 900 — One live face. Excluded the advertisement.
- 1005 — No discernible live face. The face at right is printed.

No audit evaluation was performed.
