# MAI5033 eLearn submission checklist

## Upload files

- `MAI5033_Technical_Report_Final.docx`
- `MAI5033_Source_Code.zip`

The lecturer’s seven-page brief requires an individual technical report and source code on eLearn by **18 December 2026 at 11:59 p.m.** The brief specifies Word, one column, single spacing, 12-point Times New Roman, and 2,000–2,500 words. It permits diagrams and gives no required source archive name or separate evidence upload. The ZIP contains the runner, all source stages, required input and reference assets, tested dependency versions, the YuNet model and licence, and the execution README. If eLearn only accepts source files individually, extract this same ZIP and follow the portal’s file handling instructions.

## Verification

- **Report format.** One column, single spacing, 12-point Times New Roman. The main text is 2,412 words including headings and captions, excluding the title and references. The pre-reference count with the title block is 2,438. The full document including references is 2,734. The lecturer does not specify a convention for counting references.
- **Task A.** The recreated video is H.264 MP4 with 1,633 decoded frames at 1280 × 720 and 30 FPS. The end-screen cut is at frame 1,034 (34.47 s). The frame 303 correction is scoped by the existing source fingerprint. The submitted runner processes the supplied street clip. The nighttime branch was evaluated on synthetic low-light footage in the earlier experiment. The final video is silent, as is the lecturer’s sample.
- **Task B.** The clean run reproduced 54 paragraph crops and eight overlays. Numbering and order matched the supplied references. Forty-seven reference boxes remain AI-assisted and require independent review.
- **Execution.** All seven stages completed from a clean project copy on Apple Silicon macOS with Python 3.14.6. A repeat invocation in the completed copy hit the existing-output guard. The 148.77 s run time excludes preflight. Other platforms and a fresh dependency installation were outside this check.

## Supporting evidence for review

`Supporting_Evidence/` holds the final video, the ordered Task B review set, technical verification records and selected historical measurements. Use it locally or attach it if requested by the lecturer. The source ZIP generates the lossless intermediates and evaluation outputs when run. The large AVIs, old reports, development copies and unneeded sample video are stored separately from this package.

## Personal checks before upload

1. Review frame 303 and the rest of the final video for any remaining identifiable camera-facing faces.
2. Review the 54 crops with the eight source overlays and adjudicate the 47 provisional boxes as needed. See `Supporting_Evidence/Task_B_Manual_Review/README.md`.
3. Confirm the upload slots and size limits on eLearn, then upload the report and code yourself.
