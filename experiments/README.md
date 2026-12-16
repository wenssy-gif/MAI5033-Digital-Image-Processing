# Development and historical experiments

These files retain the context of work that preceded the authoritative submission. Use the root README to reproduce the assessed pipeline. Historical paths, data access and package assumptions belong to their original workspaces. The folders here serve as research records.

| Folder | Provenance and use |
| --- | --- |
| [records/](records/) | Earlier measurements selected by the author for the latest submission archive, including A1 run 003, A2 detector/mask/speed results and the pre-correction codec comparison. |
| [development/](development/) | Distinct files from the original project, including A1 runs 001–003, the experimental drivers, A2 label diagnostics and Task B development utilities. |
| [baseline/](baseline/) | Distinct files from the historical submission using the earlier lossy video path. |
| [codec-release/](codec-release/) | Distinct files from the FFV1/H.264 release that preceded the final frame-303 correction. The archived release notes record reproduced decoded frames. |

The [implementation comparison](../documentation/implementation_comparison.csv) lists SHA-256 digests for each version studied and points to retained variants. The codec release has the same runner, A1, A3–A5 and B1–B2 bytes as the latest package. Its A2 differs by the frame-303 correction, comments and the review-count output field. The earlier baseline uses its own runner and lossy stage outputs. The Task B full-width baseline is part of the assessed B2 evaluator, so the historical metrics can be traced to the exact baseline definition. [Final B2 source](../src/task_b/b2_evaluation.py)

Start with [APPENDIX.md](../APPENDIX.md) to locate a report claim. Use the [evidence inventory](../documentation/evidence_inventory.csv) for files represented by identical copies or retained only at their original source.
