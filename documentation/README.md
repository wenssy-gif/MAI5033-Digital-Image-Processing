# Evidence provenance and inventory

Start with the [report-to-evidence map](../APPENDIX.md). The [file inventory](evidence_inventory.csv) records the source group, relative source path, original byte count and SHA-256, disposition, repository location and reason. The [implementation comparison](implementation_comparison.csv) compares the authoritative runtime files with the development, codec release and baseline builds.

| Source group | Role |
| --- | --- |
| Final package | Authority for the assessed pipeline, report, correction records, final outputs and selected historical experiments. Paths under `MAI5033_Source_Code/` are relative to that submission folder. |
| Development | Original final-project workspace and lecturer brief. Supplies inspection, design, investigation and experimental history. |
| Codec release | Earlier FFV1/H.264 release used for quality, efficiency and reproducibility comparisons. |
| Historical submission | Earlier lossy pipeline retained for baseline implementation and comparison only. |
| Original checklist | Standalone submission checklist. Its suggested upload filenames reflect the earlier packaging stage. |
| Submission ZIP | Original ZIP retained alongside the submission folder. Its substantive entries were verified against the current extracted folder. |

In the inventory, **tracked** means included in the proposed Git tree. **Local only** means copied under the Git-ignored review area. **Exact duplicate** points to an equivalent source copy represented elsewhere. **Kept at source** means the original remains available at its original location. Figure paths containing `!` identify a member of the Word archive. Source groups use neutral labels to keep the student number and host paths out of the tracked inventory. The original path spelling for the historical `Task_A:` and `Task_B:` directories is preserved in source provenance.

Historical workspace prefixes were redacted in selected text records and relative links were adapted where files moved. Historical claims, dataset splits, coordinates, settings, measurements and annotation statuses retain their recorded values. The untouched originals remain the authority for raw text, environment paths and experiment instructions. The inventory identifies such presentation changes row by row.

The three pre-existing supplementary ZIPs were inspected. Their 125, 69 and nine substantive entries, respectively, were already represented by identical source files. The original archives remain in place. The Word report’s nine embedded images are individually accounted for.

## Files unavailable in the inspected archive

The codec investigation includes its sample protocol, ROI definition, recorded numbers and historical runtime sources. A standalone codec benchmark driver and an itemised earlier decoded-frame repeat comparison were not located. The [original codec release notes](../experiments/codec-release/RELEASE_NOTES.md) record the repeat result. The latest output-guard repeat is documented in the [submission checklist](../Supporting_Evidence/Verification/SUBMISSION_CHECKLIST.md). Its separate console transcript was not located. The [appendix](../APPENDIX.md) identifies evidence types and validation limitations claim by claim.

See the [asset and publication review](PUBLICATION.md) for categories withheld from Git and current GitHub size limits.
