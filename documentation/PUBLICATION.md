# Sharing permissions and private publication

This is a local assessment repository awaiting the author’s inventory and sharing approval. The initial Git commit is the proposed private GitHub payload. Review the [file-level inventory](evidence_inventory.csv) before publishing.

## Asset review

| Material | Location and decision |
| --- | --- |
| Raw street footage, presenter, end screen, watermarks and lecturer’s sample video | The authorised source package supplies the five runtime assets listed in the [Task A instructions](../Task_A/README.md). The comparison AVI stays in the earlier original project folders. Raw, intermediate, synthetic and annotated video imagery requires clearance. |
| Page images, reference crops and document-content derivatives | The [Task B instructions](../Task_B/README.md) identify the supplied pages and reference crops. The 54 final crops, eight overlays and selected historic comparison images stay local. Coordinate annotations and numerical metrics are included for review. |
| Assessment brief, report and figures | The local review area holds the lecturer’s brief, the exact final Word report and five source-derived standalone figures. The other four [report figures](../report_figures/README.md) are numerical charts in Git. The original Word report embeds all nine figures and identifies the student. |
| Final video | `.local-review/Supporting_Evidence/task_a_final.mp4` is the exact validated output. The author reviewed it. Presenter visibility, residual identifiability and asset permissions still require consideration before any distribution. |
| Third-party model | The exact [YuNet ONNX model](../models/face_detection_yunet_2026may.onnx) and its [MIT licence](../models/YuNet_LICENSE.txt) were retained as supplied. The upstream project provides the model and its licence. [OpenCV Zoo YuNet model](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| Project rights and private metadata | The candidate includes the author’s academic attribution. Student-number references and personal home-directory paths are excluded from the tracked tree. The upstream licence retains its original copyright notice. No blanket licence has been applied to the project or lecturer assets. |
| Archives, duplicates and temporary material | The original ZIPs and obsolete Word report remain with their source folders. Duplicate files are cross-referenced in the inventory. Finder metadata, interpreter caches and transient output directories are outside Git. |

The local review root `.local-review/` is ignored by Git. It contains permission-controlled material and should stay local until each proposed item has clearance. Repository privacy limits audience access and does not grant redistribution rights.

## File-size review

Ordinary GitHub Git pushes warn for files over 50 MiB and block files over 100 MiB. The browser upload limit is 25 MiB per file. The original inventory contains three files above the 100 MiB threshold, all outside this repository’s Git history. [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

| Original source group and path | Bytes | Decision |
| --- | ---: | --- |
| Codec release · `outputs/task_a/a4/street_a4.avi` | 657,443,460 | Keep the FFV1 intermediate at source. |
| Codec release · `outputs/task_a/a3/street_a3.avi` | 650,073,490 | Keep the FFV1 intermediate at source. |
| Codec release · `outputs/task_a/a2/consolidated/street_a2_consolidated.avi` | 642,564,744 | Keep the FFV1 intermediate at source. |
| Development · `documentation/a1_source_and_evidence.zip` | 86,068,209 | Retain original, with contents already represented by source files. |
| Original submission ZIP | 57,339,110 | Retain locally because it includes restricted assets. |

The final MP4 is approximately 10.72 MiB. If cleared for hosting later, it can be attached to a private release when reviewers need the validated binary with the corresponding commit. If an essential, cleared binary must be versioned and exceeds the ordinary Git limit, use Git LFS with the applicable account limits. The lossless intermediates are reproducible and can remain in local storage. [GitHub Releases](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) · [Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage)

## Publish with GitHub Desktop after approval

1. Sign in to the intended GitHub account in GitHub Desktop. Choose **File → Add Local Repository** and select the existing `MAI5033-Digital-Image-Processing` folder.
2. Inspect the commit under **History**. Check the file list against the approved inventory and confirm the local review folder and supplied inputs are absent. The following commands show the proposed commit and the tracked paths.

   ```bash
   git status --short --branch
   git log -1 --oneline
   git ls-tree -r --name-only HEAD
   git remote -v
   ```

3. Choose **Publish repository**. Check the owner and repository name, keep **Keep this code private** selected and confirm publication only after approval. Open the repository on GitHub and verify the **Private** badge. Grant the lecturer access only through the approved assessment-sharing process.

[Add a local repository in GitHub Desktop](https://docs.github.com/en/desktop/adding-and-cloning-repositories/adding-a-repository-from-your-local-computer-to-github-desktop?platform=mac) · [Publish with GitHub Desktop](https://docs.github.com/en/desktop/overview/creating-your-first-repository-using-github-desktop#part-4-publishing-your-repository-to-github)
