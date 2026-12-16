# A1: illumination classification and brightness enhancement

This component implements A1 only. See `documentation/a1_results.md` for measured
results, limitations and the evidence index. The verified input directory is
literally `Task_A:` (including its colon).

## Run with the existing Anaconda environment

No installation or environment update is required. The explicit dependencies
are the Python standard library, OpenCV, NumPy and Matplotlib.

```bash
cd development-workspace
/opt/anaconda3/bin/python src/task_a/a1.py \
  --input 'Task_A:/street.mp4' \
  --output outputs/task_a/a1/street_a1_repeat.mp4
```

Use a new output filename for each run. The program deliberately refuses to
overwrite an existing video, its JSON sidecar, or the source. The delivered
`outputs/task_a/a1/street_a1.mp4` already exists after verification.

The JSON sidecar records the configuration, sampled brightness measurements,
decision, timing, hashes and complete video-decoding check. A `day` or
`ambiguous` decision copies an MP4 byte-for-byte. An ambiguous result requires
review before any enhancement decision. A confident `night` decision applies
the same enhancement parameters to every frame. Here `night` is an intensity
heuristic; it does not establish the actual time of capture.

Enhanced exports contain video only, using OpenCV's `mp4v` writer. The supplied
street clip is silent. Audio preservation and variable-frame-rate inputs are
outside this component's verified capabilities. Inputs need valid constant
frame rate metadata; enhanced MP4 output requires even frame dimensions.

## Configuration and reuse

`a1_config.json` contains the configuration selected on calibration blocks:
detector threshold, ambiguity margin, minimum temporal agreement, cue ratios,
sampling interval, analysis width, enhancement method and parameter. Supply a
different JSON file with `--config path/to/config.json` when investigating new
inputs. Keep evaluation settings and results together; do not retune the
delivered configuration against the held-out samples.

The baseline threshold is retained for comparison; the production decision
uses the robust multi-cue detector. `LuminanceEnhancer` accepts `none`,
`additive`, `gamma` or `clahe`. Gamma uses the convention
`Y_out = 255 * (Y_in / 255) ** gamma`, so values below one brighten the image.
Only Y is transformed in YCrCb; Cr/Cb are retained before conversion back to
BGR. This does not guarantee recovery of the original scene's colours.

For additional genuine clips, invoke the same entry point with a new `--input`
and a distinct output path. No filename is used to determine classification.
Do not use presenter, end-screen or sample-output clips as substitute locations.

## Repeat the experiments and tests

```bash
/opt/anaconda3/bin/python src/task_a/a1_experiments.py --run-name run_004
/opt/anaconda3/bin/python -m unittest discover -s src/task_a -p 'test_a1.py' -v
```

Choose an unused run name. `evaluation/task_a/a1/protocol.json` records the
temporal split, seed, synthetic cases and candidate grids. The harness selects
settings using calibration samples, saves the frozen configuration, and then
evaluates the held-out blocks. It also decodes the genuine and synthetic video
exports, checks original hashes and reopens generated images/tables. Synthetic
data are kept under the evaluation directory, separate from lecturer inputs.
Runtime measurements vary with hardware load. No genuine night accuracy is
estimated from these experiments.

`run_003` is the authoritative corrected run. Earlier runs are retained as
development records and are not the source of the final numerical conclusions.

## VS Code and Spyder

Select `/opt/anaconda3/bin/python` as the interpreter. In VS Code, use its
terminal and the commands above. In Spyder, configure that interpreter and
execute the following in its Python console, using a fresh output path:

```python
import sys
sys.path.insert(0, 'development-workspace/src/task_a')
from a1 import main
main(['--output', 'development-workspace/outputs/task_a/a1/street_spyder.mp4'])
```

Alternatively, open `a1.py` and set its per-file command-line options to the
desired input/output/config arguments. File paths are resolved from the source
file for defaults, so the default input does not depend on the IDE working
directory. Command-line execution is verified; the graphical IDEs have not
been launched as part of this validation.

## Source responsibilities

| File | Responsibility |
|---|---|
| `a1.py` | Sampling, metrics, classification, fixed luminance enhancement, safe video processing and CLI |
| `a1_config.json` | Frozen calibration-selected settings |
| `a1_experiments.py` | Reproducible comparison, synthetic generation, timing, figures and evidence validation |
| `test_a1.py` | Numerical, temporal, video, quality-metric and file-safety regression tests |

No A2–A5 or Task B implementation is included.
