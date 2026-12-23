# BalloonBench

A benchmark for programs that read dimensions and tolerances off engineering drawings.

It generates machine parts, draws them the way a drafter would, and keeps the exact answer for every number and symbol on the sheet. You can then measure what a model reads correctly, and check a drawing against the 3D part it describes.

![A generated drawing of a flange with a section view, tolerances and a bolt circle](docs/images/drawing.png)

This sheet and its 3D part were made by the code in this repository. So was the answer key, shown here as boxes: blue for dimensions, red for geometric tolerances, green for datums.

![The same drawing with a box around every dimension, tolerance and datum](docs/images/ground-truth.png)

## What's in it

- **Drawings:** five kinds of part (flanges, housings, plates and brackets, shafts, valve bodies) in five drawing styles. Each comes as PDF, PNG and DXF, with the 3D part as STEP and the answers as JSON.
- **Drawings by other people:** 22 pages from NIST, with NIST's answers.
- **Bad scans:** the same drawing as an office scan, a third-generation photocopy, a phone photo or an old blueprint. The answer boxes move with the image.
- **Scoring:** did the model find each callout, read it correctly, and connect it to the right datum? Mistakes are also weighted by how much they would cost in a shop.
- **A checker:** compares a drawing with its 3D part and says which numbers agree, which contradict it, and which it can't tell.

![The same drawing as an office scan, a photocopy, a phone photo and a blueprint](docs/images/degradation.jpg)

## Results

**Reading a PDF without any AI model.** This baseline takes the text out of the PDF and parses it with a grammar. On 200 generated drawings:

| Part | Precision | Recall | F1 |
|:--|--:|--:|--:|
| Flange | 1.00 | 0.96 | 0.98 |
| Housing | 1.00 | 0.94 | 0.97 |
| Plate or bracket | 1.00 | 1.00 | 1.00 |
| Shaft | 1.00 | 0.92 | 0.96 |
| Valve body | 1.00 | 1.00 | 1.00 |
| **All** | **1.00** | **0.96** | **0.98** |

Every callout it found, it also read correctly. That is the easy case: the PDFs are clean and it was written with these drawings in mind. On a scan it finds nothing, because a scan has no text to take out.

**Reading drawings this project did not make.** [Six test parts from NIST](real_drawings/nist), the US standards institute, come with NIST's own list of 108 dimensions and 161 geometric tolerances. A callout counts only if every part of it is right.

| Reader | Dimensions | Tolerances | Total | Wrong or extra lines |
|:--|--:|--:|--:|--:|
| Text baseline | 0 of 108 | 0 of 161 | 0% | 17 |
| Qwen3.5 9B (4-bit) | 68 of 108 | 74 of 161 | 53% | 477 |
| Qwen3.6 35B-A3B (2-bit) | 82 of 108 | 68 of 161 | 56% | 150 |

The baseline fails because the callouts are drawn at an angle, and most are lines rather than text. The two open models look at the page, and read about half. A common mistake is a tolerance with the right numbers and datums but the wrong symbol, such as flatness for profile, or no symbol at all. These are small, compressed versions that run without a graphics card, so this says nothing about how well larger models do. [How they were run](docs/details.md#nist-drawings).

**Checking a drawing against the 3D part:**

| | |
|:--|--:|
| Correct callouts wrongly flagged | 1.3% |
| Misread sizes caught | 85% |
| Tolerances missing a datum caught | 100% |
| Drawings in the wrong unit caught | 100% |

Some mistakes can't be caught this way, such as two swapped datums or a missing callout, because the part still fits the drawing.

The [scores job](https://github.com/Mohil-Ahuja/balloonbench/actions/workflows/scores.yml) measures both tables on GitHub.

## Run it

You need Python 3.11 or 3.12.

```bash
pip install -e ".[dev,vision]"
python scripts/check_env.py
balloonbench draw flange -n 5 --dpi 300              # five drawings with answers
balloonbench degrade data/drawings/**/*.png -p all   # make the bad scans
balloonbench verify data/drawings/**/*.json          # check them against the 3D parts
pytest
```

To score a model, save its answers as JSON and run `balloonbench evaluate preds/*.json --gt data/drawings`. For the NIST drawings, run `python scripts/nist_real.py --predictions answers.json`. To run an open model on them yourself, see `scripts/nist_model.py`.

## Limits

- There are no real shop drawings in it yet. The NIST ones were drawn by specialists as test cases, and the rest are generated, so a good score here does not prove a model works in a shop.
- It does not cover welds, assemblies, sheet metal, hand sketches or drawings in other languages.

More detail: [full write-up](docs/details.md), [metrics](docs/metrics.md), [checker](docs/verifier.md).

## License

Apache-2.0. The bundled fonts have their own licenses, in [`assets/fonts`](assets/fonts).
