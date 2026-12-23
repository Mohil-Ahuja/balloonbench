# Full write-up

How the generator, metrics and verifier work, and what is in scope. The [README](../README.md) has the short version.

## The problem

Before a machined part can be quoted, inspected or approved, a quality engineer reads every
dimension and geometric tolerance off a 2D drawing, numbers them — *ballooning* — and
transcribes them into an inspection plan. It is slow, error-prone, and done by hand at
thousands of firms. The drawings are PDFs, and often scans of scans.

Extraction models exist. What does not exist is a way to know whether one works:

|  | The gap |
|---|---|
| 📏 **No benchmark** | Every published result uses a private set of drawings. Nothing is comparable. |
| 🧩 **No structural metric** | A model can read every value correctly and wire every tolerance to the wrong datum. Per-characteristic accuracy cannot see it. |
| 🔍 **No grounding** | Nothing checks the extraction against the *part*. A ⌀22 misread as ⌀20 is a plausible number on a plausible drawing. |

BalloonBench is all three: a generator with exact ground truth, metrics that map to what a
quality engineer audits, and a verifier that checks a drawing against the solid it describes.

---

## Input → 📤 Output

The generator emits a drawing **and** the answer key, together, from one seed.

<p align="center">
  <img src="images/ground-truth.png" alt="The same drawing with ground-truth bounding boxes: blue for dimensions, red for geometric tolerances, green for datums" width="100%">
</p>

<div align="center"><sub>
🟦 dimensions &nbsp;·&nbsp; 🟥 geometric tolerances &nbsp;·&nbsp; 🟩 datum features
</sub></div>

Boxes are computed when the callout is *placed* and transformed into pixels by the same
transform the rasteriser uses. They are never recovered from rendered pixels, so they cannot
drift from what is drawn.

```jsonc
{
  "drawing_id": "flange-00005",
  "units": "mm",  "projection": "third_angle",
  "image_size": [2339, 1654],
  "sheet": { "size": "A4", "scale": "1:5" },

  "datums": [
    { "label": "A", "feature_type": "planar_face",
      "bbox": [1720.5, 748.2, 1768.2, 800.6], "geometry_ref": "mounting_face" }
  ],

  "characteristics": [
    { "id": 6, "kind": "geometric_tolerance", "view": "front",
      "bbox": [1190.8, 798.4, 1494.4, 850.8],
      "gtol_symbol": "position",  "gtol_value": 0.53,
      "gtol_zone": "diametral",   "material_modifier": "MMC",
      "datum_refs": [{ "label": "A" }, { "label": "B" }],
      "raw_text": "⌖|⌀0.53Ⓜ|A|B" },

    { "id": 4, "kind": "dimension", "view": "front",
      "bbox": [499.1, 480.0, 628.7, 520.6],
      "leader_target_bbox": [795.3, 570.9, 992.1, 767.7],
      "dim_type": "diameter", "nominal": 125.0,
      "upper_tol": 0.04, "lower_tol": 0.0,
      "tol_style": "fit", "fit_class": "H7",
      "raw_text": "⌀125 H7" }
  ]
}
```

Six artifacts per drawing: vector **PDF**, **PNG** at any DPI, **DXF**, the **STEP** solid,
the ground-truth **JSON**, and a QA **overlay** like the one above.

---

## Quickstart

```bash
conda create -y -n balloonbench python=3.12
conda activate balloonbench
pip install -e ".[dev,vision]"

python scripts/check_env.py     # must print "ok" before anything else
pytest                          # about 910 tests, 5-10 minutes
```

```bash
balloonbench draw flange -n 5 --dpi 300          # drawings + ground truth
balloonbench degrade data/drawings/**/*.png -p all   # six realism conditions
balloonbench predict vector_hybrid --gt data/drawings --model claude-opus-5
balloonbench evaluate preds/*.json --gt data/drawings --out results/run-1
balloonbench verify data/drawings/**/*.json      # check against the solid
```

---

## How it fits together

```mermaid
flowchart LR
    subgraph GEN["generate"]
        A["partgen<br/><sub>parametric solids</sub>"] --> B["drawgen<br/><sub>views · callouts · render</sub>"]
        B --> C["degrade<br/><sub>6 realism profiles</sub>"]
    end
    subgraph EVAL["measure"]
        D["baselines<br/><sub>VLM · vector-hybrid</sub>"] --> E["evalkit<br/><sub>4 metric tiers</sub>"]
    end
    F["verifier<br/><sub>B-rep grounded</sub>"]

    C -->|"image + ground truth"| D
    C -->|STEP| F
    D -->|predictions| F
    E --> G["results/<br/><sub>JSON · tables · plots</sub>"]
    F --> G

    style GEN fill:#eef4ff,stroke:#5b7fbd
    style EVAL fill:#eefaf0,stroke:#5aa06e
    style F fill:#fff4e6,stroke:#c98a2e
```

| Module | What it does |
|---|---|
| 🔩 **`partgen`** | Five part families built from sampled parameters, so ground truth is exact rather than inferred. Every solid is validated before export and resampled on failure. ISO 286 fits are computed, not guessed. |
| 📐 **`drawgen`** | Hidden-line projection through OpenCASCADE, view layout, section views, anchor-from-feature callout placement with collision scoring, GD&T symbols, title block, five house styles. |
| 🌫️ **`degrade`** | Six named conditions from `clean` to `photocopy_gen3`. Every geometric warp moves the bounding boxes through the same transform as the pixels. |
| 📊 **`evalkit`** | Hungarian matching, then four metric tiers: detection, correctness, structure, cost. |
| 🤖 **`baselines`** | Zero-shot and structured VLM, plus a vector-hybrid that parses the PDF's own text with a recursive-descent grammar. |
| 🔍 **`verifier`** | B-rep index over the STEP solid; five checks decide *verified*, *contradicted* or *unverifiable*. |

---

## Six ways a drawing reaches you

A benchmark that only tests clean vector PDFs tests the easy half of the problem. Each
profile is an ordered list of seeded transforms telling a physical story — paper is marked
and creased *before* it is copied; a phone photo has a lens and a room light but no toner
streak.

<p align="center">
  <img src="images/degradation.jpg" alt="The same drawing under four degradation profiles: office scan, third-generation photocopy, phone photo and legacy blueprint" width="92%">
</p>

`clean` · `office_scan` · `scan_heavy` · `photocopy_gen3` · `phone_photo` · `blueprint_legacy`

The ground truth is degraded **with** the image and never shared with the clean version. A
callout warped off the sheet is dropped rather than clamped, because a clamped box points at
a region where the callout is not. A profile plus a seed reproduces a sample exactly.

---

## What is measured

### Four tiers, because one number hides the failure that matters

| Tier | Question | Metrics |
|---|---|---|
| 1️⃣ **Detection** | Did it find the callout? | precision / recall / F1, by kind and by GD&T symbol |
| 2️⃣ **Correctness** | Having found it, did it read it right? | nominal, tolerance exact and within 1 LSD, symbol, **modifier**, ordered datum refs |
| 3️⃣ **Structure** | Is the drawing wired together correctly? | datum graph edit distance, full-drawing exact match |
| 4️⃣ **Cost** | What would the errors have cost? | CTQ recall, weighted error total |

Tier 3 exists because a model can score perfectly on tiers 1 and 2 and still attach every
tolerance to the wrong reference frame — invisible per characteristic, catastrophic in
practice. Weights for tier 4 live in
[`error_costs.json`](../balloonbench/evalkit/error_costs.json) with a written justification for
each. → [`metrics.md`](metrics.md)

### Baseline: reading a native PDF with no model at all

`vector_hybrid` extracts the PDF's text, clusters it geometrically, and parses it with a
grammar gated on a **327-string corpus**. Only what will not parse is sent to a model.

| Family | Precision | Recall | F1 |
|---|---:|---:|---:|
| flange | 1.00 | 0.96 | 0.98 |
| housing | 1.00 | 0.94 | 0.97 |
| plate_bracket | 1.00 | 1.00 | 1.00 |
| shaft | 1.00 | 0.92 | 0.96 |
| valve_body | 1.00 | 1.00 | 1.00 |
| **overall** | **1.00** | **0.96** | **0.98** |

Measured on 200 drawings with `python scripts/vector_baseline.py --count 40`. Every callout it
found was also read exactly: value, tolerance and datum references. Most misses are callouts
that sit too close to a neighbour to separate, and keyway notes, which the grammar does not cover.

On a scan it returns nothing, and says so. That zero is the finding: routing on input type
matters more than model choice.

### NIST drawings

[`real_drawings/nist`](../real_drawings/nist) holds six fully toleranced test cases drawn for NIST,
22 pages, with NIST's own index of what each one specifies. The index has no positions, so
answers are scored as a list of strings per test case. A callout counts only if all of it is
right: count, symbols, value, tolerance, modifiers and datum references. Spelling differences
such as `Ø0.25` and `⌀ .25`, or leaving out the bars between the boxes of a frame, are ignored.

```bash
python scripts/nist_real.py                            # the text baseline: 0 of 269
python scripts/nist_real.py --predictions answers.json # your own
```

They include things the generator does not draw, such as composite tolerances, free state and
statistical tolerance.

Two open vision models have read them:

| Test case | Callouts | Qwen3.5 9B | Qwen3.6 35B-A3B |
|---|---:|---:|---:|
| 06 | 53 | 32 | 30 |
| 07 | 42 | 27 | 33 |
| 08 | 44 | 21 | 18 |
| 09 | 52 | 30 | 23 |
| 10 | 68 | 26 | 41 |
| 11 | 10 | 6 | 5 |
| **all** | **269** | **142** | **150** |

- **How they were run:** [`scripts/nist_model.py`](../scripts/nist_model.py) sent each page once,
  at 200 dpi, with the same instructions, temperature 0, thinking off and at most 1,500 tokens of
  reply. llama.cpp ran on GitHub's free machines, which have no graphics card, through the
  [models job](../.github/workflows/models.yml).
- **Which versions:** `Qwen3.5-9B-Q4_K_M` and `Qwen3.6-35B-A3B-UD-Q2_K_XL`, both from `unsloth` on
  Hugging Face. Compression this strong costs accuracy, most of all at 2 bits.
- **Symbols:** many missed tolerances have the right numbers and datums, and only the symbol is wrong
  or missing: 34 of the 87 the 9B model missed, and 46 of the 93 the 35B model missed. The 9B model
  mostly picks another symbol, such as flatness for profile. The 35B model mostly leaves it out.
- **Repeating:** the 9B model got stuck on one line on three pages, until its reply was cut off. That is
  most of its 477 wrong or extra lines, and anything further down those pages was lost. On one
  page the 35B model invented a frame for every letter of the alphabet.
- **Two callouts on one line:** the instructions ask for one per line. The 35B model sometimes joined
  two, such as a counterbore and its depth, which cost it 10 callouts it had read correctly.
- **Read the gap with care:** the two totals, 142 and 150, are too close to call one model better.
  The drawings have also been public for years, so a model may have seen them in training.
- **Not finished:** a third model, Gemma 4 12B, was tried, but the machine stopped responding
  before it was done, so it has no score.

Their answers are in [`model_answers`](../real_drawings/nist/model_answers), and can be scored again
with `nist_real.py --predictions`.

### Verifier: checking the drawing against the part

Given a STEP file and a list of characteristics, decide for each whether the geometry agrees
— a question that needs no ground truth, which is what makes it usable on a customer's own
drawings.

> **A verifier that flags correct extractions is worse than no verifier.**
> Everything in the module trades recall for precision on purpose.

<table>
<tr><td>

**False positives on correct ground truth**

</td><td align="right">

**1.3 %** <sub>(gate: 5 %)</sub>

</td></tr>
<tr><td>Misread nominal caught</td><td align="right">85 %</td></tr>
<tr><td>Frame stripped to one datum</td><td align="right">100 %</td></tr>
<tr><td>Reference to an undeclared datum</td><td align="right">100 %</td></tr>
<tr><td>Whole sheet in the wrong unit</td><td align="right">100 %</td></tr>
<tr><td>Datum swaps · reordered frames · dropped callouts</td><td align="right"><sub>undetectable by geometry</sub></td></tr>
</table>

That last row is proved, not claimed: an injected error is labelled undetectable only when
the verifier's own sufficiency rule says both the original and the damaged reference frame
constrain the part adequately — so the damaged drawing is still satisfiable by the solid.
Catching those is tier 3's job, which has ground truth to compare against.
→ [`verifier.md`](verifier.md)

```console
$ balloonbench verify data/drawings/flange/flange-00005.json
 ok  flange-00005   5 verified, 0 contradicted, 3 unverifiable, 0 drawing defects
```

The **unverifiable** bucket is not a failure bucket. It names the characteristics that need
a person, which is what makes the output usable somewhere a bare confidence score is not.

---

## Status

Comments in the code cite `SPEC.md`, my original requirements for the project, which is not in this repository.

The generator, degradation, metrics, verifier, callout grammar and the text baseline are finished and tested. Not done yet: drawings from a working shop, results from larger AI models, and a trained detector.

---

## Changes in 0.2.0

Drawings, answers and scores from 0.1.0 should be regenerated, because three things were wrong:

- **Vertical dimensions:** the answer box was beside the text instead of around it, on every one
  of the 250 vertical dimensions in a 200-drawing sample. 174 of them were also crossed out by their own dimension line.
- **Extra digits:** some answers held digits the sheet does not show, such as 0.022 where it prints
  `+0.02`. A perfect reading was marked wrong.
- **The text baseline:** it joined callouts that happened to sit at almost the same height, and did
  not know the `⟂` symbol. Its old scores were too low.

---

## Principles the code actually follows

- **Ground truth is computed, never recovered.** Bounding boxes come from the placement pass
  and are transformed by the same code the rasteriser uses.
- **The answer is what the sheet says.** Numbers are recorded to the digits that are printed,
  so someone who reads the drawing perfectly scores 100%.
- **A seed reproduces a drawing exactly.** All randomness flows from one recorded seed.
- **Refuse rather than guess.** The grammar raises on an ambiguous string; the verifier says
  *unverifiable*; the sampler rejects and resamples rather than clamping a parameter.
- **Every threshold is justified where it is defined.** If a constant has a value, the file
  says why it has that value and what went wrong at the other one.
- **Say what was not measured.** Undetectable errors are reported as undetectable.

---

## Scope

### In scope (v1)

Rotational parts, flanges, plates and brackets, simple prismatic housings, and simplified
valve bodies. Linear, diameter, radius, angular and chamfer dimensions; bilateral,
unilateral, limit and ISO-fit tolerances; thread callouts; surface finish symbols. Geometric
tolerances covering form (flatness, straightness, circularity, cylindricity), orientation
(perpendicularity, parallelism, angularity), location (position, concentricity, symmetry),
runout (circular, total) and profile of a surface. Feature control frames with up to three
datum references, MMC/LMC/RFS material condition modifiers, datum feature symbols, title and
revision blocks. Orthographic, section, detail and isometric-inset views, in both first- and
third-angle projection.

### Explicitly out of scope (v1)

A narrow benchmark that has been validated beats a broad one that has not. The following are
**not** covered, and this list is binding:

composite feature control frames · profile of a line · tangent plane · free state ·
statistical tolerance · datum targets · weld symbols · assembly drawings · BOM tables ·
exploded views · sheet metal flat patterns and bend tables · non-English drawings ·
hand-sketched drawings

---

## Layout

```
balloonbench/
├── schema.py            # the ground-truth contract; every module reads and writes it
├── partgen/             # parametric solids + ISO 286 fits
├── drawgen/             # projection, layout, annotation, symbols, render
├── degrade/             # 6 seeded realism profiles
├── evalkit/             # matching, 4 metric tiers, reporting
├── baselines/           # VLM, vector-hybrid, callout grammar
└── verifier/            # B-rep index + 5 geometric checks
assets/fonts/            # vendored, with licences — never a system font
docs/                    # metrics.md · verifier.md
tests/                   # about 910 tests, plus slow gates (pytest -m slow)
```

---

## Licensing

The repository is **Apache-2.0**. Three constraints are handled deliberately rather than
inherited by accident:

- **PyMuPDF** is AGPL-3.0 and is isolated behind the optional extra `balloonbench[agpl]`.
  Nothing under `balloonbench/` imports it; rasterisation uses `pypdfium2` (BSD-3) and
  vector extraction uses `pdfplumber` (MIT), and `check_env.py` fails if the import ever
  appears.
- **Ultralytics YOLO** is AGPL-3.0 and is not used. The detector baseline is HuggingFace
  `DetrForObjectDetection` (Apache-2.0).
- **osifont** is vendored under LGPL-3.0 *with the GPL font exception*, and the exception is
  the point: the PDFs and PNGs generated here do not inherit the font's licence just by
  embedding it, so the dataset can be distributed on its own terms. Handwriting in the
  degradation profiles uses **Caveat** (OFL-1.1). Both carry provenance and licence texts in
  `assets/fonts/`.

ASME Y14.5 and ISO 1101 are copyrighted standards. BalloonBench implements the *conventions*
they describe — conventions are not copyrightable — but reproduces no text, table or figure
from either. Every rule is described in our own words.

The NIST drawings are in the public domain. Their source and the one corrected answer are recorded
in [`real_drawings/nist`](../real_drawings/nist).
