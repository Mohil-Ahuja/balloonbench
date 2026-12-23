# NIST test drawings

Six toleranced parts drawn by GD&T specialists for the US National Institute of Standards and Technology (NIST), with NIST's own list of what each drawing says.

- **`nist_ftc_*.pdf`:** the drawings, 22 pages in total.
- **`nist_ftc_*_fsi.pdf`:** NIST's Feature and Specification Index for each one.
- **`answers.json`:** the dimensions and tolerances from those indexes, read by `python scripts/nist_real.py --rebuild`. Every page was compared with its index by eye. One value was corrected to match the drawing: position tolerance T18 in test case 10 is 0.8 on the drawing and .08 in the index.
- **`model_answers/`:** what two open AI models read from the drawings, exactly as they wrote it, mistakes included.

The files are unchanged copies from NIST's [MBE PMI test cases](https://www.nist.gov/ctl/smart-connected-systems-division/smart-connected-manufacturing-systems-group/mbe-pmi-0). NIST states that they are in the public domain and can be used without restrictions. Thank you to NIST for publishing them. NIST does not endorse this project.

These are test drawings, not drawings from a working shop. They show the part in 3D views with the callouts at an angle, which is harder to read than an ordinary flat drawing.
