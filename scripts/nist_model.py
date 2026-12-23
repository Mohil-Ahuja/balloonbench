"""Ask a vision model to read the NIST drawings, then score it.

The model is served locally by llama.cpp, or by anything else that speaks the OpenAI chat
format, so no account or key is needed:

    llama-server -m model.gguf --mmproj mmproj.gguf -c 16384 --port 8080
    python scripts/nist_model.py --out answers.json

Every page is sent once with the same instructions. The examples in them are made up, and
none of them is an answer.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import time
import urllib.request
from pathlib import Path

import pypdfium2

from balloonbench.realset import nist

PROMPT = """\
This is one page of a mechanical engineering drawing. List every dimension and every \
geometric tolerance written on it, one per line, exactly as printed.

How to write them:
- Dimension: the count, symbols, value and tolerance, for example  3X ⌀.710 ±.004  or  \
⌀.330 +.002/-.000  or  R.09 ±.01
- Reference dimension: keep the parentheses, for example  (2.450)
- Hole depth and counterbore: a separate line for each, for example  ↧.85 ±.03  and  \
⌴⌀.920 ±.015
- Geometric tolerance: the symbol, then each box separated by |, for example  \
⌖|⌀.034Ⓜ|D|E|F  or  ⏥|.007  or  ⌓|.09|D|E
- If one symbol has two rows beside it, write a line for each row and repeat the symbol.

Symbols: ⌖ position, ⌓ profile, ⏥ flatness, ⟂ perpendicularity, ∥ parallelism, \
⏤ straightness, ○ circularity, ⌭ cylindricity, ⌯ symmetry, ↗ circular runout, \
⌴ counterbore, ↧ depth, ⌲ conical taper, ⌳ flat taper, ⌀ diameter, □ square, \
Ⓜ Ⓛ Ⓟ Ⓕ Ⓣ letters in a circle.

Leave out datum letters on their own, words such as "SIM REQT", view names and general \
notes. If a tolerance frame is printed inside a note, do include the frame. If the same \
callout is printed twice, list it twice. Write only the list."""


def page_images(path: Path, dpi: int) -> list[str]:
    images = []
    document = pypdfium2.PdfDocument(str(path))
    for page in document:
        buffer = io.BytesIO()
        page.render(scale=dpi / 72).to_pil().convert("RGB").save(buffer, "PNG")
        images.append(base64.b64encode(buffer.getvalue()).decode())
    return images


def ask(url: str, image: str, max_tokens: int) -> str:
    picture = {"url": f"data:image/png;base64,{image}"}
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": picture},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=3600) as response:
        return json.load(response)["choices"][0]["message"]["content"] or ""


def callouts(reply: str) -> list[str]:
    """The lines of a reply, without list markers or code fences."""
    lines = []
    for line in reply.splitlines():
        line = re.sub(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)", "", line).strip().strip("`").strip()
        if any(c.isdigit() for c in line) or re.fullmatch(r"\d+X R", line):
            lines.append(line)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=1500)
    parser.add_argument("--cases", nargs="*", default=nist.CASES)
    parser.add_argument("--out", type=Path, default=Path("answers.json"))
    args = parser.parse_args()

    found: dict[str, list[str]] = {}
    for case in args.cases:
        found[case] = []
        for number, image in enumerate(page_images(nist.drawing(case), args.dpi), start=1):
            start = time.monotonic()
            reply = ask(args.url, image, args.max_tokens)
            took = time.monotonic() - start
            print(f"--- {case} page {number}, {took:.0f} s\n{reply}", flush=True)
            found[case] += callouts(reply)
            text = json.dumps(found, indent=1, ensure_ascii=False)
            args.out.write_text(text + "\n", encoding="utf-8")
    for case, row in nist.score(found).items():
        if case in found or case == "all":
            print(case, row)


if __name__ == "__main__":
    main()
