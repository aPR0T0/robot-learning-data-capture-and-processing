"""Builds the flowchart: index.html (interactive: hover or click a box) and flowchart.png (for READMEs).   python build.py"""
import html, json, pathlib, subprocess, sys
HERE = pathlib.Path(__file__).parent; KIND = dict(frozen="ready-made model", trained="trained here", classical="rule, not learned", data="data")
# id: (kind, title, subtitle, what goes in, what comes out, how it works)
N = dict(
 vid=("data", "Video", "keyframes or every frame", "any mp4, one camera or two side by side", "raw frames on the GPU", "Decoded on the graphics card. Two-camera (stereo) video is split into left and right views."),
 a=("frozen", "Person model A", "face · head · hand · ear", "full view, upside-down view, 6 zoomed tiles", "faces, heads, hands, eye/nose/mouth", "DEIMv2-X, 34 body parts (Apache-2.0). The zoomed tiles find small, distant faces."),
 b=("frozen", "Person model B", "second opinion", "full view, upside-down view", "faces, heads, hands, eye/nose/mouth", "DEIMv2-X, 49 body parts (Apache-2.0). A face missed by one model is usually found by the other."),
 it=("trained", "Item detector", "phone · payment QR · card", "one view at 1280 × 800", "phones, QR codes, bank cards", "D-FINE-S (Apache-2.0), trained here on COCO phones plus made-up QR codes and cards pasted into frames. Fake machine displays, keypads and labels teach it what to leave alone."),
 ow=("frozen", "Item model 2", "second opinion", "one view at 960 × 960", "phones and cards", "OWLv2 (Apache-2.0) finds things from a word. A half-sure hit of the item detector only counts if this model sees it too."),
 tx=("frozen", "Text finder + reader", "reads every long line", "whole view and full-resolution tiles", "the characters in each line", "PP-OCRv5 (Apache-2.0). Each line is read the right way up and upside down."),
 pl=("frozen", "Plate finder", "number plates", "two square crops per view", "possible plates", "YOLOv9-t plate detector. Its hits are checked by the reader, because phones, zips and displays look like plates to it."),
 fr=("classical", "Is it really a face?", "needs a head around it", "face, head and hand boxes", "faces to hide", "A face needs head evidence: this drops fists, bowls and shoes. A weak face with a clear head still counts, so most faces in shadow are kept. A clear head at the lower edge is the wearer's own and is hidden."),
 ir=("classical", "Is it really an item?", "not a hand, not a display", "item boxes, hands, text", "items to hide", "An item that is really a hand, or that shows coordinates or readings, is left visible. So is a very large \"phone\" unless the model is almost certain: that is usually a laptop."),
 nr=("classical", "Is the number private?", "coordinates stay visible", "the text that was read", "hide · keep · ask", "Phone numbers and card numbers are hidden. Coordinates, weights, speeds and sizes stay readable, because robots can learn from them."),
 pr=("classical", "Is it really a plate?", "plate text, or a sure hit", "possible plates and their text", "plates to hide", "Kept only if letters and digits are read in it, or if it is a sure, plate-shaped hit that is too blurred to read."),
 tr=("classical", "Follow over time", "until it leaves view", "hits on every Nth frame", "one path per object", "Objects are linked between frames and moved with the camera. A face stays covered while its head is still in view; a phone, card, number or plate is followed by its motion."),
 sam=("frozen", "Exact outline", "SAM 2.1, close up", "a zoomed crop around each object", "outline of the item and of each hand", "SAM 2.1 tiny (Apache-2.0). Run only where a hand is near, or for phones, QR codes and cards."),
 cut=("classical", "Cut hands out", "hands stay visible", "outlines of objects and hands", "the final mask", "Whatever is being hidden, the pixels of a hand are taken out of the mask. A small hand completely inside a phone is only on its screen and stays hidden. An ear can look like a hand, so a tiny hand inside a face is not believed."),
 out=("data", "Clean video", "same frames, tight blur", "mask and frames", "mp4 with the same number of frames", "The hidden areas are replaced by coarse, averaged blocks, then encoded on the graphics card."),
 rev=("data", "Review list", "anything doubtful", "uncertain hits from every step", "time, place and reason for each", "A clip with entries is marked NEEDS REVIEW and should not be released before a person has looked."))
LANES = [("in", [["vid"]]), ("find", [["a", "b"], ["it", "ow"], ["tx"], ["pl"]]), ("decide", [["fr"], ["ir"], ["nr"], ["pr"]]), ("hide", [["tr"], ["sam"], ["cut"], ["out"], ["rev"]])]


def node(k):
    kind, t, s, *_ = N[k]; return f'<button class="nd k-{kind}" id="m-{k}" type="button" data-pop="p-{k}" aria-haspopup="dialog"><b>{html.escape(t)}</b><span class="nd-s">{html.escape(s)}</span></button>'


def page():
    rows = ""
    for i, (n, cols) in enumerate(LANES):
        rows += f'<div class="lane"><div class="lane-h"><b>{i + 1}</b> {n}</div><div class="row r{len(cols)}">' + "".join(f'<div class="stk">{"".join(map(node, c))}</div>' for c in cols) + "</div></div>"
    pops = "".join(f'<template id="p-{k}"><div class="pop-h"><b>{html.escape(t)}</b><span class="pop-k k-{kd}">{KIND[kd]}</span></div><dl class="pop-io"><div><dt>in</dt><dd>{html.escape(i)}</dd></div><div><dt>out</dt><dd>{html.escape(o)}</dd></div></dl><p class="pop-n">{html.escape(d)}</p></template>' for k, (kd, t, s, i, o, d) in N.items())
    wires = html.escape(json.dumps([{**w, "f": "m-" + w["f"], "t": "m-" + w["t"]} for w in WIRES]))
    leg = "".join(f'<span class="lg"><i class="k-{k}"></i>{v}</span>' for k, v in KIND.items())
    return f'''<!DOCTYPE html><html lang="en" data-theme="light"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Video anonymizer: how it works</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&display=swap"><style>{(HERE / "style.css").read_text()}</style></head><body><main>
<h1>Hide the person. Keep the hands and the task.</h1><p class="lede">Faces, phones, payment QR codes, bank cards, phone numbers and number plates are hidden inside their own outline. <b>Hands, tools, coordinates and machine displays stay visible.</b></p>
<div class="legend">{leg}</div><div class="flow wired" id="flow" data-wires="{wires}">{rows}<svg class="wires" aria-hidden="true"></svg><div class="wlabels" aria-hidden="true"></div></div></main>
<div class="pop" id="pop" role="dialog" aria-live="polite" hidden></div>{pops}<script>{(HERE / "flow.js").read_text()}</script></body></html>'''


WIRES = [dict(f="vid", t="a", v=1, x="t"), dict(f="vid", t="it", v=1, x="t"), dict(f="vid", t="tx", v=1, x="t"), dict(f="vid", t="pl", v=1, x="t"), dict(f="b", t="fr", v=1), dict(f="ow", t="ir", v=1), dict(f="tx", t="nr", v=1), dict(f="pl", t="pr", v=1), dict(f="tr", t="sam"), dict(f="sam", t="cut"), dict(f="cut", t="out"), dict(f="out", t="rev")] + [dict(f=k, t="tr", v=1, tf=.612) for k in ("fr", "ir", "nr", "pr")]
if __name__ == "__main__":
    (HERE / "index.html").write_text(page()); h = int(sys.argv[1]) if len(sys.argv) > 1 else 850
    subprocess.run(["google-chrome", "--headless=new", "--hide-scrollbars", "--force-device-scale-factor=2", f"--window-size=1320,{h}", "--virtual-time-budget=6000", f"--screenshot={HERE / 'flowchart.png'}", (HERE / "index.html").as_uri()], check=True, capture_output=True, timeout=50)
