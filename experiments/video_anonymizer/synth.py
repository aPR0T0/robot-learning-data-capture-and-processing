"""Fake payment QR signs, bank cards, phone numbers and harmless machine displays, to paste into real frames as a test with known answers.
All numbers are random."""
import random, cv2, numpy as np, qrcode
from PIL import Image, ImageDraw, ImageFont
import glob
FONTS = [f for f in glob.glob("/usr/share/fonts/**/*.ttf", recursive=True) if any(k in f for k in ("DejaVuSans-Bold.", "DejaVuSans.", "DejaVuSansMono-Bold.", "Lato-Bold.", "Lato-Regular."))]
font = lambda r, s: ImageFont.truetype(r.choice(FONTS), s)

def phone_no(r):
    d = r.choice("6789") + "".join(r.choice("0123456789") for _ in range(9))
    return r.choice(["{a}{b}", "{a} {b}", "+91 {a} {b}", "+91-{a}{b}", "0{a}{b}", "{c} {d} {e}", "{c}-{d}-{e}"]).format(a=d[:5], b=d[5:], c=d[:3], d=d[3:6], e=d[6:])

def decoy(r):
    """Training only: things that look like a card, a phone or a QR code and must stay visible. The test uses "panel", which is never trained on."""
    W, H = r.choice([(480, 300), (420, 340), (520, 260), (300, 460), (400, 400)]); dark = r.random() < .6
    bg = tuple(r.randrange(0, 70) for _ in range(3)) if dark else tuple(r.randrange(150, 256) for _ in range(3)); fg = (lambda: tuple(r.randrange(150, 256) for _ in range(3))) if dark else (lambda: tuple(r.randrange(0, 90) for _ in range(3)))
    im = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(im); t = r.choice(["readout", "readout", "readout", "scale", "keypad", "barcode", "label", "table", "blank"])
    num = lambda: r.choice([f"{r.uniform(-900, 900):+.3f}", f"{r.uniform(0, 99):.2f}", f"{r.randrange(9999)}", f"{r.uniform(-400, 400):+09.3f}", f"{r.randrange(100)}%", f"{r.uniform(0, 300):.1f}"])
    if r.random() < .5: d.rectangle((0, 0, W - 1, H - 1), outline=fg(), width=r.randrange(3, 22))
    if t == "readout":
        n = r.randrange(2, 7); names = r.choice([list("XYZABC"), ["T1", "T2", "SP", "PV", "F", "S"], ["Speed", "Feed", "Temp", "Load", "Tool", "Time"], ["", "", "", "", "", ""]]); s = int(H / n * r.uniform(.45, .75)); c = fg(); f = font(r, s)
        for i in range(n): d.text((r.randrange(8, 40), 8 + i * (H - 16) / n), f"{names[i]} {num()}", font=f, fill=c if r.random() < .8 else fg())
        if r.random() < .4: d.rectangle((0, H - 34, W, H), fill=fg())
    elif t == "scale": d.rectangle((30, 40, W - 30, H // 2), fill=(10, 25, 15)); d.text((60, 45), f"{r.uniform(0, 30):.3f}", font=font(r, int(H * .3)), fill=r.choice([(60, 255, 120), (255, 60, 40), (90, 200, 255)])); [d.rounded_rectangle((30 + i * 75, H // 2 + 30, 90 + i * 75, H // 2 + 80), 8, fill=fg()) for i in range((W - 40) // 75)]
    elif t == "keypad":
        n = r.randrange(3, 6); w = W / n; h = H / r.randrange(3, 6); q = "7894561230.+-=EC"
        for i in range(n):
            for j in range(int(H / h)): c = fg(); d.rounded_rectangle((i * w + 6, j * h + 6, (i + 1) * w - 6, (j + 1) * h - 6), 8, outline=c, width=3, fill=None if r.random() < .5 else tuple(v // 2 for v in c)); d.text((i * w + w * .35, j * h + h * .2), r.choice(q), font=font(r, int(h * .5)), fill=(255, 255, 255) if dark else (0, 0, 0))
    elif t == "barcode":
        d.rectangle((0, 0, W, H), fill=(245, 245, 240)); x = 30
        while x < W - 35: w = r.choice([2, 3, 4, 6, 8]); d.rectangle((x, 40, x + w, H * .65), fill=(10, 10, 10)); x += w + r.choice([2, 3, 4, 6])
        d.text((40, H * .7), f"LOT {r.randrange(9999)}", font=font(r, 40), fill=(10, 10, 10))
    elif t == "label": [d.text((20, 15 + i * H / 4), r.choice(["DANGER", "PUSH", "START", "STOP", "MADE IN INDIA", "SIZE 42", "COTTON 60%", "220 V", "M8 x 25", "OIL", "Model", "No."]) + " " + r.choice(["", num()]), font=font(r, r.randrange(24, 64)), fill=fg()) for i in range(4)]
    elif t == "table":
        for i in range(1, 6): d.line((0, i * H / 6, W, i * H / 6), fill=fg(), width=2); d.line((i * W / 5, 0, i * W / 5, H), fill=fg(), width=2)
        for i in range(12): d.text((r.randrange(5) * W / 5 + 6, r.randrange(6) * H / 6 + 6), num()[:6], font=font(r, 26), fill=fg())
    return np.array(im)

def item(kind, r):                             # -> RGB image, list of private quads in it (4x2)
    if kind == "qr":
        q = qrcode.QRCode(border=2, error_correction=r.choice([0, 1, 2, 3])); q.add_data(f"upi://pay?pa=test{r.randrange(10**6)}@okbank&pn=Test%20Shop"); q = q.make_image().convert("RGB").resize((300, 300), 0)
        if r.random() < .4: return np.array(q), [[(0, 0), (300, 0), (300, 300), (0, 300)]]
        c = r.choice([(90, 50, 160), (0, 120, 200), (255, 255, 255), (20, 90, 60)]); im = Image.new("RGB", (360, 480), c); im.paste(q, (30, 90)); d = ImageDraw.Draw(im); w = (0, 0, 0) if c[0] == 255 else (255, 255, 255)
        d.text((40, 25), r.choice(["SCAN & PAY", "Pay here", "UPI accepted"]), font=font(r, 40), fill=w); d.text((60, 410), "Test Shop", font=font(r, 36), fill=w)
        return np.array(im), [[(30, 90), (330, 90), (330, 390), (30, 390)]]
    if kind == "card":
        im = Image.new("RGB", (540, 340), tuple(r.randrange(20, 200) for _ in range(3))); d = ImageDraw.Draw(im); w = (235, 235, 235)
        d.rounded_rectangle((45, 110, 115, 160), 8, fill=(210, 180, 90)); d.text((330, 25), r.choice(["TEST BANK", "DEMO BANK"]), font=font(r, 32), fill=w)
        n = r.choice("456") + "".join(r.choice("0123456789") for _ in range(15)); d.text((45, 185), " ".join(n[i:i + 4] for i in range(0, 16, 4)), font=ImageFont.truetype(FONTS[0], 40), fill=w)
        d.text((230, 245), f"{r.randrange(1, 13):02d}/{r.randrange(26, 33)}", font=font(r, 26), fill=w); d.text((45, 285), "TEST USER", font=font(r, 28), fill=w)
        return np.array(im), [[(40, 180), (510, 180), (510, 325), (40, 325)]]
    if kind == "number":
        im = Image.new("RGB", (460, 110), r.choice([(250, 250, 245), (250, 220, 60), (200, 40, 40), (30, 60, 140)])); d = ImageDraw.Draw(im); w = (0, 0, 0) if im.getpixel((0, 0))[1] > 150 else (255, 255, 255)
        t = phone_no(r); f = font(r, 46); d.text((15, 28), t, font=f, fill=w); b = d.textbbox((15, 28), t, font=f); return np.array(im), [[(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]]
    if kind == "decoy": return decoy(r), []
    im = Image.new("RGB", (460, 300), (15, 25, 30)); d = ImageDraw.Draw(im); f = ImageFont.truetype(FONTS[0], 40)      # "panel": must stay readable
    for i, a in enumerate("XYZ"): d.text((20, 15 + 60 * i), f"{a} {r.uniform(-400, 400):+09.3f}", font=f, fill=(80, 255, 120))
    d.text((20, 200), f"S {r.randrange(500, 9000)} F {r.randrange(50, 900)}", font=f, fill=(255, 190, 60)); return np.array(im), []

def paste(bgr, kind, r, width):                # -> frame, private quads and item quad in frame pixels
    im, priv = item(kind, r); h, w = im.shape[:2]; H, W = bgr.shape[:2]; a = r.uniform(-3.14, 3.14) if r.random() < .3 else r.uniform(-.6, .6); s = width / w
    c = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) * s; c = c * (1 + np.array([[r.uniform(-.12, .12) for _ in range(2)] for _ in range(4)])); c = c @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    m = np.abs(c).max(0) + 4; c = c + [r.uniform(m[0], max(m[0] + 1, W - m[0])), r.uniform(m[1], max(m[1] + 1, H - m[1]))]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(c)); k = max(1, int(1 / s)) | 1; im = cv2.GaussianBlur(im, (k, k), 0) if k > 1 else im
    p = cv2.warpPerspective(im[..., ::-1], M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32); al = cv2.warpPerspective(np.ones((h, w), np.float32), M, (W, H)); al = cv2.GaussianBlur(al, (3, 3), 0)[..., None]
    p = cv2.GaussianBlur(p, (0, 0), r.uniform(.4, 1.2)) * r.uniform(.55, 1.05) + np.random.default_rng(r.randrange(10**9)).normal(0, 4, p.shape); o = np.clip(bgr * (1 - al) + p * al, 0, 255).astype(np.uint8)
    q = [cv2.perspectiveTransform(np.float32([z]), M)[0].tolist() for z in priv]; return o, q, c.tolist()
