#!/usr/bin/env python3
"""Tiny adb UI driver for the screenshot tour: find a view by text/description, tap it, scroll to it."""
import re, subprocess, sys, time, xml.etree.ElementTree as ET

def adb(*a, out=False):
    r = subprocess.run(["adb", *a], capture_output=True, text=not out)
    return r.stdout

def nodes():
    adb("shell", "uiautomator", "dump", "/sdcard/ui.xml")
    xml = adb("shell", "cat", "/sdcard/ui.xml")
    try:
        root = ET.fromstring(xml[xml.index("<"):])
    except Exception:
        return []
    return list(root.iter("node"))

def find(label):
    """Exact text match first (so "Later" is the button, not a sentence containing it), then substring."""
    ns = nodes()
    def center(n):
        x1, y1, x2, y2 = map(int, re.findall(r"\d+", n.get("bounds")))
        return (x1 + x2) // 2, (y1 + y2) // 2
    for n in ns:
        if label.lower() in (n.get("text", "").strip().lower(), n.get("content-desc", "").strip().lower()):
            return center(n)
    for n in ns:
        if label.lower() in (n.get("text", "") + " " + n.get("content-desc", "")).lower():
            return center(n)
    return None

def unstick():
    for _ in range(3):
        if not find_raw("isn't responding"): return
        w = find_raw("Wait")
        if w: adb("shell", "input", "tap", str(w[0]), str(w[1]))
        else: adb("shell", "input", "keyevent", "BACK")


def find_raw(label):
    for n in nodes():
        if label.lower() in (n.get("text", "") + " " + n.get("content-desc", "")).lower():
            x1, y1, x2, y2 = map(int, re.findall(r"\d+", n.get("bounds")))
            return (x1 + x2) // 2, (y1 + y2) // 2
    return None


def size():
    m = re.search(r"(\d+)x(\d+)", adb("shell", "wm", "size"))
    return int(m.group(1)), int(m.group(2))

def swipe_up():
    w, h = size()
    adb("shell", "input", "swipe", str(w // 2), str(int(h * 0.75)), str(w // 2), str(int(h * 0.3)), "400")
    time.sleep(0.8)

def tap(label, scroll=True):
    unstick()
    for _ in range(12 if scroll else 1):
        p = find(label)
        if p:
            adb("shell", "input", "tap", str(p[0]), str(p[1])); time.sleep(1.2); return True
        if scroll: swipe_up()
    print(f"not found: {label}", file=sys.stderr); return False

def hold(label, ms):
    p = find(label)
    if not p: print(f"not found: {label}", file=sys.stderr); return
    subprocess.Popen(["adb", "shell", "input", "swipe", str(p[0]), str(p[1]), str(p[0]), str(p[1]), str(ms)])

def orange(ymin=0.0, ymax=1.0):
    """Center of the vermilion mic key (#FF4D00) on screen, from a raw screencap: no uiautomator, so it is
    safe while the floating mic's accessibility service is the subject."""
    raw = subprocess.run(["adb", "exec-out", "screencap"], capture_output=True).stdout
    if len(raw) < 16: return None
    import struct
    w, h = struct.unpack_from("<II", raw, 0)
    off = len(raw) - w * h * 4
    xs, ys = [], []
    for y in range(int(h * ymin), int(h * ymax), 4):
        row = off + y * w * 4
        for x in range(0, w, 4):
            i = row + x * 4
            r, g, b = raw[i], raw[i + 1], raw[i + 2]
            if r > 215 and 40 < g < 120 and b < 50:
                xs.append(x); ys.append(y)
    if len(xs) < 20: return None
    xs.sort(); ys.sort()
    return xs[len(xs) // 2], ys[len(ys) // 2]

if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd == "tap": sys.exit(0 if tap(rest[0]) else 1)
    if cmd == "tapnoscroll": sys.exit(0 if tap(rest[0], scroll=False) else 1)
    if cmd == "hold": hold(rest[0], int(rest[1]))
    # The keyboard window isn't in uiautomator dumps, so keyboard taps use screen fractions.
    if cmd in ("tapat", "holdat"):
        w, h = size(); x, y = int(float(rest[0]) * w), int(float(rest[1]) * h)
        ms = rest[2] if cmd == "holdat" else "60"
        subprocess.Popen(["adb", "shell", "input", "swipe", str(x), str(y), str(x), str(y), ms])
    if cmd == "up": swipe_up()
    if cmd == "orange":
        p = orange(float(rest[0]) if rest else 0.0, float(rest[1]) if len(rest) > 1 else 1.0)
        if p: print(p[0], p[1])
        else: sys.exit(1)
