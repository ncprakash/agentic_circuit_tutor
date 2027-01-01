"""Draw the labelled test circuits for the evaluation harness.

Textbook-style IEC symbols, black on white, no text labels - so the model is
tested on symbol recognition rather than on reading captions. Everything is
drawn at 3x and downsampled, because PIL's ImageDraw does not antialias.

    python -m eval.make_test_images

Writes eval/images/c1..c5.png. Keep these in sync with eval/dataset.json:
if you change a drawing, change its ground truth too.
"""

from pathlib import Path

from PIL import Image, ImageDraw

SS = 3  # supersampling factor
W, H = 1000, 700
LW = 4  # nominal line width

OUT = Path(__file__).resolve().parent / "images"

# Shared frame geometry
L, R, T, B = 220, 780, 180, 520


def new_canvas():
    img = Image.new("RGB", (W * SS, H * SS), "white")
    return img, ImageDraw.Draw(img)


def finish(img, name):
    OUT.mkdir(parents=True, exist_ok=True)
    img.resize((W, H), Image.LANCZOS).save(OUT / name)
    print(f"  wrote {OUT / name}")


def wire(d, points, width=LW):
    """Polyline through (x, y) points."""
    scaled = [(x * SS, y * SS) for x, y in points]
    d.line(scaled, fill="black", width=width * SS, joint="curve")


def dot(d, x, y, r=7):
    """Filled junction dot - only where wires genuinely connect."""
    d.ellipse(
        [(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS], fill="black"
    )


def battery(d, x, y, equal_plates=False):
    """Vertical-wire cell: horizontal plates. Long thin = +, short thick = -.

    `equal_plates` draws both plates the same, so polarity is unreadable.
    Returns the (top, bottom) terminal points.
    """
    gap = 11          # half the distance between the plates
    long_half = 36
    short_half = 19
    if equal_plates:
        long_half = short_half = 27

    # upper plate (positive when plates differ): long and thin
    wire(d, [(x - long_half, y - gap), (x + long_half, y - gap)], width=4)
    # lower plate (negative): short and thick
    wire(
        d,
        [(x - short_half, y + gap), (x + short_half, y + gap)],
        width=4 if equal_plates else 10,
    )
    return (x, y - gap), (x, y + gap)


def bulb(d, x, y, r=38):
    """IEC lamp: circle with a cross. Returns (top, bottom) terminals."""
    d.ellipse(
        [(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS],
        outline="black",
        width=LW * SS,
    )
    k = r * 0.7071  # cross arms meet the circle at 45 degrees
    wire(d, [(x - k, y - k), (x + k, y + k)])
    wire(d, [(x - k, y + k), (x + k, y - k)])
    return (x, y - r), (x, y + r)


def switch(d, x, y, closed, span=96):
    """Horizontal single-pole switch. Returns (left, right) terminals.

    Closed: the blade lands on the right-hand contact post.
    Open:   the blade is hinged up and clear of it.

    The blade is drawn thicker than the wire and at a slight angle, so a closed
    switch cannot be mistaken for a plain length of wire.
    """
    x1, x2 = x - span / 2, x + span / 2
    # contact posts, so the two terminals are unmistakable
    wire(d, [(x1, y - 7), (x1, y + 10)], width=3)
    wire(d, [(x2, y - 20), (x2, y + 10)], width=3)
    dot(d, x1, y, r=6)
    if closed:
        wire(d, [(x1, y), (x2, y - 13)], width=6)      # blade meets the post
    else:
        wire(d, [(x1, y), (x1 + span * 0.82, y - 42)], width=6)  # hinged clear
    return (x1, y), (x2, y)


# --------------------------------------------------------------- the circuits


def c1_closed_switch():
    """Battery (left) + switch (top, closed) + bulb (right). 3 nodes."""
    img, d = new_canvas()
    bt, bb = battery(d, L, (T + B) / 2)
    sl, sr = switch(d, (L + R) / 2, T, closed=True)
    lt, lb = bulb(d, R, (T + B) / 2)

    wire(d, [bt, (L, T), sl])                  # battery + -> switch
    wire(d, [sr, (R, T), lt])                  # switch -> bulb
    wire(d, [lb, (R, B), (L, B), bb])          # bulb -> battery -
    finish(img, "c1_closed_switch.png")


def c2_open_switch():
    """Identical to c1 but the switch is drawn open. 3 nodes, no path."""
    img, d = new_canvas()
    bt, bb = battery(d, L, (T + B) / 2)
    sl, sr = switch(d, (L + R) / 2, T, closed=False)
    lt, lb = bulb(d, R, (T + B) / 2)

    wire(d, [bt, (L, T), sl])
    wire(d, [sr, (R, T), lt])
    wire(d, [lb, (R, B), (L, B), bb])
    finish(img, "c2_open_switch.png")


def c3_series_bulbs():
    """Battery (left) + two bulbs on one loop (top and right). 3 nodes."""
    img, d = new_canvas()
    bt, bb = battery(d, L, (T + B) / 2)
    # bulb on the top edge - rotate the terminals by using left/right points
    cx, cy, r = (L + R) / 2, T, 38
    d.ellipse(
        [(cx - r) * SS, (cy - r) * SS, (cx + r) * SS, (cy + r) * SS],
        outline="black",
        width=LW * SS,
    )
    k = r * 0.7071
    wire(d, [(cx - k, cy - k), (cx + k, cy + k)])
    wire(d, [(cx - k, cy + k), (cx + k, cy - k)])
    top_left_term, top_right_term = (cx - r, cy), (cx + r, cy)

    lt, lb = bulb(d, R, (T + B) / 2)

    wire(d, [bt, (L, T), top_left_term])
    wire(d, [top_right_term, (R, T), lt])
    wire(d, [lb, (R, B), (L, B), bb])
    finish(img, "c3_series_bulbs.png")


def c4_parallel_bulbs():
    """Battery (left) + two bulbs on parallel branches. 2 nodes."""
    img, d = new_canvas()
    bt, bb = battery(d, L, (T + B) / 2)
    mid = (L + R) / 2

    wire(d, [bt, (L, T), (R, T)])              # top rail
    wire(d, [bb, (L, B), (R, B)])              # bottom rail

    at, ab = bulb(d, mid, (T + B) / 2)         # branch 1, taps both rails
    wire(d, [(mid, T), at])
    wire(d, [ab, (mid, B)])
    dot(d, mid, T)                             # genuine T-junctions get dots
    dot(d, mid, B)

    rt, rb = bulb(d, R, (T + B) / 2)           # branch 2 sits on the corner
    wire(d, [(R, T), rt])
    wire(d, [rb, (R, B)])
    finish(img, "c4_parallel_bulbs.png")


def c5_ambiguous_crossing():
    """Battery with equal plates + bulb, wires crossing with NO junction dot.

    Two things are deliberately unreadable: which plate is positive, and
    whether the single crossing is a connection or a hop-over. A careful
    system should decline to commit rather than guess.
    """
    img, d = new_canvas()
    bt, bb = battery(d, L, 350, equal_plates=True)
    lt, lb = bulb(d, R, 350)

    # wire A: battery top  -> over the top  -> down at x=500 -> bulb bottom
    wire(d, [bt, (L, 150), (500, 150), (500, 460), (R, 460), lb])
    # wire B: battery bottom -> under -> up at x=380 -> across at y=250 -> bulb top
    # B's horizontal at y=250 crosses A's vertical at x=500. No dot is drawn
    # there, so whether the two conductors meet is genuinely unreadable.
    wire(d, [bb, (L, 560), (380, 560), (380, 250), (R, 250), lt])
    finish(img, "c5_ambiguous_crossing.png")


def main():
    print("Drawing test circuits:")
    c1_closed_switch()
    c2_open_switch()
    c3_series_bulbs()
    c4_parallel_bulbs()
    c5_ambiguous_crossing()
    print("\nCheck each image against its ground truth in eval/dataset.json.")


if __name__ == "__main__":
    main()
