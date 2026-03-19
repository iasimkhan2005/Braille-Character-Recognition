import cv2
import numpy as np


def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    _, thresh = cv2.threshold(blur, 180, 255, cv2.THRESH_BINARY_INV)
    return img, thresh


def detect_dots(thresh, min_area=15, max_area=500):
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dots = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if min_area < area < max_area:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h)

            if 0.6 <= aspect_ratio <= 1.4:
                cx = x + w / 2.0
                cy = y + h / 2.0
                dots.append((cx, cy, x, y, w, h))

    return dots


def cluster_columns(line_dots, x_gap=12):
    if not line_dots:
        return []

    line_dots = sorted(line_dots, key=lambda d: d[0])
    columns = []
    current = [line_dots[0]]

    for i in range(1, len(line_dots)):
        if abs(line_dots[i][0] - line_dots[i - 1][0]) <= x_gap:
            current.append(line_dots[i])
        else:
            columns.append(current)
            current = [line_dots[i]]

    columns.append(current)
    return columns


def build_cell_from_columns(col1, col2=None):
    combined = col1[:] if col2 is None else col1 + col2

    xs = [d[2] for d in combined]
    ys = [d[3] for d in combined]
    x2s = [d[2] + d[4] for d in combined]
    y2s = [d[3] + d[5] for d in combined]

    return {
        "dots": [(d[0], d[1]) for d in combined],
        "box": (min(xs), min(ys), max(x2s) - min(xs), max(y2s) - min(ys)),
        "center_x": np.mean([d[0] for d in combined])
    }



def _auto_line_gap(dots):
    """
    Detect the correct line-grouping threshold from the bimodal
    distribution of y-gaps between consecutive dots.

    In a Braille image there are exactly two gap sizes:
      • small  — between dot-rows within a single Braille cell
      • large  — between Braille text lines

    We find the biggest jump in the sorted set of unique gaps and use
    the midpoint between the two clusters as line_gap.
    """
    if not dots:
        return 22

    ys = sorted(d[1] for d in dots)
    unique_gaps = sorted(set(
        round(ys[i + 1] - ys[i])
        for i in range(len(ys) - 1)
        if ys[i + 1] - ys[i] > 1
    ))

    if len(unique_gaps) < 2:
        return 22

    jumps = [(unique_gaps[i + 1] - unique_gaps[i], i)
             for i in range(len(unique_gaps) - 1)]
    split_idx = max(jumps, key=lambda x: x[0])[1]
    return (unique_gaps[split_idx] + unique_gaps[split_idx + 1]) / 2.0


def _group_dots_into_lines(dots, line_gap):
    """Group dots into horizontal Braille text lines using the given line_gap."""
    if not dots:
        return []

    dots = sorted(dots, key=lambda d: d[1])
    lines = []
    current = [dots[0]]

    for i in range(1, len(dots)):
        if abs(dots[i][1] - dots[i - 1][1]) <= line_gap:
            current.append(dots[i])
        else:
            lines.append(sorted(current, key=lambda d: d[0]))
            current = [dots[i]]

    lines.append(sorted(current, key=lambda d: d[0]))
    return lines


def _find_row_boundaries(line_dots):
    """
    Return (y1, y2) — the two y-thresholds that separate the three
    Braille dot rows within one detected text line.

    Finds the two largest jumps between consecutive unique y-values;
    their midpoints are the row-boundary thresholds.  Scale-independent.
    """
    ys = sorted(set(round(d[1]) for d in line_dots))
    if len(ys) < 2:
        return float(ys[0]), float(ys[0])

    jumps = [
        (ys[i + 1] - ys[i], (ys[i] + ys[i + 1]) / 2.0)
        for i in range(len(ys) - 1)
    ]
    jumps.sort(reverse=True)
    boundaries = sorted(mid for _, mid in jumps[:2])
    return boundaries[0], boundaries[1]


def _find_pair_gap(col_xs):
    """
    Return the x-threshold separating within-cell column pairs from
    between-character gaps.

    Only considers gaps smaller than 60 % of the largest gap (to
    exclude word spaces), then splits on the biggest jump inside that
    subset.
    """
    if len(col_xs) < 2:
        return 18

    gaps = sorted(col_xs[i + 1] - col_xs[i] for i in range(len(col_xs) - 1))
    cutoff = max(gaps) * 0.6
    small = [g for g in gaps if g < cutoff]

    if len(small) < 2:
        return gaps[0] * 1.5 if gaps else 18

    jumps = [(small[i + 1] - small[i], i) for i in range(len(small) - 1)]
    split_idx = max(jumps, key=lambda x: x[0])[1]
    return (small[split_idx] + small[split_idx + 1]) / 2.0


def _find_space_gap(cells_raw):
    """
    Return the centre-to-centre distance threshold that marks a word
    space between cells.
    """
    if len(cells_raw) < 3:
        return 55

    dists = sorted(
        cells_raw[i + 1]["center_x"] - cells_raw[i]["center_x"]
        for i in range(len(cells_raw) - 1)
    )
    jumps = [(dists[i + 1] - dists[i], i) for i in range(len(dists) - 1)]

    if not jumps:
        return dists[-1] * 0.75

    split_idx = max(jumps, key=lambda x: x[0])[1]
    return (dists[split_idx] + dists[split_idx + 1]) / 2.0



def cell_to_binary(cell_dots, y1=None, y2=None):
    """
    Convert dot positions of one Braille cell to a 6-bit tuple.

    Standard Braille dot numbering:
        dot1 dot4   (top row)
        dot2 dot5   (middle row)
        dot3 dot6   (bottom row)

    Always pass y1/y2 from the LINE level (not computed inside this
    function) so partial cells — those with dots on only 1 or 2 of
    the 3 rows — are still decoded correctly.
    """
    if not cell_dots:
        return (0, 0, 0, 0, 0, 0)

    xs = [p[0] for p in cell_dots]
    ys = [p[1] for p in cell_dots]

    x_min, x_max = min(xs), max(xs)
    x_mid = x_min + 7 if x_max - x_min < 5 else (x_min + x_max) / 2.0

    # Per-cell fallback (less accurate for sparse cells)
    if y1 is None or y2 is None:
        y_min, y_max = min(ys), max(ys)
        span = max(y_max - y_min, 1)
        y1 = y_min + span * 0.40
        y2 = y_min + span * 0.65

    pos_map = {
        (0, 0): 0,  # top-left   -> dot1
        (1, 0): 1,  # mid-left   -> dot2
        (2, 0): 2,  # bot-left   -> dot3
        (0, 1): 3,  # top-right  -> dot4
        (1, 1): 4,  # mid-right  -> dot5
        (2, 1): 5,  # bot-right  -> dot6
    }

    binary = [0] * 6
    for cx, cy in cell_dots:
        col = 0 if cx <= x_mid else 1
        row = 0 if cy <= y1 else (1 if cy <= y2 else 2)
        binary[pos_map[(row, col)]] = 1

    return tuple(binary)


def group_dots_into_lines(dots, line_gap=None):
    """
    Group detected dots into horizontal Braille text lines.

    If line_gap is None (default) it is detected automatically from the
    bimodal y-gap distribution of the dots, making this function work
    correctly at any image DPI or resolution.
    """
    if line_gap is None:
        line_gap = _auto_line_gap(dots)
    return _group_dots_into_lines(dots, line_gap)


def extract_braille_patterns(image_path):
    """
    Full pipeline: image path -> list-of-lines of 6-bit Braille patterns.

    Every spacing parameter is auto-detected from the image:
      - line_gap   : y-threshold for grouping dots into text lines
      - pair_gap   : x-threshold for pairing the left/right columns of a cell
      - space_gap  : inter-cell distance threshold for word spaces
      - y1, y2     : row-boundary thresholds within each text line

    This makes the function resolution/DPI independent.
    """
    _, thresh = preprocess_image(image_path)
    dots = detect_dots(thresh)

    # Auto-detect line grouping threshold
    line_gap = _auto_line_gap(dots)
    lines = _group_dots_into_lines(dots, line_gap)

    all_patterns = []

    for line_dots in lines:
        # 1. Row boundaries from this line's actual y-positions
        y1, y2 = _find_row_boundaries(line_dots)

        # 2. Cluster dots into x-columns
        cols = cluster_columns(line_dots, x_gap=12)
        col_xs = [np.mean([d[0] for d in c]) for c in cols]

        # 3. Within-cell pair gap (auto-detected)
        pair_gap = _find_pair_gap(col_xs)

        # 4. Pair adjacent columns into Braille cells
        cells_raw = []
        i = 0
        while i < len(cols):
            if i < len(cols) - 1 and (col_xs[i + 1] - col_xs[i]) <= pair_gap:
                cells_raw.append(build_cell_from_columns(cols[i], cols[i + 1]))
                i += 2
            else:
                cells_raw.append(build_cell_from_columns(cols[i]))
                i += 1

        # 5. Word-space gap (auto-detected)
        space_gap = _find_space_gap(cells_raw)

        # 6. Build pattern list, inserting space tokens where needed
        line_patterns = []
        for j, cell in enumerate(cells_raw):
            pattern = cell_to_binary(cell["dots"], y1, y2)
            line_patterns.append(pattern)

            if j < len(cells_raw) - 1:
                gap = cells_raw[j + 1]["center_x"] - cell["center_x"]
                if gap >= space_gap:
                    line_patterns.append((0, 0, 0, 0, 0, 0))  # word space

        all_patterns.append(line_patterns)

    return all_patterns
