"""Write the TikZ figures of the paper: fig_path, fig_law, fig_diff, fig_mean.

All data come from the chain of the paper with c = 1/4: one sample path with a
fixed seed, the exact law of N_n, and exact means.  Needs numpy.
"""
import math
import random

import numpy as np

from check import initial, limit_mean, v_formula, window_mean

C = 0.25


def write(name, body):
    with open(name, "w", newline="\n") as handle:
        handle.write("\\begin{tikzpicture}\n" + "\n".join(body) + "\n\\end{tikzpicture}%\n")


def axes(width, height, xmax, ymax, xticks, yticks, xlabel, ylabel):
    sx, sy = width / xmax, height / ymax
    out = [f"\\draw[->] (0,0) -- ({width + 0.3},0) node[right] {{{xlabel}}};",
           f"\\draw[->] (0,0) -- (0,{height + 0.3}) node[above] {{{ylabel}}};"]
    for t in xticks:
        out.append(f"\\draw ({t * sx:.3f},0) -- ({t * sx:.3f},-0.08) node[below] {{\\small ${t:g}$}};")
    for t in yticks:
        out.append(f"\\draw (0,{t * sy:.3f}) -- (-0.08,{t * sy:.3f}) node[left] {{\\small ${t:g}$}};")
    return out, sx, sy


def path(points, sx, sy, style):
    text = " -- ".join(f"({x * sx:.3f},{y * sy:.3f})" for x, y in points)
    return f"\\draw[{style}] {text};"


def sample_path(q=0.6, n=80, seed=11):
    rng = random.Random(seed)
    law = initial(q, 100)
    r, a = rng.random(), 0
    while r > law[a]:
        r -= law[a]
        a += 1
    levels, marks = [a], []
    for i in range(1, n + 1):
        u = rng.random()
        step = 1 if u < C else (-1 if u < 2 * C else 0)
        if step == -1 and rng.random() <= q ** a:
            marks.append((i, a))
        else:
            a += step
        levels.append(a)
    return levels, marks


def figure_path():
    n = 80
    levels, marks = sample_path(n=n)
    top = max(levels) + 1
    body, sx, sy = axes(12.0, 3.6, n + 1, top, range(10, n + 1, 10), range(0, top, 2),
                        "$i$", "$Q_i$")
    stairs = []
    for i, level in enumerate(levels[:n], start=1):
        stairs += [(i, level), (i + 1, level)]
    body.append(path(stairs, sx, sy, "thick"))
    for i, level in marks:
        body.append(f"\\fill ({(i + 0.5) * sx:.3f},{level * sy:.3f}) circle (2.2pt);")
    write("fig_path.tex", body)
    return len(marks)


def exact_law(q, n, top):
    """Law of N_n: table[a, m] = P(Q = a, N = m)."""
    table = np.zeros((top, n + 1))
    table[:, 0] = initial(q, top)
    power = np.array([1.0 if a == 0 else q ** a for a in range(top)])[:, None]
    for _ in range(n):
        new = (1.0 - 2.0 * C) * table
        new[1:] += C * table[:-1]
        new[:-1] += C * (1.0 - power[1:]) * table[1:]
        new[:, 1:] += C * power * table[:, :-1]
        table = new
    return table.sum(axis=0)


def figure_law(n=400):
    root = math.sqrt(n)
    xmax, ymax = 2.4, 1.3
    body, sx, sy = axes(11.0, 5.0, xmax, ymax, (0, 0.5, 1, 1.5, 2), (0.4, 0.8, 1.2),
                        "$N_n/\\sqrt n$", "density")
    var = 2 * C
    grid = [i * xmax / 120 for i in range(121)]
    body.append(path([(y, 2 * math.exp(-y * y / (2 * var)) / math.sqrt(2 * math.pi * var)) for y in grid],
                     sx, sy, "very thick"))
    for q, style in ((0.0, "thick, densely dotted"), (0.5, "thick, dashed"), (0.8, "thick, dash dot")):
        law = exact_law(q, n, 160)
        points = [(m / root, root * law[m]) for m in range(int(xmax * root) + 1)]
        body.append(path(points, sx, sy, style))
    legend = (("very thick", "limit"), ("thick, densely dotted", "$q=0$"),
              ("thick, dashed", "$q=0.5$"), ("thick, dash dot", "$q=0.8$"))
    for k, (style, label) in enumerate(legend):
        y = 4.7 - 0.45 * k
        body.append(f"\\draw[{style}] (8.0,{y}) -- (8.9,{y}) node[right] {{\\small {label}}};")
    write("fig_law.tex", body)


def figure_mean():
    xmax, ymax = 6.0, 0.62
    body, sx, sy = axes(11.0, 4.5, xmax, ymax, range(1, 7), (0.2, 0.4, 0.6), "$\\gamma$",
                        "mean of $N_n/\\sqrt n$")
    grid = [i * xmax / 60 for i in range(1, 61)]
    body.append(path([(0.0, 0.0)] + [(g, limit_mean(C, g, step=4e-3, end=60.0)) for g in grid],
                     sx, sy, "very thick"))
    flat = math.sqrt(4 * C / math.pi)
    body.append(path([(0, flat), (xmax, flat)], sx, sy, "dashed"))
    rows = []
    for n, mark in ((100, "\\draw ({x},{y}) circle (2.4pt);"), (900, "\\fill ({x},{y}) circle (2.0pt);")):
        for g in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0):
            value = window_mean(C, g, n)
            rows.append((n, g, value))
            body.append(mark.format(x=f"{g * sx:.3f}", y=f"{value * sy:.3f}"))
    write("fig_mean.tex", body)
    return rows


def chain_diff(q, n, size=40):
    """Law of N_n - M_n for the chain started at level 0; the state is (S+M, N-M)."""
    top = int(8 * math.sqrt(2 * C * n)) + 30
    p = np.zeros((top, size))
    p[0, 0] = 1.0
    mark = q ** (np.arange(top)[:, None] + np.arange(size)[None, :])
    for _ in range(n):
        new = (1.0 - 2.0 * C) * p
        new[1:, :] += C * p[:-1, :]
        marked = C * mark * p
        unmarked = C * p - marked
        new[:-1, 1:] += marked[1:, :-1]
        new[0, :] += marked[0, :]
        new[:-1, :] += unmarked[1:, :]
        new[0, :-1] += unmarked[0, 1:]
        p = new
    return p.sum(axis=0)


def figure_diff(n=1600, vmax=8):
    xmax, ymax = vmax, 0.55
    body, sx, sy = axes(11.0, 4.6, xmax, ymax, range(0, vmax + 1), (0.1, 0.2, 0.3, 0.4, 0.5),
                        "$v$", "probability")
    styles = ((0.3, "thick"), (0.5, "thick, dashed"), (0.7, "thick, densely dotted"))
    for k, (q, style) in enumerate(styles):
        formula = v_formula(q, vmax + 1)
        body.append(path(list(enumerate(formula)), sx, sy, style))
        chain = 2.0 * chain_diff(q, 4 * n) - chain_diff(q, n)
        for v in range(vmax + 1):
            body.append(f"\\draw ({v * sx:.3f},{chain[v] * sy:.3f}) circle (2.4pt);")
        y = 4.3 - 0.45 * k
        body.append(f"\\draw[{style}] (8.0,{y}) -- (8.9,{y}) node[right] {{\\small $q={q:g}$}};")
    write("fig_diff.tex", body)


if __name__ == "__main__":
    print("marks on the sample path:", figure_path())
    figure_law()
    figure_diff()
    for row in figure_mean():
        print("n=%d gamma=%g mean %.5f" % row)
