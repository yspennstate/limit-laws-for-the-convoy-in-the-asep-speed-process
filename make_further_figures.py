"""Write fig_rule, fig_regimes, fig_lambda, fig_nuv, fig_identity, fig_reflect, fig_compare,
fig_paths, fig_split, fig_meanerr and fig_rate.

All use c = 1/4.  fig_rule, fig_regimes and fig_identity are diagrams.  fig_lambda and
fig_nuv plot formulas of the paper; fig_meanerr and fig_rate are computed exactly from the
chain; fig_reflect, fig_compare, fig_paths and fig_split are random paths with fixed seeds.
Needs numpy.
"""
import math
import random

import numpy as np

from check import formula_moment, initial, poch, v_formula
from make_figures import C, axes, path, write
from make_more_figures import legend, sample_walk


def frame(width, x0, x1, y0, y1, height, xticks, yticks, xlabel, ylabel):
    """Axes on [x0,x1] x [y0,y1]; returns the lines and the two coordinate maps."""
    def mx(x):
        return (x - x0) * width / (x1 - x0)

    def my(y):
        return (y - y0) * height / (y1 - y0)

    out = [f"\\draw[->] (0,0) -- ({width + 0.3},0) node[right] {{{xlabel}}};",
           f"\\draw[->] (0,0) -- (0,{height + 0.3}) node[above] {{{ylabel}}};"]
    for t in xticks:
        out.append(f"\\draw ({mx(t):.3f},0) -- ({mx(t):.3f},-0.08) node[below] {{\\small ${t:g}$}};")
    for t in yticks:
        out.append(f"\\draw (0,{my(t):.3f}) -- (-0.08,{my(t):.3f}) node[left] {{\\small ${t:g}$}};")
    return out, mx, my


def line(points, mx, my, style):
    text = " -- ".join(f"({mx(x):.3f},{my(y):.3f})" for x, y in points)
    return f"\\draw[{style}] {text};"


def stairs(values, first=0):
    out = []
    for i, v in enumerate(values, start=first):
        out += [(i, v), (i + 1, v)]
    return out


def figure_rule():
    body = []
    for k, label in enumerate(range(-3, 4)):
        x = 1.1 * k + 2.0
        body.append(f"\\node[draw,circle,minimum size=7mm,inner sep=0pt] at ({x:.2f},1.8) {{\\small ${label}$}};")
        body.append(f"\\node[below] at ({x:.2f},1.35) {{\\scriptsize site ${label}$}};")
    body.append("\\node at (0.9,1.8) {$\\cdots$};\\node at (9.7,1.8) {$\\cdots$};")
    body.append("\\node[left] at (0.5,1.8) {\\small time $0$};")
    for row, (left, right, rate) in enumerate((("i", "j", "$1$"), ("j", "i", "$q$"))):
        y = -0.2 - 1.1 * row
        for x, name in ((2.0, left), (2.75, right), (7.0, right), (7.75, left)):
            body.append(f"\\node[draw,circle,minimum size=7mm,inner sep=0pt] at ({x},{y:.2f}) {{\\small ${name}$}};")
        body.append(f"\\draw[->,thick] (3.6,{y:.2f}) -- node[above] {{\\small rate {rate}}} (6.1,{y:.2f});")
    body.append("\\node[left] at (0.5,-0.75) {\\small for $i<j$};")
    write("fig_rule.tex", body)


def figure_regimes():
    body = ["\\draw[->,thick] (0,0) -- (13.2,0) node[right] {$1-q$};"]
    for x, label in ((1.2, "$n^{-1}$"), (6.0, "$n^{-1/2}$"), (12.4, "fixed")):
        body.append(f"\\draw[thick] ({x},0.12) -- ({x},-0.12) node[below] {{\\small {label}}};")
    body += [
        "\\node[above,align=center] at (3.6,0.25) {\\small $N_n\\approx(1-q)\\,n$\\\\\\small limit $cYt$\\\\\\small \\cref{thm:window}(b)};",
        "\\node[above,align=center] at (6.0,1.95) {\\small $-\\sqrt n\\log q\\to\\gamma$: $N_n\\approx\\sqrt n$\\\\\\small limit $\\gamma^{-1}\\log(1+Y\\int e^{\\sqrt2B_s}ds)$\\\\\\small \\cref{thm:window}(a)};",
        "\\draw[->] (6.0,1.9) -- (6.0,0.2);",
        "\\node[above,align=center] at (9.4,0.25) {\\small $N_n\\approx\\sqrt n$\\\\\\small limit $\\sqrt{2c}\\,\\max W$\\\\\\small \\cref{thm:fixed}};",
        "\\node[below,align=center] at (9.1,-0.75) {\\small $N_n-M_n\\approx(1-q)^{-1}$\\\\\\small limit $\\log(XY)$, \\cref{thm:one}};",
        "\\node[below,align=center] at (12.6,-0.75) {\\small $N_n-M_n\\approx1$\\\\\\small limit $V-Q$\\\\\\small \\cref{thm:diff}};",
    ]
    write("fig_regimes.tex", body)


def figure_lambda():
    body, mx, my = frame(10.5, 0.3, 1.0, 0.0, 10.0, 4.6, (0.4, 0.6, 0.8, 1.0), (1, 4, 7, 10),
                         "$q$", "$\\lambda_j$")
    grid = [0.3 + 0.7 * i / 140 for i in range(141)]
    rows = []
    for j, style in ((1, "thick"), (2, "thick, dashed"), (3, "thick, densely dotted")):
        pts = [(q, 1 + C * (q ** (-j / 2) - q ** (j / 2)) ** 2) for q in grid]
        assert max(y for _, y in pts) <= 10.0
        body.append(line(pts, mx, my, style))
        rows.append((style, f"$j={j}$"))
    body += legend(8.2, 4.4, rows)
    write("fig_lambda.tex", body)


def figure_nuv(q=0.7, vmax=14):
    mean = sum(q ** j / (1 - q ** j) for j in range(1, 400))
    big = v_formula(q, 30)
    got = sum(v * p for v, p in enumerate(big))
    assert abs(sum(big) - 1) < 1e-3 and abs(got - mean) < 2e-2, (sum(big), got, mean)
    law = initial(q, vmax + 1)
    ymax = 0.25
    assert max(max(law), max(big[: vmax + 1])) <= ymax
    body, mx, my = frame(11.0, 0.0, vmax, 0.0, ymax, 4.6, range(0, vmax + 1, 2), (0.05, 0.1, 0.15, 0.2, 0.25),
                         "$v$", "probability")
    body.append(line([(v, law[v]) for v in range(vmax + 1)], mx, my, "thick, dashed"))
    body.append(line([(v, big[v]) for v in range(vmax + 1)], mx, my, "thick"))
    for v in range(vmax + 1):
        body.append(f"\\draw ({mx(v):.3f},{my(law[v]):.3f}) circle (2.4pt);")
        body.append(f"\\fill ({mx(v):.3f},{my(big[v]):.3f}) circle (2.0pt);")
    body.append(f"\\draw[densely dotted] ({mx(mean):.3f},0) -- ({mx(mean):.3f},{my(ymax):.3f}) node[right] {{\\small common mean ${mean:.2f}$}};")
    body += legend(8.0, 3.6, (("thick", "$V$"), ("thick, dashed", "$Q$")))
    write("fig_nuv.tex", body)
    return mean, got, big[0], law[0]


def figure_identity():
    start, steps = 2, (1, -1, -1, 0, 1, 1, -1, 0, -1, -1, 1, -1)
    levels = [start]
    for s in steps:
        levels.append(levels[-1] + s)
    body, mx, my = frame(12.0, 0, len(steps), 0, 4, 4.0, range(1, len(steps) + 1), (0, 1, 2, 3),
                         "$j$", "$Q_1+S_j$")
    body.append(line(list(enumerate(levels)), mx, my, "thin"))
    count = {}
    for j, s in enumerate(steps, start=1):
        if s == -1:
            a = levels[j - 1]
            count[a] = count.get(a, 0) + 1
            body.append(line([(j - 1, a), (j, a - 1)], mx, my, "line width=2pt"))
            body.append(f"\\node[above right,inner sep=1pt] at ({mx(j - 0.5):.3f},{my(a - 0.5):.3f}) {{\\scriptsize $1{{+}}zq^{{{a}}}$}};")
    for i, v in enumerate(levels):
        body.append(f"\\fill ({mx(i):.3f},{my(v):.3f}) circle (1.4pt);")
    write("fig_identity.tex", body)
    return dict(sorted(count.items()))


def figure_reflect(n=60):
    for seed in range(1, 2000):
        level, s, m, count = sample_walk(0.0, n, seed)
        if 6 <= m[-1] <= 9 and max(s) >= 2:
            break
    assert m == count
    low, high = -(max(m) + 1), max(s) + 1
    body, mx, my = frame(12.0, 0, n + 1, low, high, 4.4, range(10, n + 1, 10), (), "$i$", "")
    for t in range(low, high + 1, 2):
        body.append(f"\\draw (0,{my(t):.3f}) -- (-0.08,{my(t):.3f}) node[left] {{\\small ${t}$}};")
    body.append(f"\\draw[densely dotted] (0,{my(0):.3f}) -- ({mx(n + 1):.3f},{my(0):.3f});")
    body.append(line(stairs(s), mx, my, "thick"))
    body.append(line(stairs([-v for v in m]), mx, my, "dashed"))
    for i in range(1, n + 1):
        if count[i] > count[i - 1]:
            body.append(f"\\fill ({mx(i):.3f},{my(s[i]):.3f}) circle (2.4pt);")
    body += legend(1.0, my(-2.7), (("thick", "$S_i$"), ("dashed", "$-M_i$"), ("dot", "marked time")))
    write("fig_reflect.tex", body)
    return seed, m[-1]


def compare_path(q, k, n, seed):
    """One path: Q_1, M_i, N_i and D^K_i."""
    rng = random.Random(seed)
    law = initial(q, 200)
    r, a = rng.random(), 0
    while r > law[a]:
        r -= law[a]
        a += 1
    q1, s, m, count, extra = a, 0, [0], [0], [0]
    for _ in range(n):
        u = rng.random()
        step = 1 if u < C else (-1 if u < 2 * C else 0)
        marked, counted = False, False
        if step == -1:
            eta = rng.random()
            marked = eta <= q ** a
            counted = eta <= q ** k
        if not marked:
            a += step
        s += step
        m.append(max(m[-1], -s))
        count.append(count[-1] + marked)
        extra.append(extra[-1] + counted)
        assert a == q1 + s + count[-1]
    return q1, m, count, extra


def figure_compare(q=0.6, k=4, n=200):
    for seed in range(1, 5000):
        q1, m, count, extra = compare_path(q, k, n, seed)
        if 1 <= q1 <= 2 and 9 <= m[-1] <= 14 and count[-1] >= m[-1] and 2 <= extra[-1] <= 5:
            break
    low = [v - q1 for v in m]
    high = [v + k - 1 + d for v, d in zip(m, extra)]
    assert all(lo <= c <= hi for lo, c, hi in zip(low, count, high))
    top, bottom = max(high) + 1, min(low)
    body, mx, my = frame(12.0, 0, n + 1, bottom, top, 4.6, range(40, n + 1, 40), (), "$i$", "")
    for t in range(0, top, 4):
        body.append(f"\\draw (0,{my(t):.3f}) -- (-0.08,{my(t):.3f}) node[left] {{\\small ${t}$}};")
    body.append(line(stairs(count), mx, my, "very thick"))
    body.append(line(stairs(low), mx, my, "dashed"))
    body.append(line(stairs(high), mx, my, "densely dotted, thick"))
    body += legend(1.0, my(top) - 0.1, (("very thick", "$N_i$"), ("dashed", "$M_i-Q_1$"),
                                         ("densely dotted, thick", "$M_i+K-1+D^K_i$")))
    write("fig_compare.tex", body)
    return seed, q1, m[-1], count[-1], extra[-1]


def figure_paths(q=0.6, n=4000, seeds=(1, 2, 3, 4, 5)):
    root = math.sqrt(n)
    ymax = 1.8
    body, mx, my = frame(11.0, 0.0, 1.0, 0.0, ymax, 4.8, (0.25, 0.5, 0.75, 1.0), (0.5, 1.0, 1.5),
                         "$t$", "$N_{\\lfloor nt\\rfloor}/\\sqrt n$")
    ends = []
    for seed in seeds:
        level, s, m, count = sample_walk(q, n, seed)
        pts = [(i / n, count[i] / root) for i in range(0, n + 1, 10)]
        assert max(y for _, y in pts) <= ymax, max(y for _, y in pts)
        body.append(line(pts, mx, my, "black!45"))
        ends.append(count[n] / root)
    grid = [i / 100 for i in range(101)]
    body.append(line([(t, math.sqrt(4 * C * t / math.pi)) for t in grid], mx, my, "very thick"))
    body.append(line([(t, 1.959964 * math.sqrt(2 * C * t)) for t in grid], mx, my, "thick, dashed"))
    body.append(line([(t, 0.062707 * math.sqrt(2 * C * t)) for t in grid], mx, my, "thick, dashed"))
    body += legend(0.6, 4.6, (("very thick", "mean of the limit"), ("thick, dashed", "$5\\%$ and $95\\%$ quantiles")))
    body.append("\\draw[black!45] (0.6,3.7) -- (1.5,3.7);\\node[right] at (1.5,3.7) {\\small five paths};")
    write("fig_paths.tex", body)
    return [round(e, 3) for e in ends]


def figure_split(n=40):
    for seed in range(1, 5000):
        level, s, m, count = sample_walk(0.6, n, seed)
        tau = s.index(min(s))
        if 16 <= tau <= 24 and m[-1] >= 4 and max(s[:tau]) >= 2 and max(s[tau:]) >= s[tau] + 5:
            break
    low, high = min(s) - 1, max(s) + 2
    body, mx, my = frame(12.0, 0, n + 1, low, high, 4.4, range(10, n + 1, 10), (), "$i$", "$S_i$")
    for t in range(low + 1, high, 2):
        body.append(f"\\draw (0,{my(t):.3f}) -- (-0.08,{my(t):.3f}) node[left] {{\\small ${t}$}};")
    body.append(line(list(enumerate(s)), mx, my, "thin"))
    for j in range(1, n + 1):
        if s[j] < s[j - 1]:
            body.append(line([(j - 1, s[j - 1]), (j, s[j])], mx, my, "line width=2pt"))
    body.append(f"\\draw[dashed] (0,{my(s[tau]):.3f}) -- ({mx(n):.3f},{my(s[tau]):.3f}) node[right] {{\\small $-M_n$}};")
    body.append(f"\\draw[dashed] ({mx(tau):.3f},0) -- ({mx(tau):.3f},{my(high):.3f}) node[above] {{\\small $i=\\tau$}};")
    y = my(high) - 0.7
    body.append(f"\\draw[->,thick] ({mx(tau) - 0.2:.3f},{y:.3f}) -- node[above] {{\\small $R^-$, read backwards}} ({mx(tau) - 3.6:.3f},{y:.3f});")
    body.append(f"\\draw[->,thick] ({mx(tau) + 0.2:.3f},{y:.3f}) -- node[above] {{\\small $R^+$}} ({mx(tau) + 3.6:.3f},{y:.3f});")
    write("fig_split.tex", body)
    return seed, tau, m[-1]


def mean_errors(q, n, top):
    """E N_m - sqrt(4cm/pi) for m <= n; E N_m is the sum of c E q^{Q_i}."""
    law = np.array(initial(q, top))
    power = np.array([1.0 if a == 0 else q ** a for a in range(top)])
    total, out = 0.0, []
    for m in range(1, n + 1):
        total += C * float(law @ power)
        new = (1.0 - 2.0 * C) * law + C * power * law
        new[1:] += C * law[:-1]
        new[:-1] += C * (1.0 - power[1:]) * law[1:]
        law = new
        out.append(total - math.sqrt(4 * C * m / math.pi))
    assert abs(law.sum() - 1) < 1e-6, law.sum()
    return out


def figure_meanerr(n=4000):
    x0, x1 = 1.0, math.log10(n)
    body, mx, my = frame(11.0, x0, x1, -1.1, -0.3, 4.4, (), (), "$n$", "")
    for t in (10, 100, 1000):
        body.append(f"\\draw ({mx(math.log10(t)):.3f},0) -- ({mx(math.log10(t)):.3f},-0.08) node[below] {{\\small ${t}$}};")
    for t in (-1.0, -0.8, -0.6, -0.5, -0.4):
        body.append(f"\\draw (0,{my(t):.3f}) -- (-0.08,{my(t):.3f}) node[left] {{\\small ${t:g}$}};")
    body.append(f"\\draw[densely dotted] (0,{my(-0.5):.3f}) -- ({mx(x1):.3f},{my(-0.5):.3f});")
    rows, ends = [], []
    for q, style in ((0.0, "thick"), (0.3, "thick, dashed"), (0.6, "thick, dash dot")):
        err = mean_errors(q, n, 420)
        picks = sorted({int(round(10 ** (1 + (x1 - 1) * i / 120))) for i in range(121)})
        pts = [(math.log10(m), err[m - 1]) for m in picks]
        assert all(-1.1 <= y <= -0.3 for _, y in pts), (q, min(y for _, y in pts), max(y for _, y in pts))
        body.append(line(pts, mx, my, style))
        rows.append((style, f"$q={q:g}$"))
        ends.append((q, round(err[9], 4), round(err[-1], 4)))
    body += legend(8.0, 1.4, rows)
    write("fig_meanerr.tex", body)
    return ends


def log_mgf(q, theta, ns, top):
    """(1/n) log E exp(theta N_n) from the chain, for the n in ns."""
    law = np.array(initial(q, top))
    power = np.array([1.0 if a == 0 else q ** a for a in range(top)])
    weight, total, out = math.exp(theta), 0.0, {}
    for m in range(1, max(ns) + 1):
        new = (1.0 - 2.0 * C) * law + C * weight * power * law
        new[1:] += C * law[:-1]
        new[:-1] += C * (1.0 - power[1:]) * law[1:]
        size = new.sum()
        total += math.log(size)
        law = new / size
        if m in ns:
            out[m] = total / m
    return out


def figure_rate(q=0.5, ns=(25, 100, 400)):
    exact = log_mgf(q, -math.log(q), (25,), 260)[25]
    assert abs(exact - math.log(formula_moment(q, C, 1, 25)) / 25) < 1e-9, exact
    body, mx, my = frame(10.5, -2.0, 3.0, -0.25, 1.9, 4.8, (), (0.5, 1.0, 1.5), "$\\theta$", "")
    for t in (-2, -1, 0, 1, 2, 3):
        body.append(f"\\draw ({mx(t):.3f},0) -- ({mx(t):.3f},-0.08) node[below] {{\\small ${t}$}};")
    body.append(f"\\draw[densely dotted] (0,{my(0):.3f}) -- ({mx(3):.3f},{my(0):.3f}) node[right] {{\\small $0$}};")
    grid = [-2 + 5 * i / 50 for i in range(51)]
    values = [log_mgf(q, t, ns, 260) for t in grid]
    lim = [math.log(1 + 4 * C * math.sinh(max(t, 0) / 2) ** 2) for t in grid]
    body.append(line(list(zip(grid, lim)), mx, my, "very thick"))
    styles = ("thick, densely dotted", "thick, dash dot", "thick, dashed")
    for n, style in zip(ns, styles):
        pts = [(t, v[n]) for t, v in zip(grid, values)]
        assert all(-0.25 <= y <= 1.9 for _, y in pts), (n, min(y for _, y in pts), max(y for _, y in pts))
        body.append(line(pts, mx, my, style))
    body += legend(0.8, 4.6, [("very thick", "$\\Lambda(\\theta)$")] + [(s, f"$n={n}$") for n, s in zip(ns, styles)])
    write("fig_rate.tex", body)
    return [(n, round(values[-1][n], 4), round(values[0][n], 4)) for n in ns], round(lim[-1], 4)


if __name__ == "__main__":
    figure_rule()
    figure_regimes()
    figure_lambda()
    print("nuv: mean, mean from 30 terms, P(V=0), P(Q=0):", figure_nuv())
    print("identity: factors by exponent:", figure_identity())
    print("reflect: seed, M_n:", figure_reflect())
    print("compare: Q1, N, lower, upper:", figure_compare())
    print("paths: end values:", figure_paths())
    print("split: seed, tau, M_n:", figure_split())
    print("meanerr: q, error at n=10, at n=4000:", figure_meanerr())
    print("rate: (n, value at 3, at -2), limit at 3:", figure_rate())
