from math import fsum

import altair as alt
from pandas import DataFrame


def number(value, digits=2):
    return "Не определено" if value is None else f"{value:.{digits}f}".replace(".", ",")


def percent(value):
    if value is None:
        return "Не определено"
    if 0 < value < .001:
        return "<0,1%"
    return number(value * 100, 1) + "%"


def exact_percent(value):
    if value is not None and 0 < value < .00001:
        return "<0,001%"
    return "Не определено" if value is None else (f"{value * 100:.4g}".replace(".", ",") + "%")


def probability_label(item):
    if not isinstance(item, dict):
        return "Нет данных"
    if item.get("status") == "STRUCTURAL_ZERO":
        return "0% · такой исход невозможен"
    if item.get("status") == "OK_LOG_ONLY":
        return "Очень малая вероятность, больше нуля"
    if item.get("probability") == 0 and (item.get("scenarios") or item.get("accuracy") == "SCENARIO_ESTIMATE"):
        return "Событие не встретилось в смоделированных матчах"
    if item.get("probability") is None and ("ZERO" in item.get("status", "") or item.get("point_estimate") == 0) and item.get("scenarios"):
        return "Событие не встретилось в смоделированных матчах"
    if item.get("probability") is None and item.get("status") == "NUMERICALLY_UNCERTAIN":
        return "Численно не определено"
    return percent(item.get("probability"))


def clock(value):
    if value is None:
        return "Не определено"
    minutes, seconds = divmod(round(value), 60)
    return f"{minutes}:{seconds:02d}"


def span(interval, is_time=False):
    if not interval or None in interval:
        return "Не определено"
    convert = clock if is_time else str
    return "–".join(convert(v) for v in interval)


def exact_at(law, x, cumulative=False):
    masses = law.get("cdf" if cumulative else "probabilities") or []
    origin = law["displayed_support"][0]
    return masses[x - origin] if 0 <= x - origin < len(masses) else None


def interval_window(laws, amount):
    known = [law for law in laws if law.get("probabilities")]
    if not known:
        return None
    qs = [law.get("central_intervals", {}).get("95") for law in known]
    if not all(q and None not in q for q in qs):
        return min(law["displayed_support"][0] for law in known), max(law["displayed_support"][1] for law in known)
    lo, hi = min(q[0] for q in qs), max(q[1] for q in qs)
    return max(min(law["displayed_support"][0] for law in known), lo - amount), min(max(law["displayed_support"][1] for law in known), hi + amount)


def series_points(law, series, lo, hi, cumulative, seconds, time_bin=30):
    probabilities = law.get("probabilities") or []
    cdf = law.get("cdf") or []
    origin = law["displayed_support"][0]
    end = min(hi, origin + len(probabilities) - 1)
    points = []

    x = max(lo, origin)
    while x <= end:
        right = min(end, ((x - 1) // time_bin + 1) * time_bin) if seconds and x > 0 and not cumulative else x
        a, b = x - origin, right - origin
        mass = cdf[b] if cumulative else fsum(probabilities[a:b+1])
        label = clock(x) if seconds else str(x)
        if right != x:
            label += "–" + clock(right)
        center = (x + right) / 2
        points.append(dict(x=center, left=x - .48, right=right + .48, value=mass * 100, series=series, label=label,
                           precise=exact_percent(mass)))
        x = right + 1
    return points


def hidden_known_mass(law, window):
    origin = law["displayed_support"][0]
    return fsum(v for i, v in enumerate(law["probabilities"], origin) if not window[0] <= i <= window[1])


def matrix_values(matrix):
    axes = list(matrix["axes"])
    if axes not in (["HOME","AWAY"], ["AWAY","HOME"]):
        raise ValueError("Неизвестные направления осей матрицы.")
    values = matrix["probabilities"]
    if not values or not all(len(row) == len(values[0]) for row in values):
        raise ValueError("Неверный размер матрицы.")
    return values if axes[0] == "HOME" else list(map(list, zip(*values)))


def chart_style(chart, pal):
    return (chart.configure(background="transparent", font="Arial", padding=3)
            .configure_axis(labelColor=pal["muted"], titleColor=pal["muted"], domainColor=pal["line"],
                            tickColor=pal["line"], gridColor=pal["line"], labelFontSize=12, titleFontSize=12,
                            titleFontWeight="normal", labelPadding=5)
            .configure_view(stroke=None))


def distribution_chart(laws, names, window, cumulative, is_time, unit, pal, *, actual=None,
                       fact_labels=False, time_bin=30, height=190):
    layers = []
    pad = max(.8, (window[1] - window[0]) * .035) if fact_labels else .8
    left = window[0] - pad
    if all(law["displayed_support"][0] >= 1 for law in laws):
        left = max(.5, left)
    scale = alt.Scale(domain=[left, window[1] + pad], nice=False, zero=False)
    for idx, (law, name) in enumerate(zip(laws, names)):
        rows = series_points(law, name, *window, cumulative, is_time, time_bin)
        if not rows:
            continue

        if len(laws) == 2:
            for r in rows:
                if idx == 0:
                    r["right"] = r["x"] - .015
                else:
                    r["left"] = r["x"] + .015
        base = alt.Chart(DataFrame(rows)).encode(
            y=alt.Y("value:Q", title="Вероятность, %", axis=alt.Axis(tickCount=4, format=".3~g"), scale=alt.Scale(zero=True)),
            tooltip=[alt.Tooltip("series:N", title="Серия"), alt.Tooltip("label:N", title=unit), alt.Tooltip("precise:N", title="Вероятность")])
        ticks = alt.ExprRef(expr="width < 460 ? 5 : 8")
        axis = alt.Axis(grid=False, tickCount=ticks, tickMinStep=1)
        if is_time:
            axis = alt.Axis(grid=False, tickCount=ticks, tickMinStep=60, labelExpr="floor(datum.value/60) + ':' + format(datum.value%60,'02d')")
        color = pal["accent"] if idx == 0 else pal["away"]
        if cumulative:
            layer = base.mark_line(interpolate="step-after", color=color, strokeWidth=2, strokeDash=[6,3] if idx else [1,0]).encode(
                x=alt.X("x:Q", title=unit, scale=scale, axis=axis))
        else:
            opacity = .88 if idx == 0 else .60 if fact_labels else .12
            layer = base.mark_rect(fill=color, fillOpacity=opacity, stroke=color, strokeWidth=1).encode(
                x=alt.X("left:Q", title=unit, scale=scale, axis=axis), x2=alt.X2("right:Q"))
        layers.append(layer)
    observed = [dict(x=value, label=f"Факт · {name}", display=clock(value) if is_time else str(value), team=idx)
                for idx, (name, value) in enumerate(zip(names, actual or [])) if type(value) is int]
    if observed:
        for i, record in enumerate(observed):
            color = pal["accent"] if fact_labels and record["team"] == 0 else pal["ink"]
            mark = alt.Chart(DataFrame([record])).encode(x=alt.X("x:Q", scale=scale), tooltip=[
                alt.Tooltip("label:N", title=None), alt.Tooltip("display:N", title=unit)])
            if fact_labels:
                y = 10 + 16 * i
                layers.append(mark.mark_rule(color=color, strokeDash=[5, 3], strokeWidth=1.6)
                              .encode(y=alt.value(y + 8), y2=alt.value("height")))
                for ink, stroke, weight in ((pal["background"], pal["background"], 4), (color, None, 0)):
                    props = {"stroke": stroke, "strokeWidth": weight} if stroke else {}
                    layers.append(mark.mark_text(color=ink, fontSize=12, fontWeight="bold", **props)
                                  .encode(y=alt.value(y), text="display:N"))
            else:
                layers.append(mark.mark_rule(color=color, strokeDash=[4, 3]))
    return chart_style(alt.layer(*layers).properties(height=height), pal)


def heat_chart(values, home, away, hmax, amax, pal, *, selectable=False, actual=None, selected_pair=None):
    rows = [dict(home=h, away=a, value=values[h][a]*100, precise=exact_percent(values[h][a]),
                 actual=(h, a) == actual, chosen=(h, a) == selected_pair)
            for h in range(hmax+1) for a in range(amax+1)]
    chart = alt.Chart(DataFrame(rows)).mark_rect().encode(
        x=alt.X("home:O", title=f"{home} · хозяева", axis=alt.Axis(values=list(range(0,hmax+1,max(1,hmax//8))), labelAngle=0)),
        y=alt.Y("away:O", title=f"{away} · гости", sort="descending", axis=alt.Axis(values=list(range(0,amax+1,max(1,amax//8))))),
        color=alt.Color("value:Q", title="%", scale=alt.Scale(range=[pal["surface"], pal["accent"]]),
                        legend=alt.Legend(orient="bottom", titleColor=pal["ink"], labelColor=pal["muted"])),
        tooltip=[alt.Tooltip("home:O", title=home), alt.Tooltip("away:O", title=away), alt.Tooltip("precise:N", title="Вероятность")])
    if selectable:
        selected = alt.selection_point(name="cell", fields=["home", "away"], on="click", empty=False, toggle=False)
        highlight = alt.datum.chosen if selected_pair is not None else selected
        chart = chart.add_params(selected).encode(
            stroke=alt.condition(highlight | alt.datum.actual, alt.value(pal["ink"]), alt.value(None)),
            strokeWidth=alt.condition(highlight, alt.value(3), alt.value(1)))
    return chart_style(chart.properties(height=235), pal)
