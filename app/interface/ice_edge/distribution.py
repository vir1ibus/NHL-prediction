from math import fsum
from pathlib import Path

import streamlit as st

from services.activity import error_bound, grid

from . import charts


def comparison_events(law, cards, bins):
    counts = cards.get("counts") or []
    sample_size = cards.get("n")
    if not (cards.get("history") and cards.get("source_status") == "READY"
            and type(sample_size) is int and sample_size > 0 and counts
            and all(type(k) is int and k >= 0 and type(v) is int and v > 0 for k, v in counts)
            and sum(v for _, v in counts) == sample_size):
        return None
    numerator = sum(k * v for k, v in counts)
    if numerator != cards.get("numerator"):
        return None
    threshold = numerator // sample_size + 1
    lo, masses = grid(law)
    support = law.get("mathematical_support") or {}
    lower = max(support.get("minimum") or 0, int(law.get("condition") in ("T>0", "S>=1")
                and (law.get("units") == "REGULATION_SECONDS" or law.get("condition") == "S>=1")))
    upper = support.get("maximum")
    if threshold <= lower or upper is not None and threshold > upper:
        return None
    bound = max(error_bound(law), abs(1 - fsum(masses)))
    events = {}
    for event_threshold in {threshold, *(b["start"] for b in bins)}:
        boundary = 1 if event_threshold == 0 else event_threshold
        if boundary <= lower or upper is not None and boundary > upper:
            continue
        split = max(boundary - lo, 0)
        model = [fsum(masses[:split]), fsum(masses[split:])]

        if bound > 1e-14 and any(round(max(0, p-bound)*100, 2) !=
                                 round(min(1, p+bound)*100, 2) for p in model):
            model = [None, None]
        below = sum(v for k, v in counts if k < boundary)
        events[str(event_threshold)] = [model[0], below/sample_size, model[1], (sample_size-below)/sample_size]
    return dict(mean=numerator/sample_size, threshold=threshold, events=events)


def plot_data(laws, names, metric, actual, *, positive=False):
    seconds = metric == "time"
    lo, hi = charts.interval_window(laws, 120 if seconds else 2)
    measured = []
    if not seconds:
        for law in laws:
            first = law["displayed_support"][0]
            maximum = max(law["probabilities"])
            measured.extend(i for i,x in enumerate(law["probabilities"],first) if x == maximum)
    if measured:
        lo, hi = min(lo, min(measured)), max(hi, max(measured))
    if seconds:
        maximum = max(law["displayed_support"][1] for law in laws)
        lo = 1 if positive else 0
        hi = min(maximum, ((hi + 59) // 60) * 60)
        if measured:
            hi = max(hi, max(measured))
    elif positive:
        lo = 1
    bins = []
    start = lo
    while start <= hi:
        end = min(hi, ((start - 1) // 60 + 1) * 60) if seconds and start else start
        values = []
        for law in laws:
            first = law["displayed_support"][0]
            pmf = law["probabilities"]

            if start >= first and end < first + len(pmf):
                values.append(fsum(pmf[start-first:end-first+1]))
            else:
                values.append(None)
        label = charts.clock(start) if seconds else str(start)
        if end != start:
            label += "–" + charts.clock(end)
        bins.append({"start": start, "end": end, "label": label, "p": values})
        start = end + 1
    means = [law.get("mean") for law in laws]
    outside = [charts.percent(p) if (p := charts.hidden_known_mass(law, (lo, hi))) > 1e-8 else None for law in laws]
    return {"outside": outside, "means": means, "bins": bins, "metric": metric, "names": list(names), "facts": list(actual)}, (lo, hi)


@st.cache_resource(show_spinner=False)
def _component():
    script = plot_library() + """
const distributionViews = new WeakMap();
export default function render({parentElement, data}) {
  const previous = distributionViews.get(parentElement);
  const signature = data.identity + ":" + JSON.stringify([data.facts,data.activity,data.views,data.meetings]);
  if (previous?.signature === signature && parentElement.contains(previous.root)) return;
  const restore = previous?.root.querySelector('[data-option="line"]:focus');
  const sameMatch=previous && previous.identity===data.identity && data.views;
  const previousScope=sameMatch ? {metric:previous.root.dataset.metric,side:Number(previous.root.dataset.side)} : null;
  const view = createDistribution({...data,previous:previousScope});
  distributionViews.set(parentElement, {...view,signature,identity:data.identity});
  parentElement.replaceChildren(view.root);
  if(restore) view.root.querySelector('.ice-team-switch [aria-pressed="true"]')?.focus({preventScroll:true});
}
"""
    return st.components.v2.component("ice_distribution", js=script)


def plot_library():
    path = Path(__file__).with_suffix(".mjs")
    return path.read_text("utf-8").replace("/* comparison module */", path.with_name("cards.mjs").read_text("utf-8"))


def render_plot(data, key, player_id):
    _component()(key=key, data=data | {"identity": key, "player": player_id}, isolate_styles=False)

def activity_labels(row):
    comparison = row.get("comparison") or {}
    result = dict(mean=comparison.get("mean"))
    if row.get("entity") == "player" and row.get("condition") != "1":
        return result
    if row.get("cards"):
        result["cards"] = row["cards"]
    if comparison.get("history_mean") is not None:
        result.update(history=comparison["history_mean"], threshold=comparison["threshold"],
                      probability=comparison.get("p_above"))
    return result
