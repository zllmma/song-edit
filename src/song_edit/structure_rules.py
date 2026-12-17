"""方案 E 共用的乐句划分与融合规则，时间单位为原曲秒。"""

import re
from collections import Counter
from difflib import SequenceMatcher

import numpy as np


def partition(lines, pitch, dur, hop=512 / 44100):
    if not len(pitch) or not np.isfinite(pitch).any():
        return []
    lines = [s for s in lines if 0 <= s["start"] < s["end"] <= dur + 0.1]
    if not lines:
        return []
    islands = []
    for s in lines:
        if not islands or s["start"] - islands[-1][-1]["end"] >= 8:
            islands.append([])
        islands[-1].append(s)
    candidates = []
    for island, ss in enumerate(islands):
        for i, a in enumerate(ss):
            for j in range(i + 1, len(ss) + 1):
                t = a["start"]
                u = ss[j - 1]["end"]
                if u - t > 42:
                    break
                if u - t < 11 and (i or j != len(ss)):
                    continue
                words = "".join(str(s.get("text") or "") for s in ss[i:j])
                grid = np.linspace(t, u, 96, endpoint=False)
                indexes = np.rint(
                    (grid[:, None] + np.linspace(0, 0.095, 9)) / hop
                ).astype(int)
                samples = pitch[np.clip(indexes, 0, len(pitch) - 1)]
                p = np.nansum(samples, axis=1) / np.maximum(
                    1, np.sum(np.isfinite(samples), axis=1)
                )
                candidates.append(
                    {
                        "island": island,
                        "i": i,
                        "j": j,
                        "t": t,
                        "u": u,
                        "length": u - t,
                        "p": p,
                        "words": re.sub(r"\W", "", words),
                        "repeat": 0.0,
                        "partner": None,
                    }
                )
    # Match non-overlapping phrases. A small lag absorbs differences in pickups.
    for n, x in enumerate(candidates):
        for y in candidates[n + 1 :]:
            if x["u"] > y["t"] + 0.01 or abs(np.log(y["length"] / x["length"])) > 0.105:
                continue
            a, b = x["p"], y["p"]
            melody = 0.0
            for shift in range(-2, 3):
                a1 = a[max(0, shift) : len(a) + min(0, shift)]
                b1 = b[max(0, -shift) : len(b) - max(0, shift)]
                mask = (a1 > 0) & (b1 > 0)
                if mask.sum() < 24:
                    continue
                match = np.exp(-abs(a1[mask] - b1[mask]) / 1.75).sum()
                melody = max(melody, match / np.maximum(1, np.sum((a1 > 0) | (b1 > 0))))
            text = SequenceMatcher(None, x["words"], y["words"], autojunk=False).ratio()
            score = 0.8 * melody + 0.2 * text
            for a, b in ((x, y), (y, x)):
                if score > a["repeat"]:
                    a.update(repeat=score, partner=b["t"])
    chosen = []
    for island, ss in enumerate(islands):
        paths = {0: (0, [])}
        for x in candidates:
            if x["island"] != island or x["i"] not in paths:
                continue
            i, j = x["i"], x["j"]
            gap = ss[i]["start"] - ss[i - 1]["end"] if i else 0
            length = x["length"]
            score, path = paths[i]
            # Broad phrase length prior, reward repeated material and breath breaks.
            score += (
                length * x["repeat"]
                + 1.5 * min(gap, 2)
                - 0.028 * (length - 26) ** 2
                - 1
            )
            if j not in paths or score > paths[j][0]:
                paths[j] = (score, path + [x])
        if len(ss) not in paths:
            return []
        chosen.extend(paths[len(ss)][1])
    center = float(np.nanmedian(pitch))
    rows = []

    def add(t, label, **details):
        rows.append(dict(start=round(float(t), 3), label=label, **details))

    if chosen[0]["t"] >= 6:
        add(0, "intro")
    for i, x in enumerate(chosen):
        if i and x["island"] != chosen[i - 1]["island"]:
            add(chosen[i - 1]["u"], "inst")
        p = x["p"][x["p"] > 0]
        med = float(np.median(p)) if len(p) else center
        label = "chorus" if med > center else "verse"
        if i == len(chosen) - 1 and x["length"] < 19 and x["repeat"] < 0.34:
            label = "outro"
        add(
            x["t"] if i or rows else 0,
            label,
            median=round(med, 2),
            similarity=round(float(x["repeat"]), 3),
            partner=x["partner"],
        )
    if dur - chosen[-1]["u"] >= 6:
        add(chosen[-1]["u"], "outro")
    return rows


def dominant(rows, t, end, duration):
    weights = Counter()
    for i, r in enumerate(rows):
        stop = rows[i + 1]["start"] if i + 1 < len(rows) else duration
        overlap = min(stop, end) - max(t, r["start"])
        if overlap > 0:
            weights[r["label"]] += overlap
    return weights.most_common(1)[0][0]


def audio_only(a, duration):
    """Collapse adjacent half phrases, keeping long same-label runs navigable."""
    out = []
    for i, r in enumerate(a):
        t = r["start"]
        end = a[i + 1]["start"] if i + 1 < len(a) else duration
        if out and r["label"] == out[-1]["label"] and end - out[-1]["start"] <= 40:
            continue
        if out and r["label"] == "silence" and duration - t < 5:
            continue
        out.append(
            {
                "start": t,
                "label": r["label"],
                "source": "仅 A，缺少同步人声分析",
                "confidence": "低",
                "reason": "保留候选切点，段落功能需试听确认",
            }
        )
    return out


def light(a, b, duration):
    if not b:
        return audio_only(a, duration)

    def near_a(t):
        return any(abs(t - r["start"]) <= 3 for r in a[1:])

    def gap(r):
        return "median" not in r

    # A repeat must refer to a real phrase onset. Do not substitute model times.
    repeats = [
        round(r["partner"], 3)
        for r in b
        if r.get("partner") is not None and r["similarity"] >= 0.36
    ]
    choices = {0: "起点"}
    for i, r in enumerate(b[1:], 1):
        t = r["start"]
        if gap(r) or gap(b[i - 1]):
            choices[t] = "人声空档"
        elif near_a(t):
            choices[t] = "A + B"
        elif r.get("similarity", 0) >= 0.45:
            choices[t] = "B 重复乐句"
    for t in repeats:
        if duration - t >= 6 and near_a(t) and min(abs(t - u) for u in choices) >= 6:
            choices[t] = "A + 重复乐句"

    # A cannot force a cut inside a lyric. Use duration votes, not one midpoint.
    starts = sorted(choices)
    out = []
    for t, end in zip(starts, starts[1:] + [duration]):
        y = dominant(a, t, end, duration)
        z = dominant(b, t, end, duration)
        br = next(r for r in reversed(b) if r["start"] <= t)
        partner = br.get("partner")
        matched = partner is not None and any(
            abs(p["start"] - partner) <= 1.5 and p["label"] == z and p is not br
            for p in b
        )
        if gap(br):
            label, reason = z, "根据人声空档推测"
        elif y == z:
            label, reason = z, "段内时长投票一致"
        elif y in ("silence", "intro", "inst", "unknown", "break", "solo"):
            label, reason = z, "有唱句，采用 B"
        elif matched and br["similarity"] >= 0.36:
            label, reason = z, "B 的同类重复段支持该标签"
        else:
            label, reason = y, "采用 A 的段内主要标签"

        repeat = (
            choices[t] in ("A + 重复乐句", "B 重复乐句")
            or any(abs(t - u) <= 1.5 for u in repeats)
            or (matched and br["similarity"] >= 0.36)
        )
        if (
            out
            and label == out[-1]["label"]
            and not repeat
            and choices[t] != "人声空档"
            and end - out[-1]["start"] <= 42
        ):
            out[-1]["merged"].append(t)
            if y != z:
                out[-1]["confidence"] = "低"
                out[-1]["reason"] += f"；合并处 {t:g} 秒有分歧"
            continue
        level = "低" if y != z else "中" if gap(br) or (t and not near_a(t)) else "高"
        cue = min(
            (r["start"] for r in a[1:] if abs(t - r["start"]) <= 3),
            key=lambda u: abs(u - t),
            default=None,
        )
        out.append(
            {
                "start": t,
                "label": label,
                "source": choices[t],
                "labels": [y, z],
                "cue": cue,
                "confidence": level,
                "reason": reason,
                "merged": [],
            }
        )
    return out
