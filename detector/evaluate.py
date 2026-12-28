"""Set thresholds on validation data, then report error rates on the test data."""
import json
from pathlib import Path

import numpy as np

from detector.data import ESSAYS, THRESHOLD_DOMAIN, UNSEEN_DOMAIN, UNSEEN_MODELS
from detector.model import label

MAX_FALSE = 0.01   # human texts called Likely AI
MAX_MISSED = 0.01  # AI texts called Likely human


def threshold(scores, rate):
    """Lowest t where at most `rate` of the scores are >= t."""
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    return float(np.nextafter(s[int(rate * len(s))], np.inf))


def thresholds(val):
    human, ai = val[(val.label == 0) & (val.attack == "none")], val[(val.label == 1) & (val.attack == "none")]
    # The strictest group sets it, so non-native writers and new kinds of writing do not pay for the average.
    groups = human.groupby([human.writer, human.domain == THRESHOLD_DOMAIN])
    t_ai = max(threshold(g.score, MAX_FALSE) for _, g in groups)
    return t_ai, -threshold(-ai.score, MAX_MISSED)


def interval(k, n, z=1.96):
    """Wilson 95% range for k out of n."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(mid - half, 0)), float(min(mid + half, 1))


def rates(name, df):
    n = len(df)
    if n == 0:
        return {"group": name, "n": 0}
    k = int((df.verdict == "Likely AI").sum())
    low, high = interval(k, n)
    return {"group": name, "n": n, "likely_ai": k / n, "low": low, "high": high,
            "likely_human": float((df.verdict == "Likely human").mean())}


def evaluate(test, t_ai, t_human):
    test = test.assign(verdict=[label(s, t_ai, t_human) for s in test.score])
    plain, essays = test[test.attack == "none"], test.domain == ESSAYS
    human, ai = plain[plain.label == 0], plain[plain.label == 1]
    unseen_model, unseen_domain = ai.model.isin(UNSEEN_MODELS), ai.domain == UNSEEN_DOMAIN
    familiar = ai[~unseen_model & ~unseen_domain]
    attacked = test[(test.attack != "none") & (test.domain != UNSEEN_DOMAIN) & ~test.model.isin(UNSEEN_MODELS)]
    m = {
        "human": [rates("All human texts", human),
                  rates("Target users (student essays)", human[human.domain == ESSAYS]),
                  rates("Non-native writers", human[human.writer == "non-native"]),
                  rates("RAID, familiar domains", human[~human.domain.isin([ESSAYS, UNSEEN_DOMAIN])]),
                  rates(f"RAID, unseen domain ({UNSEEN_DOMAIN})", human[human.domain == UNSEEN_DOMAIN])],
        "ai": [rates("Familiar models", familiar),
               rates("Unseen models (" + ", ".join(UNSEEN_MODELS) + ")", ai[unseen_model & ~unseen_domain]),
               rates(f"Unseen domain ({UNSEEN_DOMAIN})", ai[unseen_domain & ~unseen_model]),
               rates("Current models (student essays)", ai[ai.domain == ESSAYS])]
              + [rates(f"- {name}", g) for name, g in ai[~unseen_domain].groupby("model")],
        "attack_ai": [rates(a, g) for a, g in attacked[attacked.label == 1].groupby("attack")],
        "attack_human": [rates(a, g) for a, g in attacked[attacked.label == 0].groupby("attack")],
    }
    every, target, caught = m["human"][0], m["human"][1], m["ai"][0]
    m["targets"] = {
        "At most 1% of 1,000+ unseen human texts wrongly flagged, 300+ from target users":
            every["n"] >= 1000 and target["n"] >= 300 and every["likely_ai"] <= 0.01,
        "At least 80% of AI text from familiar models caught": caught["n"] > 0 and caught["likely_ai"] >= 0.80,
    }
    return m


def table(rows, first, second):
    lines = [f"| Group | Texts | {first} | 95% range | {second} |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['group']} | 0 | not measured | | |" if r["n"] == 0 else
                     f"| {r['group']} | {r['n']:,} | {r['likely_ai']:.1%} | {r['low']:.1%} to {r['high']:.1%} "
                     f"| {r['likely_human']:.1%} |")
    return "\n".join(lines)


def report(m):
    wrong = ("Wrongly called Likely AI", "Called Likely human")
    caught = ("Caught (Likely AI)", "Missed (Likely human)")
    return "\n\n".join([
        f"# Detector test report: {m['model']}",
        "\n".join(f"- **{'PASS' if ok else 'MISSED'}**: {t}" for t, ok in m["targets"].items()),
        "The rest of each row is Can't tell. All numbers are from test texts the model never trained on.",
        "## False accusations (human texts)", table(m["human"], *wrong),
        "## AI text caught", table(m["ai"], *caught),
        "## AI text caught, by attack", table(m["attack_ai"], *caught),
        "## False accusations, by attack on human text", table(m["attack_human"], *wrong),
    ]) + "\n"


def best(folder):
    """Pick on validation data. Picking on the test data would make the test numbers too good."""
    runs = {p.parent: json.loads(p.read_text()) for p in Path(folder).glob("*/metrics.json")}
    return max(runs, key=lambda d: runs[d]["val_caught"])
