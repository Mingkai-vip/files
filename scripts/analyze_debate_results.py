"""
Aggregate and compare batch-run results.

Two modes:

(A) Single-method analysis（从项目根目录运行）:
        python scripts/analyze_debate_results.py --in results/RADAR/RADAR
        python scripts/analyze_debate_results.py --in results/baselines/ZS

    Detailed report (confusion matrix, per-platform, evidence/adaptive
    stats if RADAR, error analysis).

(B) Multi-method comparison:
        python scripts/analyze_debate_results.py --compare \\
            RADAR=results/RADAR/RADAR \\
            ZS=results/baselines/ZS \\
            CoT=results/baselines/CoT \\
            SR=results/baselines/SR

    Side-by-side leaderboard table for the methods you list.

Both modes write a Markdown report to --out (default: report.md).
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
CLASSES = ("REAL", "FAKE")


def confusion_matrix(records):
    """根据记录列表构建 2x2 混淆矩阵。

    参数:
        records: 包含 gold_label 和 verdict 字段的记录列表。

    返回:
        dict: 嵌套字典 {gold_label: {predicted: count}}，键为 "REAL" / "FAKE"。
    """
    # 嵌套字典：cm[gold][predicted] = count
    cm = {g: {p: 0 for p in CLASSES} for g in CLASSES}
    for r in records:
        g, p = r.get("gold_label"), r.get("verdict")
        if g in cm and p in cm[g]:
            cm[g][p] += 1
    return cm


def metrics_for_class(cm, positive_class):
    """计算指定类别的 Precision / Recall / F1。

    参数:
        cm: confusion_matrix() 返回的嵌套字典。
        positive_class: 正类标签（"REAL" 或 "FAKE"）。

    返回:
        dict: 包含 precision, recall, f1, tp, fp, fn 的字典。
    """
    tp = cm[positive_class][positive_class]
    # FP: 其他行（gold != positive_class）被预测为 positive_class 的总数
    fp = sum(cm[g][positive_class] for g in cm if g != positive_class)
    # FN: positive_class 行中被预测为其他类别的总数
    fn = sum(cm[positive_class][p] for p in cm[positive_class] if p != positive_class)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


def overall_accuracy(records):
    """计算整体准确率（正确预测数 / 总样本数）。"""
    n_correct = sum(1 for r in records
                    if r.get("gold_label") == r.get("verdict"))
    return n_correct / len(records) if records else 0.0


def macro_f1(records):
    """计算宏平均 F1（REAL-F1 和 FAKE-F1 的算术平均）。"""
    cm = confusion_matrix(records)
    return (metrics_for_class(cm, "REAL")["f1"]
            + metrics_for_class(cm, "FAKE")["f1"]) / 2


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_records(results_dir: Path):
    """从结果目录加载所有 JSON 结果文件。

    参数:
        results_dir: 包含每条样本结果 JSON 的目录路径。

    返回:
        tuple[list, list]: (有效记录列表, 解析失败的文件列表)。
            每条 bad 记录为 (文件名, 错误信息) 的元组。
    """
    records, bad = [], []
    if not results_dir.exists():
        return records, bad
    for f in sorted(results_dir.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            if d.get("verdict") in {"REAL", "FAKE", "UNCERTAIN"}:
                records.append(d)
            else:
                bad.append((f.name, "no verdict"))
        except Exception as e:
            bad.append((f.name, str(e)))
    return records, bad


# ---------------------------------------------------------------------------
# Mode A: single-method detailed report
# ---------------------------------------------------------------------------
def per_platform(records):
    """按平台（platform 字段）分组计算各平台的样本数、准确率和召回率。"""
    by_p = defaultdict(list)
    for r in records:
        by_p[r.get("platform", "?")].append(r)
    out = {}
    for p, rs in by_p.items():
        cm = confusion_matrix(rs)
        out[p] = {
            "n": len(rs),
            "accuracy": overall_accuracy(rs),
            "fake_recall": metrics_for_class(cm, "FAKE")["recall"],
            "real_recall": metrics_for_class(cm, "REAL")["recall"],
        }
    return out


def evidence_stats(records):
    """Only meaningful for RADAR records (have evidence_data)."""
    src = Counter()
    n_with = 0
    n_wiki_per = 0
    n_tav_per = 0
    for r in records:
        ed = r.get("evidence_data")
        if not ed:
            continue
        ev = ed.get("evidence", {})
        if not ev:
            continue
        n_with += 1
        for v in ev.values():
            src[v.get("source", "unknown")] += 1
        n_wiki_per += sum(1 for v in ev.values() if v.get("source") == "wikipedia")
        n_tav_per += sum(1 for v in ev.values() if v.get("source") == "tavily")
    return {
        "n_samples_with_evidence": n_with,
        "source_totals": dict(src),
        "avg_wiki_per_sample": n_wiki_per / max(1, n_with),
        "avg_tavily_per_sample": n_tav_per / max(1, n_with),
    }


def adaptive_stats(records):
    """Only meaningful for RADAR records."""
    n_enabled = 0
    actions = Counter()
    n_hits = []
    for r in records:
        ar = r.get("adaptive_retrieval") or {}
        if ar.get("enabled"):
            n_enabled += 1
        for entry in ar.get("log", []):
            actions[entry.get("action", "?")] += 1
            if entry.get("action") == "rewrite_hit":
                n_hits.append(entry.get("n_hits", 0))
    return {
        "n_samples_enabled": n_enabled,
        "action_counts": dict(actions),
        "avg_hits_per_rewrite_hit":
            (sum(n_hits) / len(n_hits)) if n_hits else 0.0,
    }


def errors(records, k=10):
    """返回前 k 条预测错误的记录（用于错误分析）。"""
    return [r for r in records if r.get("gold_label") != r.get("verdict")][:k]


def render_single(records, bad, out_path: Path, label: str):
    """生成单方法详细分析报告（Mode A）。

    报告包含：混淆矩阵、逐类别指标、按平台统计、
    证据系统使用情况（仅 RADAR）、Top-10 错误分类案例。

    参数:
        records: 有效记录列表。
        bad: 解析失败的文件列表。
        out_path: 输出 Markdown 文件路径。
        label: 报告标题标签（通常为目录名）。

    返回:
        str: 生成的 Markdown 报告内容。
    """
    n = len(records)
    cm = confusion_matrix(records)
    real_m = metrics_for_class(cm, "REAL")
    fake_m = metrics_for_class(cm, "FAKE")
    macro = (real_m["f1"] + fake_m["f1"]) / 2

    md = []
    md.append(f"# Report: **{label}**\n")
    md.append(f"- Samples: **{n}**" + (f" (skipped {len(bad)})" if bad else ""))
    md.append(f"- Accuracy: **{overall_accuracy(records)*100:.2f}%**")
    md.append(f"- Macro-F1: **{macro*100:.2f}%**\n")

    md.append("## Confusion Matrix\n")
    md.append("| gold \\ pred | REAL | FAKE |")
    md.append("|---|---|---|")
    md.append(f"| **REAL** | {cm['REAL']['REAL']} | {cm['REAL']['FAKE']} |")
    md.append(f"| **FAKE** | {cm['FAKE']['REAL']} | {cm['FAKE']['FAKE']} |\n")

    md.append("## Per-class Metrics\n")
    md.append("| Class | Precision | Recall | F1 | Support |")
    md.append("|---|---|---|---|---|")
    md.append(f"| REAL | {real_m['precision']*100:.2f}% | {real_m['recall']*100:.2f}% "
              f"| {real_m['f1']*100:.2f}% | {real_m['tp']+real_m['fn']} |")
    md.append(f"| FAKE | {fake_m['precision']*100:.2f}% | {fake_m['recall']*100:.2f}% "
              f"| {fake_m['f1']*100:.2f}% | {fake_m['tp']+fake_m['fn']} |\n")

    plats = per_platform(records)
    md.append("## Per-Platform\n")
    md.append("| Platform | n | Accuracy | FAKE recall | REAL recall |")
    md.append("|---|---|---|---|---|")
    for p, s in sorted(plats.items(), key=lambda x: -x[1]["n"]):
        md.append(f"| {p} | {s['n']} | {s['accuracy']*100:.1f}% "
                  f"| {s['fake_recall']*100:.1f}% | {s['real_recall']*100:.1f}% |")
    md.append("")

    # RADAR-specific sections (only if evidence_data is present).
    has_evidence = any(r.get("evidence_data") for r in records)
    if has_evidence:
        ev = evidence_stats(records)
        ad = adaptive_stats(records)
        md.append("## Evidence System Usage\n")
        md.append(f"- Samples with evidence: **{ev['n_samples_with_evidence']} / {n}**")
        md.append(f"- Source totals: {ev['source_totals']}")
        md.append(f"- Avg Wikipedia / sample: {ev['avg_wiki_per_sample']:.2f}")
        md.append(f"- Avg Tavily / sample: {ev['avg_tavily_per_sample']:.2f}\n")
        md.append("## Adaptive Retrieval\n")
        md.append(f"- Samples with adaptive retrieval: **{ad['n_samples_enabled']} / {n}**")
        md.append(f"- Action counts: {ad['action_counts']}")
        md.append(f"- Avg new hits per rewrite_hit: {ad['avg_hits_per_rewrite_hit']:.2f}\n")

    md.append("## Top-10 Misclassifications\n")
    md.append("| ID | Gold | Pred | News text |")
    md.append("|---|---|---|---|")
    for r in errors(records, 10):
        text = (r.get("news_text") or "").replace("|", "/").replace("\n", " ")[:60]
        md.append(f"| {r.get('id','')} | {r.get('gold_label','')} "
                  f"| {r.get('verdict','')} | {text} |")
    md.append("")

    out_path.write_text("\n".join(md), encoding="utf-8")
    return "\n".join(md)


# ---------------------------------------------------------------------------
# Mode B: comparison across methods
# ---------------------------------------------------------------------------
def render_compare(method_records: dict, out_path: Path):
    """生成多方法对比报告（Mode B）。

    报告包含：排行榜（按 Macro-F1 排序）、方法间一致性矩阵、
    RADAR 与所有基线方法的分歧案例分析。

    参数:
        method_records: {方法标签: 记录列表} 的字典。
        out_path: 输出 Markdown 文件路径。

    返回:
        str: 生成的 Markdown 报告内容。
    """
    md = []
    md.append("# Method Comparison Leaderboard\n")

    # Take the intersection of sample IDs across methods so the comparison
    # is on the same underlying data. (Gracefully handle subsets.)
    id_sets = [set(r["id"] for r in recs) for recs in method_records.values()]
    common_ids = set.intersection(*id_sets) if id_sets else set()
    md.append(f"- Methods compared: {list(method_records.keys())}")
    md.append(f"- Common sample IDs across all methods: **{len(common_ids)}**\n")

    # Filter each method's records down to common_ids (so comparisons are fair).
    aligned = {
        label: [r for r in recs if r["id"] in common_ids]
        for label, recs in method_records.items()
    }

    md.append("## Leaderboard\n")
    md.append("| Method | Acc | Macro-F1 | FAKE-F1 | REAL-F1 | "
              "FAKE-Recall | REAL-Recall |")
    md.append("|---|---|---|---|---|---|---|")
    rows = []
    for label, recs in aligned.items():
        cm = confusion_matrix(recs)
        rm = metrics_for_class(cm, "REAL")
        fm = metrics_for_class(cm, "FAKE")
        rows.append({
            "label": label,
            "acc": overall_accuracy(recs),
            "macro_f1": (rm["f1"] + fm["f1"]) / 2,
            "fake_f1": fm["f1"], "real_f1": rm["f1"],
            "fake_recall": fm["recall"], "real_recall": rm["recall"],
        })
    # Sort by Macro-F1 descending.
    rows.sort(key=lambda x: -x["macro_f1"])
    for r in rows:
        md.append(f"| {r['label']} | {r['acc']*100:.2f}% "
                  f"| **{r['macro_f1']*100:.2f}%** "
                  f"| {r['fake_f1']*100:.2f}% | {r['real_f1']*100:.2f}% "
                  f"| {r['fake_recall']*100:.2f}% | {r['real_recall']*100:.2f}% |")
    md.append("")

    # Per-sample agreement matrix: how often do methods agree on a verdict?
    md.append("## Inter-Method Agreement\n")
    md.append("Fraction of common samples where each pair of methods agree:\n")
    labels = list(aligned.keys())
    md.append("| | " + " | ".join(labels) + " |")
    md.append("|" + "|".join(["---"] * (len(labels) + 1)) + "|")
    sample_verdicts = {l: {r["id"]: r["verdict"] for r in aligned[l]} for l in labels}
    for li in labels:
        row = [f"**{li}**"]
        for lj in labels:
            agree = sum(1 for sid in common_ids
                        if sample_verdicts[li][sid] == sample_verdicts[lj][sid])
            row.append(f"{agree/max(1,len(common_ids))*100:.1f}%")
        md.append("| " + " | ".join(row) + " |")
    md.append("")

    # Cases where RADAR differs from at least one baseline (interesting).
    if "RADAR" in aligned and len(aligned) > 1:
        baselines = [l for l in labels if l != "RADAR"]
        md.append("## Where RADAR Disagrees with All Baselines\n")
        md.append("(Cases where RADAR's verdict differs from every baseline -- "
                  "useful for qualitative inspection.)\n")
        radar_v = sample_verdicts["RADAR"]
        diff_cases = []
        for sid in sorted(common_ids):
            if all(radar_v[sid] != sample_verdicts[b][sid] for b in baselines):
                # Find this id's news text from the RADAR record.
                rec = next(r for r in aligned["RADAR"] if r["id"] == sid)
                diff_cases.append({
                    "id": sid,
                    "gold": rec.get("gold_label"),
                    "radar": radar_v[sid],
                    "baselines": {b: sample_verdicts[b][sid] for b in baselines},
                    "text": rec.get("news_text", "")[:60],
                })
        md.append(f"- Total disagreements: **{len(diff_cases)}**\n")
        if diff_cases:
            md.append("| ID | Gold | RADAR | " + " | ".join(baselines) + " | News |")
            md.append("|" + "|".join(["---"] * (4 + len(baselines))) + "|")
            for d in diff_cases[:20]:
                md.append(f"| {d['id']} | {d['gold']} | {d['radar']} | "
                          + " | ".join(d["baselines"][b] for b in baselines)
                          + f" | {d['text'].replace('|','/')} |")
            md.append("")

    out_path.write_text("\n".join(md), encoding="utf-8")
    return "\n".join(md)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main():
    """命令行入口：解析参数，加载结果，生成分析报告。"""
    ap = argparse.ArgumentParser(description="Analyze RADAR / baseline results.")
    ap.add_argument("--in", dest="inp", default=None,
                    help="Single results dir (mode A).")
    ap.add_argument("--compare", nargs="+", default=None,
                    help="Multi-method compare. Format: LABEL=PATH ... "
                         "(mode B). Example: RADAR=results/RADAR/RADAR ZS=results/baselines/ZS")
    ap.add_argument("--out", default="report.md", help="Output Markdown path.")
    args = ap.parse_args()

    if args.compare:
        print("[Step 1/3] Loading results...")
        method_records = {}
        for spec in args.compare:
            if "=" not in spec:
                raise SystemExit(f"[ERROR] Bad --compare entry: {spec!r}. "
                                 f"Expected LABEL=PATH.")
            label, path = spec.split("=", 1)
            recs, _ = load_records(Path(path))
            if not recs:
                print(f"[WARN]  No records for {label} at {path}")
            method_records[label] = recs
        if not method_records:
            raise SystemExit("[ERROR] No valid methods to compare.")
        print("[Step 2/3] Computing metrics...")
        md = render_compare(method_records, Path(args.out))
        print(md)
        print(f"\n[Step 3/3] Comparison report saved to: {args.out}")
        return

    if not args.inp:
        raise SystemExit("[ERROR] Provide either --in <dir> or --compare LABEL=PATH ...")

    print("[Step 1/3] Loading results...")
    results_dir = Path(args.inp)
    if not results_dir.exists():
        raise SystemExit(f"[ERROR] Results dir not found: {results_dir}")
    records, bad = load_records(results_dir)
    if not records:
        raise SystemExit("[ERROR] No valid result files found.")
    label = results_dir.name or str(results_dir)
    print("[Step 2/3] Computing metrics...")
    md = render_single(records, bad, Path(args.out), label)
    print(md)
    print(f"\n[Step 3/3] Report saved to: {args.out}")


if __name__ == "__main__":
    main()
