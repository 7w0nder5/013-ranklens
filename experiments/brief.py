"""Generate an aggregate-only, offline summary from a pinned archival experiment."""

import argparse
import hashlib
import json
from html import escape
from pathlib import Path

from ranklens.output import publish

from .relations import check


def render(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    check(
        data["semantics"] == "archived_relation" and not data["original_release_authorized"],
        "scope changed",
    )
    sets = data["datasets"]
    sci, nf = sets["scifact"], sets["nfcorpus"]
    check((sci["review_pool_pairs"], nf["review_pool_pairs"]) == (3798, 3172), "pool changed")
    check(
        data["policy"]
        == {
            "k": 10,
            "margin": 0.02,
            "min_queries": 30,
            "max_lost_rate": 0.05,
            "require_judged": True,
        },
        "policy changed",
    )
    rows = []
    stress = []
    for name, values in (("SciFact", sci), ("NFCorpus", nf)):
        for system in ("Window", "WidePool"):
            report = values["comparisons"][system]
            check(report["original_gate"]["status"] == "inconclusive", "original status changed")
            check(report["summary"]["unjudged"] == 0, "missing measurements")
            groups = list(report["slices"].values())
            status = report["gate"]["status"]
            label = {"pass": "达标", "inconclusive": "证据不足", "fail": "超限"}[status]
            rows.append(f"""<tr><th>{name}<small>{system}</small></th>
            <td>{report["summary"]["delta"]["ndcg"]:+.5f}</td>
            <td>{min(g["ci"][0] for g in groups):+.5f}</td>
            <td>{max(g["lost_upper"] for g in groups):.2%}</td>
            <td class="{status}">{label}</td></tr>""")
            if name == "NFCorpus":
                for key, title in (
                    ("dispute_sensitivity", "仅来源冲突"),
                    ("open_link_stress", "再计入缺页"),
                ):
                    e = report[key]["overall"]
                    label = "达标" if e["within_budgets"] else "无法保证"
                    stress.append(f"""<tr><th>{system}<small>{title}</small></th>
                    <td>{e["variable_edges"]:,}</td><td>{e["worst_lower"]:+.5f}</td>
                    <td>{e["highest_upper"]:.2%}</td><td>{label}</td></tr>""")
    return (
        TEMPLATE.replace("@@rows@@", "".join(rows))
        .replace("@@stress@@", "".join(stress))
        .replace("@@hash@@", escape(hashlib.sha256(raw).hexdigest()))
    )


TEMPLATE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';base-uri 'none'">
<title>RankLens · 013 归档关系复现</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f2;color:#132f38;font:16px/1.7 system-ui,sans-serif}
main{width:min(940px,94%);margin:3vw auto}header{background:#102e39;color:white;padding:clamp(18px,4vw,42px);border-radius:18px}
b{color:#84e6ca;letter-spacing:.13em;font:600 14px monospace}h1{font-size:clamp(24px,4vw,39px);line-height:1.28}
header p{color:#d9e4e8;margin:0}section{background:white;border:1px solid #d9e2e2;padding:clamp(14px,3vw,32px);border-radius:16px;margin:18px 0}
h2{font-size:21px;margin:0 0 12px}p{margin:10px 0}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:10px;text-align:right;border-bottom:1px solid #dee8e7}th:first-child{text-align:left}
small{display:block;color:#496573;font-weight:400}div{overflow:auto}thead{font-size:14px;background:#edf4f4}
.pass{color:#006549;font-weight:bold}.inconclusive,.fail{color:#984508;font-weight:bold}summary{cursor:pointer;font-weight:bold}
code{overflow-wrap:anywhere}footer{color:#496573;font-size:13px;margin:18px 4px}
</style><main><header><b>RANKLENS / 013 &nbsp; · &nbsp; 1.2</b>
<h1>6,970 对已核验归档关系<br>原始全标注门禁仍未通过</h1>
<p>SciFact 3,798 对，NFCorpus 3,172 对。图中不存在引用或链接，无法据此判定文档不相关。本页只评估冻结归档内的关系，不提供人工复核结论。</p></header>
<section><h2>01　固定归档内的检索表现</h2>
<p>对照为 BM25。关系 nDCG@10 的差值区间下界须达到 −0.02，命中丢失率上界不得超过 5%。各组至少 30 条查询。两项界限都采用 95% 置信水平。</p>
<div tabindex="0"><table><thead><tr><th>数据集与排序</th><th>整体差值</th><th>最低分组下界</th><th>最高丢失上界</th><th>归档检查</th></tr></thead>
<tbody>@@rows@@</tbody></table></div>
<p>Window 只调整 BM25 前十内部顺序，无法找回前十之外的文档。WidePool 在 SciFact 未见组丢失 2 / 104 条原命中，未达到统计要求。</p></section>
<section><h2>02　NFCorpus 压力测试</h2><p>先让 543 对冲突分别取官方边缘等级或归档一跳关系，再允许 35 个缺失网址关联的 33 条查询出现任意新增间接链接。下表列出各项分别能达到的最不利值。</p>
<div tabindex="0"><table><thead><tr><th>排序与范围</th><th>可变关系</th><th>区间下界</th><th>丢失上界</th><th>统计预算</th></tr></thead>
<tbody>@@stress@@</tbody></table></div></section>
<section><details><summary>03　查看复现范围与校验值</summary>
<p>原始 300 × 5,183 与 323 × 3,633 个关系分别以正反索引复算。SciFact 五折数据来自同一来源。NFCorpus 只测冻结归档，网页缺失的压力测试不推断真实网页内容。</p>
<p>全部 6,970 对仍保留在原复核队列中。表内达标不授权原始数据放行。</p>
<p>census.json SHA-256<br><code>@@hash@@</code></p></details></section>
<footer>RankLens　·　离线汇总　·　不含单条查询、原文或人工评审记录</footer></main></html>"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    publish(args.output, render(args.manifest))
