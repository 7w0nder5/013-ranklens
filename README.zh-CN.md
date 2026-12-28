# RankLens · 检索质量实验室

换了向量模型、分块方式或重排器，哪些原本能找到答案的问题现在一条相关文档都找不到了？RankLens 会列出这些查询，计算每个分组的风险，并在证据不足时阻止自动放行。

[English](README.md) · [实验记录](docs/results.md) · [输入格式](docs/contract.md) · [下载](https://github.com/7w0nder5/013-ranklens/releases/latest)

![离线检索评估报告](docs/dashboard.png)

## 只展示前几条时，结论会变吗？

`python -m ranklens curve examples/demo.json keyword hybrid -k 10` 输出深度 1 到 10 的 JSON 数组。示例中只看第一条时新增命中 5 条、丢失 4 条。展示前两条时变为新增 2 条、丢失 3 条。每个查询只需找到两套排序中首个已知相关文档的位置。输出仅含深度和计数，未标注文档不计为已知命中。按实际展示深度运行下方的 `compare`，查看受影响的查询和不确定性。

加上 [`--bounds`](docs/method.md#how-many-lost-hits-survive-every-completion) 可以核对补标后的上下界。示例展示前两条时，补标后丢失命中数可能在 0 到 3 之间，新增命中至少 1 条。同一查询下两套排序中的相同文档共用一个标签。各深度和方向分别取界，不能把它们拼成同一份标注结果。

## 先找出哪些问题退步了

仓库示例的两套系统各命中 10 条查询，逐条对照才能看到差别。用 Python 3.11 或更高版本在仓库根目录运行以下命令，输出路径需为空。

~~~sh
python -m ranklens compare examples/demo.json keyword hybrid --hit-changes changes.json --html demo.html
~~~

打开 changes.json。CS-04 和 OPS-03 丢失命中，OPS-04 和 SDK-03 新增命中。在网页报告里搜索 OPS-03，展开后可以看到，原先的两份相关文档都掉出了前十，新返回的三份文档还没有标注。先复核它们，再判断这次变化对用户的影响。

这份清单只列出命中状态改变的查询，保留查询 ID、分组和两组排名中未判定的文档总数（去重），省去查询正文和文档列表。ID 和分组仍可能含有敏感信息。未判定文档不算已知命中。

[演示输入](examples/demo.json) · [逐条比较](ranklens/analysis.py) · [档案复核](docs/census.md) · [关系测试](tests/test_relations.py)

当前源码生成的网页可勾选「仅看新增命中」定位 OPS-04 和 SDK-03。两项都勾选可以一起复查四条变化。「导出全部命中变化」与 `--hit-changes` 一致，始终覆盖整份比较，不受当前搜索词、分组或页码影响。页面顶部的 JSON 按钮仍导出完整报告。

## 1.2 版归档关系复现实验

**两个原始数据集的严格全标注门禁仍未通过。** 6,970 对都已核验归档关系，原双人评审队列保持未填写。未被引用或未发现链接，不能据此认定文档不相关。

逐对复算 2,728,359 个归档关系，保留 NFCorpus 全部 543 对来源冲突。沿用原排名、前十深度、阈值和分组，`Window` 在两个数据集的归档关系实验均达标。`WidePool` 在 SciFact 未见组的命中丢失率上界为 5.93%，高于 5% 限制。对 NFCorpus 的 35 个缺失页面进行压力测试时，`WidePool` 也无法保证达标。

[实验设计与复现步骤](docs/census.md) · [下载汇总与校验值](docs/census-v1.2.json)

## 1.1 版证据复核

新增 275 条与原始训练集、开发集文本不重复的 SciFact 查询。固定权重、阈值、分组和置信水平后，原版 WidePool 在未见文档组的命中丢失率上界如下。

| 样本 | 命中丢失 | 单侧 95% 上界 | 常规检查 |
| --- | --- | --- | --- |
| 原 300 条 | 2 / 104 | 5.93% | 证据不足 |
| 新 275 条 | 2 / 95 | 6.48% | 证据不足 |
| 合并 575 条 | 4 / 199 | 4.54% | 通过 |

合并分析仅提供补充证据。新策略 `Window` 只在原前十内部重排，保留所有原命中，也无法引入前十以外的新文档。该策略在两组分别通过常规检查。全标注模式仍阻止自动放行。

NFCorpus 的 47 对边缘记录中，31 对经原始链接交叉核实后可按官方三级量表补为 0，另外 16 对有冲突，继续待审。SciFact 原样本仍有 3,798 对未判定，NFCorpus 还有 3,172 对。已提供本地离线盲审页面生成器与 `consensus` 双人复核命令。只有完整、无冲突、指纹一致的两份文件才能通过该命令导入。

[查看复现流程和风险边界](docs/evidence.md) · [下载汇总指标](docs/evidence-v1.1.json)

## 先看一遍

从发布页下载 `demo.html` 后双击打开，勾选「仅看命中丢失」。示例中整体命中率没有变化，但有两条原本能搜到的问题失去了全部命中，同时另两条获得了命中。点击任一查询查看变更前后的文档 ID 与相关性等级。浅色的「未判定」表示仍需人工判断。

也可以在项目根目录用 Python 3.11 或更高版本运行。核心程序只用标准库，可离线使用。

```sh
python -m ranklens compare examples/demo.json keyword hybrid --html demo.html --json report.json
```

输出需要新文件名，父目录必须存在且支持硬链接。

大报告每批写入 32 条查询。一次生成多份报告时，程序先写完所有临时文件，再逐份发布。发布过程中遇到路径冲突或进程退出，可能只生成一部分报告。创建链接失败时，错误信息会列出已发布的路径。为避免误删其他进程替换后的文件，程序保留这些路径。请核对结果后换用新文件名重试。

报告包含输入中的查询文本、排名和标注，转发前请检查数据授权。演示文件均为合成数据。

## 接入知识库、搜索引擎或 RAG 系统

1. 固定一组真实、独立的查询，为相关文档标注等级。按部门、语言、业务线等预先分组。两套系统使用相同的文档标识。分块变更时先统一到可比较的文档粒度，去重后再评估。
2. 按 [demo.json](examples/demo.json) 导出各系统排序结果。每条查询都要保留。已知没有返回结果填写空数组，日志丢失时应停止评估。已有 TREC 文件可用 `trec` 子命令导入。
3. 保存可信对照文件，在查看结果之前确定阈值。下例仅示范配置。

```sh
python -m ranklens compare current.json old new --reference frozen.json -k 10 --margin 0.02 --max-lost-rate 0.05 --min-queries 50 --require-judged --html check.html
```

- `--reference` 核对查询集合、逐条文本、分组、标注、基线完整排序、研究名称和证据类型。
- `--margin` 开启门禁。这里要求平均 nDCG 降幅不超过 0.02，且配对区间下界也达到要求。
- `--max-lost-rate` 限制「旧系统命中、新系统无命中」的查询占全部查询的比例。这里要求单侧 95% 上界不超过 5%。
- `--require-judged` 要求前十并集全部有标注。默认将未判定项按 0 分计算，并展示把它们补成 0 或 1 时差值的可达范围。
- 全局和各组都要过关。启用门禁后，退出码 0 表示通过，1 表示观测值超预算，2 表示证据不足或执行出错。合成数据无法放行。没有传 `--margin` 时，0 只表示成功生成报告。

## 优先补标影响大的文档

```sh
python -m ranklens queue examples/demo.json keyword hybrid --limit 8 -o reviews.json
```

按查询和文档 ID 找到原文，在 `reviews.json` 中将每个 `grade` 填为 0 至 4 的整数。不能判断的条目从队列中移除。导入时核对原数据指纹，已有标注不可覆盖。

```sh
python -m ranklens apply examples/demo.json reviews.json -o reviewed.json
python -m ranklens compare reviewed.json keyword hybrid
```

## 实测与边界

在 SciFact 上，第一版神经重排丢失 48 条原命中。修订版降到 6 条，但未见相关文档组仍因样本有限而未获放行。在 NFCorpus 上，固定权重后 nDCG@10 提升约 0.0130。两项实验均保留了未命中查询，[详细记录](docs/results.md) 给出训练过程、失败结果和复现方法。

本项目评估检索证据。生成答案是否正确、线上延迟和实际业务风险需要另行验证。重复查询、标注不全或测试集反复调参都会限制结果的适用范围。核心测试命令为 `python -m unittest discover -s tests -v`。


---

[全部项目](https://github.com/7w0nder5)　·　[持续集成](https://github.com/7w0nder5/013-ranklens/actions)
