# 宝妈宝爸指数 · 公开研究看板

[官网看板](https://weijia-lab.com/research/novice-help-index/) · [博客：把「宝妈指数」拿去回测](https://weijia-lab.com/blog/novice-help-index-field-notes/)

官网每 15 分钟核对一次第三方来源，显示原始读数时间和最近核对时间。仓库另存每日快照。

本页汇集两项不同的观测。四个主题的分数来自 [soilniba/mom-index](https://github.com/soilniba/mom-index) 的公开聚合数据。实验室自己的[新手求助纯度研究](../docs/protocol-v2.md)要求固定采集窗口，2026-12-10 的正式记录中，到期预测数为 0。[正式数据状态](../reports/2026-12-10-source-blocked.json)

| 第三方主题 | 2026-12-09 23:34 北京时间 | 新手帖 / 有效帖 |
| --- | ---: | ---: |
| 纳斯达克 | 26.5 | 2 / 80 |
| 黄金 | 25.8 | 13 / 84 |
| CPO 光通信 | 16.4 | 16 / 88 |
| 半导体 | 15.8 | 18 / 87 |

[最近一次成功同步的汇总](novice-help-index/snapshot.json)含来源时间、同步时间和 14 期走势。源站公布的加权占比按平台计算，和直接将总帖数相除的结果可能不同。

## 历史上，冷清之后会发生什么？

四只相关境内 ETF 在 2026-08-04 至 2026-12-09 的回看中，低于 20 分且已走完 20 交易日的 28 个资产日里有 4 个上涨，平均收益 −9.87%。对同一资产去掉重叠窗口后剩 8 次，2 次上涨，平均 −6.70%。这段样本支持继续检验“冷清提示底部”的说法，尚不足以据此交易。独立预测价值仍待固定窗口、同日价量配对和样本外检验。[下载数据、脚本和逐次结果](novice-help-index/cold-check.zip)

## 本地查看

在仓库根目录运行 `python3 -m http.server 8000`，打开 `http://localhost:8000/website/novice-help-index/`。网页内置带日期的快照，优先展示通过校验的更新观测。手动同步时运行 `python3 website/refresh_snapshot.py website/novice-help-index/snapshot.json`。公开快照只保留板块汇总，帖子正文和作者信息不进入此目录。
