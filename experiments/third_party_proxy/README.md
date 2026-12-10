# 第三方复合指数的探索性检验（非本项目正式回测）

这是截至 2026-12-10 的**独立、非确认性**实验。数据是 [另一项目发布的历史聚合快照](https://sh.gjol.vip/mom/data/history.json)，不是本项目按中性代码、固定窗和独立作者数构造的去偏纯度；发布历史可同日覆盖，无法恢复不可变时点版本。外部数据许可尚未核实，不提交原始响应、文本、行级聚合或价格 CSV。

## 固定样本与结果

- 原始发布快照：159条日期记录（2026-06-01–12-09），4主题，共636条聚合；129条日期记录有时间戳。早期重复/缺时点问题导致只从8月3日开始使用。源时间按部署说明解析，次一会话执行；价格来自当次 Yahoo Finance 公开日线取值，2026-04-01–12-08 每个品种169交易日，事后复权版本，不满足严格 PIT 审计。
- 主题→交易工具：纳指159941.SZ（第三方股吧代码，README另列513100，映射存在冲突）、黄金518880.SS、CPO→通信行业近似515880.SS、半导体512480.SS；沪深300 510300.SS为市场控制，不是完全同一基础资产。映射必须保持冻结，不为结果换品种。
- 20会话内最低复权收盘相对次开盘≤−10%作为标签；训练8/4–9/10共28日期112记录（19阳性），隔离9/11–10/16共20日期，留出10/19–11/11共18日期72记录（44阳性）。这只是**按时间顺序留出**，不是事前冻结的前瞻预测日志。
- M0用既往价格/波动/成交量、沪深300动量波动和该第三方讨论量、情绪、买卖指数；M1仅加复合指数。正则模型固定，缩放仅在训练数据拟合，未调参。M0/M1在同一留出样本比较。

| 留出指标 | M0 | M1 |
|---|---:|---:|
| Brier（越低越好） | 0.360516 | 0.360975 |
| Log-loss（越低越好） | 0.971007 | 0.973882 |
| ROC AUC | 0.689123 | 0.687500 |
| Average precision | 0.743928 | 0.732985 |

ΔBrier = M0−M1 = -0.000459，描述性结果未显示增益。18个交易日不足一个独立20会话块，跨资产共同市场风险显著、训练阳性率16.96% vs 留出61.11%的类别率漂移、复合分数与基准输入重叠；**不计算伪精确置信区间，不推断原指数有效或无效**。不是主 H2，也不是交易建议。

结果：[报告 JSON](../../reports/2026-12-10-third-party-proxy.json)。原指标的结果另见[真实数据阻断报告](../../reports/2026-12-10-source-blocked.json)。

## 复现边界

在条款许可且可访问数据的环境中，在仓库私有目录运行。所请求的行情截止日固定；网站历史是可修改的，未来运行若摘要不同则不是本次快照，不得声称复现本次精确数字。

```sh
# 在仓库根目录，先阅读来源条款和 data-sources-v2.md
mkdir -p private/third-party-proxy
cd private/third-party-proxy
python -m pip install pandas==2.2.3 numpy==2.3.5 scikit-learn==1.8.0
python ../../experiments/third_party_proxy/fetch_proxy_aggregates.py --expected-aggregate-sha aebbfdf15031a9de2be4e601df7908799d399a6e691a2c82577f1069918339eb
python ../../experiments/third_party_proxy/fetch_proxy_prices.py --expected-price-sha fca94cbdfd318e416243e6eaafb9be12763ac731016bf44eb23d30af2f44d119
python ../../experiments/third_party_proxy/run_proxy_exploratory.py
```

本次源响应 SHA-256: `fb93af70aa102693f2d6f49d94c67965b0f88a09abf1c4dcba1cccbe1dbb6d81`；聚合 CSV SHA-256: `aebbfdf15031a9de2be4e601df7908799d399a6e691a2c82577f1069918339eb`；价格 CSV SHA-256: `fca94cbdfd318e416243e6eaafb9be12763ac731016bf44eb23d30af2f44d119`。获取时间 2026-12-10 02:20 UTC附近。仅摘要用于识别快照，不能证明来源真实性或授权。
