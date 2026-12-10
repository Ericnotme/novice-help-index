# v2 技术协议（待正式预注册）

**目标**：验证按固定采样窗口去营销的新手操作求助纯度，控制传统情绪、价量与关注后是否有独立样本外预测信息。当前 v2 提供工程实现；真实源缺失，不产生正式投资信号。v1 既有命令及规则保持兼容。Python 3.12（测试环境），v2 依赖见 requirements-v2.txt。

## 主分析规格

- 冻结 [五 ETF/时间窗](../config/protocol-v2.json)。每窗作者≥30，两窗完整，最近28自然日计划覆盖≥90%。v2 标签只描述文本，不推断作者社会身份。维持 v1 一位作者/资产/池/日一次，以及跨池帖子与长文本重复去除；新增方向标签、90日首次观察作者比例（仅90日连续完整覆盖才有值）。
- 营销率：去重后被判作 promotion 的相关分类记录占比，教程另计；营销+教程占比若高于此前252日内有效历史的95分位（至少28日）则降级。当日总重复比例≥30%作为最大重复簇占比的保守上界，宁可缺测。人工标注审计失败或超过35自然日不参与真实评分。标签评估至少500项、双盲独立标注，分层权重、求助及推广 precision≥.85、recall≥.75、κ≥.70；不以未来收益优化规则。方向标签尚需单独实样质量验证。
- 观测时点：自然日 23:59:59 北京时间，最早下一真实开盘；同一资产周末多条观测共享一个开盘时只留最后一条合格观测。价格、资金、情绪等控制按 available_at 必须不晚于决策时点；观测日和发布日分别保存，不能用现在知道的修订值替代。
- 19项 M0 控制见配置。first_seen_share 是 v2_index 的内生观测字段，**不是外部控制文件**；其余有价量、日历、讨论量项由面板构建，外部来源需提供市场宽度、期权 put/call、波动率、资金流、折溢价、新闻/搜索注意力等。不同市场要另立协议；可用性不足则不做主比较，不删控制“凑”样本。
- 训练期估计 Beta-Binomial 平滑先验（经验贝叶斯矩匹配），等权合成平滑纯度；实现选择正则 Ridge 作为透明残差模型（不是原规格的分层二项 GLM，属待预注册的工程简化）；仅用训练期拟合所有缩放/模型。残差为平滑纯度减去基准信息集所预测值；历史残差 percentile 与 robust z 仅在至少252个合格训练历史观测时输出。一个95分的异常不是95%下跌概率。
- Y=未来20个交易日任一复权收盘相对下一个可成交开盘的总回报≤−10%；标签待完整到期后记录，不足/停牌无法核实为NA。M0（基线）、M1（基线+原纯度）、M2（基线+残差）相同有效资产日期与测试折；M2 vs M0 主指标 ΔBrier = Brier(M0)−Brier(M2)。滚动扩展训练起始252个有效交易日期；63日期测试块；至少20个有效交易日期隔离兼严格标签可得时点检查；不交叉市场拟合。固定 logistic 正则，未调参。
- 时间块 bootstrap 同时保留同日期资产横截面（20日期块，40/60敏感性），报告95%区间、Brier/log-loss/AUC/PR-AUC、校准与固定预算误报指标。预拟30个不重叠下行事件及30个告警事件门槛；按独立历史回测功效分析决定最终需要多少日期。折间一致不能代替独立市场/时间段复现。预注册统计功效、独立复现并计算经济价值仍是未完成研究步骤，不会自动把候选升级为已验证结论。
- v1 原配对H1、确认与费后覆盖模拟仍为另组检验；H2不是因果。其他窗口、阈值、资产、方向交互为探索（后续登记并控制多重比较）。不能从20日风险外推3–5年买点。

## 私有输入和人工审核

先核对[数据来源审计](data-sources-v2.md)。输入格式见 templates。为防隐私泄漏，任何含文本/匿名作者键的原始文件、审核表和源授权凭据只存 private/。建议各批数据使用不可变目录及 sha256 清单；CLI 验证哈希与声明不能独立证明提供方许可或完整性。

```sh
# 先由合法导出、覆盖记录生成符合 v1 窗口的私有输入
python prepare_panel.py --config config/pilot-cn-etf.json --export private/source-20261210/export.csv --captures private/source-20261210/captures.csv --out private/prepare
# 在不看未来收益前冻结样本、分类器及审核日期
python v2_labels.py prepare --posts private/prepare/posts.csv --start YYYY-MM-DD --end YYYY-MM-DD --dataset-kind real --out-dir private/review
# 两位独立盲标者填各自表格，第三方裁决冲突。保留冻结的 PRIVATE-key.csv、manifest.json；按工具 help 确认具体文件参数。
python v2_labels.py audit --help
python v2_labels.py drift --help
```

审核报告输出至少包含 classifier_version、review_date、dataset_kind、eligible_for_real_gate、precision/recall、kappa 与质量原因；有效审计必须早于评分日期且经真实样本审核。不要将合成审核标为 real。

准备 `private/source-20261210/` 内以下文件（日期只是命名示例，并不代表源数据存在）：

| 文件 | 要求 |
|---|---|
| export.csv | post_id, asset, author_key, text, published_at, observed_at |
| captures.csv | date,pool,asset,complete,finished_at；另附完整性证据，不用热门流 |
| controls-v2.csv | asset,feature,date,value,available_at,source；不外部填充 first_seen_share，价格/日历与讨论项同样由管线生成 |
| prices-v2.csv | date,asset,open,close,volume,turnover,available_at；同一复权口径 |
| calendar-v2.csv | market,date,open_at,close_at，含真实市场会话 |
| label-audit.json | v2_labels audit 的真实审核报告，可用 audits 列表记录历史 |
| manifest-v2.json | 按模板记录 dataset_type、as_of、classifier_version、每个文件 digest/权限/时点等 |

运行 `python run_v2.py --inputs private/source-20261210 --out private/run-v2-001`：

1. 验证授权、时间证据、源哈希，生成固定窗归档；v2_index 输出仅汇总，不输出作者标识。
2. v2_dataset 对实际捕获及标注证据审计，生成同样本面板、NA原因及 audit.json（含输入/输出哈希）。
3. evaluate_incremental 依审计与哈希给出 evaluation.json、predictions.csv。源阻断不会生成预测；合成数据单列，不属于正式结果。未来同一输入不能自动覆写已冻结结果。
4. v2_alerts（独立状态机）只作研究提示，需同一资产的历史方向分位、合格连续观察、额外残差不确定性证据和独立价量/资金支持；缺残差置信下界或确认即描述状态，不报警。残差作者簇不确定性估计及实样方向审核需继续实施；不会用点估计伪造CI。v1 费后覆盖规则可独立运行，不能因新状态自动交易。

源不存在时 `make v2-status V2_STATUS_OUT=build/status-new` 运行真实模式的空输入审计，生成可审计阻断报告；Brier= null 并非0。这里的 blocked 数据类型“real”只是请求的模式，没有真实观察。当前主数据不足，未产生真实样本外预测。另见 [第三方探索代理](../experiments/third_party_proxy/README.md)，与主模型完全隔离。
