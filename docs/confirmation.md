# 热度之后，价格和资金有没有回应？

`confirm.py` 给每个资产日留下三份独立记录：新手求助是否近期突升、市场价格是否开始走弱、同一工具的资金拥挤度是否偏高。三个条件都是待检验的研究设定。主配对实验仍以原始求助信号为入口，可另行比较增加确认条件后的样本量、跌幅和错过的上涨。

```bash
python confirm.py --index run/index.csv --prices run/prices.csv --out run/confirmation.csv
```

输入、输出日期采用 YYYY-MM-DD。指数使用项目生成的 `market,asset,date,signal_state`，行情使用 `date,asset,close,volume`。每个资产的历史价格、成交量须按同一复权基准排列，成交量单位在该资产内保持一致。零成交日跳过。不同资产分别维护观察记录。

## 先后顺序

- 求助突升日记为 S。只在 S 至 S+5 自然日内检查，每个资产跟踪最近一次突升。
- 每个输出日 D 统一使用严格早于 D 的最近一个交易日收盘。由于只有日期，这条规则也适用于国内市场和不同交易时区；数据导入方须用可在北京时区 D 日结束前取得的日线。超过 7 个自然日的最近报价标记过时。
- 完整 20 个前序交易日构成比较基准。若最新收盘低于此前 20 个收盘价最低值，则 `break_20d_low=1`。若最新成交量达到此前 20 个交易日中位数的 1.5 倍，且较上一交易日收盘的涨跌幅绝对值至多 0.5%，则 `high_volume_stall=1`。任一成立即可得到 `price_state=confirmed`。两个命中明细均可查看。
- 用于组合确认的价格必须发生在 S 之后。S 当天看到的历史跌势仅记录在价格栏，`assessment` 等待下一次可用的突升后收盘报价。这样能区分跌势引出求助与求助发生后市场才转弱。任何策略回放最早使用 D 之后的首个可交易时点。
- `spike_and_price` 表示价格已经给出后续确认；叠加已知的高资金拥挤度为 `spike_price_and_friction`。此记录只描述截至当时的状态。将它转化为实际收益还需事先规定仓位、交易成本、退出和重新入场规则。

## 可选的资金数据

```bash
python confirm.py --index run/index.csv --prices run/prices.csv --out run/confirmation.csv \
  --friction private/friction.csv --instruments private/instruments.csv
```

映射表 `instruments.csv` 由采集者根据标的挂牌信息维护，每个 `asset` 对应一种经确认的 `kind`。资产代码须与信号和行情的代码完全一致。

| kind | 适用工具 | value 的单位与采样口径 |
|---|---|---|
| cn_etf_premium | 境内挂牌 ETF 本身 | 场内成交价 / 同口径可得基金净值 − 1，1% 填 0.01。注明净值来源并固定估值时点。 |
| perpetual_funding_8h | 具名交易所、币对和结算周期的永续合约 | 交易所每 8 小时实际结算的费率；每个自然日选固定的同一场次，万分之一填 0.0001。 |

`friction.csv` 字段为 `date,asset,kind,value,available_date`。date 是指标观测日，available_date 是首次可取得该值的日期。同一观测重复输入会报错；历史数据修订应单独保存版本。资产白名单可通过 instruments.csv 设置；遗漏映射会得到 `unverified_scope`。境内跟踪海外指数的 ETF 溢价可以解释本地份额的资金摩擦；资产代码应对应这只 ETF，海外指数及不同永续合约须另行研究。

在输出日 D 只读取 available_date 严格早于 D 的记录。在最新观测日前的 90 个自然日内至少需要 20 条已知历史观测。以最近秩法求 95 分位，最新数值大于该分位且大于零时标记 high。最近观测距 D 超过 7 天则标记 stale。缺失数据、过时记录、正常水平与极端拥挤在 CSV 中分别编码。即使没有资金文件，价量检查也可单独运行。

长期趋势本身可能同时吸引求助并抬高溢价，得到三项同时命中仍可能只是同一轮上涨的多次计数。比较增量预测力时，应固定同一组可观察资产、信号与行情的首次可得时点，并记录当时没有溢价数据的资产。
