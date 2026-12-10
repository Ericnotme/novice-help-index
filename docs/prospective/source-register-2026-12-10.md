# 第二轮数据来源审计（2026-12-10）

主研究目标不变：小红书五只 CN ETF 固定窗内、去偏后的新手操作求助纯度。免费历史档案须同时提供独立的窗口覆盖、稳定匿名作者、原始发布时间和首次实际取得时间、合法使用权限，不能用后验搜索补录过去。此轮仍未获得满足条件的历史档案；没有付费。经项目所有者授权，已向 CnOpenData 官方商务联系人发送免费试样及最低报价询问，等待回复。

| 来源 | 公开价格/范围 | 目前结论 |
|---|---|---|
| [CnOpenData 中国基金产品股吧文本数据](https://www.cnopendata.com/data/m/recent/jijin-stocks-comment.html) | 1998–2025.10、按年；基金吧代码、帖子ID、标题内容、作者ID、发布时间；2017年6月前作者统为系统账号；价格/学术优惠未公开 | 优先询问小规模学术许可/7日样本、五只基金2017-06后、原始匿名作者键、首次实际观测与覆盖，无法确认来源许可与时点前暂停；股吧独立代理，不是小红书原H2 |
| [Mendeley 开放股吧档案](https://data.mendeley.com/datasets/tf3cc4bv7p/1) | 免费 CC BY 4.0，2005–2023，约107万条研报评论 | 仅研报关联样本，不能作全体讨论的中性分母；可另建文本标注验证研究，不用于H2 |
| [Datago Guba AWS Marketplace](https://aws.amazon.com/marketplace/pp/prodview-jxrozt2oh4it6) | 有免费样本/字典候选，完整历史付费 | 未验证ETF覆盖、源许可、留档首次可得时点；暂不接入 |
| [BBT-FinCorpus](https://github.com/supersymmetry-technologies/BBT-FinCUGE-Applications) | 申请科研文本语料 | 缺资产时点及完整分母，至多作盲标词典的独立开发集；不自动申请 |
| [okdata 小红书搜索](https://okdata.online/zh/apis/xiaohongshu/notes/search/) | 宣称$0.036/次、约20篇/页；5代码×双窗×每天1页×30日约$10.8，不含后续页或正文 | 平台授权、日期完整性、历史快照未获证明；搜索索引与限额不能假定全量，未付费、未启用 |
| [Bluesky Jetstream 官方事件流](https://bsky.network/docs/jetstream/) · [历史重放](https://bsky.network/docs/jetstream-replay/) | 公共 live tail 无需鉴权，文档说明36小时有限回看；完整历史 Replay 需要鉴权 | 可在同日回放固定窗、审计事件边界，已实际连通；另立独立平台可行性代理。用户群体偏海外且中文ETF代码可能稀少，不能并入主H2 |
| [Stack Exchange API](https://api.stackexchange.com/docs/questions) | 免费问答API按创建时间/标签分页 | 仅问题、不是讨论总体；即使全部分页也不替代H2 |
| [Structural Attention and Sentiment](https://arxiv.org/abs/2612.09376) | 研究论文线索，报道股吧及雪球每日数据交付 | 无已验证公开历史数据下载/许可；可在获授权时询问研究者数据提供方及ETF范围 |

## 已询问的免费或低成本供应商试样清单（2026-12-10）

优先提供 7 日试样或现有机构科研许可：只需 510050、510300、510500、512100、159915 五个中性代码，2017-06以后，报价按五代码及需要覆盖的历史时段；书面确认数据获取及研究许可、公开聚合许可。必须提供当时实际观察时间、时间区间所有命中和独立捕获清单、删改与完整性说明、匿名稳定作者键。不要真实姓名、用户名、地址、IP等额外个人信息。若数据没有PIT证据，只能另立回溯性代理实验；本次仅询样和询价，不注册、不付款、不订阅；收到实际样本与书面许可后再核验、决定是否接入。

### 免费学术档案实测

通过 Mendeley [官方文件元数据接口](https://data.mendeley.com/public-api/datasets/tf3cc4bv7p/files?folder_id=root&version=1) 核实可公开下载的报表 CSV，大小 87,388,083 bytes（许可 CC BY 4.0）。仅小范围 HTTP Range 读取表头/字段结构、未下载或保存整档。字段：`code,read,reply,title,grade,insti,time,link_url,reply_content`；报告日期只到日，评论内容为普通文本字段，没有独立评论首次发布时间、匿名作者键、覆盖凭证或每日当时的初始快照。即使免费也不符合主 H2 或严格的点时代理；最多作为独立的分类器语义审阅素材，不应将报告日期当作评论可得时间。

已有正式数据闸门仍保持 `source_blocked`。任何替代平台均独立记录并标记代理来源；不能补齐主研究缺测，也不从代理推断原始预测价值。
