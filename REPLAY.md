# 每日 RSS 与历史补发

[部署前 Secrets、Variables 与权限清单](DEPLOY.md)

## 从 fork 迁移到 1.0

本地集成基于 TideDra 的 808e6a0 和 fork 的 e48834e。上游代码使用 Python 3.13+、Hydra、v1 Executor、可选本地或 API 向量排序和 OpenAI 兼容的 LLM 接口。保留上游的 Python 依赖和锁文件。旧根目录 main.py、Dockerfile 和 docker-compose.yml 不再是新版入口。离线复核无须安装应用依赖。

### 配置核对

1. 保留原有 STATE_KEY、AUTO_START_DATE、收件人和 arXiv 分类集合。保留远端 arxiv-delivery-state 分支，切勿用代码分支覆盖。v1 继续读取同一个 delivery.json，签名、摘要和作用域兼容，无需重新初始化。确认收件人或分类变更前不要清空旧账本。
2. 若没有设置 CUSTOM_CONFIG，Actions 复用 ARXIV_QUERY、SMTP_SERVER、SMTP_PORT、MAX_PAPER_NUM、SEND_EMPTY、LANGUAGE、MODEL_NAME，以及原有 Zotero、邮箱、LLM 密钥。缺少分类、API 地址或 SMTP 地址、端口时停止，避免向默认服务发送。ZOTERO_IGNORE 按行转为新版 glob，行为与 gitignore 有差异，带 ! 的反向规则必须改用 include_path 和 ignore_path。
3. 若已设置 CUSTOM_CONFIG，使用完整的 v1 YAML，参考 README 的示例。它优先于上述旧配置。请确认模型、SMTP、分类和路径过滤设置。仅在内置 v1 工作流内写入临时 checkout 的 config/custom.yaml，不打印配置。公开变量中只放非敏感值和环境变量引用，业务密钥保存在 GitHub Secrets。直接本地运行请配置 config/custom.yaml。
4. **LLM 迁移限制**　v1 不再内置旧 llama.cpp 后端。使用 OPENAI_API_KEY 和 OPENAI_API_BASE 对应的兼容服务（可自托管），以及有效模型名。旧配置显式指定 USE_LLM_API=false 且未选择 v1 配置时停止。LLM 接口会接收论文内容。向量排序的 local 模式与 LLM 接口独立，默认使用上游 Jina 模型，首次实际运行可能下载模型。API 向量模式会向指定服务提交论文和 Zotero 摘要。
5. 跟踪模式要求 executor.source 包含 arxiv。其他 v1 来源可以加入日报，独立来源按来源名和 URL 生成去重键。历史补发只查询 arXiv 主分类。include_cross_list 只扩展 RSS 范围，无法从首次投稿日精确重建过去的交叉公告。其他来源仍使用上游的容错检索。跟踪模式会拒绝不完整的历史元数据和总结失败，全文和机构提取沿用上游可选回退。
6. 未启用跟踪的旧 RSS 如果设置了 REPOSITORY / REF，实际执行的是指定源码，未必包含本版兼容逻辑。希望使用本分支时请核对这两项。跟踪日报、补发和独立 Test 固定运行本 fork 的触发提交。

### 模块与触发边界

主入口为 src/zotero_arxiv_daily/main.py。history/options.py 决定何时启用跟踪，integration.py 将每批数据交给 Executor 的 Zotero 过滤与排序器，先排序再提取入选 arXiv 全文。历史元数据直接来自分页 Atom 查询，日报沿用 v1 RSS 解析。replay.py 处理覆盖状态，delivery_state.py 管理签名与持久化，archive_query.py 负责 UTC 日期和分页。

两个发信 workflow 都只允许默认分支的 job。Send emails daily 在 22:17 UTC 定时运行，也可手动派发。Test 只允许手动派发并发送真实调试邮件，不读写历史状态。保留原 fork 的独立保活 job，移除上游定时提交到 main 的工作流。单独推送功能分支不会触发发信。上游 CI 在推送 main、针对 main 的 PR 或手动运行时会执行测试，只有读权限，不传入发信密钥。不同版本的工作流及仓库外自动化需独立核对。

## 启用顺序

以下说明适用于部署后的 **Send emails daily**。运行会真实发信，离线测试请用文末命令。

| 配置或输入 | 当次行为 |
| --- | --- |
| 没有新配置，日期留空 | 保留原有 RSS，不读写进度 |
| 仅设置 Actions secret `STATE_KEY`，日期留空 | 每日 RSS 成功后记录 ID，不猜测历史起点 |
| 同时设置仓库变量 `AUTO_START_DATE`，日期留空 | 优先处理每日 RSS，再从指定起点按天检查遗漏。定时触发和手动留空相同 |
| 在 Run workflow 填写 `start_date` 和 `end_date` | 仅补发指定范围，要求有 `STATE_KEY`。不会另发当天 RSS，也不会把手动起点当作自动起点 |

1. 检查工作流提交和配置的代码来源。只使用可信的仓库和固定版本。
2. 为该 fork 单独生成随机、稳定、保密的 `STATE_KEY`（建议 32 字节随机数的十六进制表示）。妥善备份。仅设置该密钥即可开始积累日常收据。
3. 需要补发时，手动填两个日期，例如 `2026-11-12` 到 `2026-11-14`。这只是示例，实际范围由你决定。先用短区间控制 LLM 费用和邮件数量。手动范围可以重叠，也可以早于自动起点。
4. 要持续补漏，设置并保留 `AUTO_START_DATE`（例如 `2026-11-12`）。起点随第一次有效历史记录保存。移除该变量只保留已跟踪的 RSS。变更已记录的起点会停止自动补发，更早的区间请手动指定。缺少密钥时显式补发会失败。移除所有新配置会恢复无记录的 RSS。

**无法回溯启用前的投递。** 旧 RSS、独立的 Test workflow、其他机器和其他状态目录没有共享收据。GitHub 绿色运行记录也不能证明发过哪些论文。补发这些区间可能收到以前看过的论文。没有导入或推测过去的投递记录。

## 日期与取数

- 必须同时提供两个严格的 `YYYY-MM-DD` 日期，允许同一天，包含首尾。拒绝逆序、今天及未来 UTC 日期。按启动时的 UTC 日期确定本次边界。
- 每日 RSS 沿用公告批次中标为 `new` 的条目。历史按 **UTC 首次投稿日** 使用 [arXiv submittedDate](https://info.arxiv.org/help/api/user-manual.html#details-of-query-construction) 检索，复核 Atom published 和主分类。查询至次日 00:00，按 UTC 半开区间过滤，包含 23:59:59。跨分类、修改版本、审核延迟会让公告日和投稿日不一致。补发使用当前可见元数据和当前 Zotero 库，不能重建原公告、当时版本或当时排名。
- 自动处理截至 UTC 今天减 8 天（含）。例如 12 月 18 日只结算到 12 月 10 日。今天和最近 7 个完整日留给审核和索引。这个缓冲期是工程选择，**不保证最终公开**。更晚公开的论文可由后续 RSS 或手动重查捕获。手动查询最近 7 个完整日只为已发邮件记录临时收据，无稿时保持开放。
- 每页 100 条，校验总数、偏移、条数、重复项、主分类和日期。未完成的分页、XML 错误、缺少元数据、超过 30000 条的单日查询、排名缺项均停止，不按无稿处理。网络超时和部分临时 HTTP 错误有限重试，服务端要求等待时留待下次运行。请先核对分类名称，格式有效但不存在的分类也可能得到合法零结果。
- 分别对每批 RSS 和每个历史日执行原有 Zotero 排序、`MAX_PAPER_NUM` 截断和 LLM 总结。`-1` 表示全部。按去版本号的 arXiv ID 跨路径去重。RSS 先发，当天补发只看尚未投递的 ID。记录成功批次的已发与未入选 ID 摘要。自动补漏和后续 RSS 都跳过两类 ID，避免在另一路径继续发送同批的排名尾部。手动重查可重新评估仅被 RSS 排除的论文，仍跳过已发送或同一历史日期已排除的 ID。每批独立限额，一次运行可产生多封邮件。`SEND_EMPTY` 只影响原始 RSS 为空时的通知，跟踪模式成功后同一 UTC 日至多通知一次，不结算历史日期。

## 进度、失败和并发

自动从起点逐天跳过已完成日期，不使用最大日期作断点。手动先处理较晚日期不会越过中间缺口。每个日期独立保存，先前成功的日期不因后一天失败而回滚。

| 记录 | 含义 |
| --- | --- |
| `rss` | SMTP 已接受的日报论文 ID 摘要，不代表任一投稿日已完成 |
| `screened` | 窗口外，候选均已投递或已筛选，至少一篇仅已筛选，不伪造发件收据 |
| `provisional` | 近期手动已发，继续开放，到稳定窗口后重查 |
| `sent` | 窗口外，成功投递所选论文，或复核已投递的临时记录 |
| `covered` | 完整查询有论文，已由其他收据覆盖，无需新邮件 |
| `empty` | 窗口外，完整查询无符合条件的论文。仅确认查询覆盖，没有发件记录。不会卡住后续日期 |
| 无记录 | 未查、失败或近期空结果。后续可重试 |

手动范围会重新查询已完成日期，能发现迟到的新 ID。已发历史 ID 在重查时消失会报错，需要核查撤稿或数据源变化。空 RSS 不推进历史状态，独立历史查询仍可执行。RSS 异常会停止当次运行。已成功的 RSS 先单独持久化，后续历史失败不会撤销它。

SMTP 拒收、异常、渲染失败不记录本次发送。SMTP 接受并不保证收件箱到达。SMTP 和 Git 无法原子提交，服务端接受后断网、runner 中断或状态写入失败可能导致重发。发生这种情况先核对已发送邮件和状态分支，再重试原区间。不会自动盲重试 SMTP。运行超时后可重跑，长任务建议分段，自动模式下后续定时运行也会从未完成日继续。

- Actions 在触发工作流的 fork 使用独立的 `arxiv-delivery-state` 分支，首次有有效记录时创建。每次临时 runner 单独读取该分支的 `delivery.json`，然后逐笔常规快进写入。无强推，不向代码分支写入。远端读取失败、签名错误、收件人或分类集合不匹配时停止。读取时校验 FETCH_HEAD，渲染后 SMTP 前、写入前也核对远端分支是否变化。写入报错会核对远端提交，未确认则停止。核对与 SMTP 之间仍存在竞态，所有写入方必须使用同一并发组。请勿删除、回滚该分支或随意轮换密钥。删除分支会丢失去重依据，可能被当成首次启动。
- 公开仓库的日期、状态、条数和提交历史公开。ID、配置范围和批次采用 HMAC-SHA256，整个状态也使用密钥校验。不写入邮箱原文、论文正文、密钥或令牌。状态随时间增长。一个分支只服务一个收件人和分类集合。
- 使用内置 `GITHUB_TOKEN`，仅跟踪发信 job 要求 `contents: write`（包含读取），该权限覆盖该仓库，无法仅授予状态分支。分支规则、组织策略或令牌降级可能禁止创建或更新状态分支，写入错误可能在 SMTP 之后出现。保活 job 独立使用 `actions: write`。无需额外 PAT。各 checkout 都关闭凭证持久化。普通 RSS、Test、CI 使用 `contents: read`。
- 工作流先检出本 fork 的 `github.sha`。仅传统未跟踪 RSS 使用可选的 `REPOSITORY` 和 `REF`，保留其原有源码选择。配置检出失败则停止。跟踪模式与手动补发固定使用触发提交，忽略这两个覆盖项，不检出额外仓库，不向配置源码传递状态密钥和写令牌。只核对部分文件无法保证其余模块或依赖可信。传统 RSS 仍会向所选代码提供邮箱、Zotero 等业务密钥，仅配置可信来源。内置令牌通常不能读另一私有仓库。状态始终属于触发仓库。
- 定时和手动共享固定并发组，`cancel-in-progress: false`、[`queue: max`](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency) 允许最多 100 个等待任务，超过会取消。长任务可能延迟下一次日报。此队列不覆盖其他 fork、外部脚本或独立测试工作流。非快进写入会失败，不能防止队列之外的并发发信。

## 本地和测试

本地跟踪模式适用于 Linux/macOS，在 .delivery/ 或 STATE_DIR 指定目录内加文件锁并原子替换账本。与 Actions 的状态分支独立。v1 主入口通过环境变量接收 START_DATE、END_DATE、AUTO_START_DATE、STATE_KEY 和 STATE_DIR。使用 REPLAY_ONLY=1 可只续传已初始化的历史、不跑日报。旧命令行参数不再适用。启动应用可能真实发信。

离线测试只需 Python 3.13+、Git、Bash 和 POSIX 环境，使用临时目录和模拟服务。下列命令不安装依赖、不发送邮件、不触发工作流。上游 tests/ 下的 pytest 套件另需完整项目依赖。

```sh
PYTHONPATH=src python3 -m unittest discover -s offline_tests -b
```
