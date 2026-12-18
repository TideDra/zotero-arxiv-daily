# 从 e48834e 部署到 v1 审查版

下表描述代码读取的配置，没有读取线上密钥或改动 GitHub 设置。已有正确值可原样保留。第一次部署建议沿用旧环境变量，保持 CUSTOM_CONFIG 为空。不要把密钥内容贴到日志、公开 YAML 或聊天中。

## Secrets

| 名称 | 需要核对的内容 |
|---|---|
| ZOTERO_ID、ZOTERO_KEY | 沿用 Zotero 用户 ID 与可读密钥 |
| SENDER、RECEIVER、SENDER_PASSWORD | 沿用发件账号、原收件地址和 SMTP 授权码。收件地址参与历史账本签名范围 |
| ARXIV_QUERY | 传统模式必填。以 + 连接原分类，不要改变分类集合。完整 v1 配置改用 source.arxiv.category 列表 |
| SMTP_SERVER、SMTP_PORT | 传统模式必填。填发件服务的 SMTP 主机和端口，支持 STARTTLS 或 SSL，不回退到明文 |
| OPENAI_API_KEY、OPENAI_API_BASE | 兼容接口的密钥及实际 API 根地址，不能留空。旧版未填地址的用户请明确提供正确地址，避免将业务密钥发给错误服务 |
| USE_LLM_API | 旧模式如设置为 0 或 false，需先配置兼容服务，再设为 1 或 true。未设置时 v1 仍使用 API，旧 llama.cpp 后端不再内置 |
| MODEL_NAME | 建议明确填写供应商实际可用的模型。传统未指定时使用 config/custom.yaml 里的 gpt-4o-mini |
| MAX_PAPER_NUM | 可选，默认每批 100。正整数或 -1（全部），迁移初期建议控制数量 |
| STATE_KEY | 跟踪和补发需要。已有账本必须逐字沿用原值，切勿重置。首次启用可使用独立随机密钥，建议至少 32 字节随机值 |
| EMBEDDING_API_KEY | 仅使用独立 API 排序且配置引用此项时需要。本地 Jina 排序不需要。不会传给外部源码覆盖 |

## Variables

| 名称 | 建议 |
|---|---|
| AUTO_START_DATE | 需要自动补发时设为明确的 YYYY-MM-DD。若已初始化必须与旧账本 start 一致。保持为空时只跑日报，仍可手动补发 |
| CUSTOM_CONFIG | 沿用旧 Secrets 时留空。若选择完整 v1 YAML，请按 README 样例配置，确认收件人、主机端口、模型、分类、语言、上限等，旧式覆盖项不再生效。避免把凭证写入 Variables |
| REPOSITORY、REF | 希望始终运行此 fork 时建议留空。只有未跟踪 RSS 允许覆盖源码。配置外部源码时它能访问业务密钥，请只使用可信版本 |
| LANGUAGE | 旧模式可选，例如 Chinese |
| SEND_EMPTY | 旧模式使用 Variable，true 或 false，默认 false。空通知不结算投稿日 |
| ZOTERO_IGNORE | 可选，每行一条 glob。含 ! 的旧反向模式需迁移到 v1 的 include_path 和 ignore_path |

完整 v1 配置从公共变量 CUSTOM_CONFIG 读取原始多行 YAML。使用 `${oc.env:OPENAI_API_KEY}` 和 `${oc.env:OPENAI_API_BASE}` 等环境引用。若选 API 排序，设置 executor.reranker 为 api，并配置 reranker.api.key 为 `${oc.env:EMBEDDING_API_KEY}`，同时给出 reranker.api.base_url 和 model。该服务会接收论文和 Zotero 摘要。未配置 API 排序时使用本地模型，首次实际启动可能下载模型。与 LLM 总结所需的接口相互独立。

## 权限与上线边界

- 不需要新增 PAT，也不要创建 DELIVERY_TOKEN 或自定义 GITHUB_TOKEN。由 GitHub 自动提供当前仓库令牌。route 不申请仓库权限。普通 RSS、Test、CI 仅 contents: read。只有跟踪发信任务使用 contents: write，保活 job 独立使用 actions: write。
- 写权限覆盖整个仓库。核对组织策略和分支规则允许创建和快进更新 arxiv-delivery-state，不需要给 main 开放直接写入。旧状态分支禁止删除或回滚，签名失败应先核对原密钥。Git 与 SMTP 无联合事务，状态写入失败时先核对已发送邮件。
- 无 STATE_KEY 且无日期配置时仍保留无跟踪 RSS，不能为启用前的邮件补建收据。已启用跟踪时不要同时删除 STATE_KEY 和 AUTO_START_DATE。
- 手动传日期只补发，留空先日报再按配置补发。自动记录排除最近七个完整 UTC 日。历史以 UTC 首次投稿日和主分类为准。跨分类 RSS 和其他来源仍进日报。
- 只推送功能分支不触发发信。默认分支定时和手动运行均可能发信，Test 也会真实发送。CI 运行测试。不要把 Test 当成无副作用预览。
- 完整状态语义与本地离线测试见 [REPLAY.md](REPLAY.md)。上线前仍需在独立环境验证真实 Hydra 配置、服务权限和网络连通性。
