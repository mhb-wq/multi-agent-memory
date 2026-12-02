# 深度 Sleep：共享池实验实现

本版本是在已有实时 Card–State 联合维护之后的额外 LLM 复核；不建立独立人物或事项视图。它不是 Anthropic 官方 Dreams 的复现。

## 触发及范围

- GateMem 正式 Ours 适配器：每 50 条已处理 turn 执行一次，检查点不会额外触发；不足 50 条的尾段不额外整理。每次只使用调用时已进入该场景的消息。
- SocialMemBench（仅本地工作区，相关脚本与数据未包含在本仓库）：`experiments/socialmembench/run_first.py` 在每个 session 最后一条消息之后执行一次，最后一个 session 完成后才答题。`--group` 选择本地已有的群体数据，默认 `grp_1a2b3c4d`；不同群体和系统使用独立输出目录 `runtime/socialmembench-deep-sleep-v1/<group>/<system>`。当前本地数据是否包含完整基准须另行核对，脚本不会下载数据。
- 两个入口都将开关、触发方式写入 protocol；SocialMemBench 另记录输入和源码哈希，不允许用不同版本静默续跑。GateMem 旧实验的源码指纹会变化，应新建运行，不能将新旧记忆混为同一实验。
- 手动入口为 `ours_memory.deep_sleep.run_deep_sleep(memory, maintainer_actor, source_ids, batch_key)`。仅支持新版共享池；默认设置关闭，两个上述基准入口显式开启。

## LLM 处理

每次按连续消息分块（默认 8 条，最多带上同一批前 2 条作上下文），读取原文、对应卡片，重新检索候选旧卡和候选状态，并允许模型输出补充卡、修正卡、状态更新和同一事项关联。模型通过当前配置的 `CompatibleJsonModel` 实际调用，使用 `prompts.DEEP_SLEEP`，温度及调用日志遵循现有模型接口；不传入题目、答案或隐藏标注。

提示词由本项目编写，借鉴 Anthropic 公共示例的来源核对、保留冲突与不猜测原则：[分析提示词](https://github.com/anthropics/claude-quickstarts/blob/main/managed-agents/knowledge-wiki/prompts/analyzer_system.md)、[整理提示词](https://github.com/anthropics/claude-quickstarts/blob/main/managed-agents/knowledge-wiki/prompts/organizer_system.md)。它们是公开教程示例，不能称为 Anthropic 内部 Dreams 的完整系统提示词。

补卡和修正卡使用与正常抽卡相同的 `subject`、`claim`、`usage`、`matter`、`participants`、`state_topic`、`source` 格式，引用实际已有原消息和原说话人，进入原有共享池索引；旧卡保留，但已有可见修正版时不再作为当前检索候选。引用必须为原文子串，来源、主体、格式、候选卡及状态编号经过程序检查；这不能证明模型语义判断正确。

模型只输出要更新的已有状态；不更新则不输出，不生成待复核或待处理记录。状态更新需引用原有证据及本批证据；若来源失效、实时维护未完成或状态在模型处理期间发生变化，则保留当前状态不更新。若同次 Sleep 修正了状态原有证据卡，状态更新时将该证据指向修正版，旧状态快照仍保留原证据。已更新状态保留前后快照，状态向量索引在之后的状态检索中核对同步；本版本未实现按历史顺序完整重放修复。State 原有的 `uncertain` 内容标记用于保留原话本身的不确定性，不是 Sleep 的后续处理队列。

同一事项关联以两个 Card ID、来源消息 ID 和理由保存，必须引用两个端点各自的来源。开启深度 Sleep 的共享池读取会从普通检索结果沿一跳关系最多补两个候选，占用既有 Top-K 名额；不跨空间、不使用已阻断来源。此策略可能漏召回，也可能误关联或挤掉原候选；模型质量和分数变化未验证。

## 失败与限制

批次和分块有持久化处理记录；模型提案在执行前保存，重试使用同一提案，补卡和状态操作具有稳定操作 ID。SQLite 和向量索引没有跨存储的整体事务：失败时可能已有部分操作提交，重试会继续该已保存的提案，不能把部分结果误认为整个批次已经完成。接口故障或输出格式错误会抛出并标记 `failed`；这是运行失败，不是语义待处理队列。模型输出截断或输入过大时目前需要调整分块或排查，不会静默截断证据。GateMem 正式适配器本身不支持原场景自动续跑，失败场景需使用该实验的现有重跑流程。

本实现仅面向上述共享池研究流程。它不实现完整细粒度权限或删除治理；涉及完整 GateMem 隐私和主动遗忘评分时，不能把该能力归因于深度 Sleep。程序检查格式、来源及版本，不保证事实判断、人物归属或关联正确。
