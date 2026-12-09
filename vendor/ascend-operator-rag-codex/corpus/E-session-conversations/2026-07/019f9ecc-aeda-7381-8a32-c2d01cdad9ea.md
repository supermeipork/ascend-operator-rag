# Ascend C 与 CANN 开发 历史会话 019f9ecc-aeda-7381-8a32-c2d01cdad9ea

以下内容保留会话当时的陈述，验证范围以各段原文为准。性能引用须对照 G-case-library 的证据和测试条件。

归档文件 `C:\Users\21914\.codex\sessions\2026\07\26\rollout-2026-07-26T22-20-42-019f9ecc-aeda-7381-8a32-c2d01cdad9ea.jsonl.zst`

会话日期 2026-07-26T14:21:19.104Z

## 第 1 轮 Ascend C 与 CANN 开发

### 用户问题 2026-07-26T14:21:19.104Z

# Files mentioned by the user:

## AscendC_CANN_算子实验交付方案_完整版提示词.md: D:/IDM/Compressed/算子/AscendC_CANN_算子实验交付方案_完整版提示词.md

## My request for Codex:
https://www.hiascend.com/developer/blog/details/0237183374795476212
https://www.hiascend.com/activities/task-center
https://www.hiascend.com/edu/certification/detail/34bf904cb410497cb9c582be6c047ff7
https://www.hiascend.com/edu/developer-certification/detail/3a0544a46aad4d588630c15bc83f2ee9
https://e.huawei.com/cn/talent/#/ict/innovation-details?zoneCode=027425&zoneId=98269687&compId=85132025&divisionName=%E4%B8%AD%E5%9B%BD%E5%8C%BA&type=T108
https://www.hiascend.com/developer/courses/detail/1925466587412258817
基于我的提示词生成

### 处理记录 2026-07-26T14:21:58.557Z

归档第 27 行

提示词中的算子和硬件参数未填写。我会按其中的规则采用保守默认：以“动态二维 Softmax（最后一维）+ ACL/裸 Host 调用”为示范方案，并把所有平台、芯片、版本和规则信息明确列为待确认；同时核对你给出的官方页面。

### 处理记录 2026-07-26T14:25:42.521Z

归档第 110 行

已核对页面内容：任务中心给出了“报名→提交申请→审核→评议→公示→激励”的流程；认证页覆盖动态 Tiling、CPU/NPU 孪生调试、交付件与调用；ICT 页面明确了算子赛的“正确性、性能基线、代码与文档”交付要求。接下来我会把它们纳入可直接执行的方案，并保留未核实的平台参数占位符。

### 处理记录 2026-07-26T14:35:47.539Z

归档第 155 行

方案文件已生成。现在我做一次结构与内容核验，确保八个必需章节、待确认项、测试、交付和 7 天计划都已落在文件中。

### 处理记录 2026-07-26T14:36:44.222Z

归档第 173 行

已生成完整、可执行的方案：

[RowSoftmax_AscendC_CANN_实验与交付方案.md](D:/IDM/Compressed/算子/RowSoftmax_AscendC_CANN_实验与交付方案.md)

因原始参数未填写，方案采用“动态二维 RowSoftmax + ACL/裸 Host”的明确默认假设，并将芯片、CANN/驱动、镜像、精度、基线和赛事规则全部列为待确认项。

已结合你给出的认证、任务中心、ICT 大赛与算子模板库页面，覆盖 Tiling、CPU/NPU 孪生调试、msprof、交付清单、任务/大赛提交与 7 天排期。

## 第 2 轮 Ascend C 与 CANN 开发

### 用户问题 2026-07-26T14:51:39.150Z

然后重点基于比赛，告诉我比赛主要考什么怎么考以及考试的重点是什么详细告诉我，还有算子的整体开发流程使得初学者也能看懂
https://e.huawei.com/cn/talent/#/ict/innovation-details?zoneCode=027425&zoneId=98269687&compId=85132025&divisionName=%E4%B8%AD%E5%9B%BD%E5%8C%BA&type=T108

### 处理记录 2026-07-26T14:53:17.667Z

归档第 187 行

我会以该比赛当前页面为准，先核对资格赛、决赛、提交与评分要求，再用“从零开始”的方式拆解备考重点和算子开发全流程。

### 处理记录 2026-07-26T14:59:54.696Z

归档第 262 行

已整理为一份初学者可直接照着学的指南：

[ICT大赛_昇腾算子赛备赛与开发入门指南.md](D:/IDM/Compressed/算子/ICT大赛_昇腾算子赛备赛与开发入门指南.md)

按页面在 2026-07-26 展示的规则，比赛核心是：

1. 资格阶段：队伍成员需完成两项认证。
   - 入门级：120 分钟、40 道单选/多选、60 分通过。
   - 中级：1 道 Ascend C 编程题、不限时、60 分通过。
2. 实战阶段：在 CANNJudge 做真实算子题。
   - 关键验收是：功能正确、性能达到基线、提交代码和文档。
   - 页面显示可由队员提交，单题按队伍最后一次提交结果计分；使用报名大赛的同一华为账号非常重要。
   - 具体题目仍以发布时的 CANNJudge 页面为准，不能提前假设题型。

入门认证的重点分布是：处理器架构 14%，并行与 Kernel 编程 13%，模板库 13%，其余重点包括存储/MTE/Queue、Vector/Cube/MIX、自定义算子、msprof、模型迁移、GEMM 优化和性能调优。

初学者应按这个顺序练：

`读题规格 → CPU 参考实现 → 测试用例 → 选择 Vector/Cube/MIX → Tiling → 数据流 → Ascend C Kernel → Host 调用 → CPU/NPU 孪生调试 → msprof → 单变量优化 → 文档提交`

最关键的三条纪律：

- 始终用 CPU 参考结果校验 NPU 输出；
- 第一版先追求“可编译、可调用、小 Shape 正确、尾块不越界”，再优化；
- 每次性能优化只改一个变量，并记录提交号、环境、Shape、命令和结果。
