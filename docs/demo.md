# 演示：真实课程多模态，与无素材时的离线兜底

更新于：2026-12-05（Asia/Shanghai，UTC+08:00）。本文合并了原来的 `demo.md`（真实课程）
与 `demo-offline.md`（离线合成），事实与边界未改。

两条路径，**不要混着说**：

| 路径 | 用什么素材 | 覆盖什么 | 什么时候用 |
|---|---|---|---|
| A. 真实课程多模态 | 真实课程 PDF + 真实课程视频片段（本机） | 页面图像 → 字幕 → 抽样帧 → 带来源回答 → 网页回跳 | 主演示；有课程素材时 |
| B. 离线合成演示 | 合成笔记 + 合成 PDF | 只覆盖文字/PDF 路径，**不是视频演示** | 没有课程素材、或需要公开分发时 |

合成幻灯片不能冒充真实课程视频；反过来，私有课程素材也不能拿去做公开演示。

---

## A. 真实课程多模态（3–5 分钟）

这套演示使用真实课程 PDF 和真实课程视频片段，不是合成幻灯片。它实际走通：PDF 页面图像 →
视频字幕 → 视频抽样帧 → 带来源回答 → 网页回跳。课程素材只保留在本机，不随仓库分发。

### 准备

需要本机已有课程素材（`data/acceptance/real-courses/`）：

- `cs336-architecture.pdf`：真实课程讲义，演示使用第 10 页。
- `cs336-prenorm.mp4`：真实课程视频片段，198 秒。
- `cs336-prenorm-asr.json`：该片段的本地 ASR 结果，作为带时间字幕。
- `ntu-tool-use.mp4`、`ntu-tool-use-asr.json`：另一门真实课程视频及字幕，用来展示资料空间
  不只一份视频。
- `optimization.pdf`：默认路径 `data/acceptance/optimization.pdf` 的第二份真实 PDF。
- `ffmpeg` / `ffprobe`：生成回放与抽样帧。
- 已配置讲解模型；准备阶段不调用模型，提问阶段会计费。

`prepare_course_demo.py` 还会生成合成 `worksheet.pdf` 与 `study-notes.md` 作为辅助资料；
它们不是课程证据。

素材来源：CS336 课程视频（<https://www.youtube.com/watch?v=ptFiH_bHnJw>），
`prepare_course_demo.py` 记录的原视频偏移为 353 秒；演示中的时间都是片段相对时间。

```bash
uv run python examples/prepare_course_demo.py \
  --output data/demo \
  --workspace data/demo/workspace-multimodal
./start.sh --data-root data/demo/workspace-multimodal --evaluation-root data/evaluations
```

如果已经有 `data/demo/workspace`，可以直接启动：

```bash
./start.sh --data-root data/demo/workspace --evaluation-root data/evaluations
```

打开 <http://127.0.0.1:8320>。素材不存在时用下面的 B 路径，或在网页上传自己的 PDF/视频。

### 演示顺序

**0:00–0:40 真实资料与目标**

- 打开资料空间，展示 `cs336-architecture.pdf`（68 页）、`cs336-prenorm.mp4`（198 秒，
  字幕 ready）与另一门课程视频。
- 说明这是真实课程片段，只在本机保存；不是预写动画，也不随仓库公开。
- 目标不是"检索一段文本"，而是让 Agent 实际看页面、读字幕、抽帧，再讲清并给出可回查位置。

**0:40–2:20 真实多模态提问**

> 请实际查看 cs336-architecture.pdf 第10页，并结合 cs336-prenorm.mp4 的20到75秒，
> 讲清 pre-norm 和 post-norm 的残差直通区别。三四句话即可，给一个可回听窗口。

观察并讲解：

- 问题里的文件名和页码只是范围，不是资料 ID。系统提示要求模型在不确定 ID 时先调用
  `list_materials`，所以当前版本第一步就是取真实 ID，再读页面。
- 随后实际调用 `inspect_page` 读取第 10 页，调用 `inspect_media` 检查 20–75 秒的
  **字幕 + 抽样画面**。
- 本轮最后一步模型输入包含 3 张实际图片：PDF 第 10 页 + 视频抽样帧；不是把整段视频塞进模型。
- 回答给出 post-norm `LN(x_l + F(x_l))` 与 pre-norm `x_l + F(LN(x_l))` 的区别，并引用
  `[cs336-architecture.pdf:p10]`、`[cs336-prenorm.mp4:00:20-01:02]`。

**2:20–3:20 来源回跳**

- 点击"查看 cs336-architecture.pdf 第10页"，阅读器打开真实页面图像。
- 点击"回听 cs336-prenorm.mp4 0:20–1:15"，播放器定位到工具实际检查的 20–75 秒；
  回答引用的是其中 00:20–01:02 的子窗口。
- 指出引用的是模型实际检查过的 20–75 秒内的子窗口，不是用户问题里的时间字符串。
- 展开"查看本轮工具与执行状态"，区分：字幕来源 `local_asr:base:reused_acceptance`、
  抽样帧时间、页面图像；抽样帧不等于连续观看，字幕也不等于直接听音频。

**3:20–4:20 运行记录与评测**

- 展示路由 `agent`、工具步骤、图片数量与来源引用。
- 打开 `/evaluation`，说明执行状态、Token/估算输入、内容复核是不同维度；历史报告是开发
  复核，不是真人学习收益。
- 本轮真实记录的本地证据：`data/demo/multimodal-run-2026-11-15.json`（不提交）。
- 重跑同一条问题的命令（真实模型调用会计费，证据只写本地）：

  ```bash
  uv run python examples/verify_demo_run.py \
    --question "请实际查看cs336-architecture.pdf第10页，并结合cs336-prenorm.mp4的20到75秒，讲清pre-norm和post-norm的残差直通区别。三四句话即可，给一个可回听窗口。" \
    --output data/demo/multimodal-run-$(date +%Y-%m-%d).json
  ```

**4:20–5:00 边界**

- 课程视频和讲义属于原课程；仓库不重新分发，公开演示前要替换为有权使用的素材。
- ASR 可能有识别错误；当前是字幕 + 抽样帧，不是逐帧观看或直接听音频。
- 这是一次真实运行，不是基准测试，也不是教学效果或真人学习收益。
- 本机单用户；没有账户、租户隔离和内置限流。详见[公开边界](public-boundary.md)。

### 已验证运行

两次都是同一道题、同一套真实素材、同一模型，区别只在于系统提示是否要求先取真实资料 ID。

| 日期 | 状态 | 工具序列 | 失败调用 | 已验证引用 | 最后一步图像 |
| --- | --- | --- | ---: | ---: | ---: |
| 2026-11-15 | `completed` | `list_materials` → `inspect_page` → `inspect_media` → `deliver_explanation` | 0 | 2/2 | 3 |
| 2026-11-14 | `completed` | `inspect_page`/`inspect_media`（`material_not_found`）→ `list_materials` → `inspect_page` → `inspect_media` → `deliver_explanation` | 2 | 2/2 | 3 |

**2026-11-15（当前）**

- 运行：`929a6c62-a5de-4d28-838e-c93f74089bf8`；模型 `gpt-6.1-sol`；路由 `agent`；
  状态 `completed`。
- 4 次工具调用，0 次失败；第 3 步输入包含 3 张图片（估算 `input_total` 33,820）。
- 引用 `[cs336-architecture.pdf:p10]`（位置已验证）与
  `[cs336-prenorm.mp4:00:20-01:02]`（落在实际检查的 20–75 秒内）。
- 回答摘录："Post-norm 是先做子层变换再残差相加，最后才 LayerNorm……Pre-norm 则是先归一化
  再进子层，输出直接相加，因此 `x_l` 到后面有一条不经过 LN 的恒等残差通路。"
- 证据：`data/demo/multimodal-run-2026-11-15.json`（本地，不提交）。

**2026-11-14（历史）**

- 运行：`ac4af32a-8e0f-4002-8a7c-54d67cf1d9a3`；同样 `completed`，2 个引用，3 张图片。
- 当时第一次工具调用拿文件名当资料 ID，收到 `material_not_found`，靠 `list_materials` 恢复。
  这是真实的工具循环，但演示时多绕一步。
- 之后在系统提示里加了"资料 ID 只来自工具结果，不确定就先取目录"，并**重新真实运行**
  （上表第一行），没有沿用旧答案。

原始运行记录、会话数据库和课程素材保留在忽略的 `data/`，公开文档只引用可复核路径和结论。

---

## B. 离线合成演示（无课程素材时，3–5 分钟）

这套演示使用合成笔记和合成 PDF，不依赖私有课程文件，准备阶段不调用模型。它只覆盖
文字/PDF 路径，**不是多模态视频演示**。

### 准备

```bash
uv sync --extra dev
uv run python examples/prepare_demo.py --output data/demo-public
./start.sh --data-root data/demo-public
```

打开 <http://127.0.0.1:8320>。Docker 用户见 README 的 Docker 段落。

### 演示顺序

**0:00–0:40 打开与定位**

- 展示资料空间"演示课程"：`matrix-notes.md` 与 `matrix-worksheet.pdf`。
- 说明这是合成演示数据，不是真实课程；目标是"讲懂 + 可回查"，不是固定检索流程。
- 新建会话，指出空会话的三个示例问题。

**0:40–2:00 第一次提问**

> 请解释 C[1,2] 的计算，并告诉我资料里哪一页支持这个结论。

- 任务卡显示模型请求、工具开始/返回，而不是百分比动画。
- Agent 自主调用资料工具，实际读取 PDF 第 1 页。
- 回答给出 `C[1,2] = 1×0 + 2×1 + 3×0 = 2`，并引用 `matrix-worksheet.pdf:p1`。
- 点击"查看 matrix-worksheet.pdf 第1页"，阅读器打开页面图像，证明来源可回跳。

**2:00–3:30 反馈与换讲法**

- 点击"换个例子"，确认发送。
- Agent 用同一组自构矩阵分别计算 1-based 与 0-based 的 `C[1,2]`，结果为 24 和 61。
- 说明：反馈绑定到上一条回答；"换个例子"不是重新检索一遍原文。

**3:30–4:30 评测页**

- 打开 `/evaluation`，展示计划回合、状态、主模型调用、Token、复核状态；原始 JSON 收在
  "开发者详情"。
- 说明执行完成、回答质量、学习收益是不同维度；待复核不当作通过。

**4:30–5:00 边界**

- 本机单用户；公开代码仓库不等于公网服务；没有账户、租户隔离和内置限流。
- 不宣称真人学习收益或"用户规模"；公开演示需要固定的合成数据、低额度 key 和外部限流。
- 详见[公开边界](public-boundary.md)。

### 录制提示

仓库不提交视频文件。如需录制：演示数据、问题、预期观察和边界已固定，按上文顺序操作即可，
不需要背逐字稿；若只做静音录屏，请在描述里明确说明没有配音和真实用户研究。

---

## 现场失败预案（两条路径通用）

- **没有配置模型**：页面显示未配置模型，可先浏览已有会话和资料；不要伪造现场生成。
- **模型/网络不可用**：明确说明是外部服务问题，展示已保存的真实运行记录，并标明是历史回放。
- **本机代理异常**：如果 `NO_PROXY` 含 `[::1]` 等非法 URL 规则，httpx 可能无法发起请求；
  演示前改为 `NO_PROXY=localhost,127.0.0.1`。
- **缺少课程素材**：用 B 路径，或上传自己的真实 PDF/视频；不要用合成幻灯片替代真实课程视频。
- **缺少 ffmpeg**：只能浏览文字/PDF，无法生成视频回放与抽样帧；先安装 `ffmpeg`。
- **端口被占用**：换 `--port`，不要结束已有服务。
- **B 路径不需要音视频或 ffmpeg**；真实视频演示只能用 A 路径。

## 不要做的事

- 不要把合成幻灯片、预写动画说成真实课程视频。
- 不要把课程视频、讲义或 ASR 全文提交到公开仓库；也不要用私人课程资料做公开演示。
- 不要把一次工具调用成功说成回答一定正确，也不要把开发复核说成真人学习收益。
- 不要把"抽样帧 + 字幕"说成逐帧观看或直接理解音频。
- 不要把 B 路径的纯文字/PDF 演示说成多模态视频演示，也不要把"模拟用户"说成真实用户研究。
