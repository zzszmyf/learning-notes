# Learning Notes — 仓库工作规范

个人学习笔记仓库，主体是 `papers/` 下的论文阅读笔记。所有新增或修改的文档都必须能在 **GitHub 网页渲染**下直接读，并且版式干净、美观。

## 目录结构

```
papers/                 # 论文笔记（*.md）
papers/assets/          # 独立 SVG 图表（正文通过相对路径引用）
templates/              # 笔记模板
scripts/
  lint_notes.py         # Markdown / LaTeX / SVG 静态检查
  render_notes.py       # Markdown → GitHub 风格 HTML（MathJax 公式）
  screenshot_doc.sh     # 渲染 HTML + 整页截图
  preview_slices.sh     # 把长页面截图切成 1200px 左右分片，便于逐张目检
preview/                # 渲染产物（已 gitignore，不提交）
```

## 强制流程：每次生成/修改文档后都要做

> 用户要求：**每次生成完文档，渲染成 HTML，然后截图，看下有啥问题**。不要写完 markdown 就直接提交。

1. **静态检查**
   ```bash
   python3 scripts/lint_notes.py
   ```
   必须 0 error；warning 尽量清零。

2. **渲染 HTML**
   ```bash
   python3 scripts/render_notes.py papers/<name>.md
   ```
   产物在 `preview/<name>.html`。如环境缺少渲染库：`pip install markdown-it-py`（也支持 `python-markdown` 或 `pandoc`）。

3. **截图 + 逐项目检**
   ```bash
   bash scripts/screenshot_doc.sh papers/<name>.md
   bash scripts/preview_slices.sh papers/<name>.md
   ```
   用 Read 工具逐张打开 `preview/slices/<name>-NN.png` 看（长图切分后更清晰；`papers/assets/*.svg` 已嵌在页面里，会一起出现在分片中）。

   runner 只放行 `Bash(python3 scripts/*)` 和 `Bash(bash scripts/*)`：**不要自己写 `python3 -c`、`rm`、`mkdir` 之类的临时命令**去切图或清理，统一走 `scripts/` 下的脚本；需要新能力就提交到 `scripts/`。

   检查清单（发现任何一项不对都必须修掉再重跑）：
   - 公式：无裸露的 `$` / `$$`；行内公式与中文/标点间距正常；多行公式不溢出；表格里的公式不断列。
   - 换行与列表：段落、引用、编号、子列表缩进正确；没有公式把列表打断成两截；没有挤在同一行的段落。
   - 表格：列数一致、单元格不撑爆版面、长表格不横向溢出。
   - 图片/SVG：清晰、文字不溢出方框、不重叠、字号可读、白底在浅色/深色主题下都清楚。
   - 链接与代码：相对链接可点；代码块有语言标注；没有残留占位符。
   - 标题层级连续（`#` → `##` → `###`），索引/README 已同步更新。

4. 如当前执行环境没有浏览器权限、无法实际截图：**不要假装检查过**。先在回复中明确说明“当前环境无法运行截图，已完成 lint + HTML 渲染”，并列出未目检项；有权限的环境必须完成截图这一步。

## 图表规范：SVG，不用 Mermaid

- **禁止 Mermaid、ASCII art、`<br>` 拼图**。所有结构图、流程图、架构图都做成独立 SVG 文件。
- 存放位置：`papers/assets/<slug>-<topic>.svg`（kebab-case）。
- 正文引用：`![图的中文描述](assets/<name>.svg)`，alt 文本要能独立说明图意。
- SVG 要求：
  - 根元素带 `viewBox`、`width`、`height`、`role="img"`，并包含 `<title>` / `<desc>`；
  - 宽度控制在 **1000px 以内**（GitHub 正文约 860px 宽，会等比缩放），正文最小字号 ≥ 11px；
  - 自带浅色卡片背景（`#ffffff` + 浅边框），保证深色主题下文字仍可读；
  - 字体用系统字体栈（`-apple-system, "PingFang SC", "Microsoft YaHei", sans-serif`），不引用外部字体；
  - 不用 `<foreignObject>`、外部 CSS、脚本或外链图片；箭头用 `<marker>`；
  - 文字必须手工核对宽度，不要压线或溢出方框。
- 配色统一：serving/主流程用蓝色系，码本/映射用琥珀色，训练期部件用绿色虚线框，反向/梯度路径用红色虚线，输入输出用 slate 灰。

## Markdown / LaTeX 规范

- 只用 GitHub Flavored Markdown（GFM）：标题、列表、表格、引用、围栏代码块、`<https://...>` 自动链接。
- 数学公式：
  - 行内公式写 `$...$`，`$` 内侧不要留空格；公式紧邻英文/数字时两侧留空格，紧邻中文标点时可直接贴。
  - 块级公式写 `$$` 且 `$$` **独占一行**，上下各留一个空行。
  - **不要在列表项内部放列 0 的 `$$` 块级公式**——GitHub 会把列表截断、后续文字错位。要么拆成普通段落，要么改成行内公式。
  - 表格单元格里禁止出现裸 `|`：用 `\mid`、`\lVert` / `\rVert`；行内代码里的 `|` 要写成 `\|`。
  - 用标准 LaTeX：`\le`、`\ge`、`\neq`、`\approx`、`\times`、`\tilde{}`、`\mathcal{}`、`\mathrm{}`；不要写 `<=`、`>=`、`!=` 或裸 Unicode 公式符号。
  - GitHub 数学渲染不允许 `\operatorname`、`\DeclareMathOperator`、`\newcommand`、`\def`、`\require`、`\href`、`\bbox` 等宏；`argmin`/`argmax` 等写成 `\mathrm{argmin}_j` 或 `\mathop{\mathrm{argmin}}_j`（`lint_notes.py` 会拦截）。
  - 公式优先用 `$$` 块或 `$...$`，不要塞进代码围栏；代码围栏只放真正的代码/命令。
- 换行与段落：
  - 段落之间恰好一个空行；不要在正文里用 `<br>` 强行换行。
  - 列表项之后的续行至少缩进 2 个空格；子项缩进 2–3 个空格与父项对齐。
  - 引用块每行都以 `>` 开头；引用块内也可以放公式。
  - 表格前后各留一个空行，表头与分隔行 `|---|---|` 列数一致。
  - 表格列数尽量 ≤ 6；超过时拆表或改成列表。
- 文本：
  - 正文里慎用 `<`、`>` 裸符号，必要时写 `&lt;`、`&gt;`。
  - 中文与英文/数字之间保留半角空格；术语首次出现给英文原文。
  - 不写“未经验证”的数字；引用原文时标出来源（节/式/图/表）。
- 索引：
  - 新增论文笔记后同步更新 `papers/README.md`（总表 + 按主题分类）以及根目录 `README.md` 的“论文笔记”表。
  - 模板在 `templates/paper-note-template.md`，保持与本文规范一致。

## 写作约定（笔记内容）

每篇论文笔记包含：元信息、TL;DR / 一句话总结、问题与背景、方法与数据流、训练目标、实验（离线/线上）、批判性评估（有价值的点 / 存疑点 / 相关工作）、可迁移 Takeaway、关键术语、原文重要图表、延伸阅读。个人解读标注“评”，与原文事实分开。

## Git 工作流

- 不直接改 `main`；在任务分支上提交并推送，用 PR 合并。
- 提交信息用中文或英文的简洁祈使句（如 `docs: 重写 VQ-VAE 笔记并改用 SVG 图表`）。
- 提交前确认 `preview/`、`__pycache__/` 等生成物没有被 `git add`。
