# Learning Notes

个人学习笔记。主要关注：

- **推荐系统**：生成式推荐、语义 ID、召回/排序、序列建模
- **搜索与广告**：点击模型、Learning to Rank、拍卖与定价
- **ML 系统**：训练/推理基础设施、在线学习、A/B 实验

## 论文笔记

| 日期 | 主题 | 笔记 |
|---|---|---|
| 2026-11-05 | 生成式推荐 / Yandex Music | [Sona Technical Report](papers/sona-technical-report.md) |
| 2027-01-01 | 离散表征 / 生成式模型 | [VQ-VAE](papers/vq-vae.md) |

## 目录结构

```
.
├── papers/                       # 论文阅读笔记
│   ├── README.md                 # 论文索引
│   ├── assets/                   # 独立 SVG 图表
│   ├── sona-technical-report.md  # Sona Technical Report
│   └── vq-vae.md                 # VQ-VAE
├── templates/
│   └── paper-note-template.md    # 论文笔记模板
├── scripts/                      # 渲染、截图与 lint 脚本
├── CLAUDE.md                     # 写作与渲染规范
└── README.md
```

## 笔记约定

每篇论文笔记尽量包含：

1. **元信息**：标题、团队、arXiv/DOI、版本、阅读日期
2. **TL;DR**：三句话以内说清楚做了什么、结果如何
3. **方法与关键设计**：能复述出数据流
4. **实验与数字**：只记关键结果，保留原文口径
5. **批判性评估**：哪些是真贡献、哪些要打问号
6. **延伸阅读**：同一条研究线的其他论文

### 图表：用 SVG，不用 Mermaid

所有架构图 / 流程图放在 `papers/assets/`，正文用相对路径引用：

```markdown
![架构图的中文描述](assets/my-paper-architecture.svg)
```

SVG 规范、Markdown / LaTeX 渲染注意事项见 [`CLAUDE.md`](CLAUDE.md)。

### 写完必看：渲染 → 截图 → 目检

```bash
python3 scripts/lint_notes.py
python3 scripts/render_notes.py papers/vq-vae.md
bash scripts/screenshot_doc.sh papers/vq-vae.md
```

渲染产物在 `preview/`（不提交），逐屏检查公式、换行、表格与 SVG 后再提交。

## License

MIT，除非文件内另有说明。
