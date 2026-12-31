# 论文笔记索引

| 日期 | 论文 | 主题 | 笔记 |
|---|---|---|---|
| 2026-11-05 | Sona Technical Report | 生成式推荐 / Yandex Music | [阅读笔记](sona-technical-report.md) |
| 2027-01-01 | VQ-VAE (Neural Discrete Representation Learning) | 离散表征 / 生成式模型 | [阅读笔记](vq-vae.md) |

## 按主题

### 生成式推荐

- [Sona Technical Report](sona-technical-report.md) — 单模型替换 15+ 路召回 + 粗排 + 精排，Yandex Music 线上 A/B

### 离散表征学习

- [VQ-VAE](vq-vae.md) — 码本 + straight-through 的离散瓶颈，Semantic ID / token 化的技术源头（VQ-VAE → RVQ → TIGER → Sona）

## 图表资源

- [Sona 整体架构](assets/sona-overview.svg)
- [Sona 在线训练闭环](assets/sona-online-training.svg)
- [VQ-VAE 架构与两阶段训练](assets/vq-vae-architecture.svg)

> 图表统一使用 `papers/assets/` 下的独立 SVG，不使用 Mermaid；新增/修改后按 [`CLAUDE.md`](../CLAUDE.md) 渲染 HTML 并截图目检。
