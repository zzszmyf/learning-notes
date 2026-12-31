# VQ-VAE (Neural Discrete Representation Learning) 阅读笔记

> 把 VAE 的连续隐变量换成"最近邻查表"的离散码本——现代生成式 AI token 化的起点

## 元信息

| 项 | 内容 |
|---|---|
| 标题 | Neural Discrete Representation Learning |
| 作者 | Aaron van den Oord, Oriol Vinyals, Koray Kavukcuoglu（DeepMind） |
| arXiv | [1711.00937v2](https://arxiv.org/abs/1711.00937) |
| 发表 | NeurIPS 2017（NIPS 30，pp. 6306–6315）；v1 2017-11-02，v2 2018-05-30 |
| 篇幅 | 正文 9 页 + 参考文献 + 附录 A |
| 阅读日期 | 2027-01-01（本次依 arXiv v2 原文逐节核订） |
| 关键词 | vector quantization, discrete latent, codebook, straight-through estimator, posterior collapse |

## 一句话总结

VQ-VAE 把自编码器的连续瓶颈换成一个可学习的离散码本：encoder 输出就近查表成 codebook 条目，用 straight-through estimator 把 decoder 梯度复制回 encoder，再用 codebook loss + commitment loss 训练码本本身。这是第一个在 log-likelihood 上追平连续 VAE 的离散隐变量模型，并且配一个自回归先验（PixelCNN / WaveNet）之后，能从图像、语音、视频里无监督地学到"高阶离散结构"——语音实验里甚至无监督地涌现出音素级结构。

## 1. 问题与背景

### 1.1 为什么要离散隐变量

- 语言、语音（音素/符号序列）天然是离散的；图像也常可以用简短的语言描述。
- 离散表示更适合做推理、规划和预测学习（"下雨→带伞"这类组合式概括）。
- 强自回归 decoder（PixelCNN、WaveNet）已经很成熟，缺的是一个能喂给它们的**离散、压缩、有语义**的中间表示。

### 1.2 已有方法为什么不够

此前的离散隐变量 VAE 靠梯度估计器训练，都不理想：

| 方法 | 思路 | 问题 |
|---|---|---|
| NVIL（Mnih & Gregor 2014） | 单样本目标 + 一组方差缩减技巧 | 梯度方差大、收敛慢 |
| VIMCO（Mnih & Rezende 2016） | 多样本目标（本文对比时用 50 样本） | 计算贵，效果仍落后连续 VAE |
| Gumbel-softmax / Concrete（2016） | 连续松弛 + 温度退火逼近离散 | 前期低方差但有偏，后期无偏但高方差；评测多停留在 MNIST、隐变量维度很小（如 ≤ 8） |
| Soft-to-hard VQ（Agustsson et al. 2017） | 先训自编码器，再用可退火的连续松弛做向量量化、最后微调 | 作者实测这套松弛**从头训不起来**：decoder 总能把连续松弛"反演"掉，量化根本没发生 |

另外一个痛点是 **posterior collapse**：decoder 够强时，VAE 的隐变量会被整体忽略，ELBO 退化成纯 decoder 模型。VQ-VAE 的确定性 one-hot 后验天然绕开了这个问题。

## 2. 方法

### 2.1 整体数据流

```mermaid
flowchart LR
    X["输入 x<br/>(图像/音频/视频)"] --> E["Encoder<br/>z_e(x)"]
    E --> Q["最近邻查表<br/>k = argmin_j ‖z_e - e_j‖"]
    C[("Codebook<br/>K×D 码字表")] --> Q
    Q --> ZQ["量化后 z_q(x) = e_k"]
    ZQ --> D["Decoder → x̂"]
    Q -. "离散索引 k" .-> P["自回归先验<br/>PixelCNN / WaveNet<br/>(训完单独拟合)"]
    P -. "采样" .-> ZQ
```

关键的两段式：先训自编码器（码本 + encoder + decoder），训完再在离散 latent 上**单独拟合一个自回归先验**用来生成。先验和 VQ-VAE 不联合训练——作者明确说这是 future work。

### 2.2 向量量化：确定性后验 + 均匀先验

- 码本 $e \in \mathbb{R}^{K \times D}$：$K$ 个码字、每个 $D$ 维。论文明确给出的只有 $K$：ImageNet、DM Lab、音频实验都是 $K = 512$；**$D$ 的取值正文没有写**（CIFAR-10 实验里反复出现的 "256 hidden units" 是 residual block 的卷积宽度，不要误当成码字维度）。
- 后验是确定性 one-hot（原文式 1）：

$$
q(z = k \mid x) =
\begin{cases}
1 & \text{if } k = \operatorname{argmin}_j \lVert z_e(x) - e_j \rVert_2 \\
0 & \text{otherwise}
\end{cases}
$$

- 量化即查表（原文式 2）：$z_q(x) = e_k$，其中 $k = \operatorname{argmin}_j \lVert z_e(x) - e_j \rVert_2$。
- 训练时先验取均匀分布，ELBO 里的 KL 项恒为常数 $\log K$，直接忽略。**没有 KL 对抗、没有采样**——"变分"其实是名不副实的，本质是一个带离散瓶颈的自编码器。
- latent 是一个 field：语音 1D、图像 2D、视频 3D；ImageNet 用 $32 \times 32 \times 1$ 的 latent field，CIFAR-10 用 $8 \times 8 \times 10$。

### 2.3 训练：三项损失 + straight-through

量化（argmin 查表）几乎处处零梯度，VQ-VAE 用 straight-through estimator 硬扛：前向传量化值，反向把 decoder 输入处的梯度原样复制给 encoder 输出，实现上等价于把量化输出写成 $z_e(x) + \mathrm{sg}[\,z_q(x) - z_e(x)\,]$（前向取值不变，反向对 $z_e$ 求导恒等）。原文总损失（式 3）：

$$
\mathcal{L} = \log p(x \mid z_q(x)) + \lVert \mathrm{sg}[z_e(x)] - e \rVert_2^2 + \beta \, \lVert z_e(x) - \mathrm{sg}[e] \rVert_2^2
$$

三项各自的归属（注意不对称性）：

| 损失项 | 更新谁 | 为什么 |
|---|---|---|
| 重构 $\log p(x \mid z_q(x))$ | decoder（+ encoder 经 STE） | STE 路径上码本拿不到梯度 |
| codebook loss $\lVert \mathrm{sg}[z_e(x)] - e \rVert_2^2$ | 仅码本 | 码本没有别的学习信号 |
| commitment loss $\beta \lVert z_e(x) - \mathrm{sg}[e] \rVert_2^2$ | 仅 encoder | embedding 空间体积无约束会无限膨胀，必须让 encoder "承诺"它选的码字 |

作者报告 $\beta$ 从 0.1 到 2.0 结果都不敏感，实验统一用 $\beta = 0.25$。

**似然怎么算**（原文 3.2 末，笔记此前漏了这段）：完整模型 $\log p(x) = \log \sum_k p(x \mid z_k)\, p(z_k)$；decoder 是按 MAP 推断训的，收敛后不会给 $z \neq z_q(x)$ 留概率质量，于是 $\log p(x) \approx \log p(x \mid z_q(x))\, p(z_q(x))$；且由 Jensen 不等式该值是下界：$\log p(x) \geq \log p(x \mid z_q(x))\, p(z_q(x))$。所以 §4.1 报的所有数字都是**似然下界**——原文明确写了 "All reported likelihoods are lower bounds"。

**Appendix A.1 的 EMA 码本更新**：codebook loss 的最优解就是"最近邻集合的均值"（K-means 的闭式解 $e_i = \frac{1}{n_i} \sum_j z_{i,j}$），minibatch 下可用指数滑动平均在线逼近：

$$
N_i^{(t)} := \gamma N_i^{(t-1)} + (1 - \gamma) \, n_i^{(t)}
$$

$$
m_i^{(t)} := \gamma m_i^{(t-1)} + (1 - \gamma) \sum_j z_{i,j}^{(t)}, \qquad e_i^{(t)} := \frac{m_i^{(t)}}{N_i^{(t)}}
$$

其中 $\gamma = 0.99$。注意原文明说 EMA **没有用于本文实验**（"not used for the experiments in this work"），但这套更新后来成了几乎所有 VQ 实现的默认选项，因为直接梯度更新码本容易死码。

## 3. 两阶段训练配方

1. **阶段一：训 VQ-VAE**（encoder + 码本 + decoder，先验固定为均匀）。CIFAR-10 配置：2 层 stride-2 卷积（窗口 4×4）+ 2 个 residual block（ReLU → 3×3 conv → ReLU → 1×1 conv），全部 256 hidden units；Adam lr 2e-4，batch 128，250k 步。
2. **阶段二：拟合先验**。在冻结的离散 latent 上训自回归模型——图像用 PixelCNN（单通道，只需空间 mask），语音用 WaveNet。生成时先在 latent 空间采样，再用 decoder 解码。

这个"AE 先离散化、自回归先验后接管全局结构"的分工，就是后来 DALL·E 的 dVAE + transformer、TIGER 的 Semantic ID + T5 decoder 的原型。

## 4. 实验

### 4.1 CIFAR-10：离散追平连续（bits/dim，越低越好）

| 模型 | NLL（bits/dim，均为似然下界） |
|---|---|
| 连续 VAE | 4.51 |
| **VQ-VAE** | **4.67** |
| VIMCO（50 样本） | 5.14 |

注意：**论文全文没有编号表格**，这组数字直接写在 §4.1 正文里。作为参考，当时的深卷积 VAE（Gregor et al., *Towards Conceptual Compression*）报 4.54。

结论：第一个把"离散隐变量"做到和连续 VAE 同一量级的模型。

### 4.2 图像与视频

- **ImageNet**：$128 \times 128 \times 3$ 图像压到 $z = 32 \times 32 \times 1$ 离散 latent（$K = 512$），比特压缩约

$$
\frac{128 \times 128 \times 3 \times 8}{32 \times 32 \times 9} \approx 42.6
$$

（输入按 8 bit/像素计；latent 每格是一个 9 bit 的码索引）。重构只比原图略糊；原文也承认这里可以用感知损失/GAN 替代 MSE，留作 future work。PixelCNN 先验容量花在全局结构而不是像素级噪声上。
- **DM Lab**：$84 \times 84 \times 3$ → $21 \times 21 \times 1$，重构几乎和原图一致。
- **二级 VQ-VAE**：在 $21 \times 21 \times 1$ 之上再训一层（decoder 换成 PixelCNN），全图只压到 3 个 latent 变量（各 $K = 512$），共 $3 \times 9 = 27$ bit——不到一个 float32。这正是会把普通 VAE 打进 posterior collapse 的配置，VQ-VAE 的 latent 仍被有意义地使用（27 bit 的信息量摆在那里，模型确实无法完美重构，但保留的是全局结构）。
- **视频**：DM Lab 动作条件生成，输入前几帧 + 动作序列，采样 6 帧；**整个生成过程都在 latent 空间完成**（先验自回归出 latent 序列，最后用确定性 decoder 一次性解码），局部几何保持正确。

### 4.3 音频：最有说服力的一组实验

- **VCTK（109 说话人）**：encoder 为 6 层 stride-2 卷积（窗口 4），latent 比原始波形小 64×，离散空间 512 维；decoder 同时条件在 latent 和 speaker one-hot 上。
- **内容/音色解耦**：64× 压缩让波形级信息必然丢失，重构保留了文本内容但韵律改变——说明 latent 学到的是内容抽象层。
- **Speaker conversion**：用说话人 A 的 latent + 说话人 B 的 speaker embedding 解码，得到"B 的声音说 A 的话"。
- **无条件生成**：LibriSpeech 460 说话人、128× 压缩，先验在 40960 个波形步（2.56 秒 → 320 个 latent 步）上训练。同期最好的 WaveNet 无条件采样只有咿呀声（babbling），VQ-VAE 的采样**包含清晰的词和半个句子**——等于无监督学到了一个音素级的语言模型。
- **音素对齐验证**：128 维离散空间运行在 640 Hz（encoder 下采样 25×），把 128 个 latent 值一一映射到 41 个音素（取条件最可能的音素），41 分类准确率 **49.3%**（随机 latent 空间基线 7.2%）。原文脚注还说明：若允许 latent 依赖前序（bi/tri-gram），对齐还能更高。离散码确实是高阶语音描述子。

## 5. 批判性评估

### 5.1 真正有价值的点

1. **训练配方极简**：没有 REINFORCE、没有 Gumbel 退火、没有方差缩减技巧，就是查表 + STE + 两个 L2 项。"简单到不像 2017 年的离散隐变量方法"，这是它能被大规模复用的前提。
2. **绕开 posterior collapse 是结构性的**：确定性 one-hot 后验让强 decoder 无法忽略 latent，二级 VQ-VAE（27 bit 表达整幅图）是最直接的证据。
3. **"压缩掉局部噪声、把容量留给全局结构"的论证干净**：42.6× 压缩 + 音频 64×/128× 压缩下重构仍保留语义，支撑了"重要特征往往横跨输入空间很多维"的核心假设。
4. **音素涌现是无监督表征学习的标志性结果**：49.3% vs 7.2% 的对照设计简单但有说服力。
5. **架构可缩放**：encoder/decoder 换成任何架构（卷积、膨胀卷积）都成立，量化瓶颈是模态无关的。

### 5.2 需要打问号的地方

1. **"追平"其实没追平**：4.67 vs 4.51 bits/dim，离散仍差 0.16 bits/dim。说法是"first to challenge"，不是超过。
2. **码本坍缩问题论文完全没处理**：实验没用 EMA（只在附录提了一句），没有报告码本使用率/perplexity。"某几个码吃掉所有流量"是后来所有 VQ 实现都要补的坑（EMA、死码重启、l2 归一化码本都是后续工作补的）。
3. **"VAE"名不副实**：确定性后验 + 均匀先验，KL 恒为常数，推断和变分都没发生。诚实的名字是"带学习式向量量化的自编码器"。这不是贬义，但读的时候不要拿 ELBO 的直觉套它。
4. **两阶段训练是明显妥协**：先验不能反哺表征（作者自认 future work）；生成质量上限被阶段一的 MSE 重构锁死——没有感知损失/GAN，重构"略糊"就是天花板，这个洞要到 VQGAN（2021）才补上。
5. **音素结论的量级**：49.3% 的对齐用的是最简单的 latent→phoneme 映射，作者自己也说用 bi/tri-gram 会更高；"学到语言"的证据是定性的采样试听 + 这个粗对齐，不要过度解读。
6. **评测规模有限**：NLL 只在 CIFAR-10 上对比；ImageNet/DM Lab 没有定量指标，只有重构图和样本图。

### 5.3 与相关工作的关系：一条通往 Semantic ID 的线

向上看（它引用的）：

- **WaveNet**（van den Oord et al. 2016）— 语音自回归先验，也是 decoder 架构来源
- **PixelCNN**（van den Oord et al. 2016/2017）— 图像自回归先验
- **NVIL / VIMCO / Gumbel-softmax** — 被对比的离散隐变量估计器
- **Variational Lossy Autoencoder**（Chen et al. 2016）— "强 decoder + 弱 latent → posterior collapse"的观察来源
- **K-means / 向量量化经典** — 码本思想的直系祖先

向下看（引用它的，也就是这篇笔记在仓库里的位置）：

- **VQ-VAE-2**（Razavi et al. 2019）：多尺度层级码本，把样本质量推到与 GAN 竞争；EMA 码本 + 死码重启成为标配。
- **VQGAN**（Esser et al. 2021）：加感知损失 + 对抗损失，l2 归一化码本防坍缩——"图像 token 化"从此定型。
- **DALL·E**（Ramesh et al. 2021）：dVAE 就是 VQ-VAE 的软化版，token 喂 transformer 做文本到图像。
- **SoundStream / EnCodec**（2021）：**残差量化（RVQ）**——第一级量化残差再喂第二级，VQ-VAE 的多级堆叠形态，音频压缩的工业标准。
- **RQ-Transformer**（Lee et al. 2022）：给 RVQ token 序列配自回归 transformer，处理"每级一个 token"的生成顺序。
- **TIGER**（Rajput et al. 2023，[仓库笔记背景里的 Semantic ID 源头](sona-technical-report.md)）：把 RQ-VAE 用于**推荐 item**——item 内容 embedding 经 RQ-VAE 得到 Semantic ID，生成式推荐从此有了"可生成的 item token"。
- **Sona**（Yandex 2026）：tokenizer 用残差 K-means（RQ 的非学习版近亲）产 3 级 SID，整条链的源头就是这篇 2017 年的码本查表。

一句话：**VQ-VAE 是"万物皆可 token"的地基**——图像（VQGAN/DALL·E）、音频（SoundStream/AudioLM）、推荐（TIGER/Sona）三条线都从这 9 页纸出发。

## 6. 可迁移的 Takeaway

1. **不可微操作用 STE 硬过**：argmin 查表、top-k 离散化这类操作，"前向量化、反向复制梯度"足够粗糙但足够好用，比精心设计的松弛（soft-to-hard、Gumbel 退火）在工程上更稳。
2. **两个目标不一致的模块，用 stop-gradient 切开各训各的**：codebook loss 和 commitment loss 一侧各挂一个 sg，这是所有多模块"手工梯度分配"设计的模板。
3. **压缩即抽象**：把 64×/128× 有损压缩强加给瓶颈，逼着 latent 只保留跨维度的高阶结构（内容、音素、物体），low-level 噪声留给 decoder。这个"capacity squeeze"思路可以直接搬到特征工程上。
4. **离散化 + 自回归先验是可组合的生成配方**：表征学习和生成建模分开做、接口是离散 token——比端到端联合训练稳定得多，代价是两阶段的信息天花板。
5. **码本健康度是被原论文低估的坑**：复用 VQ 时务必监控 codebook usage/perplexity，默认上 EMA 更新和死码重启（这两条都是后续实践、不是原论文内容）。

## 7. 关键术语

| 术语 | 含义 |
|---|---|
| Codebook | 可学习的码字表 $e \in \mathbb{R}^{K \times D}$，$K$ 个 $D$ 维码字 |
| VQ (Vector Quantization) | 最近邻查表把连续向量映射到码字，经典的信号压缩技术 |
| STE (Straight-Through Estimator) | 前向用量化值、反向把梯度当作恒等映射复制过去的梯度近似 |
| sg[·] (stop-gradient) | 前向恒等、反向零梯度的算子，用来冻结某一侧的参数更新 |
| Commitment loss | $\beta \lVert z_e(x) - \mathrm{sg}[e] \rVert_2^2$，约束 encoder 输出靠近其选中的码字 |
| Posterior collapse | 强 decoder 下 VAE 隐变量被忽略、KL→0 的失效模式 |
| EMA codebook update | 用滑动平均代替梯度更新码字，等价在线 K-means |
| RVQ (Residual Quantization) | 逐级量化残差的多级码本，VQ-VAE 思想的堆叠形态 |
| 码本坍缩 / 死码 | 少数码吃掉全部使用量、其余码不再被更新的失效模式 |
| Perplexity / codebook usage | 码本使用分布的有效码数，码本健康度的核心监控指标 |

## 8. 原文重要图表

- Figure 1：VQ-VAE 结构图（左：前向数据流；右：梯度流向与三项损失的归属）
- Figure 2/3：ImageNet $32 \times 32 \times 1$ 重构 / PixelCNN 先验采样
- Figure 4：DM Lab latent 先验采样解码
- Figure 5：二级 VQ-VAE 从 27 bit 全局码重构 DM Lab 帧
- 音频频谱对比图（VCTK 重构，内容保留、韵律改变）与视频生成序列图：按图序前者为 Figure 6、后者为 Figure 7——但 arXiv v2 的音频节正文把频谱图也引作 "Figure 7"，与视频节冲突，引用有误
- **全文没有编号表格**：CIFAR-10 的 NLL 对比（4.51 / 4.67 / 5.14）直接写在 §4.1 正文里
- Appendix A.1：EMA 码本更新（式 4–8）

## 9. 延伸阅读

- VQ-VAE-2 (Generating Diverse High-Fidelity Images): <https://arxiv.org/abs/1906.00446>
- VQGAN (Taming Transformers for High-Resolution Image Synthesis): <https://arxiv.org/abs/2012.09841>
- DALL·E (Zero-Shot Text-to-Image Generation, dVAE): <https://arxiv.org/abs/2102.12092>
- SoundStream (An End-to-End Neural Audio Codec, RVQ): <https://arxiv.org/abs/2107.03312>
- RQ-Transformer (Autoregressive Image Generation using Residual Quantization): <https://arxiv.org/abs/2203.01941>
- TIGER (Recommender Systems with Generative Retrieval, Semantic ID 源头): <https://arxiv.org/abs/2305.05065>
- 本仓库相关笔记：[Sona Technical Report](sona-technical-report.md) — 其 tokenizer 的残差 K-means 即本篇 RQ 思想的非学习变体
- WaveNet: <https://arxiv.org/abs/1609.03499>
- Gumbel-Softmax: <https://arxiv.org/abs/1611.01144>
- VIMCO: <https://arxiv.org/abs/1602.06725>
- 官方音频样例: <https://avdnoord.github.io/homepage/vqvae/>
