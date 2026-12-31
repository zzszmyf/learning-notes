# VQ-VAE (Neural Discrete Representation Learning) 阅读笔记

> 把 VAE 的连续隐变量换成"最近邻查表"的离散码本——现代生成式 AI token 化的起点

## 元信息

| 项 | 内容 |
|---|---|
| 标题 | Neural Discrete Representation Learning |
| 作者 | Aaron van den Oord, Oriol Vinyals, Koray Kavukcuoglu（DeepMind） |
| arXiv | [1711.00937v2](https://arxiv.org/abs/1711.00937)（v1 2017-11-02；v2 2018-05-30） |
| 发表 | NeurIPS 2017（第 31 届 NIPS，Long Beach；pp. 6306–6315） |
| 篇幅 | arXiv v2 共 11 页：正文 8 页、参考文献 2 页、附录 A.1 1 页 |
| 阅读日期 | 2027-01-01（本次按 arXiv:1711.00937v2 PDF 逐节重核） |
| 关键词 | vector quantization, discrete latent, codebook, straight-through estimator, posterior collapse |

> 说明：本笔记中标注"评"的内容是个人解读；其余事实、数字和图号均按 arXiv v2 原文核对，并尽量给出原文所在节/式/图。

## 一句话总结

VQ-VAE 用可学习的离散码本替代连续瓶颈：encoder 输出 $z_e(x)$ 后做最近邻量化得到 $z_q(x)$，用 straight-through estimator 把 decoder 的梯度原样复制回 encoder，再用 codebook loss + commitment loss 训练码本；训练完成后，再在离散 latent 上单独拟合自回归先验（图像用 PixelCNN，原始音频用 WaveNet）。在 CIFAR-10 上它以 **4.67 bits/dim** 接近连续 VAE 的 **4.51 bits/dim**（论文称这是首个挑战连续 VAE 性能的离散隐变量模型），并在语音实验里无监督得到与音素高度相关的离散码。

## 1. 问题与背景

### 1.1 为什么要离散隐变量

- 语言天然离散；语音通常表示为符号序列；图像也常能被语言简洁描述（原文 §1）。
- 离散表示天然适合复杂推理、规划和预测学习（原文举例："if it rains, I will use an umbrella"）。
- 已有强大的自回归模型可以建模离散变量分布（原文引 WaveNet [37]），但还需要先学到一个**离散且有意义**的 latent 表示。
- 论文的目标：在优化最大似然的同时，让 latent 空间保留数据的重要特征，而不是把容量花在局部噪声和不可察觉的细节上。

### 1.2 已有离散隐变量方法为什么不够

| 方法 | 原文描述的思路 | 原文指出的问题 |
|---|---|---|
| NVIL（Mnih & Gregor 2014 [27]） | 单样本目标优化变分下界 + 多种方差缩减技巧 | 仍是单样本目标，梯度方差大 |
| VIMCO（Mnih & Rezende 2016 [28]） | 多样本目标（本文对比时用 50 个样本） | 未能缩小与连续 VAE 的差距 |
| Concrete / Gumbel-softmax（Maddison et al. 2016 [25]；Jang et al. 2016 [19]） | 连续松弛 + 温度退火，训练初期低方差但有偏，后期无偏但高方差 | 同上；且多在 MNIST 等小数据集、隐变量维度很小（如 < 8）的设定下评测 |
| Soft-to-hard VQ（Agustsson et al. 2017 [1]） | 先训自编码器，再对 encoder 激活做向量量化，最后用小学习率做 soft-to-hard 松弛微调 | **本文作者**实测无法从头用 soft-to-hard 松弛训练：decoder 总能把连续松弛"反演"掉，导致量化没有真正发生 |

原文还指出：上述方法都没有缩小与连续 VAE（可用高斯重参数化、梯度方差低得多）的性能差距；并且大多数方法的评测停留在 MNIST 这类较小数据集、latent 维度很小（例如低于 8）的设定（§2）。

另外，VAE 在搭配强大自回归 decoder 时容易出现 **posterior collapse**（latent 被忽略）。VQ-VAE 用确定性 one-hot 后验 + 均匀先验（KL 为常数 $\log K$）绕开了这一问题（§3.1–3.2）。

## 2. 方法

### 2.1 整体数据流

```mermaid
flowchart LR
    X["输入 x<br/>(图像/音频/视频)"] --> E["Encoder<br/>z_e(x)"]
    E --> Q["最近邻查表<br/>k = argmin_j ‖z_e - e_j‖"]
    C[("Codebook<br/>K×D 码字表")] --> Q
    Q --> ZQ["量化后 z_q(x) = e_k"]
    ZQ --> D["Decoder → x̂"]
    Q -.->|离散索引 k| P["自回归先验<br/>PixelCNN / WaveNet<br/>(训完单独拟合)"]
    P -.->|采样| ZQ
```

两阶段训练：先训 VQ-VAE（encoder + 码本 + decoder，先验固定为均匀），训完再在离散 latent 上**单独拟合一个自回归先验**用于生成。原文 §3.3 明确说先验与 VQ-VAE 联合训练"left as future research"。

### 2.2 离散潜变量与向量量化

- 码本 $e \in \mathbb{R}^{K \times D}$：原文定义 $K$ 为离散 latent 空间大小（一个 $K$-way categorical），$D$ 为每个 embedding 向量 $e_i$ 的维度；共有 $K$ 个码字 $e_i \in \mathbb{R}^D$，$i \in \{1,\dots,K\}$（§3.1）。
- **原文没有给出 $D$ 的具体数值**。$K$ 也只在部分实验的正文里写明：ImageNet $K=512$（§4.2）；VCTK 的 "discrete space is 512-dimensional" 指 $K=512$（§4.3，即 512 路 categorical）；音素对齐实验是 128 个可能 latent 值，即 $K=128$（§4.3）；二级 VQ-VAE 的 3 个 latent 各自 $K=512$（§4.2）。DM Lab 正文只说 "repeat the same experiment"，没有单独写 $K$；CIFAR-10 只说 varying $K$，没有给具体值。§4.1 反复出现的 "256 hidden units" 是卷积/residual block 的通道宽度，不是 $D$。
- 注意术语：原文在 §4.3 把离散空间大小称为 "512-dimensional" / "128-dimensional" discrete space，即 "512/128 维 categorical"，**不要与码字向量维度 $D$ 混淆**。
- 后验是确定性 one-hot（原文式 1）：

$$
q(z = k \mid x) =
\begin{cases}
1 & \text{if } k = \operatorname{argmin}_j \lVert z_e(x) - e_j \rVert_2, \\
0 & \text{otherwise.}
\end{cases}
$$

- 量化即查表（原文式 2）：

$$
z_q(x) = e_k, \qquad \text{where } k = \operatorname{argmin}_j \lVert z_e(x) - e_j \rVert_2
$$

- 训练时先验固定为均匀分布；原文据此把 ELBO 中的 KL 项看作常数 $\log K$ 并忽略（§3.1–3.2）。因此模型虽然以 VAE/ELBO 的形式表述，但 $q(z \mid x)$ 是确定性 one-hot，训练时没有采样和连续松弛；**评**：它更像"带学习式向量量化瓶颈的自编码器 + 码本"。
- latent 是 field：原文说语音、图像、视频分别用 1D、2D、3D latent feature space（§3.1）；§3.2 给出的具体配置是 ImageNet 用 $32 \times 32$ 个 latents（§4.2 写作 $32 \times 32 \times 1$），CIFAR-10 用 $8 \times 8 \times 10$（共 640 个 latents）。

### 2.3 训练：三项损失 + straight-through

量化（式 2 的 argmin 查表）没有定义真正的梯度。VQ-VAE 采用类似 straight-through estimator [3] 的做法：前向把最近的码字 $z_q(x)$ 送给 decoder，反向把 decoder 输入处的梯度 $\nabla_z L$ 原样复制给 encoder 输出 $z_e(x)$。由于 encoder 输出和 decoder 输入共享同一个 $D$ 维空间，这个梯度能推动 encoder 改变输出，从而在下一次前向时被分配到不同的码字（§3.2，Figure 1 右）。**评**：工程上常写成 $z_q(x) = z_e(x) + \mathrm{sg}[z_q(x) - z_e(x)]$（原文没有写出这个等价公式）。

原文总损失（式 3）：

$$
\mathcal{L} = \log p(x \mid z_q(x)) + \lVert \mathrm{sg}[z_e(x)] - e \rVert_2^2 + \beta \, \lVert z_e(x) - \mathrm{sg}[e] \rVert_2^2
$$

三项的归属与更新对象（原文 §3.2 明确说明，下游实现注意不对称性）：

| 损失项 | 原文中的更新对象 | 为什么 |
|---|---|---|
| 重构 $\log p(x \mid z_q(x))$ | decoder 优化第一项；encoder 经 straight-through 也获得该项梯度 | 码本在 straight-through 路径上拿不到重构梯度 |
| codebook loss $\lVert \mathrm{sg}[z_e(x)] - e \rVert_2^2$ | 只更新码本 $e$ | 用 VQ 目标把码字 $e_i$ 拉向 encoder 输出 $z_e(x)$ |
| commitment loss $\beta \lVert z_e(x) - \mathrm{sg}[e] \rVert_2^2$ | 只更新 encoder | embedding 空间体积无约束，若码本训练跟不上 encoder，$z_e$ 会任意增长；该项让 encoder "承诺"所选码字 |

- 原文说结果对 $\beta$ 在 0.1–2.0 范围内不敏感，所有实验取 $\beta = 0.25$，并补充这通常取决于重构损失的尺度（§3.2）。
- 当有 $N$ 个离散 latents 时，损失形式不变，只是 k-means 和 commitment 项对 $N$ 个 latent 取平均（§3.2）。

**似然如何计算（§3.2 末）**：完整模型为

$$
\log p(x) = \log \sum_k p(x \mid z_k)\, p(z_k)
$$

因为 decoder 是在 $z = z_q(x)$（MAP 推断）上训练的，原文认为收敛后它不应再给 $z \neq z_q(x)$ 的 $p(x \mid z)$ 分配概率质量，于是近似为 $\log p(x) \approx \log\left[p(x \mid z_q(x))\,p(z_q(x))\right]$；由 Jensen 不等式还可写成下界 $\log p(x) \geq \log\left[p(x \mid z_q(x))\,p(z_q(x))\right]$。原文这两处排版为 `log p(x) ≈ log p(x|z_q(x)) p(z_q(x))`（少了一层括号/加号，按上下文应理解为乘积整体取 log 或两项相加；PDF 原文如此）。所以 §4.1 报的所有数字都是**似然下界**——原文明确写了 "All reported likelihoods are lower bounds"。

**Appendix A.1 的 EMA 码本更新**：codebook loss 的闭式最优解是最近邻集合的均值（K-means 的更新，附录式 4–5 及其后）：

$$
e_i = \frac{1}{n_i} \sum_j^{n_i} z_{i,j}
$$

minibatch 下不能直接用该式，原文给出指数滑动平均的在线版本（式 6–8）：

$$
N_i^{(t)} := \gamma N_i^{(t-1)} + (1-\gamma)\, n_i^{(t)}
$$

$$
m_i^{(t)} := \gamma m_i^{(t-1)} + (1-\gamma) \sum_j z_{i,j}^{(t)}
$$

$$
e_i^{(t)} := \frac{m_i^{(t)}}{N_i^{(t)}}
$$

其中 $\gamma$ 是 0 到 1 之间的值，原文说实践中 $\gamma = 0.99$ 效果良好。**§3.2 明确注明 EMA "not used for the experiments in this work"**——它只出现在附录 A.1。

## 3. 两阶段训练配方

1. **阶段一：训 VQ-VAE**（encoder + 码本 + decoder，先验固定均匀）。§4.1 给出的 CIFAR-10 配置：
   - encoder：2 层 stride-2 卷积（窗口 $4 \times 4$），接 2 个 residual $3 \times 3$ block（实现为 ReLU → 3×3 conv → ReLU → 1×1 conv），所有层 256 hidden units；
   - decoder：同样 2 个 residual $3 \times 3$ block，接 2 层 stride-2 转置卷积（窗口 $4 \times 4$）；
   - Adam 优化器，学习率 $2\times 10^{-4}$，batch size 128，训练 250,000 步后评估。
2. **阶段二：拟合先验**（§3.3）。在冻结的离散 latent 上训练自回归分布 $p(z)$：
   - 图像：PixelCNN；由于只有 1 个通道（不是颜色的 3 通道），只需 spatial mask，容量与 PixelCNN 原论文所用相近（§4.2）。
   - 原始音频：WaveNet（§3.3）。

生成时先在 latent 空间用先验采样（ancestral sampling），再由 decoder 解码到数据空间。**评**：这个"自编码器先离散化、自回归先验后建模全局结构"的分工，后来成为 DALL·E 的 dVAE + transformer、TIGER 的 Semantic ID + T5 decoder 等路线的重要原型。

## 4. 实验

### 4.1 CIFAR-10：与连续 VAE 对比（bits/dim，越低越好）

| 模型 | NLL（bits/dim，原文注明均为似然下界） |
|---|---|
| 连续 VAE | 4.51 |
| **VQ-VAE** | **4.67** |
| VIMCO（50 样本） | 5.14 |

原文还给出参考：其连续 VAE 数字与已发表的深卷积 VAE（Gregor et al., *Towards Conceptual Compression* [13]）的 4.54 bits/dim 相当（§4.1）。**注意：论文全文没有编号表格，以上数字直接写在 §4.1 正文里。**

原文结论：VQ-VAE 是当时"使用离散隐变量的模型中第一个挑战连续 VAE 性能的模型"（first among those using discrete latent variables which challenges the performance of continuous VAEs），并非声称超过连续 VAE。

### 4.2 图像与视频

- **ImageNet（§4.2）**：$128 \times 128 \times 3$ 图像压到 $z = 32 \times 32 \times 1$ 离散空间（$K=512$），比特压缩约

$$
\frac{128 \times 128 \times 3 \times 8}{32 \times 32 \times 9} \approx 42.6
$$

  （输入按 8 bit/像素计；latent 每格是 9 bit 码索引）。Figure 2 的左图/右图分别是原图和重构；原文说重构只比原图略糊，并指出可以把像素级 MSE 换成更感知的损失（如 GAN [12]），但留作 future work。PixelCNN 先验在离散 $32 \times 32 \times 1$ latent 上训练，容量花在全局结构而非像素级低层统计；采样见 Figure 3。
- **DeepMind Lab（§4.2）**：$84 \times 84 \times 3$ 帧压到 $21 \times 21 \times 1$ latent，重构几乎与原图相同（nearly identical）；在该 latent 上训 PixelCNN 先验，采样见 Figure 4。
- **二级 VQ-VAE（§4.2）**：在上述 $21 \times 21 \times 1$ latent 之上再训一个第二级 VQ-VAE（其 decoder 为 PixelCNN）。原文指出这种"强 decoder + 小 latent"的设置通常会让 VAE 发生 posterior collapse，但 VQ-VAE 的 latents 仍被有意义地使用：第二级只用 **3 个 latent 变量**（各自 $K=512$、各自独立的 embedding 空间）建模整幅图，因此整幅图被压到 $3 \times 9 = 27$ bit（少于一个 float32），不可能完美重构；Figure 5 展示从离散全局码重构的结果（保留场景纹理、房间布局、近处墙壁等，但不逐像素存储，纹理由 PixelCNN 程序化生成）。
- **视频（§4.4）**：DeepMind Lab 动作条件生成。**Figure 7 的输入是前 6 帧**，随后按动作序列生成 **10 帧**（上排重复 "move forward"，下排重复 "move right"）。整个视频序列的生成都只在 latent 空间完成：先用先验模型 $p(z_1,\dots,z_T)$ 生成所有 latent，再用确定性 decoder 一次性映射回像素空间，局部几何保持正确；原文还提到无条件（不给动作）训练也得到类似结果，因篇幅未展示。

### 4.3 音频：最有说服力的一组实验

- **VCTK（109 说话人，§4.3）**：encoder 为 6 层 stride-2 卷积（窗口 4），latent 比原始波形小 **64×**；latents 是 1 个 feature map，离散空间为 **$K=512$**（原文 "512-dimensional" 指 512 路 categorical）；decoder 同时以 latent 和说话人 one-hot embedding 为条件。
- **内容与说话人解耦**：64× 压缩下波形不可能逐样本完美重构；Figure 6 从左到右是**原波形 / 同 speaker-id 重构 / 不同 speaker-id 重构**，三者文本内容相同，但波形和韵律不同。原文据此称模型无监督学到了对低层特征不变、只编码语音内容的高层抽象空间（Figure 6 是波形图，不是频谱图）。
- **Speaker conversion**：把说话人 A 的 latent 用说话人 B 的 speaker-id 解码，得到"B 的声音说 A 的内容"；说明编码表示把说话人特定信息分离了出去。
- **无条件生成**：在 LibriSpeech（460 说话人）上训练，离散空间分辨率比波形小 **128×**；先验在 40,960 个波形步（2.56 秒）的块上训练，对应 320 个 latent 步。原文称即使是当时最好的语音模型（如原始 WaveNet [37]）采样也像咿呀学语（babbling），而 VQ-VAE 的采样包含清晰的词和半个句子，并据此称其无监督学到了一个初步的**音素级语言模型**（rudimentary phoneme-level language model）。
- **音素对齐验证（§4.3）**：原文写的是 "With a 128-dimensional discrete space that runs at **25 Hz (encoder downsampling factor of 640)**"——即 **$K=128$ 个可能 latent 值，运行在 25 Hz，encoder 下采样 640×**（不要把 25 Hz 和 640× 写反；640 Hz / 25× 是错的）。方法：把 128 个 latent 值各自映射到 41 个音素之一（取条件最可能的音素），41 路分类准确率 **49.3%**；作为对照，"random latent space" 的基线是 **7.2%**（原文括号注明为 prior most likely phoneme，即总是预测先验最高频音素）。原文脚注补充：encoder/decoder 对可以让某个离散 latent 的含义依赖序列中前面的 latent（如 bi/tri-gram，并因此获得更高压缩），所以更高级的音素映射还能得到更高准确率。结论：这些无监督离散码是与音素密切相关的高层语音描述子。

## 5. 批判性评估

### 5.1 真正有价值的点

1. **训练配方极简**（评）：没有 REINFORCE、没有 Gumbel 退火、没有多采样方差缩减技巧，就是最近邻查表 + straight-through + 两个 L2 项；原文也强调模型简单、训练无大方差。
2. **结构化规避 posterior collapse**（评 + 原文 §3.1/§4.2）：确定性 one-hot 后验配合均匀先验使 KL 恒为 $\log K$；二级 VQ-VAE 用 3 个 latent（27 bit）建模整图时 latents 仍被有意义使用，是原文给出的直接实验证据。
3. **"压缩掉局部噪声、把容量留给全局结构"的论证干净**（评 + 原文 §1/§4.2）：42.6× 图像压缩及音频 64×/128× 压缩下重构仍保留语义，支撑"重要特征通常横跨输入空间很多维"的论点。
4. **音素结果是标志性无监督表征结果**（评）：49.3% 对 7.2% 基线的对照简单但有说服力；原文措辞是 "closely related to phonemes"，并明确把结论限定为初步的音素级语言模型。
5. **架构可缩放**（评）：量化瓶颈与具体模态无关，encoder/decoder 可换卷积、膨胀卷积等结构；论文本身已在图像（卷积）和音频（类 WaveNet 的膨胀卷积）上验证。

### 5.2 需要打问号的地方

1. **"接近"不等于"追平/超过"**：4.67 vs 4.51 bits/dim，离散仍差 0.16 bits/dim；原文的措辞是 "challenges / almost as good as"。
2. **码本坍缩/码本使用率论文没有处理**：实验未用 EMA，只在附录 A.1 给出 EMA 更新（原文还明确说未用于本文实验）；全文没有报告 codebook usage/perplexity。**(评)** 后续 VQ 实现普遍补上 EMA、死码重启、码本归一化等工程手段，这是原论文低估的实践坑。
3. **"VAE"名不副实**（评）：确定性后验 + 均匀先验，KL 恒为常数，训练中没有对 $z$ 的采样或变分推断；诚实的描述是"带学习式向量量化的自编码器"。原文自己也写明 $q(z \mid x)$ 是 deterministic、KL constant。
4. **两阶段训练是明显妥协**：原文明确把先验与 VQ-VAE 联合训练留作 future research；图像重构用像素级 MSE，原文也承认可用感知损失/GAN 但留作 future work。**(评)** 生成质量上限被阶段一的重构目标和阶段二独立先验共同限制，感知质量问题要到 VQGAN 等工作才系统解决。
5. **音素结论的证据强度有限**：49.3% 来自最简单的 1-to-1 latent→phoneme 映射，原文脚注也说更高级映射会更高；"学到语言"的证据主要是定性采样试听 + 粗对齐，原文用词是 "rudimentary"，不宜过度解读。
6. **评测规模有限**：定量 NLL 只在 CIFAR-10 上对比；ImageNet/DM Lab 没有定量指标，只有重构图和样本图；原文说 "We empirically evaluate this approximation in section 4"，但正文没有给出似然近似误差的单独定量表（**评**：只能确认报告的都是下界）。

### 5.3 与相关工作的关系

**原文引用的主要脉络（References 共 42 条）：**

- **自回归先验/decoder**：WaveNet [37]、PixelCNN [29, 38]、PixelVAE [15]、Variational Lossy Autoencoder [7]。
- **离散隐变量梯度估计**：NVIL [27]、VIMCO [28]、Concrete [25]、Gumbel-softmax [19]、straight-through estimator [3]。
- **神经压缩/向量量化**：Soft-to-hard VQ [1]（连续松弛退火）、Theis et al. [36]（标量量化做有损图像压缩）。
- **架构基础与序列模型**：VAE [23, 32] 及正态化流 [31, 10]、逆自回归后验 [22] 等。
- K-means 只在附录 A.1 作为 EMA 更新（在线 K-means）的背景提及，正文未给对应引用。

**后续影响（非原文内容，作为仓库引用链的延伸）：**

- **VQ-VAE-2**（Razavi et al. 2019）：多尺度层级码本，把样本质量推到与 GAN 竞争。
- **VQGAN**（Esser et al. 2021）：引入感知损失和对抗损失，把离散 token + transformer 用于高分辨率图像合成。
- **DALL·E**（Ramesh et al. 2021）：dVAE（VQ-VAE 的 Gumbel-softmax 软化版）把图像变成 token，再喂给 transformer 做文本到图像。
- **SoundStream**（2021）与 **EnCodec**（2022）：使用**残差量化（RVQ）**——逐级量化残差，音频压缩的工业标准。
- **RQ-Transformer**（Lee et al. 2022）：为 RVQ token 序列配合自回归 transformer，处理"每级一个 token"的生成顺序。
- **TIGER**（Rajput et al. 2023）：把 RQ-VAE 用于推荐 item，得到可生成的 Semantic ID。
- **Sona**（Yandex 2026）：本仓库 [Sona 笔记](sona-technical-report.md) 中的 tokenizer 使用残差 K-means 产 3 级 SID，属于同一思想脉络。

**评**：一句话，VQ-VAE 是"万物皆可 token"这条线的地基；但笔记中把后续工作归为"引用它的工作"时要注意，VQ-VAE 原文只包含 2017 年及之前的参考文献，上述后续工作是影响关系而非原文内容。

## 6. 可迁移的 Takeaway

1. **不可微操作用 straight-through 硬过**（评）：argmin 查表、top-k 离散化这类操作，"前向量化、反向复制梯度"足够粗糙但足够好用；原文作者实测 soft-to-hard 松弛从头训不起来（decoder 可反演连续松弛），而 straight-through 在初始实验里就工作良好。
2. **两个目标不一致的模块，用 stop-gradient 切开各训各的**：codebook loss 和 commitment loss 一侧各挂一个 sg，是后续多模块"手工梯度分配"设计的模板。
3. **压缩即抽象**：把 64×/128× 有损压缩强加给瓶颈，逼 latent 只保留跨维度的高阶结构（内容、音素、场景布局），低层噪声留给 decoder。
4. **离散化 + 自回归先验是可组合的生成配方**：表征学习和生成建模分开做、接口是离散 token；代价是两阶段的信息天花板与耦合损失（原文明确把联合训练留作 future work）。
5. **码本健康度是被原论文低估的坑**：复用 VQ 时务必监控 codebook usage/perplexity，实践中默认上 EMA 更新和死码重启。注意：**EMA 更新原论文附录 A.1 有给出但未用于实验**；死码重启等是后续实践补充，不是原论文内容。

## 7. 关键术语

| 术语 | 含义 |
|---|---|
| Codebook | 可学习的码字表 $e \in \mathbb{R}^{K \times D}$，含 $K$ 个 $D$ 维码字 |
| $K$ | 离散 latent 空间大小（$K$-way categorical）；原文 §4.3 的 "512/128-dimensional discrete space" 指这个 $K$ |
| $D$ | 每个码字向量的维度；原文未给出数值 |
| VQ (Vector Quantization) | 最近邻查表把连续向量映射到码字，经典信号压缩技术 |
| STE (Straight-Through Estimator) | 前向用量化值、反向把梯度当作恒等映射复制过去的梯度近似 |
| sg[·] (stop-gradient) | 前向恒等、反向零梯度的算子，用来冻结某一侧的参数更新 |
| Commitment loss | $\beta \lVert z_e(x) - \mathrm{sg}[e] \rVert_2^2$，约束 encoder 输出靠近其选中的码字 |
| Posterior collapse | 强 decoder 下 VAE 隐变量被忽略、KL→0 的失效模式 |
| EMA codebook update | 用滑动平均代替梯度更新码字，等价在线 K-means（附录 A.1，原文未用于实验） |
| RVQ (Residual Quantization) | 逐级量化残差的多级码本，VQ-VAE 思想的堆叠形态（后续工作） |
| 码本坍缩 / 死码 | 少数码吃掉全部使用量、其余码不再被更新的失效模式（原论文未讨论） |
| Perplexity / codebook usage | 码本使用分布的有效码数，码本健康度的核心监控指标（原论文未报告） |

## 8. 原文重要图表

- **Figure 1**：左：VQ-VAE 结构图；右：embedding space 可视化——encoder 输出 $z(x)$ 映射到最近点 $e_2$，红色梯度 $\nabla_z L$ 推动 encoder 改变输出，下一次前向的离散分配可能改变。
- **Figure 2**：左：ImageNet 原图（$128 \times 128 \times 3$）；右：VQ-VAE 从 $32 \times 32 \times 1$ latent space（$K=512$）的重构。
- **Figure 3**：ImageNet 上 PixelCNN 先验的采样（$128 \times 128$；从左到右依次为 kit fox、gray whale、brown bear、admiral、coral reef、alp、microwave、pickup）。
- **Figure 4**：在 DeepMind Lab 帧上训练的 PixelCNN 先验采样（$128 \times 128$）。
- **Figure 5**：上排原图，下排 2-stage VQ-VAE 用 3 个 latents（27 bits）的整图重构；由第一个 VQ-VAE 的 $21 \times 21$ latent 域上的第二个 PixelCNN 先验采样，再用标准 VQ-VAE decoder 解到 $84 \times 84$。
- **Figure 6**：左：原波形；中：同 speaker-id 重构；右：不同 speaker-id 重构。三者语音内容相同。
- **Figure 7**：前 6 帧输入模型，后续帧条件于动作生成；上排动作 "move forward"，下排 "move right"（正文说 initial 6 frames + 10 sampled frames）。
- **图号引用勘误**：§4.3 音频正文把波形对比图写作 "as shown in Figure 7"，但 Figure 7 是视频；按图序和 caption，音频波形图是 **Figure 6**（原文正文引用有误）。
- **全文没有编号表格**：CIFAR-10 的 NLL 对比（4.51 / 4.67 / 5.14）直接写在 §4.1 正文里，不存在 "Table 1"。
- **Appendix A.1**：EMA 码本更新（式 4–5 为 codebook loss 与按码字分组的 L2 目标，其后是闭式均值更新，式 6–8 为 EMA 更新公式）。

## 9. 延伸阅读

- VQ-VAE-2 (Generating Diverse High-Fidelity Images): <https://arxiv.org/abs/1906.00446>
- VQGAN (Taming Transformers for High-Resolution Image Synthesis): <https://arxiv.org/abs/2012.09841>
- DALL·E (Zero-Shot Text-to-Image Generation, dVAE): <https://arxiv.org/abs/2102.12092>
- SoundStream (An End-to-End Neural Audio Codec, RVQ): <https://arxiv.org/abs/2107.03312>
- EnCodec (High Fidelity Neural Audio Compression): <https://arxiv.org/abs/2210.13438>
- RQ-Transformer (Autoregressive Image Generation using Residual Quantization): <https://arxiv.org/abs/2203.01941>
- TIGER (Recommender Systems with Generative Retrieval, Semantic ID 源头): <https://arxiv.org/abs/2305.05065>
- 本仓库相关笔记：[Sona Technical Report](sona-technical-report.md) — 其 tokenizer 的残差 K-means 即本篇 RQ 思想的非学习变体
- WaveNet: <https://arxiv.org/abs/1609.03499>
- Gumbel-Softmax: <https://arxiv.org/abs/1611.01144>
- VIMCO: <https://arxiv.org/abs/1602.06725>
- Soft-to-hard VQ (Agustsson et al. 2017): <https://arxiv.org/abs/1704.00648>
- 官方音频样例: <https://avdnoord.github.io/homepage/vqvae/>
