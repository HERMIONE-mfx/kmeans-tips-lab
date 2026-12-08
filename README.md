# K-means 实验：餐厅消费分群

> 人工智能导论 · 第 5 章「机器学习实验室」课后实践（非神经网络 / 深度学习方向）

**GitHub 仓库：** <https://github.com/HERMIONE-mfx/kmeans-tips-lab>

## 这个项目做了什么

- 用 **Python 标准库从零实现 K-means 聚类**（随机初始化 + K-means++ 初始化）。
- 在 **244 条真实餐厅账单记录**上做无监督分群，用肘部法、轮廓系数和多次重启评估模型。
- 提供一个**单文件、可交互的浏览器 Playground**：拖动 K、初始化方式、随机种子，单步或自动播放「分配 → 更新中心」过程；支持中心平滑移动动画与轨迹、横纵轴特征切换、播放速度调节、决策区域开关、悬停查看样本详情、K 快捷切换与 inertia 收敛曲线。
- 完整实验过程与心得写在 [`实验报告.md`](实验报告.md)；同时提供 Word 版 [`实验报告.docx`](实验报告.docx)（含 7 张图片、表格与页眉页码），方便直接提交或打印。

## 目录结构

```
kmeans-tips-lab/
├── 实验报告.md              # 完整实验文档（Markdown 版）
├── 实验报告.docx            # 同一份报告的 Word 版（含截图、表格、页眉页码）
├── README.md                # 本文件
├── requirements.txt         # 仅绘图需要 matplotlib；核心算法零依赖
├── data/tips.csv            # 真实餐厅账单数据（244 条）
├── src/
│   ├── kmeans.py            # K-means 核心：初始化、分配、更新、inertia、轮廓系数
│   ├── data_utils.py        # CSV 读取与 z-score 标准化
│   └── evaluate.py          # k 扫描、簇画像、初始化稳定性
├── run_experiment.py        # 一键运行实验，输出 results/ 下的指标与图片
├── build_web.py             # 把 CSV 嵌入网页，生成离线可用的 index.html
├── web/index.html           # 交互式 Playground（双击即可打开）
├── tests/test_kmeans.py     # 算法单元测试
├── results/                 # metrics.json / metrics.csv / 簇画像 / 图表
└── screenshots/             # 项目运行截图
```

## 快速开始

```bash
# 1) 运行完整实验（生成结果图表与指标）
python3 run_experiment.py

# 2) 单元测试
python3 -m unittest discover -s tests -v

# 3) 重新生成离线网页（修改 data/tips.csv 后执行）
python3 build_web.py

# 4) 打开 web/index.html，即可在浏览器里调参观察聚类过程
```

> Windows 下可把 `python3` 换成 `py -3`。核心算法不需要安装任何第三方库；不安装 matplotlib 只会跳过 `results/*.png` 的绘制。

## 主要结果速览

| 项目 | 结果 |
| --- | --- |
| 数据量 | 244 条真实账单，特征：账单金额、小费、用餐人数 |
| 轮廓系数最优 k | k = 2（0.6907） |
| 肘部法建议 | k = 3（inertia 732.0 → 372.9 → 294.1 → 238.1 …） |
| 最终采用 | k = 3，K-means++ + 10 次重启取最优，inertia = 280.45 |
| 三簇含义 | 日常简餐型 / 中等聚餐型 / 高消费聚会型 |
| 初始化稳定性 | 随机初始化 inertia 极差 24.96；K-means++ 极差 13.64 |
| 收敛过程 | inertia 743.52 → … → 280.45（10 次迭代） |

## 运行截图

| 默认 k=3 | k=2（轮廓系数最优） | k=4（出现过小簇） |
| --- | --- | --- |
| ![k=3](screenshots/01-playground-k3.png) | ![k=2](screenshots/02-playground-k2.png) | ![k=4](screenshots/03-playground-k4.png) |

## 推送到 GitHub

仓库已创建并完成首次推送（默认分支 `main`）。如需在有登录凭据的机器上重新推送，可执行：

```bash
git config user.name "你的名字"
git config user.email "你的邮箱@example.com"
git add .
git commit -m "feat: K-means restaurant billing segmentation lab"
git branch -M main
git remote add origin https://github.com/HERMIONE-mfx/kmeans-tips-lab.git
git push -u origin main
```

也可以先在有 GitHub CLI 的机器上执行 `gh repo create kmeans-tips-lab --public --source=. --push`。

## 数据来源与致谢

- 账单数据：[seaborn-data / tips.csv](https://github.com/mwaskom/seaborn-data/blob/master/tips.csv)，教学用途。
- 实验形式参考课程示例：[机器学习实验室 · 人工智能导论](https://relumeow.top/AIIntroduceCourse/ch5-ml/index.html)。
- 算法思想：MacQueen (1967) 的 K-means；Arthur & Vassilvitskii (2007) 的 K-means++。
