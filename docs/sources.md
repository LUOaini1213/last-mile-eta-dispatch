# 数据和参数的出处（查看日期 2026-12-28）

## 数据集

LaDe: The First Comprehensive Last-mile Delivery Dataset from Industry. Lixia Wu, Haomin Wen, Haoyuan Hu, Xiaowei Mao, Yutong Xia, Ergang Shan, Jianbin Zheng, Junhong Lou, Yuxuan Liang, Liuqing Yang, Roger Zimmermann, Youfang Lin, Huaiyu Wan. arXiv 2306.10675, 2023.

| 文件 | 网址 | 用在哪里 |
|---|---|---|
| 派送记录 LaDe-D，烟台和吉林 | https://huggingface.co/datasets/Cainiao-AI/LaDe-D | 全部三问 |
| 快递员轨迹 courier_detailed_trajectory.zip | https://huggingface.co/datasets/Cainiao-AI/LaDe | 只用来估绕路系数 |
| 论文 | https://arxiv.org/abs/2306.10675 | 字段含义和许可 |

下载网址固定到具体版本，和 SHA-256 一起放在 `data/SHA256SUMS.json`。

## 许可：两处写得不一样，按严的来

- 两个数据集页面的许可一栏都写 Apache-2.0，正文写「可以用于研究」，并说下载前请阅读条款，但是没有给出条款的链接。
- 论文第 3 节和附录 C.6 写的是 CC BY-NC 4.0（署名、非商业），并要求使用时引用论文。https://creativecommons.org/licenses/by-nc/4.0/

两处对不上，本仓按更严的 CC BY-NC 4.0 对待：

- 只做个人学习，不做商业用途。
- 原始数据不进仓，只放下载脚本、网址和 SHA-256。
- 仓里留下的是自己算的汇总，不含任何一条原始记录。`docs/index.html`（和它用的 `results/page_routes.json`）里的三天派单路线是合成的：地址和接单时间由 `scripts/page_data.py` 用固定的随机种子生成，只有速度和停留时间的分布取自汇总结果。
- 论文写明数据不能看作反映提供方的经营情况，这里也不作这样的推断。

## 从数据里估的参数

| 参数 | 怎么估 | 结果放在 |
|---|---|---|
| 绕路系数 | 轨迹里两次停留（60 米内待满 3 分钟）之间，轨迹长度除以直线距离，直线 0.5 到 5 公里的取中位数。轨迹一分钟一个点，会抄掉小弯；中间停不到 3 分钟的绕行也算在里面。两种偏差方向相反 | `results/detour.json` |
| 每停一次几分钟、每公里几分钟 | 相邻两次送达隔的时间对直线距离做中位数回归 | `results/sim_params.json` |
