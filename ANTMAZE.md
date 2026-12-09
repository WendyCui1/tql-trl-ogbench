# 分布型 PAC-FQL 与 TRL 的多目标 AntMaze Giant 对照

实验使用 OGBench `antmaze-giant-navigate-v0`。每个方法、每个种子训练一个目标条件策略，在 **100,000、200,000、400,000 次梯度更新后**评估同一环境的五个官方目标。默认种子为 0、1、2，每个目标每次评估 15 个 episode，训练始终使用同一个离线数据集。

## 安装

推荐 Linux 上的 Python 3.11 和 CUDA 12。克隆本仓库就能取得 TQL 上游仓库的 PAC-FQL 和固定版本的 TRL 源码。依赖安装走你当前配置的 pip 镜像。运行脚本直接导入源码。

```bash
git clone https://github.com/WendyCui1/tql-trl-ogbench.git
cd tql-trl-ogbench
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-antmaze.txt 'jax[cuda12]==0.6.0'
python -c 'import jax; print(jax.devices())'
```

如需在 CPU 上做环境检查，安装依赖时省略最后的 `jax[cuda12]` 参数。

## 运行

内网已有 OGBench 数据时，将目录传给 `--dataset-dir`。目录内需要 `antmaze-giant-navigate-v0.npz` 和 `antmaze-giant-navigate-v0-val.npz`。省略该参数时，OGBench 使用其默认缓存目录并按需下载。

```bash
python run_antmaze.py \
  --dataset-dir /path/to/ogbench-data \
  --output exp/antmaze-giant-pac-vs-trl \
  --seeds 0 1 2
```

可按方法和种子拆到不同 GPU，使用同一个输出目录并保证每个方法与种子的组合只启动一次。所有作业结束后汇总结果。

```bash
CUDA_VISIBLE_DEVICES=0 python run_antmaze.py --method pac --seeds 0 1 2 --dataset-dir /path/to/ogbench-data --output exp/antmaze-giant-pac-vs-trl
CUDA_VISIBLE_DEVICES=1 python run_antmaze.py --method trl --seeds 0 1 2 --dataset-dir /path/to/ogbench-data --output exp/antmaze-giant-pac-vs-trl
python run_antmaze.py --summary-only --seeds 0 1 2 --output exp/antmaze-giant-pac-vs-trl
```

`--dry-run` 打印启动命令。`--smoke` 用小模型执行三次训练更新，并在每个评估目标上运行至多三步，用于检查 JAX、数据与仿真器的连接。正式成绩使用环境的原始时限。每次运行写入独立的 `<output>/<method>/seed-<seed>` 目录，重跑同一组合时可指定新的 `--output`。

## 协议与结果

- **PAC-FQL** 使用 TQL 仓库的 Perceiver critic 和 flow actor。critic 输出离散回报分布，用分布型 Bellman 投影和交叉熵训练。支持区间为 `[-200, 0]`，包含 201 个支撑点。Flow actor 使用分布的均值做策略更新。当前和下一观测分别拼接同一个价值目标，actor 使用其单独重标记的轨迹内目标。critic 默认宽度为 320，有 32 个隐变量 token，批量大小为 256，flow 蒸馏系数为 300。critic 的当前／未来／随机目标比例为 0.2／0.5／0.3。 [上游分布型 critic](https://github.com/pd-perry/TQL/blob/430e0a4e7d3396b5439349cce0b0905a1bd09150/agents/pac_fql_learner.py#L334-L397)
- **TRL** 使用上游的 transitive critic 和原始目标采样实现。在没有 AntMaze Giant 全状态专用配置的情况下，使用官方 AntMaze Large 设定的 RPG 提取、`alpha=0.7`、`expectile=0.7`、`lam=0` 和三个 512 宽的隐藏层。批量大小为 1024。两种方法均使用完整状态目标和折扣因子 0.995。
- **比较口径**是梯度更新数。两种方法采用各自的默认批量大小，可用 `--batch-size` 启用两者相同的批量大小。每个种子和目标使用配对的仿真初始种子。每个 checkpoint 的总体成功率是五个目标成功率的等权平均。
- `eval.csv` 记录每个目标与总体的成功率。`config.json` 保存完整配置。`checkpoint-*.msgpack` 保存训练状态。顶层 `summary.csv` 给出跨种子均值和标准误，`paired_delta.csv` 给出同一目标、同一步数及同一种子下的 **PAC-FQL − TRL** 成功率差，单位为百分点。各作业运行期间可写入各自的子目录，建议在作业全部结束后重新执行最终汇总。

TQL 基于 `430e0a4e7d3396b5439349cce0b0905a1bd09150`，TRL 固定在 `adfec6f2493146bca268f08feaf571765534cc03`，所用文件和 MIT 许可在 `third_party/trl`。 [TQL 上游](https://github.com/pd-perry/TQL/tree/430e0a4e7d3396b5439349cce0b0905a1bd09150) · [TRL 上游](https://github.com/aoberai/trl/tree/adfec6f2493146bca268f08feaf571765534cc03)
