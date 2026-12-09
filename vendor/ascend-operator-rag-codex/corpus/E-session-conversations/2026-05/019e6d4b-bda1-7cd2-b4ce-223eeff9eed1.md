# Ascend C 与 CANN 开发 历史会话 019e6d4b-bda1-7cd2-b4ce-223eeff9eed1

以下内容保留会话当时的陈述，验证范围以各段原文为准。性能引用须对照 G-case-library 的证据和测试条件。

归档文件 `C:\Users\21914\.codex\sessions\2026\05\28\rollout-2026-05-28T14-35-40-019e6d4b-bda1-7cd2-b4ce-223eeff9eed1.jsonl.zst`

会话日期 2026-05-29T03:40:16.706Z

## 第 1 轮 Ascend C 与 CANN 开发

### 用户问题 2026-05-29T03:40:16.706Z

如我下方终端链接没有改变，链接也没问题
PS D:\IDM\Compressed\智能座舱的持续状态监控（疲劳驾驶检测）> ssh root@192.168.137.100
root@192.168.137.100's password: 
    _                                _             _               _     _  _   
   / \    ___   ___  ___  _ __    __| |         __| |  ___ __   __| | __(_)| |_ 
  / _ \  / __| / __|/ _ \| '_ \  / _` | _____  / _` | / _ \\ \ / /| |/ /| || __|
 / ___ \ \__ \| (__|  __/| | | || (_| ||_____|| (_| ||  __/ \ V / |   < | || |_ 
/_/   \_\|___/ \___|\___||_| |_| \__,_|        \__,_| \___|  \_/  |_|\_\|_| \__|
                                                                                
Welcome to Atlas 200I DK A2
This system is based on Ubuntu 22.04 LTS (GNU/Linux 5.10.0+ aarch64)

This system is only applicable to individual developers and cannot be used for commercial purposes.

By using this system, you have agreed to the Huawei Software License Agreement.
Please refer to the agreement for details on https://www.hiascend.com/software/protocol

Reference resources
* Home page: https://www.hiascend.com/hardware/developer-kit-a2
* Documentation: https://www.hiascend.com/hardware/developer-kit-a2/resource
* Online courses: https://www.hiascend.com/edu/courses
* Online experiments: https://www.hiascend.com/zh/edu/experiment
* Forum: https://www.hiascend.com/forum/
* Code: https://gitee.com/HUAWEI-ASCEND/ascend-devkit

Last login: Fri May 29 10:27:36 2026 from 192.168.137.1

### 处理记录 2026-05-29T03:40:59.395Z

归档第 1555 行

明白，当前可用的是 `root@192.168.137.100`，不是之前的 `HwHiAiUser@192.168.137.113`。我会改用这个地址同步两个文件，并先确认目标目录是否存在。

### 处理记录 2026-05-29T03:41:10.690Z

归档第 1560 行

端口通了。现在用 `root@192.168.137.100` 登录检查 `/home/HwHiAiUser/mindspore-zhineng` 和可能的 root 目录位置，然后同步。

### 处理记录 2026-05-29T03:44:05.237Z

归档第 1598 行

已同步并验证完成。

同步到开发板的位置：
- `/home/HwHiAiUser/mindspore-zhineng/apps/summarize_results.py`
- `/home/HwHiAiUser/mindspore-zhineng/deploy/run_image_test.sh`

我已经在开发板上跑了：

```bash
cd /home/HwHiAiUser/mindspore-zhineng
bash run_experiment.sh
```

现在输出已经变成清晰摘要，不再刷长 JSON。结果是：

```text
Status: PASS
DMS: 5 帧，Normal 3，Fatigue 2，Errors: no
Road: 4 帧，33 个检测框，Risk-class detections: 5，Errors: no
```

生成文件也确认存在：

```text
results/dms_result.jsonl
results/road_result.jsonl
results/summary.json
results/summary.txt
```

## 第 2 轮 Ascend C 与 CANN 开发

### 用户问题 2026-05-29T06:55:33.454Z

我要复现这个实验，顺序需要怎么做，帮我出一个初学者也能做的流程给我，然后再确认一遍环境的部署的requirement写好了没，还有特殊的如CANN的环境变量是否有提前预留好可以直接使用的

### 处理记录 2026-05-29T06:56:07.555Z

归档第 1607 行

我会先核对本地的 `requirements` 和 `deploy/env.sh`，确认 CANN/Ascend 环境变量是否已经预留；再给你整理一份从零复现实验的顺序，按初学者可以照抄执行的格式写。

### 处理记录 2026-05-29T06:56:35.750Z

归档第 1617 行

我看了一遍当前工程里的 `requirements` 和 `deploy/env.sh`：Python 依赖已经写了，CANN/Ascend 也预留了 `ASCEND_ENV`，但我会再补强一下 `env.sh`，把 CANN 的 `te/tbe/hccl` Python 路径显式加入，避免 Conda Python 下偶发找不到 CANN Python 包。

### 处理记录 2026-05-29T06:56:56.650Z

归档第 1623 行

`env.sh` 已补强：除了 source CANN 的 `set_env.sh`，还会自动把 CANN Python 包路径加到 `PYTHONPATH`。我会同步到开发板，并确认 `run_experiment.sh` 仍然能跑出摘要。

### 处理记录 2026-05-29T07:00:15.377Z

归档第 1646 行

已确认并同步过：`requirements` 写好了，CANN/Ascend 环境变量也已经在 `deploy/env.sh` 里预留并自动加载。刚刚我也在开发板上重新跑了一遍，结果是 `Status: PASS`。

**复现实验顺序**

1. 登录开发板

```bash
ssh root@192.168.137.100
```

2. 进入实验目录

```bash
cd /home/HwHiAiUser/mindspore-zhineng
```

3. 先检查环境

```bash
bash check_experiment.sh
```

这一步会检查：

```text
NPU 是否正常
Python 是否可用
mindspore / numpy / cv2 是否能导入
模型文件是否存在
MindIR 模型诊断结果
```

4. 运行实验

```bash
bash run_experiment.sh
```

现在终端会输出整理后的摘要，不会再刷一大堆 JSON。

5. 查看结果摘要

```bash
cat results/summary.txt
```

6. 查看原始结果

```bash
cat results/dms_result.jsonl
cat results/road_result.jsonl
```

**成功标准**

你看到类似下面内容，就说明复现成功：

```text
Status: PASS

[DMS Fatigue]
Frames: 5
Errors: no

[Road Detection]
Frames: 4
Detections: 33
Errors: no
```

**环境文件确认**

已经写好：

```text
requirements-board.txt
requirements-export.txt
```

开发板运行环境要求是：

```text
mindspore==2.2.0
numpy==1.21.6
opencv-python==4.6.0
Pillow
PyYAML
```

**CANN 环境确认**

已经在 `deploy/env.sh` 里预留并自动加载：

```bash
ASCEND_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh
```

也额外预留了 CANN Python 包路径：

```bash
CANN_PYTHON_DIR=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages
```

如果 `latest` 不存在，会自动回退到：

```bash
/usr/local/Ascend/ascend-toolkit/7.0.RC1/python/site-packages
```

所以正常复现实验时，你不需要手动 `source set_env.sh`，直接运行：

```bash
bash run_experiment.sh
```

即可。
