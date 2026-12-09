# ConcatD ICT算子赛道——资格赛.docx

原始位置 `赛题/01_ConcatD/ICT算子赛道——资格赛.docx`

证据编号 `local-baac4b5aaf9c220821ce`

## 原始内容

Ascend C算子开发能力认证（中级）——本地版

0. 题干拆解

一、 拆解数学公式（明确计算逻辑）

题目给出的计算公式为：

$$\tanh(x) = \frac{\exp(x) - \exp(-x)}{\exp(x) + \exp(-x)}$$

在算子开发中，直接按照公式多次计算 $\exp(x)$ 和 $\exp(-x)$ 会引入重复的指数运算，增加计算开销。引导学生观察并推导公式化简：

原式变体：上下同乘以 $\exp(x)$，可简化为：

$$\tanh(x) = \frac{\exp(2x) - 1}{\exp(2x) + 1} = 1 - \frac{2}{\exp(2x) + 1}$$

变形价值：简化后的形式将原本需要的两次指数计算（$\exp(x)$ 和 $\exp(-x)$）减少为一次指数计算（$\exp(2x)$），极大地提升了向量计算单元（Vector Core）的执行效率。

二、 Ascend C 向量化算子实现步骤

指导学生在 Ascend C 中将连续的元素级（Element-wise）数学运算拆解为底层的 API 调用链：

乘法运算（Mul）：计算 $t_1 = 2 \cdot x$

指数运算（Exp）：计算 $t_2 = \exp(t_1) = \exp(2x)$

加法运算（Adds）：计算分母 $t_3 = t_2 + 1$

倒数/除法运算（Reciprocal / Div）：计算 $t_4 = \frac{1}{t_3}$

乘法与减法运算（Muls & Sub）：计算最终结果 $y = 1 - 2 \cdot t_4$

三、 给学生的答题提示与注意要点

在讲解完逻辑后，强调以下算子开发的实战要点：

数据对齐与 Block 划分：矢量计算（Vector）需注意地址对齐（如 32 字节对齐）及数据类型（half/float）。

流水线并行（Tiling & Pipeline）：利用 Queue（如 VECIN $\to$ VECOUT）实现 CopyIn、Compute、CopyOut 的三级流水线。

数值稳定性：提醒学生注意输入范围，防止 $2x$ 过大导致指数溢出。

1.创建开发环境

参考下方官方连接使用免费的开发环境就行实验，但是开发环境并不是9.0，需要重新定义：

https://www.hiascend.com/forum/thread-02150211472838720114-1-1.html

CANN9.0下载连接：

社区版资源中心-昇腾社区

百度网盘连接：

Ascend C算子开发能力认证（中级）——本地版: https://pan.baidu.com/s/1W1cCqUjg9YpVxxs6Ymh8Pg 提取码:6666

实验文档下载：

https://public-download.obs.cn-east-2.myhuaweicloud.com/%E5%BE%AE%E8%AE%A4%E8%AF%81/%E9%A2%98%E7%9B%AE/TanhCustom.zip

2.进入实验环境开始执行修改

上传然后，解压实验脚本不过多赘述

检查开发环境

find /usr/local/Ascend -maxdepth 2 -type d -name 'cann-*' -print

find /usr/local/Ascend -type f -path '*/include/register/op_def_registry.h' -print

如果环境不通过得重新安装，折磨死人了

#附加权限，然后开始执行安装指令

chmod +x *.run 

./Ascend-cann-toolkit_9.0.0_linux-aarch64.run --install

./Ascend-cann-nnal_9.0.0_linux-aarch64.run --install

##最后一个安装时如果遇到不兼容先更新下安装环境

apt update

apt install rpm -y

rpm -ivh --nodeps --force Ascend-cann-310b-ops-9.0.0-linux.aarch64.rpm

#刷新并写入环境变量

echo 'source /usr/local/Ascend/ascend-toolkit/set_env.sh' >> ~/.bashrc

source ~/.bashrc

#检验结果

cat /usr/local/Ascend/ascend-toolkit/latest/arm64-linux/ascend_toolkit_install.info

考试默认运行环境的硬件目标为ascend910b。由于本次实际验证使用Atlas 200I A2 DK开发板，因此部署测试时将ASCEND_COMPUTE_UNIT和AddConfig临时调整为ascend310b。

该修改仅用于本地硬件适配，不属于TanhCustom算子核心功能实现。

2.1 修改Kernel侧脚本

Kernel侧主要修改文件为：

op_kernel/tanh_custom.cpp

主要完成算子的初始化、输入搬运、Tanh计算、输出搬运以及Kernel入口调用。

2.1.1 初始化函数 Init

逐行注释后的代码

__aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileNum) // 在 AI Core 上内联执行初始化，接收输入/输出 GM 地址、总元素数和 Tile 组数。

{

    const uint32_t blockNum = AscendC::GetBlockNum(); // 读取本次 Kernel 启动的 AI Core（Block）数量，所有 Core 使用同一个值。

    if (blockNum == 0 || tileNum == 0 || totalLength % blockNum != 0) { // 拒绝无 Core、无 Tile 或总元素数无法平均分配的非法配置。

        this->tileNum = 0; // 用 0 标记初始化失败，使 Process 可以快速返回。

        return; // 终止当前 Core 的初始化，避免后续做除零或越界地址计算。

    }

​

    this->blockLength = totalLength / blockNum; // 计算当前每个 AI Core 负责的连续元素数。

    this->tileNum = tileNum; // 保存 Host 侧传入的 Tile 组数。

    this->tileLength = // 开始计算一次循环实际处理的元素数。

        this->blockLength / (this->tileNum * BUFFER_NUM); // 将本 Core 数据分成 tileNum 组、每组 BUFFER_NUM 个缓冲 Tile。

​

    const uint32_t blockOffset = // 声明当前 Core 在全局输入/输出数组中的起始元素偏移。

        AscendC::GetBlockIdx() * this->blockLength; // 用当前 Core 编号乘以每 Core 长度，得到不重叠的连续分片。

​

    xGm.SetGlobalBuffer( // 让 GlobalTensor xGm 绑定到当前 Core 的输入 GM 分片。

        (__gm__ DTYPE_X*)x + blockOffset, // 将通用 GM 地址转为 DTYPE_X 元素地址并跳过当前 Core 之前的数据。

        this->blockLength); // 告知该 GlobalTensor 可访问的元素容量。

​

    yGm.SetGlobalBuffer( // 让 GlobalTensor yGm 绑定到当前 Core 的输出 GM 分片。

        (__gm__ DTYPE_Y*)y + blockOffset, // 将输出地址转为 DTYPE_Y 元素地址并使用相同的分片偏移。

        this->blockLength); // 将输出分片容量设置为本 Core 的元素数。

​

    pipe.InitBuffer( // 为输入队列创建设备侧缓冲池。

        inQueueX, // 指定输入 Queue，CopyIn 将数据入队，Compute 将数据出队。

        BUFFER_NUM, // 为队列分配两个槽位，形成双缓冲。

        this->tileLength * sizeof(DTYPE_X)); // 每个槽位按元素数乘元素字节数分配输入 Local Memory。

​

    pipe.InitBuffer( // 为输出队列创建设备侧缓冲池。

        outQueueY, // 指定输出 Queue，Compute 将结果入队，CopyOut 将结果出队。

        BUFFER_NUM, // 输出同样使用两个槽位以便计算和搬运重叠。

        this->tileLength * sizeof(DTYPE_Y)); // 每个输出槽位容纳一个 Tile 的输出字节数。

​

    pipe.InitBuffer( // 分配第一个计算临时 Buffer。

        tmpBuf0, // 该 Buffer 保存 exp(x) 的中间结果。

        this->tileLength * sizeof(DTYPE_X)); // 临时空间大小与一个输入 Tile 的字节数相同。

​

    pipe.InitBuffer( // 分配第二个计算临时 Buffer。

        tmpBuf1, // 该 Buffer 保存 -x 的中间结果。

        this->tileLength * sizeof(DTYPE_X)); // 按 DTYPE_X 元素宽度计算所需 Local Memory。

​

    pipe.InitBuffer( // 分配第三个计算临时 Buffer。

        tmpBuf2, // 该 Buffer 保存 exp(-x) 的中间结果。

        this->tileLength * sizeof(DTYPE_X)); // 为每个元素预留一个 DTYPE_X 大小的临时槽位。

}

逐行原理讲解

代码：AscendC::GetBlockNum()

作用： 取得本次 Kernel 网格启动时的 Block 数；在该算子中把每个 Block 视作一个参与计算的 AI Core。

为什么这样写： Host 侧通过 SetBlockDim(BLOCK_DIM) 指定启动 Block 数，Kernel 侧不能把 8 写死，否则 Host 改配置时容易不一致。

知识点： GetBlockNum() 是网格级信息，所有 Block 读到同一个数量；GetBlockIdx() 是当前实例编号，范围通常为 [0, blockNum)。

如果换一种情况： 使用不同芯片或动态 Block 数时，仍应以运行时返回值划分数据；若返回 0，必须停止后续除法。

代码： totalLength % blockNum != 0 与 blockLength = totalLength / blockNum

作用： 要求总元素数能整除 Core 数，并得到每个 Core 的连续工作区。

为什么这样写： 当前文档采用均匀分块策略，没有记录尾块长度；整除检查可以保证每个 Core 访问范围相同且不越界。

知识点： blockLength 是 每个 AI Core 的元素数，不是字节数；地址偏移乘的是元素指针，因此这里不能提前乘 2。

如果换一种情况： 不能整除时，应改为 base = totalLength / blockNum、前 remainder 个 Core 多处理一个元素，或增加尾块路径，并把实际长度写入 Tiling。

代码： tileNum * BUFFER_NUM 与 tileLength

作用： 把一个 Core 的 blockLength 拆成 tileNum 组、每组 BUFFER_NUM 次循环；每次搬运/计算的 Tile 长度为 tileLength。

为什么这样写： 文档采用双缓冲，BUFFER_NUM = 2，所以循环总数是 tileNum * 2，而不是只循环 tileNum 次。

知识点： tileNum 是逻辑分组数；BUFFER_NUM 是队列槽位数；tileLength 是单个槽位承载的元素数。三者必须与 Host 侧的 LOOP_COUNT 保持一致。

如果换一种情况： 单缓冲时 BUFFER_NUM = 1；三缓冲时可设为 3，但要同步扩大 Queue 槽位和循环次数，并重新评估 Local Memory 容量。

代码： GetBlockIdx() * blockLength

作用： 让第 i 个 Core 从全局数组的第 i * blockLength 个元素开始工作。

为什么这样写： 每个 Core 负责互不重叠的连续区间，能避免多个 Core 同时写同一个输出地址。

知识点： GlobalTensor<T> 是对 Global Memory 地址和长度的类型化视图；LocalTensor<T> 则指向 AI Core 片上的 Local Memory。

如果换一种情况： 若改成交错分配（例如每个 Core 处理步长为 blockNum 的元素），地址表达式和 DMA 合并策略都必须重新设计。

代码： SetGlobalBuffer(...)

作用： 将通用 GM 指针包装成带元素类型和容量的 GlobalTensor。

为什么这样写： DataCopy 需要知道源/目的张量类型和范围；绑定分片后，后续 xGm[progress * tileLength] 的偏移只在本 Core 分片内计算。

知识点： GM 容量参数按元素计，sizeof(DTYPE_X) 只在分配 Local Buffer 或计算 DMA 字节数时使用。

如果换一种情况： 输入输出类型不同（如 FP32 输入、FP16 输出）时，两个 GlobalTensor 的模板类型、指针转换、Queue 大小必须分别按各自元素宽度处理。

代码： pipe.InitBuffer(queue, BUFFER_NUM, tileLength * sizeof(T))

作用：为 Queue 建立指定数量的 Local Memory 槽位，并为每个槽位分配一个 Tile 的容量。

为什么这样写： AllocTensor 只能从已初始化的池中取得 Tensor；容量若按元素数而不是字节数传入，会导致内存不足或接口参数错误。

知识点： Queue 负责生产者/消费者之间的所有权传递，TBuf 是计算中间空间，不经过入队/出队。

如果换一种情况： DMA 要求 32 字节对齐时，tileLength * sizeof(T) 必须是 32 的倍数；否则要调整 Tile 长度或增加尾 Tile 处理。

扩展与变体

非整除的 Core 分配：

 若总长度不能被 AI Core 数量整除，可用“商 + 余数”分配，让前若干 Core 多处理一个元素；需要把每个 Core 的实际 blockLength 传给 Kernel，不能继续假定所有 Core 等长。

尾 Tile：

 若 blockLength 不能被 tileNum * BUFFER_NUM 整除，主循环处理完整 Tile，最后一次使用 tailLength；DMA 是否允许非对齐尾块要以当前 CANN 版本接口和硬件约束为准，必要时先补齐到临时 Buffer 再计算。

数据类型：

 FP32 元素占 4 字节，FP16 占 2 字节；Queue、TBuf、DMA 对齐检查都要按 sizeof(T) 重算，不能只改宏名。

Buffer 数量：

 单缓冲 Local Memory 较省但搬运与计算难重叠；双缓冲适合当前算子；更多 Buffer 可能隐藏更长的 DMA 延迟，但会增加片上内存压力。

2.1.2 主处理流程 Process

逐行注释后的代码

__aicore__ inline void Process() // 在当前 AI Core 上执行完整的分块处理流程。

{

    if (this->tileNum == 0 || this->tileLength == 0) { // 检查 Init 是否因非法分块或零长度而失败。

        return; // 无有效 Tile 时直接退出，避免申请零大小 Tensor。

    }

​

    int32_t loopCount = this->tileNum * BUFFER_NUM; // 计算该 Core 需要处理的 Tile 总数；双缓冲时为 tileNum 的两倍。

    for (int32_t i = 0; i < loopCount; i++) { // 按 Tile 顺序遍历当前 Core 的全部数据。

        CopyIn(i); // 将第 i 个 Tile 从 GM 搬入输入 Queue。

        Compute(i); // 从输入 Queue 取出 Tile，计算 Tanh 并把结果放入输出 Queue。

        CopyOut(i); // 将第 i 个结果从输出 Queue 写回 GM。

    }

}

逐行原理讲解

代码：

 tileNum * BUFFER_NUM

作用：

 生成与 Init 中 tileLength = blockLength / (tileNum * BUFFER_NUM) 相反的循环关系。

为什么这样写：

 只有循环 tileNum * BUFFER_NUM 次，才能覆盖本 Core 的 blockLength 个元素；少循环会漏数据，多循环会越界。

知识点：

 这里的“双缓冲”表示有两个可轮换的 Queue 槽位，不是把同一 Tile 计算两遍。

如果换一种情况：

 若采用真正异步流水线，可能把 CopyIn/Compute/CopyOut 交错到不同迭代中；但总 Tile 数仍由实际分块决定。

代码：

 CopyIn(i); Compute(i); CopyOut(i);

作用：

 完成“GM -> Local -> 向量计算 -> GM”的单 Tile 闭环。

为什么这样写：

 每一步都遵循 Queue 的所有权顺序：申请/入队、出队/计算/再入队、出队/写回/释放。

知识点：

 AllocTensor、EnQue、DeQue、FreeTensor 是资源生命周期的四个关键动作；缺少释放会耗尽 Queue，错序可能造成未定义行为。

如果换一种情况：

 使用多个计算阶段时，可以在 Compute 内部复用临时 Buffer，但必须保证上一步结果不再被读取后再覆盖。

扩展与变体

大数据量时应使用足够宽的计数类型，检查乘法 

tileNum * BUFFER_NUM 是否溢出，并为尾 Tile 保存实际长度。

如果输入改为 Int32，

Exp 等数学 API 是否支持该类型需以当前 CANN 官方接口为准，通常需要先转换到浮点临时 Tensor。

需要 Workspace 时，Process 本身不直接申请 GM Workspace；Host 应填写大小，Kernel 入口应接收并按约定偏移使用。

2.1.3 输入搬运 CopyIn

逐行注释后的代码

__aicore__ inline void CopyIn(int32_t progress) // 搬运第 progress 个 Tile 的输入数据。

{

    AscendC::LocalTensor<DTYPE_X> xLocal = // 声明一个指向输入 Local Memory 槽位的类型化句柄。

        inQueueX.AllocTensor<DTYPE_X>(); // 从输入 Queue 的空闲槽位申请可写 Tensor。

​

    AscendC::DataCopy( // 发起从 Global Memory 到 Local Memory 的数据复制。

        xLocal, // 目的地址是当前申请到的 Local Tensor。

        xGm[progress * this->tileLength], // 源地址从本 Core 分片起点再偏移 progress 个 Tile。

        this->tileLength); // 复制一个 Tile 的元素数，具体 DMA 对齐约束以当前 CANN 版本为准。

​

    inQueueX.EnQue(xLocal); // 将填充完成的 Tensor 入队，转移给 Compute 阶段读取。

}

逐行原理讲解

代码： AllocTensor -> DataCopy -> EnQue

作用： 先取得可写槽位，再由 DMA 填充，最后发布给消费者。

为什么这样写： 入队前不能让 Compute 读取未完成的 DMA 数据；入队后该 Tensor 的所有权由 Queue 管理。

知识点： Local Memory 是 AI Core 片上高速存储，容量远小于 GM；GlobalTensor 只是 GM 的类型化视图，LocalTensor 才是计算指令直接访问的片上数据。

如果换一种情况： 若 DataCopy 是异步接口，必须确认其完成语义；不能在 DMA 尚未完成时提前复用同一槽位。

代码： xGm[progress * this->tileLength]

作用： 以元素为单位定位当前 Tile 的 GM 起始位置。

为什么这样写： xGm 已经绑定到当前 Core 的分片，故此处只需加本分片内偏移；指针模板类型会自动按元素大小步进。

知识点： progress * tileLength 是元素偏移，不是字节偏移；若手工使用裸字节指针，才需要乘 sizeof(DTYPE_X)。

如果换一种情况： 尾 Tile 长度小于 tileLength 时，第三个参数应改为实际 tailLength，并单独处理 DMA 对齐。

扩展与变体

32 字节 DMA 对齐检查应使用 tileLength * sizeof(DTYPE_X)；FP16 为 2 字节，因此至少要满足 tileLength 为 16 的倍数。

读取 Float32 时每 Tile 字节数翻倍；读取 Int32 同样为 4 字节，但数学计算 API 的输入类型约束仍需单独确认。

多 Buffer 时可以让 CopyIn 先填充多个槽位，再由 Compute 消费；队列深度必须与 BUFFER_NUM 一致。

2.1.4 Tanh 计算 Compute

逐行注释后的代码

__aicore__ inline void Compute(int32_t progress) // 对一个输入 Tile 执行逐元素 Tanh 计算。

{

    (void)progress; // 当前实现不需要在计算阶段使用进度值，显式标记以消除未使用参数告警。

​

    AscendC::LocalTensor<DTYPE_X> xLocal = // 声明输入 Tile 的 Local Tensor。

        inQueueX.DeQue<DTYPE_X>(); // 从输入 Queue 取出 CopyIn 已经填充好的 Tensor。

​

    AscendC::LocalTensor<DTYPE_Y> yLocal = // 声明输出 Tile 的 Local Tensor。

        outQueueY.AllocTensor<DTYPE_Y>(); // 从输出 Queue 申请可写槽位。

​

    AscendC::LocalTensor<DTYPE_X> expX = // 声明保存 exp(x) 的临时 Tensor。

        tmpBuf0.Get<DTYPE_X>(); // 从第一个计算 Buffer 获取类型化视图。

​

    AscendC::LocalTensor<DTYPE_X> negX = // 声明保存 -x 的临时 Tensor。

        tmpBuf1.Get<DTYPE_X>(); // 从第二个计算 Buffer 获取类型化视图。

​

    AscendC::LocalTensor<DTYPE_X> expNegX = // 声明保存 exp(-x) 的临时 Tensor。

        tmpBuf2.Get<DTYPE_X>(); // 从第三个计算 Buffer 获取类型化视图。

​

    AscendC::Exp(expX, xLocal, this->tileLength); // 对 Tile 中每个元素计算 exp(x)，结果写入 expX。

​

    const DTYPE_X negativeOne = // 定义与输入元素类型一致的负一标量。

        static_cast<DTYPE_X>(-1.0f); // 将 float 字面量显式转换为 DTYPE_X，避免 Float16 与 float 标量类型不匹配。

​

    AscendC::Muls( // 对输入 Tensor 执行逐元素乘标量操作。

        negX, // 输出写入保存 -x 的临时 Tensor。

        xLocal, // 输入是原始 x Tile。

        negativeOne, // 乘以 -1 得到 -x。

        this->tileLength); // 指定参与计算的元素数。

​

    AscendC::Exp( // 计算负输入的指数。

        expNegX, // 输出保存 exp(-x)。

        negX, // 输入为刚刚得到的 -x。

        this->tileLength); // 覆盖整个 Tile。

​

    AscendC::Sub( // 逐元素计算分子 exp(x) - exp(-x)。

        yLocal, // 将分子暂存到输出 Tensor。

        expX, // 被减数 exp(x)。

        expNegX, // 减数 exp(-x)。

        this->tileLength); // 指定元素个数。

​

    AscendC::Add( // 逐元素计算分母 exp(x) + exp(-x)。

        expX, // 复用 expX Buffer 保存分母，释放其他临时空间压力。

        expX, // 加数一仍是 exp(x)。

        expNegX, // 加数二是 exp(-x)。

        this->tileLength); // 对整个 Tile 执行加法。

​

    AscendC::Div( // 逐元素计算分子除以分母。

        yLocal, // 输出最终 tanh(x)。

        yLocal, // 被除数是之前写入 yLocal 的分子。

        expX, // 除数是刚刚在 expX 中形成的分母。

        this->tileLength); // 完成一个 Tile 的向量除法。

​

    outQueueY.EnQue(yLocal); // 将已经计算完成的输出 Tensor 发布给 CopyOut。

    inQueueX.FreeTensor(xLocal); // 释放输入槽位，使其可被后续 CopyIn 重新使用。

}

逐行原理讲解

代码： DeQue、AllocTensor、Get

作用： 分别取得已生产的输入、申请输出、获得固定临时 Buffer 的视图。

为什么这样写： Queue Tensor 的所有权必须由生产者入队、消费者出队；TBuf 不在 Queue 中，因此只需 Get，不能对它调用 Queue 的释放接口。

知识点： 正确顺序是 AllocTensor -> EnQue -> DeQue -> 使用 -> FreeTensor；输出则是 AllocTensor -> EnQue -> DeQue -> DataCopy -> FreeTensor。

如果换一种情况： 若计算会异步执行到下一个阶段，必须保证临时 Buffer 在所有读取完成前不被下一 Tile 覆盖。

代码： Exp、Muls、Sub、Add、Div

作用： 逐元素实现文档给定公式：tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))。

为什么这样写： 先得到正、负指数，再分别构造分子和分母，最后相除；每个 API 都以 Tile 为粒度调用，适合 AI Core 向量并行。

知识点： Muls 是“Tensor 乘标量”，Sub/Add/Div 是逐元素向量运算；运算结果留在 Local Memory，避免每一步都访问 GM。

如果换一种情况： 如果当前 CANN 版本的数学 API 参数或类型约束不同，必须按官方接口调整；不能仅凭名称猜测参数顺序。

代码： static_cast<DTYPE_X>(-1.0f)

作用： 把单精度浮点字面量转换成 DTYPE_X，通常是 Float16。

为什么这样写： C++ 中 -1.0f 的类型是 float；当 Muls 需要与 Float16 Tensor 匹配的标量时，显式转换可以避免 half/float 重载或模板推导冲突。

知识点： 这是类型一致性处理，不是改变数学值；转换后的表示精度由 DTYPE_X 决定。

如果换一种情况： 输入改为 Float32 可直接使用 float 标量；输入改为 Int32 时不能直接假定 Muls 支持浮点负一，应按 API 支持情况改用整数标量或先转换。

代码： Add(expX, expX, expNegX, ...) 与 Div(yLocal, yLocal, expX, ...)

作用： 复用 expX 保存分母，复用 yLocal 保存分子并最终原地更新为商。

为什么这样写： Local Memory 有限，复用已经不再需要原值的 Buffer 可以减少临时空间；这里在 Add 之前已经完成 Sub，所以覆盖 expX 是安全的。

知识点： 原地写入必须确认 API 允许输入和输出别名；若当前 CANN 版本不保证别名安全，应增加独立分母 Buffer。

如果换一种情况： 需要保留中间值做调试或反向计算时，不能复用同一 Buffer，应增加 TBuf 并同步调整容量检查。

扩展与变体

手写指数公式在大正数上可能溢出、在大负数上可能下溢，且 FP16 精度有限；若平台提供原生 Tanh 算子且满足比赛约束，优先使用官方原生实现，具体 API 以当前 CANN 版本为准。

可采用分段近似或先截断输入范围改善数值稳定性，但这会改变误差特性，必须按题目容差验证。

Float32 需要把所有临时 Buffer、输出 Queue 和 DMA 字节数按 4 字节重算；Int32 通常不适合直接执行 Exp/Div，要设计显式类型转换路径。

2.1.5 输出搬运 CopyOut

逐行注释后的代码

__aicore__ inline void CopyOut(int32_t progress) // 将第 progress 个计算结果写回输出 GM。

{

    AscendC::LocalTensor<DTYPE_Y> yLocal = // 声明输出 Local Tensor 句柄。

        outQueueY.DeQue<DTYPE_Y>(); // 从输出 Queue 取出 Compute 已完成的结果。

​

    AscendC::DataCopy( // 发起从 Local Memory 到 Global Memory 的数据复制。

        yGm[progress * this->tileLength], // 目的 GM 地址定位到当前 Core 分片内的第 progress 个 Tile。

        yLocal, // 源数据是刚从输出 Queue 取出的 Local Tensor。

        this->tileLength); // 写回一个 Tile 的元素数。

​

    outQueueY.FreeTensor(yLocal); // 写回完成后释放输出槽位，允许后续 Compute 重用。

}

逐行原理讲解

代码： DataCopy(yGm[...], yLocal, tileLength)

作用： 将结果从 Local Memory 写入 GM，方向与 CopyIn 相反。

为什么这样写： GM 是算子对外可见的输出存储，Local Tensor 只在当前 AI Core 内部有效，必须在 Kernel 结束前写回。

知识点： 输入方向是 GlobalTensor -> LocalTensor，输出方向是 LocalTensor -> GlobalTensor；progress * tileLength 仍然是元素偏移。

如果换一种情况： 输出类型与输入不同，目的地址的模板类型和 DMA 字节约束必须按 DTYPE_Y 重新计算。

代码： outQueueY.FreeTensor(yLocal)

作用： 归还输出 Queue 槽位。

为什么这样写： 不释放会使双缓冲的两个槽位很快耗尽，后续 AllocTensor 可能无法继续。

知识点： 释放发生在 DataCopy 使用完源 Tensor 之后；过早释放会导致 DMA 仍在读取已复用的内存。

如果换一种情况： 如果 DataCopy 接口是异步的，必须以当前 CANN 的完成语义为准，确认何时允许 FreeTensor。

扩展与变体

尾 Tile 写回时使用实际长度，并确保 GM 目的地址和 DMA 长度满足设备限制；必要时把尾数据先复制到对齐临时区。

单缓冲可降低内存占用但会让 CopyOut 与下一次 Compute 更难重叠；多 Buffer 需谨慎平衡吞吐和 Local Memory 容量。

2.1.6 Kernel 入口函数

逐行注释后的代码

extern "C" __global__ __aicore__ void tanh_custom( // 声明 C 链接名、全局 Kernel 入口，并指定在 AI Core 上执行。

    GM_ADDR x, // 接收输入 Tensor 的 Global Memory 地址。

    GM_ADDR y, // 接收输出 Tensor 的 Global Memory 地址。

    GM_ADDR workspace, // 接收 Workspace 地址；当前算子不使用它。

    GM_ADDR tiling) { // 接收 Host 侧写入的 Tiling 原始数据。

    REGISTER_TILING_DEFAULT(TanhCustomTilingData); // 告诉框架默认按 TanhCustomTilingData 解释 Tiling 内存。

    GET_TILING_DATA(tilingData, tiling); // 将入口参数 tiling 解码为可访问的 tilingData 对象。

    (void)workspace; // 显式标记未使用的 Workspace 参数，避免编译器告警。

​

    KernelTanh op; // 在当前 AI Core 的 Local 栈/对象空间构造 KernelTanh 处理对象。

    op.Init( // 使用 GM 地址和 Tiling 参数初始化分块、队列和临时 Buffer。

        x, // 传入输入 GM 地址。

        y, // 传入输出 GM 地址。

        tilingData.totalLength, // 读取 Host 写入的总元素数。

        tilingData.tileNum); // 读取 Host 写入的 Tile 组数。

​

    op.Process(); // 执行 CopyIn、Compute、CopyOut 的完整处理流程。

}

逐行原理讲解

代码：REGISTER_TILING_DEFAULT 与 GET_TILING_DATA

作用： 建立 Tiling 结构类型与入口原始字节之间的映射，并读取 Host 侧生成的字段。

为什么这样写： Kernel 不重新计算 Shape 和分块参数，而是消费 Host 侧已经校验过的配置，保持 Host/Kernel 参数一致。

知识点： TanhCustomTilingData 只包含 totalLength 和 tileNum，字段布局、大小和对齐必须在 Host 与 Kernel 两侧完全一致。

如果换一种情况： 新增字段（例如尾块长度或数据类型标记）时，必须同步修改结构体、Host 写入大小和 Kernel 读取逻辑。

代码： op.Init(...); op.Process();

作用： 先建立每个 Core 的视图和资源，再执行实际计算。

为什么这样写： 把一次性配置和循环处理分离，便于保证所有 Queue/Buffer 在使用前已经初始化。

知识点： Kernel 入口只拿到指针和 Tiling；Core 划分由 GetBlockIdx()/GetBlockNum() 完成，具体 Tile 处理由对象方法封装。

如果换一种情况： 需要 Workspace 时，入口不能再简单忽略 workspace，应按 Host 声明的大小和布局把它映射到 Kernel 计算路径。

扩展与变体

目标设备变化时，Kernel 代码通常不直接写芯片型号；芯片配置在 Host 的 AddConfig 中决定编译和运行目标。

动态 Shape 或尾块场景应把实际长度/尾部信息写进 Tiling，入口读取后再传给 Init/Process。

若算子规模超过 uint32_t 可表示范围，Host 必须拒绝或改用更宽的字段，并同步调整 Kernel 结构体和地址计算类型。

2.2 修改 Host 侧脚本

Host 侧负责读取输入描述、计算分块、校验 DMA 约束、写入 Tiling，并选择目标 AI Core 配置。

为什么需要 Host 侧？（通俗类比）

把 NPU（Device 侧 AI Core） 想象成一个高效流水线工厂里的若干名工人，而 CPU（Host 侧） 就是工厂的调度指挥部。  

工人的计算能力极强，但大脑“单调”：

AI Core 擅长高并发的向量/矩阵运算，但它并不知道输入的数据究竟有多大，也不懂得如何根据不同的数据规模去自动规划内存。  

指挥部负责“算帐”与“派活”：

在硬件真正启动计算之前，Host 侧必须先看一眼待处理数据的“形状（Shape）”和“数据类型（DataType）”。  

随后，Host 侧要在 CPU 上快速算出一套切分策略（Tiling Strategy）：数据总共有多少？要分配给几个 AI Core？每个 AI Core 每次（Tile）搬运和计算多少个元素？搬运的字节数是否满足硬件 DMA 的对齐要求？  

传递“施工图纸”：

Host 侧计算好这些参数后，将其打包成一份“施工图纸（Tiling 数据结构）”写入特定缓冲区，并设定好启动多少个 Block/AI Core（BlockDim）。  

设备侧（Kernel）拿到这份图纸后，才能各就各位、按部就班地进行高效的数据搬运与计算。  

Host 侧代码要解决的 5 大关键任务

接下来的 Host 侧代码实现，本质上就是在严格执行以下五步调度流程：  

校验前置条件：检查框架传入的上下文指针、输入 Shape 和 DataType，拒绝非法输入。  

尺寸与整除性推导：读取总元素数，验证是否能被并发 Core 数及 Tile 循环次数整除，防止数据漏算。  

DMA 对齐校验：按照硬件协议，校验单次搬运的字节数（tileLength * sizeof(T)）是否满足 32 字节对齐约束。  

填充与写入 Tiling 参数：将计算好的切分参数打包写入 TilingContext 缓冲区，供 Kernel 入口宏解析。  

配置启动参数与硬件目标：向框架登记依赖的 Workspace 大小、设置 BlockDim（启动 Core 数），以及指定编译目标芯片架构（如 ascend910b 或 ascend310b）。

2.2.1 Tiling 数据结构

逐行注释后的代码

struct TanhCustomTilingData { // 定义 Host 生成、Kernel 读取的共享参数结构。

    uint32_t totalLength; // 保存输入 Tensor 的总元素数，供 Kernel 计算每 Core 长度。

    uint32_t tileNum; // 保存每个 Core 的逻辑 Tile 组数，供 Kernel 计算单 Tile 长度。

}; // 结束结构体定义。

逐行原理讲解

代码： uint32_t totalLength

作用： 传递输入的元素总数，而不是字节总数。

为什么这样写： Kernel 中的 GlobalTensor 下标和 Tile 长度都按元素计数，统一使用元素数可避免重复换算。

知识点： Host 和 Kernel 必须使用同一字段顺序、类型和布局；uint32_t 上限由 std::numeric_limits<uint32_t>::max() 保护。

如果换一种情况： 超大张量超过 32 位范围时，应改为 uint64_t 并同步处理乘法溢出、结构体大小和地址 API 约束。

代码： uint32_t tileNum

作用： 让 Kernel 知道每个 Core 需要划分多少组 Tile。

为什么这样写： tileLength = blockLength / (tileNum * BUFFER_NUM) 依赖该值；Host 使用的 TILE_NUM 必须与 Kernel 解码后的值一致。

知识点： Tiling 是 Host 到 Kernel 的轻量参数通道，不是数据本身；输入/输出仍通过 GM 地址传递。

如果换一种情况： 采用动态 Tile 策略时，可额外传 tailLength、validTileCount 等字段，但必须同步扩展结构体。

扩展与变体

结构体新增字段时要考虑 C++ 对齐和 sizeof 变化；Host 的 SetDataSize 与 Kernel 的宏解码必须使用同一版本定义。

若支持 Float32/Int32，通常不必把字节数放进 Tiling，只要两侧按统一数据类型计算；但动态类型算子可能需要传递类型标识并分支处理。

2.2.2 增加 Host 侧依赖头文件

逐行注释后的代码

#include <cstring> // 引入 std::memcpy，用于把 Tiling 结构按字节写入框架提供的原始缓冲区。

#include <limits> // 引入 std::numeric_limits，用于获得 uint32_t 的可表示上限。

逐行原理讲解

代码： #include <cstring>

作用： 提供标准库 std::memcpy 声明。

为什么这样写： GetRawTilingData()->GetData() 返回的是原始存储地址，结构体需要按字节拷贝进去。

知识点： memcpy 适合平凡可复制结构体；这里的 Tiling 结构只含整数，不包含指针或复杂对象。

如果换一种情况： 结构体包含非平凡成员时，不能直接按字节拷贝，应改用明确的序列化方案。

代码： #include <limits>

作用： 提供类型安全的数值边界查询。

为什么这样写： 不直接写死 4294967295，避免平台整数宽度和可读性问题。

知识点： std::numeric_limits<T>::max() 返回类型 T 的最大值，比较时要注意有符号/无符号转换。

如果换一种情况： 改用 uint64_t 时同步替换模板参数和后续字段类型。

扩展与变体

若当前 CANN 头文件已间接包含这些标准头，也不应依赖间接包含；源文件直接使用的标准库类型应显式 include。

需要自定义序列化或版本号时，可增加专用头文件，但不要改变文档中 Tiling 字段布局而不通知 Kernel。

2.2.3 定义分块参数

逐行注释后的代码

constexpr uint32_t BLOCK_DIM = 8; // 指定 Host 启动 8 个 AI Core/Block。

constexpr uint32_t TILE_NUM = 8; // 指定每个 AI Core 划分 8 组逻辑 Tile。

constexpr uint32_t BUFFER_NUM = 2; // 指定输入/输出 Queue 使用双缓冲。

constexpr uint32_t FP16_BYTES = 2; // 记录 Float16 单元素占 2 字节，用于 DMA 字节数计算。

constexpr uint32_t DMA_ALIGN_BYTES = 32; // 记录当前策略要求每次 DMA 搬运满足 32 字节对齐。

逐行原理讲解

代码： BLOCK_DIM = 8

作用： 作为 SetBlockDim 的启动并行度，并参与 Host 的 Core 均分检查。

为什么这样写： 必须与 Kernel 运行时看到的 Block 数和目标硬件资源相匹配。

知识点： Block 数越大并不一定越快，还受 AI Core 数量、GM 带宽、Local Memory 和调度开销限制。

如果换一种情况： 换芯片或测试环境时，应按目标设备可用 AI Core 和算子吞吐重新选择。

代码： TILE_NUM = 8、BUFFER_NUM = 2

作用： 共同决定 LOOP_COUNT = 16，进而决定 tileLength。

为什么这样写： 双缓冲需要两个槽位，循环总数必须覆盖两组缓冲槽位。

知识点： blockLength = totalLength / BLOCK_DIM；tileLength = blockLength / (TILE_NUM * BUFFER_NUM)。

如果换一种情况： 增大 Tile 可减少循环次数但增加单次 Local Memory 占用；增大 Buffer 可改善流水但占用更多片上内存。

代码： FP16_BYTES = 2 与 DMA_ALIGN_BYTES = 32

作用： 将元素数量换算成 DMA 字节数并检查对齐。

为什么这样写： DMA 对齐约束针对字节，不是元素；FP16 为 2 字节，因此 32 字节对应 16 个元素。

知识点： 对齐检查是布局/搬运约束，不等同于 C++ 指针地址本身的对齐检查。

如果换一种情况： Float32/Int32 时元素字节数变为 4，满足 32 字节通常要求 Tile 元素数为 8 的倍数。

扩展与变体

参数应集中定义，避免 Host 使用 8/2 的魔法数字而 Kernel 使用另一套值。

性能调优时可搜索不同 BLOCK_DIM、TILE_NUM、BUFFER_NUM 组合，但每次都要重新验证容量、对齐和总循环数。

2.2.4 检查输入参数

逐行注释后的代码

static ge::graphStatus TilingFunc(gert::TilingContext* context) // 定义框架调用的 Host 侧 Tiling 函数，接收本次算子的 Tiling 上下文。

{

    if (context == nullptr) { // 确认框架传入的上下文指针有效。

        return ge::GRAPH_FAILED; // 无上下文无法读取 Shape、描述或写入 Tiling，立即报告失败。

    }

    const auto* inputShape = context->GetInputShape(0); // 获取第 0 个输入 x 的 Shape 信息，供后续计算元素总数。

    const auto* inputDesc = context->GetInputDesc(0); // 获取第 0 个输入 x 的描述信息，供后续检查数据类型。

    if (inputShape == nullptr || // 拒绝缺少 Shape 的输入。

        inputDesc == nullptr || // 拒绝缺少描述信息的输入。

        inputDesc->GetDataType() != ge::DT_FLOAT16) { // 拒绝非 Float16，因为文档中的分块和 Kernel 数学路径只按 Float16 配置。

        return ge::GRAPH_FAILED; // 任一前置条件不满足时，让图编译/执行阶段停止该 Tiling。

    }

逐行原理讲解

代码： gert::TilingContext* context 与 context == nullptr

作用： 接收框架提供的 Tiling 数据访问入口，并在解引用前验证指针。

为什么这样写： 空指针解引用会导致 Host 侧崩溃；返回 ge::GRAPH_FAILED 把错误交回图框架处理。

知识点： 空指针检查必须发生在所有 context->... 调用之前；这属于 Host C++ 的基本内存安全保护。

如果换一种情况： 若接口在某个 CANN 版本中使用不同的 Context 类型或错误码，需以当前版本官方接口为准，但“先检查、后解引用”的原则不变。

代码： GetInputShape(0) 与 GetInputDesc(0)

作用： 分别取得输入 Tensor 的形状/存储形状和类型等描述信息。

为什么这样写： 元素数量来自 Shape，是否可走 FP16 Kernel 来自 DataType；两种信息不能相互替代。

知识点： 0 表示第一个输入 x；多输入算子需要按各输入定义读取相应索引。

如果换一种情况： 支持多输入或可选输入时，每个输入都要做存在性、Shape 和类型兼容性检查。

代码： inputDesc->GetDataType() != ge::DT_FLOAT16

作用： 限制算子只接受 Float16。

为什么这样写： Host 中 FP16_BYTES = 2，并且文档里的 Tanh Kernel 按 DTYPE_X/DTYPE_Y 的 FP16 场景设计；允许其他类型会造成字节数、DMA 对齐或数学 API 类型不匹配。

知识点： 类型检查应在计算字节数之前；否则使用错误的元素宽度可能使校验“看似通过”但实际搬运不正确。

如果换一种情况： 支持 Float32 时要同时放开 OpDef 类型集合、修改 FP16_BYTES 为通用 sizeof 逻辑、确认 Exp/Div 支持，并重新测试精度和性能；Int32 通常需要独立转换/计算路径。

扩展与变体

异常输入还应考虑空 Shape、未知维度、零维度、输出描述缺失和格式不兼容；具体可获得的接口以当前 CANN 版本为准。

动态 Shape 不能只缓存一次静态长度，应在每次 Tiling 调用时依据当次 Context 重新计算。

高可靠场景可在失败路径记录日志或可诊断信息，但不得在 Kernel 内假定 Host 检查一定不会被绕过。

2.2.5 计算输入元素总数

逐行注释后的代码

const int64_t totalLength64 = // 用有符号 64 位临时变量保存 Shape 计算出的元素数量。

    inputShape->GetStorageShape().GetShapeSize(); // 读取输入存储 Shape 的总元素数。

if (totalLength64 <= 0 || // 拒绝空 Tensor、非法负值或无法处理的零长度。

    totalLength64 > // 开始比较元素数是否超出 Kernel Tiling 字段可表示范围。

        std::numeric_limits<uint32_t>::max()) { // 取得 uint32_t 的最大值，防止窄化转换截断。

    return ge::GRAPH_FAILED; // 元素数不在有效 uint32_t 范围内时返回失败。

}

const uint32_t totalLength = // 声明传给 Tiling 数据和 Kernel 的 32 位元素总数。

    static_cast<uint32_t>(totalLength64); // 在已验证范围后安全地从 int64_t 显式转换为 uint32_t。

逐行原理讲解

代码： GetStorageShape().GetShapeSize()

作用： 获得输入 Tensor 依据存储 Shape 计算的总元素数量。

为什么这样写： 后续 Core 分块、Tile 分块和 GM 下标都需要总元素数；使用存储 Shape 与实际内存布局保持一致。

知识点： ShapeSize 是元素数，不是字节数；字节数要在知道数据类型后乘元素字节数。

如果换一种情况： 若算子对逻辑 Shape 和存储 Shape 的处理不同，需要明确选择哪一个；带 Padding/特殊格式的场景尤其要以框架定义为准。

代码： std::numeric_limits<uint32_t>::max()

作用： 得到 uint32_t 的最大安全值，用来保护后续窄化转换。

为什么这样写： 结构体中的 totalLength 是 uint32_t；若 int64_t 值更大，static_cast 会截断，导致 Kernel 分片长度和真实输入不一致。

知识点： 这是“先范围检查，后类型转换”的 C++ 防溢出模式；<= 0 同时拒绝不支持的空输入。

如果换一种情况： 要支持空 Tensor 时应定义明确语义，例如成功返回且 BlockDim 为 0/不启动 Kernel；不能只是删掉 <= 0 检查。

代码： static_cast<uint32_t>(totalLength64)

作用： 把已经验证合法的 64 位元素数写入 32 位变量。

为什么这样写： 显式转换表达了窄化是经过刻意检查的，也避免隐式有符号/无符号转换造成告警。

知识点： static_cast 不会自动执行范围验证，因此必须依赖前面的 numeric_limits 检查。

如果换一种情况： 超大数据必须端到端改成 uint64_t：Tiling 结构字段、Kernel 变量、偏移乘法和相关 API 的可接受范围都要一起审查。

扩展与变体

对大数据量，除总长度外还要检查 tileLength * sizeof(T)、blockIdx * blockLength、tileNum * BUFFER_NUM 等乘法是否可能溢出。

对动态 Shape，在运行时获取的 Size 仍需要经过相同范围检查；不要用编译期常量替代。

Float16/Float32/Int32 的元素计数逻辑相同，区别仅在后续字节数和计算 API 支持性。

2.2.6 计算分块参数

逐行注释后的代码

if (totalLength % BLOCK_DIM != 0) { // 要求总元素数能够被 8 个 AI Core 均匀分配。

    return ge::GRAPH_FAILED; // 无法均分时，当前固定分块策略不生成 Tiling。

}

const uint32_t blockLength = // 声明单个 AI Core 要处理的元素数。

    totalLength / BLOCK_DIM; // 将总元素数平均分给 8 个 Block/Core。

constexpr uint32_t LOOP_COUNT = // 定义每个 Core 的总 Tile 循环次数。

    TILE_NUM * BUFFER_NUM; // 8 个逻辑 Tile 组乘双缓冲 2，得到 16 次循环。

if (blockLength == 0 || // 拒绝没有任何元素可处理的 Core 分片。

    blockLength % LOOP_COUNT != 0) { // 要求单 Core 数据能够被 16 个等长 Tile 完整划分。

    return ge::GRAPH_FAILED; // 不能整除时拒绝，避免 Kernel 的 tileLength 截断而漏数据。

}

const uint32_t tileLength = // 声明单次 CopyIn/Compute/CopyOut 处理的元素数。

    blockLength / LOOP_COUNT; // 将本 Core 元素数均分为 16 个等长 Tile。

逐行原理讲解

代码： totalLength % BLOCK_DIM != 0

作用： 验证所有 Core 可以得到同样大的工作区。

为什么这样写： 当前 Kernel 只由 totalLength / blockNum 得到一个统一的 blockLength，没有携带尾块元数据。

知识点： BLOCK_DIM 在 Host 侧决定 SetBlockDim，对应 Kernel 中 GetBlockNum() 的预期值；两端分块规则必须一致。

如果换一种情况： 可改为不均匀分块：根据 GetBlockIdx() 计算每个 Core 的起始和实际长度，并把尾部处理加入 Kernel。

代码： LOOP_COUNT = TILE_NUM * BUFFER_NUM

作用： 把“每组 Tile 数”和“双缓冲槽位数”合成实际循环次数。

为什么这样写： 当前 Process 对每个 progress 执行一次完整的搬运、计算、写回，必须有 16 次才能覆盖 8 * 2 个等长 Tile。

知识点： 这不表示 Tanh 计算两次；两个缓冲区轮转承载不同 Tile，从而为搬运/计算流水创造条件。

如果换一种情况： 单缓冲 LOOP_COUNT = TILE_NUM；多缓冲时同步修改 Kernel BUFFER_NUM、Queue 模板深度和所有整除检查。

代码： blockLength % LOOP_COUNT != 0 与 tileLength

作用： 只接受能被 16 整除的本 Core 数据，并计算相同的单 Tile 长度。

为什么这样写： 整数除法会向下截断；若不检查，最后余下的元素没有任何 progress 覆盖。

知识点： 以文档固定值推导：tileLength = totalLength / (8 * 8 * 2) = totalLength / 128。

如果换一种情况： 设计 fullTileCount 和 tailLength，完整 Tile 用原路径，尾 Tile 用实际元素数或 Padding 路径。

扩展与变体

当前又要求 32 字节 DMA 对齐；对于 FP16，tileLength 必须是 16 的倍数，因此总长度在固定 8 * 8 * 2 分块下需为 128 * 16 = 2048 的倍数。

调大 TILE_NUM 会减少每个 Tile 的大小，可能更容易违反对齐或使 Local Memory 利用率不佳；调小则增加单 Tile 内存占用。

若换到 AI Core 数量不同的设备，不宜无条件保留 BLOCK_DIM = 8，应根据硬件资源、任务规模和性能测试设置。

2.2.7 检查数据搬运对齐

逐行注释后的代码

if (tileLength == 0 || // 拒绝零元素 Tile，避免无效搬运和后续计算。

    (tileLength * FP16_BYTES) % // 将 Tile 元素数换算为一次 DMA 的字节数后取余。

        DMA_ALIGN_BYTES != 0) { // 要求该字节数是 32 的整数倍。

    return ge::GRAPH_FAILED; // 不满足当前 DMA 对齐策略时拒绝生成 Tiling。

}

逐行原理讲解

代码： tileLength * FP16_BYTES

作用： 将“元素数量”换算为每次搬运的数据字节数。

为什么这样写： DMA 对齐约束以字节表达；文档限制类型为 Float16，所以每元素 2 字节。

知识点： FP16_BYTES = 2 时，32 字节对应 16 个元素；这项检查确保 DataCopy 的固定 Tile 大小满足文档使用的搬运策略。

如果换一种情况： 应优先写成 tileLength * sizeof(DTYPE_X) 或通过数据类型得到元素字节数，避免支持 Float32 后遗忘修改常量。

代码： % DMA_ALIGN_BYTES != 0

作用： 判断单 Tile DMA 字节数是否不是 32 的倍数。

为什么这样写： 不对齐的长度可能不符合当前硬件/接口路径的搬运要求，或需要效率更低的尾部处理；文档选择直接在 Host 拒绝。

知识点： 这里检查的是传输大小的整除关系；实际地址对齐、DMA 参数约束和是否支持非对齐尾搬运，仍需以当前 CANN 版本官方接口为准。

如果换一种情况： 若平台支持尾部非对齐搬运，保留完整 Tile 的对齐快路径，并为尾部单独设置长度/填充；不要把尾部悄悄截断。

扩展与变体

Float32/Int32 各为 4 字节，32 字节对齐通常要求 tileLength 为 8 的倍数；8 位类型则通常要求 32 的倍数。实际 DMA 限制仍以目标 CANN/硬件接口为准。

临时 Buffer 大小也按 tileLength * sizeof(临时元素类型) 计算；若把中间结果提升为 FP32，不能继续按 FP16 字节数分配。

为处理任意输入规模，可以向上对齐 Tile 分配空间，但计算/写回只能处理 validLength，避免将填充数据写进输出。

2.2.8 写入 Tiling 数据

逐行注释后的代码

auto* rawTilingData = // 获取框架提供的可写原始 Tiling 缓冲区对象。

    context->GetRawTilingData(); // 取得用于向 Kernel 传递参数的存储描述。

if (rawTilingData == nullptr || // 确认 Tiling 缓冲区对象本身存在。

    rawTilingData->GetData() == nullptr || // 确认可写原始字节地址存在。

    rawTilingData->GetCapacity() < // 开始检查缓冲区容量。

        sizeof(TanhCustomTilingData)) { // 要求至少能容纳两个 uint32_t 字段组成的结构体。

    return ge::GRAPH_FAILED; // 缓冲区不存在或空间不足时停止，防止空指针/越界写入。

}

TanhCustomTilingData tilingData { // 按结构体字段顺序构造本次调用的 Tiling 参数对象。

    totalLength, // 初始化 totalLength 字段，传递输入总元素数。

    TILE_NUM // 初始化 tileNum 字段，传递每个 Core 的逻辑 Tile 组数。

}; // 结束聚合初始化。

std::memcpy( // 将平凡 Tiling 结构的全部字节复制到框架原始缓冲区。

    rawTilingData->GetData(), // 目标是框架提供的 Tiling 内存起始地址。

    &tilingData, // 源是 Host 栈上的 Tiling 结构对象地址。

    sizeof(tilingData)); // 精确复制该结构的实际字节数。

rawTilingData->SetDataSize( // 向框架登记本次真正写入的 Tiling 数据长度。

    sizeof(tilingData)); // 设置为与 memcpy 一致的结构体字节数。

逐行原理讲解

代码： GetRawTilingData()、GetData()、GetCapacity()

作用： 获得参数传递缓冲区，并在写入前检查对象、数据地址和容量。

为什么这样写： 三层检查分别防止空对象、空存储和结构体溢出；任何一项遗漏都可能导致 Host 崩溃或破坏框架内存。

知识点： 容量是可写上限，SetDataSize 是实际有效字节数；两者不能混淆。

如果换一种情况： 若结构体扩容，容量检查和 SetDataSize 会随 sizeof(TanhCustomTilingData) 自动变化，但 Kernel 端也必须同步更新。

代码： TanhCustomTilingData tilingData { totalLength, TILE_NUM };

作用： 把 Host 校验后的分块结果组织成共享结构。

为什么这样写： 聚合初始化按声明顺序填充字段，和 Kernel 侧 tilingData.totalLength、tilingData.tileNum 的读取顺序一致。

知识点： 结构体中不要放 Host 指针、std::string 或虚函数对象；Kernel 只能解析稳定、可复制的字节布局。

如果换一种情况： 如果 Tile 数需要由性能模型动态决定，改写第二个初始化值即可，但仍要重新完成整除、对齐和 Local Memory 校验。

代码： std::memcpy(...) 与 SetDataSize(...)

作用： 把 Host 栈对象按字节写入 Tiling 存储，并告知框架有效数据长度。

为什么这样写： Kernel 入口的 GET_TILING_DATA(tilingData, tiling) 会从这段原始字节中解码同一结构；仅复制不设置数据大小可能让框架不知道有效长度。

知识点： Host 写入和 Kernel 读取形成完整数据链：TilingFunc -> 原始 Tiling 缓冲 -> Kernel 入口宏 -> op.Init。

如果换一种情况： 需要版本兼容时可以在结构体首部加版本字段，并在 Kernel 读取后校验；这会改变布局，必须同步升级所有端。

扩展与变体

Tiling 中可加入 tailLength、每 Core 长度、循环次数、对齐后的临时空间大小等信息，以支持非整除或动态分块。

Workspace 布局也可由 Tiling 传递偏移/大小；所有偏移应使用足够宽的无符号类型，并做容量检查。

对异常输入，应在写入前完成所有检查；一旦返回失败，不应留下被框架误认为有效的半成品 Tiling 数据。

2.2.9 设置 Workspace 和 BlockDim

逐行注释后的代码

size_t* workspaceSizes = // 声明指向框架返回的 Workspace 大小数组的指针。

    context->GetWorkspaceSizes(1); // 请求一个 Workspace 槽位的大小数组。

if (workspaceSizes == nullptr) { // 检查框架是否成功提供 Workspace 大小存储。

    return ge::GRAPH_FAILED; // 无法登记 Workspace 大小时返回失败，避免空指针写入。

}

workspaceSizes[0] = 0; // 声明第 0 个 Workspace 槽位需要 0 字节，因为当前算子只用 GM、Queue 和 TBuf。

context->SetBlockDim(BLOCK_DIM); // 将 Kernel 启动的 Block/AI Core 数设置为 8，与 Host 分块规则保持一致。

return ge::GRAPH_SUCCESS; // 所有校验、Tiling 写入和启动配置成功后向框架返回成功。

逐行原理讲解

代码： GetWorkspaceSizes(1) 与空指针检查

作用： 申请/取得一个 Workspace 大小登记槽，并确认返回存储可用。

为什么这样写： 即使当前 Workspace 为 0，仍需按当前接口约定提供大小信息；检查能防止框架侧资源异常时写入空地址。

知识点： Workspace 是框架在 GM 中为算子临时工作区准备的额外内存，不等同于 AI Core 的 Local Memory、Queue 或 TBuf。

如果换一种情况： 实际需要多个 Workspace 时，传入相应槽位数，逐一填写大小和定义布局；具体接口语义以当前 CANN 版本官方接口为准。

代码： workspaceSizes[0] = 0

作用： 明确告知框架当前算子无需额外的 GM Workspace。

为什么这样写： 当前 Tanh 中间值全部放在 Local Memory 的三个 TBuf 中，输入/输出直接通过 GM Tensor 搬运，不需要额外全局临时区。

知识点： 设置 0 不代表“没有临时内存”，而是“没有由框架单独分配的 GM Workspace”；Queue/TBuf 仍会占用片上 Local Memory。

如果换一种情况： 例如需要大规模中间结果、归约缓冲或跨 Core 协作数据时，Host 应设置非零字节数，Kernel 入口映射并按约定使用 workspace。

代码： context->SetBlockDim(BLOCK_DIM)

作用： 指定本次 Kernel 应启动 8 个 Block/AI Core。

为什么这样写： Kernel 侧 GetBlockNum() 和 GetBlockIdx() 依赖实际启动配置；若这里与 totalLength / BLOCK_DIM 的分块假设不同，覆盖范围会出错。

知识点： SetBlockDim 是 Host 到执行网格的并行度声明；它与 BLOCK_DIM 的均分校验、Kernel 的块偏移公式构成闭环。

如果换一种情况： 调整 BlockDim 后，必须重算 blockLength、Tile 对齐和性能；不能只改 SetBlockDim 而保留旧的 Host 校验常量。

代码： return ge::GRAPH_SUCCESS

作用： 告知图框架 Tiling 已成功生成且可用于启动 Kernel。

为什么这样写： Host 回调通常通过状态码传递成功/失败，成功不能遗漏返回值。

知识点： 前面的所有失败路径提前返回，故执行到此处意味着输入、长度、分块、对齐、容量、Workspace 和 BlockDim 均已经通过。

如果换一种情况： 若框架需要区分更多错误原因，可按当前 CANN API 使用更具体的状态/日志机制；不要返回成功后再依赖 Kernel 静默修复 Host 侧错误。

扩展与变体

加入 Workspace 后，Host 需计算 workspaceSizes[0]（或多个槽位）的准确字节数；Kernel 入口去掉 (void)workspace，将其以合适的 GM 视图绑定并防止越界。

Workspace 用于跨 Tile/跨 Core 临时数据时，需要考虑初始化、同步/依赖关系和多 Core 访问冲突；不能把它当作自动线程安全的共享区。

性能优化中，应在目标设备上测量不同 BlockDim 的吞吐与带宽利用率，避免仅依据理论 Core 数设置最大值。

2.2.10 修改硬件配置适配本地环境

逐行注释后的代码

this->AICore().AddConfig("ascend910b"); // 文档给出的原始配置：将算子 AI Core 编译目标设为 ascend910b。

this->AICore().AddConfig("ascend310b"); // 本地 Atlas 200I A2 DK 验证时改用的配置：将目标设为 ascend310b。

实际工程中两行是“二选一”的替换关系：本地适配时保留 ascend310b，而不是同时调用两次。文档说明考试默认运行环境是 ascend910b，本地 Atlas 200I A2 DK 验证则临时改为 ascend310b。

逐行原理讲解

代码： this->AICore().AddConfig("ascend910b")

作用： 指定算子 AI Core 相关构建/运行配置的目标型号为 ascend910b。

为什么这样写： 文档明确说明考试默认运行环境的硬件目标是 ascend910b，因此交付到该环境时需使用对应配置。

知识点： 目标芯片会影响可用指令能力、编译产物和运行兼容性；这不是 Kernel Tanh 数学公式本身的一部分。

如果换一种情况： 在 Atlas 200I A2 DK 本地部署时，不能继续用 910b 目标，应按文档替换为 310b；其它型号要以实际设备、CANN 支持列表和构建要求为准。

代码： this->AICore().AddConfig("ascend310b")

作用： 把 AI Core 目标切换为 ascend310b，以生成可匹配本地 Atlas 200I A2 DK 的算子二进制。

为什么这样写： 文档说明该开发板本地验证对应 ascend310b；目标不匹配可能导致编译、加载或执行阶段不兼容。

知识点： Host 配置和工程构建配置都必须指向目标设备；仅改一处可能仍生成错误目标的产物。

如果换一种情况： 回到考试 ascend910b 环境时恢复 ascend910b，并重新完整构建和验证；不要把为本地设备做的配置当成通用性能优化。

扩展与变体

从 ascend310b 改回 ascend910b 时，恢复 AddConfig("ascend910b") 并清理/重新构建目标产物，随后在目标环境验证；不能混用不同目标生成的二进制。

换到其它芯片时，先确认该 CANN 版本是否支持该目标字符串、该设备的 AI Core 资源和当前算子 API；BLOCK_DIM = 8 也应重新评估，而非默认照搬。

硬件适配不应绕过数据类型、DMA 对齐、Local Memory 容量和数值精度测试；设备能编译不等于该分块策略一定最优或正确。

第 2 节关键关系汇总

Host: totalLength / BLOCK_DIM = blockLength

Host: blockLength / (TILE_NUM * BUFFER_NUM) = tileLength

Host: 写入 { totalLength, TILE_NUM } 到 TanhCustomTilingData

  ↓

Kernel: GetBlockNum / GetBlockIdx 划分每个 AI Core 的 GM 分片

Kernel: loopCount = tileNum * BUFFER_NUM

Kernel: 每个 progress 处理 [progress * tileLength, (progress + 1) * tileLength)

在文档的固定参数下：BLOCK_DIM = 8、TILE_NUM = 8、BUFFER_NUM = 2，因此每个 Core 处理 16 个等长 Tile；FP16 每元素 2 字节，要求每 Tile 的 DMA 长度满足 32 字节对齐，故 tileLength 至少应为 16 的倍数，固定策略下 totalLength 需要为 2048 的整数倍。对非整除、动态 Shape、非 FP16、大数据溢出、需要 Workspace 或不同芯片的情况，必须同时修改 Host Tiling、共享结构、Kernel 分支/Buffer 配置和目标构建配置，不能只改其中一处。

3.执行bash程序完成全部脚本

bash build.sh

然后到AclNNInvocation目录为Aclnn单算子API调用方式调用算子的测试工程目录，bash run.sh

完成考试。

Ascend C 算子开发与优化全景解析指南

前言与工程背景说明  本指南系统性梳理了从“工程可运行”到“算子融合与流水线重叠”的完整 Ascend C 算子优化方法论。  核心定位：配套的示例代码（如 TanhCustom-3.0.rar）属于“教学骨架与优化训练框架”，旨在展示完整的参数设计、内存拓扑和编译调度逻辑；在硬件 Kernel 侧仍保留有若干待补充的实现（TODO）。本文将深入拆解其背后的工程原理、底层硬件机制与排查避坑指南，帮助初学者建立扎实的 Ascend C 算子开发与调优思维。

目录

工程结构与运行故障排查 (Engineering & Troubleshooting)

Host-Device 轻量级参数 ABI 设计与 Tiling 机制

尾块处理与硬件数据对齐 (Tail Processing & Alignment)

向量化计算与双缓冲机制 (Vectorization & Double Buffering)

科学基准测试与性能统计 (Benchmarking & Profiling)

连续访存与内存布局优化 (Memory Access Patterns)

Tile 分块多维调优模型 (Tile Tuning Framework)

循环展开与指令级并行 (Loop Unrolling)

多 AI Core 并行划分算法 (Multi-Core Workload Distribution)

1. 工程结构与运行故障排查 (Engineering & Troubleshooting)

在 NPU 算子开发中，最棘手的问题通常是“程序运行返回 ErrorCode 0，但数据完全未计算或输出全 0”。由于 Host（CPU）与 Device（NPU）存在异步执行队列，许多设备侧的崩溃或越界不会立即反映在 CPU 的函数返回值上。

1.1 五维链路一致性检查机制

必须严格保证以下 5 个维度在 Python 伪代码/测试层、AclNN 封装层、算子注册层、Host Tiling 逻辑层与 Device Kernel 实现层完全一致：

Shape（张量形状）

：如 [Batch, Channel, H, W] 的维度顺序。

DataType（数据类型）

：如 ACL_FLOAT16 与 Ascend C 的 half 对应。

Data Layout（内存布局）

：如 ND / NCHW / NHWC。

Input/Output Order（输入输出参数顺序）

：避免将 scale 和 bias 传反。

Byte Size（字节对齐长度）

：确保申请的 Buffer 能够承载全部数据。

[Python Test Script] ──(Shape, Dtype)──> [AclNN Invoker]

                                               │

[Device Kernel] <──(TilingData ABI)─── [Host Tiling Struct]

1.2 故障排查标准检查清单 (Checklist)

输入文件校验

：

检查输入 

.bin 文件是否成功打开并读取。

校验文件总字节数：$\text{File Byte Size} == \text{Total Elements} \times \text{sizeof(dtype)}$。若不相等，说明数据生成脚本与 C++ 测试入口的类型定义冲突（如生成了 FP32 却按 FP16 读取）。

内存与 ACL 状态

：

检查 

aclInit()、aclrtSetDevice()、aclrtMalloc() 等 API 返回状态码。

校验内存释放路径：在 

catch 或异常退出分支，必须正确调用 aclrtFree() 与 aclrtDestroyStream()，防止发生 NPU 显存泄漏。

错误分层诊断

：

Host 端错误

：指针为空、文件读取失败、入参逻辑校验不通过。

算子注册错误

：aclnn 对应的 JSON 配置文件中输入输出类型与实际 C++ 函数签名不匹配。

Tiling 错误

：Host 计算出的 tileLength 超过设备侧 Local Memory 硬件上限，导致设备初始化失败。

Kernel 执行错误

：非法内存跨界访问（Out-of-bounds Read/Write），触发设备端 Hardware Trap（可利用 export ASCEND_SLOG_PRINT_TO_STDOUT=1 查看 NPU 日志）。

2. Host-Device 轻量级参数 ABI 设计与 Tiling 机制

Ascend C 的动态 Shape 算子依赖 Host 端的 Tiling（动态分块）机制。CPU 在 Run-time 计算出数据切割策略，并将其封装为轻量级结构体，通过专门的控制通道注入到 NPU AI Core 的 Kernel 中。

2.1 核心参数定义

$N$ (

totalLength)：待处理的数据元素总数。

BLOCK_DIM

：调度的物理/逻辑 AI Core 数量。

TILE_NUM

：单个 AI Core 内部需要循环处理的逻辑 Tile 块数。

BUFFER_NUM

：Local Memory 中用于 Ping-Pong（双缓冲）的 Queue 深度（通常取 1 或 2）。

tileLength

：单个 Tile 每次处理的数据元素个数。

2.2 基础参数演算公式

若不考虑余数，最理想的分块公式为：$$\text{blockLength} = \lfloor \frac{\text{totalLength}}{\text{BLOCK_DIM}} \rfloor$$$$\text{tileLength} = \lfloor \frac{\text{blockLength}}{\text{TILE_NUM} \times \text{BUFFER_NUM}} \rfloor$$

2.3 共享结构体与传递路径 (ABI Design)

Host 和 Device 必须通过同构的 C++ 结构体通信，且结构体必须按固定字节对齐（使用 alignas 或特定的 C++ 宏）：

// Host 与 Kernel 共享的 Tiling 结构体定义

struct TanhCustomTilingData {

    uint32_t totalLength;

    uint32_t blockLength;

    uint32_t tileLength;

    uint32_t tileNum;

};

Host 侧打包与发送：

TanhCustomTilingData tiling;

tiling.totalLength = 10240;

tiling.blockLength = 1280;

tiling.tileLength = 128;

tiling.tileNum = 10;

​

// 使用 Ascend C 提供的 Context 传递 API

optiling::ByteBuffer tilingData;

tilingData.write(reinterpret_cast<uint8_t*>(&tiling), sizeof(TanhCustomTilingData));

// 调用 SetDataSize 将 Tiling 数据挂载至 Kernel 启动参数中

Kernel 侧解包接收：

extern "C" __global__ __aicore__ void tanh_custom(

    GM_ADDR x, GM_ADDR y, GM_ADDR tilingGM) {

    // 从 Global Memory 解包 TilingData

    GET_TILING_DATA(tilingData, tilingGM);

    // 初始化 Kernel 实例，传入参数

    KernelTanh op;

    op.Init(x, y, tilingData.totalLength, tilingData.tileLength, ...);

    op.Process();

}

3. 尾块处理与硬件数据对齐 (Tail Processing & Alignment)

在真实业务场景中，输入长度 $N$ 极少能够刚好被 BLOCK_DIM 和 tileLength 整除。尾块（Tail）处理是决定算子通用性与内存安全的关键。

3.1 逻辑元素与物理边界示意

例如：总长度 $N = 10$，单个 Tile 的逻辑长度 $T = 4$。计算区间切分为：

Tile 0: $[0, 4) \Rightarrow \text{valid} = 4$

Tile 1: $[4, 8) \Rightarrow \text{valid} = 4$

Tile 2: $[8, 10) \Rightarrow \text{valid} = 2$ （

尾块）

尾块的有效元素个数计算公式：$$\text{validLength} = \min(\text{tileLength}, \text{totalLength} - \text{offset})$$

3.2 硬件数据对齐（32-Byte Alignment）

关键概念：Ascend 硬件架构的 DMA 数据搬运指令（如 DataCopy）对 Global Memory (GM) 和 Local Memory (UB) 之间的地址和搬运长度有严苛的32 字节对齐要求。

对于 FP16 数据（1 个元素占用 2 字节）：$$32 \text{ Bytes} = 16 \text{ FP16 Elements}$$

如果尾块只有 2 个元素（4 字节），直接调用 DataCopy 搬运 4 字节会导致硬件触发总线错误（Bus Error）或数据损坏。

[Element 0][Element 1] | [Padding Element 2 ~ 15 (Trash Data)]

|<───── 4 Bytes ──────>|

|<────────────────────── 32 Bytes DMA Minimum Transfer ───────────────────>|

3.3 尾块安全处理方案

Padding 对齐填充搬运

：向上对齐到 16 元素的整数倍进行 DMA 搬运：$$\text{copyLength} = \text{ALIGN_UP}(\text{validLength}, 16)$$

计算掩码控制（Mask Compute）

：在 UB 内进行向量计算时，通过设置 SetVectorMask 指令，仅对前 validLength 个元素进行实际计算，其余填充位不触发计算或避免产生异常值（如 Divide-by-Zero）。

写回保护（Masked CopyOut）

：写回 GM 时，只搬运对齐后的数据，同时保证写回目标区域不超出用户分配的真实内存边界；若超越边界，则需使用标量标定写回或临时 UB 缓冲区进行拼装。

4. 向量化计算与双缓冲机制 (Vectorization & Double Buffering)

Ascend C 采用显式内存管理机制，硬件拓扑分为 Global Memory (DRAM) 和 Local Memory (Unified Buffer / UB)。向量算子的基本执行管道为 CopyIn -> Compute -> CopyOut。

+-------------------------------------------------------------------+

|                        Global Memory (GM)                         |

+-------------------------------------------------------------------+

       │ DataCopy (DMA)                             ▲ DataCopy (DMA)

       ▼                                            │

+-------------------------------------------------------------------+

|                     Unified Buffer (Local Memory)                 |

|  +--------------------+  Vector Exec  +------------------------+  |

|  | Input Queue (VECIN)| ------------> | Output Queue (VECOUT)  |  |

|  +--------------------+               +------------------------+  |

+-------------------------------------------------------------------+

4.1 单缓冲 (Single Buffer) 执行流程

单缓冲下，硬件流水线处于串行等待状态：

Tile 0: [ CopyIn ]--->[ Compute ]--->[ CopyOut ]

Tile 1:                                          [ CopyIn ]--->[ Compute ]--->[ CopyOut ]

缺点：DMA 搬运时 Vector 单元闲置；Vector 计算时 DMA 闲置。

4.2 双缓冲 (Double Buffering / Ping-Pong) 机制

通过将 Local Memory 逻辑上拆分为两块相同的 Buffer（Buffer 0 和 Buffer 1），实现 DMA 搬运与 Vector 计算的时域重叠（Overlap）。

Tile 0 (Buf 0): [ CopyIn ]--->[ Compute ]--------->[ CopyOut ]

Tile 1 (Buf 1):               [ CopyIn ]--->[ Idle ]--------->[ Compute ]--->[ CopyOut ]

4.3 代码实现拓扑

// 1. 定义 Pipe 与 Queue (BUFFER_NUM = 2 代表启用双缓冲)

TPipe pipe;

TQue<QuePosition::VECIN, 2> inQueue;   // 深度为 2 的输入队列

TQue<QuePosition::VECOUT, 2> outQueue; // 深度为 2 的输出队列

// 2. 初始化申请 Local 空间

pipe.InitBuffer(inQueue, 2, tileLength * sizeof(half));

pipe.InitBuffer(outQueue, 2, tileLength * sizeof(half));

// 3. 核心流水线循环

for (int32_t i = 0; i < tileNum; ++i) {

    // Stage 1: CopyIn

    LocalTensor<half> inLocal = inQueue.AllocTensor<half>();

    DataCopy(inLocal, gmIn[i * tileLength], tileLength);

    inQueue.EnQue(inLocal); // 入队后允许 Compute 消费

    // Stage 2: Compute

    LocalTensor<half> inLocalCompute = inQueue.DeQue<half>();

    LocalTensor<half> outLocalCompute = outQueue.AllocTensor<half>();

    Tanh(outLocalCompute, inLocalCompute, tileLength); // 向量化计算

    outQueue.EnQue(outLocalCompute);

    inQueue.FreeTensor(inLocalCompute);

    // Stage 3: CopyOut

    LocalTensor<half> outLocal = outQueue.DeQue<half>();

    DataCopy(gmOut[i * tileLength], outLocal, tileLength);

    outQueue.FreeTensor(outLocal);

}

注意：双缓冲会使 Local Memory 的占用量翻倍。如果 tileLength 设置过大，会导致 UB 内存溢出（Out of Local Memory），因此需在 Tile 大小与双缓冲之间寻找最佳平衡点。

5. 科学基准测试与性能统计 (Benchmarking & Profiling)

在评估算子性能时，简单的 CPU 端 gettimeofday() 耗时统计具有极大的欺骗性，因为 aclrtMemcpyAsync 和 Kernel 启动均为异步非阻塞调用。

5.1 科学评测方法论

预热 (Warm-up)

：首次运行包含 Driver 初始化、指令 Cache 加载与 Context 建立，需预热 5~10 次，剔除冷启动干扰。

多轮采样与稳态统计

：进行 100+ 次独立迭代，记录全部原始样本。

统计指标选择

：

Median（中位数）

：消除个别系统中断引发的离群极值。

P95 / P99（百分位数）

：评估长尾延迟与稳定性。

均值与标准差

：反映性能波动幅度。

交替基准测试 (A/B Testing)

：Baseline 算子与 Candidate 优化算子交替执行（A-B-A-B...），抵消芯片升温调频（Thermal Throttling）带来的物理偏差。

5.2 统计耗时的四层视角

必须在日志与测试套件中明确区分以下 4 个层面的耗时：

[Host Main Process]

  ├── Host End-to-End Time (包含 CPU 数据准备、校验、系统调度)

  └── ACL API Call Time (aclnnExec... 异步提交耗时，通常只有几微秒)

        │

[NPU Stream Barrier]

  └── Stream Synchronize Time (Host 显式等待 Stream 完成的阻塞耗时)

        │

[NPU Hardware Timeline]

  └── Kernel Device Execution Time (芯片 Profiler 采集到的真实 Core 执行时间)

6. 连续访存与内存布局优化 (Memory Access Patterns)

NPU 的 DMA 搬运引擎对于连续内存地址访问（Contiguous Access）具备极高的吞吐效率；而对于跨步访问（Strided Access）或离散访问，吞吐量会急剧下降。

6.1 二维 Tensor 的 Strided 与 Contiguous 内存布局

考虑一个 Shape 为 $[R, C]$ 的 2D 张量：逻辑坐标 $(r, c)$ 在连续内存中的线性偏移计算为：$$\text{Offset} = r \times C + c$$

Row-Major (C-Contiguous):

[Row 0, Col 0][Row 0, Col 1] ... [Row 0, C-1] [Row 1, Col 0] ...

|<──────────────────────────────────────────>|

           一次 DMA 大块连续搬运效率极高

若对该张量进行按列转置访问（Stride 为 $C$）：

每次 DMA 只能搬运 1 个元素，产生大量高延迟的 DMA 请求头，硬件总线利用率降低到 5% 以下。

6.2 内存访问优化原则

Tensor Flatten（张量展平）

：对于逐元素（Element-wise）算子，若内存布局连续，可忽略多维 Shape，直接降维展平为 1D 数组 [N] 统一处理。

拒绝对非连续 View 直接计算

：若输入的 PyTorch / MindSpore Strided Tensor 非连续，优先在 Host/Front-end 调用 .contiguous() 进行预处理，或在 Kernel 中使用专用转置 Copy 指令（如 DataCopy2D）。

显式内存转换成本核算

：如果为了连续计算而引入转置（Transpose），必须将转置算子的开销计入端到端（E2E）性能评价中。

7. Tile 分块多维调优模型 (Tile Tuning Framework)

Tile 大小（tileLength）的选择是一个多维权衡（Trade-off）的工程问题，不能简单认为“Tile 越长越快”。

7.1 Local Memory 静态预算模型

假定算子需要 1 个 Input Buffer、1 个 Output Buffer 和 1 个 Intermediate Temporary Buffer，且采用双缓冲（depth = 2），硬件 UB 总容量为 $C_{\text{UB}}$（如 256 KB）：

$$\text{Memory Required} = \Big( \text{depth} \times 1 + \text{depth} \times 1 + 1 \Big) \times \text{tileLength} \times \text{sizeof(dtype)} \le C_{\text{UB}}$$

求解可得 tileLength 的绝对上限。

7.2 影响 Tile 调优的多维变量

                    ┌─────────────────────────┐

                    │ Tile Size (tileLength)  │

                    └────────────┬────────────┘

         ┌───────────────────────┼───────────────────────┐

         ▼                       ▼                       ▼

【搬运效率 (DMA)】        【Vector 向量管线】     【尾块与浪费】

Tile 越大, DMA 指令      Tile 越大, 向量指令     Tile 越小, 尾块

开销占比越低, 吞吐越高    管线填充越充分, 性能好   占比越小, 算力浪费少

         │                       │                       │

         └───────────────────────┼───────────────────────┘

                                 ▼

                     寻找 Pareto 最佳平衡点

7.3 参数网格扫描 (Grid Search) 策略

设置候选 Tile 集合：$T \in 

{128, 256, 512, 1024, 2048, 4096}$（必须为 16 的倍数以满足 32-Byte 对齐）。

控制变量法

：固定 BLOCK_DIM 与输入 $N$，单变量扫描 $T$。

多规模测试

：在 Micro-batch ($N=1024$)、Medium-batch ($N=1057792$)、Large-batch ($N=67108864$) 下分别搜寻最优 Tile 参数，构建动态 Tiling 映射表。

8. 循环展开与指令级并行 (Loop Unrolling)

在 AI Core 内部，Vector 计算单元由流水线控制器（Pipeline Dispatcher）发射指令。传统的 for 循环包含循环计数器递增、条件分支跳转等标量指令，会导致向量指令发射出现停顿（Pipeline Stall）。

8.1 向量级循环展开 (Vector-Level Unrolling)

警告：切勿将向量化计算退化为标量 for 循环！此处讨论的循环展开是指以 Tile 为单位的展开。

原始 Tile 循环：

for (int32_t i = 0; i < tileNum; ++i) {

    ProcessTile(i);

}

2 路展开 (2-Way Unrolling) 模式：

int32_t mainLoop = tileNum / 2;

int32_t tailLoop = tileNum % 2;

for (int32_t i = 0; i < mainLoop; ++i) {

    // 显式重叠发射两个独立 Tile 的指令

    ProcessTile(2 * i);

    ProcessTile(2 * i + 1);

}

if (tailLoop > 0) {

    ProcessTile(tileNum - 1);

}

8.2 循环展开的利弊分析

收益

：

减少分支跳转指令（

BNE/CMP）的频率。

允许编译器在相邻 Tile 间进行指令重排（Instruction Scheduling），隐藏流水线依赖延迟。

代价/风险

：

代码体积变大

（Instruction Cache 命中率可能降低）。

寄存器压力（Register Pressure）暴增

：若展开过多，会导致寄存器溢出（Spill to Local Memory），性能反而剧烈下降。

9. 多 AI Core 并行划分算法 (Multi-Core Workload Distribution)

Ascend 芯片拥有多个独立的 AI Core（如 8/20/32 个 Core）。如何将总任务量 $N$ 均匀切割到每个 Core 上，是消除“长尾效应”（Straggler Effect）的关键。

9.1 Floor 按比例简单划分算法

$$\text{coreLength} = \lfloor \frac{N}{\text{BLOCK_DIM}} \rfloor$$

Core $k$ ($0 \le k < \text{BLOCK

_DIM}-1$) 划分区间：$[k \times \text{coreLength}, (k+1) \times \text{coreLength})$

最后一个 Core ($\text{BLOCK

_DIM}-1$) 承担所有剩余数据：$[( \text{BLOCK_DIM}-1 ) \times \text{coreLength}, N)$

缺点：若余数极大，最后一个 Core 的工作量远大于其他 Core，导致严重的长尾等待。

9.2 $q/r$ 余数平衡划分算法 (Quotient/Remainder Distribution)

设商 $q = \lfloor N / B \rfloor$，余数 $r = N \bmod B$（其中 $B = \text{BLOCK_DIM}$）。  算法逻辑：将余数 $r$ 分摊给前 $r$ 个 Core，使每个 Core 的工作量最多仅相差 1 个元素。

假设 N = 10, B = 3

计算得 q = 3, r = 1

Core 0 (分得 q + 1 = 4 元素):  [0, 4)

Core 1 (分得 q     = 3 元素):  [4, 7)

Core 2 (分得 q     = 3 元素):  [7, 10)

9.3 均摊算法 C++ 实现

// Host 侧或 Kernel 侧计算每个 Block 的偏移与长度

inline __aicore__ void GetBlockWorkload(

    uint32_t totalLength, uint32_t blockDim, uint32_t blockIdx,

    uint32_t& startOffset, uint32_t& processLength) {

    uint32_t q = totalLength / blockDim;

    uint32_t r = totalLength % blockDim;

    if (blockIdx < r) {

        processLength = q + 1;

        startOffset = blockIdx * processLength;

    } else {

        processLength = q;

        startOffset = r * (q + 1) + (blockIdx - r) * processLength;

    }

}

在 Kernel 侧，通过硬件内置 API GetBlockIdx() 获取当前 Core 的物理 ID，结合上式定位自己的 GM 内存切片，实现完全无锁的并行计算。
