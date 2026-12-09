# 昇腾算子开发 README.md

原始位置 `练习题/华为ICT算子赛道国赛四天集训_深度扩展版/02_基础与常用优化/OPT-03_尾块处理/README.md`

证据编号 `local-3efc1fd176ec58fccb14`

## 原始内容

# OPT-03 尾块与非对齐处理

技巧：OPT-03；题目：Q-03；实验：EXP-03；日期：第1天；版本：v2（2026-10-26）。

[初学者导读](../../00_修改总览/初学者导读.md) · [源码逐段导读](../../00_修改总览/真实工程逐段导读.md) · [设备构建路线](../../00_修改总览/设备构建与验收.md)

阅读顺序：[练习题](练习题.md) → [详细原理](讲解文档.md) → [操作手册](实验手册.md) → [参考答案](参考答案.md) → [代码讲解](代码讲解.md)。教师使用[课堂讲解](教师讲解.md)。

执行`python src/reference_model.py`和`python scripts/lesson.py selftest`完成CPU层。设备层需要完成参考Ascend工程TODO并核实SDK，不能将CPU模型当成设备实现。

旧src/README_reference_impl.cpp保留历史用途，仅含注释；旧gen_specs.py只列规格，check.ps1只列文件。新lesson.py负责实际数据生成、严格校验与已有性能CSV统计。
