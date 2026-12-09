# 历史报错签名索引

编译器与执行诊断按签名归并。具体解决过程见同一会话轮次，人工核对的案例见 G-case-library。

## 诊断签名

### error-fb49460337166ce0 PadV3Grad

```text
修复了在Atlas 900 A2硬件上，PadV3Grad 算子因不支持[16,16,16,16] 规格的 padding 输入，执行过程上报“EZ9999”错误码的问题。
```

- [session-019fa275-fc49-7032-b635-3c2715b2fe4a 第 1 轮，第 144 行](../E-session-conversations/2026-07/019fa275-fc49-7032-b635-3c2715b2fe4a.md)

### error-3a3aa32906fb7b32 PadV3Grad

```text
a562b /home/HwHiAiUser/TanhCustom/op_kernel/tanh_custom.cpp:66:9: error: no matching function for call to 'Muls'\r
```

- [session-019fa275-fc49-7032-b635-3c2715b2fe4a 第 2 轮，第 266 行](../E-session-conversations/2026-07/019fa275-fc49-7032-b635-3c2715b2fe4a.md)

### error-3341bf08cc16c517 PadV3Grad

```text
pp:66:9: error: no matching function for call to 'Muls'\r
```

- [session-019fa275-fc49-7032-b635-3c2715b2fe4a 第 2 轮，第 266 行](../E-session-conversations/2026-07/019fa275-fc49-7032-b635-3c2715b2fe4a.md)

### error-7c4ef9d809bbfdf1 PadV3Grad

```text
uring compile phases of CompileStage.INFERCHANNEL, msg is /home/HwHiAiUser/TanhCustom/op_kernel/tanh_custom.cpp:66:9: error: no matching f\r
```

- [session-019fa275-fc49-7032-b635-3c2715b2fe4a 第 2 轮，第 266 行](../E-session-conversations/2026-07/019fa275-fc49-7032-b635-3c2715b2fe4a.md)

### error-020bb4fadc95512f PadV3Grad

```text
of CompileStage.INFERCHANNEL, msg is /home/HwHiAiUser/TanhCustom/op_kernel/tanh_custom.cpp:66:9: error: no matching function for call to '\r
```

- [session-019fa275-fc49-7032-b635-3c2715b2fe4a 第 2 轮，第 266 行](../E-session-conversations/2026-07/019fa275-fc49-7032-b635-3c2715b2fe4a.md)

### error-17c6b45710e726d2 PadV3Grad

```text
m.cpp:66:9: error: no matching function for call to 'Muls'\r
```

- [session-019fa275-fc49-7032-b635-3c2715b2fe4a 第 2 轮，第 266 行](../E-session-conversations/2026-07/019fa275-fc49-7032-b635-3c2715b2fe4a.md)

### error-c22f6fc07ce32a52 通用开发

```text
error: cannot convert ‘const gert::StorageShape*’ to ‘const
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 12 轮，第 1055 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-6dd37f617425b03d 通用开发

```text
/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:86:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)
- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1121 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-d0c6a9d9ab300cbd 通用开发

```text
32:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:82:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-afb30592c8f6c2c6 通用开发

```text
43:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:83:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-4373d4f67eb305a3 通用开发

```text
54:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:84:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-a4a59199a3d6b8c5 通用开发

```text
65:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:85:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-06354c160a67ae21 通用开发

```text
76:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:86:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-c75581fc92f4f0c7 通用开发

```text
87:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:87:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-c6c752592e722b84 通用开发

```text
98:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:88:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-4958ad3b08527794 通用开发

```text
109:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:89:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-dee9f07567b80435 通用开发

```text
120:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:90:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-09521f09061f5abd 通用开发

```text
131:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:91:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-09468845da7eea29 通用开发

```text
142:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:92:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-7c3a58ce117d8820 通用开发

```text
153:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:93:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-f1f7c2d70a236e19 通用开发

```text
164:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:94:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-92e36b9cb26cc8cc 通用开发

```text
175:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:95:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-0cc32e1c154e8b19 通用开发

```text
186:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:96:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-8d6711dc7482a670 通用开发

```text
197:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:97:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-f54fce11c5aedf14 通用开发

```text
208:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:98:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-3aa5aec2a3439be8 通用开发

```text
219:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:99:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-3471fa3a7bebc6f8 通用开发

```text
230:/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/../../include/graph/types.h:100:3: error: expected identifier
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 13 轮，第 1126 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-f4be428fd97411f8 通用开发

```text
28:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:1:1: error: expected unqualified-id
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-59c794e407f4a2cd 通用开发

```text
34:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:4:17: error: expected namespace name
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-98d303e87f4d7f18 通用开发

```text
37:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:11:33: error: unknown type name 'GM_ADDR'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-d2cc9c5fe13b66e0 通用开发

```text
40:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:11:44: error: unknown type name 'GM_ADDR'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-12532f8c2be40b04 通用开发

```text
43:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:11:62: error: unknown type name 'GM_ADDR'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-9e276620975a532e 通用开发

```text
46:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:74:5: error: unknown type name 'TPipe'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-65c85ba32df53db7 通用开发

```text
49:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:75:10: error: use of undeclared identifier 'QuePosition'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-63bc6ed7b01ba041 通用开发

```text
52:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:76:10: error: use of undeclared identifier 'QuePosition'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-ecb9e0287b8e91d3 通用开发

```text
55:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:77:10: error: use of undeclared identifier 'QuePosition'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-0712b414c94e1960 通用开发

```text
58:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:78:10: error: use of undeclared identifier 'QuePosition'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-9ea0460ad00efcc9 通用开发

```text
61:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:79:10: error: use of undeclared identifier 'QuePosition'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-cbf68605097299da 通用开发

```text
64:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:80:5: error: no template named 'GlobalTensor'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-cc0f7d8456198ef5 通用开发

```text
67:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:81:5: error: no template named 'GlobalTensor'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-60190410442120f7 通用开发

```text
70:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:82:5: error: no template named 'GlobalTensor'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-227fff3da6bc0a82 通用开发

```text
73:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:13:31: error: use of undeclared identifier 'GetBlockIdx'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-b32ce1034065fa75 通用开发

```text
76:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:14:43: error: no member named 'GetLargeBlockCount' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-7cba287565a12e5d 通用开发

```text
79:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:15:44: error: no member named 'GetBlockLength' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-ebd2a2fb37b6a39d 通用开发

```text
82:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:16:45: error: no member named 'GetSmallBlockLength' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-08ac351cd60211de 通用开发

```text
85:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:21:30: error: no member named 'GetTileLength' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1161 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-e56b55955a8155e5 通用开发

```text
30:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:13:39: error: reference to 'VectorFusionTilingData' is ambiguous
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-599efbc77b23217e 通用开发

```text
40:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:15:43: error: no member named 'GetLargeBlockCount' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-1376c2aa8f9d7f61 通用开发

```text
43:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:16:44: error: no member named 'GetBlockLength' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-870d8badfae95aa8 通用开发

```text
46:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:17:45: error: no member named 'GetSmallBlockLength' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-ec7b90914d0764e1 通用开发

```text
49:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:22:30: error: no member named 'GetTileLength' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-a934ccbf090f5d48 通用开发

```text
52:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:23:43: error: no member named 'GetAlpha' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-bbbf86b53e418872 通用开发

```text
55:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:24:42: error: no member named 'GetBeta' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-1d9523ed56cdebe6 通用开发

```text
58:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:25:43: error: no member named 'GetGamma' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-73166bf3231e6bd5 通用开发

```text
61:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:62:9: error: use of undeclared identifier 'Tanh'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-a1957117dcea7604 通用开发

```text
64:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:96:5: error: reference to 'VectorFusionTilingData' is ambiguous
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-258635c713ee6038 通用开发

```text
77:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:96:5: error: reference to 'VectorFusionTilingData' is ambiguous
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-4bb0bede87c2e7b2 通用开发

```text
90:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:96:5: error: reference to 'VectorFusionTilingData' is ambiguous
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-c9c6c568db296fa5 通用开发

```text
103:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:96:21: error: use of undeclared identifier 'tilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-a834c36d029cd66b 通用开发

```text
106:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:97:26: error: use of undeclared identifier 'tilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-1560c1c1d8489191 通用开发

```text
109:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:97:54: error: use of undeclared identifier 'tilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-ccc61d136a468850 通用开发

```text
112:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:101:29: error: use of undeclared identifier 'tilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1224 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-6240a989c3704932 通用开发

```text
61:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:62:14: error: use of undeclared identifier 'temp1'; did you mean 'temp'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1266 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-6d7fb75c03483f2c 通用开发

```text
68:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:64:13: error: use of undeclared identifier 'temp1'; did you mean 'temp'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1266 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-19a57cc6a5a39633 通用开发

```text
75:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:64:20: error: use of undeclared identifier 'temp1'; did you mean 'temp'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1266 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-1b1cc56066ca28c8 通用开发

```text
82:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:65:27: error: use of undeclared identifier 'temp1'; did you mean 'temp'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1266 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-6d766a382cc4f050 通用开发

```text
89:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:66:25: error: use of undeclared identifier 'temp1'; did you mean 'temp'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1266 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-b6ebc5a81583f2fc 通用开发

```text
96:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:101:5: error: reference to 'VectorFusionTilingData' is ambiguous
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1266 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-578333d889e9c37d 通用开发

```text
109:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:101:5: error: reference to 'VectorFusionTilingData' is ambiguous
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1266 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-11ce29458311b0ce 通用开发

```text
122:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:101:5: error: reference to 'VectorFusionTilingData' is ambiguous
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1266 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-6d36cef2df060e84 通用开发

```text
135:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:101:21: error: use of undeclared identifier 'tilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1266 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-5c0523d559dfc4e1 通用开发

```text
138:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:102:26: error: use of undeclared identifier 'tilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1266 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-f7a491ed6d449877 通用开发

```text
141:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:102:54: error: use of undeclared identifier 'tilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1266 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-09b1cd3c429b380b 通用开发

```text
/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:13:39: error: reference to 'VectorFusionTilingData' is ambiguous
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1281 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-c570d6039365b834 通用开发

```text
/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:15:43: error: no member named 'GetLargeBlockCount' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1281 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-380092b01a71e1e9 通用开发

```text
/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:16:44: error: no member named 'GetBlockLength' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1281 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-638520835fced374 通用开发

```text
28:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:14:43: error: no member named 'GetLargeBlockCount' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1304 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-eb8064abdf2b88d2 通用开发

```text
31:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:15:44: error: no member named 'GetBlockLength' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1304 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-883d9fe0694806e3 通用开发

```text
34:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:16:45: error: no member named 'GetSmallBlockLength' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1304 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-1c9b3644dcf0352c 通用开发

```text
37:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:21:30: error: no member named 'GetTileLength' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1304 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-970a50f4d6b0f338 通用开发

```text
40:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:22:43: error: no member named 'GetAlpha' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1304 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-b0f735b16cbf5d47 通用开发

```text
43:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:23:42: error: no member named 'GetBeta' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1304 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-3de9a2b2ed3a773c 通用开发

```text
46:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:24:43: error: no member named 'GetGamma' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1304 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-de92225f14e5ac9d 通用开发

```text
49:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:102:37: error: no member named 'GetBlockDim' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1304 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-67ccdb96be95c6b1 通用开发

```text
52:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:102:65: error: no member named 'GetTileLength' in 'VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1304 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-49fd7f976b61c0a9 通用开发

```text
56:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:14:43: error: no member named 'GetLargeBlockCount' in 'optiling::VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1807 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-20675349ed56a5cd 通用开发

```text
59:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:15:44: error: no member named 'GetBlockLength' in 'optiling::VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1807 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-d6655c2a082afa74 通用开发

```text
62:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:16:45: error: no member named 'GetSmallBlockLength' in 'optiling::VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1807 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-0ae3b2a6775cbbb8 通用开发

```text
65:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:21:30: error: no member named 'GetTileLength' in 'optiling::VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1807 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-be1c46e770b73b0f 通用开发

```text
68:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:22:43: error: no member named 'GetAlpha' in 'optiling::VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1807 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-597a5e594434d082 通用开发

```text
71:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:23:42: error: no member named 'GetBeta' in 'optiling::VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1807 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-669cd59aee2f08f6 通用开发

```text
74:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:24:43: error: no member named 'GetGamma' in 'optiling::VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1807 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-905c75278121a189 通用开发

```text
77:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:102:21: error: no matching constructor for initialization of 'optiling::VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1807 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-2fbf17924d5d9bbb 通用开发

```text
56:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:12:39: error: unknown type name 'VectorFusionTilingData'; did you mean 'optiling::VectorFusionTilingData'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-10f88d24fb8d79fa 通用开发

```text
64:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:14:43: error: no member named 'largeBlockCount' in 'optiling::VectorFusionTilingData'; did you mean 'largeBlockCount_'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-65bfc0501a93d907 通用开发

```text
78:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:15:44: error: no member named 'blockLength' in 'optiling::VectorFusionTilingData'; did you mean 'blockLength_'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-07c97342ef383449 通用开发

```text
92:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:16:45: error: no member named 'smallBlockLength' in 'optiling::VectorFusionTilingData'; did you mean 'smallBlockLength_'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-03fd90bf813b5820 通用开发

```text
106:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:21:30: error: no member named 'tileLength' in 'optiling::VectorFusionTilingData'; did you mean 'tileLength_'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-0cf6c739454ec46b 通用开发

```text
120:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:22:43: error: no member named 'alpha' in 'optiling::VectorFusionTilingData'; did you mean 'alpha_'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-87883a956e902f7f 通用开发

```text
134:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:23:42: error: no member named 'beta' in 'optiling::VectorFusionTilingData'; did you mean 'beta_'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-7176ffc3ac1ff1ae 通用开发

```text
148:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:24:43: error: no member named 'gamma' in 'optiling::VectorFusionTilingData'; did you mean 'gamma_'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-925f3f15045b0a5b 通用开发

```text
162:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:101:29: error: unknown type name 'VectorFusionTilingData'; did you mean 'optiling::VectorFusionTilingData'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-0f96d52b2deb70b6 通用开发

```text
182:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:102:5: error: unknown type name 'VectorFusionTilingData'; did you mean 'optiling::VectorFusionTilingData'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-c2c72862d451f41a 通用开发

```text
192:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:102:21: error: no matching constructor for initialization of 'optiling::VectorFusionTilingData'
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-acb2622d9ac87762 通用开发

```text
202:/root/ict_board_validation_20260805_161500/candidate/op_kernel/vector_fusion.cpp:102:5: error: unknown type name 'VectorFusionTilingData'; did you mean 'optiling::VectorFusionTilingData'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-c25fa98f1294b001 通用开发

```text
211:/root/ict_board_validation_20260805_161500/candidate/build_out/op_kernel/VectorFusion_ascend310b/kernel_0/kernel_meta_VectorFusion_e452d5005d2e1f8b6139058421f95165/kernel_meta/VectorFusion_e452d5005d2e1f8b6139058421f95165_603527_kernel.cpp:40:135: error: unknown type name 'VectorFusionTilingData'; did you mean 'optiling::VectorFusionTilingData'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-ff32d28ffb6e5b58 通用开发

```text
218:/root/ict_board_validation_20260805_161500/candidate/build_out/op_kernel/VectorFusion_ascend310b/kernel_0/kernel_meta_VectorFusion_e452d5005d2e1f8b6139058421f95165/kernel_meta/VectorFusion_e452d5005d2e1f8b6139058421f95165_603527_kernel.cpp:60:521: error: unknown type name 'VectorFusionTilingData'; did you mean 'optiling::VectorFusionTilingData'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-3b9a4bdd63609ad1 通用开发

```text
225:/root/ict_board_validation_20260805_161500/candidate/build_out/op_kernel/VectorFusion_ascend310b/kernel_0/kernel_meta_VectorFusion_e452d5005d2e1f8b6139058421f95165/kernel_meta/VectorFusion_e452d5005d2e1f8b6139058421f95165_603527_kernel.cpp:60:576: error: unknown type name 'VectorFusionTilingData'; did you mean 'optiling::VectorFusionTilingData'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-907b467b8894b9b0 通用开发

```text
232:/root/ict_board_validation_20260805_161500/candidate/build_out/op_kernel/VectorFusion_ascend310b/kernel_0/kernel_meta_VectorFusion_e452d5005d2e1f8b6139058421f95165/kernel_meta/VectorFusion_e452d5005d2e1f8b6139058421f95165_603527_kernel.cpp:60:631: error: unknown type name 'VectorFusionTilingData'; did you mean 'optiling::VectorFusionTilingData'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-ad9c6ff35df36300 通用开发

```text
239:/root/ict_board_validation_20260805_161500/candidate/build_out/op_kernel/VectorFusion_ascend310b/kernel_0/kernel_meta_VectorFusion_e452d5005d2e1f8b6139058421f95165/kernel_meta/VectorFusion_e452d5005d2e1f8b6139058421f95165_603527_kernel.cpp:60:686: error: unknown type name 'VectorFusionTilingData'; did you mean 'optiling::VectorFusionTilingData'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-47b8fd9da6be626c 通用开发

```text
246:/root/ict_board_validation_20260805_161500/candidate/build_out/op_kernel/VectorFusion_ascend310b/kernel_0/kernel_meta_VectorFusion_e452d5005d2e1f8b6139058421f95165/kernel_meta/VectorFusion_e452d5005d2e1f8b6139058421f95165_603527_kernel.cpp:60:741: error: unknown type name 'VectorFusionTilingData'; did you mean 'optiling::VectorFusionTilingData'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-6129be87aa242924 通用开发

```text
253:/root/ict_board_validation_20260805_161500/candidate/build_out/op_kernel/VectorFusion_ascend310b/kernel_0/kernel_meta_VectorFusion_e452d5005d2e1f8b6139058421f95165/kernel_meta/VectorFusion_e452d5005d2e1f8b6139058421f95165_603527_kernel.cpp:60:796: error: unknown type name 'VectorFusionTilingData'; did you mean 'optiling::VectorFusionTilingData'?
```

- [session-019fd078-1639-7a61-b5f6-41a86951fe12 第 14 轮，第 1833 行](../E-session-conversations/2026-08/019fd078-1639-7a61-b5f6-41a86951fe12.md)

### error-bbe3c343064f8853 通用开发

```text
Error: Invalid skill name.
```

- [session-019fe992-02aa-7892-8f5e-2ed389d9dad0 第 3 轮，第 415 行](../E-session-conversations/2026-08/019fe992-02aa-7892-8f5e-2ed389d9dad0.md)

### error-c111cc9fc1c0a564 ConcatD

```text
PASS: output_data.bin, mismatched=0/8
```

- [session-01a19a0a-ab14-7990-95f2-072d602a0084 第 11 轮，第 1097 行](../E-session-conversations/2026-11/01a19a0a-ab14-7990-95f2-072d602a0084.md)

### error-4540636a5c0de240 ConcatD

```text
165:/mnt/workspace/01/experiments/submission_1200287/code/tests/ut/op_kernel/test_concat_d.cpp:86:17: error: 'struct ConcatDTilingData' has no member named 'totalNum'
```

- [session-01a19a0a-ab14-7990-95f2-072d602a0084 第 11 轮，第 1323 行](../E-session-conversations/2026-11/01a19a0a-ab14-7990-95f2-072d602a0084.md)

### error-1c9d992134010c25 ConcatD

```text
168:/mnt/workspace/01/experiments/submission_1200287/code/tests/ut/op_kernel/test_concat_d.cpp:87:17: error: 'struct ConcatDTilingData' has no member named 'blockFactor'
```

- [session-01a19a0a-ab14-7990-95f2-072d602a0084 第 11 轮，第 1323 行](../E-session-conversations/2026-11/01a19a0a-ab14-7990-95f2-072d602a0084.md)

### error-ebd6607a6dc3cfb4 ConcatD

```text
171:/mnt/workspace/01/experiments/submission_1200287/code/tests/ut/op_kernel/test_concat_d.cpp:88:17: error: 'struct ConcatDTilingData' has no member named 'ubFactor'
```

- [session-01a19a0a-ab14-7990-95f2-072d602a0084 第 11 轮，第 1323 行](../E-session-conversations/2026-11/01a19a0a-ab14-7990-95f2-072d602a0084.md)

### error-d3013f148e5e66d2 ConfusionTransposeD

```text
PASS: y.bin, mismatched=0/120\r
```

- [session-01a19a13-85c4-7350-9a5f-cfe58c81b465 第 3 轮，第 425 行](../E-session-conversations/2026-11/01a19a13-85c4-7350-9a5f-cfe58c81b465.md)

### error-e2d53918bff1f7bd ConfusionTransposeD

```text
Wrong Answer: y.bin, mismatched=100/120\r
```

- [session-01a19a13-85c4-7350-9a5f-cfe58c81b465 第 3 轮，第 425 行](../E-session-conversations/2026-11/01a19a13-85c4-7350-9a5f-cfe58c81b465.md)

### error-f407e918384f10bc CtcLossV2

```text
PASS: neg_log_likelihood.bin, mismatched=0/1
```

- [session-01a19a19-9a4c-7322-a340-8809c35de9dd 第 4 轮，第 955 行](../E-session-conversations/2026-11/01a19a19-9a4c-7322-a340-8809c35de9dd.md)

### error-4b24d40f1d72c207 CtcLossV2

```text
PASS: log_alpha.bin, mismatched=0/170
```

- [session-01a19a19-9a4c-7322-a340-8809c35de9dd 第 4 轮，第 955 行](../E-session-conversations/2026-11/01a19a19-9a4c-7322-a340-8809c35de9dd.md)

### error-4cf9da0e44cceee9 CtcLossV2

```text
bench.cpp:1:10: fatal error: sample_support.h: No such file or directory
```

- [session-01a19a19-9a4c-7322-a340-8809c35de9dd 第 4 轮，第 1316 行](../E-session-conversations/2026-11/01a19a19-9a4c-7322-a340-8809c35de9dd.md)

### error-b0d2262544fa3a3d LayerNormV3

```text
PASS: y.bin, mismatched=0/192
```

- [session-01a19a95-e335-7a03-8877-7c4f413c9021 第 1 轮，第 93 行](../E-session-conversations/2026-11/01a19a95-e335-7a03-8877-7c4f413c9021.md)
- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 3 轮，第 734 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)

### error-fa336d24f2e829de LayerNormV3

```text
PASS: mean.bin, mismatched=0/4
```

- [session-01a19a95-e335-7a03-8877-7c4f413c9021 第 1 轮，第 93 行](../E-session-conversations/2026-11/01a19a95-e335-7a03-8877-7c4f413c9021.md)
- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 3 轮，第 734 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)

### error-cb311bd3983af754 LayerNormV3

```text
PASS: rstd.bin, mismatched=0/4
```

- [session-01a19a95-e335-7a03-8877-7c4f413c9021 第 1 轮，第 93 行](../E-session-conversations/2026-11/01a19a95-e335-7a03-8877-7c4f413c9021.md)
- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 3 轮，第 734 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)

### error-3cb23e0502e49e08 MultilabelMarginLoss

```text
<path>/MultilabelMarginLoss_2dd3370e8e71ffaf2fe631d5c274e118_393_kernel.cpp:33:5: error: no matching function for call to 'multilabel_margin_loss_0_tilingkey'
```

- [session-01a1a529-77a8-7011-81ef-965b96e935da 第 4 轮，第 672 行](../E-session-conversations/2026-11/01a1a529-77a8-7011-81ef-965b96e935da.md)

### error-4f44f8cb8422ff9d MultilabelMarginLoss

```text
<path>/MultilabelMarginLoss_b54e60505b13da63fa79d11715fb28fe_392_kernel.cpp:33:5: error: no matching function for call to 'multilabel_margin_loss_0_tilingkey'
```

- [session-01a1a529-77a8-7011-81ef-965b96e935da 第 4 轮，第 672 行](../E-session-conversations/2026-11/01a1a529-77a8-7011-81ef-965b96e935da.md)

### error-b7342c7afc1f264d MultilabelMarginLoss

```text
<path>/MultilabelMarginLoss_28930a8dec6376f6e5c15676af76df1f_389_kernel.cpp:33:5: error: no matching function for call to 'multilabel_margin_loss_0_tilingkey'
```

- [session-01a1a529-77a8-7011-81ef-965b96e935da 第 4 轮，第 672 行](../E-session-conversations/2026-11/01a1a529-77a8-7011-81ef-965b96e935da.md)

### error-162ff4117463a2c4 MultilabelMarginLoss

```text
PASS: y.bin, mismatched=0/1
```

- [session-01a1a529-77a8-7011-81ef-965b96e935da 第 10 轮，第 1360 行](../E-session-conversations/2026-11/01a1a529-77a8-7011-81ef-965b96e935da.md)

### error-0df523ecacdd87b4 MultilabelMarginLoss

```text
PASS: is_target.bin, mismatched=0/24
```

- [session-01a1a529-77a8-7011-81ef-965b96e935da 第 10 轮，第 1360 行](../E-session-conversations/2026-11/01a1a529-77a8-7011-81ef-965b96e935da.md)

### error-4d588b3178d705f9 MultilabelMarginLoss

```text
157:/mnt/workspace/gitCode/cann/cann-local-lm/chen/05_mml_20261111/round2_20261112/batch/code/op_kernel/multilabel_margin_loss_batch.h:60:117: error: cast between floating and unsigned integer variable is not allowed in aicore function
```

- [session-01a1a529-77a8-7011-81ef-965b96e935da 第 14 轮，第 2206 行](../E-session-conversations/2026-11/01a1a529-77a8-7011-81ef-965b96e935da.md)

### error-a01c705d9c063d73 MultilabelMarginLoss

```text
160:/mnt/workspace/gitCode/cann/cann-local-lm/chen/05_mml_20261111/round2_20261112/batch/code/op_kernel/multilabel_margin_loss_batch.h:64:106: error: cast between floating and unsigned integer variable is not allowed in aicore function
```

- [session-01a1a529-77a8-7011-81ef-965b96e935da 第 14 轮，第 2206 行](../E-session-conversations/2026-11/01a1a529-77a8-7011-81ef-965b96e935da.md)

### error-a03bed3f12ab2c81 MultilabelMarginLoss

```text
165:/mnt/workspace/gitCode/cann/cann-local-lm/chen/05_mml_20261111/round2_20261112/batch/code/op_kernel/multilabel_margin_loss_batch.h:60:117: error: cast between floating and unsigned integer variable is not allowed in aicore function
```

- [session-01a1a529-77a8-7011-81ef-965b96e935da 第 14 轮，第 2206 行](../E-session-conversations/2026-11/01a1a529-77a8-7011-81ef-965b96e935da.md)

### error-c2f1f7440a4a0981 MultilabelMarginLoss

```text
168:/mnt/workspace/gitCode/cann/cann-local-lm/chen/05_mml_20261111/round2_20261112/batch/code/op_kernel/multilabel_margin_loss_batch.h:64:106: error: cast between floating and unsigned integer variable is not allowed in aicore function
```

- [session-01a1a529-77a8-7011-81ef-965b96e935da 第 14 轮，第 2206 行](../E-session-conversations/2026-11/01a1a529-77a8-7011-81ef-965b96e935da.md)

### error-739eba9310fcbd21 MultilabelMarginLoss

```text
173:/mnt/workspace/gitCode/cann/cann-local-lm/chen/05_mml_20261111/round2_20261112/batch/code/op_kernel/multilabel_margin_loss_batch.h:60:117: error: cast between floating and unsigned integer variable is not allowed in aicore function
```

- [session-01a1a529-77a8-7011-81ef-965b96e935da 第 14 轮，第 2206 行](../E-session-conversations/2026-11/01a1a529-77a8-7011-81ef-965b96e935da.md)

### error-0880c56035c630e9 MultilabelMarginLoss

```text
176:/mnt/workspace/gitCode/cann/cann-local-lm/chen/05_mml_20261111/round2_20261112/batch/code/op_kernel/multilabel_margin_loss_batch.h:64:106: error: cast between floating and unsigned integer variable is not allowed in aicore function
```

- [session-01a1a529-77a8-7011-81ef-965b96e935da 第 14 轮，第 2206 行](../E-session-conversations/2026-11/01a1a529-77a8-7011-81ef-965b96e935da.md)

### error-2b75d7f0fac69479 MultilabelMarginLoss

```text
187:/mnt/workspace/gitCode/cann/cann-local-lm/chen/05_mml_20261111/round2_20261112/batch/code/op_kernel/multilabel_margin_loss_batch.h:60:117: error: cast between floating and unsigned integer variable is not allowed in aicore function
```

- [session-01a1a529-77a8-7011-81ef-965b96e935da 第 14 轮，第 2206 行](../E-session-conversations/2026-11/01a1a529-77a8-7011-81ef-965b96e935da.md)

### error-9b304f2582cc2922 MultilabelMarginLoss

```text
190:/mnt/workspace/gitCode/cann/cann-local-lm/chen/05_mml_20261111/round2_20261112/batch/code/op_kernel/multilabel_margin_loss_batch.h:64:106: error: cast between floating and unsigned integer variable is not allowed in aicore function
```

- [session-01a1a529-77a8-7011-81ef-965b96e935da 第 14 轮，第 2206 行](../E-session-conversations/2026-11/01a1a529-77a8-7011-81ef-965b96e935da.md)

### error-79bc3ac571b48843 StridedSliceGrad

```text
/mnt/workspace/code/op_host/strided_slice_grad_tiling.cpp:12:23: error:
```

- [session-01a1a52d-3ecd-72d2-9e08-9bceadf2d63f 第 2 轮，第 457 行](../E-session-conversations/2026-11/01a1a52d-3ecd-72d2-9e08-9bceadf2d63f.md)
- [session-01a1a52d-3ecd-72d2-9e08-9bceadf2d63f 第 2 轮，第 457 行](../E-session-conversations/2026-11/01a1a52d-3ecd-72d2-9e08-9bceadf2d63f.md)
- [session-01a1a52d-3ecd-72d2-9e08-9bceadf2d63f 第 2 轮，第 457 行](../E-session-conversations/2026-11/01a1a52d-3ecd-72d2-9e08-9bceadf2d63f.md)
- [session-01a1a52d-3ecd-72d2-9e08-9bceadf2d63f 第 2 轮，第 457 行](../E-session-conversations/2026-11/01a1a52d-3ecd-72d2-9e08-9bceadf2d63f.md)
- [session-01a1a52d-3ecd-72d2-9e08-9bceadf2d63f 第 2 轮，第 457 行](../E-session-conversations/2026-11/01a1a52d-3ecd-72d2-9e08-9bceadf2d63f.md)
- [session-01a1a52d-3ecd-72d2-9e08-9bceadf2d63f 第 2 轮，第 457 行](../E-session-conversations/2026-11/01a1a52d-3ecd-72d2-9e08-9bceadf2d63f.md)
- [session-01a1a52d-3ecd-72d2-9e08-9bceadf2d63f 第 2 轮，第 457 行](../E-session-conversations/2026-11/01a1a52d-3ecd-72d2-9e08-9bceadf2d63f.md)
- [session-01a1a52d-3ecd-72d2-9e08-9bceadf2d63f 第 2 轮，第 457 行](../E-session-conversations/2026-11/01a1a52d-3ecd-72d2-9e08-9bceadf2d63f.md)
- [session-01a1a52d-3ecd-72d2-9e08-9bceadf2d63f 第 2 轮，第 457 行](../E-session-conversations/2026-11/01a1a52d-3ecd-72d2-9e08-9bceadf2d63f.md)
- [session-01a1a52d-3ecd-72d2-9e08-9bceadf2d63f 第 2 轮，第 457 行](../E-session-conversations/2026-11/01a1a52d-3ecd-72d2-9e08-9bceadf2d63f.md)
- [session-01a1a52d-3ecd-72d2-9e08-9bceadf2d63f 第 2 轮，第 457 行](../E-session-conversations/2026-11/01a1a52d-3ecd-72d2-9e08-9bceadf2d63f.md)

### error-711c2d239189fa96 LayerNormV3

```text
D:/IDM/Compressed/ICT/_layernorm_opt_1178216/validation/baseline/op_kernel/layer_norm_v3.h:40:50: error: no matching member function for call to 'FetchEventID'\r
```

- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 1 轮，第 237 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)
- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 1 轮，第 237 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)
- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 1 轮，第 237 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)

### error-7b6231e0ab1af28c LayerNormV3

```text
D:/IDM/Compressed/ICT/_layernorm_opt_1178216/validation/baseline_host.h:182:10: fatal error: '../op_kernel/layer_norm_v3_tiling_key.h' file not found\r
```

- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 1 轮，第 237 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)

### error-f9cc717e18f19907 LayerNormV3

```text
D:/IDM/Compressed/ICT/_layernorm_opt_1178216/validation/baseline_host.h:196:16: error: use of undeclared identifier 'LAYERNORMV3_TPL_SCH_MODE_0'\r
```

- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 1 轮，第 245 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)

### error-a74acf823efdc833 LayerNormV3

```text
D:/IDM/Compressed/ICT/_layernorm_opt_1178216/validation/baseline_host.h:199:16: error: use of undeclared identifier 'LAYERNORMV3_TPL_SCH_MODE_2'\r
```

- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 1 轮，第 245 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)

### error-2702275ab5d3751b LayerNormV3

```text
D:/IDM/Compressed/ICT/_layernorm_opt_1178216/validation/baseline_host.h:201:12: error: use of undeclared identifier 'LAYERNORMV3_TPL_SCH_MODE_1'\r
```

- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 1 轮，第 245 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)

### error-0844ca96bb7c16b1 ConfusionTransposeD、LayerNormV3

```text
PASS: y.bin, mismatched=0/192\r
```

- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 4 轮，第 937 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)

### error-80685d0a01f38864 ConfusionTransposeD、LayerNormV3

```text
PASS: mean.bin, mismatched=0/4\r
```

- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 4 轮，第 937 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)

### error-95504eba96d15d74 ConfusionTransposeD、LayerNormV3

```text
PASS: rstd.bin, mismatched=0/4\r
```

- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 4 轮，第 937 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)

### error-894e4e6df12d9942 LayerNormV3

```text
D:/IDM/Compressed/ICT/_layernorm_v7_directfp32/code/op_kernel/layer_norm_v3.h:938:36: error: expected unqualified-id
```

- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 8 轮，第 1239 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)
- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 8 轮，第 1239 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)
- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 8 轮，第 1239 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)

### error-5996eea856e660c0 LayerNormV3

```text
D:/IDM/Compressed/ICT/_layernorm_v7_directfp32/code/op_kernel/layer_norm_v3.h:941:69: error: use of undeclared identifier 'params'
```

- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 8 轮，第 1239 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)
- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 8 轮，第 1239 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)
- [session-01a1af60-9dad-73e1-81a1-4eca730431a4 第 8 轮，第 1239 行](../E-session-conversations/2026-11/01a1af60-9dad-73e1-81a1-4eca730431a4.md)

### error-848ab22055f83c59 StridedSliceGrad

```text
/mnt/workspace/gitCode/cann/cann-local-lm/chen/09_ssg_20261111/grain256/GPT_v6/tests/portable/stubs/kernel_operator.h:20:14: error: '_Float16' does not name a type; did you mean '_Float64'?
```

- [session-01a1c8c4-b921-78e0-8d8e-f49f71fc41bd 第 1 轮，第 246 行](../E-session-conversations/2026-11/01a1c8c4-b921-78e0-8d8e-f49f71fc41bd.md)
- [session-01a1cdc1-baaa-78c2-b978-b1670e1b344f 第 1 轮，第 107 行](../E-session-conversations/2026-11/01a1cdc1-baaa-78c2-b978-b1670e1b344f.md)

### error-febda937246bc590 StridedSliceGrad

```text
PASS: y.bin, mismatched=0/240
```

- [session-01a1c8c4-b921-78e0-8d8e-f49f71fc41bd 第 3 轮，第 1157 行](../E-session-conversations/2026-11/01a1c8c4-b921-78e0-8d8e-f49f71fc41bd.md)

### error-b271945d7ffbc226 StridedSliceGrad

```text
服务器：Ascend 910B3，CANN 9.1.0，逻辑设备 0。使用 `/mnt/workspace/saiti/_harness/run_one.sh`，它会构建工程、运行官方 `examples/run.sh` 精度检查，并调用 msprof 三次。v7 与候选均在独立副本中测试，官方样例均 `PASS`，输出比较均为 `mismatched=0/240`。
```

- [session-01a1c8c4-b921-78e0-8d8e-f49f71fc41bd 第 3 轮，第 1362 行](../E-session-conversations/2026-11/01a1c8c4-b921-78e0-8d8e-f49f71fc41bd.md)

### error-26926d544d68d605 LayerNormV3

```text
D:\IDM\Compressed\产教融合\LayerNormV3\ACL_ERROR_FIX.txt
```

- [session-01a1e236-30e7-7f83-bdcb-264c496257fe 第 5 轮，第 590 行](../E-session-conversations/2026-11/01a1e236-30e7-7f83-bdcb-264c496257fe.md)

### error-aa5b415704b4994d 通用开发

```text
Chunk ID: ee9079
```

- [session-01a1e274-81b8-7d73-ac00-cf3d411fa938 第 6 轮，第 284 行](../E-session-conversations/2026-11/01a1e274-81b8-7d73-ac00-cf3d411fa938.md)

### error-93378d4258fd4564 MultilabelMarginLoss

```text
<path>/multilabel_margin_loss_small.h:75:25: error: use of undeclared identifier 'a'
```

- [session-01a1ed49-d88a-7682-b41b-9d69ae43c9c2 第 2 轮，第 298 行](../E-session-conversations/2026-11/01a1ed49-d88a-7682-b41b-9d69ae43c9c2.md)

### error-df32b587768254a2 MultilabelMarginLoss

```text
<path>/multilabel_margin_loss_small.h:77:34: error: use of undeclared identifier 'b'
```

- [session-01a1ed49-d88a-7682-b41b-9d69ae43c9c2 第 2 轮，第 298 行](../E-session-conversations/2026-11/01a1ed49-d88a-7682-b41b-9d69ae43c9c2.md)

### error-be42023922f6fd09 MultilabelMarginLoss

```text
<path>/multilabel_margin_loss_small.h:138:11: error: unknown type name 'LabelCounts'; did you mean 'SmallLoss::LabelCounts'?
```

- [session-01a1ed49-d88a-7682-b41b-9d69ae43c9c2 第 2 轮，第 298 行](../E-session-conversations/2026-11/01a1ed49-d88a-7682-b41b-9d69ae43c9c2.md)

### error-65e14d6f0511e6fa MultilabelMarginLoss

```text
<path>/multilabel_margin_loss_small.h:273:48: error: use of undeclared identifier 'SmallLoss'; did you mean 'NsMultilabelMarginLoss::SmallLoss'?
```

- [session-01a1ed49-d88a-7682-b41b-9d69ae43c9c2 第 2 轮，第 298 行](../E-session-conversations/2026-11/01a1ed49-d88a-7682-b41b-9d69ae43c9c2.md)

### error-1cfa3382d14e760b MultilabelMarginLoss

```text
<path>/multilabel_margin_loss.h:186:17: error: expected a for, while, or do-while loop to follow '#pragma unroll'
```

- [session-01a1ed49-d88a-7682-b41b-9d69ae43c9c2 第 2 轮，第 298 行](../E-session-conversations/2026-11/01a1ed49-d88a-7682-b41b-9d69ae43c9c2.md)

### error-2675c9d00c68b3a2 MultilabelMarginLoss

```text
<path>/multilabel_margin_loss_small.h:61:6: error: expected ';' after struct
```

- [session-01a1ed49-d88a-7682-b41b-9d69ae43c9c2 第 2 轮，第 298 行](../E-session-conversations/2026-11/01a1ed49-d88a-7682-b41b-9d69ae43c9c2.md)

### error-180b8ab1be7cfb34 MultilabelMarginLoss

```text
<path>/multilabel_margin_loss_small.h:63:51: error: non-member function cannot have 'const' qualifier
```

- [session-01a1ed49-d88a-7682-b41b-9d69ae43c9c2 第 2 轮，第 298 行](../E-session-conversations/2026-11/01a1ed49-d88a-7682-b41b-9d69ae43c9c2.md)
- [session-01a1ed49-d88a-7682-b41b-9d69ae43c9c2 第 2 轮，第 298 行](../E-session-conversations/2026-11/01a1ed49-d88a-7682-b41b-9d69ae43c9c2.md)

### error-e0aa77b6194df16a MultilabelMarginLoss

```text
<path>/multilabel_margin_loss_small.h:213:12: error: expected '(' after 'if'
```

- [session-01a1ed49-d88a-7682-b41b-9d69ae43c9c2 第 3 轮，第 415 行](../E-session-conversations/2026-11/01a1ed49-d88a-7682-b41b-9d69ae43c9c2.md)

### error-dd1b8ed8815f84c2 MultilabelMarginLoss

```text
multilabel_margin_loss_small.h:213:12: error: expected '(' after 'if'
```

- [session-01a1ed49-d88a-7682-b41b-9d69ae43c9c2 第 4 轮，第 599 行](../E-session-conversations/2026-11/01a1ed49-d88a-7682-b41b-9d69ae43c9c2.md)

### error-40a0ac11a80f0bf4 QuantUpdateScatter

```text
<path>/quant_update_scatter_single_tile.h:38:5: error: builtin functions must be directly called
```

- [session-01a1ed7e-cfd6-72f2-83e1-fc6e326525f1 第 3 轮，第 273 行](../E-session-conversations/2026-11/01a1ed7e-cfd6-72f2-83e1-fc6e326525f1.md)
- [session-01a1ed7e-cfd6-72f2-83e1-fc6e326525f1 第 3 轮，第 273 行](../E-session-conversations/2026-11/01a1ed7e-cfd6-72f2-83e1-fc6e326525f1.md)
- [session-01a1ed7e-cfd6-72f2-83e1-fc6e326525f1 第 3 轮，第 273 行](../E-session-conversations/2026-11/01a1ed7e-cfd6-72f2-83e1-fc6e326525f1.md)
- [session-01a1ed7e-cfd6-72f2-83e1-fc6e326525f1 第 3 轮，第 273 行](../E-session-conversations/2026-11/01a1ed7e-cfd6-72f2-83e1-fc6e326525f1.md)
- [session-01a1ed7e-cfd6-72f2-83e1-fc6e326525f1 第 3 轮，第 273 行](../E-session-conversations/2026-11/01a1ed7e-cfd6-72f2-83e1-fc6e326525f1.md)
- [session-01a1ed7e-cfd6-72f2-83e1-fc6e326525f1 第 3 轮，第 273 行](../E-session-conversations/2026-11/01a1ed7e-cfd6-72f2-83e1-fc6e326525f1.md)
- [session-01a1ed7e-cfd6-72f2-83e1-fc6e326525f1 第 3 轮，第 273 行](../E-session-conversations/2026-11/01a1ed7e-cfd6-72f2-83e1-fc6e326525f1.md)
- [session-01a1ed7e-cfd6-72f2-83e1-fc6e326525f1 第 3 轮，第 273 行](../E-session-conversations/2026-11/01a1ed7e-cfd6-72f2-83e1-fc6e326525f1.md)
- [session-01a1ed7e-cfd6-72f2-83e1-fc6e326525f1 第 3 轮，第 273 行](../E-session-conversations/2026-11/01a1ed7e-cfd6-72f2-83e1-fc6e326525f1.md)

### error-0e257c0926658279 QuantUpdateScatter

```text
<path>/quant_update_scatter_single_tile.h:38:5: error: 'pipe_barrier' does not name a template but is followed by template arguments; did you mean 'PipeBarrier'?
```

- [session-01a1ed7e-cfd6-72f2-83e1-fc6e326525f1 第 3 轮，第 273 行](../E-session-conversations/2026-11/01a1ed7e-cfd6-72f2-83e1-fc6e326525f1.md)

### error-76a7d8cc46fd3c52 QuantUpdateScatter

```text
Chunk ID: ee3446
```

- [session-01a1ed7e-cfd6-72f2-83e1-fc6e326525f1 第 4 轮，第 446 行](../E-session-conversations/2026-11/01a1ed7e-cfd6-72f2-83e1-fc6e326525f1.md)
