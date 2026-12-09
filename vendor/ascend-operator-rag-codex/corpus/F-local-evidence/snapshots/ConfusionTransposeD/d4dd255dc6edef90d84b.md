# ConfusionTransposeD ConfusionTransposeD_d26e4410ef10755323df762c5db69c82.json

原始位置 `赛题/02_ConfusionTransposeD/1_ConfusionTransposeD_submission_tbest_candidate/code/build/_CPack_Packages/Linux/External/custom_opp_ubuntu_aarch64.run/packages/vendors/confusion_transpose_d_custom/op_impl/ai_core/tbe/kernel/ascend910b/confusion_transpose_d/ConfusionTransposeD_d26e4410ef10755323df762c5db69c82.json`

证据编号 `local-d4dd255dc6edef90d84b`

## 原始内容

{
 "binFileName": "ConfusionTransposeD_d26e4410ef10755323df762c5db69c82",
 "binFileSuffix": ".o",
 "blockDim": -1,
 "coreType": "VectorCore",
 "core_type": "AIV",
 "intercoreSync": 0,
 "kernelName": "ConfusionTransposeD_d26e4410ef10755323df762c5db69c82",
 "magic": "RT_DEV_BINARY_MAGIC_ELF_AIVEC",
 "memoryStamping": [],
 "opParaSize": 8424,
 "parameters": [
  null,
  null,
  null
 ],
 "sha256": "1fad870e746ce412b8723c09f48691ac340b924b4f3b8695aeca3e252aeeb715",
 "workspace": {
  "num": 1,
  "size": [
   -1
  ],
  "type": [
   0
  ]
 },
 "kernelList": [
  {
   "kernelName": "ConfusionTransposeD_d26e4410ef10755323df762c5db69c82_0"
  },
  {
   "kernelName": "ConfusionTransposeD_d26e4410ef10755323df762c5db69c82_1"
  },
  {
   "kernelName": "ConfusionTransposeD_d26e4410ef10755323df762c5db69c82_2"
  },
  {
   "kernelName": "ConfusionTransposeD_d26e4410ef10755323df762c5db69c82_3"
  },
  {
   "kernelName": "ConfusionTransposeD_d26e4410ef10755323df762c5db69c82_4"
  },
  {
   "kernelName": "ConfusionTransposeD_d26e4410ef10755323df762c5db69c82_5"
  },
  {
   "kernelName": "ConfusionTransposeD_d26e4410ef10755323df762c5db69c82_6"
  },
  {
   "kernelName": "ConfusionTransposeD_d26e4410ef10755323df762c5db69c82_7"
  }
 ],
 "optionalInputMode": "gen_placeholder",
 "optionalOutputMode": "gen_placeholder",
 "supportSuperKernel": 1,
 "compileInfo": {},
 "supportInfo": {
  "implMode": "high_performance",
  "int64Mode": false,
  "simplifiedKeyMode": 0,
  "simplifiedKey": [
   "ConfusionTransposeD/d=0,p=1/8,2/8,2",
   "ConfusionTransposeD/d=0,p=0/8,2/8,2",
   "ConfusionTransposeD/d=1,p=1/8,2/8,2",
   "ConfusionTransposeD/d=1,p=0/8,2/8,2"
  ],
  "optionalInputMode": "gen_placeholder",
  "optionalOutputMode": "gen_placeholder",
  "staticKey": "79b99b1a021cf116eaf70929320a8a02f684ec1787149548016a846ae02ad21c,afde4213464196c6dc1ea99130a686f5ab1383576e37cfa3ec50811f8097ebb8",
  "inputs": [
   {
    "name": "x",
    "index": 0,
    "dtype": "uint32",
    "format": "ND",
    "paramType": "required",
    "shape": [
     -2
    ],
    "format_match_mode": "FormatAgnostic"
   }
  ],
  "outputs": [
   {
    "name": "y",
    "index": 0,
    "dtype": "uint32",
    "format": "ND",
    "paramType": "required",
    "shape": [
     -2
    ],
    "format_match_mode": "FormatAgnostic"
   }
  ],
  "attrs": [
   {
    "name": "perm",
    "dtype": "list_int",
    "value": []
   },
   {
    "name": "shape",
    "dtype": "list_int",
    "value": []
   },
   {
    "name": "transpose_first",
    "dtype": "bool",
    "value": false
   }
  ],
  "opMode": "dynamic",
  "deterministic": "ignore"
 },
 "filePath": "ascend910b/confusion_transpose_d/ConfusionTransposeD_d26e4410ef10755323df762c5db69c82.json"
}
