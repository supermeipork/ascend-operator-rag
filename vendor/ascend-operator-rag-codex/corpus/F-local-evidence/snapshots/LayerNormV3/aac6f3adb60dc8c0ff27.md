# LayerNormV3 LayerNormV3_submission_1190615_optimized_vector_v6_recovered_verification.json

原始位置 `赛题/04_LayerNormV3/LayerNormV3_submission_1190615_optimized_vector_v6_recovered_verification.json`

证据编号 `local-aac6f3adb60dc8c0ff27`

## 原始内容

{
  "recovered_from": "LayerNormV3_submission_1190615_optimized_vector_v4.zip",
  "recovered_package": "D:\\IDM\\Compressed\\ICT\\ICT大赛算子赛道\\国赛\\赛题\\04_LayerNormV3\\LayerNormV3_submission_1190615_optimized_vector_v6_recovered.zip",
  "sha256": "c88c2644d008021988d00058f1caeea00b2f4b8c5ea388a72576ce2aa54caf55",
  "reason": "V5 single-block rows heuristic serialized work and caused visible regressions",
  "evidence": {
    "test1": "5.60 -> 7.64 us",
    "test2": "5.57 -> 7.53 us",
    "test3": "8.64 -> 19.93 us",
    "test4": "5.51 -> 7.49 us",
    "test5": "8.94 -> 20.76 us"
  },
  "action": "restore V4 multi-block scheduling; keep V4 vector kernel",
  "verification": "byte-identical to V4 package"
}
