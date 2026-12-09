# 昇腾算子开发 cpu_report.json

原始位置 `练习题/华为ICT算子赛道国赛四天集训_深度扩展版/03_高阶实战版/OPT-11_融合收益分析/高阶扩展/ADV-11A/results/cpu_report.json`

证据编号 `local-5f9fc146d2f0ecdca9c7`

## 原始内容

{
  "scope": "symbolic DAG accounting, not timing",
  "rows": [
    {
      "groups": [
        [
          "tanh"
        ],
        [
          "scale"
        ],
        [
          "bias"
        ]
      ],
      "reads": [
        [
          "scale",
          2
        ],
        [
          "tanh",
          1
        ],
        [
          "x",
          0
        ]
      ],
      "writes": [
        "bias",
        "scale",
        "tanh"
      ],
      "bytes": 12288,
      "launches": 3,
      "side_output": false,
      "synthetic_lower_bound_units": 15.0
    },
    {
      "groups": [
        [
          "tanh",
          "scale"
        ],
        [
          "bias"
        ]
      ],
      "reads": [
        [
          "scale",
          1
        ],
        [
          "x",
          0
        ]
      ],
      "writes": [
        "bias",
        "scale"
      ],
      "bytes": 8192,
      "launches": 2,
      "side_output": false,
      "synthetic_lower_bound_units": 10.0
    },
    {
      "groups": [
        [
          "tanh",
          "scale",
          "bias"
        ]
      ],
      "reads": [
        [
          "x",
          0
        ]
      ],
      "writes": [
        "bias"
      ],
      "bytes": 4096,
      "launches": 1,
      "side_output": false,
      "synthetic_lower_bound_units": 7
    },
    {
      "groups": [
        [
          "tanh"
        ],
        [
          "scale"
        ],
        [
          "bias"
        ]
      ],
      "reads": [
        [
          "scale",
          2
        ],
        [
          "tanh",
          1
        ],
        [
          "x",
          0
        ]
      ],
      "writes": [
        "bias",
        "scale",
        "tanh"
      ],
      "bytes": 12288,
      "launches": 3,
      "side_output": true,
      "synthetic_lower_bound_units": 15.0
    },
    {
      "groups": [
        [
          "tanh",
          "scale"
        ],
        [
          "bias"
        ]
      ],
      "reads": [
        [
          "scale",
          1
        ],
        [
          "x",
          0
        ]
      ],
      "writes": [
        "bias",
        "scale",
        "tanh"
      ],
      "bytes": 10240,
      "launches": 2,
      "side_output": true,
      "synthetic_lower_bound_units": 11.0
    },
    {
      "groups": [
        [
          "tanh",
          "scale",
          "bias"
        ]
      ],
      "reads": [
        [
          "x",
          0
        ]
      ],
      "writes": [
        "bias",
        "tanh"
      ],
      "bytes": 6144,
      "launches": 1,
      "side_output": true,
      "synthetic_lower_bound_units": 7
    }
  ],
  "reason": "materialized producer written once; each consuming kernel may read it separately"
}
