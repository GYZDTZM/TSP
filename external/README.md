# 第三方运行依赖

使用 Seg2Change 的固定源码版本：

- 上游：`https://github.com/yogurts-sy/Seg2Change.git`
- Commit：`4d2d8146fb4bc00eef9cb4b37eedb9d3d58b50f3`
- 补丁：`patches/seg2change_runtime.patch`

从仓库根目录运行 `python scripts/setup_external.py` 获取固定版本并应用补丁。脚本将必要的 `model/`、`sam3/`、`open_clip/`、`util/` 及 SAM3 包装器放在 `external/Seg2Change/` 中。Git 忽略这些副本。
脚本固定 `core.autocrlf=false`，避免 Windows 换行转换改变运行文件校验值。

补丁保留已有的 Windows 兼容实现，以及 SAM3 的运行包装；新增修改只让 checkpoint/tokenizer 路径可以显式配置。
不要使用普通 PyPI `open_clip` 替换此处的分支：该分支包含当前证据生成所需的 ClearCLIP 稠密接口。

`manifest.json` 保存实际依赖文件的 SHA-256。发布整理时，已从上述原始 Git commit 离线重建并应用补丁，所有清单文件都与本机运行副本一致。
