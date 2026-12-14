# Question Similarity Generator v2

安装到 Codex：将整个目录解压至 `~/.agents/skills/`（或项目 `.agents/skills/`），开启新会话。

使用：`使用 $question-similarity-generator 处理 /path/questions.csv`。

输入单列 CSV，输出同目录 `questions_similarity.csv`，固定六列，UTF-8 BOM。无需 API Key 或第三方 Python 包（Python 3.9+）；当前 Agent 生成题干，脚本仅负责文件处理。

默认 40 题/批，异常保留空生成列，可要求剔除。原文件不变。工作目录 `<输出路径>.work` 支持续跑，`report.json` 保存统计和异常原因。v1 的工作目录协议与 v2 不兼容，旧任务请用 v1 完成或指定新输出路径。

脚本参数见 `python3 scripts/pipeline.py run --help`。每条正常记录展开为一个正样本、四个负样本；训练/验证/测试应先按原题及重复题簇分组再展开，防止泄漏。生成标签仍需抽查或交叉审核。
