# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 修复

- **CUDA 不可用时误报 `runs`**：hard GPU / `+cuXXX` / 显式 CUDA runtime 项目的真实验证现在要求
  `device` 检查 `cuda_available=True` 且最小模型在 `cuda` 上运行，禁止回退 CPU 判为可运行；
  检查点 `ERROR`（如超时）不再被忽略为 `runs`。
- **610.x 新驱动解析失败**：兼容 `nvidia-smi` 新 banner（`KMD Version:` / `CUDA UMD Version:`），
  并在 banner 解析失败时回退使用 `--query-gpu` CSV 中的 `driver_version` 列。
- **`--smoke-cmd` 工作目录与 Windows 引号**：冒烟命令改为在目标项目根目录（本地路径或 git clone 目录）执行；
  Windows 改用原始命令行字符串走 `cmd /d /s /c "..."`，不再拆坏 `python -c "..."` 等内层引号。
- **Web `run_id` 路径穿越**：严格校验 `YYYYMMDD-HHMMSS-xxxxxxxx` 格式并校验 `resolve()` 边界，
  拒绝 `..`、分隔符、绝对路径和符号链接逃逸（覆盖 GET/DELETE/verify 任务）。
- **子进程凭据暴露**：验证子进程改用最小环境白名单，不再向第三方构建/冒烟脚本继承 API key / token；
  日志、URL 与检查点详情统一脱敏（userinfo、token 查询参数、常见 token 前缀与敏感环境变量值）。
- **Web 同源校验**：`Origin` 现在精确比较 `(scheme, host, port)`，不再无条件放行任意回环端口；拒绝时关闭连接避免 HTTP keep-alive 错位。
- **Poetry 版本约束语义**：`~2.10` 正确限制为 `<2.11`（原先误为 `<3.0`），`^1.2.3` 保留下界 patch（`>=1.2.3,<2.0.0`），
  并修正 `^0.x.y` 规则；修正版本比较中 `<=threshold` 被误判为保证严格低于 `threshold` 的边界问题。

### 新增与变更

- **真卡 GPU 测试套件**：新增 `tests/integration/test_gpu.py`（`pytest.mark.gpu`），覆盖真实 nvidia-smi 解析、
  驱动矩阵判定、torch cu121 CUDA 最小模型、`CUDA_VISIBLE_DEVICES=-1` 不得误报 `runs` 以及 smoke cwd/引号。
- **安装超时与清理可观测性**：未显式指定 `--timeout` 时 CUDA/PyTorch 项目安装超时自动放宽到 1800s（其余保持 600s）；
  新增 `cleanup` 检查点记录临时环境删除结果，残留时给出可见提示。
- **中英双语界面（默认中文）**：全部用户可见界面支持中文 / English 切换——CLI 输出与帮助、控制台表格、
  `report.json` / `report.html`（`<html lang>` 随语言切换）、知识库规则与 Web 控制台（顶栏语言下拉，
  `localStorage` 记忆并支持 `?lang=`）。切换入口：`--lang zh|en`（全局或子命令）、`ENVDOCTOR_LANG=zh|en`、
  `envdoctor.toml` 顶层 `language`、Web 请求 `lang` 查询参数 / `X-Envdoctor-Lang` 请求头。Web 请求与后台任务
  用 ContextVar 隔离语言，查看历史报告时按请求语言重算判定与模板文案。`Report` 新增 `language` 字段并同步
  `docs/schemas/report.schema.json`；新增 `tests/unit/test_i18n.py`。
- `SECURITY.md` 支持版本更新至 `0.2.x`。
- 文档国际化：默认 `README.md` 改为完整英文版，新增中文完整版 `README.zh-CN.md`，两版顶部互链；仓库链接同步为 `IMUskyworld/AI-Environment-Doctor`。

## [0.2.0] - 2026-10-20

### 新增

- **Web 控制台**：`envdoctor web` 启动本地浏览器界面（默认 `http://127.0.0.1:8765`，
  自动打开浏览器）。填目标 → 扫描并判定 → 看逐条判定、证据链与修复建议 →
  勾选知情同意后做真实验证（与 CLI 同一套流水线），全程实时日志。
  实现只用 Python 标准库，**零新增运行时依赖**；前端是单文件自包含页面（离线可用、无外部请求）。
  安全：默认仅监听回环地址、每次启动一次性令牌、`Host` 头校验（防 DNS rebinding）、
  写操作同源校验、真实验证需显式同意。
  Web 与 CLI 共用 `.envdoctor/runs/` 产物，报告只有一份真相。

### 变更

- **支持平台收敛为 Windows 10/11 x64**：CI 只跑 Windows（不再跑 ubuntu），
  README / DEVELOPMENT.md / CONTRIBUTING 明确写出支持策略；代码本身不绑定操作系统，
  WSL2/Linux 属于尽力而为，不作保证。

## [0.1.0] - 2026-10-20

首个公开版本：扫描项目 + 探查机器 + 规则引擎判定 + 一次性环境真实验证。

### 新增

- **流水线**：`doctor` / `scan` / `probe` / `analyze` / `version` 五个子命令，
  完整链路为 scan → probe → analyze → 确认门 → verify → report。
- **扫描器**：解析 `requirements*.txt`（含 `-r` 递归、markers、extras、索引源）、
  `pyproject.toml`（PEP 621 与 poetry）、`setup.cfg` / `setup.py`（纯正则，不执行）、
  `environment.yml`、`Pipfile`、`.python-version`；识别 ML 栈角色与 CUDA 线索。
- **机器探查**：nvidia-smi → NVML → 无 降级链（失败必带原因）；
  解释器发现（当前解释器 / `py -0p` / `uv python list`）；工具链、内存、临时盘。
- **判定引擎**：内置判定（Python 匹配、GPU 需求强度、驱动 ↔ CUDA 矩阵、
  `+cuXXX` 索引源、torch CPU wheel 风险、conda 环境）+ 数据驱动的生态规则库，
  每条判定带 `evidence[]` 与 `confidence`。
- **包级 CUDA 需求**：`package_cuda_requirements.json` 记录「包自己的构建钉住了哪个
  CUDA runtime」（如 onnxruntime-gpu 1.21+ → CUDA 12.8），并与驱动矩阵交叉验证。
- **真实验证**：临时 venv → 真实安装 → import 冒烟 → 设备检查 → 最小模型前向/反向
  → 用户附加的 `--smoke-cmd`；每步一个检查点，原始输出落盘 `logs/`；
  默认跑完即删（`--keep-env` 可保留）。
- **报告**：rich 控制台、`report.json`、**完全自包含**的 `report.html`（离线可开）。
- **可选 AI 解释层**（`--explain`，默认关闭）：脱敏摘要 → OpenAI 兼容端点 → 自然语言结论。
- **知识库**：CUDA ↔ 最低驱动矩阵（11.8 ~ 13.0，数值取自 NVIDIA 官方发布说明）、
  11 条带官方来源的生态规则（TF/JAX/flash-attn/bitsandbytes/triton/xformers/deepspeed/
  vLLM/apex/NumPy 2 ABI/cuDNN 主版本）。
- **契约**：退出码 `0` runs · `1` cannot_run · `2` unknown · `3` 内部错误 · `130` 中断。
- **诚实性红线**：静态分析永远不报 `runs`；证据不足一律 `unknown`。

### 已知限制

- 真实验证依赖 `uv`；缺失时明确跳过并说明原因（`overall=unknown`）。
- conda 只解析不执行（`environment.yml` 的 conda 依赖不参与 pip 安装）。
- 隔离等级是「一次性 venv」，**不是沙箱**；安装会执行第三方构建脚本。
- GPU 真实路径需要带 NVIDIA 驱动的 Windows/Linux 机器（`pytest -m gpu`）。
