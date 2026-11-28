# TTS 每日回归与版本曲线

## 口径

- 句集沿用 `services/tts_regression_suite.py` 的 3 句英文常量，不随运行改动。
- 回归指标为时长、字节数、首包耗时、执行耗时与成功/失败状态；WER / DNSMOS / Similarity 由线上质量抽样链路评估，不在回归句集中重复计算。
- 版本标识为 `git_sha-配置摘要`，取代随机 UUID。默认从 `git rev-parse --short=12 HEAD` 读取；部署时可设置 `TTS_REGRESSION_GIT_SHA` 覆盖。配置快照包含采样率、checkpoint 与句集。

## 调度与持久化

- 每日任务在 UTC `03:00` 触发，由 `services/tts_regression_scheduler.py` 提供定时与单次重试；容器启动后把现有 `AsyncTaskScheduler` 注入该任务，执行走 `submit`。
- 结果写入 MongoDB 集合 `tts_regression_runs`，按 `generated_at` 建时间序列并保留 30 天；`history()` / `latest()` / `previous()` 提供跨版本对比数据。
- `POST /tts/regression` 保留手动触发与 2/min 限流；`GET /tts/regression/history?limit=30` 返回历史与上一版本对比；`GET /tts/metrics` 的 `regression` 字段包含最新记录、历史与对比结果。

## 配置

| 变量 | 默认值 | 用途 |
| --- | --- | --- |
| `TTS_REGRESSION_ENABLED` | `true` | 是否在服务启动时注册每日任务 |
| `TTS_REGRESSION_HOUR_UTC` | `3` | 每日执行小时（UTC） |
| `TTS_REGRESSION_MINUTE_UTC` | `0` | 每日执行分钟（UTC） |
| `TTS_REGRESSION_RETRY_DELAY_SECONDS` | `60` | 失败后重试间隔 |
| `TTS_REGRESSION_GIT_SHA` | 空 | 覆盖自动读取的 git sha |
| `TTS_MONGO_COLLECTION_REGRESSION` | `tts_regression_runs` | 结果集合名 |
| `TTS_REGRESSION_RETENTION_DAYS` | `30` | 结果保留天数 |

## 证据

- `tests/test_tts_regression_suite.py`：句集执行、版本稳定性、状态变化检测、持久化与历史顺序。
- `tests/test_tts_regression_version.py`：git sha 覆盖/回退与版本摘要。
- `tests/test_tts_regression_repository.py`：字段过滤、保留策略与查询。
- `tests/test_tts_regression_scheduler.py`：调度、重试与生命周期。
- `tests/test_tts_regression_wiring.py`：服务链路、指标、装配与接口登记。
