# 工件缺陷模型训练台

基于 FastAPI 的轮次式训练页面：内置带编号的工件样本（数值特征 + 标签），
两路并行读样本喂给同一个 NumPy 逻辑回归分类器；页面可启动训练轮次、
标记/取消剔除错标样本，并实时展示实训编号、更新步数、等待耗时与读文件次数。

## 运行方式（Docker Compose）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

停止：`docker compose down`

`docker-compose.yml` 把宿主机 `./data` 只读语义的读写挂载到容器 `/app/data`，
因此可以在服务运行期间直接在宿主机上移走/改坏/放回分片 CSV，容器内每轮都会
重新 `open()`，立即看到效果（见下方“坏分片恢复演练”）。

本地无 Docker 时也可直接运行：

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python data/generate_samples.py   # 已随仓库附带 CSV，可跳过
uvicorn app.main:app --port 8000
# 本地演练坏分片时，可把数据目录指向一份副本：
SAMPLE_DATA_DIR=/path/to/demo_data uvicorn app.main:app --port 8000
```

## 坏分片恢复演练（训练页）

1. 打开 http://localhost:8000，保持默认配置，点“启动新一轮训练”，等绿色
   “已完成”（48 样本、6 步、累计 6 步）。
2. 在宿主机把一个分片移走：`mv data/samples_part1.csv /tmp/`
   （Compose 挂载的是 `./data`，容器立即可见）。
3. 回到页面点“启动新一轮训练”：约半秒内状态变红“失败”，红色面板逐条列出
   **分片文件名与原因**（如 `samples_part1.csv：文件打不开或已被移走
   （FileNotFoundError…）`），不必等另一路读取返回；消息区说明本轮更新已
   全部作废，权重/偏置/累计步数回到上一次成功值（首轮失败则恢复零初值），
   “失败回滚”一行显示恢复后的累计步数。
4. 把文件放回：`mv /tmp/samples_part1.csv data/samples_part1.csv`
   （也可先在页面标记几个剔除样本），无需重启服务，直接再点启动；新名单按
   **重开时刻**的剔除标记快照确定，轮次正常跑完。
5. 解析报错同理：把某行数值改成非数字（或删掉必需列），页面会指出文件、
   CSV 行号与原因；修复后即可重开。

也可以用脚本自动完成上述全程（对正在运行的服务）：

```bash
python tests/manual_failure_recovery.py --data-dir ./data
```

> 说明：失败发生后，旧轮的 reader/trainer 任务会被取消并等待收尾，状态中
> `round.draining=true`、页面提示“正在收尾”；若恰好在该窗口内再次启动，
> `POST /api/train/start` 返回 409 并提示“正在收尾，请稍候再启动新一轮”。
> 每轮带单调 generation，worker 线程只做纯计算，提交在事件循环上做
> epoch/状态校验，旧轮迟到的读取或计算结果不可能改动新轮。

## 数据

* `data/samples_part1.csv`、`data/samples_part2.csv`：两个分片，各 24 行，
  共 48 个编号样本（id 0–47，4 个数值特征 + 0/1 标签），其中 id
  3/11/27/35/42 是故意翻转的错标样本，供标记剔除演练。
* 由 `data/generate_samples.py` 生成（固定随机种子），Docker 构建时会重新生成。

## 训练语义（与需求逐条对应）

| 需求 | 实现 |
| --- | --- |
| 错标样本从下一轮剔除 | 开轮时对名单做快照；运行中新增标记不影响本轮，下一轮开轮生效 |
| 两路并行读样本 | 两个 reader 协程用 `asyncio.to_thread` 并行读取两个分片文件 |
| 同一个 NumPy 分类器 | `LogisticClassifier` 单例，跨轮保留权重/偏置，累计更新步数单调递增 |
| 尾批不足也更新 | 全部 reader 结束后，剩余不足一批的样本仍执行一次梯度更新 |
| 名单样本恰好训练一次 | reader 按开轮快照过滤；训练侧用 `_roster_seen` 校验并在重复时告警 |
| 名单为空暂停并提示 | 不启动任务、不读文件，状态置 `empty`，页面黄色提示 |
| 每轮重读样本文件 | 每轮重新 `open()` 两个分片，`file_reads` 每轮固定为 2 |
| 两路合计最多预读一批 | 合并队列 `maxsize=batch_size`，背压限制两路在队样本总量 |
| 可调读文件/单批训练延迟 | 页面与 `PUT /api/config` 可调 `read_delay`、`train_delay` |
| 页面指标 | 实训样本编号、本轮/累计更新步数、换轮到首批就绪等待(ms)、实际读文件次数 |
| 分片打不开/解析报错 | `read_shard` 抛 `ShardReadError`（含文件名、行号/原因）；reader 立即写入 `round.shard_errors` 并置 `status=failed`，页面红色面板逐条显示，不等另一路返回 |
| 失败轮更新全部作废 | 开轮时对分类器做检查点（权重副本/偏置/累计步数）；失败收尾时取消旧任务并 `restore(checkpoint)`，回到上次成功跑完的值，首轮失败恢复零初值；`round.rolled_back=true` |
| 收尾中再启动 | 失败任务取消/回收期间 `round.draining=true`，页面提示“失败·正在收尾”；此时 `POST /api/train/start` 返回 409“正在收尾”，任务结束后按钮自动恢复 |
| 旧轮结果不污染新轮 | 每轮单调 `epoch`；NumPy 计算改为纯函数 `compute_batch`（线程内不改模型），事件循环上 `apply_update` 前校验 epoch/失败状态；新轮仅在旧轮任务完全结束后才可能开启 |
| 修好即重开 | 失败轮任务结束后 `running=false`，文件修复后无需重启；新轮开轮时重新快照剔除名单 |

## HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/state` | 全量状态（名单、标记、指标、权重）；`round` 另含 `status=failed`、`shard_errors:[{file,path,reason,kind}]`、`draining`、`rolled_back` |
| POST | `/api/train/start` | 启动新一轮；空名单返回 empty 提示；已有轮次运行返回 409；失败收尾窗口内返回 409 且 detail 含“正在收尾” |
| POST | `/api/mark` | `{"ids":[...]}` 标记剔除（下一轮生效） |
| POST | `/api/unmark` | 取消标记 |
| PUT | `/api/config` | 调 batch_size / read_delay / train_delay |
| POST | `/api/reset` | 清空标记并重置模型与轮次（运行中拒绝） |

## 测试

```bash
pip install -r requirements.txt
pytest -q                       # 29 个单元/接口/故障恢复测试
python tests/manual_e2e.py     # 对已启动服务做常规端到端演练（需先起 uvicorn）
python tests/manual_failure_recovery.py --data-dir ./data
                               # 对已启动服务做移分片/坏解析/回滚/重开全程演练
```

覆盖：标记与读取交错、尾批不足、空名单暂停、跨轮权重沿用、每轮重读、
预读上限（队列插桩断言）、恰好一次、并发启动拒绝、参数校验、HTTP 全流程；
故障恢复另覆盖：缺分片第二轮失败并回滚到上次成功、首轮失败恢复初值、
三类解析错误（非数值/缺列/非法标签）指出文件与行号、另一路仍在读取时错误
即达、部分提交后失败全量回滚、收尾窗口启动冲突提示、纯计算/旧轮迟到结果
不提交新轮、HTTP 故障恢复全流程。
