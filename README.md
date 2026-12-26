# SpireAgent

这个本地候选让开发者用已有游戏和玩家开一局研究游戏，读回每一手，还能从已有训练材料试改策略，或直接采样新局联合训练，把新玩家放回游戏里。当前研究宿主是 0.111 的 DirectHost，运行逻辑为单人 Defect A0。0.115 客户端是另一个版本。文件核验、程序集试验和真机运行各有自己的证据。

## 先选要办的事

在 Apple Silicon Mac 上从项目根执行。用 uv 安装锁定的 Python 3.11 环境，运行游戏另需 .NET 9。首次装包可能联网。命令使用本机已有的 retained/v1 私有库，默认在 `~/.local/share/spireagent/retained`。可在子命令前传 `--library DIR`。示例使用已见开发题，不能用来比较强弱。不含游戏、个人存档、权重或训练数据。没有对应材料时，向负责人取得原件，或只跑不需要这些材料的测试。

```sh
uv sync --locked
.venv/bin/python -m pytest -q
.venv/bin/python -m spire list
```

入口输出 JSON。先看退出码和 ok。0 为所选操作通过，1 为未达目标、学习拒收、复算不同或被非计分上限截断，2 为请求、材料或运行错误。命令格式错误看 stderr。意外中断不算通过。以下流程使用本次新目录，保留它以便继续。已有目录不覆盖。

### 在真实客户端试一个选择

0.115 的[独立测试入口](client/README.md)支持无画面、无 Steam 的隔离单人开局，换 Python 回调选择具体卡牌和路线，核读游戏真实改变。它使用一个受限场景，不能装入日常游戏。0.111 的玩家不能直接照搬动作编号。实测同一 SPIREOPEN7 种子在两个组合中首项不同，研究宿主没有客户端的 Pomander 选择。游戏版本、已解锁进度和选幕方式需要分别控制。

### 用已保留的玩家试客户端首战第一手

限 [客户端隔离测试](client/README.md) 所述环境和占用条件。按下面的命令构建专用包，用末行路径设置环境变量 PACKAGE。用 spire list 取出当前玩家的名字和整套摘要，分别设置 PLAYER 和 PLAYER_PIN。包的投影词表和玩家必须匹配。普通开局示例负责选初始奖励、升级和路线，首战第一手只由指定玩家选择，余下回合交还示例。失败时保留原窗口，查报告、observer.stdout 和 home/turns，未确认的提交不能重发。

```sh
.venv/bin/python -m client.build --combat --policy
```

```python
import os
from pathlib import Path
from uuid import uuid4
import torch
from client.window import preflight
from spire.client_player import first_combat
from spire.library import Library
from spire.selection import Player

torch.set_num_threads(1)
library = Library(Path.home() / ".local/share/spireagent/retained")
base = Path.home() / "Library/Caches/SpireAgent/windows"
session = uuid4()
print(base / str(session), flush=True)
player = Player(os.environ["PLAYER"], "ema", os.environ["PLAYER_PIN"])
decide = first_combat(library, player, base / str(session))
report = preflight(library, Path(os.environ["PACKAGE"]), session, base,
                   test_load=True, combat=True, decide=decide)
print(report["ok"])
```

按下节读回。给 review-client 加 --verify-player，用同一份玩家重算该手所有分数、权重版本和所选项。player_check 的 scores_match、delivery、effect 和 controller_evidence_complete 要分别看。只写入 .policy 时还没有发出选择。完整读回依赖原模型，取走记录时还要单独带上玩家。这个跨版本试验用此前客户端选过的次数和 8192 步预算作为模型时钟，不能算作 0.111 研究成绩或 0.115 整局接管。

### 把一次实机测试交给另一位开发者

```sh
.venv/bin/python -m spire review-client "$window" --package "$package" --turn 1
.venv/bin/python -m spire retain client/attempt "$window" --package "$package"
.venv/bin/python -m spire restore client/attempt "$run/returned" --pin "$pin"
.venv/bin/python -m spire review-client "$run/returned"
```

window 是隔离启动报告的 work 目录，package 是本次实际加载的包目录，pin 用 retain 返回的 sha256。原始窗口也可用 --result 传独立保存的命令输出，一并核对。按 1 起的手号取一手时仍核整局。查 cases 里的 offer、choice、reply、submission、queued 和 effect，只有看到后果才算 confirmed。只到 submitted 时不能假定游戏完成了操作。controller 仅识别控制程序的提交，不能认定真人或某个模型。使用边界看 usage。

保留报告、观察日志、菜单和选择文件及原包。不拷贝游戏、测试档或整个用户目录。报告与日志含本机信息，只进私有库。可用 copy 转到另一份私有库再 restore。存取成功与原游戏目标是否达成分开。中断记录也能留，取回仍返回原有失败和缺口。核对不启动游戏、不执行包、不重发动作。未收到报告或观察日志时先查窗口目录，原件冲突时不归档。

### 从评估结果追到当时的玩家

```sh
.venv/bin/python -m spire trace report/native-v2-c1target01 --seed C1TARGET01 --weights raw
.venv/bin/python -m spire study report/native-v2-c1target01 --seed C1TARGET01 --weights raw --alternative native-8192-step1
```

`list` 只读清单。`trace` 核旧评估的运行、实录和确认，给出当时选用的模型、宿主及本地清单匹配。recorded_selection 是原报告指明的整套对象。manifest_matches 可以有多项，相同检查点的不同保存件不一定有相同研究来历。recorded_starts 沿具名起点回溯，missing 表示上游缺件，空列表仅表示没有进一步记录。匹配不证明能恢复优化器或能上场。使用时再次核实际所需文件。

`study` 先用当时实际公开输入与时钟逐手复算。优先按原来选定的名称和整套摘要取回。旧报告没指定时，只有唯一匹配才自动选择。可用 --source 指定，使用相同权重的其他材料做对照请用 --alternative。要跨次锁定，传 --report-pin、--source-pin、--alt-pin 对应清单的整套摘要。原选择不一致时先查 source_mismatches、策略模式、时钟与模型，不能解释替代玩家。turn 从 1 开始，动作索引从 0 开始。分歧后仍用原局面，multi_choice_turns 只计确有多个选项的局面。recorded_end 属于原局。

### 选游戏、运行、读回和退回

```sh
run=$(mktemp -d)
echo "$run"
.venv/bin/python -m spire inspect decisions-111
.venv/bin/python -m spire play "$run/base" --source once6-1202 --weights raw --host decisions-111 --seed C1TARGET01
.venv/bin/python -m spire review "$run/base"
```

inspect 对宿主核全部保存文件，对客户端只核标出的身份件。加 --client mac-115-5b7e59a8 可实际检查版本配对，本例 **应拒绝**。客户端 0.115 的单人首箱取走、跳过、分配未入袋和跨轮反例见[原生测试](tests/native/README.md)。不要据此宣布真人能接管。

play 只运行本机可信来源的研究宿主。--host-pin、--source-pin 锁定保存件。默认没有可见时钟，--limit 是非计分截断。--budget 8192 则启用可见时钟和到限结算，两者不能混用。选项应与所研究问题一致。按原先摘要和配置在新目录另开可以切回原玩家，不改变日常安装。

每局留下 worker.log、events.jsonl 与完成时的 receipt.json。日志可能含本机信息，只在私有环境使用。先写尝试，再写原生确认，然后取后继。没有确认、只有确认没有结算、控制器不符、快照断裂、到限截断等都不能用作完整胜负。失败时保留原目录，查最后一次尝试、确认与 worker.log，不能自动重发。review 用原玩家重算每手，不再启动游戏。它核内部一致性，不提供第三方真实性证明。部分终局分类共用，校验通过也不能反推唯一楼层。

同一个种子也可能产生不同的公开输入。对同一玩家、宿主、起点和时钟的两份独立自动局，用 `review "$run/base" --repeat "$run/repeated"`。第二份用相同的 play 命令另开到 repeated。两边分别复算，比较公共前缀内的输入字节与动作索引、全局手数和终局胜负、楼层及到限状态。输入不一致时退出 1，首个差异见 repeat.first_input_difference。动作索引相等不保证它们指向同一选择。此检查不比较游戏内部隐藏状态。

实际反例是 0.111 的 TRIAL 事件。参赛编号来自随时间初始化的随机源，宿主把它写入了选项数量。两局动作相同仍可能影响分数。保留原始帧，区分同题实打和固定输入比较。修改原生投影前先查哪些旧模型和训练样本用了这个特征。

### 离线重建 0.111 研究宿主

日常直接使用已核过的宿主。要维护生产端或验证换机恢复时，先取回可信的源码保存件和对应版本的私有运行材料。跨库转移时，分别对 source/decisions-111 和 decisions-111 执行 copy，只带源码缺少运行材料。以下实例用 .NET SDK 9.0.117 和 Mac ARM64。MSBuild 会执行项目代码，--pin 要用已核的源码摘要。不要拿未知来源的清单自行替换。

```sh
run=$(mktemp -d)
py=.venv/bin/python
"$py" -m spire rebuild-host source/decisions-111 "$run/build" --pin 7043823f59b36ab10cb1a5d991344b2453678bb04c1cf60b999a714218979723
lib="$run/build/library"
"$py" -m spire --library "$lib" inspect decisions-111 --research
"$py" -m spire copy once6-1202 "$lib" --pin 8c1c08c58f0ebf6f4b43b3b7b4e4176da6e401b41e2bd9b078c520596567feb9
"$py" -m spire --library "$lib" paired "$run/check" --host decisions-111 --source once6-1202 --weights raw --alternative once6-1202 --alt-weights ema --seed C1TARGET01 --budget 8192
```

source/decisions-111 保存已应用补丁的 wuhao21/sts2-cli d11aa88、游戏引擎桩、DirectHost 的 Host 和 P1v3、嵌入词表、许可与编译配置。list 看来源提交、补丁摘要、SDK 和绑定的参考宿主。只有这版组合验证过。构建不读旧源码树或已编译的四个输出，只从 decisions-111 取原始清单及 104 件材料，包括游戏、依赖、文本与原构建记录。游戏和相关运行件始终留在私有目录。

在新目录看 source 中可修改的工程、build.log 的诊断和 result.json 的命令与逐件摘要。上游入口在 src/Sts2Headless 的 Program、NativeDirectMode 和 RunSimulator，跨进程传输、动作确认、存档池和输入写入在 components/direct-host/DirectHost.Core。这里的 GodotSharp.dll 是宿主的桩。确定性构建显式嵌入链接与生成源，不依赖 Git 是否跟踪文件。现有项目仍有空值和成员遮蔽等编译警告。

只有四件编译输出与原件匹配，且全套 108 件摘要一致，才在 build/library 里生成新宿主。SDK 不符、源码损坏或结果不一致时停，查日志，在新目录重建。修改实验可在取出的 source 下运行 result.json 中的命令。变化的输出必须另作新版本，不能写回原件或沿用原资格。copy 只把明确指定的一个保存件复制到另一私库，目标不得已有同名件。清单里提及的其他保存件和库外文件不会随行。可用 SPIRE_BUILD_LIBRARY 指向备齐材料的私库运行对应测试。

### 改变开局分布，查实际结果

```sh
.venv/bin/python -m spire starts "$run/maps" --host decisions-111 --source once6-1202 --weights raw --seed C1TARGET01 --episodes 2 --save-share 1 --problem-share 1 --acts 0 1 0 --act-floor 0
```

这是独立的内存存档池。control 通道用确定性选牌检查真实开局，不能拿这些记录喂给学习器。第一局从头开始，之后按现有库存抽取。--acts 影响覆盖目标，问题档默认按数量抽，按目标抽用 --problem-mode target。检查 runs 内实际来源、幕、载入楼层和载入失败。未报告的抽取原因保持未知，设置比例不保证实际比例。

### 查高速采样留下的原始训练批次

```sh
.venv/bin/python -m spire batch native-8192-step1 --retention .995 --stop 2
.venv/bin/python -m spire batch native-8192-step2 --retention .995
```

按 --pin 选定整套材料，默认用当前同名清单。先核完整封存页、原生确认、行为玩家和整局抽样概率、价值与分布，再按生产者的分段选取。--start 从 0 起，--stop 不含上界，默认取完。第一个例子取原生产者前两段共 64 手，第二个例子含终局。核训练起源看 training_origin，核当次如何起步看 start_choice。重置为第 0 版也可能用的是成熟权重。行为按当时的保留系数复算，--retention 指定本次重算目标的每千步保留系数。非终局截断用已确认后继估值，未完战斗中缺少有效血量目标的行不计入相应分母。API 为 learning.feed.read_batch，返回 rows、segments、targets、provenance。该命令不更新模型。只接 R20 ABI 4 已完整封存的单局 CPU 材料，未接在线环形读写。

### 实测换掉训练实现会差多少

```sh
.venv/bin/python -m spire reproduce native-8192-step1
.venv/bin/python -m spire reproduce native-8192-step2
```

两次各自从原存点起步。reproduce 验原始整局，在内存里重做当时的一次更新。用 --pin 锁定整套摘要。只支持这两份 MFast-192 CPU 试验对应的起点和配方。各取前两段共 64 行，按原计划打乱，按记录的 96 × 16 补齐，使用有效的血量掩码、整模型裁剪、原优化器、学习率和滑动平均。这里第 0 步的存点配置写 2048，实际单批用 64。与 train 的局末更新和恢复格式分开。

ok 表示完成测量。检查 differences 中普通参数、滑动平均和 AdamW 各自的最大绝对差与最差项，exact 只表示这些张量数值完全相同。choices 对本批原始行序的普通玩家做固定局面比较，changed 列出改选位置，从 0 起算。极小的梯度差也可能改变更新。没有据此发布、替换或继续使用任何存点。重建一批和长期训练的效果分开判断。运行有原始材料的测试时，把 SPIRE_FEED_LIBRARY 设为相应的私有库路径。

### 做一次本机策略头试验，继续学习，再把成果放回游戏

```sh
.venv/bin/python -m spire learn native-8192-step1 "$run/first" --retention .995
.venv/bin/python -m spire learn native-8192-step1 "$run/second" --retention .995 --resume "$run/first"
.venv/bin/python -m spire study report/native-v2-c1target01 --seed C1TARGET01 --weights raw --trained "$run/second"
.venv/bin/python -m spire play "$run/new" --trained "$run/second" --host decisions-111 --seed C1TARGET01 --budget 8192
.venv/bin/python -m spire review "$run/new" --trained "$run/second"
```

learn 用 --pin 锁定一份有原生训练页和起点的材料。这里选的是该保存件中的训练开局及当时策略，和拿同名末版权重继续完整训练有区别。只接收已确认的完整训练局。先按全局计算双迹优势，用每千步保留系数改变行动成本，再分块按原顺序更新策略头，每次最多 64 行。主干与行为价值固定。仅保存这个试验的动量和游标，不能恢复 C1 正式优化器。再试一个成本时用新目录从头开始。plan、start、stop、policy_rows、optimizer_step 和 finished 给出实际学习范围。结束、材料错配或缺状态应停止。--trained 读本机试验的普通权重，可用 --checkpoint-pin 绑定检查点摘要。直接影响看概率、选择与实跑，不能用已见题推断胜率。

### 从新对局训练，保存后继续

```sh
.venv/bin/python -m spire train "$run/live" --source native-8192-step1 --host decisions-111 --seed LOCALTRAIN08 C1TARGET01 --rng-seed 8 --retention .995
.venv/bin/python -m spire train "$run/restart" --resume "$run/live/step-1" --host decisions-111 --seed C1TARGET01
.venv/bin/python -m spire train "$run/random" --scratch-vocab native-8192-step1 --host decisions-111 --seed LOCALTRAIN08 --rng-seed 8 --retention .995
.venv/bin/python -m spire paired "$run/change" --host decisions-111 --source native-8192-step1 --weights raw --trained "$run/restart/step-2" --seed C1TARGET01 LOCALTRAIN08 --budget 8192
```

第一条从保存件的末版普通权重另开，含策略、结局和血量头，新建优化器，本次版本从零起。第二条从第一局完成点恢复，再跑第二局，用于核对中断前后行为。第三条只借词表，随机初始化所有参数。首次启动给 --rng-seed 与 --retention，分别控制初始化及抽样随机数和每千次行动保留的回报比例。锁定来源用 --source-pin，锁定宿主用 --host-pin。恢复承接同一配方、宿主、优化器与抽样状态，可再用 --checkpoint-pin 限定所选检查点。下一局的游戏种子由调用者给出。相同开发题反复使用不能衡量泛化。

每个种子从头单开一局，使用 control、温度 1、可见 8192 步预算，从有效动作中按概率抽取。每个 step-N 下，request.json 先记选择，game 记录该局实际输入、策略、选择、确认和退出。仅完整结算后重算行为概率、局面价值、双迹优势、结局分布和血量目标。默认固定行为下每局做一次联合更新，分小批累积，只有实际多选行参与策略学习。优化器为本地单线程 CPU AdamW，策略和评估头各自裁剪，学习率见 recipe。指标包含实际行数、梯度、行为误差、采样与更新时间。时间不含全程准备和发布。完整结果最后写 result.json，配合本步模型、词表和优化器可独立恢复。缺件、配方或状态不符时停止。出错时查最后一步，保留未完成目录，人工分辨未确认提交。只能从已完成步骤在新目录开始下一局，不能恢复局中游戏。

要用同一版玩家同时采多局再做一次更新，给首次 train 加 --parallel N。每个宿主各占一个进程，默认按请求顺序分配独立抽样器，仍只在主进程做批推理。种子数必须是 N 的正整数倍。某局先结束后，其余局照常往下打。全部结算后合在一起算优势和梯度，逐局记录在 game/1、game/2 等目录。并行数会改变采样序列和更新含义。单局与成组训练不能用时间差直接比较性能。

```sh
.venv/bin/python -m spire train "$run/group" --host decisions-111 --source native-8192-step1 --rng-seed 8 --retention .995 --parallel 2 --seed LOCALTRAIN08 C1TARGET01
.venv/bin/python -m spire status "$run/group"
.venv/bin/python -m spire train "$run/next" --host decisions-111 --resume "$run/group/step-1" --seed C1TARGET01 LOCALTRAIN08
```

**中断后先查原操作。** 确认原进程已停，再给 status 传整个目录或单独的 step-N。它不开局，默认采样只读训练记录和原宿主材料。逐局看 attempts、confirmed、settled。unknown_submission 为 true 时先查原局，不能重发。游戏结算、拿到模型、可恢复训练各有证据，单份记录查不到原来还计划多少局。state_verified 只核本步状态。status 非零仍可能给出较早的 resume，或某步训练状态可用但实录有问题。保留原目录，核实影响后才在新目录从该步另开新局。把 resume 内的 resume、checkpoint_pin、host、host_pin 分别传给 train 的 --resume、--checkpoint-pin、--host、--host-pin，按 seeds_per_update 给整组题，不重填并行数。resume 为空时先找回原材料，不能把模型可读当作续训成功。

默认按完整局更新。原高速作业的异步采样与分布式运行仍独立。下文说明怎样单独带入学习状态。train、learn、实际评估分别取新采样、旧采样和贪心对局，三者的分母各自计算。

### 在本机把原生采样交给学习器

需要 C99 和 C++17 编译器，Mac 可使用命令行开发工具。首次使用会编译共享库。要隔离编译缓存，给 SPIREAGENT_NATIVE_CACHE 设一个自用目录。先核对 0.111 游戏原件和配套宿主，再在新目录执行。

```sh
.venv/bin/python -m spire inspect decisions-111 --research
.venv/bin/python -m spire train "$run/native" --gateway --parallel 2 --host decisions-111 --source native-8192-step1 --rng-seed 8 --retention .995 --seed LOCALTRAIN08 LOCALTRAIN09 LOCALTRAIN09 C1TARGET01
.venv/bin/python -m spire status "$run/native"
.venv/bin/python -m spire reproduce --step "$run/native/step-1"
.venv/bin/python -m spire reproduce --step "$run/native/step-2" --parent "$run/native/step-1"
.venv/bin/python -m spire train "$run/again" --resume "$run/native/step-1" --host decisions-111 --seed LOCALTRAIN09 C1TARGET01
```

游戏目标是 Mac ARM64 的 v0.111.0 和全解锁单人 Defect A0。inspect --research 核已保留的版本、游戏程序集摘要和模块号、资源来源声明与适配器声明。它不读取原包或证明能启动。研究入口另核实际还原的组件，开局再查宿主自报的程序集、加载的词表和初始进度。不同宿主可以服务同一个版本。一次配对或续训仍锁同一套宿主。普通 inspect 和旧记录读回不限定研究版。新版客户端的控制另测，不能借用这里的成绩。

本地新训练在 recipe 记录 cpu_dispatch 为 eager。CPU 取当前已经就绪的同形输入，只计算有效行。等批限时 1 微秒，两倍限时后优先派发等得最久的输入。这个限时不含前批推理和宿主排队。原生统计的 padded_rows 是预留的批行数，实际模型处理行数看 rows，策略训练有效行看 policy_rows。早期无此字段的训练沿用等批和补齐计算。调度会影响回执顺序和随机抽样，换起点或重跑即使给同一组种子也不保证轨迹相同。复算用原有记录。

--gateway 默认从至少两个宿主各取一整局，不能和 --prefix-pages 同用。当前只支持普通权重、温度 1、8192 步钟、自然终局。每组每个宿主预留 32 MiB 数据区和页索引，例子中 rollout.shm 每组逻辑长度约 65 MiB。内存还需容纳全组样本、模型及更新。首次用小组。C++ 网关在私有套接字上收输入、合批、采样并核动作确认，Python 负责 CPU 采样推理和联合更新，学习设备见下文。每个宿主跑完本组的所有局后退出。整组停稳后从 game/rollout.shm 读取按发布顺序交错的页。按实际控制令牌与各自的 worker.log 核对，结局由 episodes.jsonl 和宿主分别报告。gateway.json 给出实际确认、拒绝、推理批与填充数。每一行都要能回到实际行为版本、选择概率和后继。沿原生训练约定，混合后的优势先按单精度舍入再归一化。没有异步换版、多卡或正式吞吐保证。

rollout.shm 要求全新的独占区域，预留部分按零读取。在支持稀疏文件的卷上，未写入的部分通常不占盘。按实际容量预算磁盘，不能假定存储系统会保留稀疏布局。retain、copy 和 restore 都会核全部字节，包括全零块。读回前先确认生产进程已停，保留原文件且不要同时改写，尤其不能在映射读取期间截短它。既有同名区域会被拒绝，先查原任务和 status，再选新目录。

采样随机数也用到了各游戏请求的到达次序。同样的 --rng-seed 和题目不保证再采一遍能得到相同轨迹。逐行对照用原记录和 reproduce。续训时 recipe.gateway_sha256 必须和加载的原生库一致。换编译器或改动原生实现后，若无法匹配，在独立工作树用原提交、工具链和编译缓存继续，别改存点里的摘要。接替稀疏写入前的本地组合保留在 ba6f91e。

status 会核验本批文件、宿主和拟用的原生库，必要时会在缓存中编译，训练目录只读。恢复继承采样方式和原生库摘要。缺页、错版、断线、空间不足、非自然结束均不能用残批更新。查原请求、进程和原始日志，未确认的手不重发。不要补写收据。可从上一个可恢复的存点另开一组，或保留原件只做离线复算。

reproduce --step 按原样本重做更新，不启动游戏。第一次本机更新需要原起点或随机初始化的词表，其后给 --parent 指定前一步完整目录。可用 --pin 固定本步检查点摘要。看 matched 逐件摘要和 parameters 参数差异。另开游戏时，网关按组内抽样种子、策略版本和全局请求号抽样，连接先后及运行速度会改变每局获得的请求号。即使游戏种子与起点完全相同，新局也可能不同。

### 从旧学习器继续，或换学习参数重新开始

这两种起点都用新的 0.111 对局。下面的命令用本机 CPU、每组两局、一次整组更新。--carry 从旧保存件取出训练状态，保留原来的成功步数。--source 只取普通模型，步数从零开始。--resume 从本机已完成的一步继续，继承抽样器和学习设置。--carry 和 --resume 都不能另填学习率或回报比例。

```sh
.venv/bin/python -m spire train "$run/import" --host decisions-111 --gateway --parallel 2 --carry native-8192-step1 --rng-seed 8 --seed LOCALTRAIN08 C1TARGET01
.venv/bin/python -m spire status "$run/import"
.venv/bin/python -m spire train "$run/more" --host decisions-111 --resume "$run/import/step-2" --seed C1TARGET01 LOCALTRAIN09
.venv/bin/python -m spire reproduce --step "$run/import/step-2"
.venv/bin/python -m spire reproduce --step "$run/more/step-3" --parent "$run/import/step-2"
.venv/bin/python -m spire train "$run/new" --host decisions-111 --gateway --parallel 2 --source once6-1202 --rng-seed 8 --retention .995 --actor-lr .00015 --critic-lr .0008 --warmup-steps 64 --ema-decay .997 --seed LOCALTRAIN08 C1TARGET01
```

- **带入学习器**。使用与现有损失一致的 MFast-192 完整存点，要求无衰减、主干从零预热、头部恒定、未重置优化器的分组与历史可识别。核普通模型、两组 AdamW 的全部动量、独立滑动平均（EMA）和时钟。缺一项就停。--source-pin 可锁保存件。旧版 once6-1202 保留每千步 1，生成 step-1203。native-8192-step1 保留 .995，生成 step-2。--rng-seed 为新采样流提供起点。输入已有行动时钟，未恢复旧局、旧卡上未消费的页或当时的进程、设备与乱序。旧训练的累计行数和旧评估成绩不并入本机新采样。
- **另开实验**。--source 或 --scratch-vocab 配合 --gateway，一起给四个参数启用同一套整模型裁剪与 EMA。普通模型初始化 EMA。成功更新第 k 步主干用 actor-lr 乘 min(1, k/预热步数)，预热步数为零时直接用全值。头部始终用 critic-lr。全模型梯度范数裁至 1，AdamW 更新后旧平均占 min(ema-decay, k/(k+9))。结果 metrics 记录当步实际值，status 看下一步主干学习率。四项都不填时保留上文基础实验的两组分别裁剪、固定学习率、无 EMA。
- **复算与使用**。第一次本机更新的输入在来源库里，之后再传 --parent。reproduce 的 checkpoint 摘要覆盖两组权重。--resume 需要优化器文件与原收据。--trained 只消费模型、词表和收据。识别玩家要同时看文件摘要和权重选择，版本号可以相同。

```sh
step="$run/more/step-3"
.venv/bin/python -m spire paired "$run/shadows" --host decisions-111 --from-trained "$step" --weights raw --trained "$step" --alt-weights ema --seed C1TARGET01 LOCALTRAIN08 --budget 8192
.venv/bin/python -m spire review "$run/shadows/1/alternative" --trained "$step"
```

play（含 --exchange）用 --trained 和 --weights，paired 左侧用 --from-trained 和 --weights，paired 右侧及 study 对照玩家用 --trained 和 --alt-weights。本地训练目录默认 raw。缺少独立 EMA 时不能选 ema。Python 可传 spire.selection.LocalPlayer(path, "ema")。复盘用 --trained 提供位置，按记录还原，另给 --weights 只用于核对。

### 调整各项学习信号的权重

新实验可在 --gateway 与 --source 或 --scratch-vocab 一起使用时单独改下列参数。省略的项按表取值。Python 调用 train 时传 spire.learning.objective.Loss 实例作为 loss。此处改的是对同一批数据的训练目标，游戏原始奖励保持不变。

| 选项 | 默认 | 实际参与的行 |
| --- | ---: | --- |
| --value-coef | 0.2 | 所有行的结局分布交叉熵 |
| --terminal-coef | 0.1 | 在终局行上另算一次平均交叉熵，叠加到上一项 |
| --hp-coef | 0.1 | 有有效血量标签的行，训练辅助预测，不给喝药或留药加分 |
| --entropy-coef | 0.01 | 多选行，按合法选项数归一化熵，系数越大越鼓励探索 |
| --noncombat-log-barrier-coef | 0.005 | 战斗外多选行提高极低概率选项的代价，分母仍为全批多选行数 |

例如从普通权重另起实验，取消血量辅助项、提高探索项，再从保存步继续。

```sh
.venv/bin/python -m spire train "$run/changes" --gateway --parallel 2 --learners 2 --pipeline --host decisions-111 --source player/defect-a --source-pin "$pin" --retention .995 --rng-seed 8 --value-coef .16 --terminal-coef .12 --hp-coef 0 --entropy-coef .02 --noncombat-log-barrier-coef 0 --seed NEXTCOEFA NEXTCOEFB
.venv/bin/python -m spire status "$run/changes"
.venv/bin/python -m spire train "$run/continued" --host decisions-111 --resume "$run/changes/step-1" --seed NEXTCOEFC NEXTCOEFD
.venv/bin/python -m spire reproduce --step "$run/continued/step-2" --parent "$run/changes/step-1"
```

使用上例前按下文保留 player/defect-a，或换成已知带有结局和血量预测头的模型及其整套摘要。参数要求有限非负，前三项至少一项非零。行数、标签和损失值仍会统计。设零只取消该项对梯度的直接贡献，其他项仍可更新共享网络。metrics 中的 td、terminal、hp 是乘系数前的量，policy 已含两项探索权重。看 status 每步的 loss 与 request.json 的 recipe.loss，再用 reproduce 复算。旧格式缺整张表时沿用上表固定值，缺部分字段会拒绝。--carry 按原存点的匹配条件导入，--resume 继承，不允许在两者上另传权重。多进程共享一套设置。

### 在 Apple Silicon 上把一组训练交给 GPU

默认仍用 CPU。要在本机核对 MPS，先确认 PyTorch 能看到设备。以下使用已有的第 1 步、两组新采样和一次重启。每个输出目录都须是新目录。

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
.venv/bin/python -m spire train "$run/metal" --gateway --parallel 2 --pipeline --carry native-8192-step1 --host decisions-111 --learner-device mps --rng-seed 8 --seed LOCALTRAIN08 C1TARGET01 LOCALTRAIN09 C1TARGET01
.venv/bin/python -m spire reproduce --step "$run/metal/step-2"
.venv/bin/python -m spire reproduce --step "$run/metal/step-3" --parent "$run/metal/step-2"
.venv/bin/python -m spire train "$run/next" --resume "$run/metal/step-3" --host decisions-111 --seed LOCALTRAIN10 LOCALTRAIN11
.venv/bin/python -m spire reproduce --step "$run/next/step-4" --parent "$run/metal/step-3"
.venv/bin/python -m spire play "$run/from-metal" --trained "$run/next/step-4" --weights ema --host decisions-111 --seed REBUILDDEVC --budget 8192
.venv/bin/python -m spire review "$run/from-metal" --trained "$run/next/step-4"
```

新建原生训练时 --learner-device 的单进程选项为 cpu、mps 或 cuda:0。多进程的选择见下节。采样推理、目标、梯度裁剪、Adam 与 EMA 都在 CPU 上。每个更新复制出一份模型，每次最多送 64 行到指定设备跑网络并反向传播，梯度交回原优化器。MPS 上的词嵌入累加和带掩码的损失留在 CPU，避免重复索引的并发加法改变结果。真实采样的双精度校验也保留在 CPU。小组的拷贝和同步有成本，先测完整更新时间。CUDA 尚未在实机验证。多进程 CPU 的对照见下一节。

续训和重放继承原设备，不能换设备续算。没有所选设备时停止，保留原目录。用 status 核存点，找回兼容环境再继续。读回玩家和检查存档本身不需要 GPU。reproduce 的 matched 分开比较模型、优化器和词表三个文件，任何一项不同都要查原因。相同模型在不同设备上的浮点舍入可能不同。

### 用两个学习进程更新同一组

```sh
.venv/bin/python -m spire train "$run/two" --gateway --parallel 2 --learners 2 --carry native-8192-step1 --host decisions-111 --seed LOCALTRAIN08 C1TARGET01 --rng-seed 8
.venv/bin/python -m spire reproduce --step "$run/two/step-2"
.venv/bin/python -m spire train "$run/after" --resume "$run/two/step-2" --host decisions-111 --seed C1TARGET01 LOCALTRAIN09
```

--parallel 是采样宿主数，--learners 是同一台机器上算梯度的进程数，默认 1。多进程只在原生整组入口启用。必须有 Gloo，不能超过本机逻辑 CPU 数。Python 脚本启动处需放在 `if __name__ == "__main__"` 里。默认 CPU 按 8 行微批轮转，尾批保留，微批数小于进程数时本次不更新。所有进程各自读取核验整组，先按全局计算目标和分母，只对分到的微批做反传。Gloo 在本机把梯度求和。所有进程成功、逐项计数一致后，主进程才裁剪、更新和保存一次。未使用的参数不凭空增加优化器步数。

metrics.ranks 按进程编号列出每份实际用到的行数、策略行、终局、有效血量行、损失贡献和行为误差。进程报错或规约失败时先查 stderr 与原目录，保留样本，不从半步继续。恢复和复算继承进程数。改变进程数可能因浮点加法顺序而改变参数。要检查多进程复算，可给 SPIRE_WORKER_STEP 指定第一次本机更新目录，并给 SPIRE_FEED_LIBRARY 提供同一私库。给 SPIRE_WORKER_NEXT 另指向紧邻的下一次更新，可检查进程复用和失败退出。一次 train 复用同组进程，每步清除梯度，按当前参数重新计算。各进程仍要读取整批，借临时文件交换权重与梯度。

锁文件也覆盖 Linux x86_64 的 Python 依赖。可用 `uv sync --locked --dry-run --python-platform x86_64-unknown-linux-gnu` 检查安装计划。单独在目标机器上用 Python 3.11 执行 `uv sync --locked`，检查 torch.cuda、可见设备和 Gloo。本机仅核过依赖解析。游戏、.NET、设备驱动、运行库和存档版本须另核。现有游戏身份来自 Mac，不能当作已经支持 Linux 研究宿主的证明。

同机多张 CUDA 卡的实验入口。在具有可用宿主、CUDA 版 PyTorch 和 Gloo 的机器上，首次训练在双进程示例加 --learner-device cuda。先限定可见卡，再确认至少有 --learners 指定的数量。进程按编号各用一张可见卡，metrics.ranks 的 device 给出进程内逻辑编号，local_gradient_norm 是本进程贡献在求和与裁剪之前的二范数，不含参数参与标记。微批每 64 行轮转，尾批保留。卡不够时不启动采样，也不会转用 CPU。采样仍用 CPU，学习器各自取回梯度再由 Gloo 在 CPU 上求和，主进程统一更新。不要把单卡 cuda:0 当作多卡设置。

这条多卡路径尚缺 CUDA 实机验证。首次验证需先核实该环境所用游戏、驱动、原生库和已授权的资源。在小组训练后核每个进程的卡号、行数和梯度，再核恢复和 reproduce 的逐件差异。CUDA 归约和重复索引可能有浮点差异，不能直接认作逐字节相同。未验证跨机器运行，未替换原高速研究。

### 让下一组游戏与本次学习同时运行

```sh
.venv/bin/python -m spire train "$run/ahead" --gateway --parallel 2 --learners 2 --pipeline --carry native-8192-step1 --host decisions-111 --seed LOCALTRAIN08 C1TARGET01 C1TARGET01 LOCALTRAIN09 LOCALTRAIN10 LOCALTRAIN11 --rng-seed 8
.venv/bin/python -m spire status "$run/ahead"
.venv/bin/python -m spire reproduce --step "$run/ahead/step-3" --parent "$run/ahead/step-2"
```

在新实验启用 --pipeline。一次 train 的第一组用当前模型，更新前复制出下一组的出牌和评分模型。后续每组只落后一版。同组不换模型。每组要等全部局结清，成功才发布。恢复仍继承配方，从确认的存点和采样随机数状态重新开始，首组重新与学习器同版。分开启动和不中断连跑的采样条件不同。旧的同版实验不自动开启此模式。

用 game/sampling.json 查实际发出的采样请求，request.json 查学习输入。behavior_version、behavior_sha256 和 input_sha256 分别是出牌版、出牌参数和更新前参数的摘要信息。落后一版时附 game/sampler.safetensors，核它与父步骤更新前的参数一致，再用旧模型逐手重算实际选择的对数概率、价值和分布。学习器对当前模型算梯度。PPO 概率比默认裁到 [0.8, 1.26]，按优势符号取较小收益。可用 --clip 和 --clip-high 分别改变下侧、上侧宽度。metrics 的 clipped_low、clipped_high 是越界的多选行数。approx_kl 为多选行的平均值，每行算概率比减 1 再减对数比。--target-kl 默认 0.03，超过才拒收。所有进程共用这个门槛，不能把各自平均值等权相加。

看 request.json 中的 kl_math。新开和续训的更新均用 expm1-f64，先把多选行的对数比转成双精度，再算 expm1(x) − x。只影响是否接受这次更新，概率比和梯度仍用原精度。旧记录缺此字段时，reproduce 复算原单精度相减，极小门槛可能因舍入误拒。旧结果保留，不能用新统计改写过去的通过或拒收。

拒收时返回 1。rejected.json 记录未应用的批次，优化器、EMA 和成功步数不前进，停止这次实验。若已派发下一组，等它结束，在 unused.json 记录实收或错误。status 分列已保存、拒绝和仅采样，保留所有分母。中断时也检查未发布目录和 worker.log，不自动重发。用 status 指出的已核存点、另外的题目和新输出目录继续。overlap_previous_update_seconds 只量当前采样与上次更新重叠的时间。每组另存旧权重且重算预测，仍有整组拷贝和进程通信成本。没有验证跨机器、组内换版或长期吞吐。

### 从地图存档继续采样，查哪些选择真的用于学习

先跑上面的原生双宿主示例。再在首次 train 加 --episodes 和 --save-share。每个种子启动一个宿主，--episodes 指它在本次更新前共跑几局。每个宿主的首局都从头开始。其余各局可从这个宿主刚收集的内存存档开始。每组重新建池。恢复保留设置、模型与优化器，不保留在途游戏或旧池。

```sh
.venv/bin/python -m spire train "$run/pool" --gateway --parallel 2 --host decisions-111 --source once6-1202 --rng-seed 8 --retention .995 --seed LOCALTRAIN08 C1TARGET01 --episodes 2 --save-share 1 --problem-share 1 --problem-mode natural
.venv/bin/python -m spire status "$run/pool"
.venv/bin/python -m spire train "$run/more" --resume "$run/pool/step-1" --host decisions-111 --seed C1TARGET01 LOCALTRAIN09
.venv/bin/python -m spire reproduce --step "$run/more/step-2" --parent "$run/pool/step-1"
```

| 想改的事 | 首次启动的参数和生效条件 |
|---|---|
| 要多少从存档开始的局 | --save-share 从 0 到 1。0 时不建池，后续新局的种子由宿主给原字符串追加局号减一。1 也只在有可用档时才能取。每组两个宿主各打两局，最多两局从存档起 |
| 多练之前输掉前的局面 | --problem-share 默认 0.5，普通和问题两类都有库存时参与选择。只有一类可用时不能按这个数推算。--problem-mode natural 默认按可用问题档数量给各幕分配机会，target 才使用幕目标 |
| 改三幕覆盖 | --acts 默认 35 33 32，给普通档和 target 模式的问题档指定初始目标。--act-floor 默认 0.1。目标受可用库存、已有覆盖和下限影响，不能指定某个存档。看 worker.log 中 direct_ready 的 save_sampling 核初始值和模式 |
| 约束重复和容量 | --uses 默认 8，--capacity 默认 16，分别是每档复用和每个分类桶的上限。请求记在 recipe.sampling。宿主未回报实际剩余次数或每桶容量，不能只凭请求证明实际库存 |

看 status 的 games 查各宿主每局的起点、存档编号、幕、实际载入楼层和结局。by_origin 分开列从头局 fresh、普通存档 general 和问题存档 problem 的局数、已用于更新的行数、多选行数、训练中获胜局数。比如 2 局从存档开始，可能各只打十几手，按局数看会高估它们实际占用的学习量。载入失败数和读取目标失败数保留宿主原报告，不能相加当局数。所有这些局都属于训练，不能据此报正式胜率。

### 在局中做一次更新，查新玩家到底用了哪些手

要检查非终局段能否用于学习，首次成组训练可显式指定每局取开头几段。用同一组的旧玩家把各局打完，下一组才使用新玩家。示例在两局的首段都交到后立即学习一次，随后用更新的权重再开两局。

```sh
.venv/bin/python -m spire train "$run/cut" --host decisions-111 --source native-8192-step1 --rng-seed 8 --retention .995 --parallel 2 --prefix-pages 1 --seed LOCALTRAIN08 LOCALTRAIN09 C1TARGET01 LOCALTRAIN08
.venv/bin/python -m spire status "$run/cut"
.venv/bin/python -m spire train "$run/from-cut" --host decisions-111 --resume "$run/cut/step-1" --seed C1TARGET01 LOCALTRAIN08
```

- 同步 CPU 试验，要求至少两个并行宿主。各局每 32 手交一段，未结算的尾端等下一手送达确认，再拿它的行为估值。提前结束按实收交，最后不补齐。保留实际采样的对数概率和价值预测。目标按原生 R20 的分段精度计算，整批归一。反传和更新复用本地训练方法。
- status 的 sampled_rows 是打完的总手数，used_per_game 是各局进入本次更新的手数，rows 是它们的总和。查看 result.json 中的 policy_rows、hp_valid_rows 和 terminal_rows。只用前几段会系统性偏向前期。其余手只作跟踪，不能计入学习速度。要全局学习仍用默认方式。
- 失败时核 game/pages.jsonl 的 offer 和 accepted。差一行可能是消费结果未知，不能重放。game/update.json 是内存里完成一次更新的记录。等所有局结算、有完整的保存结果并通过检查再从该步恢复。续训继承取段设置。跨次 page 的局号按实际运行重新生成。

### 只交付可上场的玩家

已有本地训练步，想给另一位开发者上场或复查时，用 player/ 命名。要续训或核采样用下一节的 step/。直接从本地目录试用仍可选 --trained，读取原模型、词表和 result.json。

下面的 step 指向已选定的训练目录，checkpoint 是该步 result.json 的 checkpoint_sha256。other 是接收方的私有库，需另外备有同一版本的 decisions-111 宿主。host_pin 取该步 plan.host_pin。先选定材料，别在原目录继续写。

```sh
.venv/bin/python -m spire retain player/defect-a "$step" --checkpoint-pin "$checkpoint" > "$run/player.json"
pin=$(.venv/bin/python -c 'import json,sys;print(json.load(open(sys.argv[1]))["sha256"])' "$run/player.json")
.venv/bin/python -m spire copy player/defect-a "$other" --pin "$pin"
.venv/bin/python -m spire --library "$other" play "$run/from-player" --source player/defect-a --source-pin "$pin" --weights ema --host decisions-111 --host-pin "$host_pin" --seed REBUILDDEVC --budget 8192
.venv/bin/python -m spire --library "$other" review "$run/from-player"
```

保存前会核对原训练收据、文件和模型内的计划。检查返回的 metadata.weights，只有 raw 时上例改用 raw。保留的是完整原检查点和词表，可能含价值头、EMA 和训练参数，按私有材料处理。不会附带优化器、生产日志或对局。交接时给出名字、整套摘要和所选权重。接收方直接用 --source，恢复原玩家也用原来的名字、摘要与权重。改进后的玩家用新名字。缺件、同名异物、摘要或权重不符要停下来核对。搬运不证明学习有效，已有训练题不会因此变成未见题。

### 留下能独立取回的训练步

把完整训练步命名保存在私有库，查看清单，取到其他目录再检查。这里用上面并行示例的第一步。需要同版 Python、Torch 和单线程设置。本命令只向指定库追加新件。传 --library 选一个独立库，把整个库作为一个整体搬运，保管好 retain 给出的整套 sha256。只有清单不能还原。存放盘须支持同一目录内的硬链接。

```sh
store="$run/private"
.venv/bin/python -m spire --library "$store" retain step/group "$run/group/step-1" > "$run/saved.json"
.venv/bin/python -m spire --library "$store" list
pin=$(.venv/bin/python -c 'import json,sys;print(json.load(open(sys.argv[1]))["sha256"])' "$run/saved.json")
.venv/bin/python -m spire --library "$store" restore step/group "$run/back" --pin "$pin"
.venv/bin/python -m spire status "$run/back"
```

训练请求、状态、回执、词表、实录和现有工作日志一起保存，含私有信息。只收完整组。宿主和祖先不随存点搬走，继续前用拥有对应宿主的库运行 status。整套摘要与检查点摘要用途不同。重名不覆盖，损坏或缺件查原副本，写入中断先用 list 核本次名字。未发布的数据块可能保留。搬运不改变训练、复查和考试的资格。

### 在研究游戏里接一手

给 play 加 --exchange，可在每手查看建议、用开发代理改选、让玩家走几手或直接交回。该记录只供开发，不计真人示范或成绩。例子沿用上面取回的训练步，直接用保留库玩家时将 --trained 和路径换成 --source once6-1202 --weights raw。review 此时省略 --trained 和路径。

```sh
.venv/bin/python -m spire play "$run/seat" --exchange --trained "$run/back" --seed C1TARGET01 --host decisions-111 --budget 8192
.venv/bin/python -m spire review "$run/seat" --exchange --trained "$run/back"
```

这条 play 命令每次向标准输出写一行 JSON，暂停等标准输入。根据 actions、suggestion、scores 和本手 token 回复一行。token 只用一次。下面的 T 换成本手真实字符串，index 从 0 开始。任选一种，收到新局面后再决定下一手。

- `{"token":"T","index":0}` 由开发代理选第一个动作。即使照着建议选，也记作外部选择。
- `{"token":"T","steps":1}` 由玩家走一步后暂停。正整数可指定多步，null 表示交回到本局结束。
- `{"stop":true}` 或等输入时关闭输入会留 stopped，退出码 1。正常结算输出最终回执。过期指令、无效输入或提交错误时停止，保留原目录，不能把未收到回复当作未执行。先看 events.jsonl 中最后的 decision、attempt、commit 或 unconfirmed。不支持从半局重开。

在 Python 用 `from spire.exchange import exchange, review_exchange`。在 `with exchange(library, out, player=path, host="decisions-111", seed="C1TARGET01", budget=8192) as s` 里串行调用 s.view()、s.choose(token, index) 或 s.run(token, steps)，需要完整公开输入时读 s.frame。退出后取 s.receipt。review_exchange(library, out, trained=path) 核原建议和每次控制者，external_choices 列出外部选择与建议。闭合的主动退出也能复查。未闭合的记录不能证明这一局完成。

要追到某一手，执行 `.venv/bin/python -m spire review "$run/seat" --exchange --cases --step 0 --trained "$run/back"`。省略 --step 逐手导出。只查一手也先核全局。建议、尝试、收到、看到后继分别看 suggestion、attempt、delivery、successor_observed。actor 只在送达后填写。scores 是复算分数。没有完结收据时，结构完整的前缀可诊断，退出码非零。外部程序不能标作真人。这些材料只供开发复查。

要给另一位开发者复核实际改选，先退出 play 再保存。下面沿用本地玩家，接收方还需要用相同版本的宿主和原检查点。玩家在保留库中时省略 --trained，另备该保留件。

```sh
.venv/bin/python -m spire retain exchange/first "$run/seat" --trained "$run/back"
# 把上一步输出的 sha256 填到 pin。
.venv/bin/python -m spire copy exchange/first "$run/other-library" --pin "$pin"
.venv/bin/python -m spire --library "$run/other-library" restore exchange/first "$run/returned" --pin "$pin"
.venv/bin/python -m spire review "$run/returned" --exchange --cases --trained "$run/back"
```

只转存原始事件和存在的收据。保存前按原玩家复算建议。检查 sealed、status、last_delivery 和逐手 delivery，区分已送达的改选和未确认的尝试。查看 external_choices 和 overrides。主动停止或中断可以保存，取回复查仍保留原缺口。只有已确认选择能计入 external_steps。不要用开发代理的选择做真人示范或训练。

### 让两位玩家分别打同一批开发题

```sh
.venv/bin/python -m spire paired "$run/pair" --host decisions-111 --source once6-1202 --weights raw --alternative once6-1202 --alt-weights ema --seed C1TARGET01 LOCALTRAIN08 --budget 8192
.venv/bin/python -m spire review "$run/pair/1/alternative"
```

每题各开一局，使用同一宿主、时钟和从头开局条件，双方都按各自的选择打下去。要比较上面的两次学习，把两组玩家参数换成 `--from-trained "$run/first" --trained "$run/second"`。复查本地玩家时也给 review 传相应的 --trained。锁定保存件用 --source-pin、--alt-pin、--host-pin，左、右本地检查点分别用 --from-checkpoint-pin、--checkpoint-pin。种子不可重复。使用 --limit 时不要同时给 --budget。

plan.json 记录题目顺序和两边实际选定的材料。result.json 的 summary 先看 requested、paired 和 unpaired。每边的 wins、mean_reward 按各自核过的 settled 局统计。paired_alternative_minus_source 只在配对成功的题上算右减左，依次给平均原始奖励差、胜率差（百分点）及双方同胜时的平均步数差。没有可算的样本为 null。rows 给出逐题的楼层、步数、结算和首次选牌或其他动作的分歧。first_change 从第 1 手开始，动作下标从 0 开始。分歧后的局面可能不同，无法单凭终局断言哪一手造成差距。已见题只说明这些局，不能据此认定总体变强或当作终评。

显式预算耗尽的败局计分。安全截断、出错或核不上的对局保留在请求分母，整批 ok 为 false。先查 rows 的 reason、对应侧的 detail 和该题目录下的日志。各次尝试独立，失败动作不重发。另做一批用新目录。

```sh
.venv/bin/python -m spire review-paired "$run/pair"
.venv/bin/python -m spire review-paired "$run/local-pair" --from-trained "$run/ahead/step-2" --trained "$run/ahead/step-4" --history "$run/ahead"
```

给 review-paired 传已有批次目录。每侧若用本地训练结果就附上对应路径，左边 --from-trained，右边 --trained。第二行假设已用这两步产生 local-pair。保留 plan.json、各题目录、原宿主清单和玩家材料。复核按计划取回双方权重，重算每手选择和配对，不开游戏，不补写或重发。summary、rows 是复算结果。result_matches 表示与原 result.json 全部字段一致，differences 给出差异路径或读取错误。仅原件一致且全部配对才 ok。安全截断可核实但不计分。缺汇总时仍能查现存对局，缺单局收据按复核出错留在分母。不能由此断定原故障原因。计划或模型缺失先找回原材料。

--history 接一个或多个本地训练目录或单步。training_overlap 从两名玩家各自的检查点沿摘要向前查已验证的成功更新，列出同名开局种子的命中及步号，不把同一步号的其他实验混进来。从普通权重另开实验时，第 1 步的 restarted_from 指回原玩家实际版本。按 checked 中的 checkpoint_sha256 和 matched_seeds 分清各实验里的同号步。载入存档另计，不为它补猜种子。missing_parent_sha256 是尚未查到的上一份，外部起点常在这里断开。这个结果只用于发现交叠。即使全数未命中，也未排除旧采样、题目别名、人工调参和其他用途，不授予未见题或终评资格。

## 修改从哪里开始

| 要改的事情 | 入口和需要保住的条件 |
|---|---|
| 游戏身份或运行 | games 取回并核实，direct 管单局动作确认和内存开局，play 组织调用。不能用游戏版本号替代实际组合 |
| 玩家看到的东西 | p1 只解释已有发行布局、引用与词表。原生写端属于宿主。更换表示前用固定帧和真实记录对照。玩家看到什么、允许做什么发生改变要先重审相应使用承诺 |
| 模型和输入 | players 下 features 和 actor 解释 MFast 槽位与权重，batch 供训练复核。改投影比较全体分数，单看最高分选项容易漏错 |
| 真实记录 | records/evaluation 导入旧评估，session 读新单人自动局，共用 evidence 的结算语义。人机混合需要实际操作者和接管证据，不能给旧格式加个名字就认作示范 |
| 研究和学习 | research 解释固定输入下能回答的问题，paired 比较真实对局。learning 里的 native 与 feed 读封存批次，collect 与 parallel 采新局，critic、targets 和 objective 算预测、目标及联合更新，online、state 和 status 负责训练、保存和恢复。archive 与 library 管私有存取，exchange 管开发代理交替与读回。模型产出、推理可用、完整续训、终评资格分开验证 |
| 保存件和来历 | library 只管取件，origins 追实际来源，selection 选权重。命令调用这些能力，不另写判断 |

原生采样的接线在 learning/gateway.py，推理在 players/gateway.py，ABI、合批、采样与内存页在 gateway/core。训练用的原生解码器须和 p1 的 Python 读端分别验。

第一批新工程源码以空根建立。旧对照 e8d2853ad 保留研究和退回能力，7ff71aa08 可复查迁入时的写端和合成帧来源。保留 P1v3 读端是为了已有宿主和模型，Python 写入器、词表扩写、审计和源码绑定已撤。这里的 Episode 和 Policy 只描述已确认自动局与当前评分模型，不要求未来的真人、搜索或其他玩家服从这套格式。

客户端测试包与只读观察器分别构建。带包严格签名核验失败，移出后原版文件和签名复核通过。退出仍有引擎资源报错。完整客户端接管、人机交替、正式高速训练与评估、切换主线均另验。私有主管从交接项目 AGENTS.md 恢复当前范围和实收，公开源码不携带私有授权。新开发者先用上面的正常入口完成一次真实改变。若必须靠前任口授，把缺少的能力或说明补到实际需要的位置。
