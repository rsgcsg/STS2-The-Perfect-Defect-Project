# 0.115 单人选牌与宝箱的选择和确认

在 .NET 9 SDK、候选 Python 环境和指定 0.115 Mac ARM 隔离副本的机器，从仓库根运行以下命令。可追加 `--library DIR`。

```sh
.venv/bin/python -m tests.native.check
```

先按保存件摘要只读验证隔离副本，再编译。进程加载 sts2.dll、System.IO.Hashing.dll、SmartFormat.dll 和 SmartFormat.ZString.dll 时再核实际字节。依赖缺失、版本不同或断言失败均非零退出。查错误和原件，修正后在全新测试进程运行。成功时最后一行 JSON 分三组。

## 同名打击选哪张

`neow` 里是两次独立的 SPIREOPEN7 单人标准局，Defect、A0、默认幕、UnlockState.all。对照相同版本的开局时，先核 game_sha256 与种子、角色、模式、进阶，再逐项比以下结果。

1. [原生事件生成](UpgradeCheck.cs)用 CreateForNewRun 建局，测试指定 Neow 房间并添加相应历史。BeginEvent 生成的 options 应依次以 POMANDER、NEW_LEAF、LARGE_CAPSULE 结尾。若生成有差，立即停止，不注入缺失选项。
2. 选首项并执行 EventOption.Chosen，实际由 Pomander 的获得效果调用选牌。accepted 对应所选项，deck 对应选牌前的牌组，slots 是原生可升级候选对应的牌组下标。起始牌组有四张同名打击，均从 0 开始计数。两局 selected 分别为 1、3。levels 只有该槽变为 1，所有实例和顺序保持不变。inventory 应为 CRACKED_CORE 和 POMANDER，finished 应为真。单看原生日志两次都只记 STRIKE_DEFECT，无法分辨实例。

[一次单选升级](../../native115/ResearchUpgrade.cs)供隔离测试使用。在该玩家 CardSelectorStack.UseSelector 作用域内等待原生效果。回调读候选的牌组下标，返回其中一个牌组下标。选择器把原对象交还游戏，效果完成后调用 RequireApplied 检查后继。另有候选顺序为 2、0 的独立检查，避免把候选位置误当牌组槽。选择器只接受一次、恰好一张牌。失败可能发生在遗物已入袋之后，不能在原局重发。

测试直接设置玩家选择栈，以本地化键代替提示文本，使用内存占位图标。ancients 文本表为空。图标缓存警告来自缺少真实贴图。此处没有模拟点击、预览确认、事件同步、实际行进路线或战斗。观察到的字段可以逐项比较，不能推出整局等价。

## 首箱取走和跳过

`treasure` 从游戏的 Player.CreateForNewRun 创建 Defect，RunState.CreateForTest 建标准单人测试局，直接压入宝箱房与历史。设置 NumberOfRuns 为 0、两只遗物袋只装 GORGET。原生 BeginRelicPicking 触发首箱教程。每例独立起局，玩家编号为 1。

- `take` 用轮次 0 和下标 0 执行 PickRelicAction。同步器分配一次，研究执行者接着调用原生 RelicCmd.Obtain。玩家收到一次 RelicObtained，历史有一项已选，初始 CRACKED_CORE 之后多出 GORGET。核对实际入袋对象、归属、原型和选择关闭。
- `skip` 用空下标执行同一动作。同轮跳过在房间退出通知后清空，玩家背包不变，分配、获得和已选历史均为零。两例均拒绝重复调用。
- `stale_room_rejected` 检查替换为同类型另一房间后不能再提交原选择。`award_without_delivery` 统计脱离发放者直接调用 OnPicked 的匹配分配数。该例分配一次、选择关闭，背包仍无新增。

### 接入边界

[只读观察](../../native115/TreasureOffer.cs)在游戏线程传入同一局的 RunState 和当前同步器。读 Player、Relic.Id，提交前 RequireCurrent 复核原房间、玩家、同批物品、投票和持有物。RelicsAwarded 回调内调用 MatchesAward，此时同步器还未关闭。待关闭并取到玩家获得的对象，再用 WasAdded 核新增。只覆盖单人标准模式、一个选项、末尾新增一件的情形。客户端还要核当前操作者、界面是否开放和对应的 HoldersInUse，关联原请求并等待实际交付。

[隔离研究执行](../../native115/ResearchTreasure.cs)只供 TestMode、无本地客户端和无其他发放者的测试进程。在 BeginRelicPicking 后由唯一驱动创建一次 ResearchTreasure，读取 Offer，再调用一次 `await decision.Choose(take)`。取走返回新增遗物，跳过返回 null。执行抛错时可能已经分配或入袋，保留现场，不重发。客户端已有界面负责发物，禁止接入这个执行者、重复 Obtain 或用退出通知探测真实对局。

## 跨轮反例和覆盖范围

`cases` 保留四个独立的跳过反例。测试构造未初始化的玩家和物品、指定活动轮次。每例动作完成回调一次、分配零次、退出前仍活动。退出后本轮两例清空，过期和未来轮两例未清空。过期警告来自原生同步器。不能把完成回调视为已接受，也无法据此推断普通单人会出现跨轮。

宝箱测试直接使用动作的 TestSynchronizer、OnEnqueued 和 Execute。模型枚举限定为游戏自带的全部模型，不扫描其他 Mod，使用游戏自带的内存档案替身 MockGodotFileIo。以 GodotSharp 为程序集名提供类型加载、按键名和日志所需的最小接口，另有 Sentry 空初始化和仅供加载的 Scope 类型。禁止把测试产物放进游戏或发布目录。未运行真实引擎、排队服务、地图流程、界面、个人档案或其他遗物效果。

## 和隔离客户端逐字段比对

保留客户端每次运行的工作目录和同一份控制测试包。工作目录用 client.window 输出的 work。下面会重做原生测试、按原进程和会话重新读游戏输出、对照 Python 回复与 11 个共同字段，不会再开客户端。

```sh
.venv/bin/python -m tests.native.check --package "$package" --opening "$first" --opening "$second"
```

一次也可只传一项 --opening。核实 matched_openings 里的会话、槽位和等级。只接已验证的 1、3 号槽。传错包、动作和回复不符、未收到战斗场景、原生选项或后果不符时失败。没有对照记录的普通检查只证明测试进程本身。
