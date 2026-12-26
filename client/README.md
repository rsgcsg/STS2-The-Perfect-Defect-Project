# 0.115 单人实机开局和观察

## 用开发程序做选择

测试包 0.4.0 在独立 macOS 客户端实际启动 Defect A0 单人标准局。没有画面，用游戏提供的开局函数、全解锁玩家、默认幕和固定种子 SPIREOPEN7，不保留对局档。绕过了手工选人、选幕与教程。只关闭介绍抢先体验的说明页，不确认其他协议。只在本人允许实际操作的隔离测试中使用。先按项目占用登记确认无人使用，日常游戏优先。不要安装到日常游戏、改签或更改系统保护设置。

在项目根用可信源码构建，记下最后一行包目录作为 package。两次启动都离线，先生成新设置，再在本次 HOME 启用 Mod。操作局默认 3000 帧上限，等进程退出并退回克隆，不要并发启动。

```sh
.venv/bin/python -m client.build --route
.venv/bin/python -m client.window "$package" "$(uuidgen)" --test-load --route
```

0 表示测试收到三次匹配回复、实收升级和进入战斗、日常档内容一致、退回通过。分别核 observer.replies、observation.opening、shared_unchanged、restoration_verified 和 signatures。**加入两件后严格签名检查仍失败。** macOS 在本机允许正常启动，移出两件后原版严格签名通过。退出日志有节点和引擎资源释放错误。即使出现 NGame.Quit 也没有证明正常无错退出。1 是测试未完成或验证失败，2 是启动前参数或路径错误。不能根据 return code 判断已提交动作未执行。失败查 work 下的 report.json、observer.stdout、observer.stderr 和 home/turns，查清再另开，不能自动重发。

实机选择由 client.route.example 返回当次 options 的零基下标。当前支持的开局是选 Pomander、在升级页选择一张牌、在地图上选一个可达点。示例选第一张牌的同名第二份，地图选最左。客户端核同一组节点和一次性令牌，按按钮后查原生 WasChosen、卡牌对象与整副牌等级、背包、RoomEntered 及实际坐标，再看战斗场景。0.4.0 未操控战斗，不能证明模型已上场、游戏规则跨版相同或真人体验合格。

要改选择，在独立 Python 进程里从项目根调用下面的入口。每次调用都会另开两次，受相同使用条件限制。回调只取当前选项，在客户端时限内返回。三个回调以外的对话推进和升级确认由测试包处理。回调报错或超时，查 observer.decision_error、最后的 offer 与 choice。不能将这个试验当成通用牌局协议。

```python
from pathlib import Path
from uuid import uuid4
from client.route import example
from client.window import preflight
from spire.library import Library

def decide(kind, options):
    if kind == "upgrade":
        return max(i for i, c in enumerate(options) if c["card"] == "CARD.STRIKE_DEFECT")
    if kind == "travel":
        return len(options) - 1
    return example(kind, options)

home = Path.home()
report = preflight(Library(home / ".local/share/spireagent/retained"), Path(package), uuid4(),
                   home / "Library/Caches/SpireAgent/windows", test_load=True, route=True, decide=decide)
```

离线重读用下方 verify 命令，传本次 observer.stdout、observer.pid、session，选择 --require opening。它只能核收到的游戏记录，不能代验 Python 回复原件、退出及档案恢复。现场两次更换程序，十张牌中的第 2 和第 4 张分别单独升级，房间坐标分别为行 1 列 1 和行 1 列 5。序号见 opening.slot，从 0 开始。

## 在同一开局控制首回合或打完第一场战斗

用 `--combat` 构建 0.10.2 测试包。沿用上一节的隔离、占用、关闭说明页、签名风险与恢复条件。构建本身不会启动。下面第二条命令会启动两次。不能把 `--route` 和 `--combat` 混用，也不能把一个版本的实测归到另一个包。

```sh
package=$(.venv/bin/python -m client.build --combat | tail -1)
.venv/bin/python -m client.window "$package" "$(uuidgen)" --test-load --combat battle
```

上例以第一场战斗出结果为目标，操作局最多 5400 帧，启动器等待上限 200 秒，程序回调须及时返回。只要首回合时去掉末尾的 `battle`，到第二回合可操作就停，保留 3000 帧和 120 秒上限。此前 0.5.0 的首回合和 0.6.0 的首战均可用原包与 observer.stdout 交给 `client.verify` 读回。0.5.0 发布初期的历史报告缺少后来加入的 goal、turns、outcome，`review-client` 与 `retain` 不接受这些报告。请保留原件，不要补写字段。

使用自己的程序时，把上节 Python 例子的 `route=True` 换成 `combat="battle"`。只要首回合则用 `combat=True`。回调仍返回本次 options 的零基下标。开局三次后，kind 为 combat，出牌和结束回合都要回答。内置示例优先打有单体目标的牌，随后按手牌顺序出牌，最后结束。也可主动少打，例如只出一次指定目标的攻击就结束。

```python
def decide(kind, options):
    if kind != "combat":
        return example(kind, options)
    end = next(i for i, m in enumerate(options) if m["action"] == "end")
    pos = options[0]["position"]
    if pos["energy"] < 3:
        return end
    return next((i for i, m in enumerate(options)
                 if m.get("card") == "CARD.STRIKE_DEFECT" and m["target"] is not None), end)
```

- `play` 带手牌槽 slot、战斗牌实例 instance、card、升级等级 level、当前费用 cost、目标编号 target 与敌人类型 enemy。无须指定目标时后两项为 null。单体目标逐一列出。用 instance 和 target 区分同名卡牌及敌人。槽位随手牌变化，不能跨手复用索引。最后一个选项是 `end`。
- 每个回调选项中的 position 来自本次 offer 的同一份局面。含战斗轮数 round、玩家回合 turn、能量、血量、格挡、手牌和敌人。文件外层的 turn 是从开局算起的请求编号。仅限上述开局的初始牌组和已升级的一张牌，未扩展到药水、嵌套选择、领取奖励或下一房间。
- 客户端重核原对象、节点、候选、局面与令牌。手动出牌经过原生 TryManualPlay，逐张枚举手牌与可指定敌人的组合，核对指定目标钩子及 CanPlayTargeting。结束使用结束按钮的 CallReleaseLogic。两者都走原生动作队列，没有模拟鼠标拖动。
- 按 observation.actions 查 combat_start 的目标和遭遇，以及逐手 offer、reply、submit、queued。非结算手只有同一动作完成、原生出牌完成记录匹配原牌和目标、牌离手并回到可操作状态才记 played。结束回合要有同一玩家的 PlayerEndedTurn 和下一回合可操作局面才记 next_turn。敌人死亡后以新局面重列候选。
- 选择整场时，最后一手可以是出牌或结束回合。出现原生 CombatEnded 后，核最后一手的实际执行、房间、人物存活和局状态。胜利还须收到 CombatWon 和奖励界面，失败要有死亡、局终止和失败界面。满足条件才记 battle_end。查看 observation.combat 下的 goal、complete、outcome、plays、turns、end。末手的 end.after 给出结果和界面，未结算的出牌和回合交接给出后继局面。首回合模式的 complete 仅代表到达第二回合，此时 outcome 仍为 unknown。若首回合内就有胜败，保留结果，未到第二回合则该目标仍未完成。
- 离线读回用下方 verify 命令传 `--require battle` 要求整场胜或败，`--require combat` 只核当次选择的目标。核 observer.replies 应依次等于 opening.replies 加 combat.replies。verify 不能独立重判游戏规则、实际控制者或日常档恢复。
- 退出、超时、待答时状态变动或未确认的动作均不能当作胜败。查 observer.stdout 中的 `SpireCombat waiting for`、stopped、最后请求与原生记录，核对 home/turns 的 offer 和 choice。保留现场，不重发。

## 让程序连续打几场并领取奖励

同一 0.10.2 包的 `rooms` 目标接受指定种子和场数。照第一节先确认隔离、占用及签名风险。下例以连打两场并回到地图为目标。每条 window 命令实际启动两次，不要与其他实机测试并发。

```sh
package=$(.venv/bin/python -m client.build --combat | tail -1)
.venv/bin/python -m client.window "$package" "$(uuidgen)" --test-load --combat rooms --seed SPIREOPEN7 --rooms 2
```

- 种子传 1 至 32 个大写英文字母或数字，按实际开局读回核对。这里沿用单人 Defect A0、全解锁和默认幕。场数取 1 至 99，指**每场胜利后都完成奖励选择，最后一场回到地图**。中途事件、宝箱、商店单独记录，不计战斗场数。0.9.0 到商店就停止。0.8.0 遇宝箱就停止。旧 0.7.0 的开局回调为 ancient，仍可按原包重读，不能按新包补判旧记录的停止点。
- 这是程序控制的试验。命令行采用公开的 `client.route.example` 策略。开局和普通事件均选当前首项，包括下一句对话、选项、独立选牌格和继续按钮。若出现升级则选首张的同名第二份，没有就选首张。地图优先最左的 Monster，否则最左。出牌策略同上。奖励依次取当前首项，进入选牌就拿第一张，只剩离开就离开。普通商店由示例策略明确选择 proceed，不进店购买。外部程序可以全部改选。
- 用自己的程序时沿用第一节的导入、home 和 package。每个回调返回当次选项下标。下面例子在开局和普通事件选末项，挑最右的路线。奖励页只选择金币和离开，**会放弃其余奖励**。

```python
def decide(kind, options):
    if kind == "event":
        return len(options) - 1
    if kind == "travel":
        return max(range(len(options)), key=lambda i: options[i]["col"])
    if kind == "reward":
        return next(i for i, item in enumerate(options) if item["action"] in ("gold", "leave"))
    return example(kind, options)

report = preflight(Library(home / ".local/share/spireagent/retained"), Path(package), uuid4(),
                   home / "Library/Caches/SpireAgent/windows", test_load=True, combat="rooms",
                   seed="SPIREOPEN7", rooms=2, decide=decide)
```

| 回调 kind | 当前可选内容与确认 |
|---|---|
| event | 开局和普通事件共用。event_id 表示事件。dialogue 推进一行，choose 选择当前页选项，proceed 退出已完成的事件。后两者有 page、slot、key、text、relic。即使只有一个选项，也等回调决定。 |
| chest | open 只打开当前宝箱。等单件遗物和跳过按钮均可用后，才同时给出 take 与 skip。取走后另问 proceed。跳过会由原生按钮直接回到地图。 |
| shop | 店外同时提供 open 和 proceed。前者查看货架，后者直接回地图。店内提供本次可尝试的 buy 和 back。back 关店后再次询问 open 或 proceed。 |
| event_grid | 独立的单选牌格，每项给出 slot、card、level。只有该实例加入牌组且其他牌保持原顺序，才确认取得。 |
| upgrade、travel、combat | 选升级牌、地图点、出牌或结束。地图选项另有地图类型 type，按进入的实际房间判断是否能继续。每场重新绑定战斗实例，手牌、目标和候选逐手重取。 |
| reward | 与 event、event_grid、card_reward 一样，position 包括血量 hp、遗物 relics、金币 gold、药水槽 potions 和牌组 deck。action 为 gold、potion、cards 或 leave。药水满时不提供再拿一瓶。每次按当前 slot 区分同类奖励。leave 按原生按钮放弃剩余奖励，remaining 给出仍在列表里的奖励数。战斗奖励回地图，事件奖励返回原事件，领完最后一组事件奖励可能自动返回。 |
| card_reward | 只有打开 cards 后才列出牌。take 有 slot、card、level。alternative 给出原按钮显示的 label。核原生领取或跳过信号、奖励状态与相应资源变化。跳过后仍可能再次看见该奖励，程序应明确选择下一步。 |

单人宝箱用原生按钮。示例拿取，若要跳过可将下例作为 decide。两条路径回到地图后都还要选择目的地，直到真正离房才核定结果。

```python
def decide(kind, options):
    if kind == "chest":
        return next((i for i, m in enumerate(options) if m["action"] == "skip"), 0)
    return example(kind, options)
```

查 observation.rooms.chests、treasure_turns 和逐手记录。chest_opened 绑定原房间和可见遗物，queued 核入队的目标、轮次和动作编号。拿取要有同一票、分配、实际新增和 chest_taken。跳过在离房前只有投票证据。chest_map 只确认回到地图。下一次 travel 后，chest_exit 依据原生离房回调确认之前的拿取或跳过，arrived 才确认这次移动。列表未清空、背包不符或中途退出都不能代填结果。空箱、多件、额外选牌或额外奖励未覆盖。

普通商店的店外 position 与奖励页一样列出资源。进入后 position.resources 是当前资源，position.stock 是所有在售项，包含买不起的、药水装不下的和暂不支持执行的删牌服务 removal。每项列出原生 slot、种类 kind、模型 id、牌的等级 level、当前价格 cost。买牌 card、药水 potion 或遗物 relic 时，从 buy 的 offer 找本次商品。每次购买后重新取价与库存。下例每次到店会进店一次，尝试购买一张买得起的牌，没有则空手返回。它也会实际花费本局金币。

```python
visited = set()
bought = set()

def decide(kind, options):
    if kind != "shop":
        return example(kind, options)
    room = options[0]["room"]
    if options[0]["action"] == "open" and room not in visited:
        visited.add(room)
        return 0
    for i, move in enumerate(options):
        if room not in bought and move["action"] == "buy" and move["offer"]["kind"] == "card":
            bought.add(room)
            return i
    return example(kind, options)  # 店内 back，店外 proceed
```

0.10.2 分别核对透明的商人点击区和其下实际显示的 MerchantVisual。0.10.0、0.10.1 会在此等待超时。自 0.10.1 起在原有超时的 boundary.detail 中报告商店最后所等的条件。无选择时先检查当前界面、两个按钮的可用性、树内可见性和透明度。查 observation.rooms.shops 和逐手记录。shop_opened、shop_closed 分别确认进入货架、回到店外。shop_bought 等待同一货位的原生成交、准确扣款与商品实例入袋。shop_map 只确认地图可用。下一次 travel 选中目的地后，原生进入新房、房间实例已替换且坐标一致才给上次 proceed 记 shop_exit，另用 arrived 确认移动。额外选择、改变商品或价格的效果、未到账与中断都可能使结果无法确认。停止后不要重发购买，即使只有提交记录也可能已经扣款。

事件按 `event_start` 绑定。每次 offer 和 reply 后的 event 表示实际提交。dialogue 等 dialogue_advanced。choose 可能打开升级、事件奖励或独立牌格。分别看 upgraded、rewarded 与 event_rewards_closed、grid_added。还要等原生选项 WasChosen、同一模型变更页面和开局遗物入袋，才能记 event_resolved。原生异常也能显示继续按钮，单看按钮不能判成功。proceed 另等 event_left 和地图。子选择已确认而父选项未确认时，保留两者各自的状态。

用 `--require rooms` 离线验目标。查 observation.rooms 的 seed、limit、arrivals、battles、events、rewards、replies 和逐手 observation.actions。仅 complete 为真且 outcome 为 map 才到指定地图。战斗确认死亡保留 lost，未到目标，命令返回失败。其他中断保留 unknown。核 observer.replies、shared_unchanged 和 restoration_verified。

- 支持标准事件布局、一次初始牌组单张升级、完整显示的单选入组牌格及金币、药水、普通选牌奖励。未覆盖特殊商店、休息、特殊事件布局、事件内战斗或死亡、连锁奖励、改写领取结果的效果、药水使用和嵌套战斗选牌。遇到无法核准的操作会停止，不代选。可见替代按钮仅验证跳过且牌组不变的情形。没有重掷和多选确认。
- 进入开局后若连续 25 秒没有新进度，测试包记录 boundary 并请求退出。回调应及时返回，报错时查 observer.decision_error。启动器操作局等待上限为 120 秒加每场 120 秒，阻塞的外部回调不能由这一上限打断。查看 boundary、最后的 offer、choice、动作和场景。保留未知结果，不重发。

## 单独使用只读观察器

0.2.0 仅离线验证。0.1.0 在空白档启用 Mod 后观察到加载，未进入实际场景。上面的两种控制测试独立构建，不能把结果借给被动观察器。

## 离线构建

在仓库根用候选 Python 和 .NET 9 SDK 执行 `.venv/bin/python -m client.build`。可追加 `--library DIR`。先核 `mac-115-5b7e59a8` 的既有隔离副本和固定保存件摘要，再只读引用 arm64 的游戏和 GodotSharp。最后一行是包目录，保留该路径作为选定版本。目录名为收据摘要，内含 `receipt.json` 和 `SpireObserver/`。源码检出和去掉 Git 元数据的同源目录按相同输入构建。SDK 不将所在分支的提交号写入控制包，另存实际源码提交号和包目录摘要。已有同名包被改动会失败，保留异常包调查。不要将 bin、obj、测试替身或收据交给加载器。

## 验证放入和移出

把构建输出末行记作 package。执行 `.venv/bin/python -m client.window "$package" "$(uuidgen)"`，只在全新克隆操作，报告在输出的 work 目录下。0 表示各次严格签名检查均通过，1 表示核验失败，2 表示参数或路径错误。保留失败收据。

- source 与 clone 分别核原副本和新克隆。with_observer 核增加两文件后的包。关注每个阶段的实际返回值。
- 检查完只移出本次新增且未变的目录，保存在 removed。若有额外内容或文件被改，停止，保留现场。restoration_verified 要求移出后所有游戏文件、执行位和严格签名复核通过。该项成功不能抵消此前的失败。
- 命令不启动应用、不写个人档。游戏支持的本地目录在可执行文件旁，另有已安装的工坊项目。可查[社区 Mod 指南](https://github.com/Alchyr/ModTemplate-StS2/wiki/Modding-Basics)和[苹果的应用签名说明](https://developer.apple.com/library/archive/technotes/tn2206/_index.html)。

## 只验证实际加载

在已授权的隔离环境中，确认游戏无人使用。只对自己从可信源码构建的观察器执行。内容摘要能帮助核对选中的包，不能证明代码可信。

```sh
.venv/bin/python -m client.window "$package" "$(uuidgen)" --test-load
```

同一命令先核原件与新克隆，再放入两件。保留 with_observer 的严格检查结果。由 macOS 正常打开全新克隆两次，使用同一个本次独有的 HOME、空白档和离线参数。第一次由游戏生成设置，只在 schema 8 且 mod_settings 为 null 时备份到 before.save 并设置 mods_enabled。其余确认不动。第二次按会话、进程、版本和已加载模块核包。两次各指定 480 帧退出，超时只对本次已定位的进程请求停止。最后对照日常档和退回结果。正常加载与签名结果分别读，检查 observation、shared_unchanged、restoration_verified 和各次签名返回码。进程消失不能证明正常退出。

结果在 work 下。若失败先查 report.json 和对应 stdout、stderr。未定位进程、进程未退出、系统阻止、弹窗或出现未知文件时，保留现场，确认实际进程和本次安装状态，禁止盲目重试或绕过系统保护。离线放入实验和本命令都不会处理日常安装。日常档比对只覆盖目录与文件内容。

## 后续场景需要另行验证

加载后可进入单人局，宝箱房先停留，再打开有物品的宝箱。待遗物显示并启用，选择取走或跳过，换到下一个房间。以游戏正常退出结束观察。原生不支持进程内卸载。退出后只移出该次核过的两件并恢复新增目录前状态，复核原副本文件与签名。遇到未预期内容或原文件变化立即停，保留现场。档案、日志和日常安装不参与卸载。

## 读回

```sh
.venv/bin/python -m client.verify "$package" "$stdout" --pid "$pid" --session "$session" --require turn
```

- `load` 要求该进程、会话、唯一已加载 Mod 和本地包对应。初始化器等游戏报告加载完毕，核游戏、GodotSharp 和自身的已载模块 ID 与文件相符，报告文件摘要、客户端可执行文件摘要、清单、版本及游戏报告的复制存档标志。只证这些件，整包与隔离依赖独立检查。
- `scene` 还要求原生单人服务、唯一座位和本地身份相符，出现一个顶层可见节点。`controller=unknown` 表示无法判定实际操作者。只记场景变化到标准输出，不截获输入，不录制示范，不控制。
- `treasure` 还要求同局同一宝箱房相邻变化样本从无可见物品变为有。记录物品索引、类型、按钮启用状态。按节点与透明度判断，不能证明实际像素、可点击、选择、跳过、接受或入袋。每 100 毫秒最多采一次，可能漏过短状态。

- `turn` 仅支持观察器 0.2.0，要求至少一个完整的取走或跳过回合。无需先采到空箱。原 0.1.0 的加载、场景和宝箱出现仍用对应旧包按原条件检查。

### 读一手宝箱

`treasure_turns` 每项用 scene 序号指向同局同房间首次匹配的样本。仅对非自定义标准单人局，在可见且启用的唯一持有者索引为 0、模型对象与同步器唯一选项相同、尚未投票时建立观察。后续通过事件读回，地图或遮挡不等于离房。未匹配、动作过快或没有进入支持的情形时可能是空列表。观察器只引入 [TreasureOffer](../native115/TreasureOffer.cs)，发放由游戏完成。

- `events` 保存各阶段的日志序号。vote 来自同步器的 VotesChanged，可能只是预测。awarded 只在 RelicsAwarded 匹配该玩家、本轮及该物品时记录。added 要求其后玩家 RelicObtained 回调里的新对象归属、原型、同步器关闭和背包末尾唯一新增都通过 WasAdded。它证明当时新增，不能保证此后持有。
- `outcome=obtained` 要求 take、award、added 和 RoomExited 的 exit 齐全。单人跳过没有分配回调。`outcome=skipped` 要求 skip 后离房，原选项仍在原列表、同步器已清空、无分配且背包与之前一致，标为 skip_exit。
- `outcome=unknown` 表示证据不全，包括失去原选项关联（lost）、只见分配、未见离房。布尔值 false 表示没有观察到对应事实。只见 skip 后普通 exit 也不能认定跳过。若有多手，逐项核对，不能从一手成功推断其余结果。

退出码 0 表示指定证据存在，1 表示本次加载已核但缺指定观察，2 表示回执、包或输入错误。中断日志仅能说明收到的片段，不能证明完整对局或正常退出。没有加载回执先查签名、授权、版本和客户端错误，禁止根据旧日志或静默推断成功。


## 0.115 首战第一手的模型输入迁移试验

沿用首回合的隔离、签名风险和恢复要求。仅构建时执行下面一条命令。需本地保留的 source/decisions-111 与 once6-1202。构建器按 [projector.py](projector.py) 的固定摘要提取纯 P1v3 投影、动作展开、写入器及模型词表。不会加载研究宿主或权重。缺件、版本或词表不符时停止，不从其他版本替换。

```sh
package=$(.venv/bin/python -m client.build --combat --policy | tail -1)
```

0.11.0 测试包只用 `preflight(..., test_load=True, combat=True, decide=decide)`，仍会启动两次。默认开局 SPIREOPEN7、Pomander、首条路线。首个 combat 回调的 `options[0]["position"]["p1v3"]` 用 `base64.b64decode(value, validate=True)` 解成原始帧。用对应词表和模型读帧，返回这次 options 的零基下标。每项按当前手牌、可选目标逐件绑定，最后一项为 end。程序核原生实例、投影目录和当次回调顺序。其他决定沿用普通回调，不再附帧。使用默认 example 只测试传输，不会运行模型。

范围限定为单人 Defect 起始牌组、无药水和宠物、可见敌人血量及每个敌人一个已展示的攻击意图。仅首手产生一帧。按公开内容排序后才给抽牌堆分配引用，目标预览由本版原生数值副本计算。词表标识复用不保证跨版本卡牌效果一致。查首个 combat offer、reply、submit、queued 和 played 或 next_turn，分别核对模型输入、选择和真实后果。超出范围、可见性不符或无后继不能算成功。查 stopped 或等待日志，保留原记录，不重发。

离线验证用 `.venv/bin/python -m tests.transfer.check`，可加 `--library DIR`。它在临时目录编译同一个投影器，合成两张同名打击、一个防御和两只同名敌人，经 C# 写帧、Python 解码和模型输入准备核六个选项。敌人表可能按公开键重排，要按 enemy 加当前位置列表下标所对应的公开键核目标。测试还要求拒绝换牌、换目标、换成结束三种错配。此命令不加载模型权重或启动游戏，不能证明实机画面和选择结果。
