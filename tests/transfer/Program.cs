// Synthetic combat input only. No game initialization or native actions.
using Sts2Headless;
using SpireObserver;

var enemies = new[] { "enemy0", "enemy1" };
var intents = enemies.Select(key => new NativeCapturedIntent(key, "Attack", "7",
    7, 1, 1, true, "Attack", "Deal 7 damage.")).ToArray();
NativeTypedCard Attack(string key, bool upgraded)
{
    int damage = upgraded ? 9 : 6;
    return new NativeTypedCard {
        Ref = key, Id = "STRIKE_DEFECT", Name = "STRIKE_DEFECT", IsUpgraded = upgraded,
        HasCost = true, Cost = 1, CanPlay = true, DamageKnown = true, Damage = damage,
        ValidTargets = enemies, Previews = enemies.Select(enemy =>
            new NativeTargetPreview(enemy, true, damage, false, default)).ToArray()
    };
}
var source = new NativeTypedState {
    Decision = "combat_play", RoomType = "Monster", Act = 1, TotalFloor = 2, Ascension = 0,
    Player = new NativeTypedPlayer {
        Ref = "player", CharacterId = "DEFECT", Hp = 70, MaxHp = 75, MaxPotions = 3, Gold = 99
    },
    Hand = [
        Attack("hand0", false), Attack("hand1", true),
        new NativeTypedCard {
            Ref = "hand2", Id = "DEFEND_DEFECT", Name = "DEFEND_DEFECT", HasCost = true,
            Cost = 1, CanPlay = true, BlockKnown = true, Block = 5
        }
    ],
    Enemies = intents.Select(intent => new NativeTypedEnemy {
        Ref = intent.EnemyRef, Id = "FUZZY_WURM_CRAWLER", Hp = 56, MaxHp = 56, Intent = intent
    }).ToArray(),
    Intents = intents, Round = 1, Markov = new NativeMarkovFacts { TurnNumber = 1 },
    Energy = 3, IsPlayPhase = true, EmitCardMarkovFacts = true
};
(string? Card, string? Target)[] bindings = [
    ("hand0", "enemy0"), ("hand0", "enemy1"), ("hand1", "enemy0"), ("hand1", "enemy1"),
    ("hand2", null), (null, null)
];
File.WriteAllBytes("row", Transfer.Encode(source, bindings));
foreach (var index in new[] { 1, 2, 5 })
{
    var wrong = bindings.ToArray();
    (wrong[0], wrong[index]) = (wrong[index], wrong[0]);
    try { Transfer.Encode(source, wrong); }
    catch (InvalidOperationException e) when (e.Message == "unbound projected action") { continue; }
    throw new InvalidOperationException("accepted a different live binding");
}
