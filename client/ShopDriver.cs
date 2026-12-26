#if COMBAT
using Godot;
using MegaCrit.Sts2.Core.ControllerInput;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.ScreenContext;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace SpireObserver;

// Keep the storefront and inventory separate. Never open, close, or leave
// the shop on behalf of a purchase. Dispatch each request once.
internal sealed class ShopDriver(RunState run, MerchantRoom origin, Action<string, object> emit,
    Func<string, object[], ulong[], object?, int?> ask) : IDisposable
{
    private string? room;
    private string? waiting;
    private AbstractModel?[]? offered;
    private MerchantEntry? purchase;
    private PurchaseStatus? receipt;
    private AbstractModel? item;
    private int expectedGold;
    // Capture the last failed check in the existing timeout receipt. This
    // must not emit progress, reset the timer, or touch the native controls.
    public string WaitReason { get; private set; } = "shop: awaiting first tick";
    public bool MapOpened { get; private set; }

    public void RequireExit()
    {
        // Route has received RoomEntered and matched the new map coordinate.
        if (!MapOpened || run.CurrentRoom == null || run.CurrentRoom == origin)
            throw new InvalidOperationException("unconfirmed shop exit");
        emit("shop_exit", new { room });
    }

    private static string Button(MegaCrit.Sts2.Core.Nodes.GodotExtensions.NButton button) =>
        $"enabled={button.IsEnabled},tree={button.IsVisibleInTree()},alpha={button.Modulate.A},self={button.SelfModulate.A}";

    public void Tick(IScreenContext? top)
    {
        var player = run.Players.Single();
        if (run.CurrentRoom != origin) throw new InvalidOperationException("lost shop");
        WaitReason = $"shop: top={top?.GetType().Name}, waiting={waiting ?? "none"}";
        if (waiting == "proceed")
        {
            if (top is not NMapScreen { IsOpen: true, IsTravelEnabled: true } map ||
                !Observer.Visible(map)) return;
            MapOpened = true;
            emit("shop_map", new { room, after = RewardsDriver.Resources(player) });
            return;
        }
        if (NMerchantRoom.Instance is not NStandardMerchantRoom current)
        {
            WaitReason += $", room={NMerchantRoom.Instance?.GetType().Name}";
            return;
        }
        if (!current.IsNodeReady() || !Observer.Visible(current))
        {
            WaitReason += $", ready={current.IsNodeReady()}, visible={Observer.Visible(current)}";
            return;
        }
        room ??= current.GetInstanceId().ToString();
        if (current.GetInstanceId().ToString() != room)
            throw new InvalidOperationException("shop changed");
        var rug = current.Inventory;
        WaitReason += $", storefront={top == current}, inventory={top == rug}, open={rug.IsOpen}";
        if (top == current && !rug.IsOpen)
        {
            var merchant = current.MerchantButton;
            var leave = current.ProceedButton;
            // The 0.115 MerchantButton is a transparent hit area. SelfModulate
            // does not affect its child sprite, which NMerchantButton animates.
            var visual = merchant.GetNodeOrNull<CanvasItem>("MerchantVisual");
            if (!merchant.IsEnabled || !merchant.IsVisibleInTree() || merchant.Modulate.A <= 0 ||
                visual == null || !Observer.Visible(visual) || !leave.IsEnabled || !Observer.Visible(leave))
            {
                WaitReason += $", merchant({Button(merchant)}), sprite={visual != null && Observer.Visible(visual)}, proceed({Button(leave)})";
                return;
            }
            if (waiting == "back")
            {
                emit("shop_closed", new { room, after = RewardsDriver.Resources(player) });
                waiting = null;
                return;
            }
            if (waiting != null) return;
            object[] options = [new { action = "open", room }, new { action = "proceed", room }];
            if (ask("shop", options, [merchant.GetInstanceId(), visual.GetInstanceId(), leave.GetInstanceId()],
                    RewardsDriver.Resources(player)) is not int index) return;
            emit("shop", options[index]);
            waiting = index == 0 ? "open" : "proceed";
            if (index == 0) merchant.ForceClick();
            else leave.ForceClick();
            return;
        }
        if (top != rug || !rug.IsOpen || !Observer.Visible(rug) || waiting == "back") return;
        var back = rug.GetNode<NBackButton>("%BackButton");
        var y = rug.GetNode<Control>("%SlotsContainer").Position.Y;
        if (!back.IsEnabled || !Observer.Visible(back) || y < 79)
        {
            WaitReason += $", back({Button(back)}), slotsY={y}";
            return;
        }
        if (rug.Inventory?.Player != player || rug.Inventory.IsBlitzShop)
            throw new NotSupportedException("unsupported inventory");
        if (waiting == "open")
        {
            emit("shop_opened", new { room, after = RewardsDriver.Resources(player) });
            waiting = null;
            return;
        }
        if (purchase != null)
        {
            if (receipt == null)
            {
                WaitReason += $", awaiting purchase slot={purchase.Id}";
                return;
            }
            if (receipt != PurchaseStatus.Success || player.Gold != expectedGold ||
                !(item switch {
                    CardModel c => player.Deck.Cards.Any(card => ReferenceEquals(card, c)),
                    PotionModel p => player.PotionSlots.Any(potion => ReferenceEquals(potion, p)),
                    RelicModel r => player.Relics.Any(relic => ReferenceEquals(relic, r)),
                    _ => false
                })) throw new NotSupportedException("purchase failed or delivery unconfirmed");
            emit("shop_bought", new { room, slot = purchase.Id, after = RewardsDriver.Resources(player) });
            Dispose();
            purchase = null;
        }
        var slots = rug.GetAllSlots().Where(s => s.Entry is { IsStocked: true }).ToArray();
        var models = slots.Select(s => Model(s.Entry)).ToArray();
        offered ??= models;
        if (!offered.SequenceEqual(models, ReferenceEqualityComparer.Instance))
            throw new InvalidOperationException("shop items changed");
        var stock = new List<object>();
        var buys = new List<NMerchantSlot>();
        var moves = new List<object>();
        foreach (var slot in slots)
        {
            var entry = slot.Entry;
            if (entry.Player != player || entry.Id == null || !rug.Inventory.AllEntries.Contains(entry))
                throw new InvalidOperationException("unbound shop slot");
            if (!Observer.Visible(slot))
            {
                WaitReason += $", hidden slot={entry.Id}";
                return;
            }
            var model = Model(entry);
            var kind = entry switch {
                MerchantCardEntry => "card", MerchantPotionEntry => "potion",
                MerchantRelicEntry => "relic", MerchantCardRemovalEntry => "removal",
                _ => throw new NotSupportedException("unsupported shop slot")
            };
            var offer = new { slot = entry.Id, kind, id = model?.Id.ToString(),
                level = (model as CardModel)?.CurrentUpgradeLevel, cost = entry.Cost };
            stock.Add(offer);
            if (model == null || !entry.EnoughGold || (model is PotionModel && !player.HasOpenPotionSlots))
                continue;
            moves.Add(new { action = "buy", room, offer });
            buys.Add(slot);
        }
        moves.Add(new { action = "back", room });
        var nodes = slots.Select(s => s.GetInstanceId()).Append(back.GetInstanceId()).ToArray();
        if (ask("shop", moves.ToArray(), nodes, new { resources = RewardsDriver.Resources(player), stock })
            is not int selected) return;
        offered = null;
        emit("shop", moves[selected]);
        if (selected == buys.Count)
        {
            waiting = "back";
            back.ForceClick();
            return;
        }
        var target = buys[selected];
        purchase = target.Entry;
        item = Model(purchase);
        expectedGold = player.Gold - purchase.Cost;
        receipt = null;
        purchase.PurchaseCompleted += Completed;
        purchase.PurchaseFailed += Failed;
        using var select = new InputEventAction { Action = MegaInput.select, Pressed = true };
        target._GuiInput(select);
    }

    private static AbstractModel? Model(MerchantEntry entry) => entry switch {
        MerchantCardEntry c => c.CreationResult!.Card,
        MerchantRelicEntry r => r.Model,
        MerchantPotionEntry p => p.Model,
        _ => null
    };

    private void Completed(PurchaseStatus status, MerchantEntry entry) =>
        receipt = entry == purchase ? status : throw new InvalidOperationException("wrong purchase");

    private void Failed(PurchaseStatus status) => receipt = status;

    public void Dispose()
    {
        if (purchase == null) return;
        purchase.PurchaseCompleted -= Completed;
        purchase.PurchaseFailed -= Failed;
    }
}
#endif
