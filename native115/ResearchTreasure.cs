using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.TreasureRelicPicking;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.TestSupport;

namespace Spire.Native115;

// Sole driver for one active choice in an isolated test run with no UI award handler.
// The caller owns BeginRelicPicking. Do not attach to a running client.
public sealed class ResearchTreasure
{
    private readonly TreasureRoomRelicSynchronizer sync;
    private bool submitted;
    public TreasureOffer Offer { get; }

    public ResearchTreasure(RunState run, TreasureRoomRelicSynchronizer sync)
    {
        TestMode.AssertOn();
        if (LocalContext.NetId.HasValue || RunManager.Instance.IsInProgress)
            throw new InvalidOperationException("Expected an isolated test run");
        this.sync = sync;
        Offer = new TreasureOffer(run, sync);
    }

    // Standard solo has one round, index zero. Skip only resolves on room exit.
    public async Task<RelicModel?> Choose(bool take)
    {
        if (submitted)
            throw new InvalidOperationException("Do not retry a submitted treasure choice");
        Offer.RequireCurrent();
        submitted = true;
        int awards = 0, completed = 0;
        bool matched = false;
        void Observe(List<RelicPickingResult> results, bool finished)
        {
            awards++;
            matched = Offer.MatchesAward(results, finished);
        }

        sync.RelicsAwarded += Observe;
        try
        {
            var action = new PickRelicAction(Offer.Player, take ? 0 : null, 0) { TestSynchronizer = sync };
            action.OnEnqueued(_ => completed++, 1);
            await action.Execute();
            if (action.Exception is not null)
                throw action.Exception;
            if (completed != 1)
                throw new InvalidOperationException("Missing unique action completion");
            if (!take)
            {
                if (awards != 0 || sync.CurrentRelics is null)
                    throw new InvalidOperationException("Unexpected result before skip exit");
                sync.OnRoomExited();
                if (sync.CurrentRelics is not null || awards != 0)
                    throw new InvalidOperationException("Unconfirmed treasure skip");
                return null;
            }
            if (awards != 1 || !matched || sync.CurrentRelics is not null)
                throw new InvalidOperationException("Unconfirmed treasure award");

            // This is the part normally performed by the UI award handler.
            var obtained = await RelicCmd.Obtain(Offer.Relic.ToMutable(), Offer.Player);
            if (!Offer.WasAdded(obtained))
                throw new InvalidOperationException("Treasure award did not match inventory");
            return obtained;
        }
        finally
        {
            sync.RelicsAwarded -= Observe;
        }
    }
}
