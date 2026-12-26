using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.TreasureRelicPicking;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace Spire.Native115;

// Read on the game thread, with the active run and its synchronizer.
// This observes the underlying selection. A client must also check UI readiness.
public sealed class TreasureOffer
{
    private readonly RunState run;
    private readonly TreasureRoom room;
    private readonly TreasureRoomRelicSynchronizer sync;
    private readonly IReadOnlyList<RelicModel> session;
    private readonly RelicModel[] before;

    public Player Player { get; }
    public RelicModel Relic { get; }

    public TreasureOffer(RunState run, TreasureRoomRelicSynchronizer sync)
    {
        if (run.GameMode != GameMode.Standard || run.IsCustomGame ||
            run.CurrentRoom is not TreasureRoom room || run.Players.Count != 1 ||
            sync.CurrentRelics is not { Count: 1 } session)
            throw new InvalidOperationException("Expected a standard solo treasure choice");

        this.run = run;
        this.room = room;
        this.sync = sync;
        this.session = session;
        Player = run.Players.Single();
        Relic = session.Single();
        before = Player.Relics.ToArray();
        RequireCurrent();
    }

    private bool SameRoom => run.CurrentRoom == room && Player.RunState == run &&
                             run.Players.Count == 1 && run.Players[0] == Player;

    public void RequireCurrent()
    {
        if (!SameRoom || sync.CurrentRelics != session || session.Count != 1 ||
            session[0] != Relic || sync.GetPlayerVote(Player).voteReceived ||
            !before.SequenceEqual(Player.Relics))
            throw new InvalidOperationException("Treasure choice changed or already submitted");
    }

    // Called on RelicsAwarded, before the synchronizer closes this round.
    public bool MatchesAward(List<RelicPickingResult> results, bool finished) =>
        SameRoom && sync.CurrentRelics == session && finished && results.Count == 1 &&
        results[0].type == RelicPickingResultType.OnlyOnePlayerVoted &&
        results[0].player == Player && results[0].relic == Relic && results[0].relicIndex == 0;

    // Check after the award and Obtain. A matching award alone is insufficient.
    public bool WasAdded(RelicModel obtained) =>
        SameRoom && sync.CurrentRelics is null && obtained.IsMutable &&
        obtained.CanonicalInstance == Relic && obtained.Owner == Player &&
        !before.Contains(obtained) && Player.Relics.SequenceEqual(before.Append(obtained));
}
