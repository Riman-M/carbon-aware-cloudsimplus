package org.carbonaware.hostsim;

import org.carbonaware.core.SpecPower;
import org.carbonaware.replay.Fleet;
import org.carbonaware.replay.Piece;
import org.carbonaware.replay.ReplayMeter;
import org.carbonaware.trace.CarbonTrace;

import java.util.*;

/**
 * Host simulator for Paper C, RQ4: places pieces on hosts and, if asked,
 * consolidates each region once an hour.
 *
 * <p>Placement copies CloudSim Plus's best-fit policy: among the hosts of the
 * piece's region with room for its cores and memory, the one with the fewest
 * free cores, the first in host order on a tie. Fleet size comes from
 * {@link Fleet}. At one second, moves that finish are handled first, then
 * arrivals in input order, then departures, then the hourly consolidation.
 * Arrivals come before departures because CloudSim releases a leaving VM's
 * room about 0.1 s after its planned end, so a VM arriving in the same second
 * cannot use it. With consolidation off this reproduces the CloudSim replay
 * (design note, 9 Dec 2026).
 *
 * <p>Consolidation, at every hour boundary inside the window, in each region:
 * a host is lightly loaded when its allocated cores and its allocated memory
 * are both below the threshold. Lightly loaded hosts that hold at least one
 * VM and have no move in or out are taken least allocated cores first. Their
 * VMs, largest first, are placed on the best-fit host among hosts that are not
 * lightly loaded, have room, are not the source and have no move out; all of a
 * host's VMs move or none. Hosts that receive VMs are not sources in that
 * round. A move reserves room on the target at once and lasts
 * 8 k m / bandwidth (m memory in GB, k the class traffic factor); the VM runs
 * on the source until the move ends. A VM that ends during its move frees both
 * hosts and is still charged the move.
 *
 * <p>Move energy follows Liu et al. (2013), E = 0.512 V + 20.165 J with V in
 * MB of traffic, network energy 0 (same building), charged at the region's
 * carbon intensity in the hour the move starts, PUE 1.
 */
public final class HostSim {

    /** Liu et al. (2013), Eq. 17. */
    public static final double LIU_A_J_PER_MB = 0.512;
    public static final double LIU_B_J = 20.165;

    /** Consolidation settings; null in {@link #run} means consolidation off. */
    public record Consolidation(double threshold, double k, double bandwidthGbps) {
        public Consolidation {
            if (!(threshold > 0 && threshold < 1)) throw new IllegalArgumentException("threshold must be in (0, 1)");
            if (!(k > 0)) throw new IllegalArgumentException("traffic factor k must be positive");
            if (!(bandwidthGbps > 0)) throw new IllegalArgumentException("bandwidth must be positive");
        }

        public double durationS(final long ramMb) {
            return 8.0 * k * (ramMb / 1024.0) / bandwidthGbps;
        }

        public double energyKwh(final long ramMb) {
            return (LIU_A_J_PER_MB * k * ramMb + LIU_B_J) / 3.6e6;
        }
    }

    /** One consolidation move. */
    public record Move(long pieceId, String region, int source, int target, double startS, double endS,
                       double carbonG, boolean cutShort) { }

    /** One host chosen as a consolidation source, for the payback measure. */
    public record Emptying(String region, int host, double roundS, int moves, double costG, double emptiedS,
                           double reusedS, boolean emptied) { }

    public record Result(Map<String, Integer> hostsPerRegion, int placed, int skipped,
                         ReplayMeter.Result meter, List<ReplayMeter.Stay> stays,
                         List<Move> moves, List<Emptying> emptyings, long peakActiveHosts) {

        public double moveCarbonG() {
            return moves.stream().mapToDouble(Move::carbonG).sum();
        }
    }

    /** Pieces shorter than this draw no measurable energy and are not placed, as in the CloudSim replay. */
    public static final double MIN_PIECE_S = 1.0;

    private static final int EV_MOVE_END = 0, EV_ARRIVE = 1, EV_DEPART = 2, EV_ROUND = 3;

    private HostSim() { }

    /** Mutable state of one host. */
    private static final class HostState {
        final int index;
        int freePes = Fleet.HOST_PES;
        long freeRam = Fleet.HOST_RAM_MB;
        final LinkedHashSet<Integer> running = new LinkedHashSet<>();   // piece indexes, arrival order
        int movesIn, movesOut;
        double openSince = Double.NaN;                                  // emptied by consolidation, waiting for reuse
        int emptyingIndex = -1;

        HostState(final int index) { this.index = index; }

        int allocPes() { return Fleet.HOST_PES - freePes; }

        long allocRam() { return Fleet.HOST_RAM_MB - freeRam; }

        boolean fits(final Piece p) { return freePes >= p.pes() && freeRam >= p.ramMb(); }

        void take(final Piece p) {
            freePes -= p.pes();
            freeRam -= p.ramMb();
            if (freePes < 0 || freeRam < 0) throw new IllegalStateException("host " + index + " over capacity");
        }

        void give(final Piece p) {
            freePes += p.pes();
            freeRam += p.ramMb();
            if (freePes > Fleet.HOST_PES || freeRam > Fleet.HOST_RAM_MB) {
                throw new IllegalStateException("host " + index + " freed more than it holds");
            }
        }
    }

    /** Where a piece is: host, open stay, and move in progress. */
    private static final class PieceState {
        int host = -1;
        double staySince;
        int moveTarget = -1;
        int moveIndex = -1;
        boolean gone;
    }

    public static Result run(final List<Piece> all, final List<String> regions, final CarbonTrace ci,
                             final double windowS, final Consolidation cons) {
        if (!"specpower-xr8620t".equals(SpecPower.modelName())) {
            throw new IllegalStateException("the host simulator uses the measured SPECpower curve; unset -Dpower.model");
        }
        final List<Piece> pieces = new ArrayList<>(all.size());
        int skipped = 0;
        for (final Piece p : all) {
            if (!regions.contains(p.region())) throw new IllegalArgumentException("unknown region " + p.region());
            if (p.durationS() < MIN_PIECE_S) skipped++;
            else pieces.add(p);
        }

        final Map<String, List<HostState>> hostsOf = new LinkedHashMap<>();
        final Map<String, Integer> hostsPerRegion = new LinkedHashMap<>();
        for (final String r : regions) {
            final int n = Fleet.hostsFor(pieces, r);
            final List<HostState> hs = new ArrayList<>(n);
            for (int i = 0; i < n; i++) hs.add(new HostState(i));
            hostsOf.put(r, hs);
            hostsPerRegion.put(r, n);
        }

        // Events: {time, kind, index, seq}; index is a piece index, a move index or -1.
        final PriorityQueue<double[]> q = new PriorityQueue<>(
            Comparator.<double[]>comparingDouble(e -> e[0]).thenComparingDouble(e -> e[1]).thenComparingDouble(e -> e[3]));
        final long[] seq = {0};
        for (int i = 0; i < pieces.size(); i++) {
            q.add(new double[] {pieces.get(i).startS(), EV_ARRIVE, i, seq[0]++});
            q.add(new double[] {pieces.get(i).endS(), EV_DEPART, i, seq[0]++});
        }
        if (cons != null) {
            for (double t = 3600.0; t < windowS; t += 3600.0) q.add(new double[] {t, EV_ROUND, -1, seq[0]++});
        }

        final PieceState[] ps = new PieceState[pieces.size()];
        for (int i = 0; i < ps.length; i++) ps[i] = new PieceState();
        final List<ReplayMeter.Stay> stays = new ArrayList<>(pieces.size() + 1024);
        final List<Move> moves = new ArrayList<>();
        final List<Integer> movePiece = new ArrayList<>();                     // move index to piece index
        final List<Emptying> emptyings = new ArrayList<>();
        final int[] placed = {0};
        long active = 0, peakActive = 0;

        while (!q.isEmpty()) {
            final double[] e = q.poll();
            final double t = e[0];
            final int kind = (int) e[1];
            final int idx = (int) e[2];
            if (kind == EV_ARRIVE) {
                final Piece p = pieces.get(idx);
                final List<HostState> hs = hostsOf.get(p.region());
                HostState best = null;
                for (final HostState h : hs) {
                    if (h.fits(p) && (best == null || h.freePes < best.freePes)) best = h;
                }
                if (best == null) {
                    throw new IllegalStateException("piece " + p.id() + " finds no host with room in " + p.region()
                        + " at " + t + " s; the fleet is too small");
                }
                if (best.running.isEmpty()) {
                    active++;
                    reuse(best, t, emptyings);
                } else if (best.emptyingIndex >= 0) {
                    // A new VM lands on a host whose VMs are moving out: it will not be emptied.
                    best.emptyingIndex = -1;
                }
                best.take(p);
                best.running.add(idx);
                ps[idx].host = best.index;
                ps[idx].staySince = t;
                placed[0]++;
                peakActive = Math.max(peakActive, active);
            } else if (kind == EV_DEPART) {
                final PieceState s = ps[idx];
                final Piece p = pieces.get(idx);
                final List<HostState> hs = hostsOf.get(p.region());
                final HostState h = hs.get(s.host);
                addStay(stays, p, h, s.staySince, t);
                h.running.remove(idx);
                h.give(p);
                if (s.moveTarget >= 0) {
                    // Ends during its move: free the reservation and mark the move cut short.
                    final HostState tg = hs.get(s.moveTarget);
                    tg.give(p);
                    tg.movesIn--;
                    h.movesOut--;
                    final Move m = moves.get(s.moveIndex);
                    moves.set(s.moveIndex, new Move(m.pieceId(), m.region(), m.source(), m.target(), m.startS(),
                        t, m.carbonG(), true));
                    s.moveTarget = -1;
                    s.moveIndex = -1;
                }
                s.gone = true;
                if (h.running.isEmpty()) {
                    active--;
                    emptied(h, t, emptyings);
                }
            } else if (kind == EV_MOVE_END) {
                final Move m = moves.get(idx);
                final int pi = movePiece.get(idx);
                final PieceState s = ps[pi];
                if (s.gone || s.moveIndex != idx) continue;                     // ended during its move
                final Piece p = pieces.get(pi);
                final List<HostState> hs = hostsOf.get(p.region());
                final HostState src = hs.get(s.host);
                final HostState tg = hs.get(s.moveTarget);
                addStay(stays, p, src, s.staySince, t);
                src.running.remove(pi);
                src.give(p);
                src.movesOut--;
                tg.movesIn--;
                if (tg.running.isEmpty()) {
                    // The target's own VMs all left during the move; the moved VM switches it on again.
                    active++;
                    peakActive = Math.max(peakActive, active);
                    reuse(tg, t, emptyings);
                }
                tg.running.add(pi);                                             // room already reserved
                s.host = tg.index;
                s.staySince = t;
                s.moveTarget = -1;
                s.moveIndex = -1;
                if (src.running.isEmpty()) {
                    active--;
                    emptied(src, t, emptyings);
                }
            } else {
                for (final String r : regions) {
                    consolidate(r, hostsOf.get(r), pieces, ps, cons, t, ci, moves, movePiece, emptyings, q, seq);
                }
            }
        }

        for (final var hs : hostsOf.values()) {
            for (final HostState h : hs) {
                if (!h.running.isEmpty() || h.freePes != Fleet.HOST_PES || h.freeRam != Fleet.HOST_RAM_MB
                    || h.movesIn != 0 || h.movesOut != 0) {
                    throw new IllegalStateException("host " + h.index + " is not empty at the end");
                }
            }
        }
        // Close the payback records of hosts never reused.
        for (int i = 0; i < emptyings.size(); i++) {
            final Emptying em = emptyings.get(i);
            if (em.emptied() && Double.isNaN(em.reusedS())) {
                emptyings.set(i, new Emptying(em.region(), em.host(), em.roundS(), em.moves(), em.costG(),
                    em.emptiedS(), Double.POSITIVE_INFINITY, true));
            }
        }

        final ReplayMeter.Result meter = ReplayMeter.measureStays(stays, Fleet.HOST_PES, Fleet.HOST_RAM_MB, ci, windowS);
        return new Result(hostsPerRegion, placed[0], skipped, meter, stays, moves, emptyings, peakActive);
    }

    private static void addStay(final List<ReplayMeter.Stay> stays, final Piece p, final HostState h,
                                final double t0, final double t1) {
        if (t1 > t0) stays.add(new ReplayMeter.Stay(p, p.region() + "#" + h.index, t0, t1));
    }

    /** A consolidation source just lost its last VM: start its empty period. */
    private static void emptied(final HostState h, final double t, final List<Emptying> emptyings) {
        if (h.emptyingIndex < 0) return;
        final Emptying em = emptyings.get(h.emptyingIndex);
        emptyings.set(h.emptyingIndex, new Emptying(em.region(), em.host(), em.roundS(), em.moves(), em.costG(),
            t, Double.NaN, true));
        h.openSince = t;
    }

    /** A host gets its first VM again: close its empty period, if it had one from consolidation. */
    private static void reuse(final HostState h, final double t, final List<Emptying> emptyings) {
        if (h.emptyingIndex < 0) return;
        final Emptying em = emptyings.get(h.emptyingIndex);
        if (em.emptied()) {
            emptyings.set(h.emptyingIndex, new Emptying(em.region(), em.host(), em.roundS(), em.moves(), em.costG(),
                em.emptiedS(), t, true));
        }
        h.emptyingIndex = -1;
        h.openSince = Double.NaN;
    }

    private static boolean light(final HostState h, final double thr) {
        return h.allocPes() < thr * Fleet.HOST_PES && h.allocRam() < thr * Fleet.HOST_RAM_MB;
    }

    private static void consolidate(final String region, final List<HostState> hs, final List<Piece> pieces,
                                    final PieceState[] ps, final Consolidation cons, final double t,
                                    final CarbonTrace ci, final List<Move> moves, final List<Integer> movePiece,
                                    final List<Emptying> emptyings,
                                    final PriorityQueue<double[]> q, final long[] seq) {
        final double thr = cons.threshold();
        final Set<Integer> notSource = new HashSet<>();
        final Set<Integer> notTarget = new HashSet<>();
        final int hour = (int) Math.floor(t / 3600.0);
        while (true) {
            HostState src = null;
            for (final HostState h : hs) {
                if (notSource.contains(h.index) || h.running.isEmpty() || h.movesIn > 0 || h.movesOut > 0
                    || !light(h, thr)) continue;
                if (src == null || h.allocPes() < src.allocPes()
                    || h.allocPes() == src.allocPes() && h.allocRam() < src.allocRam()) src = h;
            }
            if (src == null) return;
            notSource.add(src.index);
            notTarget.add(src.index);

            final List<Integer> vms = new ArrayList<>(src.running);
            vms.sort(Comparator.<Integer>comparingInt(i -> -pieces.get(i).pes())
                .thenComparingLong(i -> -pieces.get(i).ramMb()).thenComparingLong(i -> pieces.get(i).id()));
            final List<int[]> plan = new ArrayList<>();
            boolean ok = true;
            for (final int vi : vms) {
                final Piece p = pieces.get(vi);
                HostState best = null;
                for (final HostState h : hs) {
                    if (notTarget.contains(h.index) || h.movesOut > 0 || h.running.isEmpty() || light(h, thr)
                        || !h.fits(p)) continue;
                    if (best == null || h.freePes < best.freePes) best = h;
                }
                if (best == null) { ok = false; break; }
                best.take(p);                                                   // tentative reservation
                plan.add(new int[] {vi, best.index});
            }
            if (!ok) {
                for (final int[] a : plan) hs.get(a[1]).give(pieces.get(a[0]));
                continue;
            }
            // Commit: the room stays reserved on the targets.
            double cost = 0;
            for (final int[] a : plan) {
                final Piece p = pieces.get(a[0]);
                final HostState tg = hs.get(a[1]);
                notSource.add(tg.index);
                final double dur = cons.durationS(p.ramMb());
                final double g = cons.energyKwh(p.ramMb()) * ci.ciAt(region, hour);
                cost += g;
                final int mi = moves.size();
                moves.add(new Move(p.id(), region, src.index, tg.index, t, t + dur, g, false));
                movePiece.add(a[0]);
                ps[a[0]].moveTarget = tg.index;
                ps[a[0]].moveIndex = mi;
                tg.movesIn++;
                src.movesOut++;
                q.add(new double[] {t + dur, EV_MOVE_END, mi, seq[0]++});
            }
            src.emptyingIndex = emptyings.size();
            emptyings.add(new Emptying(region, src.index, t, plan.size(), cost, Double.NaN, Double.NaN, false));
        }
    }
}
