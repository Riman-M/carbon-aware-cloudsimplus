package org.carbonaware.replay;

import org.carbonaware.core.SpecPower;
import org.carbonaware.trace.CarbonTrace;

import java.util.*;

/**
 * Host-level carbon of a replay, integrated exactly.
 *
 * <p>Each host's power is piecewise constant: it changes only when a piece
 * starts or ends there. Between two such times the host draws the SPECpower
 * value at its utilisation, the sum over its pieces of cores times average
 * CPU, divided by the host's hardware threads. The interval is split at every
 * hour boundary and each part is charged the carbon intensity of its own hour.
 * Piece times come from the replay files; which host a piece sits on comes
 * from CloudSim's placement.
 *
 * <p>Two bases, as in the offline model: attributed (full power of a host
 * holding at least one piece) and dynamic (power above active idle).
 *
 * <p>While integrating, every host is checked against its cores and memory on
 * this planned timeline. A host over either limit throws: the placement did not
 * keep to the planned times.
 *
 * <p>A piece that moves between hosts of its region is metered as several
 * stays, one per host, each from the time it arrived there to the time it left.
 */
public final class ReplayMeter {

    private static final double JOULES_PER_KWH = 3.6e6;

    public record Result(double attributedG, double dynamicG, double attributedKwh, double dynamicKwh,
                         double activeHostHours) { }

    /** A piece on one host from t0 to t1 (seconds). */
    public record Stay(Piece piece, String host, double t0, double t1) {
        public Stay {
            if (!(t1 >= t0)) throw new IllegalArgumentException("stay of piece " + piece.id() + " ends before it starts");
        }
    }

    private ReplayMeter() { }

    /**
     * @param pieces    pieces that ran
     * @param hostOf    piece id to a host key unique across regions
     * @param hostPes   hardware threads per host
     * @param hostRamMb memory per host
     * @param ci        carbon intensity by region and hour
     * @param windowS   end of the accounting window; time after it is not charged
     */
    public static Result measure(final List<Piece> pieces, final Map<Long, String> hostOf, final int hostPes,
                                 final long hostRamMb, final CarbonTrace ci, final double windowS) {
        final List<Stay> stays = new ArrayList<>(pieces.size());
        for (final Piece p : pieces) {
            final String h = hostOf.get(p.id());
            if (h == null) throw new IllegalStateException("piece " + p.id() + " has no host");
            stays.add(new Stay(p, h, p.startS(), p.endS()));
        }
        return measureStays(stays, hostPes, hostRamMb, ci, windowS);
    }

    /** As {@link #measure}, for pieces that may sit on more than one host. */
    public static Result measureStays(final List<Stay> stays, final int hostPes, final long hostRamMb,
                                      final CarbonTrace ci, final double windowS) {
        // Per host: event times with the change they bring.
        final Map<String, List<double[]>> events = new HashMap<>();
        final Map<String, String> regionOfHost = new HashMap<>();
        for (final Stay st : stays) {
            final Piece p = st.piece();
            final String h = st.host();
            final String prev = regionOfHost.putIfAbsent(h, p.region());
            if (prev != null && !prev.equals(p.region())) {
                throw new IllegalStateException("host " + h + " holds pieces of " + prev + " and " + p.region());
            }
            final List<double[]> ev = events.computeIfAbsent(h, k -> new ArrayList<>());
            // {time, kind (0 end, 1 start: ends first at equal times), core-utilisation, cores, memory}
            ev.add(new double[] {st.t0(), 1, p.pes() * p.util(), p.pes(), p.ramMb()});
            ev.add(new double[] {st.t1(), 0, -p.pes() * p.util(), -p.pes(), -p.ramMb()});
        }

        final double idleW = SpecPower.idleWatts();
        double attrJ = 0, dynJ = 0, attrG = 0, dynG = 0, activeS = 0;
        for (final var e : events.entrySet()) {
            final String region = regionOfHost.get(e.getKey());
            final List<double[]> ev = e.getValue();
            ev.sort(Comparator.<double[]>comparingDouble(a -> a[0]).thenComparingDouble(a -> a[1]));
            double load = 0, cores = 0, ram = 0;
            int count = 0;
            for (int i = 0; i < ev.size(); i++) {
                final double[] a = ev.get(i);
                load += a[2];
                cores += a[3];
                ram += a[4];
                count += a[1] == 1 ? 1 : -1;
                if (cores > hostPes + 1e-9 || ram > hostRamMb + 1e-6) {
                    throw new IllegalStateException(String.format(
                        "host %s holds %.0f cores and %.0f MB at %.0f s, more than it has", e.getKey(), cores, ram, a[0]));
                }
                if (count < 0) throw new IllegalStateException("host " + e.getKey() + " has a piece ending twice");
                if (i + 1 == ev.size() || count == 0) continue;
                final double t0 = Math.max(0.0, a[0]);
                final double t1 = Math.min(windowS, ev.get(i + 1)[0]);
                if (t1 <= t0) continue;
                final double watts = SpecPower.watts(Math.max(0.0, load) / hostPes);
                activeS += t1 - t0;
                // Split at hour boundaries.
                double t = t0;
                while (t < t1) {
                    final int hour = (int) Math.floor(t / 3600.0);
                    final double next = Math.min(t1, (hour + 1) * 3600.0);
                    final double dt = next - t;
                    final double g = ci.ciAt(region, hour) / JOULES_PER_KWH;
                    attrJ += watts * dt;
                    dynJ += (watts - idleW) * dt;
                    attrG += watts * dt * g;
                    dynG += (watts - idleW) * dt * g;
                    t = next;
                }
            }
            if (count != 0) throw new IllegalStateException("host " + e.getKey() + " has a piece that never ends");
        }
        return new Result(attrG, dynG, attrJ / JOULES_PER_KWH, dynJ / JOULES_PER_KWH, activeS / 3600.0);
    }
}
