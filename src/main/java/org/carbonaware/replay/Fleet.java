package org.carbonaware.replay;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * Host size and fleet size, shared by the CloudSim replay and the host
 * simulator so that both use one definition.
 *
 * <p>Hosts are the SPECpower machine with all 64 hardware threads as cores and
 * 256 GB of memory, so a VM's share of a host is vCPU / 64, as in the offline
 * model.
 */
public final class Fleet {

    public static final int HOST_PES = 64;
    public static final long HOST_RAM_MB = 256L * 1024;

    /** Fleet per region: peak planned cores and memory there, times this factor. */
    public static final double FLEET_FACTOR = 1.5;

    private Fleet() { }

    /** Hosts for a region: peak planned cores and memory of the pieces there, times FLEET_FACTOR. */
    public static int hostsFor(final List<Piece> pieces, final String region) {
        final List<double[]> ev = new ArrayList<>();
        for (final Piece p : pieces) {
            if (!p.region().equals(region)) continue;
            ev.add(new double[] {p.startS(), 1, p.pes(), p.ramMb()});
            ev.add(new double[] {p.endS(), 0, -p.pes(), -p.ramMb()});
        }
        ev.sort(Comparator.<double[]>comparingDouble(a -> a[0]).thenComparingDouble(a -> a[1]));
        double c = 0, r = 0, pc = 0, pr = 0;
        for (final double[] a : ev) {
            c += a[2];
            r += a[3];
            pc = Math.max(pc, c);
            pr = Math.max(pr, r);
        }
        return Math.max(1, (int) Math.ceil(FLEET_FACTOR * Math.max(pc / HOST_PES, pr / HOST_RAM_MB)));
    }
}
