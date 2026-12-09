package org.carbonaware.hostsim;

import org.carbonaware.replay.Piece;
import org.carbonaware.trace.CarbonTrace;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Hand-checked cases for the host simulator.
 *
 * <p>Carbon intensity: region A 400 g/kWh except 200 in hour 1; region B 100.
 * All VMs run at 50 % CPU. V0 (40 cores) and X (20 cores, leaves at 0.5 h)
 * fill host 0 to 60 cores, so V (8 cores, 16 GB) goes to host 1. After X
 * leaves, host 1 is lightly loaded (8 of 64 cores) and host 0 is not (40 of
 * 64), so at 1 h V moves to host 0. The move lasts 8 x 16 GB / 1 Gbps = 128 s.
 *
 * <pre>
 * Without consolidation
 *   host 0: 327.8125 W for 0.5 h, then 276.5 W    1060.9625 g
 *   host 1: 238.75 W for 10 h                     907.25 g      total 1968.2125 g
 * With consolidation
 *   host 0: as above to 3728 s, then 294 W         1120.338056 g
 *   host 1: 238.75 W to 3728 s                     97.197778 g   total 1217.535833 g
 * Move: (0.512 x 16384 + 20.165) J at 200 g/kWh  = 0.467154 g
 * </pre>
 */
class HostSimTest {

    private static final long GB = 1024;
    private static final List<String> REGIONS = List.of("A", "B");

    private static CarbonTrace trace(final Path dir) throws IOException {
        final StringBuilder s = new StringBuilder("hour,region,ci_gco2_per_kwh\n");
        for (int h = 0; h < 12; h++) {
            s.append(h).append(",A,").append(h == 1 ? 200 : 400).append('\n');
            s.append(h).append(",B,100\n");
        }
        final Path f = dir.resolve("ci.csv");
        Files.writeString(f, s.toString());
        return CarbonTrace.fromCsv(f);
    }

    private static List<Piece> oneMove() {
        return new ArrayList<>(List.of(
            new Piece(0, 0, "A", 0, 36000, 40, 32 * GB, 0.5),
            new Piece(1, 1, "A", 0, 1800, 20, 32 * GB, 0.5),
            new Piece(2, 2, "A", 0, 36000, 8, 16 * GB, 0.5)));
    }

    @Test
    void consolidationMatchesHandCalculation(@TempDir final Path dir) throws IOException {
        final CarbonTrace ci = trace(dir);
        final HostSim.Result off = HostSim.run(oneMove(), REGIONS, ci, 36000, null);
        assertTrue(off.moves().isEmpty());
        assertEquals(1968.2125, off.meter().attributedG(), 1e-6);

        final HostSim.Result on = HostSim.run(oneMove(), REGIONS, ci, 36000, new HostSim.Consolidation(0.5, 1.0, 1.0));
        assertEquals(1, on.moves().size());
        final HostSim.Move m = on.moves().get(0);
        assertEquals(2, m.pieceId());
        assertEquals(1, m.source());
        assertEquals(0, m.target());
        assertEquals(3600.0, m.startS(), 1e-9);
        assertEquals(3728.0, m.endS(), 1e-9);
        assertEquals((0.512 * 16384 + 20.165) / 3.6e6 * 200, m.carbonG(), 1e-12);
        assertEquals(1217.535833333, on.meter().attributedG(), 1e-6);

        final HostSim.Emptying em = on.emptyings().get(0);
        assertTrue(em.emptied());
        assertEquals(3728.0, em.emptiedS(), 1e-9);
        assertEquals(Double.POSITIVE_INFINITY, em.reusedS());
    }

    @Test
    void allOrNothing(@TempDir final Path dir) throws IOException {
        // Host 1 holds V (8 cores) and W (20 cores); after X leaves host 0 has room for W only.
        final List<Piece> p = oneMove();
        p.add(new Piece(3, 3, "A", 0, 36000, 20, 16 * GB, 0.5));
        final HostSim.Result on = HostSim.run(p, REGIONS, trace(dir), 36000, new HostSim.Consolidation(0.5, 1.0, 1.0));
        assertTrue(on.moves().isEmpty());
        assertTrue(on.emptyings().isEmpty());
    }

    @Test
    void arrivalDuringMovesKeepsHostInUse(@TempDir final Path dir) throws IOException {
        // The move lasts 0.5 h; a 30-core VM arrives at 3700 s and only host 1 has room for it.
        final List<Piece> p = oneMove();
        p.add(new Piece(3, 3, "A", 3700, 36000, 30, 16 * GB, 0.5));
        final HostSim.Result on = HostSim.run(p, REGIONS, trace(dir), 36000,
            new HostSim.Consolidation(0.5, 1.0, 8.0 * 16 / 1800));
        assertEquals(1, on.moves().size());
        assertEquals(5400.0, on.moves().get(0).endS(), 1e-9);
        assertFalse(on.emptyings().get(0).emptied());
    }
}
