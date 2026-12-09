package org.carbonaware.replay;

import ch.qos.logback.classic.Level;
import org.carbonaware.trace.CarbonTrace;
import org.cloudsimplus.util.Log;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Hand-checked cases for the replay.
 *
 * <p>Carbon intensity: region A 400 g/kWh except 200 in hour 1; region B 100.
 * One VM with 32 cores at 50 % CPU and 64 GB runs in A from 0 to 2 h and in B
 * from 2 to 5 h. Host utilisation is 32 x 0.5 / 64 = 0.25, so SPECpower gives
 * 260 + 0.5 x (273 - 260) = 266.5 W, of which 36.5 W is above idle (230 W).
 *
 * <pre>
 * attributed: 0.2665 kW x (1 h x 400 + 1 h x 200) = 159.90 g in A
 *             0.2665 kW x  3 h x 100              =  79.95 g in B   total 239.85 g
 * dynamic:    0.0365 kW x 600                      =  21.90 g in A
 *             0.0365 kW x 300                      =  10.95 g in B   total  32.85 g
 * </pre>
 */
class ReplayMeterTest {

    private static final long GB = 1024;

    private static CarbonTrace trace(final Path dir) throws IOException {
        final StringBuilder s = new StringBuilder("hour,region,ci_gco2_per_kwh\n");
        for (int h = 0; h < 10; h++) {
            s.append(h).append(",A,").append(h == 1 ? 200 : 400).append('\n');
            s.append(h).append(",B,100\n");
        }
        final Path f = dir.resolve("ci.csv");
        Files.writeString(f, s.toString());
        return CarbonTrace.fromCsv(f);
    }

    private static List<Piece> oneMove() {
        return List.of(
            new Piece(0, 0, "A", 0, 2 * 3600.0, 32, 64 * GB, 0.5),
            new Piece(10, 0, "B", 2 * 3600.0, 5 * 3600.0, 32, 64 * GB, 0.5));
    }

    @Test
    void meterMatchesHandCalculation(@TempDir final Path dir) throws IOException {
        final ReplayMeter.Result r = ReplayMeter.measure(oneMove(), Map.of(0L, "A#0", 10L, "B#0"),
            64, 256 * GB, trace(dir), 10 * 3600.0);
        assertEquals(239.85, r.attributedG(), 1e-9);
        assertEquals(32.85, r.dynamicG(), 1e-9);
        assertEquals(0.2665 * 5, r.attributedKwh(), 1e-12);
        assertEquals(5.0, r.activeHostHours(), 1e-12);
    }

    @Test
    void sharedHostUsesHostUtilisation(@TempDir final Path dir) throws IOException {
        // Two 16-core VMs at 100 % on one host for hour 0 of A: utilisation 0.5, 340 W.
        final List<Piece> p = List.of(
            new Piece(0, 0, "A", 0, 3600.0, 16, 8 * GB, 1.0),
            new Piece(1, 1, "A", 0, 3600.0, 16, 8 * GB, 1.0));
        final ReplayMeter.Result r = ReplayMeter.measure(p, Map.of(0L, "A#0", 1L, "A#0"),
            64, 256 * GB, trace(dir), 10 * 3600.0);
        assertEquals(0.340 * 400, r.attributedG(), 1e-9);
        assertEquals(0.110 * 400, r.dynamicG(), 1e-9);
    }

    @Test
    void overfullHostFails(@TempDir final Path dir) throws IOException {
        final List<Piece> p = List.of(
            new Piece(0, 0, "A", 0, 3600.0, 40, 8 * GB, 0.5),
            new Piece(1, 1, "A", 1800.0, 5400.0, 40, 8 * GB, 0.5));
        final CarbonTrace ci = trace(dir);
        assertThrows(IllegalStateException.class, () -> ReplayMeter.measure(p, Map.of(0L, "A#0", 1L, "A#0"),
            64, 256 * GB, ci, 10 * 3600.0));
    }

    @Test
    void cloudSimReplayPlacesBothPiecesAndMatches(@TempDir final Path dir) throws IOException {
        Log.setLevel(Level.OFF);
        final Replay.Result r = Replay.run(oneMove(), List.of("A", "B"), trace(dir), 10 * 3600.0);
        assertEquals(2, r.created());
        assertEquals(0, r.skipped());
        assertEquals(239.85, r.meter().attributedG(), 1e-9);
        assertEquals(32.85, r.meter().dynamicG(), 1e-9);
        assertTrue(r.maxStartLagS() <= Replay.SCHEDULING_INTERVAL_S);
    }
}
