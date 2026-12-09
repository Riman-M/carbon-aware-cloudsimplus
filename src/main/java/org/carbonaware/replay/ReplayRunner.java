package org.carbonaware.replay;

import ch.qos.logback.classic.Level;
import org.carbonaware.trace.CarbonTrace;
import org.cloudsimplus.util.Log;

import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/**
 * Host-level replay of the capacity planner's decisions (Paper C).
 *
 * <p>Usage: {@code ReplayRunner <input dir from make_segments.py> <output csv> [arm,arm,...]}
 *
 * <p>Runs the replay with no migration ("none") and then every replay listed in
 * arms.csv, or only those named. One row per replay is written and flushed as
 * soon as it finishes. An existing output file is never overwritten.
 */
public final class ReplayRunner {

    private static final String HEADER = String.join(",",
        "arm", "pieces_created", "pieces_skipped", "skipped_vm_s", "migrations", "migration_kg",
        "hosts_per_region", "peak_active_hosts", "active_host_hours",
        "attributed_kg", "dynamic_kg", "attributed_kwh", "dynamic_kwh",
        "tick_attributed_kg", "tick_dynamic_kg", "max_start_lag_s", "max_end_lag_s", "wall_s");

    private ReplayRunner() { }

    public static void main(final String[] args) throws IOException {
        if (args.length < 2 || args.length > 3) {
            System.err.println("Usage: ReplayRunner <input dir> <output csv> [arm,arm,...]");
            System.exit(2);
        }
        Log.setLevel(Level.OFF);
        final Path dir = Path.of(args[0]);
        final Path out = Path.of(args[1]);
        if (Files.exists(out)) throw new IOException(out + " already exists; remove it or choose another name");

        final ReplayInput in = new ReplayInput(dir);
        final CarbonTrace ci = CarbonTrace.fromCsv(dir.resolve("ci.csv"));
        final List<String> regions = in.regions();
        if (!ci.regions().containsAll(regions) || ci.regions().size() != regions.size()) {
            throw new IOException("ci.csv regions " + ci.regions() + " do not match meta.csv " + regions);
        }
        final double windowS = in.windowH() * 3600.0;
        if (ci.horizonHours() < in.windowH()) throw new IOException("ci.csv is shorter than the window");

        final List<String[]> todo = new ArrayList<>();
        todo.add(new String[] {"none", null});
        for (final Map<String, String> a : in.arms()) todo.add(new String[] {a.get("arm"), a.get("file")});
        if (args.length == 3) {
            final Set<String> only = new LinkedHashSet<>(List.of(args[2].split(",")));
            final Set<String> known = new HashSet<>();
            todo.forEach(t -> known.add(t[0]));
            for (final String o : only) if (!known.contains(o)) throw new IOException("unknown replay " + o);
            todo.removeIf(t -> !only.contains(t[0]));
        }

        if (out.getParent() != null) Files.createDirectories(out.getParent());
        try (PrintWriter w = new PrintWriter(Files.newBufferedWriter(out))) {
            w.println(HEADER);
            w.flush();
            int i = 0;
            for (final String[] t : todo) {
                i++;
                final long t0 = System.nanoTime();
                final List<ReplayInput.Move> moves = t[1] == null ? List.of() : in.moves(t[1]);
                final double migG = moves.stream().mapToDouble(ReplayInput.Move::cMigG).sum();
                final Replay.Result r = Replay.run(in.pieces(moves), regions, ci, windowS);
                final double wall = (System.nanoTime() - t0) / 1e9;
                final String hosts = String.join(";", r.hostsPerRegion().values().stream().map(String::valueOf).toList());
                w.println(String.join(",",
                    t[0], str(r.created()), str(r.skipped()), num(r.skippedVmS()), str(moves.size()), num(migG / 1000),
                    hosts, str(r.peakActiveHosts()), num(r.meter().activeHostHours()),
                    num(r.meter().attributedG() / 1000), num(r.meter().dynamicG() / 1000),
                    num(r.meter().attributedKwh()), num(r.meter().dynamicKwh()),
                    num(r.tickAttributedG() / 1000), num(r.tickDynamicG() / 1000),
                    num(r.maxStartLagS()), num(r.maxEndLagS()), String.format(Locale.ROOT, "%.1f", wall)));
                w.flush();
                System.out.printf(Locale.ROOT, "%d of %d  %-40s attributed %.3f kg, dynamic %.3f kg, %.0f s%n",
                    i, todo.size(), t[0], r.meter().attributedG() / 1000, r.meter().dynamicG() / 1000, wall);
            }
        }
        System.out.println("Wrote " + out);
    }

    private static String str(final long v) { return Long.toString(v); }

    private static String num(final double v) { return String.format(Locale.ROOT, "%.10g", v); }
}
