package org.carbonaware.hostsim;

import org.carbonaware.core.SpecPower;
import org.carbonaware.replay.Piece;
import org.carbonaware.replay.ReplayInput;
import org.carbonaware.trace.CarbonTrace;

import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/**
 * Runs the host simulator for Paper C.
 *
 * <pre>
 * HostSimRunner validate &lt;input dir&gt; &lt;output csv&gt;
 *     consolidation off; the replay with no migration and every replay in
 *     arms.csv, to be checked against the CloudSim replay
 * HostSimRunner rq4 &lt;input dir&gt; &lt;output csv&gt;
 *     the runs listed in rq4-runs.csv (written by scripts/make_rq4_runs.py),
 *     consolidation on; also writes &lt;output&gt;-emptied-hosts.csv with the
 *     payback of every host chosen as a consolidation source
 * </pre>
 *
 * <p>The input dir is the one written by scripts/make_segments.py. An existing
 * output file is never overwritten.
 */
public final class HostSimRunner {

    private static final String VALIDATE_HEADER = String.join(",",
        "arm", "pieces_created", "pieces_skipped", "migrations", "migration_kg", "hosts_per_region",
        "peak_active_hosts", "active_host_hours", "attributed_kg", "dynamic_kg", "attributed_kwh", "dynamic_kwh",
        "wall_s");

    private static final String RQ4_HEADER = String.join(",",
        "run", "base_arm", "workload_class", "k", "threshold", "bandwidth_gbps", "pieces_created", "pieces_skipped",
        "migrations", "migration_kg", "hosts_per_region", "peak_active_hosts", "active_host_hours",
        "attributed_kg", "dynamic_kg", "attributed_kwh", "dynamic_kwh",
        "cons_moves", "cons_moves_cut_short", "cons_move_kg", "cons_sources", "cons_hosts_emptied",
        "cons_hosts_paid_back", "wall_s");

    private static final String EMPTIED_HEADER = String.join(",",
        "run", "region", "host", "round_s", "moves", "cost_g", "emptied", "emptied_s", "reused_s",
        "empty_saving_g", "payback_s", "paid_back");

    private HostSimRunner() { }

    public static void main(final String[] args) throws IOException {
        if (args.length != 3 || !(args[0].equals("validate") || args[0].equals("rq4"))) {
            System.err.println("Usage: HostSimRunner validate|rq4 <input dir> <output csv>");
            System.exit(2);
        }
        final Path dir = Path.of(args[1]);
        final Path out = Path.of(args[2]);
        if (Files.exists(out)) throw new IOException(out + " already exists; remove it or choose another name");

        final ReplayInput in = new ReplayInput(dir);
        final CarbonTrace ci = CarbonTrace.fromCsv(dir.resolve("ci.csv"));
        final List<String> regions = in.regions();
        if (!ci.regions().containsAll(regions) || ci.regions().size() != regions.size()) {
            throw new IOException("ci.csv regions " + ci.regions() + " do not match meta.csv " + regions);
        }
        final double windowS = in.windowH() * 3600.0;
        if (ci.horizonHours() < in.windowH()) throw new IOException("ci.csv is shorter than the window");
        if (out.getParent() != null) Files.createDirectories(out.getParent());

        if (args[0].equals("validate")) validate(in, ci, regions, windowS, out);
        else rq4(in, ci, regions, windowS, out);
        System.out.println("Wrote " + out);
    }

    private static void validate(final ReplayInput in, final CarbonTrace ci, final List<String> regions,
                                 final double windowS, final Path out) throws IOException {
        final List<String[]> todo = new ArrayList<>();
        todo.add(new String[] {"none", null});
        for (final Map<String, String> a : in.arms()) todo.add(new String[] {a.get("arm"), a.get("file")});
        try (PrintWriter w = new PrintWriter(Files.newBufferedWriter(out))) {
            w.println(VALIDATE_HEADER);
            int i = 0;
            for (final String[] t : todo) {
                final long t0 = System.nanoTime();
                final List<ReplayInput.Move> mv = t[1] == null ? List.of() : in.moves(t[1]);
                final HostSim.Result r = HostSim.run(in.pieces(mv), regions, ci, windowS, null);
                if (!r.moves().isEmpty()) throw new IllegalStateException("moves with consolidation off");
                final double wall = (System.nanoTime() - t0) / 1e9;
                w.println(String.join(",", t[0], str(r.placed()), str(r.skipped()), str(mv.size()),
                    num(mv.stream().mapToDouble(ReplayInput.Move::cMigG).sum() / 1000), hosts(r),
                    str(r.peakActiveHosts()), num(r.meter().activeHostHours()),
                    num(r.meter().attributedG() / 1000), num(r.meter().dynamicG() / 1000),
                    num(r.meter().attributedKwh()), num(r.meter().dynamicKwh()), fix1(wall)));
                w.flush();
                System.out.printf(Locale.ROOT, "%d of %d  %-40s attributed %.3f kg, dynamic %.3f kg, %.1f s%n",
                    ++i, todo.size(), t[0], r.meter().attributedG() / 1000, r.meter().dynamicG() / 1000, wall);
            }
        }
    }

    private static void rq4(final ReplayInput in, final CarbonTrace ci, final List<String> regions,
                            final double windowS, final Path out) throws IOException {
        final List<Map<String, String>> runs = readRuns(in.dir().resolve("rq4-runs.csv"));
        final Map<String, String> fileOf = new HashMap<>();
        for (final Map<String, String> a : in.arms()) fileOf.put(a.get("arm"), a.get("file"));
        final Path emptiedOut = out.resolveSibling(out.getFileName().toString().replace(".csv", "") + "-emptied-hosts.csv");
        if (Files.exists(emptiedOut)) throw new IOException(emptiedOut + " already exists");
        final double idleW = SpecPower.idleWatts();

        try (PrintWriter w = new PrintWriter(Files.newBufferedWriter(out));
             PrintWriter we = new PrintWriter(Files.newBufferedWriter(emptiedOut))) {
            w.println(RQ4_HEADER);
            we.println(EMPTIED_HEADER);
            int i = 0;
            for (final Map<String, String> run : runs) {
                final long t0 = System.nanoTime();
                final String base = run.get("base_arm");
                final List<ReplayInput.Move> mv;
                if (base.equals("none")) {
                    mv = List.of();
                } else {
                    final String f = fileOf.get(base);
                    if (f == null) throw new IOException("rq4-runs.csv names unknown replay " + base);
                    mv = in.moves(f);
                }
                final HostSim.Consolidation cons = new HostSim.Consolidation(
                    Double.parseDouble(run.get("threshold")), Double.parseDouble(run.get("k")),
                    Double.parseDouble(run.get("bandwidth_gbps")));
                final List<Piece> pieces = in.pieces(mv);
                final HostSim.Result r = HostSim.run(pieces, regions, ci, windowS, cons);

                int emptied = 0, paid = 0;
                for (final HostSim.Emptying em : r.emptyings()) {
                    double saving = 0, payback = Double.NaN;
                    if (em.emptied()) {
                        emptied++;
                        final double end = Math.min(windowS, em.reusedS());
                        double t = em.emptiedS();
                        while (t < end) {
                            final int hour = (int) Math.floor(t / 3600.0);
                            final double next = Math.min(end, (hour + 1) * 3600.0);
                            final double rate = idleW * ci.ciAt(em.region(), hour) / 3.6e6;   // g per second
                            if (Double.isNaN(payback) && saving + rate * (next - t) >= em.costG()) {
                                payback = (t + (em.costG() - saving) / rate) - em.emptiedS();
                            }
                            saving += rate * (next - t);
                            t = next;
                        }
                        if (!Double.isNaN(payback)) paid++;
                    }
                    we.println(String.join(",", run.get("run"), em.region(), str(em.host()), num(em.roundS()),
                        str(em.moves()), num(em.costG()), Boolean.toString(em.emptied()), num(em.emptiedS()),
                        num(em.reusedS()), num(saving), num(payback), Boolean.toString(!Double.isNaN(payback))));
                }
                final double wall = (System.nanoTime() - t0) / 1e9;
                final long cut = r.moves().stream().filter(HostSim.Move::cutShort).count();
                w.println(String.join(",", run.get("run"), base, run.get("workload_class"), run.get("k"),
                    run.get("threshold"), run.get("bandwidth_gbps"), str(r.placed()), str(r.skipped()),
                    str(mv.size()), num(mv.stream().mapToDouble(ReplayInput.Move::cMigG).sum() / 1000), hosts(r),
                    str(r.peakActiveHosts()), num(r.meter().activeHostHours()),
                    num(r.meter().attributedG() / 1000), num(r.meter().dynamicG() / 1000),
                    num(r.meter().attributedKwh()), num(r.meter().dynamicKwh()),
                    str(r.moves().size()), str(cut), num(r.moveCarbonG() / 1000), str(r.emptyings().size()),
                    str(emptied), str(paid), fix1(wall)));
                w.flush();
                we.flush();
                System.out.printf(Locale.ROOT, "%d of %d  %-48s %d moves, %d hosts emptied, %.1f s%n",
                    ++i, runs.size(), run.get("run"), r.moves().size(), emptied, wall);
            }
        }
        System.out.println("Wrote " + emptiedOut);
    }

    private static List<Map<String, String>> readRuns(final Path p) throws IOException {
        if (!Files.isRegularFile(p)) throw new IOException("missing " + p + "; run scripts/make_rq4_runs.py first");
        final List<String> lines = Files.readAllLines(p);
        final String[] head = lines.get(0).split(",", -1);
        final List<String> need = List.of("run", "base_arm", "workload_class", "k", "threshold", "bandwidth_gbps");
        if (!Arrays.asList(head).containsAll(need)) throw new IOException(p + " lacks columns " + need);
        final List<Map<String, String>> out = new ArrayList<>();
        final Set<String> names = new HashSet<>();
        for (int i = 1; i < lines.size(); i++) {
            if (lines.get(i).isBlank()) continue;
            final String[] f = lines.get(i).split(",", -1);
            if (f.length != head.length) throw new IOException(p + " line " + (i + 1) + " has the wrong field count");
            final Map<String, String> row = new HashMap<>();
            for (int j = 0; j < head.length; j++) row.put(head[j], f[j]);
            if (!names.add(row.get("run"))) throw new IOException(p + " lists run " + row.get("run") + " twice");
            out.add(row);
        }
        if (out.isEmpty()) throw new IOException(p + " lists no runs");
        return out;
    }

    private static String hosts(final HostSim.Result r) {
        return String.join(";", r.hostsPerRegion().values().stream().map(String::valueOf).toList());
    }

    private static String str(final long v) { return Long.toString(v); }

    private static String num(final double v) {
        if (Double.isNaN(v)) return "";
        if (Double.isInfinite(v)) return "inf";
        return String.format(Locale.ROOT, "%.10g", v);
    }

    private static String fix1(final double v) { return String.format(Locale.ROOT, "%.1f", v); }
}
