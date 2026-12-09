package org.carbonaware.replay;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

/**
 * Reads the files written by scripts/make_segments.py and turns one replay
 * into pieces. Every file is checked as it is read; nothing is filled in.
 */
public final class ReplayInput {

    /** One sampled VM. */
    public record VmRow(int vm, String home, double startH, double endH, int vcpu, double memGb, double avgCpu) { }

    /** One migration of one replay. */
    public record Move(int vm, double checkH, double switchH, String src, String dst, double cMigG) { }

    private final Path dir;
    private final List<VmRow> vms;
    private final Map<String, String> meta;
    private final List<Map<String, String>> arms;

    public ReplayInput(final Path dir) throws IOException {
        this.dir = dir;
        this.meta = new LinkedHashMap<>();
        for (final Map<String, String> r : readCsv(dir.resolve("meta.csv"))) {
            meta.put(r.get("key"), r.get("value"));
        }
        for (final String k : List.of("window_h", "regions", "seed", "sample_size")) {
            if (!meta.containsKey(k)) throw new IOException("meta.csv has no " + k);
        }
        this.arms = readCsv(dir.resolve("arms.csv"));
        final List<VmRow> rows = new ArrayList<>();
        final Set<String> regions = new HashSet<>(regions());
        for (final Map<String, String> r : readCsv(dir.resolve("vms.csv"))) {
            final VmRow v = new VmRow(
                Integer.parseInt(r.get("vm")), r.get("home"),
                Double.parseDouble(r.get("start_h")), Double.parseDouble(r.get("end_h")),
                Integer.parseInt(r.get("vcpu")), Double.parseDouble(r.get("mem_gb")),
                Double.parseDouble(r.get("avg_cpu")));
            if (v.vm() != rows.size()) throw new IOException("vms.csv rows are not numbered 0, 1, 2, ...");
            if (!regions.contains(v.home())) throw new IOException("VM " + v.vm() + " has unknown home " + v.home());
            if (!(v.avgCpu() >= 0 && v.avgCpu() <= 100)) {
                throw new IOException("VM " + v.vm() + " has average CPU " + v.avgCpu() + " outside 0 to 100");
            }
            rows.add(v);
        }
        if (rows.size() != Integer.parseInt(meta.get("sample_size"))) {
            throw new IOException("vms.csv has " + rows.size() + " rows, meta.csv says " + meta.get("sample_size"));
        }
        this.vms = List.copyOf(rows);
    }

    public double windowH() { return Double.parseDouble(meta.get("window_h")); }

    public List<String> regions() { return List.of(meta.get("regions").split(";")); }

    public List<VmRow> vms() { return vms; }

    public List<Map<String, String>> arms() { return arms; }

    public Path dir() { return dir; }

    public List<Move> moves(final String relFile) throws IOException {
        final List<Move> out = new ArrayList<>();
        final Set<Integer> seen = new HashSet<>();
        for (final Map<String, String> r : readCsv(dir.resolve(relFile))) {
            final Move m = new Move(Integer.parseInt(r.get("vm")), Double.parseDouble(r.get("check_h")),
                Double.parseDouble(r.get("switch_h")), r.get("src"), r.get("dst"), Double.parseDouble(r.get("c_mig_g")));
            if (m.vm() < 0 || m.vm() >= vms.size()) throw new IOException(relFile + ": unknown VM " + m.vm());
            if (!seen.add(m.vm())) throw new IOException(relFile + ": VM " + m.vm() + " migrates twice");
            final VmRow v = vms.get(m.vm());
            if (!m.src().equals(v.home())) throw new IOException(relFile + ": VM " + m.vm() + " does not leave from home");
            if (m.dst().equals(m.src()) || !regions().contains(m.dst())) {
                throw new IOException(relFile + ": VM " + m.vm() + " has destination " + m.dst());
            }
            if (!(m.switchH() >= m.checkH() && m.checkH() >= v.startH())) {
                throw new IOException(relFile + ": VM " + m.vm() + " moves before it starts");
            }
            out.add(m);
        }
        return out;
    }

    /**
     * Pieces of one replay. Ids: the home piece takes the VM row, a destination
     * piece takes the number of VMs plus the VM row, so ids never collide.
     * A VM that ends before switchover keeps only its home piece; its
     * migration carbon is still charged by the caller from the file.
     */
    public List<Piece> pieces(final List<Move> moves) {
        final Map<Integer, Move> byVm = new HashMap<>();
        moves.forEach(m -> byVm.put(m.vm(), m));
        final List<Piece> out = new ArrayList<>(vms.size() + moves.size());
        final int n = vms.size();
        for (final VmRow v : vms) {
            final int pes = v.vcpu();
            final long ram = Math.max(1L, Math.round(v.memGb() * 1024.0));
            final double u = v.avgCpu() / 100.0;
            final double start = v.startH() * 3600.0;
            final double end = v.endH() * 3600.0;
            final Move m = byVm.get(v.vm());
            if (m == null) {
                out.add(new Piece(v.vm(), v.vm(), v.home(), start, end, pes, ram, u));
                continue;
            }
            final double sw = Math.min(m.switchH() * 3600.0, end);
            out.add(new Piece(v.vm(), v.vm(), v.home(), start, sw, pes, ram, u));
            if (sw < end) {
                out.add(new Piece((long) n + v.vm(), v.vm(), m.dst(), sw, end, pes, ram, u));
            }
        }
        return out;
    }

    /** Plain CSV with a header row and no quoted fields, which is what make_segments.py writes. */
    static List<Map<String, String>> readCsv(final Path p) throws IOException {
        if (!Files.isRegularFile(p)) throw new IOException("missing file " + p);
        final List<String> lines = Files.readAllLines(p);
        if (lines.isEmpty()) throw new IOException("empty file " + p);
        final String[] head = lines.get(0).split(",", -1);
        final List<Map<String, String>> out = new ArrayList<>(lines.size());
        for (int i = 1; i < lines.size(); i++) {
            final String line = lines.get(i);
            if (line.isBlank()) continue;
            if (line.indexOf('"') >= 0) throw new IOException(p + " line " + (i + 1) + " has a quoted field");
            final String[] f = line.split(",", -1);
            if (f.length != head.length) {
                throw new IOException(p + " line " + (i + 1) + " has " + f.length + " fields, header has " + head.length);
            }
            final Map<String, String> row = new HashMap<>(head.length * 2);
            for (int j = 0; j < head.length; j++) row.put(head[j].trim(), f[j].trim());
            out.add(row);
        }
        return out;
    }
}
