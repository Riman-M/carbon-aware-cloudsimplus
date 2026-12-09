package org.carbonaware.replay;

import org.carbonaware.core.CarbonMeter;
import org.carbonaware.core.SpecPower;
import org.carbonaware.trace.CarbonTrace;

import org.cloudsimplus.allocationpolicies.VmAllocationPolicyBestFit;
import org.cloudsimplus.brokers.DatacenterBroker;
import org.cloudsimplus.brokers.DatacenterBrokerSimple;
import org.cloudsimplus.cloudlets.Cloudlet;
import org.cloudsimplus.cloudlets.CloudletSimple;
import org.cloudsimplus.core.CloudSimPlus;
import org.cloudsimplus.datacenters.Datacenter;
import org.cloudsimplus.datacenters.DatacenterSimple;
import org.cloudsimplus.hosts.Host;
import org.cloudsimplus.hosts.HostSimple;
import org.cloudsimplus.power.models.PowerModelHostSimple;
import org.cloudsimplus.resources.Pe;
import org.cloudsimplus.resources.PeSimple;
import org.cloudsimplus.utilizationmodels.UtilizationModelDynamic;
import org.cloudsimplus.vms.Vm;
import org.cloudsimplus.vms.VmSimple;

import java.util.*;

/**
 * Runs one replay in CloudSim Plus: places every piece on a host of its region
 * at its planned time and measures host-level carbon.
 *
 * <p>Nothing is planned here. Regions, times and moves come from the files of
 * scripts/make_segments.py; CloudSim decides only which host of the region
 * holds each piece, with its best-fit policy (active hosts first, then the
 * fewest free cores), and checks that the piece fits.
 *
 * <p>Hosts are the SPECpower machine with all 64 hardware threads as cores, so
 * a VM's share of a host is vCPU / 64, as in the offline model. Bandwidth and
 * disk are set so that they never bind: only cores and memory limit placement,
 * as in the planner.
 */
public final class Replay {

    public static final int HOST_PES = 64;
    public static final double HOST_MIPS = 2000;
    public static final long HOST_RAM_MB = 256L * 1024;
    private static final long HOST_BW = 1_000_000_000L;
    private static final long HOST_STORAGE = 1_000_000_000L;

    /** Fleet per region: peak planned cores and memory of the replay times this factor. */
    public static final double FLEET_FACTOR = 1.5;

    /** Seconds between CloudSim processing updates. */
    public static final double SCHEDULING_INTERVAL_S = 300;

    /**
     * Seconds an idle VM is kept. CloudSim Plus's default (-1) can destroy a VM
     * before its cloudlet is dispatched; see Simulator. The VM lifetime ends the
     * VM as soon as its cloudlet finishes, so this delay is not reached then.
     */
    private static final double VM_DESTRUCTION_DELAY_S = 60.0;

    /** Pieces shorter than this draw no measurable energy and are not created. */
    public static final double MIN_PIECE_S = 1.0;

    public record Result(Map<String, Integer> hostsPerRegion, int created, int skipped, double skippedVmS,
                         ReplayMeter.Result meter, double tickAttributedG, double tickDynamicG,
                         long peakActiveHosts, double maxStartLagS, double maxEndLagS) { }

    private Replay() { }

    public static Result run(final List<Piece> all, final List<String> regions, final CarbonTrace ci,
                             final double windowS) {
        if (!"specpower-xr8620t".equals(SpecPower.modelName())) {
            throw new IllegalStateException("the replay uses the measured SPECpower curve; unset -Dpower.model");
        }
        final List<Piece> pieces = new ArrayList<>(all.size());
        int skipped = 0;
        double skippedS = 0;
        for (final Piece p : all) {
            if (!regions.contains(p.region())) throw new IllegalArgumentException("unknown region " + p.region());
            if (p.durationS() < MIN_PIECE_S) {
                skipped++;
                skippedS += p.durationS();
            } else {
                pieces.add(p);
            }
        }

        final CloudSimPlus sim = new CloudSimPlus();
        final Map<String, Datacenter> dcOf = new LinkedHashMap<>();
        final Map<Datacenter, String> regionOf = new LinkedHashMap<>();
        final Map<Host, String> hostKey = new IdentityHashMap<>();
        final Map<String, Integer> hostsPerRegion = new LinkedHashMap<>();
        for (final String region : regions) {
            final int n = hostsFor(pieces, region);
            final List<Host> hosts = new ArrayList<>(n);
            for (int i = 0; i < n; i++) {
                final Host h = newHost();
                hosts.add(h);
                hostKey.put(h, region + "#" + i);
            }
            final Datacenter dc = new DatacenterSimple(sim, hosts, new VmAllocationPolicyBestFit());
            dc.setSchedulingInterval(SCHEDULING_INTERVAL_S);
            dcOf.put(region, dc);
            regionOf.put(dc, region);
            hostsPerRegion.put(region, n);
        }

        final CarbonMeter tick = new CarbonMeter(ci, regionOf);
        tick.attach(sim);
        sim.terminateAt(windowS);

        final Map<String, DatacenterBroker> brokerOf = new LinkedHashMap<>();
        final Map<String, List<Vm>> vmsOf = new LinkedHashMap<>();
        final Map<String, List<Cloudlet>> clOf = new LinkedHashMap<>();
        for (final String region : regions) {
            final Datacenter dc = dcOf.get(region);
            final DatacenterBroker b = new DatacenterBrokerSimple(sim, "broker_" + region);
            b.setVmDestructionDelay(VM_DESTRUCTION_DELAY_S);
            b.setDatacenterMapper((last, vm) -> dc);
            brokerOf.put(region, b);
            vmsOf.put(region, new ArrayList<>());
            clOf.put(region, new ArrayList<>());
        }

        // Keyed by piece id; see the learnings note on Vm equality.
        final Map<Long, String> hostOf = new HashMap<>();
        final Map<Long, Double> placedAt = new HashMap<>();
        final Map<Long, Double> leftAt = new HashMap<>();
        final Map<Long, String> wrongRegion = new HashMap<>();
        final Map<Long, Piece> byId = new HashMap<>();
        for (final Piece p : pieces) {
            if (byId.put(p.id(), p) != null) throw new IllegalArgumentException("piece id " + p.id() + " twice");
            final Vm vm = new VmSimple(p.id(), HOST_MIPS, p.pes());
            vm.setRam(p.ramMb()).setBw(1).setSize(1);
            vm.setSubmissionDelay(p.startS());
            vm.setLifeTime(p.durationS());
            vm.addOnHostAllocationListener(info -> {
                final long id = info.getVm().getId();
                final String key = hostKey.get(info.getHost());
                if (key == null) throw new IllegalStateException("piece " + id + " placed on an unknown host");
                if (hostOf.putIfAbsent(id, key) != null) {
                    throw new IllegalStateException("piece " + id + " placed twice");
                }
                placedAt.put(id, info.getTime());
                final String r = regionOf.get(info.getHost().getDatacenter());
                if (!byId.get(id).region().equals(r)) wrongRegion.put(id, r);
            });
            vm.addOnHostDeallocationListener(info -> leftAt.putIfAbsent(info.getVm().getId(), info.getTime()));

            final Cloudlet cl = new CloudletSimple(p.id(), (long) Math.ceil(HOST_MIPS * p.durationS() * 2) + 1, p.pes());
            cl.setUtilizationModelCpu(new UtilizationModelDynamic(p.util()))
              .setUtilizationModelRam(new UtilizationModelDynamic(0.0))
              .setUtilizationModelBw(new UtilizationModelDynamic(0.0));
            cl.setLifeTime(p.durationS());
            cl.setVm(vm);
            vmsOf.get(p.region()).add(vm);
            clOf.get(p.region()).add(cl);
        }
        for (final String region : regions) {
            brokerOf.get(region).submitVmList(vmsOf.get(region));
            brokerOf.get(region).submitCloudletList(clOf.get(region));
        }

        sim.start();

        // Every piece must have run in its region, on time.
        final List<String> problems = new ArrayList<>();
        double maxStartLag = 0, maxEndLag = 0;
        for (final Piece p : pieces) {
            final Double at = placedAt.get(p.id());
            if (at == null) {
                if (p.startS() < windowS) problems.add("piece " + p.id() + " was never placed");
                continue;
            }
            if (wrongRegion.containsKey(p.id())) {
                problems.add("piece " + p.id() + " ran in " + wrongRegion.get(p.id()) + ", planned " + p.region());
            }
            final double startLag = at - p.startS();
            maxStartLag = Math.max(maxStartLag, Math.abs(startLag));
            if (Math.abs(startLag) > SCHEDULING_INTERVAL_S) {
                problems.add(String.format("piece %d placed at %.0f s, planned %.0f s", p.id(), at, p.startS()));
            }
            final Double left = leftAt.get(p.id());
            if (left != null) {
                maxEndLag = Math.max(maxEndLag, left - p.endS());
                if (left - p.endS() > SCHEDULING_INTERVAL_S + VM_DESTRUCTION_DELAY_S || left < p.endS() - 1e-6) {
                    problems.add(String.format("piece %d left at %.0f s, planned %.0f s", p.id(), left, p.endS()));
                }
            } else if (p.endS() < windowS - SCHEDULING_INTERVAL_S - VM_DESTRUCTION_DELAY_S) {
                problems.add("piece " + p.id() + " never left its host");
            }
        }
        if (!problems.isEmpty()) {
            throw new IllegalStateException(problems.size() + " placement problems, first: "
                + String.join("; ", problems.subList(0, Math.min(5, problems.size()))));
        }

        final List<Piece> placed = new ArrayList<>(pieces.size());
        for (final Piece p : pieces) if (hostOf.containsKey(p.id())) placed.add(p);
        final ReplayMeter.Result m = ReplayMeter.measure(placed, hostOf, HOST_PES, HOST_RAM_MB, ci, windowS);
        return new Result(hostsPerRegion, placed.size(), skipped, skippedS, m,
            tick.attributedGrams(), tick.dynamicGrams(), tick.peakActiveHosts(), maxStartLag, maxEndLag);
    }

    /** Hosts for a region: peak planned cores and memory there, times FLEET_FACTOR. */
    static int hostsFor(final List<Piece> pieces, final String region) {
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

    private static Host newHost() {
        final List<Pe> pes = new ArrayList<>(HOST_PES);
        for (int p = 0; p < HOST_PES; p++) pes.add(new PeSimple(HOST_MIPS));
        final Host host = new HostSimple(HOST_RAM_MB, HOST_BW, HOST_STORAGE, pes);
        // For CloudSim's own bookkeeping only; carbon comes from SpecPower.
        host.setPowerModel(new PowerModelHostSimple(SpecPower.maxWatts(), SpecPower.idleWatts()));
        return host;
    }
}
