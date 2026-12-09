package org.carbonaware.replay;

/**
 * One stretch of a VM's life in one region.
 *
 * <p>A VM that stays home is one piece. A migrated VM is two: the home piece
 * until switchover (check hour plus transfer time) and the destination piece
 * from switchover to the VM's end.
 *
 * @param id       CloudSim VM id; unique within one replay
 * @param vm       row of the VM in vms.csv
 * @param region   region the piece runs in
 * @param startS   planned start, simulation seconds
 * @param endS     planned end, simulation seconds
 * @param pes      virtual cores
 * @param ramMb    memory in MB
 * @param util     average CPU utilisation in [0, 1]
 */
public record Piece(long id, int vm, String region, double startS, double endS,
                    int pes, long ramMb, double util) {

    public Piece {
        if (!(endS >= startS)) {
            throw new IllegalArgumentException("piece " + id + " ends before it starts");
        }
        if (pes < 1 || ramMb < 1) {
            throw new IllegalArgumentException("piece " + id + " has no cores or no memory");
        }
        if (!(util >= 0.0 && util <= 1.0)) {
            throw new IllegalArgumentException("piece " + id + " has utilisation " + util + " outside [0, 1]");
        }
    }

    public double durationS() {
        return endS - startS;
    }
}
