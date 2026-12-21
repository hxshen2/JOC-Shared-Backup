import Common.Config;
import SPR.NonShareSamplePath;
import SPR.SamplePath;
import java.io.BufferedWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Random;

/** Fixed-size Java sample paths, summarized losslessly for marginal distributions. */
public final class PathHistogram {
    private PathHistogram() { }

    public static void main(String[] args) throws Exception {
        if (args.length != 8) {
            throw new IllegalArgumentException("mode primaries_csv backup paths seed MTTF MTTR output_csv");
        }
        int selection = switch (args[0]) {
            case "shared-lowest" -> 1;
            case "shared-highest" -> 2;
            case "shared" -> 3;
            case "dedicated" -> 0;
            default -> throw new IllegalArgumentException("Unknown pool or selection rule.");
        };
        boolean shared = selection != 0;
        ArrayList<Integer> primaries = new ArrayList<>();
        for (String count : args[1].split(",")) primaries.add(Integer.valueOf(count));
        int backup = Integer.parseInt(args[2]);
        int paths = Integer.parseInt(args[3]);
        Config.rand = new Random(Long.parseLong(args[4]));
        double mttf = Double.parseDouble(args[5]);
        double mttr = Double.parseDouble(args[6]);
        // The paper's Java kernel uses one transition per time step. The three
        // published Java/CTMC comparisons use the random waiting-list rule.
        int max = primaries.stream().mapToInt(Integer::intValue).sum() + backup * primaries.size();
        double[] failure = new double[max+1], repair = new double[max+1], difference = new double[max+1];
        for (int i = 0; i <= max; i++) {
            failure[i] = i*0.1/mttf;
            repair[i] = i*0.1/mttr;
            difference[i] = repair[i]-failure[i];
        }
        SamplePath sharedPath = shared ? new SamplePath(primaries, backup, failure, repair, difference, selection) : null;
        NonShareSamplePath dedicatedPath = shared ? null : new NonShareSamplePath(primaries, backup, failure, repair, difference);
        int[] histogram = new int[Config.num_periods+1];
        for (int i = 0; i < paths; i++) {
            histogram[shared ? sharedPath.generate() : dedicatedPath.generate()]++;
        }
        try (BufferedWriter writer = Files.newBufferedWriter(Path.of(args[7]))) {
            writer.write("ticks,count\n");
            for (int i = 0; i < histogram.length; i++) {
                if (histogram[i] != 0) writer.write(i + "," + histogram[i] + "\n");
            }
        }
    }
}
