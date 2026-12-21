import Common.Config;
import SPR.SamplePath;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/** Trace the published lowest-index, highest-index and random allocation rules. */
public final class OrderCheck {
    private OrderCheck() { }

    public static void main(String[] args) throws Exception {
        Method initialize = SamplePath.class.getDeclaredMethod("initialization");
        Method transition = SamplePath.class.getDeclaredMethod("statesTrans");
        Field failures = SamplePath.class.getDeclaredField("total_failure");
        Field down = SamplePath.class.getDeclaredField("VNF_state");
        initialize.setAccessible(true);
        transition.setAccessible(true);
        failures.setAccessible(true);
        down.setAccessible(true);
        double[] lambda = new double[1501], mu = new double[1501], difference = new double[1501];
        for (int i = 0; i < lambda.length; i++) {
            lambda[i] = i*0.1/3000;
            mu[i] = i*0.1/20;
            difference[i] = mu[i]-lambda[i];
        }
        int checked = 0;
        for (int rule = 1; rule <= 3; rule++) {
            Config.rand = new Random(9001);
            int backups = 9;
            SamplePath pool = new SamplePath(new ArrayList<>(List.of(100,500)), backups, lambda, mu, difference, rule);
            int observedDown = 0;
            for (int i = 0; i < 100; i++) {
                initialize.invoke(pool);
                for (int t = 0; t < Config.num_periods; t++) {
                    transition.invoke(pool);
                    boolean unavailable = down.getInt(pool) != 0;
                    if (unavailable != (failures.getInt(pool) > backups)) {
                        throw new AssertionError("Inconsistent aggregate service state for rule " + rule);
                    }
                    observedDown += unavailable ? 1 : 0;
                    checked++;
                }
            }
            if (observedDown == 0) throw new AssertionError("No down state tested for rule " + rule);
        }
        System.out.println(checked);
    }
}
