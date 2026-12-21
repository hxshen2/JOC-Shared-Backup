package Common;

import java.util.Random;

/** Parameters read by the original shared and dedicated sample-path generators. */
public final class Config {
    public static final int num_periods = 10000;
    public static Random rand = new Random(100L);
    private Config() { }
}
