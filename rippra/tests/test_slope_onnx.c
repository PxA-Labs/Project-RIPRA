#include "rippra/predictive_ao.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Called by ml/test_slope_onnx.py with generated, deterministic model fixtures. */
int main(int argc, char **argv)
{
    if (argc != 3) return 2;
    int            expected = atoi(argv[2]);
    LSTMInference *model    = predictive_ao_load_model(argv[1]);
    if (!model) return 3;
    PredictiveAOSlopeState state;
    predictive_ao_slope_init(&state, 4, 0);
    float dx[] = {1, 2, 999, 4}, dy[] = {5, 6, 999, 8};
    int   mask[] = {1, 1, 0, 1};
    float x[4], y[4];
    int   rc = 1;
    for (int i = 0; i < SLOPE_ROWS; ++i)
        rc = predictive_ao_complete_slopes(model, &state, dx, dy, mask, 4, x, y);
    if ((expected == 0 && rc != 0) || (expected != 0 && rc >= 0)) return 4;
    if (expected == 0) {
        /* Fixture returns the sum over time of all four feature blocks:
         * [masked_dx + masked_dy + mask_x + mask_y], repeated for x/y. */
        if (x[0] != 1 || y[0] != 5 || x[3] != 4 || y[3] != 8) return 5;
        if (fabsf(x[2]) > 1e-6f || fabsf(y[2]) > 1e-6f) return 6;
        /* A longer requested copy must fail before reading output memory. */
        float   output[9], input[SLOPE_ROWS * 16] = {0};
        int64_t shape[] = {1, SLOPE_ROWS, 16};
        if (predictive_ao_infer(model, input, 3, shape, output, 9) == 0) return 7;
    }
    predictive_ao_unload(model);
    puts("C ONNX completion contract verified");
    return 0;
}
