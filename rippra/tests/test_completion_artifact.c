/* Verify a released completion model through the actual C ring buffer and ORT API. */
#include "rippra/predictive_ao.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int read_floats(const char *path, float *values, size_t count)
{
    FILE *file = fopen(path, "rb");
    if (!file) return -1;
    size_t got   = fread(values, sizeof(float), count, file);
    int    extra = fgetc(file);
    fclose(file);
    return got == count && extra == EOF ? 0 : -1;
}

int main(int argc, char **argv)
{
    if (argc != 5) {
        fprintf(stderr,
                "Usage: test_completion_artifact MODEL INPUT_FLOAT32 EXPECTED_FLOAT32 NSPOTS\n");
        return 2;
    }
    int n = atoi(argv[4]);
    if (n <= 0 || n > PREDICTIVE_AO_MAX_NSPOTS) return 2;
    float                  *input    = (float *) calloc((size_t) SLOPE_ROWS * 4 * n, sizeof(float));
    float                  *expected = (float *) calloc((size_t) 2 * n, sizeof(float));
    float                  *actual   = (float *) calloc((size_t) 2 * n, sizeof(float));
    int                    *mask     = (int *) calloc(n, sizeof(int));
    PredictiveAOSlopeState *state    = (PredictiveAOSlopeState *) calloc(1, sizeof(*state));
    LSTMInference          *model    = NULL;
    int                     result   = 1;
    if (!input || !expected || !actual || !mask || !state) goto done;
    if (read_floats(argv[2], input, (size_t) SLOPE_ROWS * 4 * n) ||
        read_floats(argv[3], expected, (size_t) 2 * n))
        goto done;
    model = predictive_ao_load_model(argv[1]);
    if (!model) goto done;
    predictive_ao_model_set_geometry(model, n, SLOPE_ROWS);
    predictive_ao_slope_init(state, n, SLOPE_ROWS);
    for (int t = 0; t < SLOPE_ROWS; ++t) {
        float *row = input + (size_t) t * 4 * n;
        for (int i = 0; i < n; ++i) {
            if (row[2 * n + i] != row[3 * n + i]) goto done;
            mask[i] = row[2 * n + i] > 0.5f;
        }
        int rc =
            predictive_ao_complete_slopes(model, state, row, row + n, mask, n, actual, actual + n);
        if (rc != (t == SLOPE_ROWS - 1 ? 0 : 1)) goto done;
    }
    double largest = 0;
    for (int i = 0; i < 2 * n; ++i) {
        double error = fabs((double) actual[i] - expected[i]);
        if (!isfinite(actual[i]) || !isfinite(expected[i]) || error > 1e-4) goto done;
        if (error > largest) largest = error;
    }
    printf("PASS: C completion matches precision-defined reference; max error %.9g px\n", largest);
    result = 0;
done:
    predictive_ao_unload(model);
    free(input);
    free(expected);
    free(actual);
    free(mask);
    free(state);
    return result;
}
