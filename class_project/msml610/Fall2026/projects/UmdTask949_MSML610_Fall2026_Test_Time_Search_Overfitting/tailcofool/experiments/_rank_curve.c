/* Optional accelerator for best-of-N accuracy with doubled midrank sums.
 * Called with contiguous arrays validated by step2_pairs.py.
 */
#include <stdint.h>
#include <stdlib.h>

int rank_curve(int rows, int m, int budgets, const int16_t *score, const uint8_t *correct,
               const double *cdf, double *out) {
    int bins = 4*m + 1;
    int *counts = calloc(2*bins, sizeof(int));
    if (!counts) return 1;
    int *hits = counts + bins;
    for (int i=0; i<rows; i++) {
        for (int j=0; j<m; j++) {
            int s = score[j];
            if (s < 0 || s >= bins) { free(counts); return 2; }
            counts[s]++;
            hits[s] += correct[j];
        }
        int r = 0;
        for (int s=0; s<bins; s++) {
            if (!counts[s]) continue;
            int next = r + counts[s];
            if (hits[s]) {
                double share = (double)hits[s] / counts[s];
                for (int b=0; b<budgets; b++)
                    out[b] += share * (cdf[next*budgets+b] - cdf[r*budgets+b]);
            }
            r = next;
            counts[s] = hits[s] = 0;
        }
        score += m;
        correct += m;
        out += budgets;
    }
    free(counts);
    return 0;
}
