/* Fast C GRU inference for Scalpel v2 (86K pointer model).
 * Built on the control-plane host; loaded via ctypes from the container.
 * Layout matches PyTorch: W_ih [3H, input], W_hh [3H, H], biases [3H].
 */
#include <math.h>
#include <string.h>

static inline float sigmoidf_fast(float x) {
    if (x < -60.0f) x = -60.0f;
    if (x > 60.0f) x = 60.0f;
    return 1.0f / (1.0f + expf(-x));
}

void gru_forward(const float *x, int T, int input_dim, int hidden,
                 const float *w_ih, const float *w_hh,
                 const float *b_ih, const float *b_hh,
                 int reverse, float *out) {
    float h[128];
    float gi[384];
    float gh[384];
    memset(h, 0, sizeof(float) * hidden);
    for (int step = 0; step < T; ++step) {
        int t = reverse ? (T - 1 - step) : step;
        const float *xt = x + (long)t * input_dim;
        for (int g = 0; g < 3 * hidden; ++g) {
            const float *row_ih = w_ih + (long)g * input_dim;
            float s = b_ih[g];
            for (int i = 0; i < input_dim; ++i) s += row_ih[i] * xt[i];
            gi[g] = s;
            const float *row_hh = w_hh + (long)g * hidden;
            float s2 = b_hh[g];
            for (int j = 0; j < hidden; ++j) s2 += row_hh[j] * h[j];
            gh[g] = s2;
        }
        for (int j = 0; j < hidden; ++j) {
            float r = sigmoidf_fast(gi[j] + gh[j]);
            float z = sigmoidf_fast(gi[hidden + j] + gh[hidden + j]);
            float n = tanhf(gi[2 * hidden + j] + r * gh[2 * hidden + j]);
            h[j] = (1.0f - z) * n + z * h[j];
            out[(long)(reverse ? (T - 1 - step) : step) * hidden + j] = h[j];
        }
    }
}
