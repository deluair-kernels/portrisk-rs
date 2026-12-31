#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { G = 8, K = 6, N = 49, W = 60, REPEATS = 16 };
typedef struct {
    double wp[G], wb[G], rp[G], rb[G];
} Book;
typedef struct {
    double f[K], y[N], h[N];
} Month;
typedef struct {
    double p, b, carino[3][G], menchero[3][G];
} Linked;
typedef struct {
    double cov[K][K], te, factor, specific, marginal[N], actr[N], ctr[K];
} Risk;
typedef struct {
    double benchmark, active, slope;
} Daily;
static int variance(void);

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static double logmean(double x, double y) {
    return x == y ? exp(x) : exp(y) * expm1(x - y) / (x - y);
}

// Direct two-pass formula. Keep daily normalization separate from effect sums.
__attribute__((noinline)) static void attribution(int days, const Book *restrict books,
                                                  Daily *restrict tmp, Linked *restrict out) {
    double lp = 0, lb = 0, sum = 0, squares = 0;
    for (int t = 0; t < days; t++) {
        const Book *r = books + t;
        double p = 0, b = 0;
        for (int i = 0; i < G; i++) {
            p += r->wp[i] * r->rp[i];
            b += r->wb[i] * r->rb[i];
        }
        double d = p - b;
        tmp[t] = (Daily){b, d, d ? log1p(d / (1 + b)) / d : 1 / (1 + b)};
        lp += log1p(p);
        lb += log1p(b);
        sum += d;
        squares += d * d;
    }
    double whole = logmean(lp, lb), m = whole / logmean(lp / days, lb / days);
    double correction = squares ? (whole * (lp - lb) - m * sum) / squares : 0;
    *out = (Linked){.p = expm1(lp), .b = expm1(lb)};
    for (int t = 0; t < days; t++) {
        const Book *r = books + t;
        double c = tmp[t].slope * whole, a = m + correction * tmp[t].active;
        for (int j = 0; j < G; j++) {
            double dw = r->wp[j] - r->wb[j], dr = r->rp[j] - r->rb[j];
            double e[] = {dw * (r->rb[j] - tmp[t].benchmark), r->wb[j] * dr, dw * dr};
            for (int i = 0; i < 3; i++) {
                out->carino[i][j] += c * e[i];
                out->menchero[i][j] += a * e[i];
            }
        }
    }
}

// Recenter each trailing window directly. Solve the six-factor system with
// 49 simultaneous right hand sides and compute residual sums via projection.
__attribute__((noinline)) static void rolling(int months, const Month *restrict rows,
                                              Risk *restrict output) {
    for (int t = W; t < months; t++) {
        Risk *r = output + t - W;
        double mean[K] = {0}, ybar[N] = {0}, gram[K][K] = {{0}}, beta[K][N] = {{0}}, d[N] = {0};
        const double *h = rows[t].h;
        for (int s = t - W; s < t; s++) {
            for (int j = 0; j < K; j++)
                mean[j] += rows[s].f[j];
            for (int i = 0; i < N; i++)
                ybar[i] += rows[s].y[i];
        }
        for (int j = 0; j < K; j++)
            mean[j] /= W;
        for (int i = 0; i < N; i++)
            ybar[i] /= W;
        for (int s = t - W; s < t; s++) {
            double y[N], x[K];
            for (int i = 0; i < N; i++) {
                y[i] = rows[s].y[i] - ybar[i];
                d[i] += y[i] * y[i];
            }
            for (int j = 0; j < K; j++)
                x[j] = rows[s].f[j] - mean[j];
            for (int j = 0; j < K; j++) {
                for (int k = 0; k < K; k++)
                    gram[j][k] += x[j] * x[k];
                for (int i = 0; i < N; i++)
                    beta[j][i] += x[j] * y[i];
            }
        }
        for (int j = 0; j < K; j++)
            for (int k = 0; k < K; k++)
                r->cov[j][k] = gram[j][k] / (W - 1);
        for (int j = 0; j < K; j++) {
            double inv = 1 / sqrt(gram[j][j]);
            gram[j][j] = inv;
            for (int i = 0; i < N; i++) {
                beta[j][i] *= inv;
                d[i] -= beta[j][i] * beta[j][i];
            }
            for (int k = j + 1; k < K; k++)
                gram[k][j] *= inv;
            for (int k = j + 1; k < K; k++) {
                for (int l = j + 1; l <= k; l++)
                    gram[k][l] -= gram[k][j] * gram[l][j];
                for (int i = 0; i < N; i++)
                    beta[k][i] -= gram[k][j] * beta[j][i];
            }
        }
        double a[K] = {0};
        for (int j = K - 1; j >= 0; j--) {
            for (int k = j + 1; k < K; k++)
                for (int i = 0; i < N; i++)
                    beta[j][i] -= gram[k][j] * beta[k][i];
            for (int i = 0; i < N; i++) {
                beta[j][i] *= gram[j][j];
                a[j] += beta[j][i] * h[i];
            }
        }
        r->specific = 0;
        r->factor = 0;
        for (int i = 0; i < N; i++) {
            r->marginal[i] = d[i] * h[i] / (W - K - 1);
            r->specific += r->marginal[i] * h[i];
        }
        for (int j = 0; j < K; j++) {
            double v = 0;
            for (int k = 0; k < K; k++)
                v += r->cov[j][k] * a[k];
            r->ctr[j] = v * a[j];
            r->factor += r->ctr[j];
            for (int i = 0; i < N; i++)
                r->marginal[i] += beta[j][i] * v;
        }
        r->te = sqrt(r->specific + r->factor);
        for (int j = 0; j < K; j++)
            r->ctr[j] /= r->te;
        for (int i = 0; i < N; i++) {
            r->marginal[i] /= r->te;
            r->actr[i] = r->marginal[i] * h[i];
        }
    }
}

int main(int argc, char **argv) {
    (void)argv;
    if (argc == 2)
        return variance();
    double header[2];
    if (fread(header, sizeof(double), 2, stdin) != 2 ||
        !(header[0] >= 1 && header[0] <= 100000 && header[1] > W && header[1] <= 10000))
        return 1;
    int days = header[0], months = header[1];
    Book *books = calloc(days, sizeof(Book));
    Month *data = calloc(months, sizeof(Month));
    Daily *tmp = calloc(days, sizeof(Daily));
    Risk *risk = calloc(months - W, sizeof(Risk));
    if (!books || !data || !tmp || !risk ||
        fread(books, sizeof(Book), days, stdin) != (size_t)days ||
        fread(data, sizeof(Month), months, stdin) != (size_t)months)
        return 1;
    for (int run = 0; run < 10; run++) {
        Linked out;
        double start = seconds();
        for (int i = 0; i < REPEATS; i++) {
            attribution(days, books, tmp, &out);
            __asm__ volatile("" : : "r"(&out) : "memory");
        }
        double mid = seconds();
        for (int i = 0; i < REPEATS; i++) {
            rolling(months, data, risk);
            __asm__ volatile("" : : "r"(risk) : "memory");
        }
        double times[] = {(mid - start) * 1000 / REPEATS, (seconds() - mid) * 1000 / REPEATS};
        fwrite(times, sizeof(double), 2, stdout);
        fwrite(&out, sizeof(Linked), 1, stdout);
        fwrite(risk, sizeof(Risk), months - W, stdout);
    }
    free(books);
    free(data);
    free(tmp);
    free(risk);
    return ferror(stdout);
}

// Independent asset-space quadratic form for the parity check.
static int variance(void) {
    int n, k;
    if (scanf("%d%d", &n, &k) != 2 || n < 1 || k < 1 || n > 128 || k > 64)
        return 1;
    double x[128][64], f[64][64], d[128], w[128];
    for (int i=0; i<n; ++i)
        for (int a=0; a<k; ++a)
            if (scanf("%lf", &x[i][a]) != 1) return 1;
    for (int a=0; a<k; ++a)
        for (int b=0; b<k; ++b)
            if (scanf("%lf", &f[a][b]) != 1) return 1;
    for (int i=0; i<n; ++i)
        if (scanf("%lf", &d[i]) != 1) return 1;
    for (int i=0; i<n; ++i)
        if (scanf("%lf", &w[i]) != 1) return 1;
    double v = 0;
    for (int i=0; i<n; ++i)
        for (int j=0; j<n; ++j) {
            double cov = i == j ? d[i] : 0;
            for (int a=0; a<k; ++a)
                for (int b=0; b<k; ++b)
                    cov += x[i][a]*f[a][b]*x[j][b];
            v += w[i]*cov*w[j];
        }
    printf("%.17g\n", v);
    return 0;
}
