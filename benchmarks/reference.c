#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <time.h>
enum { N = 1 << 17 };
typedef struct { double wp, wb, rp, rb; } Row;
static Row rows[N];
static double out[3*N];
static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

__attribute__((noinline))
static void fachler(const Row *r, double *effects, double *p, double *b) {
    *p = *b = 0;
    for (int i=0; i<N; ++i) {
        *p += r[i].wp*r[i].rp;
        *b += r[i].wb*r[i].rb;
    }
    for (int i=0; i<N; ++i) {
        double dw = r[i].wp-r[i].wb, dr = r[i].rp-r[i].rb;
        effects[3*i] = dw*(r[i].rb-*b);
        effects[3*i+1] = r[i].wb*dr;
        effects[3*i+2] = dw*dr;
    }
}

static int variance(void);

int main(int argc, char **argv) {
    (void)argv;
    if (argc == 2) return variance();
    for (int i=0; i<N; ++i)
        rows[i]=(Row){(1+2*(i%2))/(2.0*N), 1.0/N,
                       (i*17%127-63)/1024.0, (i*11%97-48)/1024.0};
    for(int run=0; run<10; ++run) {
        double p,b,start=seconds();
        fachler(rows,out,&p,&b);
        double ms=(seconds()-start)*1000, check=0;
        for(int i=0; i<3*N; ++i) check+=out[i]*(i%13+1);
        printf("%.17g %.17g %.17g %.17g\n",ms,check,p,b);
    }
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
