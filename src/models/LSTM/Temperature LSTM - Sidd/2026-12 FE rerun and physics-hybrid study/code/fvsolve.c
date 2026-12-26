/* 1-D radial finite-volume conduction, backward Euler (theta scheme), film boundary condition on both faces.
   Cell 0 touches the fluid through  q = h_in (T_fluid - T_0); cell N loses  h_out (T_N - T_amb).
   par: 0 h_in | 1 h_out | 2 T_amb | 3 k scale at 100 C | 4 k scale at 400 C | 5..7 cp scale at 100/200/400 C | 8 theta
   h_in <= 0 means "wall temperature prescribed" (the original model).                                           */
#include <math.h>
#include <stdlib.h>
#define NMAX 130
static double kT(double T, const double *p) { double k0 = 2.5 * p[3], k1 = 2.0 * p[4];
    if (T <= 100) return k0; if (T >= 400) return k1; return k0 + (k1 - k0) * (T - 100) / 300.0; }
static double cpT(double T, const double *p) { double a = 900 * p[5], b = 1000 * p[6], c = 1100 * p[7];
    if (T <= 100) return a; if (T < 200) return a + (b - a) * (T - 100) / 100.0; if (T >= 400) return c;
    return b + (c - b) * (T - 200) / 200.0; }

/* bc[B][T+1] boundary (fluid or wall) temperature, T0[B] uniform start, r[N+1] node radii.
   out[B][T][3] = wall T, outer T, line-average T                                                              */
void solve(int B, int T, int N, int nsub, const double *bc, const double *T0, const double *r, const double *par,
           double rho, double dt, double *out) {
    double rf[NMAX], g[NMAX], V[NMAX], w[NMAX], wsum = 0;
    double h = par[0], ho = par[1], Ta = par[2], th = par[8];
    for (int j = 0; j < N; j++) { rf[j] = 0.5 * (r[j] + r[j + 1]); g[j] = rf[j] / (r[j + 1] - r[j]); }
    for (int j = 0; j <= N; j++) {
        double lo = j ? rf[j - 1] : r[0], hi = j < N ? rf[j] : r[N];
        V[j] = 0.5 * (hi * hi - lo * lo);
        w[j] = 0.5 * ((j < N ? r[j + 1] : r[N]) - (j ? r[j - 1] : r[0])); wsum += w[j];
    }
    int dir = !(h > 0);
    for (int b = 0; b < B; b++) {
        double x[NMAX], G[NMAX], a[NMAX], d[NMAX], c[NMAX], rhs[NMAX];
        for (int j = 0; j <= N; j++) x[j] = T0[b];
        const double *u = bc + (size_t)b * (T + 1);
        for (int n = 1; n <= T; n++) {
            for (int s = 0; s < nsub; s++) {
                double f1 = (double)(s + 1) / nsub, f0 = (double)s / nsub;
                double unew = u[n - 1] * (1 - f1) + u[n] * f1, uold = u[n - 1] * (1 - f0) + u[n] * f0;
                double um = th * unew + (1 - th) * uold, step = dt / nsub;
                if (dir) x[0] = uold;
                for (int j = 0; j < N; j++) G[j] = kT(0.5 * (x[j] + x[j + 1]), par) * g[j];
                for (int j = 0; j <= N; j++) {
                    double M = rho * cpT(x[j], par) * V[j] / step;
                    double Gl = j ? G[j - 1] : 0, Gr = j < N ? G[j] : 0;
                    double Gin = (j == 0 && !dir) ? h * r[0] : 0, Go = (j == N) ? ho * r[N] : 0;
                    double L = -(Gl + Gr + Gin + Go) * x[j] + (j ? Gl * x[j - 1] : 0) + (j < N ? Gr * x[j + 1] : 0)
                               + Gin * um + Go * Ta;           /* net heat into cell at the old state (+ sources) */
                    a[j] = -th * Gl; c[j] = -th * Gr; d[j] = M + th * (Gl + Gr + Gin + Go);
                    rhs[j] = M * x[j] + (1 - th) * (L - Gin * um - Go * Ta) + Gin * um + Go * Ta;
                }
                if (dir) {   /* node 0 prescribed at the new time */
                    d[0] = 1; c[0] = 0; rhs[0] = unew;
                }
                for (int j = 1; j <= N; j++) { double m = a[j] / d[j - 1]; d[j] -= m * c[j - 1]; rhs[j] -= m * rhs[j - 1]; }
                x[N] = rhs[N] / d[N];
                for (int j = N - 1; j >= 0; j--) x[j] = (rhs[j] - c[j] * x[j + 1]) / d[j];
            }
            double *o = out + ((size_t)b * T + (n - 1)) * 3, av = 0;
            for (int j = 0; j <= N; j++) av += w[j] * x[j];
            o[0] = x[0]; o[1] = x[N]; o[2] = av / wsum;
        }
    }
}
