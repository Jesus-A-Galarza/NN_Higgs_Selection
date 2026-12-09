#include <math.h>
#include <stdint.h>
#include <string.h>

/* Direct weighted event histograms. No bin interpolation or smoothing. */
void histogram(long n, const double *A, const double *B, const double *C,
               const double *w, const int32_t *g, double dm, double ze,
               double zm, double low, double width, int nb, double *out) {
  memset(out, 0, 24 * nb * sizeof(double));
  const double se=1.+.004*ze, sm=1.+.004*zm;
  const double ae=se*se, am=sm*sm, cross=se*sm;
  for(long j=0;j<n;j++) {
    double m2=ae*A[j]+cross*B[j]+am*C[j];
    if(m2<=0.)continue;
    double m=sqrt(m2)+(g[j]<6 ? dm:0.);
    int bin=(int)floor((m-low)/width);
    if(bin>=0 && bin<nb)out[g[j]*nb+bin]+=w[j];
  }
}
