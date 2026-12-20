#include "thinmatmul.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

/* Identity multiplication has an analytical oracle: the output is x itself.
 * Sweep the scale without random generation or a numerical reference kernel. */
int main(int argc, char **argv) {
    int strict = argc == 2 && !strcmp(argv[1],"--strict");
    if (argc > 2 || (argc == 2 && !strict)) return 2;
    const float a[] = {1,0,0,1};
    int mismatches = 0;
    puts("exponent,backend,row,column,expected,actual,abs_error");
    for (int exponent = 0; exponent <= 30; exponent++) {
        float x[] = {1,1,1,ldexpf(1,exponent)}, out[4];
        const char *names[] = {"loop","paper2","accelerate"};
        for (int backend = 0; backend < 3; backend++) {
#ifndef __APPLE__
            if (backend == 2) continue;
#endif
            if (backend == 0) tm_blocked(2,2,2,a,x,out);
            else if (backend == 1) {
                if (tm_paper_two(2,a,x,out)) return 2;
            }
#ifdef __APPLE__
            else tm_accelerate(2,2,2,a,x,out);
#endif
            for (int z = 0; z < 4; z++) {
                printf("%d,%s,%d,%d,%.9g,%.9g,%.9g\n",exponent,names[backend],
                       z/2,z%2,(double)x[z],(double)out[z],fabs((double)out[z]-x[z]));
                if (out[z] != x[z]) mismatches++;
            }
        }
    }
    fprintf(stderr,"Identity scale sweep: %d mismatched outputs\n",mismatches);
    return strict && mismatches ? 1 : 0;
}
