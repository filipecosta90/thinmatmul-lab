#include "thinmatmul.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

/* Link with thinmatmul.c compiled using -Dmalloc=tm_test_malloc, without
 * changing production sources or interposing on Apple Accelerate. */
static int fail_allocation = 1;
void *tm_test_malloc(size_t size) {
    return fail_allocation ? NULL : malloc(size);
}
int main(void) {
    const float a[] = {1,0,0,1}, x[] = {1,2,3,4};
    float out[] = {123,456,789,101};
    if (tm_paper_two(2,a,x,out) != -1) return 1;
    if (out[0] != 123 || out[1] != 456 || out[2] != 789 || out[3] != 101) return 1;
    if (tm_paper_plan_create(2,a) != NULL) return 1;
    float scratch[7];
    if (tm_paper_two_scratch(2,a,x,out,scratch,sizeof(scratch))) return 1;
    for (size_t z = 0; z < 4; z++) if (out[z] != x[z]) return 1;
    fail_allocation = 0;
    if (tm_paper_two(2,a,x,out)) return 1;
    for (size_t z = 0; z < 4; z++) if (out[z] != x[z]) return 1;
    tm_paper_plan *plan = tm_paper_plan_create(2,a);
    if (!plan) return 1;
    fail_allocation = 1;
    if (tm_paper_plan_execute(plan,x,out,scratch,sizeof(scratch))) return 1;
    for (size_t z = 0; z < 4; z++) if (out[z] != x[z]) return 1;
    if (tm_paper_plan_execute_neon(plan,x,out,scratch,sizeof(scratch))) return 1;
    for (size_t z = 0; z < 4; z++) if (out[z] != x[z]) return 1;
    tm_paper_plan_destroy(plan);
    /* Exercise the vector panel and both row/column tails without allocation. */
    float a10[100]={0},x10[20],c10[20],w10[35];
    for(size_t i=0;i<10;i++) a10[i*10+i]=1;
    for(size_t i=0;i<20;i++) x10[i]=(float)i-10;
    fail_allocation=0;
    plan=tm_paper_plan_create(10,a10);
    if(!plan) return 1;
    for(size_t i=0;i<100;i++) a10[i]=0;
    fail_allocation=1;
    if(tm_paper_plan_execute_neon(plan,x10,c10,w10,sizeof(w10))) return 1;
    for(size_t i=0;i<20;i++) if(c10[i]!=x10[i]) return 1;
    tm_paper_plan_destroy(plan);
    puts("PASS: allocation failure returns -1 without accessing inputs or changing output; subsequent call works");
    return 0;
}
