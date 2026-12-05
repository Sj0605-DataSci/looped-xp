// Read-bandwidth probe: N threads each sum a private 1 GB slice (NEON via -O3). Reports GB/s.
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <time.h>
#include <stdint.h>
#define SZ (1UL<<30)
static int nt; static float *buf; static pthread_barrier_t bar; static volatile float sink;
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void* run(void*a){ long i=(long)a; size_t n=SZ/sizeof(float)/nt; float*p=buf+i*n;
  for(size_t j=0;j<n;j+=1024)p[j]=1; float s0=0,s1=0,s2=0,s3=0;
  pthread_barrier_wait(&bar);
  for(int r=0;r<5;r++) for(size_t j=0;j<n;j+=16){ for(int k=0;k<4;k++){s0+=p[j+k];s1+=p[j+4+k];s2+=p[j+8+k];s3+=p[j+12+k];} }
  sink=s0+s1+s2+s3; pthread_barrier_wait(&bar); return 0;}
int main(int c,char**v){ nt=atoi(v[1]); buf=aligned_alloc(4096,SZ); pthread_barrier_init(&bar,0,nt+1);
  pthread_t t[64]; for(long i=0;i<nt;i++)pthread_create(&t[i],0,run,(void*)i);
  pthread_barrier_wait(&bar); double a=now(); pthread_barrier_wait(&bar); double b=now();
  printf("threads=%d  %.1f GB/s\n",nt,5.0*SZ/(b-a)/1e9); return 0;}
