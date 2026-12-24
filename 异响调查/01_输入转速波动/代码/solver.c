// Prescribed pinion. z = rb1*theta1 - rb2*theta2; x1,y1,x2,y2,z in SI.
#include <math.h>
#include <stddef.h>
typedef struct {double m1,m2,kb,c1,c2,c,s,r1,r2,me,zeta,b,load,eps,scale,gaps;} Params;
typedef struct {double k,g,dg,acc,ff,mf;} Drive;
static inline Drive drive(double t,const Params *p,const double *tab) {
    double w=4*M_PI, u=24*M_PI*t;
    double phase=w*t+p->eps*(1-cos(u))/6;
    double a=phase*29/(2*M_PI);
    double idx=(a-floor(a))*120;
    int i=(int)idx%120,j=(i+1)%120,f=(int)(idx*5)%600;
    double h=idx-floor(idx), dg=tab[120+j]-tab[120+i];
    return (Drive){(tab[i]*(1-h)+tab[j]*h)*p->scale,
        (tab[120+i]+dg*h)*p->gaps,dg*120*58*(1+p->eps*sin(u))*p->gaps,
        p->r1*w*24*M_PI*p->eps*cos(u),tab[240+f],tab[840+f]};
}
static inline void rhs(const Params *p,Drive d,const double *q,double *a,float *out){
    double z=q[4]+p->c*(q[0]-q[2])+p->s*(q[1]-q[3])-d.g;
    double v=q[9]+p->c*(q[5]-q[7])+p->s*(q[6]-q[8])-d.dg;
    double F=0, x=z>0?z:(z < -p->b?z+p->b:0);
    if(x!=0){
        double raw=d.k*x+2*p->zeta*sqrt(d.k*p->me)*fmin(1,fabs(x)/2e-7)*v;
        F=x>0?fmax(0,raw):fmin(0,raw);
    }
    double fx=p->c*F-p->s*fabs(F)*d.ff,fy=p->s*F+p->c*fabs(F)*d.ff;
    for(int k=0;k<5;k++) a[k]=q[k+5];
    a[5]=(-p->kb*q[0]-p->c1*q[5]-fx)/p->m1;
    a[6]=(-p->kb*q[1]-p->c1*q[6]-fy)/p->m1;
    a[7]=(-p->kb*q[2]-p->c2*q[7]+fx)/p->m2;
    a[8]=(-p->kb*q[3]-p->c2*q[8]+fy)/p->m2;
    a[9]=d.acc+((p->load-fabs(F)*d.mf)/p->r2-F)/p->me;
    if(out){out[0]=F;out[1]=z;out[2]=v;out[3]=a[8];}
}
void solve(const Params *p,const double *tab,int fs,int warm,int n,float *out){
    double h=1./fs,F=p->load/p->r2,x=p->c*F/p->kb,y=p->s*F/p->kb;
    double q[10]={-x,-y,x,y,F/(tab[0]*p->scale)+2*F/p->kb};
    double a[10],b[10],c[10],d[10],r[10];
    Drive start=drive(-warm*h,p,tab);
    for(int i=-warm;i<n;i++){
        Drive mid=drive((i+.5)*h,p,tab), end=drive((i+1)*h,p,tab);
        rhs(p,start,q,a,i<0?NULL:out+4*i);
        for(int j=0;j<10;j++)r[j]=q[j]+.5*h*a[j];
        rhs(p,mid,r,b,NULL);
        for(int j=0;j<10;j++)r[j]=q[j]+.5*h*b[j];
        rhs(p,mid,r,c,NULL);
        for(int j=0;j<10;j++)r[j]=q[j]+h*c[j];
        rhs(p,end,r,d,NULL);
        for(int j=0;j<10;j++)q[j]+=h*(a[j]+2*b[j]+2*c[j]+d[j])/6;
        start=end;
    }
}
