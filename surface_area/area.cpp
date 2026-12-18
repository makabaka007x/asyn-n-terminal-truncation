#include <vector>
#include <cmath>
#include <algorithm>
using namespace std;
struct V{double x,y,z;
 V operator-(V b) const{return {x-b.x,y-b.y,z-b.z};}
 double dot(V b) const{return x*b.x+y*b.y+z*b.z;}
};
struct Cap{V d;double q;};
extern "C" void calc(int nf,int n,int m,V* co,double* r,int* group,double* out){
 vector<V> pts;
 for(int i=0;i<m;i++){double z=1-(2.*i+1)/m,a=i*2.399963229728653,b=sqrt(1-z*z);pts.push_back({b*cos(a),b*sin(a),z});}
 #pragma omp parallel for num_threads(8) schedule(dynamic,10)
 for(int t=0;t<nf;t++){
 V* x=co+t*n;vector<vector<Cap>> caps(n*5);auto add=[&](int i,int j,V d,double s){caps[5*i+group[j]].push_back({d,(s+r[i]*r[i]-r[j]*r[j])/(2*r[i])});};
 for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){

 V d=x[j]-x[i];double s=d.dot(d);if(s>=(r[i]+r[j])*(r[i]+r[j])) continue;
 add(i,j,d,s);add(j,i,x[i]-x[j],s);
 }
 for(int i=0;i<n;i++){
 int g=group[i];auto a=&caps[5*i];
 int mask=0;for(int j=0;j<5;j++)if(j!=g&&!a[j].empty())mask|=1<<j;
 if(!mask&&g!=3)continue;
 int cnt[5]={}; int exposed[3]={};
 auto blocked=[&](V u,int h){for(auto &c:a[h])if(u.dot(c.d)>c.q)return true;return false;};
 for(auto u:pts){if(blocked(u,g))continue;
 int oc=0;
 for(int j=0;j<5;j++)if((mask&(1<<j))&&blocked(u,j)){cnt[j]++;oc|=(1<<j);}
 if(g==3){for(int cut=0;cut<3;cut++)if(!(oc>>cut))exposed[cut]++;}}
 for(int j=0;j<5;j++)if(cnt[j])out[t*28+min(g,j)*5+max(g,j)]+=cnt[j]*2*M_PI*r[i]*r[i]/m;
 if(g==3)for(int j=0;j<3;j++)out[t*28+25+j]+=exposed[j]*4*M_PI*r[i]*r[i]/m;
 }
 }
}
