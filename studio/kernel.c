/* CPU SIMD inference for the fixed Xiaohua 25M checkpoint layout. */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <wasm_simd128.h>

enum { D=512, FF=1280, QKV=1024, KV=256, CTX=384, V=6400, L=8,
       SLOTS=16, ROWS=32, PARAMS=25305600, POSITIONS=1024 };
static float weights[PARAMS] __attribute__((aligned(16)));
static float keys[L][SLOTS][CTX][KV], values[L][SLOTS][CTX][KV];
static float angles_c[POSITIONS][32], angles_s[POSITIONS][32];
static int lengths[SLOTS], slots[ROWS], ids[ROWS], positions[ROWS];
static float x[ROWS][D], normed[ROWS][D], mixed[ROWS][D], projected[ROWS][D];
static float qkv[ROWS][QKV], gates[ROWS][FF*2], hidden[ROWS][FF], logits[ROWS][V];

#define API(name) __attribute__((export_name(#name))) name
float *API(weight_ptr)(void) { return weights; }
int *API(slot_ptr)(void) { return slots; }
int *API(token_ptr)(void) { return ids; }
float *API(logit_ptr)(void) { return &logits[0][0]; }
void API(reset_slot)(int s) { lengths[s]=0; }
void API(copy_slot)(int s,int d) {
    int n=lengths[s]<CTX?lengths[s]:CTX;
    for(int l=0;l<L;l++) {
        memcpy(keys[l][d],keys[l][s],(size_t)n*KV*sizeof(float));
        memcpy(values[l][d],values[l][s],(size_t)n*KV*sizeof(float));
    }
    lengths[d]=lengths[s];
}
void API(init_rope)(void) {
    for(int p=0;p<POSITIONS;p++) for(int i=0;i<32;i++) {
        double a=p*pow(10000.,-i/32.);
        angles_c[p][i]=(float)cos(a); angles_s[p][i]=(float)sin(a);
    }
}
static inline float sum4(v128_t s) {
    return wasm_f32x4_extract_lane(s,0)+wasm_f32x4_extract_lane(s,1)
          +wasm_f32x4_extract_lane(s,2)+wasm_f32x4_extract_lane(s,3);
}
static inline float dot(const float *a,const float *b,int n) {
    v128_t s=wasm_f32x4_splat(0), t=s;
    for(int i=0;i<n;i+=8) {
        s=wasm_f32x4_add(s,wasm_f32x4_mul(wasm_v128_load(a+i),wasm_v128_load(b+i)));
        t=wasm_f32x4_add(t,wasm_f32x4_mul(wasm_v128_load(a+i+4),wasm_v128_load(b+i+4)));
    }
    return sum4(wasm_f32x4_add(s,t));
}
/* Reuse each weight row across up to four simultaneous token positions. */
static void linear(const float *w,const float *input,float *out,int n,int in,int dim) {
    for(int j=0;j<dim;j++) {
        const float *row=w+j*in;
        int b=0;
        for(;b+3<n;b+=4) {
            const float *p=input+b*in;
            v128_t a=wasm_f32x4_splat(0), c=a, d=a, e=a;
            for(int k=0;k<in;k+=4) {
                v128_t m=wasm_v128_load(row+k);
                a=wasm_f32x4_add(a,wasm_f32x4_mul(m,wasm_v128_load(p+k)));
                c=wasm_f32x4_add(c,wasm_f32x4_mul(m,wasm_v128_load(p+in+k)));
                d=wasm_f32x4_add(d,wasm_f32x4_mul(m,wasm_v128_load(p+2*in+k)));
                e=wasm_f32x4_add(e,wasm_f32x4_mul(m,wasm_v128_load(p+3*in+k)));
            }
            out[b*dim+j]=sum4(a); out[(b+1)*dim+j]=sum4(c);
            out[(b+2)*dim+j]=sum4(d); out[(b+3)*dim+j]=sum4(e);
        }
        for(;b<n;b++) out[b*dim+j]=dot(input+b*in,row,in);
    }
}
static void norm(const float *w,int n) {
    for(int b=0;b<n;b++) {
        float scale=1.f/sqrtf(dot(x[b],x[b],D)/D+1e-5f);
        for(int i=0;i<D;i++) normed[b][i]=x[b][i]*scale*w[i];
    }
}
static void rotary(float *head,int p) {
    for(int i=0;i<32;i++) {
        float a=head[i], b=head[i+32], c=angles_c[p][i], s=angles_s[p][i];
        head[i]=a*c-b*s; head[i+32]=b*c+a*s;
    }
}
static void attention(int layer,int b) {
    int lane=slots[b], pos=positions[b], ix=pos%CTX, first=pos+1>CTX?pos+1-CTX:0;
    float *k=keys[layer][lane][ix];
    memcpy(k,qkv[b]+D,KV*sizeof(float));
    memcpy(values[layer][lane][ix],qkv[b]+D+KV,KV*sizeof(float));
    for(int h=0;h<4;h++) rotary(k+h*64,pos);
    for(int h=0;h<8;h++) {
        float *q=qkv[b]+h*64, *result=mixed[b]+h*64, score[CTX], max=-3.402823e38f, sum=0;
        int kh=h/2*64;
        rotary(q,pos);
        for(int t=first;t<=pos;t++) {
            float val=dot(q,keys[layer][lane][t%CTX]+kh,64)*.125f;
            score[t-first]=val; max=fmaxf(max,val);
        }
        memset(result,0,64*sizeof(float));
        for(int t=first;t<=pos;t++) {
            float prob=expf(score[t-first]-max); sum+=prob;
            const float *v=values[layer][lane][t%CTX]+kh;
            for(int i=0;i<64;i++) result[i]+=prob*v[i];
        }
        for(int i=0;i<64;i++) result[i]/=sum;
    }
}
/* head_mode: 0 prefill only, 1 logits per lane, 2 final prefill row. */
int API(advance)(int n,int head_mode) {
    if(n<1 || n>ROWS) return -1;
    for(int b=0;b<n;b++) {
        int s=slots[b];
        if(s<0 || s>=SLOTS || ids[b]<0 || ids[b]>=V || lengths[s]>=POSITIONS) return -1;
        positions[b]=lengths[s]++;
        memcpy(x[b],weights+ids[b]*D,D*sizeof(float));
    }
    const float *w=weights+V*D;
    for(int l=0;l<L;l++) {
        const float *att=w, *ff=w+D; w+=2*D;
        norm(att,n);
        linear(w,&normed[0][0],&qkv[0][0],n,D,QKV); w+=D*QKV;
        for(int b=0;b<n;b++) attention(l,b);
        linear(w,&mixed[0][0],&projected[0][0],n,D,D); w+=D*D;
        for(int b=0;b<n;b++) for(int i=0;i<D;i++) x[b][i]+=projected[b][i];
        norm(ff,n);
        linear(w,&normed[0][0],&gates[0][0],n,D,2*FF); w+=2*FF*D;
        for(int b=0;b<n;b++) for(int i=0;i<FF;i++)
            hidden[b][i]=gates[b][i]*gates[b][i+FF]/(1.f+expf(-gates[b][i]));
        linear(w,&hidden[0][0],&projected[0][0],n,FF,D); w+=D*FF;
        for(int b=0;b<n;b++) for(int i=0;i<D;i++) x[b][i]+=projected[b][i];
    }
    if(head_mode) {
        norm(w,n);
        linear(weights,normed[head_mode==2?n-1:0],&logits[0][0],head_mode==2?1:n,D,V);
    }
    return 0;
}
