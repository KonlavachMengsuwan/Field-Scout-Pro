/* Field Scout Pro. Dense maps from the compact Scout U-Net.
   HWC intermediate tensors, eight output channels per filter block.
   Fixed shapes, no imports, allocation, file access or network operations. */
#define MAX_SIDE 608
#define MAX_MAPS 16
#define PIXELS (MAX_SIDE * MAX_SIDE)
#define EXPOSE(name) __attribute__((export_name(name)))
typedef float f4 __attribute__((vector_size(16),aligned(4)));
static unsigned char pixels[4 * PIXELS];
static float weights[387568 + 9 * MAX_MAPS];
static float a[8 * PIXELS], b[8 * PIXELS], joined[16 * PIXELS];
static float saved[16 * PIXELS];
static const int widths[6] = {8,16,24,40,64,80};
static float *cursor;

EXPOSE("scores") float *score_address(void) {return joined;}
EXPOSE("pixels") unsigned char *image_address(void) {return pixels;}
EXPOSE("weights") float *model_address(void) {return weights;}

/* BN is folded into exported biases and weights. Layout for KxK kernels
   is [out/8, K, K, in, 8]. Boundary pixels see zero padding. */
static void conv(const float *restrict input, float *restrict dst, int n, int ci, int co, int k) {
    const float *bias = cursor;
    cursor += co;
    for(int oc=0;oc<co;oc+=8) {
        const f4 lo=*(const f4*)(bias+oc), hi=*(const f4*)(bias+oc+4);
        for(int y=0;y<n;y++) for(int x=0;x<n;x++) {
            f4 l=lo, h=hi;
            const int pad=k/2;
            for(int j=0;j<k;j++){
                const int yy=y+j-pad;
                if((unsigned)yy>=(unsigned)n) continue;
                int left=(k==3 && x==0);
                int cols=k-left-(k==3 && x==n-1);
                const float *v=input+(yy*n+x+left-pad)*ci;
                const f4 *w=(const f4*)(cursor+(j*k+left)*ci*8);
                for(int q=0;q<cols*ci;q++){
                    const float t=v[q];
                    l+=t*w[2*q];
                    h+=t*w[2*q+1];
                }
            }
            f4 *out=(f4*)(dst+(y*n+x)*co+oc);
            f4 zero={0,0,0,0};
            out[0]=__builtin_wasm_max_f32x4(l,zero);
            out[1]=__builtin_wasm_max_f32x4(h,zero);
        }
        cursor+=k*k*ci*8;
    }
}
static void pool2(const float *restrict src,int n,int c) {
    for(int i=0;i<n;i++) for(int j=0;j<n;j++){
        int offset=(4*i*n+2*j)*c;
        for(int q=0;q<c;q++){
            float v=src[offset+q], h=src[offset+q+c];
            float low=src[offset+q+2*n*c], other=src[offset+q+2*n*c+c];
            float m1=v>h?v:h,m2=low>other?low:other;
            a[(i*n+j)*c+q]=m1>m2?m1:m2;
        }
    }
}
static void expand(const float *skip,int n,int c) {
    for(int y=0;y<n;y++) for(int x=0;x<n;x++){
        int old=((y/2)*(n/2)+x/2)*c,now=(y*n+x)*c;
        for(int q=0;q<c;q++){
            joined[2*now+q]=b[old+q];
            joined[2*now+c+q]=skip[now+q];
        }
    }
}
EXPOSE("run") int run(int size, int maps) {
    if(maps<1 || maps>MAX_MAPS) return -1;
    if(size<32 || size>MAX_SIDE || size%32!=0) return -1;
    cursor=weights;
    for(int i=0;i<size*size;i++) for(int q=0;q<3;q++)
        a[3*i+q]=((float)pixels[4*i+q]/255.f-.40f)*4.f;
    float *skip[6], *next=saved;
    int n=size, prev=3;
    for(int i=0;i<6;i++) {
        const int c=widths[i];
        if(i){n/=2; pool2(skip[i-1],n,prev);}
        skip[i]=next;
        conv(a,b,n,prev,c,3);
        conv(b,next,n,c,c,3);
        next+=n*n*c;
        prev=c;
    }
    const float *low=skip[5];
    for(int i=4;i>=0;i--){
        const int c=widths[i];
        conv(low,b,n,prev,c,1);
        n*=2;
        expand(skip[i],n,c);
        conv(joined,b,n,2*c,c,3);
        conv(b,a,n,c,c,3);
        low=a;
        prev=c;
    }
    /* The final 1x1 head is a regular [maps,8] matrix with one bias per
       channel. Decoder scratch is free, so reuse it for CHW logits. */
    for(int j=0;j<maps;j++) {
        const float *kernel=cursor+maps+j*8;
        float *plane=joined+j*n*n;
        for(int p=0;p<n*n;p++) {
            float logit=cursor[j];
            for(int q=0;q<8;q++) logit+=kernel[q]*a[8*p+q];
            plane[p]=logit;
        }
    }
    return cursor-weights+9*maps;
}
