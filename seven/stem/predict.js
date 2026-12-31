/* Keep both vector pairs in image axes when averaging orientations. */
(function(scope){
'use strict';
function predict(net,img,w,h,passes=4,snapshot){
  if(![1,4].includes(passes))throw Error('Use 1 or 4 orientations');
  const sum=net.run(img,w,h);
  if(snapshot)snapshot(1,sum);
  if(passes===1)return sum;
  const n=w*h,c=img.length/n,src=new Uint8Array(img.length),perm=new Int32Array(n);
  for(let turn=1;turn<=3;turn++){
    for(let i=0;i<n;i++){
      const x=i%w,y=i/w|0;
      const j=perm[i]=turn===1?x*h+(h-1-y):turn===2?n-1-i:(w-1-x)*h+y;
      for(let k=0;k<c;k++)src[c*j+k]=img[c*i+k];
    }
    const maps=net.run(src,turn===2?w:h,turn===2?h:w);
    for(const k of [0,1,6])for(let i=0;i<n;i++)sum[k][i]+=maps[k][perm[i]];
    for(const k of [2,4])for(let i=0;i<n;i++){
      const x=maps[k][perm[i]],y=maps[k+1][perm[i]];
      sum[k][i]+=turn===1?y:turn===2?-x:-y;
      sum[k+1][i]+=turn===1?-x:turn===2?-y:x;
    }
  }
  for(const a of sum)for(let i=0;i<n;i++)a[i]*=.25;
  if(snapshot)snapshot(4,sum);
  return sum;
}
const api={predict};
if(typeof module!=='undefined'&&module.exports)module.exports=api;
else scope.StemPredict=api;
})(globalThis);
