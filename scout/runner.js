/* No dependencies. This file runs in a dedicated web worker or Node.js. */
'use strict';
async function createRunner(wasm, data) {
  const count = 387595;
  if (data.byteLength !== count*2) throw Error('Model file size mismatch.');
  const {instance} = await WebAssembly.instantiate(wasm, {});
  const core = instance.exports;
  const src = new DataView(data);
  const weights = new Float32Array(core.memory.buffer, core.weights(), count);
  const scales = Array.from({length:31}, (_,i) => 2**(Math.max(i,1)-25));
  for (let i=0; i<count; i++) {
    const bits=src.getUint16(i*2,true), exp=bits>>10 & 31;
    if (exp===31) throw Error('Invalid model coefficient.');
    weights[i]=(bits&32768?-1:1)*((bits&1023)+(exp?1024:0))*scales[exp];
  }
  return (rgba,width,height) => {
    if (!(Number.isInteger(width) && Number.isInteger(height) && width>=1 && height>=1 &&
      width<=608 && height<=608 && rgba.length===4*width*height)) throw Error('Wrong analysis dimensions.');
    const n=Math.ceil(Math.max(width,height)/32)*32;
    const left=Math.floor((n-width)/2), top=Math.floor((n-height)/2);
    const input=new Uint8Array(core.memory.buffer,core.pixels(),n*n*4);
    if(width===n && height===n) input.set(rgba);
    else {
      // Mirror borders so a rectangular photo keeps its proportions.
      const reflect=(x,len)=>{const a=((x%(2*len))+2*len)%(2*len);return a<len?a:len*2-1-a};
      for(let y=0;y<n;y++){
        const row=reflect(y-top,height)*width;
        for(let x=0;x<n;x++){
          const from=4*(row+reflect(x-left,width)), to=4*(y*n+x);
          input[to]=rgba[from];input[to+1]=rgba[from+1];input[to+2]=rgba[from+2];
        }
      }
    }
    if(core.run(n)!==count) throw Error('Model format mismatch.');
    const mask=new Uint8Array(width*height);
    for(let y=0;y<height;y++) {
      const start=(y+top)*n+left;
      mask.set(input.subarray(start,start+width),y*width);
    }
    return mask;
  };
}

if(typeof module!=='undefined' && module.exports) module.exports=createRunner;
else {
  let active='', run;
  async function asset(name) {
    const response=await fetch(name,{credentials:'omit',referrerPolicy:'no-referrer'});
    if(!response.ok) throw Error('Unable to load public analysis files.');
    return response.arrayBuffer();
  }
  self.onmessage=async({data})=>{
    const {crop,rgba,width,height,id}=data;
    try {
      if(!['beet','maize'].includes(crop)) throw Error('Select a crop.');
      if(active!==crop){
        const args=await Promise.all([asset('engine.wasm'),asset(crop+'.f16')]);
        run=await createRunner(...args);
        active=crop;
      }
      const mask=run(rgba,width,height);
      self.postMessage({id,mask},[mask.buffer]);
    } catch (e) {
      self.postMessage({id,error:e.message});
    }
  };
}
